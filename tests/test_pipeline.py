from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pipeline_common import configure_runtime
configure_runtime(1)

import numpy as np
import nibabel as nib
import pytest

from brain_extract import extract_one, probability_to_mask
from dicom_to_nifti import discover_series, convert_one, is_t1
from pipeline_common import (can_skip, finish_manifest, input_inventory, protect_output, signature,
                             validate_image, verify_assets)
from register_aal import register_one, inverse_flags
from run_adni_pipeline import build_commands


def save(path, data, affine=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    image = nib.Nifti1Image(np.asarray(data, dtype=np.float32), np.eye(4) if affine is None else affine)
    nib.save(image, path)
    return path


def phantom(directory):
    coordinates = np.indices((32, 32, 32))
    radius = sum(((coordinates[i] - c) / scale)**2 for i, (c, scale) in enumerate(((16, 11), (15, 10), (16, 12))))
    image = (np.exp(-radius) * 100 + 35 * np.exp(-sum(((coordinates[i]-c)/4)**2
        for i,c in enumerate((12, 17, 15))))) * (radius < 1.8)
    labels = np.where(radius < 1.5, np.where(coordinates[0] < 16, 2001, 2002), 0)
    fixed = save(directory / "fixed.nii.gz", image)
    moving = save(directory / "moving_brain.nii.gz", np.roll(image, 2, axis=0))
    atlas = save(directory / "atlas.nii.gz", labels)
    return fixed, moving, atlas


def test_bundled_assets_are_complete():
    assert len(verify_assets()) == 5
    from pipeline_common import ASSETS
    template = validate_image(ASSETS / "MNI152_T1_1mm_Brain.nii.gz")
    atlas = validate_image(ASSETS / "AAL" / "ROI_MNI_V4.nii", labels=True)
    assert template["shape"] == [182, 218, 182] and template["spacing_mm"] == [1, 1, 1]
    assert atlas["shape"] == [91, 109, 91] and atlas["spacing_mm"] == [2, 2, 2]
    rows = (ASSETS / "AAL" / "ROI_MNI_V4.txt").read_text().splitlines()
    ids = [int(row.split()[-1]) for row in rows if row.strip()]
    assert len(ids) == 116 and len(set(ids)) == 116
    assert set(ids) == set(atlas["labels"]) - {0}


def test_probability_is_mask_not_intensity():
    p = np.zeros((12, 12, 12))
    p[2:10, 2:10, 2:10] = .9
    p[5, 5, 5] = .1
    p[0, 0, 0] = .9
    mask = probability_to_mask(p)
    assert mask[5, 5, 5] == 1 and mask[0, 0, 0] == 0
    assert mask.sum() == 8**3
    with pytest.raises(ValueError):
        probability_to_mask(p * 100)


def test_input_validation(tmp_path):
    with pytest.raises(ValueError, match="3-D"):
        validate_image(save(tmp_path / "4d.nii.gz", np.ones((4, 4, 4, 2))))
    with pytest.raises(ValueError, match="integer"):
        validate_image(save(tmp_path / "fraction.nii.gz", np.ones((4, 4, 4)) * 1.2), labels=True)
    with pytest.raises(ValueError):
        protect_output(tmp_path, tmp_path / "out")


def test_stage_boundaries(tmp_path):
    for start, expected_names in (("dicom", ["dicom_to_nifti.py", "brain_extract.py", "register_aal.py"]),
                                  ("nifti", ["brain_extract.py", "register_aal.py"]),
                                  ("brain", ["register_aal.py"])):
        args = argparse.Namespace(start_from=start, stop_after="register", input=tmp_path / "input",
            output=tmp_path / "output", threads=1, skip_existing=False, overwrite=False,
            dcm_backend="auto", skull_method="ants", threshold=.5, no_n4=False,
            mask_root=None, mask=None, template=None, aal_atlas=None, transform="SyNQuick", seed=42)
        assert [Path(c[1]).name for c in build_commands(args)] == expected_names
        if start == "nifti":
            args.stop_after = "nifti"
            with pytest.raises(ValueError):
                build_commands(args)


def test_complete_cache_checks_all_files_and_parameters(tmp_path):
    source = tmp_path / "source.txt"
    source.write_text("source")
    expected = signature("test", [source], {"value": 1})
    output = tmp_path / "result.txt"
    output.write_text("complete")
    manifest = tmp_path / "manifest.json"
    finish_manifest(manifest, expected, [output])
    assert can_skip(manifest, expected)
    output.write_text("truncated")
    assert not can_skip(manifest, expected)


def test_affine_inversion_is_explicit():
    assert inverse_flags(["affine.mat", "InverseWarp.nii.gz"]) == [True, False]
    assert inverse_flags(["affine.mat"]) == [True]


def test_input_inventory_detects_removed_cases(tmp_path):
    (tmp_path / "first.nii").write_text("placeholder")
    (tmp_path / "second.nii").write_text("placeholder")
    before = input_inventory(tmp_path)
    (tmp_path / "first.nii").unlink()
    assert input_inventory(tmp_path) != before


def test_n4_and_supplied_binary_mask(tmp_path):
    fixed, _, atlas = phantom(tmp_path)
    mask = save(tmp_path / "mask.nii.gz", nib.load(atlas).get_fdata() > 0)
    output = tmp_path / "brain_output"
    result = extract_one(fixed, output, method="mask", mask_path=mask, do_n4=True)
    assert result["status"] == "complete"
    brain = nib.load(result["brain"]).get_fdata()
    corrected = nib.load(output / "fixed_n4.nii.gz").get_fdata()
    mask_data = nib.load(mask).get_fdata()
    assert np.allclose(brain, corrected * mask_data)
    assert extract_one(fixed, output, method="mask", mask_path=mask, do_n4=True, skip=True)["status"] == "skipped"
    (output / "fixed_brain_mask.nii.gz").unlink()
    with pytest.raises(FileExistsError):
        extract_one(fixed, output, method="mask", mask_path=mask, do_n4=True, skip=True)


@pytest.mark.parametrize("kind", ["Rigid", "Affine", "SyN", "SyNQuick"])
def test_real_ants_registration_and_transform_relocation(tmp_path, kind):
    import ants
    fixed, moving, atlas = phantom(tmp_path)
    output = tmp_path / kind
    options = {"aff_iterations": (40, 20, 0), "aff_shrink_factors": (2, 1, 1),
               "aff_smoothing_sigmas": (1, 0, 0), "reg_iterations": (10, 0)}
    result = register_one(moving, output, template=fixed, atlas=atlas, transform=kind, reg_options=options)
    assert result["status"] == "complete"
    assert set(np.unique(nib.load(output / "aal_native.nii.gz").get_fdata())).issubset({0, 2001, 2002})
    assert nib.load(output / "brain_mni.nii.gz").shape == nib.load(fixed).shape
    moved = tmp_path / "relocated" / kind
    moved.parent.mkdir(exist_ok=True)
    shutil.copytree(output, moved)
    tx = json.loads((moved / "transforms.json").read_text())
    restored = ants.apply_transforms(fixed=ants.image_read(str(moving)), moving=ants.image_read(str(atlas)),
        transformlist=[str(moved / t["path"]) for t in tx["inverse"]],
        whichtoinvert=[t["invert"] for t in tx["inverse"]], interpolator="nearestNeighbor")
    assert np.array_equal(restored.numpy(), ants.image_read(str(output / "aal_native.nii.gz")).numpy())
    # Check inverse -> forward returns the atlas to its original physical frame.
    roundtrip = ants.apply_transforms(fixed=ants.image_read(str(fixed)), moving=restored,
        transformlist=[str(moved / t["path"]) for t in tx["forward"]],
        whichtoinvert=[t["invert"] for t in tx["forward"]], interpolator="nearestNeighbor")
    original = ants.image_read(str(atlas)).numpy()
    rt = roundtrip.numpy()
    dice = 2 * ((original == rt) & (original > 0)).sum() / ((original > 0).sum() + (rt > 0).sum())
    assert dice > .8
    assert register_one(moving, output, template=fixed, atlas=atlas, transform=kind,
        reg_options=options, skip=True)["status"] == "skipped"
    (output / "aal_native.nii.gz").unlink()
    with pytest.raises(FileExistsError):
        register_one(moving, output, template=fixed, atlas=atlas, transform=kind, reg_options=options, skip=True)


def make_dicom(root):
    from pydicom.dataset import FileDataset, FileMetaDataset
    from pydicom.uid import ExplicitVRLittleEndian, MRImageStorage, generate_uid
    series_uid, study_uid = generate_uid(), generate_uid()
    for z in range(10):
        file_meta = FileMetaDataset()
        file_meta.MediaStorageSOPClassUID = MRImageStorage
        file_meta.MediaStorageSOPInstanceUID = generate_uid()
        file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
        path = root / ("nested" if z % 2 else "slices") / f"slice_{z:03d}.dcm"
        path.parent.mkdir(parents=True, exist_ok=True)
        ds = FileDataset(str(path), {}, file_meta=file_meta, preamble=b"\0" * 128)
        ds.SOPClassUID = MRImageStorage
        ds.SOPInstanceUID = file_meta.MediaStorageSOPInstanceUID
        ds.SeriesInstanceUID = series_uid
        ds.StudyInstanceUID = study_uid
        ds.SeriesDescription = "Synthetic_MPRAGE"
        ds.ProtocolName = "T1w"
        ds.Modality = "MR"
        ds.PatientName = "SYNTHETIC"
        ds.PatientID = "NO_PATIENT_DATA"
        ds.StudyDate = "20260101"
        ds.SeriesNumber = 1
        ds.InstanceNumber = z + 1
        ds.ImageOrientationPatient = [1, 0, 0, 0, 1, 0]
        ds.ImagePositionPatient = [0, 0, float(z * 2)]
        ds.PixelSpacing = [1, 1]
        ds.SliceThickness = 2
        ds.Rows = ds.Columns = 16
        ds.SamplesPerPixel = 1
        ds.PhotometricInterpretation = "MONOCHROME2"
        ds.BitsAllocated = ds.BitsStored = 16
        ds.HighBit = 15
        ds.PixelRepresentation = 0
        ds.ImageType = ["ORIGINAL", "PRIMARY", "M", "ND"]
        ds.RepetitionTime = 2300
        ds.EchoTime = 3
        ds.PixelData = (np.arange(256, dtype="uint16").reshape(16, 16) + z * 10).tobytes()
        ds.save_as(path, enforce_file_format=True)


def test_overwrite_cannot_reuse_stale_nonlinear_transforms(tmp_path):
    fixed, moving, atlas = phantom(tmp_path)
    output = tmp_path / "registration"
    options = {"aff_iterations": (30, 10, 0), "aff_shrink_factors": (2, 1, 1),
               "aff_smoothing_sigmas": (1, 0, 0), "reg_iterations": (5, 0)}
    register_one(moving, output, template=fixed, atlas=atlas, transform="SyN", reg_options=options)
    assert list((output / "transforms").glob("*Warp.nii.gz"))
    register_one(moving, output, template=fixed, atlas=atlas, transform="Rigid", reg_options=options, overwrite=True)
    transforms = json.loads((output / "transforms.json").read_text())
    assert all(item["path"].endswith(".mat") for item in transforms["forward"] + transforms["inverse"])
    assert not list((output / "transforms").glob("*Warp.nii.gz"))


def test_dicom_series_grouping_and_actual_conversion(tmp_path):
    source = tmp_path / "dicom"
    make_dicom(source)
    groups = discover_series(source)
    assert len(groups) == 1 and len(groups[0]["files"]) == 10 and is_t1(groups[0])
    result = convert_one(groups[0], tmp_path / "converted", backend="dicom2nifti")
    assert result["status"] == "complete" and result["image_count"] == 1
    image = nib.load(next((tmp_path / "converted").glob("*.nii.gz")))
    assert image.shape == (16, 16, 10)
    assert np.allclose(sorted(image.header.get_zooms()), [1, 1, 2])
    assert convert_one(groups[0], tmp_path / "converted", backend="dicom2nifti", skip=True)["status"] == "skipped"


def test_t1_screen_ignores_directory_names():
    series = {"files": [Path("T1/scan/slice.dcm")], "description": "T2 FLAIR", "protocol": ""}
    assert not is_t1(series)
    assert not is_t1(dict(series, description=""))
    assert is_t1(dict(series, description="MPRAGE"))
    assert is_t1(dict(series, description="", protocol="T1w"))
