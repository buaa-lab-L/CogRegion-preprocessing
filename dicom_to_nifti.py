#!/usr/bin/env python3
"""Group DICOMs by SeriesInstanceUID; convert selected T1 series to 3-D NIfTI."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

from pipeline_common import (configure_runtime, finish_manifest, prepare_stage, protect_output,
                             signature, validate_image, write_json)

T1_PATTERN = re.compile(r"mprage|mp[-_ ]?rage|spgr|fspgr|t1w|t1[-_ ]weighted|(?:^|[^a-z0-9])t1(?:$|[^a-z0-9])", re.I)


def discover_series(root: Path) -> list[dict]:
    import pydicom
    root = Path(root).resolve()
    if not root.is_dir():
        raise ValueError("DICOM input must be a directory")
    groups = {}
    for path in sorted(root.rglob("*")):
        if not path.is_file() or any(p.startswith(".") for p in path.relative_to(root).parts):
            continue
        if path.name.lower().endswith((".nii", ".nii.gz", ".json", ".txt", ".csv")):
            continue
        try:
            ds = pydicom.dcmread(path, stop_before_pixels=True)
        except (pydicom.errors.InvalidDicomError, OSError):
            continue
        uid = str(ds.get("SeriesInstanceUID", ""))
        if not uid or not ds.get("SOPClassUID") or ds.get("Modality") != "MR":
            continue
        record = groups.setdefault(uid, {"uid": uid, "files": [], "description": str(ds.get("SeriesDescription", "")),
            "protocol": str(ds.get("ProtocolName", "")), "study_uid": str(ds.get("StudyInstanceUID", ""))})
        if record["study_uid"] != str(ds.get("StudyInstanceUID", "")):
            raise ValueError("One SeriesInstanceUID is associated with multiple studies.")
        record["files"].append(path)
    if not groups:
        raise ValueError(f"No readable MR DICOM series found in {root}")
    return list(groups.values())


def is_t1(series: dict) -> bool:
    # The same study directory may contain several acquisition sequences.
    return any(T1_PATTERN.search(series[field]) for field in ("description", "protocol"))


def series_name(series: dict) -> str:
    description = re.sub(r"[^A-Za-z0-9_-]", "_", series["description"])[:45] or "MR"
    return description + "_" + hashlib.sha256(series["uid"].encode()).hexdigest()[:16]


def convert_one(series: dict, output: Path, *, backend="auto", skip=False, overwrite=False) -> dict:
    backend = ("dcm2niix" if shutil.which("dcm2niix") else "dicom2nifti") if backend == "auto" else backend
    if backend == "dcm2niix" and not shutil.which("dcm2niix"):
        raise ValueError("dcm2niix not installed; install it or use --backend dicom2nifti")
    expected = signature("dicom_to_nifti", series["files"], {"backend": backend, "uid": series["uid"]})
    output = Path(output)
    manifest = output / "conversion_manifest.json"
    if prepare_stage(manifest, expected, skip, overwrite, list(output.glob("*.nii*"))):
        return {"status": "skipped", "output": str(output)}
    output.mkdir(parents=True, exist_ok=True)
    if overwrite:
        # This directory belongs to this one SeriesInstanceUID. Do not leave old
        # converted images behind when a backend/parameter change alters names.
        for previous in output.iterdir():
            if previous.is_file() and previous.name.endswith((".nii", ".nii.gz", ".json", ".bval", ".bvec")):
                previous.unlink()
    with tempfile.TemporaryDirectory(prefix="conversion_", dir=output.parent) as directory:
        temporary = Path(directory)
        dcm_input, converted = temporary / "dicom", temporary / "converted"
        dcm_input.mkdir()
        converted.mkdir()
        for index, path in enumerate(series["files"]):
            shutil.copyfile(path, dcm_input / f"{index:07d}.dcm")
        if backend == "dcm2niix":
            command = [shutil.which("dcm2niix"), "-z", "y", "-b", "y", "-ba", "y", "-w", "0",
                       "-f", "T1w_%s", "-o", str(converted), str(dcm_input)]
            proc = subprocess.run(command, capture_output=True, text=True)
            if proc.returncode:
                raise RuntimeError(f"dcm2niix failed: {proc.stderr or proc.stdout}")
        else:
            import dicom2nifti
            dicom2nifti.convert_directory(str(dcm_input), str(converted), compression=True, reorient=True)
        images = sorted(converted.glob("*.nii*"))
        if not images:
            raise RuntimeError("DICOM converter produced no image")
        # Do not silently feed a time series / multi-echo 4-D image into T1 processing.
        geometry = {p.name: validate_image(p) for p in images}
        outputs = []
        for path in sorted(converted.iterdir()):
            if path.is_file() and path.name.endswith((".nii", ".nii.gz", ".json", ".bval", ".bvec")):
                destination = output / path.name
                shutil.copyfile(path, destination)
                outputs.append(destination)
    finish_manifest(manifest, expected, outputs, geometry=geometry, description=series["description"])
    return {"status": "complete", "output": str(output), "image_count": len(images)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-i", "--input", type=Path, required=True)
    parser.add_argument("-o", "--output", type=Path, required=True)
    parser.add_argument("--backend", choices=("auto", "dcm2niix", "dicom2nifti"), default="auto")
    parser.add_argument("--all-series", action="store_true", help="Explicitly permit MR sequences not identified as T1")
    parser.add_argument("--t1-only", action="store_true", help="Compatibility flag; T1-only is already the default")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    configure_runtime(args.threads)
    protect_output(args.input, args.output)
    series = discover_series(args.input)
    selected = [item for item in series if args.all_series or is_t1(item)]
    if not selected:
        parser.error("No T1-like series found. Check metadata/sequence selection; no non-T1 fallback was applied.")
    args.output.mkdir(parents=True, exist_ok=True)
    results = []
    try:
        for item in selected:
            result = convert_one(item, args.output / series_name(item), backend=args.backend,
                                 skip=args.skip_existing, overwrite=args.overwrite)
            results.append(result)
            print(result, flush=True)
    except Exception as error:
        write_json(args.output / "_conversion_manifest.json", {"status": "failed", "error": str(error), "results": results})
        raise
    write_json(args.output / "_conversion_manifest.json", {"status": "complete", "results": results,
        "discovered": len(series), "selected": len(selected), "not_selected": len(series) - len(selected)})


if __name__ == "__main__":
    main()
