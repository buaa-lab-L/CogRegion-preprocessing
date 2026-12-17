#!/usr/bin/env python3
"""Native skull-stripped T1 -> MNI152; propagate AAL to MNI and native grids."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from pipeline_common import (ASSETS, configure_runtime, find_images, finish_manifest, output_parent,
    prepare_stage, protect_output, signature, stem, validate_image, write_json)

TRANSFORMS = {"Rigid": "Rigid", "Affine": "Affine", "SyN": "SyN",
              "SyNQuick": "antsRegistrationSyNQuick[s]"}
DEFAULT_TEMPLATE = ASSETS / "MNI152_T1_1mm_Brain.nii.gz"
DEFAULT_ATLAS = ASSETS / "AAL" / "ROI_MNI_V4.nii"


def inverse_flags(transforms: list[str]) -> list[bool]:
    # ANTs stores inverse affine as the SAME .mat file; invert it explicitly.
    # InverseWarp is already an inverse displacement field and must not be inverted.
    return [str(path).endswith(".mat") for path in transforms]


def qc_plot(template_path: Path, brain_path: Path, atlas_path: Path, output: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import nibabel as nib
    import numpy as np
    template = nib.as_closest_canonical(nib.load(str(template_path))).get_fdata()
    brain = nib.as_closest_canonical(nib.load(str(brain_path))).get_fdata()
    labels = nib.as_closest_canonical(nib.load(str(atlas_path))).get_fdata()
    fig, axes = plt.subplots(2, 3, figsize=(10, 7))
    for axis in range(3):
        index = brain.shape[axis] // 2
        mri = np.rot90(np.take(brain, index, axis=axis))
        ref = np.rot90(np.take(template, index, axis=axis))
        roi = np.rot90(np.take(labels, index, axis=axis))
        axes[0, axis].imshow(mri, cmap="gray")
        if np.any(ref > 0) and np.any(ref == 0):
            axes[0, axis].contour(ref > 0, levels=[0.5], colors="red", linewidths=0.6)
        axes[0, axis].set_title(("Sagittal", "Coronal", "Axial")[axis] + ": template outline")
        axes[1, axis].imshow(mri, cmap="gray")
        axes[1, axis].imshow(np.ma.masked_equal(roi, 0), cmap="nipy_spectral", alpha=0.4,
                             interpolation="nearest")
        axes[1, axis].set_title("AAL labels on registered MRI")
    for item in axes.flat:
        item.axis("off")
    fig.tight_layout()
    fig.savefig(output, dpi=130)
    plt.close(fig)


def register_one(source: Path, output_dir: Path, *, template=DEFAULT_TEMPLATE,
                 atlas=DEFAULT_ATLAS, transform="SyNQuick", seed=42,
                 skip=False, overwrite=False, reg_options=None) -> dict:
    import ants
    import numpy as np
    source, output_dir = Path(source).resolve(), Path(output_dir)
    template, atlas = Path(template).resolve(), Path(atlas).resolve()
    for path in (source, template):
        validate_image(path)
    atlas_geometry = validate_image(atlas, labels=True)
    if transform not in TRANSFORMS:
        raise ValueError(f"Unknown transform: {transform}")
    expected = signature("register_aal", [source, template, atlas],
        {"transform_alias": transform, "ants_transform": TRANSFORMS[transform], "seed": seed,
         "registration_options": reg_options or {}, "label_interpolation": "nearestNeighbor"})
    # One private directory per source; transformations never share prefixes.
    manifest = output_dir / "registration_manifest.json"
    paths = {"brain_mni": output_dir / "brain_mni.nii.gz", "aal_mni": output_dir / "aal_mni.nii.gz",
             "aal_native": output_dir / "aal_native.nii.gz", "qc_png": output_dir / "qc.png",
             "transforms_json": output_dir / "transforms.json", "qc_json": output_dir / "qc.json"}
    old_transforms = list((output_dir / "transforms").glob("to_mni_*"))
    if prepare_stage(manifest, expected, skip, overwrite, list(paths.values()) + old_transforms):
        return {"source": str(source), "status": "skipped", "directory": str(output_dir)}
    output_dir.mkdir(parents=True, exist_ok=True)
    transform_dir = output_dir / "transforms"
    transform_dir.mkdir(exist_ok=True)
    # A previous SyN -> new Rigid overwrite must not leave Warp files that ANTs
    # can discover via the shared prefix and accidentally return as new transforms.
    for path in transform_dir.glob("to_mni_*"):
        if path.is_file():
            path.unlink()
    fixed, moving, aal = [ants.image_read(str(p)).clone("float") for p in (template, source, atlas)]
    # ANTsPy 0.6.3 reads the seed from its global config, not a random_seed kwarg.
    # Keep the requested thread count; do not claim bitwise deterministic threading.
    ants.config.set_ants_deterministic(on=False, seed_value=seed)
    result = ants.registration(fixed=fixed, moving=moving, type_of_transform=TRANSFORMS[transform],
        outprefix=str(transform_dir / "to_mni_"), verbose=False, **(reg_options or {}))
    fwd, inv = result["fwdtransforms"], result["invtransforms"]
    if not fwd or not inv or not all(Path(p).is_file() for p in fwd + inv):
        raise ValueError("Registration did not persist all forward/inverse transform files.")
    warped = result["warpedmovout"]
    if not ants.image_physical_space_consistency(fixed, warped):
        raise ValueError("Registered MRI does not share the template grid.")
    # Atlas already lives in MNI physical coordinates: identity-resample, do NOT warp twice.
    aal_mni = ants.resample_image_to_target(aal, fixed, interp_type="nearestNeighbor")
    aal_native = ants.apply_transforms(fixed=moving, moving=aal, transformlist=inv,
        whichtoinvert=inverse_flags(inv), interpolator="nearestNeighbor", verbose=False)
    legal = set(atlas_geometry["labels"] + [0])
    for name, image in (("brain_mni", warped), ("aal_mni", aal_mni), ("aal_native", aal_native)):
        if name.startswith("aal"):
            values = image.numpy()
            if not np.allclose(values, np.rint(values), atol=1e-5) or not set(np.unique(values).astype(int)).issubset(legal):
                raise ValueError("Label resampling introduced fractional or unexpected labels.")
        ants.image_write(image, str(paths[name]))
        validate_image(paths[name], labels=name.startswith("aal"))
    if not ants.image_physical_space_consistency(moving, aal_native):
        raise ValueError("Native AAL is not aligned with the input MRI grid.")
    transform_record = {"direction": "native_T1_to_MNI", "forward": [
        {"path": str(Path(p).relative_to(output_dir)), "invert": False} for p in fwd], "inverse": [
        {"path": str(Path(p).relative_to(output_dir)), "invert": inv_flag}
        for p, inv_flag in zip(inv, inverse_flags(inv))]}
    write_json(paths["transforms_json"], transform_record)
    x, y = fixed.numpy(), warped.numpy()
    mask_ref, mask_mov = x != 0, y > 0
    overlap = mask_ref & mask_mov
    denom = int(mask_ref.sum() + mask_mov.sum())
    corr = float(np.corrcoef(x[overlap], y[overlap])[0, 1]) if overlap.sum() > 10 else None
    qc = {"template_shape": list(fixed.shape), "native_shape": list(moving.shape),
          "brain_support_dice": float(2 * overlap.sum() / denom) if denom else 0,
          "intensity_correlation_in_overlap": corr if corr is None or np.isfinite(corr) else None,
          "native_label_count": int(len(np.unique(aal_native.numpy())) - 1),
          "manual_review_required": True,
          "note": "These metrics are sanity checks, not automatic anatomical quality approval."}
    write_json(paths["qc_json"], qc)
    qc_plot(template, paths["brain_mni"], paths["aal_mni"], paths["qc_png"])
    transforms = sorted(set(map(Path, fwd + inv)))
    finish_manifest(manifest, expected, list(paths.values()) + transforms, qc=qc,
                    source_geometry=validate_image(source), template_geometry=validate_image(template))
    return {"source": str(source), "status": "complete", "directory": str(output_dir), "qc": qc}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-i", "--input", type=Path, required=True)
    parser.add_argument("-o", "--output", type=Path, required=True)
    parser.add_argument("--template", type=Path, default=DEFAULT_TEMPLATE)
    parser.add_argument("--aal-atlas", type=Path, default=DEFAULT_ATLAS)
    parser.add_argument("--transform", choices=tuple(TRANSFORMS), default="SyNQuick")
    parser.add_argument("--pattern", default="*_brain.nii.gz")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    configure_runtime(args.threads)
    protect_output(args.input, args.output)
    for source in find_images(args.input, args.pattern):
        parent = output_parent(source, args.input, args.output) / stem(source)
        print(register_one(source, parent, template=args.template, atlas=args.aal_atlas,
            transform=args.transform, seed=args.seed, skip=args.skip_existing, overwrite=args.overwrite), flush=True)


if __name__ == "__main__":
    main()
