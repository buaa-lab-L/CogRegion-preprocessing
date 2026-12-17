#!/usr/bin/env python3
"""T1 NIfTI -> optional N4 -> ANTsPyNet T1 brain probability -> masked MRI."""
from __future__ import annotations

import argparse
from pathlib import Path

from pipeline_common import (ASSETS, configure_runtime, find_images, finish_manifest,
    output_parent, prepare_stage, protect_output, signature, stem, validate_image)

_TF_CONFIGURED = False


def probability_to_mask(probability, threshold=0.5):
    import numpy as np
    from scipy import ndimage
    data = np.asarray(probability, dtype=float)
    if not np.isfinite(data).all() or data.min() < -1e-5 or data.max() > 1.00001:
        raise ValueError("Brain extraction must return a probability map in [0, 1].")
    components, count = ndimage.label(data >= threshold)
    if not count:
        raise ValueError("Brain mask is empty.")
    sizes = np.bincount(components.ravel())
    sizes[0] = 0
    return ndimage.binary_fill_holes(components == sizes.argmax()).astype("uint8")


def extract_one(source: Path, output_dir: Path, *, method="ants", mask_path=None,
                do_n4=True, threshold=0.5, skip=False, overwrite=False) -> dict:
    import ants
    import numpy as np
    source, output_dir = Path(source).resolve(), Path(output_dir)
    validate_image(source)
    paths = {key: output_dir / f"{stem(source)}_{suffix}.nii.gz" for key, suffix in
             (("n4", "n4"), ("brain", "brain"), ("mask", "brain_mask"), ("probability", "brain_probability"))}
    assets = [ASSETS / "ANTsXNet" / "brainExtractionRobustT1.h5", ASSETS / "ANTsXNet" / "S_template3.nii.gz"]
    sources = [source] + (assets if method == "ants" else [])
    if method == "mask":
        if mask_path is None:
            raise ValueError("--method mask requires --mask-root (or --mask for a single file).")
        sources.append(Path(mask_path).resolve())
    expected = signature("brain_extract", sources, {"method": method, "n4": do_n4,
                          "probability_threshold": threshold, "cleanup": "largest-component+fill-holes"})
    manifest = output_dir / f"{stem(source)}_brain_manifest.json"
    if prepare_stage(manifest, expected, skip, overwrite, list(paths.values())):
        return {"source": str(source), "status": "skipped", "brain": str(paths["brain"])}
    output_dir.mkdir(parents=True, exist_ok=True)
    image = ants.image_read(str(source)).clone("float")
    supplied_mask = None
    if method == "mask":
        validate_image(Path(mask_path), labels=True)
        supplied_mask = ants.image_read(str(mask_path))
        if not ants.image_physical_space_consistency(image, supplied_mask):
            raise ValueError("Supplied mask does not share the input MRI grid/physical space.")
        vals = np.unique(supplied_mask.numpy())
        if not set(vals).issubset({0, 1}):
            raise ValueError("Supplied mask must be binary 0/1, not a parcellation.")
    corrected = ants.n4_bias_field_correction(image, mask=supplied_mask, shrink_factor=4,
        convergence={"iters": [50, 50, 50, 50], "tol": 1e-7}, spline_param=200) if do_n4 else image
    if method == "ants":
        global _TF_CONFIGURED
        import tensorflow as tf
        if not _TF_CONFIGURED:
            tf.config.set_visible_devices([], "GPU")
            tf.config.threading.set_intra_op_parallelism_threads(int(__import__("os").environ.get("OMP_NUM_THREADS", "2")))
            tf.config.threading.set_inter_op_parallelism_threads(1)
            _TF_CONFIGURED = True
        import antspynet
        tf.keras.backend.clear_session()
        antspynet.set_antsxnet_cache_directory(str(ASSETS / "ANTsXNet"))
        probability = antspynet.brain_extraction(corrected, modality="t1", verbose=False)
        tf.keras.backend.clear_session()
        # ANTsPyNet returns a PROBABILITY MASK, never a brain-extracted T1.
        if not ants.image_physical_space_consistency(corrected, probability):
            raise ValueError("Brain probability is not on the native MRI grid.")
        mask_data = probability_to_mask(probability.numpy(), threshold)
    elif method == "mask":
        probability = supplied_mask.clone("float")
        mask_data = supplied_mask.numpy().astype("uint8")
    elif method == "none":
        # Explicit opt-in for images which are already skull stripped.
        mask_data = (corrected.numpy() != 0).astype("uint8")
        probability = corrected.new_image_like(mask_data.astype("float32"))
    else:
        raise ValueError(f"Unknown skull stripping method: {method}")
    mask_image = corrected.new_image_like(mask_data.astype("float32"))
    brain = corrected * mask_image
    if not np.any(brain.numpy()):
        raise ValueError("Brain-extracted MRI is empty.")
    for key, image_out in (("n4", corrected), ("brain", brain), ("mask", mask_image), ("probability", probability)):
        ants.image_write(image_out, str(paths[key]))
        validate_image(paths[key], labels=(key == "mask"))
    finish_manifest(manifest, expected, list(paths.values()), source_geometry=validate_image(source),
                    brain_voxels=int(np.count_nonzero(mask_data)))
    return {"source": str(source), "status": "complete", "brain": str(paths["brain"])}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-i", "--input", type=Path, required=True)
    parser.add_argument("-o", "--output", type=Path, required=True)
    parser.add_argument("--method", choices=("ants", "mask", "none"), default="ants")
    parser.add_argument("--mask-root", type=Path, help="Mirrored tree with <input_stem>_mask.nii.gz files")
    parser.add_argument("--mask", type=Path, help="Binary native-space mask, single-file input only")
    parser.add_argument("--no-n4", action="store_true")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    configure_runtime(args.threads)
    protect_output(args.input, args.output)
    if not 0 < args.threshold < 1:
        parser.error("--threshold must be between 0 and 1")
    if args.mask and not args.input.is_file():
        parser.error("--mask requires a single input file")
    for source in find_images(args.input):
        mask = args.mask
        if args.method == "mask" and mask is None and args.mask_root:
            relative = source.relative_to(args.input) if args.input.is_dir() else Path(source.name)
            mask = args.mask_root / relative.parent / f"{stem(source)}_mask.nii.gz"
        print(extract_one(source, output_parent(source, args.input, args.output), method=args.method,
            mask_path=mask, do_n4=not args.no_n4, threshold=args.threshold,
            skip=args.skip_existing, overwrite=args.overwrite), flush=True)


if __name__ == "__main__":
    main()
