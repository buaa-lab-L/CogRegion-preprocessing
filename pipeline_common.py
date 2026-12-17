"""Shared validation/provenance helpers. No image data are sent over a network."""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / "assets"


def configure_runtime(threads: int = 2) -> None:
    if threads < 1:
        raise ValueError("threads must be positive")
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    for name in ("ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS", "OMP_NUM_THREADS",
                 "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "TF_NUM_INTRAOP_THREADS"):
        os.environ[name] = str(threads)
    os.environ["TF_NUM_INTEROP_THREADS"] = "1"
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".runtime" / "matplotlib"))
    os.environ.setdefault("KERAS_HOME", str(ROOT / ".runtime" / "keras"))
    os.environ.setdefault("XDG_CACHE_HOME", str(ROOT / ".runtime" / "cache"))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, data) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def versions() -> dict:
    result = {}
    for name in ("antspyx", "antspynet", "tensorflow", "nibabel", "numpy", "pydicom", "dicom2nifti"):
        try:
            result[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            result[name] = None
    return result


def stem(path: Path) -> str:
    name = Path(path).name
    if name.endswith(".nii.gz"):
        return name[:-7]
    if name.endswith(".nii"):
        return name[:-4]
    raise ValueError(f"Not a NIfTI file: {path}")


def validate_image(path: Path, *, labels: bool = False) -> dict:
    import nibabel as nib
    import numpy as np
    image = nib.load(str(path))
    if len(image.shape) != 3 or min(image.shape) < 2:
        raise ValueError(f"Expected a 3-D image, got {image.shape}: {path}")
    if not np.isfinite(image.affine).all() or abs(np.linalg.det(image.affine[:3, :3])) < 1e-10:
        raise ValueError(f"Invalid physical geometry: {path}")
    q, qc = image.get_qform(coded=True)
    s, sc = image.get_sform(coded=True)
    if qc and sc and not np.allclose(q, s, atol=1e-3):
        raise ValueError(f"Conflicting qform/sform; resolve before processing: {path}")
    values = image.get_fdata(dtype=np.float32)
    if not np.isfinite(values).all() or not np.any(values != 0):
        raise ValueError(f"Image is empty or contains NaN/Inf: {path}")
    if labels and (np.any(values < 0) or not np.allclose(values, np.rint(values), atol=1e-5)):
        raise ValueError(f"Atlas must contain nonnegative integer labels: {path}")
    return {"shape": list(image.shape), "spacing_mm": list(map(float, image.header.get_zooms())),
            "orientation": list(nib.aff2axcodes(image.affine)), "affine": image.affine.tolist(),
            "nonzero_voxels": int(np.count_nonzero(values)),
            "labels": list(map(int, np.unique(values))) if labels else None}


def find_images(root: Path, pattern: str = "*.nii*") -> list[Path]:
    root = Path(root).resolve()
    candidates = [root] if root.is_file() else sorted(root.rglob(pattern))
    result = []
    for path in candidates:
        if not path.name.endswith((".nii", ".nii.gz")) or not path.is_file():
            continue
        rel = path.relative_to(root) if root.is_dir() else Path(path.name)
        if any(part.startswith(".") for part in rel.parts):
            continue
        result.append(path)
    if not result:
        raise ValueError(f"No input NIfTI images match {pattern}: {root}")
    return result


def output_parent(path: Path, root: Path, output: Path) -> Path:
    root, path, output = Path(root).resolve(), Path(path).resolve(), Path(output).resolve()
    relative = path.parent.relative_to(root) if root.is_dir() else Path()
    return output / relative


def protect_output(input_path: Path, output: Path) -> None:
    source, target = Path(input_path).resolve(), Path(output).resolve()
    if target == source or (source.is_dir() and source in target.parents) or target in source.parents:
        raise ValueError("Input and output trees must be disjoint (no nested input/output).")


def input_inventory(source: Path) -> list[str]:
    """Detect added/removed inputs before reusing an entire pipeline output tree."""
    source = Path(source).resolve()
    if source.is_file():
        return [source.name]
    return sorted(str(p.relative_to(source)) for p in source.rglob("*") if p.is_file()
                  and not any(part.startswith(".") for part in p.relative_to(source).parts))


def signature(stage: str, sources: list[Path], settings: dict) -> dict:
    return {"stage": stage, "inputs": [{"path": str(p.resolve()), "sha256": sha256(p)} for p in sources],
            "settings": json.loads(json.dumps(settings)), "versions": versions(),
            "runtime": {"itk_threads": os.environ.get("ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS"),
                        "omp_threads": os.environ.get("OMP_NUM_THREADS"), "device": "CPU"},
            "code_sha256": {p.name: sha256(p) for p in sorted(ROOT.glob("*.py"))}}


def can_skip(manifest: Path, expected: dict) -> bool:
    try:
        old = json.loads(manifest.read_text(encoding="utf-8"))
        return old.get("status") == "complete" and old["signature"] == expected and all(
            (manifest.parent / item["path"]).is_file()
            and sha256(manifest.parent / item["path"]) == item["sha256"] for item in old["outputs"])
    except (OSError, ValueError, KeyError):
        return False


def finish_manifest(manifest: Path, expected: dict, outputs: list[Path], **extra) -> dict:
    record = {"status": "complete", "signature": expected, "outputs": [
        {"path": str(p.relative_to(manifest.parent)), "sha256": sha256(p), "bytes": p.stat().st_size}
        for p in outputs], **extra}
    write_json(manifest, record)
    return record


def verify_assets() -> list[dict]:
    lock = json.loads((ASSETS / "asset_manifest.json").read_text(encoding="utf-8"))
    for item in lock["files"]:
        path = ROOT / item["path"]
        if not path.is_file() or sha256(path) != item["sha256"]:
            raise ValueError(f"Missing or modified bundled asset: {path}")
    return lock["files"]


def prepare_stage(manifest: Path, expected: dict, skip: bool, overwrite: bool, outputs: list[Path]) -> bool:
    if skip and can_skip(manifest, expected):
        return True
    if not overwrite and (manifest.exists() or any(p.exists() for p in outputs)):
        raise FileExistsError(f"Existing/incomplete or changed output: {manifest.parent}. "
                              "Use a new output directory, or explicitly pass --overwrite.")
    manifest.unlink(missing_ok=True)
    return False
