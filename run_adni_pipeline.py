#!/usr/bin/env python3
"""DICOM -> NIfTI -> N4/brain extraction -> ANTs MNI registration -> AAL."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from pipeline_common import ROOT, configure_runtime, input_inventory, protect_output, verify_assets, versions, write_json


def build_commands(args) -> list[list[str]]:
    start = {"dicom": 0, "nifti": 1, "brain": 2}[args.start_from]
    stop = {"nifti": 0, "brain": 1, "register": 2}[args.stop_after]
    if stop < start:
        raise ValueError("--stop-after is earlier than the work required by --start-from")
    output, commands = args.output.resolve(), []
    common = ["--threads", str(args.threads)]
    if args.skip_existing:
        common += ["--skip-existing"]
    if args.overwrite:
        common += ["--overwrite"]
    nifti = args.input.resolve() if args.start_from == "nifti" else output / "01_nifti"
    brain = args.input.resolve() if args.start_from == "brain" else output / "02_brain"
    if start == 0:
        commands.append([sys.executable, str(ROOT / "dicom_to_nifti.py"), "-i", str(args.input.resolve()),
            "-o", str(nifti), "--backend", args.dcm_backend, *common])
    if start <= 1 <= stop:
        command = [sys.executable, str(ROOT / "brain_extract.py"), "-i", str(nifti), "-o", str(brain),
                   "--method", args.skull_method, "--threshold", str(args.threshold), *common]
        if args.no_n4:
            command.append("--no-n4")
        if args.mask_root:
            command += ["--mask-root", str(args.mask_root.resolve())]
        if args.mask:
            command += ["--mask", str(args.mask.resolve())]
        commands.append(command)
    if start <= 2 <= stop:
        command = [sys.executable, str(ROOT / "register_aal.py"), "-i", str(brain), "-o", str(output / "03_registered_aal"),
            "--transform", args.transform, "--seed", str(args.seed), *common]
        if args.template:
            command += ["--template", str(args.template.resolve())]
        if args.aal_atlas:
            command += ["--aal-atlas", str(args.aal_atlas.resolve())]
        commands.append(command)
    return commands


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-i", "--input", type=Path)
    parser.add_argument("-o", "--output", type=Path)
    parser.add_argument("--start-from", choices=("dicom", "nifti", "brain"), default="dicom",
                        help="Input type: dicom=raw DICOM; nifti=unstripped T1; brain=already skull-stripped T1")
    parser.add_argument("--stop-after", choices=("nifti", "brain", "register"), default="register")
    parser.add_argument("--dcm-backend", choices=("auto", "dcm2niix", "dicom2nifti"), default="auto")
    parser.add_argument("--t1-only", action="store_true", help="Compatibility option; DICOM selection is T1-only by default")
    parser.add_argument("--skull-method", choices=("ants", "mask", "none"), default="ants")
    parser.add_argument("--mask-root", type=Path)
    parser.add_argument("--mask", type=Path)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--no-n4", action="store_true")
    parser.add_argument("--transform", choices=("Rigid", "Affine", "SyNQuick", "SyN"), default="SyNQuick")
    parser.add_argument("--template", type=Path)
    parser.add_argument("--aal-atlas", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--workers", type=int, default=1,
                        help="Only 1 is supported in this audited package; avoids TensorFlow worker duplication")
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--check-only", action="store_true", help="Verify bundled files and dependencies; no image processing")
    parser.add_argument("--dry-run", action="store_true", help="Print stage commands; do not process or create output")
    args = parser.parse_args()
    configure_runtime(args.threads)
    if args.workers != 1:
        parser.error("This package deliberately uses --workers 1. Set --threads for CPU parallelism within ANTs.")
    if args.check_only:
        assets = verify_assets()
        import ants, nibabel
        result = {"status": "complete", "assets_verified": len(assets), "versions": versions(),
                  "brain_extraction_available": versions()["antspynet"] is not None}
        if not result["brain_extraction_available"]:
            raise SystemExit("ANTsPyNet missing. Install requirements-brain.txt for the default full pipeline.")
        import tensorflow as tf
        tf.config.set_visible_devices([], "GPU")
        import antspynet
        from pipeline_common import validate_image, ASSETS
        result["template"] = validate_image(ASSETS / "MNI152_T1_1mm_Brain.nii.gz")
        result["atlas"] = validate_image(ASSETS / "AAL" / "ROI_MNI_V4.nii", labels=True)
        print(json.dumps(result, indent=2))
        return
    if args.input is None or args.output is None:
        parser.error("-i/--input and -o/--output are required")
    if not args.input.exists():
        parser.error("Input does not exist")
    protect_output(args.input, args.output)
    if not 0 < args.threshold < 1:
        parser.error("--threshold must lie in (0, 1)")
    commands = build_commands(args)
    if args.dry_run:
        print(json.dumps(commands, indent=2))
        return
    verify_assets()
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = args.output / "pipeline_manifest.json"
    inventory = input_inventory(args.input)
    if manifest.exists():
        previous = json.loads(manifest.read_text(encoding="utf-8"))
        if previous.get("input") != str(args.input.resolve()) or previous.get("input_inventory") != inventory:
            raise ValueError("Input dataset/file inventory changed. Use a new output directory to avoid mixing stale cases.")
    elif any(args.output.iterdir()):
        raise ValueError("Nonempty output has no pipeline manifest. Use a new empty output directory.")
    state = {"status": "running", "started_utc": datetime.now(timezone.utc).isoformat(),
             "input": str(args.input.resolve()), "output": str(args.output.resolve()),
             "input_inventory": inventory,
             "options": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
             "versions": versions(), "stages": []}
    write_json(manifest, state)
    try:
        for command in commands:
            stage_name = Path(command[1]).stem
            state["current_stage"] = stage_name
            write_json(manifest, state)
            print(f"Running {stage_name}", flush=True)
            log = args.output / f"{stage_name}.log"
            with log.open("a", encoding="utf-8") as stream:
                process = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT)
            state["stages"].append({"name": stage_name, "returncode": process.returncode, "log": log.name})
            if process.returncode:
                raise RuntimeError(f"{stage_name} failed (exit {process.returncode}); see {log}")
        state["status"] = "complete"
        state["finished_utc"] = datetime.now(timezone.utc).isoformat()
    except BaseException as error:
        state["status"] = "failed"
        state["error"] = str(error)
        write_json(manifest, state)
        raise
    write_json(manifest, state)
    print(f"Pipeline complete. Outputs: {args.output}", flush=True)


if __name__ == "__main__":
    main()
