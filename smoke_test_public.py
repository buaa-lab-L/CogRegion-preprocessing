#!/usr/bin/env python3
"""Run the default N4/ANTsPyNet/SyNQuick chain on a PUBLIC template, not a patient."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

from pipeline_common import ASSETS, ROOT, configure_runtime, verify_assets, versions, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    configure_runtime(args.threads)
    verify_assets()
    import ants
    output = args.output.resolve()
    if output.exists():
        parser.error("Use a new --output directory; this smoke test never overwrites.")
    output.mkdir(parents=True)
    # Public S_template3 is full-head MRI used by the upstream network; no ADNI MRI is read.
    source = ASSETS / "ANTsXNet" / "S_template3.nii.gz"
    small_template = output / "MNI152_test_2mm.nii.gz"
    template = ants.image_read(str(ASSETS / "MNI152_T1_1mm_Brain.nii.gz"))
    ants.image_write(ants.resample_image(template, (2, 2, 2), use_voxels=False, interp_type=0), str(small_template))
    command = [sys.executable, str(ROOT / "run_adni_pipeline.py"), "-i", str(source),
        "-o", str(output / "results"), "--start-from", "nifti", "--template", str(small_template),
        "--threads", str(args.threads)]
    start = time.monotonic()
    process = subprocess.run(command)
    report = {"status": "complete" if process.returncode == 0 else "failed", "returncode": process.returncode,
              "elapsed_seconds": round(time.monotonic() - start, 2), "versions": versions(),
              "input": "Public ANTsXNet S_template3; no participant data",
              "registration_reference": "Bundled MNI152 explicitly resampled to 2 mm for bounded CPU smoke test",
              "limitations": "Technical smoke test only, not a clinical skull-stripping or registration quality study."}
    write_json(output / "smoke_report.json", report)
    print(json.dumps(report, indent=2), flush=True)
    raise SystemExit(process.returncode)


if __name__ == "__main__":
    main()
