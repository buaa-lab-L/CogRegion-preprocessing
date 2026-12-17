"""Fetch or import only the five public reference resources listed in the manifest."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import tempfile
from urllib.request import Request, urlopen

from pipeline_common import ASSETS, ROOT, sha256, verify_assets


def check(path: Path, record: dict) -> None:
    if path.stat().st_size != record["bytes"] or sha256(path) != record["sha256"]:
        raise ValueError(f"Resource does not match the reference SHA-256: {record['path']}")


def acquire(record: dict, local: Path | None) -> None:
    destination = (ROOT / record["path"]).resolve()
    if not destination.is_relative_to(ASSETS.resolve()):
        raise ValueError("Expected a path under assets/")
    if destination.exists():
        check(destination, record)
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as temp:
        staged = Path(temp) / "download"
        if local is not None:
            shutil.copyfile(local, staged)
        else:
            url = record["source_url"]
            if not url.startswith("https://"):
                raise ValueError("Expected HTTPS")
            request = Request(url, headers={"User-Agent": "CogRegion-preprocessing"})
            with urlopen(request, timeout=90) as response, staged.open("wb") as out:
                shutil.copyfileobj(response, out)
        check(staged, record)
        staged.replace(destination)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--local-mni", type=Path, help="Use an existing MNI152 brain image instead of fetching it")
    source.add_argument("--local-assets", type=Path, help="Offline mode. Supply a directory with the assets/ layout")
    args = parser.parse_args()
    records = json.loads((ASSETS / "asset_manifest.json").read_text(encoding="utf-8"))["files"]
    for item in records:
        relative = Path(item["path"]).relative_to("assets")
        local = args.local_assets / relative if args.local_assets else None
        if args.local_mni and relative.name == "MNI152_T1_1mm_Brain.nii.gz":
            local = args.local_mni
        try:
            acquire(item, local)
        except (OSError, ValueError) as exc:
            raise SystemExit(f"Failed to prepare {relative}: {exc}. See README.md for local alternatives.") from exc
        print(f"Verified {relative}")
    verify_assets()


if __name__ == "__main__":
    main()
