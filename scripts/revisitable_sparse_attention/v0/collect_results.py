"""Copy compact completed-run artifacts into the Git-tracked v0 report tree."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path


KEEP_SUFFIXES = {".json", ".csv", ".md"}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    root = args.project_root.resolve()
    source_root = root / "outputs/revisitable_sparse_attention/v0_multiseed_crossdataset"
    target_root = (root / args.output_dir).resolve()
    copied = []
    for source in sorted(source_root.glob("*/*")):
        if not source.is_dir() or not (source / "run_metadata.json").is_file():
            continue
        target = target_root / source.parent.name / source.name
        target.mkdir(parents=True, exist_ok=True)
        for path in source.iterdir():
            if path.is_file() and path.suffix in KEEP_SUFFIXES and path.name != "resolved_config.json":
                destination = target / path.name
                shutil.copy2(path, destination)
                copied.append(str(destination))
    print(f"copied={len(copied)}")


if __name__ == "__main__":
    main()
