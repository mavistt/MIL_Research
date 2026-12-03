"""Unified, explicit entry point for the four Phase 2B formal models."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=("abmil", "clam_sb", "dense_transformer", "resa_v0"), required=True)
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-train-wsis", type=int, default=0)
    parser.add_argument("--max-val-wsis", type=int, default=0)
    parser.add_argument("--resume", type=Path, default=None)
    args = parser.parse_args()
    script = (args.project_root / ("scripts/revisitable_sparse_attention/baselines/train.py" if args.model in {"abmil", "clam_sb"} else "scripts/revisitable_sparse_attention/v0/train_pilot.py")).resolve()
    command = [sys.executable, str(script), "--project-root", str(args.project_root), "--config", str(args.config), "--seed", str(args.seed), "--output-dir", str(args.output_dir), "--max-train-wsis", str(args.max_train_wsis), "--max-val-wsis", str(args.max_val_wsis)]
    if args.resume is not None:
        command.extend(["--resume", str(args.resume)])
    raise SystemExit(subprocess.run(command, cwd=args.project_root, check=False).returncode)


if __name__ == "__main__":
    main()
