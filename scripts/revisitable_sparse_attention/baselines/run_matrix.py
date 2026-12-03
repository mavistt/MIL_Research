"""Run the Phase 2B baseline matrix sequentially and preserve per-run logs."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


def _complete(path: Path) -> bool:
    required = ("checkpoint_best.pt", "training_history.csv", "metrics_val_wsi_final.json", "metrics_val_patient_final.json", "run_metadata.json")
    return all((path / name).exists() for name in required)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--config-root", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    root = args.project_root.resolve()
    config_root = args.config_root if args.config_root.is_absolute() else root / args.config_root
    logs = root / "reports/revisitable_sparse_attention/phase2b_artifacts/training_logs"
    logs.mkdir(parents=True, exist_ok=True)
    status_path = root / "reports/revisitable_sparse_attention/phase2b_artifacts/training_matrix_status.json"
    status = []
    train_script = root / "scripts/revisitable_sparse_attention/baselines/train.py"
    for config_path in sorted(config_root.glob("*.yaml")):
        cfg_name = config_path.stem
        task = cfg_name.split("_", 1)[0]
        baseline = cfg_name.split("_", 1)[1]
        for seed in args.seeds:
            output = root / "outputs/revisitable_sparse_attention" / task / baseline / f"seed_{seed}"
            log_path = logs / f"{task}_{baseline}_seed_{seed}.log"
            record = {"task": task, "baseline": baseline, "seed": seed, "output": str(output), "log": str(log_path), "started_at": datetime.now(timezone.utc).isoformat()}
            if _complete(output):
                record["status"] = "skipped_complete"
                status.append(record)
                print(record, flush=True)
                continue
            if output.exists() and any(output.iterdir()):
                record["status"] = "blocked_nonempty_partial_output"
                status.append(record)
                print(record, flush=True)
                continue
            command = [sys.executable, str(train_script), "--project-root", str(root), "--config", str(config_path), "--seed", str(seed), "--output-dir", str(output)]
            print({**record, "status": "started"}, flush=True)
            with log_path.open("w", encoding="utf-8") as handle:
                result = subprocess.run(command, cwd=root, stdout=handle, stderr=subprocess.STDOUT, env={**dict(__import__("os").environ), "PYTHONPATH": str(root), "CUDA_VISIBLE_DEVICES": args.device.split(":")[-1] if args.device.startswith("cuda:") else ""})
            record.update({"status": "completed" if result.returncode == 0 else "failed", "returncode": result.returncode, "finished_at": datetime.now(timezone.utc).isoformat()})
            status.append(record)
            status_path.write_text(json.dumps(status, indent=2), encoding="utf-8")
            print(record, flush=True)
    status_path.write_text(json.dumps(status, indent=2), encoding="utf-8")
    print(f"status={status_path}", flush=True)


if __name__ == "__main__":
    main()
