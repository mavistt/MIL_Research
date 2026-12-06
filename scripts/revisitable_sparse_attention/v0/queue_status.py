"""Write an inspectable status snapshot for the v0 formal task queue."""

from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime, timezone
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--queue", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.project_root.resolve()
    queue = (root / args.queue).resolve()
    rows = []
    with queue.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            output = root / "outputs/revisitable_sparse_attention/v0_multiseed_crossdataset" / row["dataset"].lower() / f"{row['model']}_seed{row['seed']}"
            if (output / "run_metadata.json").is_file() and (output / "checkpoint_best.pt").is_file():
                status = "completed"
            elif (output / "checkpoint_latest.pt").is_file():
                status = "partial_or_resume_required"
            elif (output / "resolved_config.json").is_file():
                status = "started"
            else:
                status = "pending"
            rows.append({**row, "status": status, "output": str(output)})
    counts = {}
    for row in rows:
        counts[row["status"]] = counts.get(row["status"], 0) + 1
    payload = {"generated_at": datetime.now(timezone.utc).isoformat(), "counts": counts, "tasks": rows}
    output = (root / args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
