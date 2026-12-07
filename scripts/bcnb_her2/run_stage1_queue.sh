#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PY="${PYTHON:-/data2/lyt/WSI-MIL-ReSA-MIL/.venv/bin/python}"
GPU="${CUDA_VISIBLE_DEVICES:-2}"
LOG_ROOT="$ROOT/logs/bcnb_her2"
mkdir -p "$LOG_ROOT"

run_one() {
  local model="$1" seed="$2" config="$3"
  local out="$ROOT/outputs/bcnb_her2_conch_v1/${model}/seed${seed}"
  local log="$LOG_ROOT/${model}_seed${seed}.log"
  echo "START model=${model} seed=${seed} gpu=${GPU} output=${out}" | tee "$log"
  CUDA_VISIBLE_DEVICES="$GPU" PYTHONPATH="$ROOT" "$PY" "$ROOT/scripts/bcnb_her2/${4}" \
    --project-root "$ROOT" --config "$ROOT/$config" --seed "$seed" --output-dir "$out" \
    >>"$log" 2>&1
  echo "DONE model=${model} seed=${seed}" | tee -a "$log"
}

run_one resa_v0 42 configs/experiments/bcnb_her2/resa_v0.yaml train_resav0.py
run_one resa_v0 123 configs/experiments/bcnb_her2/resa_v0.yaml train_resav0.py
run_one abmil 42 configs/experiments/bcnb_her2/abmil.yaml train_baseline.py
run_one abmil 123 configs/experiments/bcnb_her2/abmil.yaml train_baseline.py
run_one clam_sb 42 configs/experiments/bcnb_her2/clam_sb.yaml train_baseline.py
run_one clam_sb 123 configs/experiments/bcnb_her2/clam_sb.yaml train_baseline.py
