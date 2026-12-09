#!/usr/bin/env bash
set -euo pipefail

ROOT=/data2/lyt/WSI-MIL-ReSA-MIL-low-budget-training
PYTHON=/data2/lyt/WSI-MIL-ReSA-MIL/.venv/bin/python
CONFIG=$ROOT/configs/experiments/revisitable_sparse_attention/low_budget_training/bracs_v0_budget05_learned.yaml
OUTPUT=$ROOT/outputs/revisitable_sparse_attention/low_budget_training/learned_dynamic_independent/seed_42
LOG=$OUTPUT/train.log

mkdir -p "$OUTPUT"
if [ -e "$OUTPUT/experiment_status.json" ]; then
  echo "output already has a status file: $OUTPUT"
  exit 0
fi

while true; do
  # Shared-GPU gate: leave a conservative 12 GB of total free capacity and
  # only use a card whose current utilization is below 35%. This permits the
  # user's low-budget run to progress without killing or taking over another
  # user's active process.
  GPU=$(nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits | awk -F, '{gsub(/ /,"",$1); gsub(/ /,"",$2); gsub(/ /,"",$3); if ($2 < 12000 && $3 < 35) {print $1; exit}}')
  if [ -n "$GPU" ]; then
    echo "launching learned seed42 on physical GPU $GPU"
    cd "$ROOT"
    nohup env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$GPU" PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 PYTHONPATH="$ROOT" "$PYTHON" -u scripts/revisitable_sparse_attention/low_budget_training/train.py --project-root "$ROOT" --config "$CONFIG" --seed 42 --device cuda:0 --output-dir "$OUTPUT" > "$LOG" 2>&1 &
    echo "training_pid=$! physical_gpu=$GPU"
    exit 0
  fi
  echo "$(date -Is) no safe free GPU; waiting"
  sleep 60
done
