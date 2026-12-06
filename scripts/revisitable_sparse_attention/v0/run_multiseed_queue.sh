#!/usr/bin/env bash
set -u -o pipefail

ROOT="${ROOT:-/data2/lyt/WSI-MIL-ReSA-MIL-v0-multiseed-crossdataset}"
GPU="${1:?usage: run_v0_multiseed_queue.sh GPU_INDEX [QUEUE_FILE]}"
QUEUE_FILE="${2:-$ROOT/reports/revisitable_sparse_attention/v0_multiseed_crossdataset/task_queue.tsv}"
PY="${PY:-/data2/lyt/WSI-MIL-ReSA-MIL/.venv/bin/python}"
LOG_DIR="$ROOT/reports/revisitable_sparse_attention/v0_multiseed_crossdataset/logs"
mkdir -p "$LOG_DIR"
LOG_FILE="$LOG_DIR/queue_gpu${GPU}.log"
exec >>"$LOG_FILE" 2>&1

echo "QUEUE_START $(date -Is) gpu=$GPU root=$ROOT queue=$QUEUE_FILE"
while IFS=$'\t' read -r task_id dataset model seed config; do
  [[ -z "${task_id:-}" || "$task_id" == "task_id" || "$task_id" == \#* ]] && continue
  output="$ROOT/outputs/revisitable_sparse_attention/v0_multiseed_crossdataset/${dataset,,}/${model}_seed${seed}"
  if [[ -f "$output/run_metadata.json" && -f "$output/checkpoint_best.pt" ]]; then
    echo "SKIP_COMPLETED $(date -Is) task=$task_id output=$output"
    continue
  fi
  if [[ -f "$output/checkpoint_latest.pt" ]]; then
    echo "HALT_RESUME_REQUIRED $(date -Is) task=$task_id output=$output latest=$output/checkpoint_latest.pt"
    exit 2
  fi
  mkdir -p "$output"
  echo "RUN_START $(date -Is) task=$task_id dataset=$dataset model=$model seed=$seed config=$config output=$output"
  CUDA_VISIBLE_DEVICES="$GPU" PYTHONPATH="$ROOT" "$PY" "$ROOT/scripts/revisitable_sparse_attention/phase2b2_preflight/run_formal.py" \
    --model "$model" --project-root "$ROOT" --config "$ROOT/$config" --seed "$seed" --output-dir "$output"
  rc=$?
  if [[ "$rc" -ne 0 ]]; then
    echo "RUN_FAILED $(date -Is) task=$task_id exit=$rc"
    exit "$rc"
  fi
  if [[ ! -f "$output/run_metadata.json" || ! -f "$output/checkpoint_best.pt" || ! -f "$output/checkpoint_latest.pt" ]]; then
    echo "RUN_INCOMPLETE $(date -Is) task=$task_id output=$output"
    exit 3
  fi
  echo "RUN_COMPLETE $(date -Is) task=$task_id output=$output"
done < "$QUEUE_FILE"
echo "QUEUE_COMPLETE $(date -Is) gpu=$GPU"
