#!/usr/bin/env bash
set -u

ROOT=/data2/lyt/WSI-MIL-ReSA-MIL/bracs-conch-v15
VENV=/data2/lyt/WSI-MIL-ReSA-MIL/.venv/bin/python
LOG_ROOT="$ROOT/logs/bracs_conch_v15/formal"
OUT_ROOT="$ROOT/outputs/formal/bracs_conch_v15"
mkdir -p "$LOG_ROOT" "$OUT_ROOT"

MODEL="$1"
CONFIG="$2"
TRAIN_MODULE="$3"
GPU="$4"

cd "$ROOT"
export CUDA_VISIBLE_DEVICES="$GPU"
echo "launcher_started model=$MODEL gpu=$GPU pid=$$ utc=$(date -u +%FT%TZ)" | tee "$LOG_ROOT/${MODEL}.launcher.log"

for SEED in 42 123; do
  OUT="$OUT_ROOT/$MODEL/seed${SEED}"
  TRAIN_LOG="$LOG_ROOT/${MODEL}.seed${SEED}.train.log"
  EVAL_LOG="$LOG_ROOT/${MODEL}.seed${SEED}.eval.log"
  mkdir -p "$OUT"
  echo "train_started model=$MODEL seed=$SEED gpu=$GPU utc=$(date -u +%FT%TZ)" | tee "$TRAIN_LOG"
  "$VENV" -u -m "$TRAIN_MODULE" \
    --project-root . \
    --config "$CONFIG" \
    --seed "$SEED" \
    --output-dir "$OUT" \
    >> "$TRAIN_LOG" 2>&1
  TRAIN_RC=$?
  echo "train_finished model=$MODEL seed=$SEED rc=$TRAIN_RC utc=$(date -u +%FT%TZ)" | tee -a "$TRAIN_LOG"
  if [[ -f "$OUT/checkpoint_best.pt" ]]; then
    echo "eval_started model=$MODEL seed=$SEED gpu=$GPU utc=$(date -u +%FT%TZ)" | tee "$EVAL_LOG"
    "$VENV" -u -m scripts.bracs_conch_v15.evaluate \
      --project-root . \
      --config "$CONFIG" \
      --checkpoint "$OUT/checkpoint_best.pt" \
      --output-dir "$OUT/test_eval" \
      --device cuda:0 \
      >> "$EVAL_LOG" 2>&1
    EVAL_RC=$?
    echo "eval_finished model=$MODEL seed=$SEED rc=$EVAL_RC utc=$(date -u +%FT%TZ)" | tee -a "$EVAL_LOG"
  else
    echo "eval_skipped model=$MODEL seed=$SEED reason=missing_checkpoint" | tee "$EVAL_LOG"
  fi
done

echo "launcher_finished model=$MODEL gpu=$GPU utc=$(date -u +%FT%TZ)" | tee -a "$LOG_ROOT/${MODEL}.launcher.log"
