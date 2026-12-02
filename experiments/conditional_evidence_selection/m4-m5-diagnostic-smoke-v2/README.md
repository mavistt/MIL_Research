# M4/M5 Diagnostic Smoke Attempt

Attempt ID: m4-m5-diagnostic-smoke-v2

This attempt is deliberately isolated from all existing baseline code and
outputs. It uses the existing Gated-ABMIL checkpoints as a frozen Teacher and
reads only the validation partition.

The diagnostic computes exact Gated-ABMIL leave-one-out probabilities from the
TorchMIL AttentionPool formula, then validates randomly sampled patches against
actual forward passes. M4 computes the removal impact once on the full bag.
M5 recomputes the exact impact after each removal batch. The only intended
difference between M4 and M5 is this recomputation.

Smoke command:

python experiments/conditional_evidence_selection/m4-m5-diagnostic-smoke-v2/diagnostic.py \
  --project-root . \
  --config configs/experiments/abmil_gated.yaml \
  --checkpoint /data2/lyt/WSI-MIL-Resarch/outputs/camelyon16_uni/gated_abmil/seed_0/checkpoint_best.pt \
  --partition val \
  --max-wsis 8 \
  --seed 0 \
  --output-dir experiments/conditional_evidence_selection/m4-m5-diagnostic-smoke-v2/outputs/val_seed_0_n8_sync_timing

The script refuses test as a selection partition and refuses to reuse a
non-empty output directory. XML/Mask lesion metrics are intentionally not
computed because the repository audit found no validated XML/Mask mapping.



