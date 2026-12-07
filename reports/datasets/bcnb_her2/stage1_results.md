# BCNB-HER2 + CONCH v1 Stage-1 Results

All six requested stage-1 runs completed: ReSA v0, official ABMIL, and official CLAM-SB with seeds 42 and 123.

## Evaluation boundary

Only validation metrics are reported here. Test rows/features were not loaded or evaluated during stage-1 training. Test evaluation remains gated until the requested model set is frozen.

## Files

- `stage1_per_seed.csv`: raw per-seed validation metrics and provenance.
- `stage1_summary.csv`: mean and sample standard deviation across seeds.
- `predictions_val/`: best-validation WSI and patient predictions for each run.
- `feature_audit.json`, `manifest_audit.json`, `smoke_test.json`: data and execution gates.

## Protocol notes

- ReSA v0 inherited the frozen v0 protocol: 30 epoch cap, Adam, LR 1e-4, weight decay 1e-5, validation AUROC early stopping.
- ABMIL and CLAM-SB use their previously audited official implementations and inherited baseline-specific configs; CLAM-SB retains its instance-clustering loss.
- All models consume the same 512-D CONCH v1 CSV features and official WSI-level split membership.
- Raw features, clinical source files, split source JSONs, checkpoints, and logs are excluded from Git.
