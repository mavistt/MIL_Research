# ReSA-MIL V2 implementation audit

## Files added

- `src/models/revisitable_sparse_attention/v2/__init__.py`
- `src/models/revisitable_sparse_attention/v2/attention.py`
- `src/models/revisitable_sparse_attention/v2/models.py`
- `tests/revisitable_sparse_attention/v2/test_resa_v2.py`
- `scripts/revisitable_sparse_attention/v2/smoke.py`
- `configs/experiments/revisitable_sparse_attention/v2/nsclc_v2_history.yaml`

## Audit matrix

| Requirement | Evidence |
| --- | --- |
| V0-equivalent zero initialization | `test_v0_equivalence_with_zero_history_coefficients`; shared V0/V2 weight loader |
| Explicit score and mask history | `SelectionHistory`, `AttentionTrace.scores`, `AttentionTrace.selection_mask` |
| Per-WSI/head normalization | `normalize_history_scores` and zero-variance test |
| No hard previous Top-K restriction | reselection test selects patches absent from layer 1 |
| Per-head alpha/beta | `nn.Parameter(torch.zeros(heads))`, gradient/update test |
| Synchronous Q/K/V gather and scatter | attention contract test and V2 sparse attention implementation |
| CLS excluded from history | patch-only history shapes and alignment test |
| Strict checkpoint reload | `test_checkpoint_strict_reload_is_identical` |
| Real data isolation | smoke reads only `train` and `val`; `test_read: false` |

The base repository's V0 and V1 paths were not edited. No full training,
Test split read, BCNB download, or large checkpoint was performed.
