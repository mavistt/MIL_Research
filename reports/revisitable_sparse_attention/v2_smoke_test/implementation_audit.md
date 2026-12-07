# ReSA-MIL V2 implementation audit

## Files added

- `src/models/revisitable_sparse_attention/v2/__init__.py`
- `src/models/revisitable_sparse_attention/v2/attention.py`
- `src/models/revisitable_sparse_attention/v2/models.py`
- `tests/revisitable_sparse_attention/v2/test_resa_v2.py`
- `scripts/revisitable_sparse_attention/v2/smoke.py`
- `scripts/revisitable_sparse_attention/v2/train.py`
- `scripts/revisitable_sparse_attention/v2/max_bag_gate.py`
- `configs/experiments/revisitable_sparse_attention/v2/nsclc_v2_history.yaml`
- `configs/experiments/revisitable_sparse_attention/v2/nsclc_v2_history_full.yaml`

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
| Formal training lifecycle | `train.py` supports Adam, 30 epochs, patience 8, best/latest checkpoints, resume, WSI/Patient predictions, and per-epoch history diagnostics |
| Maximum Bag gate | `max_bag_gate.py` loads the complete largest Train Bag and has no truncation path |

The shared feature root is configured as
`/data2/lyt/WSI-MIL-ReSA-MIL/data/external/uni2h_features`; the HDF5 files are
not copied. The base repository's V0 and V1 paths were not edited. Formal
three-seed training has not started while all GPUs are occupied by existing
workloads. Test split read and BCNB download were not performed.
