# ReSA-MIL v0 Ablation — Stage B0 Preflight

## Scope

This report records the isolated implementation and synthetic gate for the
architecture-ablation branch. No Test HDF5 or Test labels were read. No active
Phase 2C process was modified.

## Provenance

- Base commit: b8006d3d92aec9c00e7e3ba60d1a786ddd02f2f9
- Branch: research/resa-v0-ablation
- Worktree: /data2/lyt/WSI-MIL-ReSA-MIL-ablation
- Manifest: existing NSCLC seed-1234 manifest
- Existing ReSA checkpoint retained in the original worktree:
  outputs/revisitable_sparse_attention/phase2c_formal/resa25_seed0/checkpoint_best.pt
- Existing checkpoint SHA-256:
  f267fabc6c1926514765005e5f1a142e87027658e0a7de9fd8d443badd8c2bf0

## Implemented B0 components

- Selection-policy injection under src/models/revisitable_sparse_attention/ablation/.
- Learned dynamic independent selection.
- Frozen scorer selection.
- Static first-layer index/gate reuse.
- Shared per-layer score aggregation across Heads.
- Stable uniform random selection derived from Seed, Slide ID, Layer, Head,
  and Patch count.
- M2-M7 YAML configurations.
- Isolated Stage A entry point and an atomic-checkpoint ablation trainer.
- User-reviewed architecture-ablation protocol.

The default learned policy has the same scorer parameter names and hard
sorted-index/ST-gate semantics as v0, allowing strict checkpoint loading.

## Tests

New isolated tests: 7 passed.

Existing ReSA, model, metrics, and HDF5 regression suite: 35 passed.

The synthetic gate covered default v0 equivalence, Static cache reuse,
Shared Head indices, deterministic Uniform Random indices, Frozen Scorer
non-update with Backbone update, budget-1 Dense equivalence, and finite
backward for all policies.

## Resource gate

At implementation time all eight RTX 3090 devices had substantial memory
resident or active jobs. A Dense Phase 2C process was still running. No
ablation training or 207-WSI Stage A inference was started, and no existing
process was interrupted.

The maximum 47,520-patch real-bag B0 gate remains pending until a suitable
non-interfering GPU resource is available. Stage A checkpoint intervention and
selection statistics are also pending for the same reason.

## Interpretation

Passing the synthetic tests validates implementation invariants only. It is
not evidence that any ablation improves classification or pathological
evidence quality.
