# ReSA-MIL Version History

This file records the research lineage of ReSA-MIL. Historical versions are immutable; later versions must use independent branches, configurations, output directories, and reports.

## Version lineage

| Version | Branch | Status | Main idea | Evidence status |
|---|---|---|---|---|
| ReSA v0 | `research/revisitable-sparse-attention` | Frozen historical prototype | TSA-inspired per-layer/per-head dynamic token selection for non-causal WSI MIL, with synchronous Q/K/V gather, sparse attention, scatter restoration, residual preservation, and later re-selection | Implemented and tested; NSCLC mechanism evidence obtained, but Dynamic was not stably superior to Static and lesion evidence was not independently validated |
| ReSA v0 ablation | `research/resa-v0-ablation` | Frozen historical analysis branch | Stage A checkpoint interventions, Stage B1 from-scratch ablations, Phase 3/3B mechanism verification | Complete; preserved as the audit and results branch; no further v0 intervention is planned |
| ReSA v0.1 | `research/resa-v1-development` | Design-only development branch | Add an actual Patch–global-CLS interaction to the scorer while preserving v0 sparse attention and revisitation | Proposal only; no code, training, or Test evaluation in this commit series |
| ReSA v0.2 | future independent branch | Candidate only | Study CLS readout versus ABMIL readout | Not started |
| ReSA v0.3 | future independent branch | Candidate only | Study slot-conditioned selection if v0.1 evidence supports a need | Not started |

## ReSA v0: source, structure, and findings

### Source and structure

ReSA v0 adapts the interleaved token-sparsification idea of Token Sparse Attention to a non-causal WSI-MIL setting. The sequence contains a persistent CLS token and all patch tokens. Each layer and attention head scores the current patch representations, selects a fixed budget, gathers Q/K/V synchronously for the selected tokens, computes attention on the compressed set, scatters the result back to the original token positions, and keeps residual/MLP paths for the full sequence. A later layer can select a patch that was not selected earlier.

### Experimental result and limitation

The NSCLC cycle established that selection is layer/head dependent, that Layer 2 selection changes when the intermediate representation changes, and that dynamic selection covers more distinct patch identities than static selection at the same budget. Learned Dynamic was generally better than Uniform Random in frozen-checkpoint interventions across the tested budgets and random seeds. However, Dynamic was not stably better than Static on classification metrics, the independent-head advantage was not established, and no independent lesion ROI/Mask mapping was available for NSCLC. These findings support a mechanism prototype, not a SOTA or clinical-evidence claim.

## ReSA v0.1: motivation

The v0 scorer is local: it ranks a patch from its own current representation. The v0.1 hypothesis is narrower: a patch’s selection value may depend on the current WSI-level state, so conditioning the scorer on the current CLS representation may improve contextual selection without changing the sparse-attention core.

The proposed change is intentionally minimal. It preserves layer-wise dynamic selection, per-head budgets, synchronous Q/K/V compression, scatter restoration, the full sequence, residual paths, and later re-selection. It adds only a real Patch–CLS interaction in the scorer and a parameter-matched local control.

## Versioning rules

1. Never modify v0 source or historical outputs from a v1 experiment.
2. Every candidate architecture gets its own source subdirectory, config namespace, output root, report, and branch.
3. A frozen-checkpoint intervention is never mixed with a from-scratch training result.
4. Test data remains sealed until the protocol, mapping, and primary analysis are frozen.
5. If v0.1 fails its pre-registered mechanism or fairness gates, stop or abandon it; do not fold v0.2/v0.3 into the same experiment to rescue the result.

