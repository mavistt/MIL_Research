# Phase 2B Official Baseline Audit — Revised Scope

## Status

The original six-model training matrix has been paused. It was stopped before
the first ABMIL epoch completed; no new checkpoint or final metric was
created. Its log is retained under the existing Phase 2B artifact directory.

The revised pilot retains only:

1. ABMIL;
2. official CLAM-SB with instance clustering;
3. Dense Transformer;
4. ReSA-MIL v0.

Mean Pooling, Gated ABMIL, DSMIL, and TransMIL are not part of the revised
formal training scope.

## Implementation boundary

ABMIL and CLAM-SB remain isolated in the previously audited adapter paths and
are not modified by ReSA-MIL v0. Dense Transformer and ReSA-MIL v0 are new
matched-backbone models under `src/models/revisitable_sparse_attention/v0/`.

The Dense/ReSA pair shares the same projection, hidden dimension, attention
heads, layers, MLP, normalization, CLS token, classifier, optimizer settings,
and input bags. The intended difference is dense attention versus per-layer,
per-head revisitable selection.

## Data and split boundary

The pilot targets TCGA-NSCLC, Seed 0, using the existing patient-level
seed-1234 split and frozen UNI2-h 1536-dimensional HDF5 features. Train and
validation are allowed for development and validation. Test remains frozen and
must not be read.

The current HPC branch was verified as `1891b4f4dabfe45494b7dbdd883592e4a99867a4`,
which is the actual remote HEAD used for the pilot. It differs from the older
reference SHA supplied in the revised request; no reset or branch switch was
performed.

## Source audit

The CLAM-SB provenance and prior compatibility checks are recorded in the
existing Phase 2B implementation audit. The ReSA migration analysis is in
`resa_mil_v0_design.md`; it records why the causal recent-window and cache
logic from Token-Sparse Attention cannot be copied directly to a non-causal WSI
bag. The relevant references are the [TSA paper](https://proceedings.mlr.press/v306/jo26a.html)
and its [official implementation](https://github.com/dongwonjo/Token-Sparse-Attention).

## Interpretation

This phase is a correctness and feasibility gate. Passing the synthetic and
resource tests does not establish a classification improvement, a pathology
benefit, or a speedup. Those claims require the subsequent controlled pilot
and explicit measurements.

