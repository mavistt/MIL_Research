# Phase 4 Minimal Cross-Task Mechanism Validation Protocol

## 1. Objective

The next experiment should test whether ReSA’s dynamic sparse mechanism preserves, omits, and revisits independently annotated diagnostic evidence under a fixed attention budget. It is not a leaderboard exercise and must not be used to retrofit a positive conclusion.

## 2. Dataset and task

Primary candidate: `TLS_Detection_Starter`, using the immutable case-disjoint `data/splits_v3` Train/Val split. Test remains sealed until a method and analysis protocol are frozen.

Use two registered slide-level binary endpoints:

1. any Primary TLS present;
2. any Secondary TLS present.

These endpoints make ABMIL/ReSA comparable while acknowledging that a WSI-level classifier is not a replacement for instance detection. Instance type, count, and localization remain annotation-based secondary analyses.

## 3. Four required models

1. **ABMIL**: standard attention pooling baseline.
2. **ReSA Static**: first-layer per-head selection reused by later layers; full token sequence and residual paths retained.
3. **ReSA Uniform Random**: same per-layer/head budget and sequence interface, fixed random seeds, no learned scorer contribution.
4. **ReSA Learned Dynamic**: current ReSA policy, re-scoring the current full token sequence at every layer and head.

All four must use the same frozen feature bags, same case split, same hidden dimension/layers/heads, same optimizer and stopping rules where applicable, and the same registered random seed. Selection must never inspect XML/Mask labels. Coordinates are used only for post-hoc evidence evaluation.

## 4. Minimal budget and controls

- Main registered budget: 25% per head, matching the validated ReSA v0 setting.
- Optional stress control: 10%, run only if the 25% mapping and metric gates pass. This is not a hyperparameter search.
- Static, Random, and Dynamic must have identical selected-token counts and attention score element counts within each WSI/layer/head.
- Uniform Random uses five pre-registered seeds for intervention stability; if full training is too costly, random-seed replication is first performed at frozen-checkpoint inference.

## 5. Lesion evidence mapping gate

Before any evidence metric is reported, validate the mapping on representative Train/Val slides:

1. Confirm the coordinate level and patch side length from the feature/coordinate pipeline.
2. Convert each patch coordinate into a level-0 rectangle using the project’s documented transform.
3. Intersect rectangles with XML polygon/box geometry.
4. Compare a strict positive rule (e.g. intersection-over-patch threshold) with a relaxed rule (any positive overlap).
5. Check that annotation geometry stays within the coordinate extent and that known small-object cases are retained for sensitivity analysis.
6. Save the mapping version, thresholds, and sample overlays before model evaluation.

If this gate fails, report only selection and prediction diagnostics; do not publish lesion retention or omission claims.

## 6. Primary metrics

The primary unit is WSI, with patient/case-level paired bootstrap where the split supports it.

### Evidence retention and omission

- lesion/instance area covered by selected patch rectangles;
- number and fraction of annotated instances touched;
- retained positive-patch rate under strict and relaxed overlap rules;
- lesion omission rate;
- retained evidence at Layer 1, Layer 2, and cumulative union;
- separate Primary and Secondary TLS results;
- short-, medium-, long-bag strata;
- dense-stress slide sensitivity analysis.

### Revisit behavior

- fraction of lesion-overlapping patches first selected only at Layer 2;
- conditional revisit recall among patches not selected at Layer 1;
- head-wise and global new evidence count;
- Dynamic versus Static cumulative lesion coverage;
- Uniform Random confidence interval over five fixed seeds.

### Prediction and compute

- AUROC, positive-class AUPRC, loss, and balanced accuracy as secondary endpoints;
- absolute probability drift from the full-bag/reference prediction;
- correct-class logit margin change;
- selected token count and attention score elements;
- selection, attention, scatter, forward, and forward+backward time;
- peak GPU memory and bag-length scaling.

## 7. Experimental sequence

### Gate A: data mapping, no training

Run only the feature/coordinate/XML mapping checks and synthetic mapping tests. Store overlays and a mapping audit. Stop if geometry is ambiguous.

### Gate B: mechanism intervention

On a frozen, registered checkpoint (or a small pilot checkpoint if no cross-task checkpoint exists), compare Static, Uniform Random, and Learned Dynamic on the same bags. Generate per-WSI raw CSVs, layer/head selections, lesion evidence tables, and compute traces.

### Gate C: minimal matched training

Train ABMIL, ReSA Static, ReSA Uniform Random, and ReSA Learned Dynamic for one registered seed on Train/Val only. Save best/last checkpoints, WSI predictions, case-level predictions, selection diagnostics, and complete provenance. This is the first point at which trained performance may be compared.

### Gate D: confirmation

Only if the evidence-retention pattern is measurable and not an artifact of the mapping thresholds, add two more seeds. Do not add budgets, datasets, or architecture modules at the same time.

## 8. Go/No-Go criteria

Proceed to a larger cross-task study only if all are true:

- coordinate-to-annotation mapping passes the overlay and geometry checks;
- Dynamic and Static differ in cumulative evidence coverage under equal compute budget;
- revisit metrics are reproducible across slides and not driven only by dense-stress outliers;
- Learned Dynamic is distinguishable from Uniform Random with WSI/case-level uncertainty reporting;
- compute savings are reported with actual timings, not only theoretical complexity;
- the result is stable enough across at least three seeds for the selected primary endpoint.

No-Go or redesign if evidence metrics are dominated by patch-size ambiguity, Static is consistently equal/better with no revisit benefit, or random selection is indistinguishable from learned selection after uncertainty accounting. A No-Go result is a valid research outcome.

## 9. Analysis safeguards

- Do not use annotations for training-time selection or checkpoint tuning.
- Do not read Test before the protocol and mapping are frozen.
- Do not call selected patches “lesion evidence” unless the mapping gate passes.
- Keep frozen-checkpoint intervention tables separate from from-scratch training tables.
- Report WSI/case-level paired intervals; never treat patches as independent samples.
- Preserve all policies, seeds, mapping thresholds, and raw per-WSI outputs.

