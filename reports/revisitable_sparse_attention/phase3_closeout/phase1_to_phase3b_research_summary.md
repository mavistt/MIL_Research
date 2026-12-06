# ReSA-MIL v0: Phase 1–3B Unified Research Summary

## 1. Scope and reproducibility passport

This document closes the first ReSA-MIL v0 architecture-migration and mechanism-verification cycle. It is a research summary, not a claim of state-of-the-art performance or pathological localization.

- Repository: `mavistt/MIL_Research`
- Closeout branch: `research/resa-v0-ablation`
- Closeout base before documentation: `fd20e8acbbd6a9408f283a8e7bde6dcd1d71de0c`
- Task: TCGA-NSCLC LUAD/LUSC classification
- Frozen input: UNI2-h features, 1536 dimensions
- Fixed split: 734 Train WSI / 207 Validation WSI / 112 Test WSI; patient-disjoint
- Manifest SHA-256: `4407027a...` (the exact value is recorded in the phase reports and run metadata)
- Formal mechanism checkpoint: the ReSA-25% Seed 0 checkpoint recorded in the Phase 3 reports
- Test policy: Test payloads were not opened or used for training, model selection, intervention, or metric tuning.

The ReSA v0 source, configuration, checkpoints, and historical experiment directories are frozen. This closeout adds documentation and resource-audit results only; it does not alter the architecture.

## 2. Phase timeline

### Phase 1: Dataset and feature readiness

The project established an independent UNI2-h HDF5 pipeline for the TCGA cohorts, verified variable-length bags, 1536-dimensional features, coordinates, patient-level manifests, and patient-disjoint splits. The public UNI2-h inventory contains 1,053 NSCLC files and 894 RCC files. This phase established that frozen foundation-model features can be consumed without re-extracting the encoder.

### Phase 2A: Data pipeline engineering

The independent HDF5 adapter, manifest validation, finite-value checks, variable-length collation, and real-data forward smoke tests were implemented. Mean pooling and ABMIL accepted 1536-dimensional bags. Synthetic malformed-file tests covered missing datasets, shape errors, empty bags, non-finite values, and coordinate mismatches.

### Phase 2B: Architecture and correctness

The ReSA v0 implementation used a projected CLS-plus-patch sequence, per-layer/per-head scoring, synchronized Q/K/V gathering, attention on the selected tokens, scatter restoration to the original sequence, residual paths for unselected tokens, and re-scoring at the next layer. Gradient audits verified that the scorer receives finite gradients and updates. Gate alignment, zero contribution after scatter, matched initialization, CUDA timing, and maximum-bag forward/backward gates were addressed in the code-review cycle.

The maximum observed Train bag was 47,520 patches. Dense and ReSA forward/backward/optimizer-step checks passed on that bag without silent truncation. A matched RTX 3090 benchmark showed the expected reduction in attention score elements for ReSA budgets, but the actual wall-clock and memory behavior remained implementation- and workload-dependent.

### Phase 2C: Full NSCLC Seed 0 and ablations

The formal seed-0 workflow used the fixed 734/207 Train/Validation split and the same frozen UNI2-h features. The historical reports distinguish baseline training, ReSA training, Stage A frozen-checkpoint interventions, and Stage B1 from-scratch ablation training.

Stage B1 compared ReSA learned dynamic, frozen scorer, static, shared-head, and uniform-random policies. It was a single-seed screening experiment and is not a multi-seed claim.

### Phase 3 and Phase 3B: Mechanism verification

Phase 3 reused a fixed ReSA checkpoint on all 207 Validation WSI. It examined selection behavior, context-dependent re-selection, and the contribution of newly selected tokens. Phase 3B corrected the earlier control-labeling error: the old “No-Revisit” intervention was renamed “Forced-New,” and the true No-Revisit control restricts Layer 2 to Layer 1’s selected set.

The final Phase 3B table contains 9,108 rows: 207 WSI × 4 budgets × 11 policies. Budgets were 1%, 5%, 10%, and 25%; five fixed uniform-random seeds were retained. Test was not read.

## 3. Architecture properties demonstrated

The following are implementation properties supported by unit tests, maximum-bag gates, traces, and checkpoint-level diagnostics:

1. **Synchronous Q/K/V compression and restoration.** ReSA gathers the selected Q/K/V tokens for each head, performs attention on the compressed set, and scatters the result back to the original token positions. It is not the invalid “all queries attend to selected keys/values” shortcut.
2. **Sequence preservation.** The full token sequence remains present after each layer. Unselected tokens retain a residual path and can be selected by a later layer.
3. **CLS preservation.** CLS is always retained and remains the classification readout.
4. **Trainable scorer path.** Scorer gradients are finite and nonzero under the gradient audit, and scorer parameters change after optimizer steps. This validates trainability of the implemented scorer, not a guaranteed task-level advantage.
5. **Head- and layer-specific selection occurs.** Selection sets differ across heads and layers in the diagnostic runs; the static, shared, and random controls produce the expected distinct selection behavior.
6. **Context-dependent re-selection is real.** Holding the Layer 2 scorer fixed while changing only the features used to form its selection scores changes Layer 2 Top-K sets and score rankings. Therefore the observed change is not explained solely by using a different scorer at Layer 2.
7. **Budget controls attention score elements.** Lower budgets substantially reduce the number of attention score elements while preserving the full token sequence and residual computation.

These are architecture/implementation findings. They do not establish lesion localization or clinical value.

## 4. Positive mechanism evidence

### 4.1 Dynamic selection depends on intermediate feature updates

In the Phase 3 context intervention, normal Layer 2 scoring used features updated by Layer 1. Replacing only the scoring basis with pre-update features changed the Layer 2 Top-K sets (pre-MLP Top-K Jaccard approximately 0.626; pre-block-1 approximately 0.405) and changed ranking correlations. The output path still used the normal updated features. This supports a genuine context-dependent re-selection mechanism.

### 4.2 Dynamic selection has greater cumulative coverage than Static at the same budget

Across the 207 Validation WSI, the cumulative union coverage of dynamic selection was approximately 0.141, 0.535, 0.816, and 0.999 at 1%, 5%, 10%, and 25%, respectively. Static/no-revisit coverage was approximately 0.077, 0.329, 0.559, and 0.902. This is a coverage result over selected patch identities, not a lesion-evidence result.

### 4.3 Learned Dynamic is generally better than Uniform Random in frozen-checkpoint pressure tests

Across the four budgets and five fixed uniform-random seeds, Learned Dynamic generally preserved prediction quality better than Uniform Random, especially at low budgets. The direction is consistent with a useful learned selection signal, but it is an intervention result on a frozen checkpoint and not a proof that the scorer improves from-scratch training.

### 4.4 Large attention reduction with near classification preservation over 1–25%

The 1–25% budgets reduced attention score elements from roughly 0.37 million to 225 million on the reported workload, while classification metrics remained close across several policies. This supports computational sparsity as a real property of the implementation. It does not by itself demonstrate end-to-end speedup, because projection, residual, MLP, data loading, synchronization, and kernel launch overhead remain.

### 4.5 Newly selected tokens can affect predictions

The corrected Phase 3B interventions changed correct-class margins and losses. The true No-Revisit intervention caused a negative margin effect, while Forced-New and matched-random controls produced different directions. This shows that newly selected tokens are not merely bookkeeping artifacts. The result must be interpreted as model-sensitivity evidence, not proof that those tokens carry true pathological evidence.

## 5. Hypotheses not yet supported

1. **Dynamic is not stably superior to Static.** Static often retained similar or better classification metrics, and the dynamic advantage was not uniform across budgets or metrics.
2. **Independent head selection is not established as beneficial.** In the single-seed Stage B1 training, the shared-head variant was competitive and in some metrics higher than the independent-head ReSA result. This does not prove shared selection is better; it means the independent-head benefit is unsupported.
3. **Learnable selection is not yet proven to improve trained-task performance.** Learned Dynamic generally beat random under frozen-checkpoint intervention, but the corresponding from-scratch claim requires matched multi-seed training and should not be inferred from the intervention table.
4. **Pathological evidence retention is unproven on NSCLC.** The NSCLC experiment has no independently validated lesion ROI/XML/Mask mapping suitable for the reported selection metrics. No lesion coverage or lesion hit-rate claim is made.
5. **No SOTA or originality claim is made.** The results validate a mechanism and motivate a cross-task test; they do not establish a novel method over prior work.

## 6. Frozen-checkpoint intervention versus from-scratch training

These two evidence classes must remain separate:

- **Frozen-checkpoint intervention:** Phase 3 and Phase 3B keep one trained ReSA checkpoint fixed and alter only the selection policy or scoring context at inference. The question is whether the mechanism is present and causally affects this model’s predictions.
- **From-scratch training ablation:** Stage B1 trains the policy variants on the same Train/Validation split. The question is whether the variant can learn a useful solution under a training protocol. It was only Seed 0, so it is screening evidence.

An intervention advantage cannot be reported as a trained-model advantage. Conversely, a one-seed training result cannot invalidate the existence of a mechanism shown by the frozen-checkpoint diagnostic.

## 7. Current limitations

- The central ReSA ablation and mechanism claims are based on one NSCLC task and limited seeds/checkpoints.
- CAMELYON16/NSCLC data do not currently provide an independently verified lesion ROI mapping for this branch.
- NSCLC classification is close to saturation for the compared models, reducing sensitivity to selection differences.
- Selection diversity and cumulative coverage are not equivalent to pathological evidence quality.
- The reported computational results include workload and system effects; attention-score reduction is not the same as end-to-end acceleration.
- Multi-seed confirmation of the architecture ablations is not complete.
- No Student Aggregator, cross-task transfer, or independent lesion-retention benchmark has been run.
- Test remains sealed for modeling decisions and has not been used in this closeout.

## 8. Closeout decision

ReSA v0 is frozen. No additional NSCLC checkpoint intervention, hyperparameter search, score chasing, or architecture modification is authorized in this phase. The next scientifically useful step is a minimal cross-task mechanism validation on a dataset with independent lesion annotations, with lesion retention/omission/revisit and compute as primary endpoints and AUROC/AUPRC as secondary endpoints.

The server audit identifies `TLS_Detection_Starter` as the strongest immediately available candidate. CAMELYON16 remains a backup candidate pending a separate coordinate/annotation mapping gate.

## 9. Source reports

- `reports/revisitable_sparse_attention/phase2b_pilot_results.md`
- `reports/revisitable_sparse_attention/phase2b2_full_data_preflight.md`
- `reports/revisitable_sparse_attention/phase2c_seed0_partial.md`
- `reports/revisitable_sparse_attention/ablation/stage_b1_seed0_final_report.md`
- `reports/revisitable_sparse_attention/ablation/mechanism_verification_v2/phase3_mechanism_verification_report.md`
- `reports/revisitable_sparse_attention/ablation/phase3b_mechanism_benefit_verification/phase3b_mechanism_benefit_verification_report.md`

