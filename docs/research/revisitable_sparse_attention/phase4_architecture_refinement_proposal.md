# Phase 4 Architecture Refinement Proposal: ReSA v0.1

## Material Passport

- **Artifact type:** architecture refinement proposal
- **Status:** design-only; not implemented and not trained
- **Branch:** `research/resa-v1-development`
- **Parent:** ReSA v0 closeout commit `babaaf77c9d90af5096e66039d3129eeff1b2f11`
- **Research question:** Can a small, explicit Patch–global-WSI interaction improve layer-wise patch selection while preserving the validated ReSA v0 sparse-attention mechanism?
- **Scope boundary:** no v0 modification, no new training in this phase, no Test access

## 1. Motivation and research question

ReSA v0 demonstrates that dynamic selection and re-selection are real in the implementation, but it does not show a stable classification advantage over Static selection. The next step is not to replace the mechanism. It is to ask whether the v0 local scorer lacks a useful source of context.

The focused question is:

> When scoring a patch for the next sparse-attention step, does conditioning the score on the current global WSI state improve the selection of complementary or contextually relevant patches, at matched budget and matched parameter capacity?

The global state is the current CLS representation. The change is targeted at the scorer only; the sparse attention path remains unchanged.

## 2. Hypotheses

- **H1, mechanism:** a Patch–CLS interaction changes Top-K rankings beyond a constant global bias.
- **H2, evidence behavior:** the conditioned scorer increases useful re-selection or evidence coverage under an independently validated evidence metric, at matched attention budget.
- **H3, efficiency:** v0.1 preserves the v0 attention-score budget and does not introduce a new quadratic operation over all patches.
- **H4, task utility:** any classification improvement must survive a parameter-matched local scorer and at least three registered seeds; a single seed is only screening evidence.

H1–H3 are architecture/mechanism hypotheses. H4 is a task-level hypothesis and must not be inferred from a frozen-checkpoint intervention alone.

## 3. Frozen ReSA v0 core

The following mechanisms are not changed:

1. persistent CLS token;
2. full patch-token sequence retained after every layer;
3. layer-wise and head-wise selection;
4. synchronous Q/K/V gather on the selected set;
5. attention on the compressed set;
6. scatter restoration to the original token positions;
7. residual and MLP paths for unselected tokens;
8. subsequent-layer re-evaluation and possible re-selection;
9. deterministic hard Top-K at inference;
10. existing budget, temperature, optimizer, and training protocol unless a preregistered ablation explicitly changes one factor.

## 4. Proposed v0.1 scorer

Let (x_{\ell,i}\in\mathbb{R}^{d}) be the current representation of patch (i) at selection layer \(\ell\), and let (c_{\ell}\in\mathbb{R}^{d}) be the current CLS representation before selection at that layer. Let (z_{\ell,i}=\mathrm{LN}(x_{\ell,i})) and (g_{\ell}=\mathrm{LN}(c_{\ell})).

The v0 local scorer is represented as:

\[
s^{(0)}_{\ell,h,i}=w_{\ell,h}^{\top}z_{\ell,i}.
\]

The proposed v0.1 global-conditioned scorer uses a low-rank Patch–CLS interaction:

\[
a_{\ell,h,i}=u_{\ell,h}^{\top}z_{\ell,i},\qquad
b_{\ell,h}=v_{\ell,h}^{\top}g_{\ell},
\]

\[
s^{(0.1)}_{\ell,h,i}=w_{\ell,h}^{\top}z_{\ell,i}
 + \gamma_{\ell,h}\,a_{\ell,h,i}\,b_{\ell,h}.
\]

The second term is an actual interaction: its contribution varies across patches through (a_{\ell,h,i}) and varies with the current WSI through (b_{\ell,h}). It is not a patch-independent bias and therefore can change the Top-K ordering.

### Initialization

- Copy the v0 local term (w_{\ell,h}) exactly from the matched v0 initialization when comparing models.
- Initialize the new interaction scale (gamma_{\ell,h}) to zero for a conservative warm start in the first numerical-equivalence test, then use the registered nonzero initialization for training screening.
- Initialize (u_{\ell,h}) and (v_{\ell,h}) with the same documented Xavier/seed rule.
- The first layer’s CLS may be close to a learned initial token; the main contextual test is Layer 2 and later, where CLS has already received a Layer 1 update.

### Gradient path

The classification loss can reach (v_{\ell,h}) and (u_{\ell,h}) through the interaction term and the existing straight-through gate. The path is:

\[
\mathcal{L}\rightarrow\text{logits}\rightarrow x_{\ell+1,0}
\rightarrow s^{(0.1)}_{\ell,h,i}\rightarrow (u,v,\gamma).
\]

Because (g_{\ell}) is the current CLS state, gradients also reach the preceding layer’s CLS-producing computation. Hard Top-K remains deterministic at inference; the existing straight-through mechanism supplies the training-time score gradient. A gradient audit must verify every new parameter group separately.

## 5. Information flow

```text
Frozen UNI2-h patch features
          |
      projection + CLS
          |
   Layer l current sequence
      /               \
  patch states z_i     CLS state g_l
      \               /
       Patch–CLS interaction scorer
                  |
       per-head deterministic Top-K
                  |
        synchronized Q/K/V gather
                  |
          sparse self-attention
                  |
       scatter + residual + MLP
                  |
        full sequence for Layer l+1
```

The global state conditions selection; it does not delete tokens, replace Q/K/V compression, or become a memory/router module.

## 6. Parameter-matched local control

An improvement could be caused by extra parameters rather than global context. Therefore v0.1 must be compared with a local-only scorer containing approximately the same number of trainable parameters and the same scorer call structure:

\[
s^{(PM)}_{\ell,h,i}=w_{\ell,h}^{\top}z_{\ell,i}
 + \gamma_{\ell,h}\,(u_{\ell,h}^{\top}z_{\ell,i})
                         (v_{\ell,h}^{\top}z_{\ell,i}).
\]

The control has no CLS input. Parameter counts, initialization family, optimizer, and scorer FLOPs must be reported. If exact equality is not possible because of tensor shapes, the difference must be reported and kept below a preregistered tolerance rather than hidden.

## 7. Minimal ablation matrix

| ID | Scorer | CLS interaction | Selection core | Purpose |
|---|---|---|---|---|
| A | ReSA v0 local linear | No | v0 dynamic | Frozen reference and regression control |
| B | ReSA v0.1 global-conditioned | Yes, Patch–CLS product | v0 dynamic | Main hypothesis test |
| C | Parameter-matched local | No | v0 dynamic | Separate context value from extra capacity |
| D | v0.1 global with detached CLS | Interaction present, CLS stop-gradient | v0 dynamic | Check whether benefit requires contextual gradient propagation |
| E | v0.1 with shuffled CLS within the batch | Interaction present but mismatched context | v0 dynamic | Negative control for genuine WSI conditioning |

Run A–C first. D/E are mechanism controls only if A–C pass implementation and fairness gates. Do not add v0.2/v0.3 mechanisms to this matrix.

## 8. Evaluation plan

### Primary mechanism endpoints

- Layer/Head Top-K rank change relative to v0.
- Revisit rate and cumulative union coverage.
- Context-dependent selection effect under fixed scorer weights.
- Evidence retention/omission only when an independent ROI/XML/Mask mapping exists.
- Attention score elements, selection time, end-to-end forward time, forward+backward time, and peak memory.

### Secondary task endpoints

- WSI-level AUROC, positive-class AUPRC, macro-F1, and balanced accuracy.
- Patient-level metrics when the task supports them.
- Correct-class logit margin and probability drift.

### Seeds and stages

1. Synthetic forward/gradient/equivalence gate.
2. One-seed NSCLC screening on Train/Val only.
3. At least three seeds only for variants that pass the mechanism and fairness gates.
4. No Test access before the protocol is frozen; Test remains outside this design phase.

## 9. Fairness controls

Every A–E run must use:

- identical frozen UNI2-h features and fixed patient split;
- identical bag ordering and independent fixed DataLoader generator;
- identical hidden size, layer count, heads, dropout, optimizer, learning rate, weight decay, epoch cap, early stopping, and checkpoint metric;
- identical selection budget and temperature;
- matched Dense/ReSA backbone initialization where applicable;
- identical raw WSI lists and no label-informed selection;
- separate output directories and provenance files;
- explicit parameter count and scorer FLOP report.

Frozen-checkpoint intervention and from-scratch training remain separate tables. No result may be promoted from one evidence class to the other.

## 10. Implementation isolation plan

This proposal does not change source code. If approved for implementation, use the following isolated layout:

```text
src/models/revisitable_sparse_attention/v0/           # frozen; no edits
src/models/revisitable_sparse_attention/v1/           # new scorer and v1 model wrapper
configs/experiments/revisitable_sparse_attention/v1/  # v1-only configs
scripts/revisitable_sparse_attention/v1/              # v1-only train/eval/diagnostics
tests/revisitable_sparse_attention/v1/                # v1-only tests
outputs/revisitable_sparse_attention/v1/              # never reuse v0 output roots
reports/revisitable_sparse_attention/v1/              # reports and raw summaries
```

The v1 wrapper should reuse v0 attention modules where possible through explicit composition, not copy-and-diverge silently. Any shared code change must first be proven behavior-preserving against the v0 regression suite.

## 11. Stop/go criteria

Proceed to implementation only if:

- the v0 regression suite remains green;
- the v0.1 scorer changes ranking in a controlled synthetic example;
- the parameter-matched local control is valid;
- the CLS-conditioned term has a verified gradient path;
- the same budget and Q/K/V/scatter semantics are retained;
- no test or label leakage is introduced.

Proceed to multi-seed training only if v0.1 shows a reproducible mechanism change and does not merely increase runtime without changing selection behavior. Abandon v0.1 if the interaction is rank-equivalent to the local scorer, if gains disappear in the matched local control, or if the added context does not improve evidence/compute trade-offs.

## 12. Related-work and novelty boundary

The proposal should be framed as an incremental domain adaptation of dynamic sparse attention, not as an invention of dynamic token selection. Token Sparse Attention already describes per-head Q/K/V compression, output decompression, and later reconsideration in an autoregressive long-context setting ([official PMLR page](https://proceedings.mlr.press/v306/jo26a.html)). Recent WSI work also studies progressive dynamic token compression ([DTC-WSI](https://proceedings.mlr.press/v315/rahman26b.html)) and global-context/task-conditioned re-attention ([TDA-MIL](https://papers.miccai.org/miccai-2025/0933-Paper2460.html)).

Therefore the defensible v0.1 question is whether an explicit current-CLS-conditioned scorer, inserted into the already validated reversible Q/K/V sparse-attention pipeline, improves context-dependent evidence selection under WSI-specific constraints. It is not acceptable to claim that “conditional selection,” “dynamic re-ranking,” or “revisitation” alone is novel. CoRePrune, DeCo-MIL, CICS, TDA-MIL, DTC-WSI, and related token-pruning/compression work remain mandatory novelty-check targets before any paper claim.

