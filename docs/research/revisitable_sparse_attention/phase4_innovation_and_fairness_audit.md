# Phase 4 Innovation and Fairness Audit

## 1. Conservative positioning

The current ReSA v0 contribution should be described as a TSA-inspired adaptation and mechanism study for non-causal WSI-MIL, not as an original invention of dynamic token selection. The v0.1 proposal narrows the research contribution further to a testable WSI-specific scorer question: whether the current global CLS state should condition patch selection.

## 2. TSA-to-WSI distinction

The official TSA paper describes interleaved, per-head token selection with synchronized Q/K/V compression and decompression so that tokens can be reconsidered in later layers. Its motivating setting is long-context autoregressive inference, including causal-window/cache considerations ([PMLR](https://proceedings.mlr.press/v306/jo26a.html)).

The WSI adaptation differs in the following domain constraints:

- WSI bags are non-causal and unordered unless an explicit coordinate mechanism is added.
- Frozen foundation-model patch features are the input; the encoder is not trained in this project.
- The bag label is weak supervision, while patch evidence is sparse and may be spatially disconnected.
- A WSI scorer should be evaluated against independent lesion annotations when available, not only prediction sensitivity.
- WSI inference is variable-length and may be dominated by data loading, projection, residual, and kernel overhead rather than attention alone.

These are adaptation constraints and evaluation requirements. They are not automatically novel algorithmic components.

## 3. Related WSI mechanisms that limit novelty claims

- **TDA-MIL** uses an initial self-attention representation followed by task-relevant selection and re-attention in WSI analysis ([MICCAI open-access page](https://papers.miccai.org/miccai-2025/0933-Paper2460.html)). This makes “global context followed by selected re-attention” an explicit prior-art check, not a new claim for v0.1.
- **DTC-WSI** reports progressive importance-aware WSI token compression with a saliency network and differentiable pruning ([PMLR](https://proceedings.mlr.press/v315/rahman26b.html)). This makes dynamic WSI compression, learned saliency, and efficiency established comparison territory.
- Other required checks before any manuscript claim: CoRePrune, DeCo-MIL, CICS, dynamic policy MIL, token sparsification, context-conditioned MIL, and slot/global-token selection. The present audit does not certify exhaustive coverage of these works.

## 4. Defensible v0.1 claim boundary

The strongest defensible future claim would be conditional:

> Under a fixed frozen-feature WSI-MIL pipeline that preserves the full token sequence and uses TSA-style reversible per-head Q/K/V sparsification, adding an explicit current-CLS/Patch interaction to the selection scorer changes and may improve context-dependent selection under matched capacity and budget.

This claim requires a parameter-matched local control, fixed-budget compute accounting, independent evidence annotations, and multi-seed confirmation. It does not claim that the components are individually unprecedented.

## 5. Fairness risks and controls

| Risk | Why it matters | Control |
|---|---|---|
| Extra parameters | v0.1 may win because it is larger | Parameter-matched local scorer and parameter/FLOP report |
| Different initialization | Selection differences may be seed artifacts | Copy matched v0 backbone; register scorer seed and initialization |
| Different budget | More selected tokens can mimic better context | Same per-head budget and attention-score elements |
| Different data order | WSI order affects optimization | Independent fixed DataLoader generator |
| Label-informed selection | Lesion annotations could leak into ranking | Annotations post-hoc only |
| Frozen intervention vs training | They answer different questions | Separate report tables and conclusions |
| Saturated NSCLC | AUROC may hide mechanism changes | Primary ranking, revisit, evidence, and compute metrics |
| Runtime confounding | Score-element reduction may not equal speedup | CUDA-synchronized phase timing and end-to-end timing |
| Architecture drift | Shared v0 edits can contaminate history | v1-only source/config/output directories |
| Novelty overclaim | Similar mechanisms already exist | Explicit prior-art matrix and claim-strength ladder |

## 6. Decision rule

Do not implement v0.2 or v0.3 until v0.1 either demonstrates a reproducible context-dependent mechanism benefit or is explicitly closed as a negative result. A negative result is preferable to combining several untested modules.

