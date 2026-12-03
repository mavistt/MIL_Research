# ReSA-MIL v0 Design and TSA-to-WSI Migration Analysis

## 1. What transfers from TSA

The transferable mechanism is the reversible sparse-attention pattern: choose
tokens independently for each head, gather Q/K/V with the same indices,
evaluate attention on the compressed sequence, and scatter the result back to
the original token positions. The complete restored sequence is passed to the
next layer so selection can be revisited. These are the design elements used by
ReSA-MIL v0.

Reference: the [TSA paper](https://proceedings.mlr.press/v306/jo26a.html) and
[official implementation](https://github.com/dongwonjo/Token-Sparse-Attention).

## 2. What does not transfer directly

The original TSA implementation is designed around causal language-model
inference. Its selection logic uses a recent causal window and attention-cache
statistics. A WSI bag is non-causal: patches have no left-to-right generation
order and there is no autoregressive KV cache. Copying recent-window scoring
would therefore introduce an arbitrary ordering assumption and would not be a
faithful WSI adaptation.

## 3. WSI importance score in v0

At each layer, the current full token representation is scored by a lightweight
learnable linear projection independently for each attention head. The score is
computed over patch tokens only; the persistent CLS token is always included.
For budget \(b\), each head selects
\(\lceil b(N-1)\rceil\) patch tokens. The selected indices are sorted in their
original sequence order before Q/K/V gathering.

This is intentionally a minimal learned score, not a claim that it is the
optimal WSI importance function. It isolates the architectural question from
additional router, memory, prototype, or diversity mechanisms.

## 4. Why later layers can re-select old tokens

The sparse attention output is scattered into a tensor with the original
sequence length. Unselected positions receive no attention update at that
layer, but their previous representation survives through the residual path.
The next block scores the restored full sequence again, rather than receiving a
shortened list. Consequently, a token omitted by one head or one layer remains
available to all later heads and layers.

## 5. Main correctness constraint

ReSA-MIL v0 must not be implemented as full Q attending to reduced K/V. Q/K/V
are compressed synchronously per head, then the output is scattered back. A
budget-1 control test checks the attention path against the matched dense
attention primitive after parameter copying; this is a mechanism check, not an
efficiency claim.

## 6. WSI-specific limitation

The initial score has no explicit spatial prior. Coordinates are retained by
the data adapter for later analysis, but v0 does not use coordinates in the
selector. Spatially aware scoring and stronger selection objectives are deferred
until the minimal architecture passes its correctness and pilot gates.

## Phase 2B.2 full-data preflight update

The migration design passed the maximum-bag and full-data rehearsal gates on
the complete NSCLC Train/Val split. The exact 47,520-patch Train bag ran
without truncation for Dense, ReSA-10%, and ReSA-25%. A separate synchronized
CUDA benchmark measured end-to-end and traced stage costs; no efficiency
claim is inferred from asymptotic complexity alone. Full-data one-epoch
rehearsals also completed for Dense and ReSA-25% with 734 Train and 207 Val
WSI. These remain trainability/resource checks rather than classification
evidence.

