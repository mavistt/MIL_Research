# ReSA Attention Hybrid Selection — Architecture Audit

## Material Passport

- Scope: isolated architecture audit for `research/resa-attention-hybrid-selection`.
- Base: `research/resa-v1-smoke-validation` at `0760b8f05f1a5a9919ded0fe4834f520925498d6` at worktree creation.
- Data: no HDF5, Test labels, Test features, checkpoint, or formal training data were accessed in this audit.
- Evidence: direct source inspection of the inherited V0 implementation and isolated CPU tests.
- Status: audit complete; new implementation is separate from historical V0/V1/V2 modules.

## V0 execution path

The V0 `RevisitableSparseAttention` first applies a fused `nn.Linear(dim, 3*dim)` to **all** tokens. The result is reshaped into full `[B, H, N, d_head]` Q, K and V tensors. It then computes a per-head linear score on all patch representations, takes Top-K, sorts the selected patch indices, gathers Q/K/V synchronously, and calls scaled dot-product attention on the selected sequence.

The sparse V0 path therefore does not explicitly materialize a full `[B,H,N,N]` attention matrix: the SDPA input is `[B,H,T,d_head]`, with an attention interaction shape of `[B,H,T,T]`. However, V0 has already paid the full-sequence fused QKV projection and stores full Q/K/V. It also allocates a full-length zero tensor for Scatter before the output projection.

## Residual and unselected-token semantics

V0 scatters selected attention output into a full-length tensor. Tokens omitted by every head receive zero attention contribution from that layer, but they are not deleted. The Transformer block adds the attention output to the residual sequence and then applies the MLP. The complete sequence reaches the next layer, where the scorer can select previously omitted patches again.

CLS is prepended by the model and index `0` is always selected for every head. Patch selection is independent per head; each head can therefore have a different Top-K set.

## Main memory consumers in V0

1. Full fused QKV activation and the three full `[B,H,N,d_head]` tensors.
2. SDPA workspace, which depends on the backend and has logical `[B,H,T,T]` interactions.
3. Full-length Scatter buffer `[B,H,N,d_head]`.
4. The model's persistent sequence and MLP activations.

The new isolated module reduces the first item for Q/V by computing all-token K only, then computing Q/V for selected tokens. It still retains all-token K and a full Scatter buffer, so end-to-end memory reduction is a hypothesis to measure, not an assumption.

## CUDA statistics audit

The inherited V0 trace helper uses CUDA Events for stage timings, which is appropriate for asynchronous CUDA kernels because the end event is synchronized. Training scripts reset and read `torch.cuda.max_memory_allocated`; reserved memory is not consistently recorded. The new smoke script records both allocated and reserved memory when a safe CUDA device is explicitly supplied. The current run used CPU because the available GPUs had active workloads; no GPU task was interrupted.

## Audit conclusion

V0 is sparse at the attention interaction stage but not fully sparse in QKV projection. The proposed hybrid implementation targets that specific gap while retaining V0's persistent sequence, per-head selection, synchronous Q/K/V semantics, scatter restoration, and residual behavior.
