# ReSA Attention-Hybrid Selection Architecture Design

本设计位于 `src/models/revisitable_sparse_attention/hybrid/`，独立于历史 V0/V1/V2。默认固定为 2 Layers、8 Heads、25% patch budget、hidden dimension 256；本轮只做 smoke test，不启动正式多 Seed 训练。

## Scorer

主实现 A2/A3 使用当前 Layer 的 CLS Query 与全部 Patch Keys：

```text
K_all = W_K(X)
Q_cls = W_Q(X_cls)
score[h,i] = dot(Q_cls[h], K_all[h,i]) / sqrt(d_head)
```

只计算 logits，不构造完整 softmax 或 N×N attention matrix。每个 Layer 都重新执行，因此 Layer 2 使用 Layer 1 更新后的 CLS。

这使得独立 Linear Scorer 不再是 A2/A3 的必需组件：重要性直接来自该 Layer 实际用于 attention 的 Q/K。A1 仍保留 Linear scorer 作为对照，V0 Reference 仍使用历史实现。

## Selection

总 patch budget 与 V0 相同：`ceil((N-1) * 0.25)`，上限为可用 patch 数，CLS 额外始终保留。

- A2：100% learned Top-K；
- A3：50% learned Top-K，剩余 50% 从 Top-K 的补集无放回 uniform sampling；
- A4：100% random；
- A1：Linear scorer + 同样的 50/50 hybrid。

每个 Head 独立选择。Hybrid 先得到 `learned_indices`，再构造 bool complement 并从 complement 中抽取 random indices，因此不会重复。训练态使用 PyTorch RNG 重新采样；eval 态使用 `selection_seed + layer_index * 1_000_003` 的确定性 generator。

## Sparse execution

CLS Attention 路径的顺序为：

1. 对全部 token 只计算 K；
2. 计算 CLS Q 与 Patch K logits；
3. 完成 per-head Top-K/Hybrid；
4. gather selected states；
5. 复用已计算的 selected K；
6. 只对 selected states 做 Q/V projection（CLS Q 复用 scorer 的 Q）；
7. 在 `[B,H,K+1,K+1]` 上执行 SDPA；
8. scatter 回 `[B,H,N,d]`，merge + output projection；
9. block residual 保留未选 token。

Linear/Random 对照不需要全量 K 来评分，因此在选择后才对 selected states 投影 K；这让对照也不会不必要地执行全量 K projection。

代码没有先构造 `[B,H,N,N]` 再 mask；trace 将 `full_attention_matrix_materialized=False` 作为可检查契约。

## Multi-Query 备选

可以用 4 个 probe queries 对同一 `K_all` 计算 `[B,H,P,N_patch]` logits，再沿 probe 维聚合：Mean 更稳定、对单一 probe 不敏感；Max 更偏向探索显著局部模式，但方差更大、易被单个异常 probe 支配。它的 scorer 复杂度约为 CLS 方案的 4 倍，仍不需要 N×N matrix。本轮先不加入正式 variant，待 A2/A3 smoke 和小规模结果稳定后再实现。
