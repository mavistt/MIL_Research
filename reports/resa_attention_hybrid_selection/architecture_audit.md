# ReSA V0 Architecture Audit

本审查只读 `src/models/revisitable_sparse_attention/v0/attention.py`、`models.py` 以及现有 CUDA 统计入口；V0 文件本身没有修改。

## 当前执行语义

1. **是否先对所有 Patch 计算 QKV？** 是。`RevisitableSparseAttention.forward()` 先调用 fused `qkv`，再拆成完整 `[B,H,N,d]` 的 Q/K/V，之后才进行 scorer、Top-K 和 gather。因此 V0 的选择不会减少 QKV projection 本身的输入 token 数。
2. **是否构造完整 N×N Attention Matrix？** V0 sparse 路径把选中后的 `[B,H,K+1,d]` 输入 `scaled_dot_product_attention`，没有显式构造 `[B,H,N,N]`；Dense control 会执行完整序列 attention。需要区分“没有显式 Python Tensor”与 kernel 内部是否使用更省内存实现。
3. **未选择 Patch 如何保留信息？** selected attention output 被 scatter 到全长序列，未命中的位置为零；Encoder block 随后做 `x + attn_out`，所以未选 Patch 通过 residual 保留，并在下一层重新参加 scorer。
4. **每个 Head 如何合并？** 每个 Head 独立产生 `[K+1]` indices，attention 输出 scatter 到 `[B,H,N,d]`，再 transpose/reshape 拼接 head 通道，最后经过 `out_proj`。不同 Head 的选择集合不做 union；同一 Patch 可在多个 Head 中分别得到更新。
5. **梯度处理？** V0 保留 hard Top-K，同时用 `hard + soft - soft.detach()` 的 STE gate。前向 gate 为 1，反向经 scorer softmax 的 selected probability 传递 surrogate gradient。
6. **CLS 处理？** index 0 的 CLS 每个 Head 强制加入，gate 为 1；patch budget 只作用于 `x[:,1:]`。

## 主要显存占用

- fused QKV projection 的完整 `[B,N,3D]` 结果及其拆分视图；
- 完整 Q/K/V 的 autograd 保存；
- per-head gather 后的 selected Q/K/V；
- scatter 阶段的全长 `[B,H,N,d]` zero buffer；
- Dense control 或不受控的 attention kernel 中的 N×N 中间量。

现有 `scripts/train.py` 只记录 `torch.cuda.max_memory_allocated()`；本轮新增 smoke runner 同时记录 allocated/reserved，并记录 attention shape、QKV shape 和是否实际 materialize full matrix。

## V0 的优化机会

V0 先完整 QKV 再选择，无法把“选择前只计算 K、选择后计算 Q/V”的收益兑现。本轮 V3 保留 per-head gather/scatter/residual 语义，但拆开 Q/K/V：CLS Attention scorer 先计算全部 K 和 CLS Q，选中后复用 K，只对 selected states 做 Q/V projection。
