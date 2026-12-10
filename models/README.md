# 模型架构索引

模型架构的版本和实现入口如下。归档 worktree 是不可混淆的历史快照；主线代码仍以根目录 `src/` 为准。

| 入口 | 版本/含义 | 主要快照 |
|---|---|---|
| `models/v0` | ReSA-MIL v0：稀疏候选选择主线 | 根目录 `src/models/revisitable_sparse_attention`；`archive/worktrees/v0_multiseed_crossdataset` |
| `models/v1` | ReSA-MIL v0.1/v1：global-conditioned scorer 与 smoke validation | `archive/worktrees/v0_ablation`、`archive/worktrees/v1_smoke_validation` |
| `models/v2` | ReSA-MIL v2：历史开发和正式训练 | `archive/worktrees/v2_history` |
| `models/v3` | ReSA-MIL V3：attention-derived hybrid selection | `archive/worktrees/v3_attention_hybrid_selection` |
| `models/baselines` | ABMIL、CLAM-SB、DSMIL、TransMIL、mean pooling、dense 等对照模型 | `archive/worktrees/baseline_sync`、`archive/worktrees/dense_sync` |

BRACS/CONCH 与 BCNB/CONCH 是数据集 + feature extractor 组合，不把它们误命名成 ReSA 的架构版本；它们的实验快照在 `archive/worktrees/bracs_conch_v15` 和 `archive/worktrees/bcnb_her2_conch_v1`。

## V3 当前入口

V3 的可见入口只包含模型代码和 V3 专属实验结果：

- 代码：`models/v3`；核心实现位于 `hybrid/`
- 配置：`archive/worktrees/v3_attention_hybrid_selection/configs/experiments/revisitable_sparse_attention/attention_hybrid/`
- 结果：`experiments/architectures/v3_attention_hybrid_selection`
- 说明：`models/V3.md`

V3 完整 worktree 中的 `data/`、下载审计、`hdf5_diagnostics/sample_*`、旧 baseline 报告和历史 phase 报告属于继承来的复现材料，不是当前 V3 smoke test 的输入。当前 smoke test 使用 synthetic 数据，且记录为未访问 HDF5/Test 数据。
