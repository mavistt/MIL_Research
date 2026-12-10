# 实验索引

HPC 上的完整结果入口位于 `/data2/lyt/WSI-MIL-ReSA-MIL/experiments/` 和 `/data2/lyt/WSI-MIL-ReSA-MIL/results/`。这些入口可能是指向归档 worktree 的本地软链接，不会提交到 GitHub。

## 架构

- V0：`archive/worktrees/v0_multiseed_crossdataset`
- V1：`archive/worktrees/v1_smoke_validation`
- V2：`archive/worktrees/v2_history`
- V3：`archive/worktrees/v3_attention_hybrid_selection`

## 机制与效率

- V0 core mechanism validation
- BRACS mechanism audit
- V0/V1 ablation
- low-budget training/inference
- PathBench candidate bag-length audit

每个实验记录数据集、feature extractor、模型版本、seed、配置文件、checkpoint 路径和结果摘要。原始数据与 checkpoint 只留在 HPC。
