# Worktree 整理说明

本次整理只做归档、重命名和入口链接，不删除实验结果，不合并或改写任何 Git 分支历史。

## 语义分类

- `archive/worktrees/baseline_sync`：ABMIL 等官方 baseline 结果同步
- `archive/worktrees/dense_sync`：Dense baseline 结果同步
- `archive/worktrees/v0_multiseed_crossdataset`：ReSA v0 多 seed、跨数据集
- `archive/worktrees/v1_smoke_validation`：ReSA v1 smoke/小规模验证
- `archive/worktrees/v2_history`：ReSA v2 历史与正式训练
- `archive/worktrees/v3_attention_hybrid_selection`：V3，新架构 attention-derived hybrid selection
- `archive/worktrees/low_budget_training`：低预算训练
- `archive/worktrees/low_budget_inference`：低预算推理
- `archive/worktrees/mechanism_validation`：ReSA v0 核心机制验证
- `archive/worktrees/bracs_resa_mechanism_audit`：BRACS 上的机制审计
- `archive/worktrees/bracs_conch_v15`：BRACS + CONCH v1.5 数据/模型实验
- `archive/worktrees/bcnb_her2_conch_v1`：BCNB-HER2 + CONCH v1 数据/模型实验
- `archive/worktrees/test_evaluation`：v0/v1/v2 冻结 checkpoint 测试评估
- `archive/worktrees/pathbench_candidate_bag_length_audit`：PathBench 候选数据集与 bag length 审计

## 可回滚性

Git worktree 通过 `git worktree move` 移动，分支和 worktree 管理信息同步更新；若要恢复旧布局，可依据 `archive/MIGRATION_MANIFEST.tsv` 反向移动。非 Git 的 `WSI-MIL-Resarch` 只做目录归档，没有删除。
