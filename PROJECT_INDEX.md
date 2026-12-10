# WSI-MIL-ReSA-MIL 项目索引

本目录现在是 WSI-MIL-ReSA-MIL 的唯一项目入口。不同数据集、模型架构和机制验证不再通过顶层 worktree 名字区分，而是通过下面的索引定位；原始 Git worktree 和旧项目仍保存在 `archive/` 中，便于复现和回滚。

## 先看哪里

| 需求 | 入口 |
|---|---|
| 运行/修改当前代码 | `src/`、`scripts/`、`configs/` |
| 查看数据集及 feature 来源 | `data/datasets/`、`DATASETS.md` |
| 查看 v0/v1/v2/新架构 | `models/` |
| 查看机制验证、消融、效率和审计 | `experiments/` |
| 查看结果 | `results/`；若要追溯完整快照，进入对应的 `archive/worktrees/` |
| 查看原始分支版本 | `archive/worktrees/` |
| 查看旧的非 Git 工程 | `archive/legacy/WSI-MIL-Resarch/` |

## 当前主线

当前主线 worktree 是 `research/revisitable-sparse-attention`，位于项目根目录。它包含 TCGA 的 UNI2-h 数据管线、ReSA-MIL v0 主线实现以及已有的 phase 2/3 结果。

今后的新实验建议：

1. 从主线创建分支；
2. 实验结果写入 `experiments/<类别>/<实验名>/` 或对应的 `results/`；
3. 在实验目录放置 README，至少记录数据集、feature extractor、模型版本、seed、配置文件、checkpoint 和结果路径；
4. 实验完成后删除临时 worktree，保留分支和结果，不再在项目顶层创建 `WSI-MIL-ReSA-MIL-*` 目录。

## 目录约定

```text
WSI-MIL-ReSA-MIL/
├── data/
│   └── datasets/                 # 统一的数据集入口；大型数据使用软链接，不复制
├── models/                       # v0、v1、v2、v3 的入口说明/链接
├── experiments/                  # 按实验目的分类的结果入口
├── results/                      # 按数据集/模型归档的可读结果入口
├── archive/
│   ├── worktrees/                # 原有 Git worktree，按语义重命名
│   └── legacy/                   # 非 Git 的旧项目和历史结果
├── src/ scripts/ configs/ tests/ # 主线代码
└── PROJECT_INDEX.md              # 本文件
```

## 追溯原则

索引中的软链接只提供入口，不改变结果文件本身。每个归档 worktree 保留原始分支、HEAD commit、报告、日志、输出和未提交实验产物。`archive/MIGRATION_MANIFEST.tsv` 记录本次整理前后的路径映射。
