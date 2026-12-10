# 数据集索引

`data/datasets/` 是新实验的统一入口，采用“数据集 → Feature 来源/版本”的层级。`data/external/` 和 `archive/` 是物理存储区，不是新实验的命名入口。

| 入口 | 数据集 | Feature 来源 | 维度 | 主要用途 |
|---|---|---|---:|---|
| `data/datasets/camelyon16/uni` | CAMELYON16 | Hugging Face `torchmil/Camelyon16_MIL`，UNI | 1024 | 原始 MIL baseline、旧版 ReSA 验证 |
| `data/datasets/tcga_nsclc/uni2h` | TCGA-NSCLC（LUAD/LUSC） | Hugging Face `sofieneb/uni2h_features`，UNI2-h HDF5 | 1536 | ReSA-MIL v0/v1、baseline 对比 |
| `data/datasets/tcga_rcc/uni2h` | TCGA-RCC（KICH/KIRC/KIRP） | Hugging Face `sofieneb/uni2h_features`，UNI2-h HDF5 | 1536 | 后续 RCC 实验 |
| `data/datasets/bracs/conch_v1_5` | BRACS | LoC-Path-Data，CONCH v1.5 | 768 | BRACS 正式实验与机制审计 |
| `data/datasets/bcnb_her2/conch_v1` | BCNB-HER2 | LoC-Path-Data，CONCH v1 | 512 | BCNB-HER2 stage-1 验证 |
| `data/datasets/pathbench_gastric_her2` | PathBench Gastric HER2 | PathBench Gastric IHC-HER-2，UNI2 | 1536 | ReSA-MIL V3 后续实验 |

PathBench Gastric HER2 当前纳入 `NanFang-GC`（199）、`YNCH-GC`（248）、`YNFirst-GC`（228），共 675 个任务样本；`Zhefuyi-GC` 明确排除。该数据集暂不预设 train/val/test split，manifest 中标为 `UNASSIGNED`。

## 物理存储位置

- CAMELYON16 实际数据：`archive/legacy/WSI-MIL-Resarch/data/camelyon16/`。
- CAMELYON16 下载归档：`archive/legacy/WSI-MIL-Resarch/data/downloads/camelyon16_hf/`。
- TCGA UNI2-h 实际 HDF5：`data/external/uni2h_features/`，共 5 个 Cohort、1947 个文件；NSCLC/RCC 入口分别指向其 Cohort 子目录。
- BRACS 实际数据：`archive/worktrees/bracs_conch_v15/data/bracs_conch_v15/`。
- BCNB 实际数据：`archive/worktrees/bcnb_her2_conch_v1/data/bcnb_her2_conch_v1/`。
- PathBench Gastric HER2 实际数据：`data/datasets/pathbench_gastric_her2/`；兼容路径 `data/external/pathbench_gastric_her2` 为软链接，不产生第二份拷贝。

这些路径只保留一份 Payload，`data/datasets/` 不会造成第二份拷贝。

## 元数据位置

- 跨数据集 Manifest：`data/manifests/`。
- 历史固定 Split：`data/splits/`。
- HF 下载诊断样本：`data/samples/uni2h/`。
- PathBench Gastric HER2 manifest/report：`data/datasets/pathbench_gastric_her2/manifests/` 和 `acquisition_report.md`。

## 选择规则

- 新实验使用 `data/datasets/<dataset>/<feature_source>/`；PathBench 当前目录直接作为数据集入口。
- 查看真实物理目标：`readlink -f data/datasets/<dataset>/<feature_source>`。
- `data/camelyon16`、`data/downloads/camelyon16_hf` 和 `data/external/uni2h_features` 只作为历史脚本兼容路径，不在其下新增实验产物。
