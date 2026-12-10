# 数据集索引

`data/datasets/` 是统一的数据集入口。这里优先按“数据集 + feature extractor/版本”命名，避免只写 `data` 或 `features` 造成混淆。

| 目录 | 数据集 | Feature 来源 | 维度 | 主要用途 |
|---|---|---|---:|---|
| `camelyon16_uni` | CAMELYON16 | Hugging Face `torchmil/Camelyon16_MIL`，`features_UNI` | 1024 | 原始 MIL baseline、旧版 ReSA 验证 |
| `tcga_uni2h` | TCGA KICH/KIRC/KIRP/LUAD/LUSC | Hugging Face `sofieneb/uni2h_features`，UNI2-h HDF5 | 1536 | ReSA-MIL v0、baseline 对比、跨癌种实验 |
| `bracs_conch_v1_5` | BRACS | LoC-Path-Data，CONCH v1.5 | 768 | BRACS 正式实验与机制审计 |
| `bcnb_her2_conch_v1` | BCNB-HER2 | LoC-Path-Data，CONCH v1 | 512 | BCNB-HER2 stage-1 验证 |

## 说明

- `tcga_uni2h` 当前通过软链接指向原有 `data/external/uni2h_features`，因此不会复制约 156G 的 HDF5 特征。
- `camelyon16_uni` 指向归档旧项目中的实际 CAMELYON16 数据；原来的 27G 特征和下载归档只保留一份。
- BRACS 和 BCNB 的数据仍放在各自的归档 worktree 中，统一入口通过软链接暴露；数据来源、许可和 manifest 见各自的 `README` 与 `reports/datasets/`。
- 旧代码中的 `data/camelyon16`、`data/external/uni2h_features` 等路径保持原样，便于历史命令复现；新的实验请使用 `data/datasets/` 入口并在配置中注明兼容路径。
