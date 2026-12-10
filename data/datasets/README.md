# 数据集入口（HPC）

数据不会提交到 GitHub。HPC 上的 canonical dataset 入口为：

- `camelyon16_uni`：CAMELYON16 + `features_UNI`，1024 维
- `tcga_uni2h`：TCGA + UNI2-h HDF5，1536 维
- `bracs_conch_v1_5`：BRACS + CONCH v1.5，768 维
- `bcnb_her2_conch_v1`：BCNB-HER2 + CONCH v1，512 维

实际路径和来源说明见项目根目录 `DATASETS.md`。原始 HDF5/NPY、下载归档和 checkpoint 由 `.gitignore` 排除，只保留轻量 manifest、来源说明和结果摘要。
