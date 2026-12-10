# 数据目录约定

本目录只保留数据入口、轻量 Manifest/Split 和审计元数据。大型 Feature Payload 不复制、不按 Foundation Model 重复保存。

## 推荐入口：按数据集，再按 Feature 来源

```text
data/datasets/
├── camelyon16/uni/
├── tcga_nsclc/uni2h/          # LUAD + LUSC，UNI2-h，1536-d
├── tcga_rcc/uni2h/            # KICH + KIRC + KIRP，UNI2-h，1536-d
├── bracs/conch_v1_5/           # CONCH v1.5，768-d
└── bcnb_her2/conch_v1/         # CONCH v1，512-d
```

这个顺序适合实验：先回答“我要研究哪个数据集”，再明确“这个数据集使用哪个 Feature 来源”。同一数据集未来有多个 Encoder 时，只需在其下面增加新的 Feature 版本目录。

`data/datasets/` 中的内容是导航软链接，不是第二份数据。实际 Payload 位置见项目根目录 `DATASETS.md`。

## 实际存储与兼容路径

- CAMELYON16 实际数据：`archive/legacy/WSI-MIL-Resarch/data/camelyon16/`。
- CAMELYON16 下载归档：`archive/legacy/WSI-MIL-Resarch/data/downloads/camelyon16_hf/`。
- TCGA UNI2-h 实际 HDF5：`data/external/uni2h_features/`。
- BRACS/BCNB 实际数据：对应 `archive/worktrees/*/data/`。
- `data/camelyon16/` 与 `data/downloads/camelyon16_hf/` 仅作为旧脚本兼容入口，指向上述真实位置，不是独立副本。

`data/manifests/` 保存跨数据集索引，`data/splits/` 保存历史固定划分；它们是元数据，不是 Feature Payload。`data/samples/uni2h/` 保留 HF 下载诊断样本，作为来源审计证据。

## CAMELYON16 历史审计摘要

- 来源：Hugging Face `torchmil/Camelyon16_MIL`。
- WSI 总数：399；官方 train 270、test 129。
- 当前固定划分：train 216、validation 54、test 129。
- Feature：二维矩阵 `[N,1024]`；坐标、patch label 与 Feature 数量匹配；未发现 NaN、Inf 或空 Feature 文件。
- `coords` 和 `y_inst` 只用于定位、可视化和实例级评估，不参与当前 baseline 的训练监督。

新实验不要在兼容路径下新增文件；请使用 `data/datasets/` 入口，并在配置中记录数据集、Feature 来源和维度。
