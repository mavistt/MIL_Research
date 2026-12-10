# 数据集入口（HPC）

入口按“数据集 → Feature 来源/版本”组织。这里是导航软链接或本地数据目录，不复制大型 Payload：

```text
camelyon16/uni/
tcga_nsclc/uni2h/
tcga_rcc/uni2h/
bracs/conch_v1_5/
bcnb_her2/conch_v1/
pathbench_gastric_her2/   # PathBench Gastric HER2，UNI2，675 个任务样本
```

PathBench Gastric HER2 的三组数据为 `NanFang-GC`、`YNCH-GC`、`YNFirst-GC`；`Zhefuyi-GC` 不在本项目任务范围内。其 manifest、坐标和采集报告位于该目录下。

不要再使用旧的扁平命名（`camelyon16_uni`、`tcga_uni2h` 等）作为新实验入口；它们只在历史归档中保留。实际物理存储、维度、来源和许可见项目根目录 `DATASETS.md`。
