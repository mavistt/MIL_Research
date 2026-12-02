# Conditional Evidence Retention for Frozen-Feature WSI-MIL
## 研究想法记录与第一阶段实验计划

**版本：** v0.1  
**日期：** 2026-12-02  
**所属项目：** MIL_Research  
**研究状态：** Research Hypothesis / Preliminary Validation  
**工作名称：** Set-Conditioned Patch Selection（SCPS）  
**中文名称：** 基于保留集合条件化的病理证据选择

---

# 1. 研究定位

## 1.1 研究背景

Whole Slide Image（WSI）通常包含成千上万个 Patch。通过预训练的 Pathology Foundation Model 提取 Patch Embeddings 后，可以将 WSI 表示为一个 Feature Bag：

\[
X=\{x_1,x_2,\ldots,x_N\},\qquad x_i\in\mathbb R^D
\]

传统 Multiple Instance Learning（MIL）使用聚合器将这些 Patch Features 转换成 WSI-level Representation，最终完成分类或预后预测。

典型方法包括：

- Mean Pooling
- ABMIL / Gated-ABMIL
- CLAM
- DSMIL
- TransMIL
- LongMIL
- MambaMIL

当前研究重点是：在冻结 Foundation Model Encoder 的条件下，如何更有效地利用 Patch Features，改善 WSI-level Evidence Aggregation。

## 1.2 核心问题

现有方法经常根据 Patch 的注意力分数、重要性或者与其他 Patch 的相似度决定保留哪些 Patch。

但是，一个 Patch 是否冗余，可能不仅取决于它本身，还取决于当前已经保留了哪些其他 Patch。

例如：

- Patch A 和 B 表达相似的组织信息。
- A、B 同时存在时，删除任意一个可能影响很小。
- 删除 A 后，B 成为该类组织唯一的代表。
- 此时继续删除 B，可能造成更大的信息损失。

因此，我们提出一个研究问题：

**Patch 的可删除性是否具有集合条件依赖？**

换言之：

一个 Patch 的边际价值是否会随着其他 Patch 的删除而变化？

## 1.3 研究假设

H1：同一个 Patch 在不同保留集合下的删除影响可能不同。

H2：动态重新评估 Patch 的删除影响，可能比只计算一次静态重要性更好地保留诊断证据。

H3：在相同 Patch Budget 下，条件化选择有可能改善分类性能、病灶区域覆盖率或计算效率。

以上均为待验证假设，不是已经成立的结论。

---

# Research Scope and Interpretation

当前 M4/M5 实验的首要目的，是检验 **Conditional Removability 是否存在于冻结的 WSI Foundation Model Features + MIL 场景中**。这是一项 Selection Diagnostic，而不是证明 SCPS 已经具有创新性、临床价值或完整方法性能的实验。Smoke Test 只能验证实现正确性、数值一致性和运行稳定性，不能作为研究假设成立的证据。

本研究必须区分以下三个层次：

1. **Phenomenon：条件依赖现象**

   Patch 的删除影响是否依赖当前保留集合？也就是，同一个 Patch 的 \(d_i(S)\) 是否会随着其他 Patch 被删除而发生可测量变化，进而导致 Static 与 Dynamic 排名发生变化。这是 M4/M5 第一阶段最直接要回答的问题。

2. **Utility：实际选择价值**

   在相同 Token Budget、相同 Teacher、相同 WSI 和相同数据划分下，条件化选择是否能够改善病灶证据保留、预测表现或计算效率。这里的“证据保留”必须通过独立的 CAMELYON16 病灶标注进行评估，不能只依据 Teacher 的预测变化。

3. **Method：可发展的方法模块**

   如果前两个层次得到支持，能否进一步将这种现象发展为轻量、可训练、可插拔的 Selection Module，例如在冻结 Foundation Model Encoder 的前提下训练 Student Aggregator 或 Router。Method 层不是当前 M4/M5 Diagnostic 已经证明的结论。

## Prediction Sensitivity Is Not Pathology Value

JS Prediction Difference 只表示模型预测对删除操作的敏感度：

\[
d_i(S)=JS\left(p_T(S),p_T(S\setminus\{x_i\})\right)
\]

它不等于 Patch 的真实病理诊断价值，也不等于临床可解释性。一个 Patch 可能对当前 Teacher 很敏感但并不对应病灶；反之，真实病灶证据也可能因为冗余、模型偏差或聚合器行为而产生较小的预测变化。因此，病灶覆盖率、病灶命中率和预算—证据曲线必须使用经过验证的 XML/Mask 与 Feature Coordinates 映射独立评估。

当前仓库审计未发现可用的 XML、Mask 或原始 SVS 标注文件。现阶段不得把 \(y_{\mathrm{inst}}\) 或数据集 patch label 自动等同于已验证的几何病灶标注，也不得报告未经映射验证的 Lesion Coverage@K 或 Lesion Hit Rate@K。

## Frozen Teacher Diagnostic Versus Complete Method

当前 M4/M5 使用已经训练好的冻结 Gated-ABMIL Teacher，只比较不同 Selection 规则对同一个 Teacher 输出的影响。这种设计用于控制变量，属于 Selection Diagnostic：

- 它可以检验集合条件依赖、Static/Dynamic 排名变化和初步预算行为；
- 它不能证明一个可训练 Router 或 SCPS 模块在端到端训练后仍然有效；
- 如果 Phenomenon 和 Utility 得到支持，后续仍需训练 Student Aggregator，比较 Full-Bag Teacher、Compressed Student、不同 Aggregator 以及不同 Seed 下的完整方法性能。

因此，当前结果不得表述为“SCPS 已经优于现有方法”，而应表述为“在冻结 Teacher 的受控条件下，对条件化删除敏感度进行诊断”。

## Novelty Check

以下工作是明确的 Novelty Check 对象：

- **CoRePrune**：检查 Conditional Removability、删除影响重估和集合条件依赖是否已经覆盖本研究的核心机制；
- **DeCo-MIL**：检查其动态/条件化证据压缩、MIL 选择或重排序机制是否与 M4/M5 在问题定义或算法层面重叠；
- **CICS**：检查 Context-aware Compression、Global Memory、Proximity-aware Dynamic Selection 以及其动态选择更新过程是否已经覆盖本研究主张。

不得把 Conditional Removability 这个术语、普通 Dynamic Re-ranking、Attention Top-K 或“删除后重新排序”直接声称为原创贡献。只有在完成论文、公式、代码和实验设置的逐项比较后，才能界定 M4/M5 与上述方法的实质差异；如果已有工作已覆盖核心机制，应收窄或改变研究主张。

## Go/No-Go Criteria

只有同时满足以下条件，才进入 Router 开发：

- **Phenomenon Go：** 在预注册的 WSI、Budget 和 Seed 设置下，Dynamic 的条件删除影响相对 Static 出现稳定且可重复的排名变化，而不是单个 WSI 或单个 Seed 的偶然现象；
- **Utility Go：** 在相同 Token Budget 下，Dynamic 相对 Static 或其他对照至少在病灶证据保留、预测表现或计算效率中的一个主要目标上显示可解释且可复现的收益，并且没有用 Test 调参；
- **Stability Go：** 至少在 Seed 0、1、2 以及预先指定的 Validation WSI 上方向一致，汇总结果以 Mean ± Std 报告；
- **Novelty Go：** CoRePrune、DeCo-MIL、CICS 等 Novelty Check 完成后，仍存在清晰、非术语层面的研究缺口。

若只观察到排序变化但没有独立病灶证据或任务效用，结论只能停留在 Phenomenon；若排序变化不稳定、效用不存在或与已有方法等价，则应 No-Go，停止 Router 开发并重新界定研究问题。任何 Smoke Test 通过都不自动触发 Go。

---

# 2. 相关研究与创新边界

必须先确认已有工作，不能把普通的动态注意力、特征压缩或 Prototype 机制当作新贡献。

## 2.1 CoRePrune（2026）

From Token Importance to Conditional Removability: Rethinking Visual Token Pruning in Multimodal Large Language Models.

论文：https://arxiv.org/abs/2609.26484

核心启发：

- Token 的重要性不等于它是否可以安全删除。
- 删除影响与当前表示层级有关。
- 删除影响也可能依赖当前已经删除的 Token 集合。
- 因此需要重新评估当前候选的删除价值。

本研究希望将其 Conditional Removability 思想迁移到冻结 Feature 的 WSI-MIL。

注意：CoRePrune 是 MLLM 视觉 Token Pruning 工作，不是 WSI-MIL 方法。迁移后是否有效需要实验验证。

## 2.2 CICS（AAAI 2026）

Content-aware Information Compression and Selection for Whole Slide Image Analysis.

论文：https://ojs.aaai.org/index.php/AAAI/article/download/38350/42312

这是必须重点对比的直接相关工作。

CICS 包含：

1. Context-aware Compression（CAC）：通过可学习的压缩函数降低 Feature 维度。
2. Global-Proximity Selective Attention（GPSA）：利用全局记忆和相邻区域信息进行动态实例选择。
3. 通过更新 Global Memory 和局部上下文，选择具有较高信息价值的实例。

它已经解决了 WSI 中的上下文感知压缩与动态选择问题。

因此，本研究不能仅仅声称：

- 使用 Context 做 Patch Selection；
- 使用动态注意力；
- 结合局部与全局信息；
- 根据当前上下文更新重要性。

这些都可能与 CICS 重叠。

**可能的差异方向：**

CICS 通过上下文注意力和全局记忆判断哪些实例值得选择。

本研究拟进一步研究：

通过反事实删除实验，直接估计一个 Patch 在当前保留集合下的边际删除影响，并在集合变化后重新计算。

也就是研究：

\[
\text{Conditional Marginal Removal Impact}
\]

但这一差异目前只是研究假设。必须进一步检查 CICS 的完整实现及其他相关工作，确认是否已经存在等价机制。

## 2.3 PTCMIL（Medical Image Analysis，2026）

PTCMIL: Multiple Instance Learning via Prompt Token Clustering for Whole Slide Image Analysis.

论文：https://doi.org/10.1016/j.media.2026.104013

主要方法：

- Learnable Prompt Tokens；
- Slide-specific Clustering；
- Token Merging；
- Compact Cluster Prototypes。

启示：普通 Prototype、Slot、Token Clustering 和 Token Merging 已经有较多相关研究，不能直接作为我们的创新点。

---

# 3. 数学定义与拟议方法

## 3.1 基本定义

给定一个 WSI 的 Feature Bag：

\[
X=\{x_1,\ldots,x_N\}
\]

设已经训练好的 Teacher Aggregator 为：

\[
f_T(S)
\]

其中 \(S\subseteq X\) 是当前保留的 Patch 集合。

定义：

\[
p_T(S)=\operatorname{Softmax}(f_T(S))
\]

## 3.2 条件化删除影响

对于当前集合 \(S\)，考虑删除 Patch \(x_i\) 后，Teacher 输出发生的变化：

\[
d_i(S)=
JS\left(
p_T(S),
p_T(S\setminus\{x_i\})
\right)
\]

其中 JS 表示 Jensen-Shannon Divergence。

解释：

- \(d_i(S)\) 较小：删除该 Patch 对当前模型预测影响较小。
- \(d_i(S)\) 较大：删除该 Patch 会明显改变模型预测，应优先保留。

需要强调：这是模型预测敏感度，不等于真实临床价值。

因此，还需要结合病灶区域标注及真实分类表现进行验证。

## 3.3 条件依赖的核心检验

从初始集合开始：

\[
S_0=X
\]

经过若干次删除：

\[
S_0\rightarrow S_1\rightarrow S_2
\rightarrow\cdots\rightarrow S_t
\]

对同一个 Patch 重新计算：

\[
d_i(S_0),d_i(S_1),\ldots,d_i(S_t)
\]

如果删除影响以及 Patch 排名发生明显变化，就说明静态重要性排序可能不足以描述 Patch 的可删除性。

这是第一阶段最需要验证的现象。

## 3.4 标签辅助的离线诊断

还可以计算：

\[
\Delta_i^{CE}(S;y)
=
CE(f_T(S\setminus\{x_i\}),y)
-
CE(f_T(S),y)
\]

它表示删除 Patch 后，真实标签对应的分类损失增加多少。

这个指标可以帮助判断预测变化是否真正影响任务表现。

但必须遵守：

- 只允许在训练集用于离线诊断和 Teacher Target 生成。
- 不允许使用 Validation/Test 标签决定实际 Patch Selection。
- 最终部署的 Router 不能依赖真实 WSI 标签。

---

# 4. 拟议架构：SCPS

暂定名称：

Set-Conditioned Patch Selection。

目标是形成一个能够插入现有 MIL Baseline 的可插拔模块。

## 4.1 第一阶段：Initial Selection

输入全部 Frozen Patch Features。

利用现有 Gated-ABMIL 或轻量评分网络产生初始排序。

## 4.2 第二阶段：Set-conditioned Re-evaluation

根据当前保留集合计算 Context Representation。

重新评估每个候选 Patch 的删除影响。

## 4.3 第三阶段：Iterative Selection

从当前集合中删除边际影响最小的一批 Patch。

更新集合，再次计算删除影响。

直到达到指定 Patch Budget。

## 4.4 第四阶段：Final Aggregation

输出筛选后的原始 Patch Features：

\[
X_{\mathrm{selected}}
\in\mathbb R^{K\times D}
\]

送入原有聚合器：

- Gated-ABMIL
- TransMIL
- 后续 LongMIL / MambaMIL

不改变原始 Feature Encoder。

## 4.5 未来可学习 Router

上述逐 Patch 反事实删除计算主要用于离线诊断，不能直接视为高效部署方案。

如果实验支持核心假设，下一阶段再训练轻量 Router：

\[
r_i=g_\theta(x_i,c(S))
\]

其中：

- \(x_i\)：Patch Feature；
- \(c(S)\)：当前保留集合的上下文表示；
- \(r_i\)：预测的条件化删除影响。

Router 学习逼近 Teacher 产生的条件化删除价值。

最终形成：

\[
\mathcal L=
\mathcal L_{\mathrm{task}}
+\lambda\mathcal L_{\mathrm{distill}}
+\mu\mathcal L_{\mathrm{ranking}}
\]

具体 Loss 和网络结构以后根据实验确定，不预先复杂化。

---

# 5. 数据集策略

## 5.1 CAMELYON16：第一阶段诊断数据集

现有 MIL_Research 仓库已经使用：

- 399 张 WSI；
- 216 Train；
- 54 Validation；
- 129 Test；
- 固定 split seed 1234；
- Frozen UNI Features；
- Feature Dimension 1024。

此前的三个 Seed 实验显示：

| Baseline | 平均 AUROC |
|---|---:|
| Mean | 0.5429 |
| ABMIL | 0.9774 |
| Gated-ABMIL | 0.9763 |
| CLAM-SB | 0.9848 |
| DSMIL | 0.9626 |
| TransMIL | 0.9588 |

以上数值需要在正式实验前与仓库中的实际结果重新核对。

CAMELYON16 的问题是分类指标可能已经接近饱和。

所以不能仅以 AUROC 是否从 0.977 提升到 0.980 判断研究是否成功。

它更重要的价值在于：

**病灶区域标注可以用于检查筛选后的 Patch 是否仍覆盖真正的肿瘤证据。**

如果现有 Patch 坐标与 XML/Mask 标注能够正确对应，可以计算：

\[
LesionCoverage@K=
\frac{
\operatorname{Area}
(A\cap\bigcup_{i\in S_K}P_i)
}{
\operatorname{Area}(A)
}
\]

其中：

- \(A\)：病理标注的肿瘤区域；
- \(P_i\)：被选中 Patch 的空间区域；
- \(S_K\)：最终保留的 K 个 Patch。

同时计算病灶命中率及不同预算下的区域保留情况。

如果坐标、Patch 尺寸或标注映射无法可靠验证，则不报告该指标。

## 5.2 更复杂的数据集：后续主要验证

优先检查：

- TCGA-BRCA：IDC vs ILC；
- TCGA-NSCLC：LUAD vs LUSC。

其中 TCGA-BRCA 的 IDC/ILC 分类是值得优先考虑的任务。

CICS 已在包含 952 张 WSI 的 BRCA 亚型任务上进行评估，因此也有利于后续进行公平的相关方法对比。

但不允许为了赶进度直接引入未经核验的数据。

先检查本地已有 Feature Cache 和数据划分，再决定是否增加数据集。

---

# 6. 第一阶段具体实验设计

## 6.1 核心目标

第一阶段不是训练一个完整的新网络。

而是回答：

**条件化重新评估是否真的比静态 Patch Selection 更有效？**

## 6.2 Teacher

优先使用现有 Gated-ABMIL。

理由：

- 已有成熟实现；
- 已有 Baseline；
- 可以获取 Patch Attention；
- 比 TransMIL 更容易实现和诊断逐 Patch 删除影响；
- 便于将变量限制在 Selection 上。

使用三个共同 Seed：

\[
\{0,1,2\}
\]

优先复用仓库中已有的合法 Checkpoints。

如果 Checkpoint 不存在，按照原有 Baseline 配置训练，不改变 Encoder、Split 和其他训练参数。

## 6.3 对照组

| 编号 | 方法 | 作用 |
|---|---|---|
| M0 | Full Bag | 完整特征基准 |
| M1 | Random Top-K | 随机选择 |
| M2 | Attention Top-K | 静态重要性选择 |
| M3 | Feature Diversity Selection | 多样性选择 |
| M4 | Static Removal Sensitivity | 只计算一次删除影响 |
| M5 | Dynamic Conditional Removal | 删除后重新计算删除影响 |

M4 和 M5 是最重要的直接对照。

二者的区别只有：

M4：在完整 Bag 上计算一次删除影响，之后不更新。

M5：每次删除后，根据当前保留集合重新计算删除影响。

这有利于控制变量。

后续必须增加 CICS 的公平对比，不能只与传统 Top-K 比较。

## 6.4 Patch Budget

使用以下预算：

\[
K/N\in\{1\%,5\%,10\%,20\%,40\%\}
\]

每种方法在相同预算下比较。

不要只比较一个 K。

## 6.5 评价指标

### A. 分类能力

- AUROC
- AUPRC
- Accuracy
- F1
- Sensitivity at 95% Specificity

### B. 证据保留能力

- Lesion Coverage@K
- Lesion Hit Rate@K
- 不同 Budget 下的病灶区域保留曲线

### C. 条件依赖程度

- Static vs Dynamic Score Rank Correlation；
- Kendall Tau；
- Spearman Correlation；
- Top-K Selection Overlap；
- Patch Ranking Shift。

### D. 计算开销

- Selection Time；
- Total Inference Time；
- GPU Memory；
- 相对于 Full Bag 的计算量变化。

所有主要指标报告三个 Seed 的 Mean ± Std。

---

# 7. 实验执行顺序

## Phase 0：仓库审计

先检查：

1. 当前 Git Branch 和 Commit。
2. Git 工作区是否干净。
3. Dataset Loader。
4. UNI Feature Cache。
5. Patch Coordinate。
6. Annotation 文件及映射关系。
7. Gated-ABMIL 官方实现与 Checkpoint。
8. 原始 Baseline 训练及评估命令。
9. 已有三个 Seed 的结果。
10. 是否存在 TCGA Feature Cache。

不能假设记忆中的仓库状态与现在完全一致。

## Phase 1：验证条件依赖

使用 CAMELYON16 和现有 Gated-ABMIL。

首先进行：

- Full Bag Prediction；
- Static Deletion Sensitivity；
- Dynamic Deletion Sensitivity；
- Score Ranking Change；
- 固定 Budget 对照；
- 病灶覆盖率分析。

先在 Validation 上验证，不读取 Test。

## Phase 2：判断是否值得继续

如果发现：

- Patch 删除影响随保留集合发生变化；
- 动态选择在相同 Budget 下优于静态选择；
- 病灶覆盖率有所改善；
- 多 Seed 结果具有一致性；

则继续开发 Router。

如果排名变化很小，或者动态选择没有稳定收益，则重新审视研究假设，不要强行开发网络。

## Phase 3：学习型 Router

训练 Router 逼近离线 Teacher 的条件化删除影响。

保持 Encoder Frozen。

先接入 Gated-ABMIL，再接入 TransMIL。

## Phase 4：更复杂的数据验证

在 TCGA-BRCA 或 TCGA-NSCLC 上验证。

重点检查：

- 是否能在不同数据集上迁移；
- 是否对更困难的分类任务有效；
- 是否能够在相同 Token Budget 下保留更多有用证据；
- 是否优于 CICS 等相关工作。

---

# 8. 主要风险与停止条件

| 风险 | 处理办法 |
|---|---|
| CAMELYON16 分类太简单 | 关注压缩曲线和病灶覆盖率，不依赖单一 AUROC |
| Teacher 对自身预测过度自信 | 同时检查真实标签损失变化与病灶覆盖 |
| Dynamic Selection 计算过慢 | 先做离线诊断，再研究轻量 Router |
| 与 CICS 重合 | 详细比较算法、实现及消融，重新界定创新 |
| Feature 与 Annotation 坐标不一致 | 先做坐标审计，不报告未经验证的覆盖率 |
| 仅在一个 Dataset 有效 | 增加不同癌种或不同分类任务 |
| 仅 Oracle 有效 | 不能直接证明最终可部署方法有效 |

**停止条件：**

如果动态删除价值没有明显的集合依赖，或者在固定预算下无法优于静态选择，则不继续将 SCPS 作为主要创新方向。

---

# 9. 最终预期贡献（暂定）

如果上述假设得到充分支持，未来论文可以围绕三个方面展开：

1. **Problem Observation**：发现 WSI Patch 的边际删除价值可能依赖当前保留集合。
2. **Method**：设计基于条件化删除影响的 Patch Selection 模块。
3. **Experimental Evidence**：证明在相同 Feature Budget 下，能够更有效地保留诊断证据，并在不同 MIL Aggregator 和数据集上验证。

目前不预先承诺一定达到顶会创新标准。

必须经过系统的 Related Work Audit 和实验验证后，才能决定最终论文贡献。

---

# 10. 当前明确的下一步

现在只做以下事情：

1. 审计 `mavistt/MIL_Research` 当前代码和数据。
2. 保留所有已完成 Baseline。
3. 核对 Gated-ABMIL 三个 Seed 的 Checkpoints。
4. 检查 CAMELYON16 的 Patch Coordinates 与病灶标注能否正确对应。
5. 实现 Static vs Dynamic Deletion Sensitivity 诊断。
6. 在 Validation 上进行固定 Budget 实验。
7. 生成完整的分析报告。
8. 根据结果决定是否进入 Router 设计。

**当前不做：**

- 不重新训练 UNI。
- 不修改现有 Baseline 架构。
- 不立即开发复杂的 Transformer/MoE/Agent。
- 不立即引入新的训练框架。
- 不使用 Test 调参。
- 不把尚未验证的 SCPS 宣称为论文创新。

研究原则：

**先确认问题存在，再设计方法；先做可控实验，再增加模型复杂度；先证明机制有效，再考虑论文创新。**
:::

# 七、给 Codex 的具体执行指令

我建议不要让 Codex 一上来就写 Router、改模型或者重新跑全部 Baseline。

这次任务分为两个目标：

- **目标 A：** 将上面的研究记录正式写进 GitHub。
- **目标 B：** 在原有 MIL\_Research 基础上，开始第一阶段实验。

以下指令可以直接复制。将上面的研究文档全文和下面的指令一起发给 Codex。

```text

你现在负责继续我的 MIL_Research 项目。

GitHub:
https://github.com/mavistt/MIL_Research

本次研究方向：
Conditional Evidence Retention for Frozen-Feature WSI-MIL
暂定方法名称：Set-Conditioned Patch Selection (SCPS)

我会在本条消息前面提供完整的《研究想法记录与第一阶段实验计划》。
请将它作为本轮工作的研究依据。

========================
一、首先确认项目上下文
========================

不要直接开始修改代码。

首先检查：

1. 当前工作目录是否确实是 MIL_Research。
2. git remote、当前 branch、HEAD commit。
3. git status，确认是否存在未提交修改。
4. README、项目目录结构。
5. 现有 Dataset Loader 和 Feature Cache。
6. 训练入口、配置文件、Evaluation 代码。
7. Mean、ABMIL、Gated-ABMIL、CLAM-SB、DSMIL、TransMIL 的实际实现。
8. 现有训练 Checkpoint 和实验结果。
9. CAMELYON16 的 Feature、Coordinates、WSI Label。
10. XML/Mask 病灶标注是否存在，以及是否能与 Patch 坐标正确对应。
11. 是否已有 TCGA-BRCA、TCGA-NSCLC 等数据或 Feature Cache。

注意：

- 本仓库现有任务是 CAMELYON16。
- 使用冻结 UNI Feature。
- Feature Dimension 为 1024。
- 现有 split 为 216/54/129，seed=1234。
- 不要将这个仓库与我另外的 CRISP 冰冻病理项目混淆。
- 上述信息只是历史上下文，必须与实际代码核对。

如果工作区存在未提交修改，不要 stash、reset 或覆盖。
如果仓库或分支不符合预期，先报告，不要自行切换或破坏现有工作。

========================
二、正式保存研究文档
========================

将我提供的完整研究文档原样保存为：

docs/research/conditional_evidence_selection.md

保留所有内容：

- Research Motivation
- Research Hypotheses
- Related Work
- Mathematical Formulation
- Proposed Architecture
- Dataset Strategy
- Experimental Design
- Metrics
- Risks
- Stop/Go Criteria
- Future Router Design

不要将它简化成一份普通 README。

另外创建：

reports/conditional_evidence_selection/repo_audit.md

记录当前仓库的真实状态，包括：

- 实际分支和 Commit
- 数据集和 Split
- Feature Dimension
- Baseline 实现位置
- Checkpoint 位置
- 已有实验结果
- 数据及 Annotation 对齐情况
- 当前可以复用的代码

如果历史记录与当前代码不一致，以实际代码为准，并记录差异。

========================
三、建立独立实验分支
========================

在确认工作区干净后：

创建新分支：

research/conditional-evidence-selection

基于当前经过核验的 Baseline 分支创建，不要擅自回退到旧版本。

所有新增实验代码放在独立目录。

不要：

- 修改现有 Baseline 的核心实现；
- 改变原有数据划分；
- 覆盖现有 Checkpoint；
- 删除历史结果；
- 将新实验混入旧 Baseline 结果。

========================
四、第一阶段：验证核心研究假设
========================

这是本轮最重要的工作。

当前不开发完整 Router。

首先使用已有 Gated-ABMIL 作为冻结 Teacher。

优先复用现有 seed 0、1、2 的合法 Checkpoint。
如果不存在，检查现有训练入口，按照原有 Baseline 配置训练，不修改模型和训练超参数。

Teacher 只使用 Train 训练。

Validation 用于实验分析。

Test 完全冻结，不允许读取 Test 特征、标签或使用 Test 调参。

核心定义：

对于当前保留集合 S：

p(S) = Teacher(S) 的预测概率。

对于 Patch x_i：

d_i(S) = JS(p(S), p(S\{x_i\}))

d_i 越大，说明删除该 Patch 对模型预测影响越大。

请实现两种方法：

M4: Static Removal Sensitivity

在完整 Bag 上计算一次每个 Patch 的删除影响。
之后固定排序，不再更新。

M5: Dynamic Conditional Removal

从完整 Bag 开始：

1. 计算当前所有候选 Patch 的删除影响。
2. 删除其中影响最小的一批。
3. 更新当前保留集合。
4. 重新计算剩余 Patch 的删除影响。
5. 重复直到达到目标 Budget。

关键：

必须确保 M4 和 M5 的区别只有是否重新计算当前集合下的删除影响。

优先研究 Gated-ABMIL 的 Attention Pooling 是否可以通过解析公式实现批量 Leave-one-out 计算。

如果采用解析计算：
必须抽取随机 Patch，与逐个实际删除后重新 Forward 的结果进行数值一致性验证。

如果不适用，则使用批量 Masked Forward。

不要为了追求速度使用未经验证的近似公式。

========================
五、必须实现的对照组
========================

至少包括：

M0: Full Bag
M1: Random Top-K
M2: Attention Top-K
M4: Static Removal Sensitivity
M5: Dynamic Conditional Removal

如果现有代码容易复用，再增加：

M3: Feature Diversity Selection

所有方法必须使用：

- 同样的 Feature；
- 同样的 WSI；
- 同样的 Teacher；
- 同样的 Split；
- 同样的 Patch Budget。

Budget：

1%、5%、10%、20%、40%。

第一轮不要重新训练不同的 Aggregator。

先固定同一个 Teacher，单独评估 Selection 对模型预测的影响。

这样才能真正控制变量。

========================
六、评价与分析
========================

必须输出以下结果。

A. 分类表现：

- AUROC
- AUPRC
- Accuracy
- F1
- Sensitivity at 95% Specificity

B. Selection 机制：

- Static/Dynamic Rank Correlation
- Kendall Tau
- Spearman Correlation
- Top-K Overlap
- Patch Ranking Shift

C. 病灶证据：

如果 XML/Mask 与 Feature Coordinates 的映射经过验证：

- Lesion Coverage@K
- Lesion Hit Rate@K
- 不同 Budget 的病灶保留曲线

如果映射无法验证，不得编造结果。

D. 计算开销：

- Selection Time
- Total Inference Time
- GPU Memory
- 不同 Budget 的计算量

所有主要结果按照 seed 0、1、2 汇总 Mean ± Std。

需要同时生成 CSV 和可视化图表。

========================
七、实验执行顺序
========================

不要直接启动大规模实验。

第一步：

完成代码和数据审计。

第二步：

实现 Selection Diagnostic。

第三步：

运行单元测试和随机 Patch 的 Leave-one-out 数值一致性测试。

第四步：

先选取 Validation 中 8 张 WSI（尽可能包含 4 张阳性、4 张阴性），进行小规模 Smoke Test。

第五步：

检查运行时间、内存、指标计算及结果合理性。

通过后，如果计算资源允许，运行完整的 54 张 Validation WSI，三个 Seed。

如果缺少 Checkpoint 或 Feature，不要假装实验已经完成。
明确报告缺少的文件和准确的后续命令。

========================
八、暂时不要做的事情
========================

1. 不要立即开发 SCPS Router。
2. 不要重新训练 UNI。
3. 不要修改已有 Baseline。
4. 不要重新划分数据集。
5. 不要使用 Test 选择参数。
6. 不要立即引入复杂 Transformer、MoE 或 Agent。
7. 不要因为结果不理想就修改评价标准。
8. 不要宣称已经获得创新性。

特别注意 Related Work：

CICS (AAAI 2026) 已经包含 Context-aware Compression、Global Memory 和 Proximity-aware Dynamic Selection。

必须进一步检查其完整论文、公式、代码及实验设置。

需要明确：

我们的反事实删除影响重新计算，究竟与 CICS 有什么实质差异？

如果发现已有方法已经覆盖核心机制，应及时报告，不要强行保留当前创新定义。

========================
九、最终交付
========================

本轮完成后，给我：

1. 新研究文档的路径。
2. 仓库审计报告。
3. 新实验分支和 Commit。
4. 修改及新增的代码文件。
5. 数据和标注映射审计结果。
6. Smoke Test 结果。
7. 完整 Validation 实验结果（如果已完成）。
8. Static vs Dynamic 的核心对比图。
9. 当前研究假设是否得到支持。
10. 发现的问题和下一步建议。

如果代码和文档都已完成，可以提交并推送新分支，但不要合并到 main。

最终目标不是单纯完成代码，而是通过严谨的实验判断：

Conditional Removability 是否真的存在于 WSI Patch Features 中，
以及它是否能够带来传统静态 Selection 无法获得的收益。

请按照上述顺序执行，不要跳步。
```

---

# 八、我对整个研究安排的最终判断

有三件事特别重要。

**第一，不要把 CAMELYON16 的 AUROC 当成唯一评价标准。**

它的 ABMIL 已经达到很高的分类表现，继续追求 0.98 到 0.99 的提升可能意义有限。应该研究相同预算下能不能保留更多真实病灶证据。

CAMELYON16 官方提供 XML 病灶轮廓和二值 Mask，这正是我们可以利用的额外监督信息。citeturn682696search0turn682696search2

**第二，CICS 是我们必须正面比较的工作。**

我核对了它的 AAAI 2026 原文。它不仅仅是普通 Attention，而是通过区域划分、Global Memory 更新和局部邻域信息进行动态选择。因此，我们必须把反事实边际删除价值与这种上下文选择机制区分开。citeturn137609view0

后续可以优先考虑 TCGA-BRCA 的 IDC/ILC 亚型分类。CICS 已在这一任务上使用了 952 张 WSI 进行实验，具有一定的比较价值。citeturn137609view0

**第三，现阶段最重要的产出不是一个新模型，而是一个可靠的研究结论。**

**接下来的研究路线**

1. **记录 Idea**
   
   把研究动机、数学定义、相关工作、实验假设固定下来。
2. **复用 MIL\_Research**
   
   保留现有 UNI + Gated-ABMIL Baseline。
3. **验证 Conditional Removability**
   
   比较 Static 与 Dynamic，检查排名变化和病灶保留。
4. **判断研究价值**
   
   CAMELYON16 初步验证，必要时转向更困难的数据集。
5. **设计 Router**
   
   只有前面的证据支持假设，才开始训练新模块。

你现在只需要把研究文档和 Codex 指令一起交给 Codex。第一轮让它完成仓库审计、文档保存和诊断实验，不要提前进入复杂模型开发。

这份方案是当前的研究基线记录；后续如果修改 Idea，应更新 GitHub 中的研究文档及版本，而不是让研究方向随着每次讨论随意变化。
