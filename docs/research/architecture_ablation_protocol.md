# ReSA-MIL v0：架构消融与机制验证实验方案

版本：v1.0（审阅修订版）
阶段：Phase 2D — Architecture Ablation & Mechanism Validation
仓库：mavistt/MIL_Research
基础分支：research/revisitable-sparse-attention
协议基准版本：b8006d3d92aec9c00e7e3ba60d1a786ddd02f2f9

本文是本阶段正式实施协议，不是已完成的实验报告。它不授权读取
Test，也不授权修改正在运行的 Phase 2C 任务。

## 1. 研究目标

本阶段验证 ReSA-MIL v0 的三个机制：可学习 Patch Selection、
Head-wise Independent Selection、Layer-wise Revisitable Selection，并
评估 10%、25%、50% Selection Budget。统一使用冻结 UNI2-h 1536 维
Features、TCGA-NSCLC 以及既有 patient-level seed-1234 split。

Train 为 734 WSI/670 patients，Val 为 207 WSI/192 patients，Test 为
112 WSI/94 patients。Test 全程冻结。训练配置固定为 hidden_dim=256、
heads=8、layers=2、MLP ratio=4、dropout=0、Adam、lr=1e-4、
weight_decay=1e-5、最多 30 Epoch、patience=8，并以 Val WSI AUROC
选择 Best Checkpoint。

## 2. 实验矩阵

| ID | 变体 | 选择策略 | 层间选择 | Head 选择 | Budget |
|---|---|---|---|---|---:|
| M0 | Dense | 全量 | 全量 | 全量 | 100% |
| M1 | ReSA v0 | Learned scorer | Dynamic | Independent | 25% |
| M2 | Frozen Scorer | 冻结 scorer | Dynamic | Independent | 25% |
| M3 | Static ReSA | Learned scorer | 固定首层索引 | Independent | 25% |
| M4 | Shared ReSA | Head score 平均 | Dynamic | Shared | 25% |
| M5 | Uniform Random | 均匀无放回随机 | 层间独立 | Independent | 25% |
| M6 | ReSA-10 | Learned scorer | Dynamic | Independent | 10% |
| M7 | ReSA-50 | Learned scorer | Dynamic | Independent | 50% |
| T0 | ReSA-100 | 全选 | Dynamic 接口 | Independent | 100% |

M1 复用已训练 ReSA-25% Seed 0 Checkpoint，前提是新 harness 通过
严格的数值、梯度和配置等价性验证。M2/M3/M4/M5 是 P0；M6/M7 为
P1。当前阶段不启动多 Seed、Test Evaluation 或其他数据集。

## 3. 机制隔离

### M2：Frozen Scorer

使用与 M1 相同初始化的 scorer，但冻结 scorer 参数并从 optimizer 中
排除。scorer 仍作用于当前层表示，因而保留动态选择和输入端
straight-through 代理梯度；不能把 M2 称作 Uniform Random。

### M3：Static ReSA

首层为每个 Head 计算 indices 与 ST gate；同一次 forward 的后续层
复用首层 indices/gate。完整 Token Sequence、Scatter、Residual 和
MLP 都保留，未选 Patch 不会永久删除。缓存不跨 WSI、batch 或
forward。后续 scorer 不参与决策，也不将其梯度当作通过条件。

### M4：Shared ReSA

每层先计算 per-head score，再在 Head 维度求平均并产生一套 Top-K。
所有 Head 使用相同 indices/gate，但 Q/K/V 投影和 Attention 仍按 Head
独立执行。必须同时报告 Head union coverage，不能把 Shared 当作合并
Attention Heads。

### M5：Uniform Random

每个 WSI、layer、head 均匀无放回抽取 K 个 Patch，CLS 永远保留。
随机种子由训练 Seed、Slide ID、Layer、Head 和 Patch 数量通过 SHA-256
稳定派生。同一 WSI 的选择不依赖全局 RNG 消耗；不读取标签。

预算定义为 K=ceil(b*M)，M 不含 CLS。100% 只做 Dense/ReSA eval
Forward Equivalence，不做训练结论。

## 4. Stage A：已有 Checkpoint 机制诊断

使用已有 ReSA-25% Seed 0 Best Epoch 2 Checkpoint，eval/no_grad：

1. 复现原始 207 张 Val WSI 预测和 AUROC；
2. 保存每张 WSI、每层、每 Head 的 Patch indices；
3. 计算 Head Jaccard、Layer Jaccard、Head-wise new-selection rate、
   Layer union new-selection rate、Global union coverage 和 selection
   multiplicity；
4. 执行固定权重干预：
   - I0：原始 Dynamic/Independent；
   - I1：第二层复用第一层 indices；
   - I2：每层 Head score 平均后共享 indices；
   - I3：均匀随机 indices，固定 5 个随机种子。

统计集合排除 CLS。相同集合大小时，若 Jaccard 为 J，则新增比例为
(1-J)/(1+J)，不是 1-J。当前只有 2 层，不能声称观察到真正
“离开后再次返回”的三层以上 return-after-gap 现象。没有 ROI 时，
选择热图只能说明路由分布，不能说明病灶定位质量。

## 5. Stage B0：实现与门禁

所有新增内容放在独立 worktree/branch：

    src/models/revisitable_sparse_attention/ablation/
    configs/experiments/revisitable_sparse_attention/ablation/
    scripts/revisitable_sparse_attention/ablation/
    tests/revisitable_sparse_attention/test_ablation_*.py
    reports/revisitable_sparse_attention/ablation/
    outputs/revisitable_sparse_attention/ablation/

通过 selection policy 注入策略，不复制漂移的 Attention 内核。默认
M1 必须与旧 v0 在同权重、同输入、同精度下 indices、logits、loss、
共享参数梯度和 scorer 梯度一致。必须通过：

- 原有 35 项回归测试；
- M2 冻结和 Backbone 更新测试；
- M3 跨层 indices/gate 缓存测试；
- M4 同层各 Head indices 一致、QKV 仍独立；
- M5 可复现均匀无放回抽样；
- Budget/CLS 数量和 100% Forward Equivalence；
- 不同 Bag 长度 Forward/Backward；
- 最大 47,520-patch Train Bag 的真实 Forward/Backward/Optimizer Step。

每轮保存 latest checkpoint、best checkpoint、optimizer、epoch、best
state、early-stop counter、RNG 和 DataLoader generator state；写入采用
原子替换。若无法保证恢复后顺序完全一致，必须明确披露。

## 6. Stage B1/C

只有 B0 和 GPU 资源门禁通过后，按 M3 → M2 → M5 → M4 顺序完成 Seed 0
完整 Train/Val 训练。M6/M7 后置。确认阶段优先对 M1/M2/M3/M4/M5
完成 Seed 0/1/2。报告每个 Seed、Mean ± sample Std、同 Seed 配对差值，
并使用患者级 cluster bootstrap（固定 2000 次）计算配对置信区间。

效率测试必须在同 GPU、同输入和同精度下完成，10 次 warm-up、30 次
测量；端到端 Forward 不启用 trace，Forward+Backward 单独测量，trace
阶段另行统计。报告 median、P90、allocated/reserved Peak Memory 和
真实 Bag size。

## 7. 解释边界

M1 优于 M2/M5 才能支持 learned routing 的独立价值；M1 优于 M3 且
I1 下降才支持 revisitable 机制的任务价值；M1 优于 M4 只能支持
Independent selection 在当前配置下更有用，不能直接宣称 Head 学到
不同病理语义。任何 Selection Diversity 结果都不等于病理证据质量。
没有真实 ROI/专家标注时，不报告病灶定位结论。

本轮只提交代码、配置、测试、协议和适合版本控制的汇总结果；不提交
HDF5、Feature Cache 或 Checkpoint。
