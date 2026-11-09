# Lab 1 E3 主比较预注册（hypothesis）

- 日期：2026-11-09
- 依据：老师 Lab 1 PDF 第 9.3 节（E3 主比较）；E1/E2 探索性结果仅用于选择 A/B，不构成结论。
- 本文件在第一次 E3 正式训练之前提交 Git；正式训练开始后不修改本文件、主要指标、种子或判定阈值。

## A / B 配置

- **A**：ResidualMLP，24 个残差块，`residual_alpha=inv_sqrt`（α = 1/√24）；width=256，He，ReLU，无归一化。
- **B**：ResidualMLP，24 个残差块，`residual_alpha=one`（α = 1）；其余同上。
- **唯一研究因素**：残差分支缩放系数 α（inv_sqrt vs one）。
- 参数量：A、B 均为 3,361,546（预检查确认）。

## 固定条件（A/B 与全部 seeds 完全相同）

- 数据：FashionMNIST，项目既有划分（train/val/cal/test = 53000/5000/2000/10000；data fingerprint `f9dbe33394abe5cf17a7c6f73e8c3e7c4ccf6283f83e237b223ab586ab26c980`）。
- 模型类别、深度、宽度、激活、初始化、归一化：ResidualMLP / 24 blocks / 256 / ReLU / He / none。
- 优化器与训练：AdamW，lr=0.001（由 E2 五候选按预定规则选出并冻结），weight_decay=0，batch=128，3 epochs，CPU 确定性模式，num_workers=0，test 评价关闭。
- 个人参数：Profile `P0de9b5` 仅用于 `lab1_optimizer=adamw` 等个人配置；E3 的 seed 由命令行显式覆盖为 1、2、3，不使用 Profile 的 base_seed。
- seeds：**1, 2, 3**（老师规定的三个共同 seed）。
- 每个 (配置, seed) 独立 RUN_ID，从零初始化，不覆盖任何已有运行。

## 主要指标与预期

- 主要指标 `m = final_val_accuracy`（每组的最终验证准确率）。
- 配对差：`Δ_s = m(A, s) − m(B, s)`，s = 1, 2, 3。
- 预期：三个 Δ_s 均为正（A 优于 B），依据 E2（seed=1355489063，单 seed 探索性观察）：
  - A（depth 24, inv_sqrt）：val accuracy 0.8576，ρT=0.139237。
  - B（depth 24, one）：val accuracy 0.6946，ρT=22.931913。
  - 该 +0.1630 的观察只是探索性依据，**不是 E3 的最终结论**，最终结论只由三个配对 seeds 的统计判定给出。
- 辅助解释指标：ρT、GI、AVD；不替换主要指标。

## 判定规则（PDF 9.3）

- 计算三个 Δ_s 的配对均值 Δ̄ 与样本标准差 sΔ（分母 n−1 = 2）。
- “差异已确立”当且仅当：三个 Δ_s **严格同号**，且 `|Δ̄| ≥ 2 sΔ`。
- 否则结论为“差异未确立”，并报告全部三个 Δ_s、均值与标准差。
- 不因结果修改主要指标、seed、阈值或判定规则。

## 推翻/失败条件

- 任一 Δ_s 与其余异号（或为 0），或 `|Δ̄| < 2 sΔ`，则不能声称 A 与 B 存在差异。
- 出现 NaN/Inf 或训练失败：如实记录失败原因与已完成轮数，不调 LR、不换 seed、不隐藏失败。
