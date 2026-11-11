# Lab 3 E3 主比较预注册（hypothesis_lab3）

- 日期：2026-11-11
- 依据：老师 Lab 3 PDF 第 9.3 节；E1/E2 为单 seed 探索性结果，仅用于选择 A/B 与 L*，不构成最终结论。
- 本文件在第一次 E3 额外 seed 训练之前提交 Git；此后不修改主要指标、seeds、L* 或判定阈值。

## 研究问题与 L*

- L0 = train_max = 256；L* = 1024 = 4L0，与 PDF 示例 M(4L0) 一致。
- 主要指标：test 在 L* 上的准确率 M(L*)；每长度 512 条，split seed 固定。
- E1/E2 均为单 seed 探索；最终结论只由 E3 的三 seed 主比较给出。

## 两个配置

- A = `rope`；B = `learned` absolute embedding + P2 插值表。
- 唯一变化因素：位置编码方式。其余全部固定：
  - d = 128，heads = 4，depth = 4，mlp_ratio = 2，max_len = 256；
  - AdamW，lr = 0.003（E1 LR 选择结果），weight_decay = 0.01；
  - warmup_constant，warmup_steps = 100；
  - steps = 8000（E1 步数选择结果），batch_size = 32；
  - attention backend = math，无 mask（双向注意力），无 padding；
  - needle 任务，train_max = 256，训练序列 on-the-fly 生成；
  - 表规则 P2；L = Lmax 时 P2 返回原始表。
- seeds：1, 2, 3；seed 1 复用 E1 对应 run（PDF 允许）。

## E1 探索性依据（不构成最终结论）

- E1 8000 步 val(L0)：none = 1.368%，learned = 1.368%，sinusoidal = 1.368%，rope = 1.953%；最大 gap = 0.586% < 0.20。
- E1 多长度 test（256 / 512 / 1024 / 2048）：
  - none：0.977% / 1.562% / 1.367% / 2.148%
  - learned：0.977% / 1.562% / 1.367% / 2.148%
  - sinusoidal：0.977% / 1.562% / 1.367% / 2.148%
  - rope：1.172% / 1.562% / 1.562% / 1.562%
- E1 真实性核查（`E1_realism_check.json`、`E1_fixed_batch_probe.json`）：生成器与标签对齐全部通过；参数全部有限；固定 32 条 batch 在 50 步内达到 100% 训练准确率（证明模型容量、梯度与参数更新正常）；on-the-fly 训练预测塌缩为近似均匀常数。结论：8000 步内任务未被学会，E1 负结果为有效结果，不是实现 bug。
- 由于 E1 全部处于随机水平，A/B 选择依据 PDF 的 rope vs table 示例，以及 rope 在 E1 val 与长长度上的一致略高；这不代表已观察到显著差异。

## 预期与判定

- 预期符号：Δs = M_A(rope, s) − M_B(learned, s) > 0。
- 理由：RoPE 只通过位置差进入点积（式 3.8–3.9），在 L* > L0 时不依赖训练区间内的表插值；learned absolute + P2 在 L > L0 时需要把位置压缩回训练表。预期 rope 在 L* 上更好地保持检索能力。
- 判定（PDF 9.3）：三个 Δs 同号且 |Δ̄| ≥ 2sΔ（n−1 = 2）→ “конфигурации различаются”；否则 “различие не установлено”。
- 推翻条件：Δs 异号，或 |Δ̄| < 2sΔ，或 E3 训练/评估偏离预注册条件。

## 限制

- 合成 needle 任务、CPU、4 层 128 维模型；E1 显示该配置在 8000 步内未学会任务，E3 也可能停留在随机水平；
- 三 seeds 只覆盖初始化与 batch 顺序，不覆盖配方或数据生成器的其他选择；
- 结论不迁移到自然文本。
