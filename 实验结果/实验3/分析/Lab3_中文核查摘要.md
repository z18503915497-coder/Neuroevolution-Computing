# Lab 3 中文核查摘要

- 状态：Lab 3 内部核查完成，**等待 ChatGPT 最终验收**；未开始 Lab 4。
- 任务：needle；L0=256；depth=4；d=128；heads=4；AdamW；无因果 mask；无 padding。

## E1 长度外推

| 模式 | val L0 | M(256) | M(512) | M(1024) | M(2048) | 边界 |
|---|---:|---:|---:|---:|---:|---|
| none | 0.0137 | 0.0098 | 0.0156 | 0.0137 | 0.0215 | drop 512 |
| learned | 0.0137 | 0.0098 | 0.0156 | 0.0137 | 0.0215 | drop 512 |
| sinusoidal | 0.0137 | 0.0098 | 0.0156 | 0.0137 | 0.0215 | drop 512 |
| rope | 0.0195 | 0.0117 | 0.0156 | 0.0156 | 0.0156 | drop 512 |

- 无位置 val L0=True；最佳编码 rope 的 val 差距 0.0059；阈值 0.20：False。
- E1 负结果核查：生成器-标签对齐全部通过；参数全部有限；固定 32 条 batch 在 50 步内达到 100% 训练准确率；on-the-fly 训练预测塌缩为近似均匀。结论：任务未被学会，非实现 bug；按 PDF 9.1 带分析接受。

## E2 复杂度

- math: time α(两个最大长度)=1.713，loglog=1.244，最大倍增比=3.278，time_ok=True；memory α(两个最大长度)=2.000，loglog=1.883，memory_ok=True。
- sdpa: time α(两个最大长度)=1.594，loglog=1.245，最大倍增比=3.018，time_ok=False；memory α(两个最大长度)=1.000，loglog=1.000，memory_ok=True。

## E3 主比较

- L*=1024；A=rope，B=learned；Δs=[0.001953125, 0.0, 0.0]；mean=0.000651，sΔ=0.001127637，2sΔ=0.002255274；判定：**различие не установлено**。

## Q1–Q5 反事实问题

- Q1：正弦编码在最大测量长度 L=2048 的 ER=2.199997747202307；公式 (3.7) 对任意 m 有定义，但模型只在 L≤L0 上训练，超出训练范围的位置表示未训练。
- Q2：L 增大 4 倍时 A 元素数 ×16；math 实测最大张量比 16.0，α=2.0；sdpa 比 4.0，α=1.0。
- Q3：M(2L0) 的 P1=0.015625，P2=0.015625，差 0.0。
- Q4：L*=1024，A=rope 对 B=learned，Δs=[0.001953125, 0.0, 0.0]，同号=False；单点胜利不等于与长度无关。
- Q5：L=256 时 d 加倍，实测前向时间比 2.3627711503528044；L²d 项应 ×2、Ld² 项应 ×4，组合期望 2.6666666666666665。

## 验收矩阵

| 项 | 状态 | 证据 |
|---|---|---|
| positions | pass | src/models/sequence/positional.py, tests/test_lab3_sequence.py |
| attention | pass | tests/test_lab3_sequence.py::test_attention_rows_sum_to_one_and_forbidden_weights_are_zero |
| permutation | pass | tests/test_lab3_sequence.py::test_no_position_permutation_equivariance |
| sinusoidal | pass | tests/test_lab3_sequence.py::test_sinusoidal_matches_formula_beyond_train_max |
| rope | pass | tests/test_lab3_sequence.py::test_rope_preserves_shapes_and_depends_on_position_difference |
| p2 | pass | tests/test_lab3_sequence.py::test_p2_identity_at_train_max |
| generator | pass | tests/test_lab3_sequence.py |
| data_roles | pass | dataset_manifest.json, src/data/synthetic_sequence.py |
| e1 | pass_with_analysis | E1_summary.json, E1_realism_check.json, E1_fixed_batch_probe.json |
| e2 | pass | E2_summary.json |
| diagnostics | pass | E1 diagnostics in run directories |
| e3 | pass | E3_comparison.json, hypothesis.md |
| qa | pass | Q1_Q5_answers.json |
| tests | pass | 97 passed in 75.58s (0:01:15) |

- 限制：合成 needle 任务；无自然文本迁移；CPU 内存代理为最大张量而非 GPU 峰值；E1/E2 单 seed，E3 三 seed。
