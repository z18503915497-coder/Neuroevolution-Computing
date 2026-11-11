# Lab 2 中文核查摘要

- 状态：Lab 2 内部核查完成，**等待 ChatGPT 最终验收**；未开始 Lab 3。
- 本轮为集中整改与独立溯源核查：未重新训练，未修改旧 RUN_ID、checkpoint 或原始结果。
- 阶段：Lab 2（CNN vs ViT 归纳偏置），CPU 缩小版 S=3000、B=128、A1。
- 数据：CIFAR-10 项目划分 train/val/cal/test = 43000/5000/2000/10000；官方数据协议缺失，限制保留。

## 资源与模式

- ResNet-8：1,227,594 参数，Cm=194,710,016（公式误差 0.00%）。
- ViT-tiny：1,358,986 参数，Cm=27,909,120（误差 0.00%）。
- 参数量差 10.7%≤20%，采用 **param_matched** 模式；Cm 差 85.7%，compute-matched 不满足。

## E1 数据效率

| r | 子集 | CNN test | ViT test | Δ=ViT−CNN |
|---:|---:|---:|---:|---:|
| 0.05 | 2150 | 0.6599 | 0.4678 | -0.1921 |
| 0.1 | 4300 | 0.7345 | 0.5645 | -0.1700 |
| 0.25 | 10750 | 0.8006 | 0.6545 | -0.1461 |
| 0.5 | 21500 | 0.8375 | 0.6842 | -0.1533 |
| 1 | 43000 | 0.8476 | 0.6836 | -0.1640 |

- r* = 在 profile 范围内未找到；每个运行恰好 3000 步。

## E2 腐蚀

- δ_c(s) = (M_clean − M_c(s))/(M_clean + 10⁻¹²)，为无量纲比例；负值表示准确率上升。M̄_c 为 s=1..3 的平均。
| 腐蚀 | s | M_CNN | M_ViT | δ_CNN | δ_ViT | Δ=ViT−CNN |
|---|---:|---:|---:|---:|---:|---:|
| gaussian_noise | 0 | 0.8476 | 0.6836 | 0.0000 | 0.0000 | -0.1640 |
| gaussian_noise | 1 | 0.7094 | 0.6504 | 0.1630 | 0.0486 | -0.0590 |
| gaussian_noise | 2 | 0.3906 | 0.5198 | 0.5392 | 0.2396 | +0.1292 |
| gaussian_noise | 3 | 0.2220 | 0.3959 | 0.7381 | 0.4209 | +0.1739 |
| gaussian_noise | среднее | 0.4407 | 0.5220 | 0.4801 | 0.2363 | +0.0814 |
| occlusion | 0 | 0.8476 | 0.6836 | 0.0000 | 0.0000 | -0.1640 |
| occlusion | 1 | 0.8179 | 0.6731 | 0.0350 | 0.0154 | -0.1448 |
| occlusion | 2 | 0.7620 | 0.6305 | 0.1010 | 0.0777 | -0.1315 |
| occlusion | 3 | 0.6627 | 0.5341 | 0.2181 | 0.2187 | -0.1286 |
| occlusion | среднее | 0.7475 | 0.6126 | 0.1181 | 0.1039 | -0.1350 |
| translation | 0 | 0.8476 | 0.6836 | 0.0000 | 0.0000 | -0.1640 |
| translation | 1 | 0.8513 | 0.6843 | -0.0044 | -0.0010 | -0.1670 |
| translation | 2 | 0.8480 | 0.6724 | -0.0005 | 0.0164 | -0.1756 |
| translation | 3 | 0.8079 | 0.6140 | 0.0468 | 0.1018 | -0.1939 |
| translation | среднее | 0.8357 | 0.6569 | 0.0140 | 0.0391 | -0.1788 |

| 腐蚀 | 领先变化 |
|---|---|
| gaussian_noise | True |
| occlusion | False |
| translation | False |

## E3 主比较

- ξ* = gaussian_noise（r=1，主指标为 s=1..3 的平均准确率）；预注册 79099302fac30d4cfa2a81968047589913b31ab1（时间 2026-11-11T08:13:58+07:00），首个额外 E3 运行 2026-11-11T01:14:20+00:00，预注册先于训练：True。
| seed | M_c CNN | M_c ViT | Δj | clean Δ (辅助) |
|---:|---:|---:|---:|---:|
| 1 | 0.4407 | 0.5220 | +0.0814 | -0.1640 |
| 2 | 0.4677 | 0.5294 | +0.0617 | -0.1673 |
| 3 | 0.4630 | 0.5324 | +0.0694 | -0.1695 |

- Δ̄=0.070811，sΔ=0.009912581，2sΔ=0.019825162；同号=True；判定：**архитектуры различаются в режиме xi***。

## Q5：2/4/8 px 与 patch/步长

- s=1（2 px）：CNN 相对下降 -0.44 %，ViT -0.10 %。
- s=2（4 px）：CNN 相对下降 -0.05 %，ViT +1.64 %。
- s=3（8 px）：CNN 相对下降 +4.68 %，ViT +10.18 %。
- 整除关系：2 px 不是 P=4 或 CNN 总步长 8 的整数倍；4 px 是 P=4 的整数倍，不是 8 的整数倍；8 px 同时是 P=4 和 8 的整数倍。
- A1（pad 4）覆盖 2 px 和 4 px，不覆盖 8 px；原始准确率与相对下降未改动。

## 独立溯源核查

- 重算/核查：E2 δ 全覆盖=True；E3 统计=True；E3 跨提交一致性=True；六种腐蚀=True；A0/A1/A2 注册表=True；hypothesis 未改=True；Lab8 checkpoint=True。
- 已验证事实：E2 的 δ_c(s) 已按 PDF 式 (2.11) 从保存的准确率重算，覆盖 3 种 profile 腐蚀、s=1..3、双方模型及平均 M̄_c；与保存数组逐值一致（最大绝对差 0.0）。
- 已验证事实：E3 的三个配对差、均值、样本标准差、2s 及 PDF 判定已从三份保存的腐蚀评估重算，与 E3_comparison.json 逐值一致。
- 已验证事实：六个 E3 run 的 subset fingerprint、S=3000、B=128、A1、AdamW wd=0.05、cosine warmup 0.05、按模型冻结的 LR 和 seeds 1/2/3 一致；seed1 即 E1 的 r=1 run。
- 已验证事实：seed1 的 E3 run 使用提交 6a0ab14，seed2/3 使用提交 7909930；两个提交之间训练/评估代码、模型、增强、数据管线、优化器、调度和 lab2_e1.yaml 均未改变。
- 已验证事实：预注册提交中的 lab2_e3.yaml 曾把 warmup_fraction 写为 1.0，但 E3 driver 只读取该文件的 fraction；六个实际 E3 run 的 resolved config 均为 warmup 0.05，训练使用 lab2_e1.yaml。该配置文件已在整改中修正，历史值保留在 Git。
- 已验证事实：hypothesis_lab2.md 在 7909930 与 HEAD 的 Git blob hash 相同，预注册后未修改。
- 已验证事实：PDF 要求的六种腐蚀均已实现，严重度参数与 PDF 一致；s=0 恒等；固定 seed 重跑结果一致；归一化前保持在 [0,1]；标签不变。
- 已验证事实：A0/A1/A2 均为实际变换注册表；A2 的 mixup/cutmix 在训练循环中真实生效，不只是保存策略名称。
- 已验证事实：Lab 8 的两个 r=1 checkpoint 存在、可读，包含 model/optimizer/scheduler/step，并带有原始 RUN_ID 与 test accuracy。
- 推断/限制：E3 结论仅适用于项目自定义 CIFAR-10 划分、当前 CPU 缩小配方、该腐蚀和这三个 seed。
- 推断/限制：E3 是预注册三 seed 检验，但 seed1 复用 E1，ξ* 由 E2 的 test 探索选出；因此不是完全独立的外部盲测。
- 推断/限制：LR 按模型分别由 val 选择并冻结；E3 是各自固定配方下的架构比较，不是相同 LR 下的因果隔离。
- 推断/限制：跨提交审计验证的是代码/配置一致性，不是在 seed1 提交上对 seed2/3 做逐位重训。
- 推断/限制：A2 已实现并测试，但正式 E1–E3 使用 A1，未使用 A2。
- 推断/限制：非 profile 的 blur、contrast、patch_shuffle 已实现并测试，但因个人 profile 只选三种腐蚀，未在训练模型上正式评估。
- 推断/限制：交付兼容的 hypothesis.md 副本是整改阶段在训练后创建的；历史原件仍为 7909930 提交中的 hypothesis_lab2.md。
- 报告检查：DOCX/PDF 页数 12/12；E2 δ 表=True；Q5 数学=True；test 用途表述=True；关键数字=True；表格宽度=True。

## 验收矩阵

| 项 | 状态 | 证据 |
|---|---|---|
| models | pass | src/models/vision, tests/test_lab2_core.py::test_model_interfaces_and_profiler_preserves_parameters |
| param_mode | pass | E1_summary.json, Q1_Q5_answers.json Q3 |
| cm_check | pass | resources in summaries |
| e1 | pass | E1_summary.json, E1_table_ru.csv |
| e2 | pass | E2_corruption_eval.json, E2_table_ru.csv |
| e3 | pass | E3_comparison.json, hypothesis_lab2.md, E2_seed2/3_corruption_eval.json |
| e3_provenance | pass | Lab2_remediation_audit.json |
| corruptions_6 | pass | tests/test_lab2_core.py, Lab2_remediation_audit.json |
| augmentations_a0_a1_a2 | pass | src/data/augmentations.py, src/train_lab2.py, tests/test_lab2_core.py |
| hypothesis_delivery | pass | Lab2_remediation_audit.json, 实验报告/实验2/hypothesis.md |
| lab8_checkpoints | pass | Lab2_remediation_audit.json, Lab8_artifacts.json |
| e2_delta_table | pass | 实验报告/实验2/实验2_正式报告.docx, Lab2_report_check.json |
| q5_math | pass | Q1_Q5_answers.json, Lab2_report_check.json |
| tests | pass | pytest_lab2_remediation.txt (86 passed) |
| qa | pass | Q1_Q5_answers.json |
| map | pass | Lab2_delta_map.png |
| lab8 | pass | Lab8_artifacts.json |

- 测试：86 passed。
- 失败/限制：E2 领先变化若未满足双 1pp 条件如实记录；E1/E2 单 seed；官方协议缺失；CPU 缩小版。
- test 用途：val 选 LR；E1/E2 按 PDF 使用 test；E2 的 test 探索结果用于选 ξ*；E3 按预注册规则做三 seed 检验，seed1 按 PDF 复用；该结论不是完全独立的外部盲测。
- LR 与比较口径：CNN=0.003、ViT=0.001 分别由 val 选择并冻结；E3 是各自固定配方下的架构比较，不是相同 LR 下的因果隔离实验。
- A2：已在增强注册表中实现（TrivialAugment+MixUp / RandAugment+CutMix），但正式 E1–E3 使用 A1。
