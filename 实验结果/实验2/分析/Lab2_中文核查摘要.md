# Lab 2 中文核查摘要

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

- r* = не найден в диапазоне профиля；每个运行恰好 3000 步。

## E2 腐蚀

| 腐蚀 | 平均 CNN | 平均 ViT | Δmean | 领先变化 |
|---|---:|---:|---:|---|
| gaussian_noise | 0.4407 | 0.5220 | +0.0814 | True |
| occlusion | 0.7475 | 0.6126 | -0.1350 | False |
| translation | 0.8357 | 0.6569 | -0.1788 | False |

## E3 主比较

- ξ* = gaussian_noise（r=1，主指标为 s=1..3 的平均准确率）；预注册 79099302fac30d4cfa2a81968047589913b31ab1（时间 2026-11-11T08:13:58+07:00），首个额外 E3 运行 2026-11-11T01:14:20+00:00，预注册先于训练：True。
| seed | M_c CNN | M_c ViT | Δj | clean Δ (辅助) |
|---:|---:|---:|---:|---:|
| 1 | 0.4407 | 0.5220 | +0.0814 | -0.1640 |
| 2 | 0.4677 | 0.5294 | +0.0617 | -0.1673 |
| 3 | 0.4630 | 0.5324 | +0.0694 | -0.1695 |

- Δ̄=0.070811，sΔ=0.009912581，2sΔ=0.019825162；同号=True；判定：**архитектуры различаются в режиме xi***。

## 验收矩阵

| 项 | 状态 | 证据 |
|---|---|---|
| models | pass | src/models/vision, tests/test_lab2_core.py::test_model_interfaces_and_profiler_preserves_parameters |
| param_mode | pass | E1_summary.json, Q1_Q5_answers.json Q3 |
| cm_check | pass | resources in summaries |
| e1 | pass | E1_summary.json, E1_table_ru.csv |
| e2 | pass | E2_corruption_eval.json, E2_table_ru.csv |
| e3 | pass | E3_comparison.json, hypothesis_lab2.md, E2_seed2/3_corruption_eval.json |
| tests | pass | pytest_lab2_final.txt (83 passed) |
| qa | pass | Q1_Q5_answers.json |
| map | pass | Lab2_delta_map.png |
| lab8 | pass | Lab8_artifacts.json |

- 测试：83 passed。
- 失败/限制：E2 领先变化若未满足双 1pp 条件如实记录；E1/E2 单 seed；官方协议缺失；CPU 缩小版。
