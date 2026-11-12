# Lab 4 中文核查摘要

- 状态：Lab 4 已验收（附已记录限制）；未开始 Lab 5。
- 任务：SimCLR self-supervised；CIFAR-10；CPU 紧凑协议（宽 32 ResNet-18，E1 20 epochs，E2 5 epochs）。

## E1 编码器对比

| 编码器 | probe test | kNN test |
|---|---:|---:|
| b0 | 0.2936 | 0.3534 |
| b1 | 0.6912 | 0.6928 |
| simclr | 0.4503 | 0.4863 |

## E2 增强贡献

- G0 = 0.0960；完整 T probe = 0.3896，B0 = 0.2936。
- no_crop: Δ = +0.0655，组别 = critical，collapse = True。
- no_color: Δ = +0.0295，组别 = critical，collapse = True。

## E3 标签效率

- r_min = 0.01；A=SimCLR，B=B0；Δs = [0.1594, 0.1718, 0.1402]；mean = 0.157133，sΔ = 0.015921474，2sΔ = 0.031842948；结论：**SimCLR лучше B0 при r_min**。

## 反事实问题

- Q1：N=64 首末 loss = 4.066 / 4.034，ln(2N−1) = 4.844。
- Q2：CIFAR-10 train 固定抽样 10000 张，按 hue 分层 60/20/20（train/val/test = 5996/1996/2008）；T = 0.4183，T−color = 0.7136。
- Q3：reff 与 probe 的配对点见 Q3；相同 reff 不保证相同 probe，trC=0 时 reff 未定义。
- Q4：h probe = 0.4857，ẑ probe = 0.3022。
- Q5：r_min 子集 B1 probe = 0.2288（子集 430 张）。

## 图表与报告视觉检查

- 图表：E1 相似度曲线、E1 协方差谱、E2 probe/kNN 柱状图、E3 M(r) 与 G(r) 均已生成并嵌入报告。
- 视觉检查：DOCX/PDF 页数一致，逐页无空白页或孤页，表格宽度、完整 RUN_ID 与俄语正文检查通过。
- 跨文件一致性：Q2/Q4 四个数值、E1/E2 优化器、E2 边界结果与 RUN_ID 在冻结文件、摘要和报告之间一致。

## 验收矩阵

- views: pass（tests/test_lab4_core.py）
- ntxent: pass（tests/test_lab4_core.py）
- probe: pass（tests/test_lab4_core.py）
- rank: pass（tests/test_lab4_core.py）
- subsets: pass（tests/test_lab4_core.py）
- e1: pass（E1_index.json）
- e2: pass（E2_augmentation.json）
- e3: pass（E3_label_efficiency.json）
- qa: pass（Q1-Q5 JSON files）
- figures: pass（实验报告/实验4/figures）
- visual: pass（Lab4_report_check.json）
- consistency: pass（Lab4_consistency_check.json）
- tests: pass（106 passed in 57.72s）

- 限制：CIFAR-10、CPU 紧凑协议、E1/E2 单 seed、E3 三个标签子集但仅一个 SimCLR 编码器；课程数据协议缺失，Q2 使用自建 hue 控制集。
