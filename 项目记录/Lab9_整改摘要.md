# Lab 9 验收前集中整改摘要（2026-11-14）

> 状态：整改完成；Lab 9 于 2026-11-14 验收通过，记为「已验收（附已记录限制）」。本轮未重新训练、未重新下载 RAVDESS、未重新提取全部特征、未重抽 E3 配对、未修改任何旧正式 RUN_ID 或 checkpoint，也未改动 Lab 0–8 的正式成果。首轮整改提交：`85e7e83`；第二轮收尾提交：`f15f6dc`；第三轮报告收尾提交：`2a0cc1d`（记录提交见文末）。

## 一、E2 shuffle 汇总自相矛盾

### 根因

`src/lab9_e2e3.py` 的 `_evaluate_all` 在调用 `contribution_summary` 时，把 `full["probs"]` 当作 `probs_shuffled_audio` 传入，导致每个模型级汇总的 `M_shuffled_audio` 精确等于 `M_AV`、`delta_shuffle_mean=0`。与此同时，`phase_e2` 另外只对 gated 模型计算了一次真实的全局 shuffle（`delta_a_mean=1.314671`、`class_change_fraction=0.836667`），所以出现“模型级全为零、全局非零”的矛盾。

### 修复

- 用已保存的 E1/E2 模型和同一 300 个 test clip，生成一个 seed=1、无固定点的 derangement；对 early、gated、gated+dropout 逐模型把音频特征按置换重排（视觉仍来自原 clip i），late 则用视频 i + 音频 π(i) 按原 E2 λ=0.1 组合。
- 只做推理重算，不训练；保存 `E2_shuffle_details.json`（逐模型 full/shuffled 概率、标签、置换、clip 顺序）和 `E2_correction.json`（前后差异、根因、RUN_ID）。
- `E2.json` 的模型级字段改为真实值；全局 `shuffle` 明确取自 gated 模型，并保存置换、clip 顺序和 details SHA256。
- 新增 `tests/test_lab9_shuffle.py`：检查置换确实是 300 个 test clip 的 derangement、模型级结果不是 full 占位、从保存概率重算的 macro-F1/δ/类别改变与 E2.json 一致、gated 模型级与全局一致。

### 前后变化

| 模型 | M_AV | 修正前 M_shuffled | 修正后 M_shuffled | 修正前 δa | 修正后 δa | 修正后类别改变 | RUN_ID（不变） |
|---|---:|---:|---:|---:|---:|---:|---|
| early | 0.445762 | 0.445762 | 0.076232 | 0 | 1.142670 | 0.826667 | `29d19adb…4168c558` |
| gated | 0.466970 | 0.466970 | 0.074248 | 0 | 1.314671 | 0.836667 | `4ef31b99…599b91a1` |
| gated+dropout | 0.438635 | 0.438635 | 0.069781 | 0 | 1.269480 | 0.870000 | `be0192a9…49ff9438` |
| late (λ=0.1) | 0.395619 | 未计算 | 0.036034 | 未计算 | 1.135788 | 0.923333 | `58803931…cbee289d` |

全局 gated 的 `delta_a_mean=1.3146713972`、`class_change_fraction=0.8366666436` 与修正前一致；现在与模型级 gated 完全一致。Q3 引用该值，因此 Q3 数值不变，但已补 `shuffle_run_id` 和 details 路径。

## 二、E3 late fusion 实际 λ=0.1

### 根因

`src/lab9_e2e3.py` 的 `phase_e3` 使用：

```python
lam = float(search["late_records"]["lambda_val"]["lambda"])  # = 0.1
```

即把 E1 搜索中按 val 选出的 λ 带进了 E3；但老师 Lab 9 PDF 第 9.3 节明确要求 E3 使用 late fusion λ=1/2。报告表 7 原先标注 λ=1/2，与真实代码和 `E3.json` 顶层 `late_lambda=0.1` 不一致。这是实际评估逻辑错误，不是单纯元数据错误。

### 修复

- 使用已保存的 `E3_pairs.json`（200 对 (а) + 200 对 (б)，未重抽、未改变随机种子），以及冻结的 video/audio 单模态模型，只对 late λ=0.5 重新推理。
- 保存 `E3_late_lambda05.json`（逐对概率、标签、原始概率、配对 manifest SHA256）和 `E3_correction.json`（前后差异、根因、无重训/无重抽声明）。
- `E3.json` 更新 `late_lambda=0.5`、`late_lambda_previous=0.1`、`late_lambda_source`、`models.late` 和 `pair_manifest_sha256`；early/gated 数值未变。
- 新增 `tests/test_lab9_e3_late.py`：检查 λ=0.5、400 对跨演员与标签条件、从保存概率重算 late 的 macro-F1/accuracy/rv/ra/r0/conf/δ/AUROC。

### 前后变化（late）

| 量 | 修正前（λ=0.1） | 修正后（λ=0.5） |
|---|---:|---:|
| 协议 (а) macro-F1 | 0.416849 | 0.416703 |
| 协议 (а) accuracy | 0.470000 | 0.470000 |
| 协议 (б) rv | 0.065 | 0.075 |
| 协议 (б) ra | 0.480 | 0.480 |
| 协议 (б) r0 | 0.455 | 0.445 |
| 协议 (б) conf | 0.432363 | 0.298244 |
| 协议 (б) δij | 1.068162 | 0.593423 |
| AUROC(1−conf) | 0.520575 | 0.526925 |
| AUROC(δa) | 0.688550 | 0.688550 |

early/gated 的协议 (а)/(б)/(в)、AUROC 和配对均未改变；E1 主判据、Δs、均值、sΔ 未改变。

## 三、审计脚本加固

旧 `lab9_audit.py` 的 `preregistered_before_main` 传入硬编码 `True`，不能证明预注册时间。现改为：

- 实际执行 `git show 7b6f0f9:实验程序/hypothesis_lab9.md`，检查 `E1_MAIN_FROZEN`、`Frozen F`、`Frozen U`；
- 读取首次 E1 主比较 RUN manifest 的 `created_at`、`git.commit`、`git.dirty`；
- 用 `git show -s --format=%cI 7b6f0f9` 取提交时间，并用 `git merge-base --is-ancestor 7b6f0f9 <run_commit>` 验证提交是运行提交的祖先；
- 检查提交时间严格早于首次主运行（15:43:50Z < 15:44:07Z），且首次运行 dirty=false。

新增/强化的检查包括：

- E2 模型级与全局 shuffle 一致；逐模型从 `E2_shuffle_details.json` 重算 macro-F1、δa、类别改变；置换无固定点且覆盖 300 个 test clip；
- E3 `late_lambda=0.5`；从 `E3_late_lambda05.json` 重算 late 的协议 (а)/(б)/(в) 和 AUROC；配对 manifest SHA256、200+200 对、跨演员、标签条件；
- E1/E2/E3 关键汇总与原始 summary/confusion matrix 逐项复算；
- 角色证据：index 无 cal、feature bundle 的 clip_ids 与 train/val/test index 一致、所有 run summary `cal_read=false`；
- `test_only_final_numbers` 和 `official_course_protocol` 标为 `evidence_limited`，因为无法仅凭保存工件独立证明“test 未参与任何选参”以及课程官方协议缺失；不再用恒真 pass 凑数。

审计（第二轮后）：**105 项检查，103 项通过，0 fail，2 evidence_limited**（`Lab9_audit.json`，HEAD `f15f6dc`）。

## 四、报告修复

- 表 7 的 `rv/ra/r0` 改为 3 位小数并加宽列，数字不再拆行；late 行更新为 λ=1/2 的新值；表下新增“early/gated 未变、late 从 0.1 修正为 0.5”的说明。
- 表 2 增加 `late (λ=1/2)` 行：val macro-F1 0.3886、test macro-F1 0.4205、test accuracy 0.4733；并注明精确值 0.388639/0.420481/0.473333 来自 `E1_search.json`，未重新评估。
- E3 正文改为 λ=1/2，并更新 late 的 rv/ra/r0 范围、conf、AUROC 描述。
- Q2 改为“可能的过拟合是假说，单次加倍宽度未隔离机制”，不再断言过拟合是已证明原因。
- 30 dB 噪声的 log-mel 低能量 bin 解释改为假说；保留“音频 CNN 在 30 dB 明显下降”这一真实观察。
- E2 增加逐模型 shuffle 数值段落，明确修正前模型级占位值的问题。
- 结构仍为六部分；重新导出 DOCX/PDF；最终 **11 页、7 表、5 图、16 个完整 RUN_ID**；`Lab9_report_check.json` 通过：无短页、章节齐全、RUN_ID/关键数值齐全、字体检查通过。

## 五、测试与验证

- 新增 `tests/test_lab9_shuffle.py`（3 项）和 `tests/test_lab9_e3_late.py`（3 项）。
- 全项目 pytest：**187 passed**。
- `Lab9_audit.json`：105 项，103 项通过，0 fail，2 evidence_limited。
- `Lab9_report_check.json`：passed=true，11 页，7 表，5 图，16 RUN_ID，无短页。
- 未重新训练；E2/E3 只做推理重算；所有旧 RUN_ID、checkpoint、E1 主比较和 early/gated E3 结果保持不变。
- 未修改 Lab 0–8 的任何正式成果；未访问项目外用户文件。

## 六、涉及文件与提交

- 修正脚本：`实验程序/src/lab9_e2_shuffle_fix.py`、`lab9_e3_late_fix.py`；同步修正 `lab9_e2e3.py`，使未来重跑不再复现两个错误。
- 审计/报告：`实验程序/src/lab9_audit.py`、`build_lab9_report.py`、`check_lab9_report.py`。
- 派生工件：`E2.json`、`E2_shuffle_details.json`、`E2_correction.json`、`E3.json`、`E3_late_lambda05.json`、`E3_correction.json`、`Q1_Q5.json`、`Lab9_audit.json`、`Lab9_report_check.json`。
- 报告：`实验报告/实验9/实验9_正式报告.docx`、`.pdf`。
- 修正提交：`85e7e83`、`f15f6dc`；本摘要与项目记录随后提交。
- 该轮结束时 Lab 9 仍待验收；2026-11-14 已验收（附已记录限制）。


## 七、第二轮 ChatGPT 复核后的最小收尾（提交 `f15f6dc`）

### E2 逐样本 delta_shuffle 数组

第二轮复核发现，首轮只更新了模型级均值，`E2.json` 中旧评估路径遗留的逐样本数组仍为错误值：early/gated/gated_dropout 的 `delta_shuffle` 均为 300 个 0，late 没有数组。根因是首轮修正脚本只改 `M_shuffled_audio`/`delta_shuffle_mean`/类别改变，没有重写旧的 `delta_shuffle` 字段。

修复脚本 `src/lab9_e2_shuffle_array_fix.py` 直接读取 `E2_shuffle_details.json` 中同一 300 个 clip 顺序的 full/shuffled 概率，逐样本计算 `sum_c |p_full(c) - p_shuffled(c)|`，写回 `E2.json`；没有训练、没有重跑模型、没有用平均值填充。结果为：

| 模型 | 修正前数组 | 修正后长度 | 修正后均值 | 最小/最大 | 与 delta_shuffle_mean 差 |
|---|---|---:|---:|---|---:|
| early | 300 个 0 | 300 | 1.1426696883 | 0.118335 / 1.967414 | 1.06e-8 |
| gated | 300 个 0 | 300 | 1.3146714015 | 0.055468 / 1.983896 | 4.31e-9 |
| gated+dropout | 300 个 0 | 300 | 1.2694800971 | 0.050114 / 1.970781 | 1.31e-7 |
| late | 缺失 | 300 | 1.1357880709 | 0.108523 / 1.766351 | 1.07e-7 |

`E2_correction.json` 新增 `array_correction` 段，保存错误根因、修正前状态、修正后长度/均值/极值、details SHA256，并声明 `no_retraining=true`。新增测试检查每个模型数组长度为 300、非全零、均值与 `delta_shuffle_mean` 在 1e-6 内一致；审计新增 4 项逐模型数组检查，任何模型不一致都会 fail。

### 审计数字修正

报告第 2 页原先写“101 проверки, все пройдены”，与 `Lab9_audit.json` 的 `99 pass + 2 evidence_limited` 不一致。现报告由审计 JSON 动态生成：

> Аудит артефактов: 105 проверок; 103 пройдены, 0 ошибок, 2 проверки с ограниченной доказательной базой.

两项 `evidence_limited` 的性质保持不变：`test_only_final_numbers` 和 `official_course_protocol`。

### 分页收尾

- 第 4 页开头的孤立句“Это не отменяет того, что абсолютный выигрыш мал…”已移入第 4 页 E1 实践结论段；第 3 页以“...аудиоконтроль.”完整结束。
- 第 6 页开头的半句（SNR 段落跨页）通过 `keep_together=True` 消除；该段整体移到第 6 页，E2 图后段落整体位于第 7 页。
- 报告现为 **11 页、7 表、5 图、16 个完整 RUN_ID**；`Lab9_report_check.json` 通过，无短页、无缺失数值、字体检查通过；六部分结构未变。

### 第二轮验证

- 新增 `test_e2_delta_shuffle_arrays_match_means`；全项目 pytest：**187 passed**。
- `Lab9_audit.json`：**105 项，103 通过，0 fail，2 evidence_limited**。
- E3 late 仍为 λ=0.5，E1 主比较 Δs/均值/sΔ 和结论未变；未修改任何历史 RUN_ID/checkpoint。
- Lab 9 状态于 2026-11-14 更新为「已验收（附已记录限制）」。


## 八、第三轮报告内容与分页收尾（提交 `2a0cc1d`）

本轮只修改报告生成脚本、报告和报告检查逻辑，未改 E1/E2/E3 JSON、审计判据、RUN_ID 或任何科学数值。

### E2 的 Rv−Ra 与 E1 的 MV−MA

在 E2 章节增加俄语比较段：

- `M_V − M_A = −0.26581333`；
- early `R_v − R_a = −0.17335359`；
- gated `−0.25861407`；
- gated+dropout `−0.25684847`；
- late (λ=0.1) `−0.26581333`。

报告明确说明这些差值不必相等：单模态模型与融合模型的决策函数不同；零向量缺失干预可能产生分布外输入；融合交互会改变边际贡献。报告明确写出这些数不是因果分解。

### 图 4 与 SNR 曲线

`E2_snr.png` 改为上下两个子图：

- 上：gated / gated+dropout 的 macro-F1 随 SNR（五个原始值 −5/0/10/20/30 dB），保留 “без аудио (gated)” 参考线；
- 下：两模型的平均 gate 随 SNR。

正文仍为五张图，未增加图号；未修改任何 SNR 指标。

### 分页收尾

- 第 6 页为 Table 6 + SNR/解释/实践结论；第 7 页为 E2 图 3、图 4 + E3 标题/引言 + 完整 Table 7；第 8 页为 Figure 5 + E3 正文。
- 第 7 页不再只有两段文字；Table 7 完整位于第 7 页，未拆页。
- 报告为 **11 页、7 表、5 图、16 个完整 RUN_ID**；`Lab9_report_check.json` 通过，`table7_pages=[7]`、`table7_single_page=true`、无短页。
- 报告检查新增：必须出现 `105 проверок`、`103 пройдены`、Rv−Ra/MV−MA 的四个数值、`средний gate`，且 Table 7 必须同页。

### 验证

- 全项目 pytest：**187 passed**。
- 审计未变：**105 项，103 pass，0 fail，2 evidence_limited**。
- E3 late 仍为 λ=0.5；E1 Δs/均值/sΔ 和主判据未变；未重新训练、下载、重提特征或重评估。
- Lab 9 状态于 2026-11-14 更新为「已验收（附已记录限制）」。
