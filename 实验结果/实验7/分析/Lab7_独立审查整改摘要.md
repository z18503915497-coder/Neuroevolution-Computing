# Lab 7 独立审查整改摘要（2026-11-13）

## 一、Q1 的 DKL 数值错误

**原问题**：`Q1_Q5_answers.json` 记录 T=5000、ᾱ_T=7.404761602110218e−45，却给出 DKL=2.0212353622492987e−61。

**根因**：float64 下 `1.0 - 7.4e-45` 舍入为 1.0，旧实现 `math.log(1-alpha_bar)` 返回 0，丢失式 (7.5) 的主项 `−d·log(1−ᾱ)`（约 1.48e−44）；剩余 `ᾱ·||x0||² − d·ᾱ` 在 `||x0||²≈d=2` 时相消，只剩浮点残差约 2e−61。

**修正**：新增 `gaussian_dkl_to_standard_normal(alpha_bar, norms_sq, d)`，使用
`0.5·(ᾱ·(||x0||²−d) − d·log1p(−ᾱ))`；`lab7_analysis` 与 `lab7_counterfactuals` 均改用它。只重算分析，未重训 Q1，未改历史 checkpoint/RUN_ID。

**新旧值**：旧 2.0212353622492987e−61 → 新 **7.404761602110218e−45**；`new/ᾱ_T=1.000000`；`log1p(−ᾱ)=−7.404761602110218e−45`。审计文件 `Q1_dkl_correction.json` 保留旧值、新值、根因、公式和受影响字段。

**对 E3 的影响**：无。Q1 只用于回答“增加 T 是否保证质量改善”，其结论仍为“长链更慢、未改善质量”；E3 保持「различие не установлено」。新增回归测试覆盖 ᾱ=1e−12、1e−30、1e−45，均满足 `DKL/ᾱ≈1`（误差 <1e−6）。

## 二、E2 的 K=20 结论精确化

- 原始数据：DDIM K=20 MMD²=0.0022433、Dmode=0.1604、Cov=0.875；K=500 MMD²=0.0018134、Dmode=0.1174、Cov=1；DDPM T=500 MMD²≈−0.000074、Dmode=0.0282、Cov=1。
- K=20 与 K=500 的 MMD² 差约 0.000430，低于 2s_MMD≈0.000654；这只表示**相对完整 DDIM 的 MMD² 容差**，不表示 Dmode/Cov 等价，也不表示与 DDPM 等价。
- 原始选参使用 test 上的 MMD²（PDF 5.6/9.2 以 test 定义样本指标），与 Lab 0 的“test 不用于选择”原则冲突；不修改历史选择，按 Lab 6 方式记录限制。
- 只读 val 对照（同一 x_T/z 种子）：|ΔMMD²|_val=0.000476 ≤ 2s_MMD,val=0.000863，K=20 在 val 上也满足同一容差。证据：`E2_selection_audit.json`。
- 报告已明确这些口径；E3 判定与 seed 不变。

## 三、训练与复现保护

- `final_val_loss` 的口径：训练日志使用固定前 512 个 val 点、固定 t/噪声的 probe，不是完整 val。报告已注明。后续复核发现旧对数网格实际只有 17/18 个不同 t 且对 t 等权（偏重低 t），因此补做了与训练目标 t∼Uniform{1,…,T} 同分布的只读复评（5000 点 × 每点 50 个独立 t/噪声，固定共享种子，共 250,000 次/模型）：线性 **0.2048±0.0014**、余弦 **0.3513±0.0019**（两级标准误）。旧值 0.5626/0.6474 仅作为 `legacy_log_grid` 历史诊断保留；原协议复算逐值一致。历史训练记录未覆盖，未重训。
- `load_lab7_config` 现在显式拒绝非 Adam 优化器和非 none 调度器（YAML 或 CLI 提供都拒绝），避免 manifest 与实际执行不一致。
- `check_resume_compatibility` 校验 checkpoint 的 schedule、模型结构、data_fingerprint、condition_hash；缺少 meta 的旧 checkpoint 默认拒绝，只有显式 `--allow-legacy-resume` 才允许。
- 新增极小规模连续 10 步 vs 5+5 步 resume 测试（缓存目录内，临时文件自动清理），最终模型参数与 Adam 状态逐值一致；另有 meta 不匹配/legacy 拒绝测试。
- 未重训任何正式 run。

## 四、报告分页

- 重新生成 DOCX/PDF，修正 Section 3/4/5/6 与附录的分页衔接；原第 9 页孤页已消除。
- 当前 **11 页**、无短页/空白页；A4、TNR 14 pt、1.5 倍行距、页边距 30/15/20/20 mm；封面无页码，正文连续。
- 表格/图/公式/RUN_ID 附录完整；Q1 的 DKL 已更新为 7.40e−45；图表标签已俄语化。

## 五、测试与验收

- 全项目 pytest：**147 passed**（证据 `pytest_lab7_final.txt`）。
- Lab 7 专项：极小 ᾱ DKL 回归、resume 等价、resume meta 拒绝、优化器/调度器拒绝、E2 选参审计、完整 val 审计。
- `Lab7_acceptance.json`：E1/E2/E3、诊断、假设时序、工件、DKL 修正、E2 审计、完整 val、测试全部通过；`review_status=accepted_with_documented_limits`。
- E3 结论仍为「различие не установлено」；未调整假设、seed 或阈值。

## 六、保留的限制

- 单一二维目标、E1/E2 单 seed、E3 三 seed 但同一目标；不能外推到其他 M/ρ/π0。
- E2 选参曾用 test；虽 val 对照一致，仍与 Lab 0 通用隔离原则冲突。
- 训练日志的 val 是 512 点 probe；完整 val 只做了只读复评。
- 本验收不宣称原始训练代码已由 ChatGPT 逐行独立认证。
