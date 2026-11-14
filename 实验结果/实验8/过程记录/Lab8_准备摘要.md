# Lab 8 必做项、证据与依赖核对（2026-11-13）

> 状态：**已验收（accepted_with_documented_limitations，2026-11-13）**。验收依据见
> `实验结果/实验8/分析/Lab8_acceptance.json`。
> 注：第三节“未下载”字样是准备时点的历史记录；SVHN 随后获批并完成，见第五节最新结果。

## 一、必做项 → 证据 → 验收阈值

| 编号 | 必做内容 | 代码/证据 | 验收阈值（PDF 原文要点） |
|---|---|---|---|
| Task 1 | val/test logits 落盘；ECE(M、区间类型、空箱数)、NLL、Brier、可靠性图、置信度直方图；温度缩放 fit/transform；只接受 val，拒绝 OOD | `src/reliability/metrics.py`、`calibration.py`、`evaluator.py`；E1 的 `logits/*.npz` 与 `E1_summary.json` | 缩放前后预测类 100% 相同、精度差为 0；val NLL(T*) ≤ NLL(1)；每个 ECE 注明 M/类型/空箱数；ECE 涨则解释 |
| Task 2 | ≥4 类腐蚀 × 强度 0–5；ℓ=0 恒等；同 seed 可复现；三种不确定性度量；逐对象记录 | `src/corruptions/image.py`（5 类）、`src/reliability/uncertainty.py`；E2 `logits/*.npz` | ℓ=0 与原图逐值相同；尺寸/标签不变；同 seed 同结果 |
| Task 3 | 自实现 FGSM/PGD；随机起点、R 起点取最坏；归一化作为首层；`autograd.grad`；eval 模式、参数不变 | `src/attacks/fgsm.py`、`pgd.py`；E3 `logits/*.npz` | 所有样本 ‖δ‖∞ ≤ ε+1e-6、x_adv∈[0,1]；ε=0 精度同干净；PGD ≤ FGSM |
| Task 4 | risk–coverage/AURC/predictor；OOD 的 AUROC/AUPR/FPR@95；每模型 `reliability.json`，含 `undefined` | `src/reliability/selective.py`、`ood.py`、`src/analysis/reliability_profile.py` | 覆盖 100% 时 risk=错误率、0% 时 None；oracle AURC ≤ 任何度量；AUROC 对严格增变换不变 |

### 实验阈值

- **E1**（1 seed，两模型）：干净 test 的 accuracy/ECE/NLL/Brier，val 选 T*；预测类不变；val NLL 不增；ECE 的 M/类型/空箱数齐全；ECE 在 M=5、M=50、等频区间下复核。
- **E2**（主对比，3 seeds，profile 架构）：条件 A 干净 test，条件 B profile 腐蚀强度 5；g=ECE(T=1)−ECE(T*)；Δs=gA−gB；三 Δs 全正且 Δ̄≥2sΔ → “干净数据上温度帮助更大”；全负且 |Δ̄|≥2sΔ → 反向；否则“差异未确立”。ℓ=0 与 E1 差 ≤1e-6；给出每个类型/强度的 ECE/NLL（T=1 与 T*）；找最小 g≤0 的强度；在 val 上拟合 T5 对比 T*。
- **E3**（1 seed，两模型，同一 1000 张 test 子集）：FGSM ε∈{0,1,2,4,8}/255；PGD ε_profile、K=10、α=2.5ε/K、随机起点 R=1；复核 K=20、R=2；所有扰动满足范数/像素约束；ε=0 同干净；PGD ≤ FGSM。
- **报告**：6 部分（协议、E1、E2、E3、可靠性画像、Q1–Q5），每个数字带 RUN_ID；`reliability.json` 必须有 `undefined`。

## 二、Lab 2 模型复用与可追溯性

六个 r=1 checkpoint 均已存在，且除 `experiment.name`/`seed` 外 resolved config 逐字段相同
（lr、steps、batch、augmentation、数据 split、profile 一致）：

| 标签 | 架构 | seed | RUN_ID | 来源实验 | test acc |
|---|---|---|---|---|---|
| `cnn_seed1` | resnet8 | 1 | `8bed57af…ae128960` | lab2_e1_data_efficiency | 0.8476 |
| `cnn_seed2` | resnet8 | 2 | `50b5f1a6…1472265d` | lab2_e3_main_comparison | 0.8521 |
| `cnn_seed3` | resnet8 | 3 | `e1380947…1aa472f8` | lab2_e3_main_comparison | 0.8481 |
| `vit_seed1` | vit_tiny | 1 | `856008ab…3db450a4` | lab2_e1_data_efficiency | 0.6836 |
| `vit_seed2` | vit_tiny | 2 | `6b925247…ba3604ce` | lab2_e3_main_comparison | 0.6848 |
| `vit_seed3` | vit_tiny | 3 | `34f9cbdb…1f65901f` | lab2_e3_main_comparison | 0.6786 |

- 清单：`实验程序/configs/lab8_checkpoints.yaml`；加载时记录 checkpoint sha256、RUN_ID、seed、arch、数据 fingerprint。
- 数据：`实验数据/数据集/cifar-10-batches-py`；split `实验数据/数据划分/cifar10_seed1729.json`，角色 train 43000 / val 5000 / cal 2000 / test 10000；两部分 split/label fingerprint 六次运行一致。
- 归一化：Lab 2 的 Normalize 前移为模型第一层（`NormalizedModel`），checkpoint 参数不变；攻击在 [0,1] 空间进行。
- profile 三字段（`lab8_arch=cnn`、`lab8_corruption=contrast`、`lab8_pgd_eps_255=8`）沿用 2026-11-13 准备阶段按 `lab_pick` 规则核对的结果；学号原文未落盘，`profile_gen.py` 已加入同一规则供未来重生成。

## 三、数据依赖与缺口

- **CIFAR-10**：已有，无需下载。
- **cal**：2000 张，仅用于可选的 conformal；本轮不读取。
- **SVHN test（远 OOD）**：已按用户批准下载并核验。来源 `https://ufldl.stanford.edu/housenumbers/test_32x32.mat`，64,275,384 字节，MD5 `eb5a983be6a315427106f1b164d9cef3`（与 torchvision 记录值一致），SHA256 `cdce80df…a75b`；MAT 结构为 X[32,32,3,26032]、y[26032,1]，标签 1–10 仅用于完整性检查。项目内 `.npz` 由系统 Python SciPy 一次性转换，venv 评估只读 `.npz`，未安装新包；清单 `实验数据/数据划分/svhn_test_manifest.json`。
- **CIFAR-100 test（近 OOD，可选任务 2）**：未下载；课程数据协议的 11 类排除表缺失，无法按官方协议构造。本轮不请求下载。
- **RAVDESS/人脸数据**：与本 Lab 主线无关；如需人脸分支需另行准备。

## 四、已实现工件

- `src/reliability/`：`metrics.py`、`calibration.py`、`uncertainty.py`、`selective.py`、`ood.py`、`evaluator.py`。
- `src/corruptions/image.py`：噪声、高斯模糊、亮度、对比度、遮挡，强度 0–5。
- `src/attacks/fgsm.py`、`pgd.py`：纯 torch，投影到球与 [0,1] 的交集。
- `src/lab8_common.py`、`src/lab8_experiments.py`、`src/analysis/reliability_profile.py`。
- 配置：`configs/lab8_e1.yaml`、`lab8_e2.yaml`、`lab8_e3.yaml`、`lab8_profile.yaml`、`lab8_checkpoints.yaml`。
- 预注册：`实验程序/hypothesis_lab8.md`（E2 前置，提交后冻结）。
- 测试：`tests/test_lab8_core.py`（6 项必测 + 模块不变量）；全项目 161 passed。
- 报告：`src/build_lab8_report.py`、`export_lab8_pdf.py`、`check_lab8_report.py`。

## 五、实验状态与结果（2026-11-13）

- 代码提交 `050098a` 后运行 E1/E2/E3/画像；E2 前 `hypothesis_lab8.md` 已提交且工作树干净，gate 通过。
- **E1**（RUN `0d784314…8134a60b`）：CNN acc 0.8476，T*=1.1032，ECE 0.0216→0.0077；ViT acc 0.6836，T*=0.9794，ECE 0.0141→0.0182（上升，因 T* 最小化 val NLL 而非 test ECE）。预测类不变、val NLL 不增；M=5/15/50 与等频复核显示 CNN 全部下降、ViT 全部上升，方向在模型间不同。
- **E2**（RUN `688eb650…e6d42484`）：CNN seeds 1–3 的 gA=[0.01391,0.00681,0.01047]，gB=[0.02814,0.03422,0.02355]，Δs=[−0.01423,−0.02741,−0.01307]，Δ̄=−0.01824，sΔ=0.00796，2sΔ=0.01593。三个 Δs 全负且 |Δ̄|≥2sΔ → 按预注册规则“温度在腐蚀数据上帮助更大”；预注册的 Δ̄>0 方向未证实。ℓ=0 与 E1 逐值相同（差 0）。T5=9.99/12.04/14.33，在腐蚀 test 上进一步降 ECE，但在干净 test 上 ECE 升至 0.62–0.67。
- **E3**（RUN `1b48675e…5c070a2b`）：1000 张固定子集；CNN FGSM ε=8 acc 0.0400、PGD 0.0000；ViT 0.0020/0.0000；K=20,R=2 均 0.0000。范数/像素/ε=0 检查全部通过；Q3 随机符号扰动 acc=0.7780。
- **SVHN 远 OOD**（修正后 RUN `898fa594…2c01e5dd`；旧 RUN `0147875d…` 保留为历史）：ID=10000 张 CIFAR-10 test，OOD=26032 张 SVHN test；分数方向为“越大越不确定/越像 OOD”。τ95 为**使 OOD TPR≥0.95 的最高观测阈值（ROC；等于阈值算 OOD）**，FPR@95 为同一阈值下 ID 分数≥τ95 的比例；SVHN 标签未用于阈值或训练。AUROC/AUPR 未变：CNN UMSP AUROC 0.8137→0.8160（T*=1.1032）、AUPR 0.8836→0.8848；熵 AUROC 0.8277→0.8308；margin 0.8064→0.8071。ViT UMSP 0.7110→0.7108、AUPR 0.8191→0.8192。
- **FPR@95 更正**：旧实现取 OOD 分数 95 百分位，实际 TPR≈5%，旧 FPR 值（CNN 0.0183/0.0178 等、ViT 0.0346/0.0347 等）全部作废但不删除历史 RUN。修正后实际 TPR≈0.9500（26032 个 OOD 的 24731 个），FPR：CNN UMSP 0.4950（T=1）/0.4954（T*）、熵 0.4939/0.4896、margin 0.4969/0.4964；ViT UMSP 0.6274/0.6279、熵 0.6130/0.6134、margin 0.6355/0.6355。逐项旧值/新值/阈值见 `Lab8_ood_fpr95_correction.json`。
- **画像**（基础 RUN `348d2b5b…1a84d995`，OOD 合并到 `898fa594…`）：两模型 `reliability.json` 含 clean/corruption/adversarial/selective/ood/undefined；每模型 8 条 undefined（SVHN 的 accuracy/ECE/NLL/Brier/risk 因无真实类；CIFAR-100 的 AUROC/AUPR/FPR@95 因未下载且 11 类表缺失）。
- **报告**：`实验报告/实验8/实验8_正式报告.docx/.pdf`，10 页、9 表、6 张正文图、5 个运行 RUN_ID；`Lab8_report_check.json` 通过；`Lab8_consistency.json` passed=true（逐项列出 checkpoint 精度复现、E2 ℓ=0 与 E1、E2 判定重算、E3 约束、SVHN OOD 与 TPR≥0.95、旧 run 保留、undefined）。
- 测试：全项目 165 passed（Lab 8 新增 14 项）。
- 未做：CIFAR-100 近 OOD（11 类排除表缺失）、可选 conformal/ensemble/近远 OOD 对比。

## 六、批准与依赖状态

1. **SVHN test**：已获批准并完成下载/校验/评估；未下载 train/extra。
2. **CIFAR-100 test**：未下载、本轮不请求；如需近 OOD，须额外提供课程协议的 11 类排除表。
3. 依赖：未安装任何新包；`.mat` 由系统 Python 的既有 SciPy 一次性转换，venv 只读 `.npz`。
4. 未训练任何模型，未重跑 Lab 2；OOD 使用原 Lab 2 checkpoint 与训练集归一化统计量（mean 0.49155/0.48225/0.44649，std 0.24713/0.24358/0.26170）。
