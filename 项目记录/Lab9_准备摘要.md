# Lab 9 只读准备摘要（2026-11-13）

> 状态：**未开始（准备完成，待启动）**。本轮只读核对 PDF、profile、checkpoint、数据和依赖；
> 未训练、未下载、未安装依赖、未修改系统配置，也未将 Lab 9 标记为完成。

## 一、必做内容与验收阈值

| 编号 | 必做内容 | 预期代码/工件 | 验收要点 |
|---|---|---|---|
| Task 1 | 统一模态接口与同步：视频 5 fps、冻结视觉编码器、跳过 `face_found=false`；log-mel（Nmel=64、nfft=400、nhop=160、fs=16 kHz、center=True）；音频 CNN 在 train 上训练、val 早停、冻结并缓存；显式缺模态 mask；按整数采样同步 | `src/multimodal/alignment.py`、`modality_mask.py`、`src/models/audio_cnn.py`、特征缓存 | 同一 `clip_id` 的音视频对应；窗口不重叠、无空隙；padding 不进入时间平均；mask 不改变存在模态（测试 1–3） |
| Task 2 | 融合注册表：video/audio 单模态、early、late、gated；单隐层头；记录 `\|θm\|`；参数匹配的单模态控制误差 ≤1% 或记录最近宽度；late 的 λ 在 val 网格选择并保留 1/2；保存 gate 统计 | `src/multimodal/fusion.py`、`src/diagnostics/gate_stats.py` | g≡1/0 与视频/音频分支一致；λ=1/0 与单模态一致；`summary.json` 含 macro-F1、accuracy、参数量、gate 摘要（测试 4） |
| Task 3 | 音频 SNR 噪声、时间掩码、Lab 8 视频模糊/丢帧；level 0 恒等、固定 seed；对同一模型做 full/no-audio/no-video/shuffle 干预；计算 R、R̃、δ；E3 冲突对估计器拒绝在协议 (б) 上计算 accuracy/macro-F1/ECE/risk | `src/multimodal/corruptions.py`、`pairs.py`、`src/diagnostics/contribution.py` | 无音频模型 δa≡0、Ra=0；SNR 误差 ≤0.1 dB；协议 (б) 的禁用指标抛错（测试 5–6） |
| E1 | 单模态、early、gated、late(λ=1/2 与 val λ)；macro-F1、accuracy、参数量、混淆矩阵；G、Gint、Gctrl；F=最佳策略、U=最强 val 控制；F/U 三个 seed 主对比 | 配置 `lab9_e1.yaml`、hypothesis、RUN 工件 | 预先冻结 F/U 定义与假设；三个 Δs 同号且 \|Δ̄\|≥2sΔ 才称差异确立；参数量差 >2 倍需讨论 |
| E2 | 模态 dropout（pdrop 来自 profile）；全数据/缺音频/缺视频的 M、R、R̃；mask vs shuffle；SNR ∈{30,20,10,0,−5} dB | `lab9_e2.yaml`、贡献/门控工件 | 每模型/缺失模态给出 M、R、R̃ 与同一替换向量；给出最大“噪声不如缺失”的 SNR 或明确不存在 |
| E3 | ≥200 对协议 (а) 与 ≥200 对协议 (б)，跨演员；rv/ra/r0、δij、conf、ḡ；协议 (в) 的 AUROC | `lab9_e3.yaml`、pairs 工件 | 协议 (б) 不计算 accuracy/macro-F1/ECE/risk；两种 AUROC 与 0.5 对照 |
| 测试 | 6 项必测 | `tests/test_lab9_core.py` | clip/actor/split 一致性；窗口；mask；gate/late 边界；δa/Ra；SNR 与禁用指标 |
| 报告 | 6 部分俄语报告 | `build_lab9_report.py` 等 | 协议、E1、E2、E3、Q1–Q5、限制；每个数字带 RUN_ID |

预注册时机：**E1 主对比（F/U 三 seed）之前**把 hypothesis.md 提交 Git；E1 搜索部分、E2、E3 各 1 seed。val 用于 λ、早停和其他超参数；test 只做最终数字；cal 不读。

## 二、Profile 与可用编码器

- `实验程序/configs/profiles/P0de9b5.yaml` **没有** `lab9_visual_encoder`、`lab9_encoder`、`lab9_p_drop`、`lab9_gate`；`profile_gen.py` 也还没有 Lab 9 字段生成器。生成这些字段需要隐藏交互输入学号；本轮未修改 profile。
- PDF 的两个编码器字段使用同一 `lab_pick(sid, 9, 0, 2, ...)` 切片但选项不同：
  - `lab9_visual_encoder`：`cnn_lab2` / `vit_lab2` / `ssl_lab4`；
  - `lab9_encoder`：`resnet18` / `vit_small`。
  正文描述的是 Lab 2 或 Lab 4 的编码器，因此实际应优先使用 `lab9_visual_encoder`；`lab9_encoder` 按既有决定保留公式结果，实际使用规则仍需老师/用户确认。
- Lab 2 的 6 个 r=1 checkpoint 均在 `实验结果/实验2/runs`；ResNet-8 特征维 256，ViT-tiny 隐维 192，输入均为 32×32 CIFAR。用作 RAVDESS 224×224 帧编码器时需要明确 resize/预处理策略。
- Lab 4 SimCLR 编码器可用：`实验结果/实验4/4954caed…62a50fc6`（E1_index 的 `simclr`，probe test 0.4503，feature 256，width 32）；另有 b0/b1 对照。编码器输入同为 32×32。
- 所有编码器都按 PDF 冻结；特征只提取一次并缓存。若选 `ssl_lab4`，需在 run passport 记录其 checkpoint hash。

## 三、数据依赖与缺口

- **RAVDESS 数据包缺失**：项目 `实验数据/数据集/` 中没有 RAVDESS；`实验数据/数据划分/` 没有 RAVDESS/actor split manifest。
- PDF 期望：24 actors、8 emotions、1440 clips；每 clip 3–4 s；224×224 人脸帧、10 fps；16 kHz 单声道；train/val/cal/test = 14/3/2/5 actors = 840/180/120/300 clips；cal 不读；按 actor 划分，同一 clip 的帧不跨角色。
- PDF 说“split inherited from Lab 2”，但 Lab 2 主数据是 CIFAR-10，项目中没有可直接继承的 RAVDESS actor 索引；需要课程数据协议的 split manifest，或按 PDF 的 14/3/2/5 规则构造并记录偏差。
- 数据适配还需要：`clip_id`、`face_found`、`av_offset_ms`、帧时间戳、音频偏移；这些字段/目录结构未知，无法在缺包时实现或验证。
- 本轮未下载 RAVDESS；也未请求任何数据包。

## 四、依赖与现有框架

- `实验程序/src/` 中尚缺 `multimodal/`、`models/audio_cnn.py`、`models/multimodal/`、`diagnostics/contribution.py`、`diagnostics/gate_stats.py`；需要新建。
- venv 已有：torch、torchvision、numpy、PyYAML、pytest、tqdm、psutil、matplotlib、pillow。
- venv **没有** torchaudio、librosa、soundfile、scipy、cv2、imageio；系统 Python 有 scipy、cv2、imageio，但没有 torchaudio/librosa/soundfile。
- 最小无安装方案：若 RAVDESS 音频是 WAV，使用标准库 `wave` + numpy 读取，使用 `torch.stft` + 自建 mel 滤波器实现 log-mel；视频帧用 PIL/torchvision。若音频是压缩视频容器，则需要 ffmpeg/torchaudio/av 之一，属于需要批准的依赖或解码方案。
- Lab 8 的 `src/corruptions/image.py` 可复用高斯模糊；帧丢弃可用索引 mask 实现，当前没有专门函数。
- PDF 明确 CPU 足够（预提取特征后）；无 GPU 时特征提取一次性完成并缓存。

## 五、实验结构与预注册

- E1 搜索（1 seed）：单模态、early、gated、late(λ=1/2、val λ)、参数匹配控制；计算 G、Gint、Gctrl。
- E1 主对比（3 seeds）：F=最佳策略，U=最强 val 控制；`Δs=MF(s)−MU(s)`，Δ̄、sΔ；三个 Δs 同号且 \|Δ̄\|≥2sΔ 才称差异确立。
- E2（1 seed）：dropout 融合与 E1 模型；缺音频/缺视频的 M、R、R̃；mask/shuffle；SNR 曲线。
- E3（1 seed）：≥200 对 (а) 与 (б)，跨演员；协议 (б) 只回答 rv/ra/r0、conf、ḡ；协议 (в) AUROC。
- 控制/禁止项：test 不选参；协议 (б) 不计算 accuracy/macro-F1/ECE/risk；参数量控制误差 ≤1% 或记录；同一模型干预与不同模型差值不得混用。

## 六、CPU 工作量粗估

数据包缺失，无法实测；以下为按 PDF 规模与已有 CPU 运行的粗估：

- 视觉特征：1440 clips × 约 18 帧（5 fps、3.5 s）≈ 26k 帧；Lab 2/4 小模型 CPU 前向约 1–5 分钟/编码器（含数据读取可能更久）。
- log-mel：1440 clips × 3.5 s，`torch.stft` CPU 约 1 分钟内；音频 CNN 840 clips、小网络，约 10–40 分钟（含早停）。
- 融合/E1 网格与 3-seed 主对比：特征已缓存后约 10–40 分钟。
- E2/E3 推理与冲突对：约 5–20 分钟。
- 合计约 30–120 分钟（不含首次数据解包/特征缓存写入）；若任一步 >15 分钟，按项目规则启用 `src/engine/progress.py` 并写 `训练进度.txt/json`。

## 七、阻塞与最小方案

1. **RAVDESS 包 + actor split manifest 缺失**（首要阻塞）。最小方案：用户提供项目内本地数据包及目录说明；若需下载，单独批准下载源与体积。若官方 split 缺失，按 PDF 的 14/3/2/5 actor 规则构造固定 seed 的 split，并记录与课程协议的偏差。
2. **Lab 9 profile 字段缺失/编码器字段冲突**。最小方案：后续用隐藏交互输入生成 `lab9_visual_encoder`、`lab9_encoder`、`lab9_p_drop`、`lab9_gate`；实际训练优先 `lab9_visual_encoder`，`lab9_encoder` 保留并说明歧义，等待老师确认。
3. **音频解码依赖不确定**。若包内是 WAV，按第四节的无安装方案实现；若是压缩容器，需用户批准 ffmpeg/torchaudio/av 之一，或提供已解码 WAV。
4. **224×224 帧与 32×32 编码器输入不匹配**。最小方案：在数据适配层 resize 到编码器输入并记录；这是协议选择，不是代码阻塞，但会影响特征质量和结论外推。
5. **CPU 时间与缓存空间**。特征/音频缓存预计数百 MB 内；先做小规模 smoke，记录实际耗时，再决定是否分批与启用进度文件。
6. **Lab 3 仍待验收**：不阻塞 Lab 9 主线；可选的跨模态注意力若要复用 Lab 3 代码，需先确认 Lab 3 状态，但不改变 Lab 9 必做范围。

## 八、建议实施顺序

1. 解决 RAVDESS 与 profile 阻塞，冻结 actor split、编码器、pdrop、gate。
2. 实现数据适配器（clip_id、face_found、音频/帧时间轴、归一化统计）。
3. 实现 log-mel 与音频 CNN；在 train 训练、val 早停、冻结并缓存 Za。
4. 用 profile 视觉编码器提取 Zv 并缓存；记录 checkpoint hash。
5. 实现统一模态接口、mask、alignment 与测试 1–3。
6. 实现 early/late/gated 融合、参数量与参数匹配控制、gate 统计与测试 4。
7. 实现噪声/时间掩码/视频模糊/丢帧、贡献估计、冲突对与测试 5–6。
8. 写 hypothesis.md 并在 E1 主对比前提交 Git。
9. E1 搜索（1 seed）→ E1 主对比（F/U，3 seeds）。
10. E2（1 seed）→ E3（1 seed）→ Q1–Q5 → 6 部分俄语报告 → 独立审计。
