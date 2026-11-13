# Lab 8 只读依赖与任务准备摘要（2026-11-13）

> 本轮不启动 Lab 8 正式训练，不安装依赖、不下载数据。本文件只记录已核查的依赖、预期配置和阻塞项。

## 一、任务与实验结构

- 必做 Tasks 1–4：校准与温度缩放；五类腐蚀 × 强度 0–5；FGSM/PGD；拒答与 OOD 检测。
- E1（1 seed）：两模型在干净 test 上的 accuracy、ECE、NLL、Brier、可靠性图；val 上选 T★；比较缩放前后。
- E2（主对比，3 seeds）：干净 test（A）与 profile 腐蚀强度 ℓ=5（B）的 ECE 增益 g=ECE(T=1)−ECE(T★)；预注册 hypothesis.md（E2 前提交 Git）；三配对差。
- E3（1 seed）：FGSM ε∈{0,1,2,4,8}/255；profile ε 的 PGD（K=10、α=2.5ε/K、随机起点）；检查 ∥δ∥∞、x_adv∈[0,1]。
- 6 项必测；报告 6 部分；`reliability.json` 必须含 `undefined` 字段。

## 二、Profile 预期值（学号 13，尚未写入正式 profile）

- `lab8_arch = cnn`
- `lab8_corruption = contrast`
- `lab8_pgd_eps_255 = 8`
- 公共设置：ECE M=15 等宽区间；PGD K=10、R=1。

## 三、已有依赖

- Lab 2 的 r=1 检查点记录在 `实验结果/实验2/分析/Lab8_artifacts.json`：
  - CNN seed1：RUN `8bed57af…_20261110T200742Z_ae128960`，test accuracy 0.8476，checkpoint 路径已记录。
  - ViT seed1：RUN `856008ab…_20261110T221602Z_3db450a4`，test accuracy 0.6836。
- CIFAR-10 原始数据与 Lab 0 split 已存在（`实验数据/数据集/cifar-10-batches-py`、`实验数据/数据划分/cifar10_seed1729.json`）；cal 角色 2000 张首次在 Lab 8 使用。
- Lab 2 腐蚀参数只覆盖 3 类 × 强度 0–3；Lab 8 需要 5 类 × 强度 0–5，需要新实现/扩展，不依赖下载。

## 四、阻塞与待确认

1. **OOD 数据缺失**：SVHN test 与 CIFAR-100 test（排除协议 11 类）未下载；Lab 8 需要用户批准下载，或先做无 OOD 的 E1–E3 子集并明确标注。
2. **3 个检查点**：`Lab8_artifacts.json` 只记录 seed1 的 CNN/ViT r=1 检查点；E2 需要三 seeds。若找不到 Lab 2 E3 的其他 r=1 检查点，按 PDF 允许的方式把 test 分成三份并记录替换。
3. **课程数据协议**仍缺失：cal 的官方定义、CIFAR-100 排除的 11 类无法按官方协议构造；需记录为限制。
4. **攻击子集**：无 GPU 时按 PDF 使用固定 1000 张 test 子集；需在配置中记录子集索引与 seed。
5. **Lab 4 编码器**：可选分支；当前 Lab 4 编码器工件存在，但 Lab 8 主线是 Lab 2 检查点，不阻塞。

## 五、建议的下一阶段顺序

1. 确认是否批准 SVHN/CIFAR-100 下载；若不批准，先实现无 OOD 的校准/腐蚀/攻击主线并标注。
2. 实现腐蚀注册表（5 类 × 0–5，固定 seed、校验和）、ECE/NLL/Brier、温度缩放、FGSM/PGD、拒答/AURC/AUROC。
3. 用 seed1 CNN/ViT 做 E1 与 E3 的 smoke；E2 前写 hypothesis.md 并提交。
4. 运行 E1–E3，生成 reliability.json、报告与验收矩阵。
