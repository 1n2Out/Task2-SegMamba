# SegMamba 在 BraTS 2021 上的基线分割实验

> 状态：已归档（旧目录副本）；归档日期：2026-12-05。实验结果与按数据集记录重复；保留原有溯源文字差异，停止双份维护。 [唯一维护记录](../../../experiments/baseline/brats2021/2026-12-03-SegMamba在BraTS2021上的基线分割实验.md)。下文状态、命令和“下一步”保留历史语境，不构成当前任务。

- 状态：训练与内部测试已完成
- 实验日期：2026-12-02 至 2026-12-03
- 最后更新：2026-12-03
- 最后复核：2026-12-03
- 记录编号：`EXP-20261203-BraTS2021-SegMamba-baseline`
- 运行标识：`brats2021/segmamba-baseline`

原始 SegMamba 在 BraTS 2021 固定划分上完成了 100 轮训练。第 100 轮在 187 例验证患者上达到最高三区域平均 Dice **87.12%**，平均 HD95 **7.58 mm**。冻结该轮权重后，在 187 例内部测试患者上的三区域平均 Dice 为 **86.84%**，平均 HD95 为 **11.73 mm**。[验证摘要](../../../../results/brats2021/segmamba-baseline/validation/epoch_100/summary.json) · [测试摘要](../../../../results/brats2021/segmamba-baseline/evaluation/test/summary.json)

## 数据与研究设置

本实验为 BraTS 2021 建立后续模型比较的基线。使用 `BraTS2021_Training_Data.tar` 中的 1,251 例带标注患者，以 seed 42 固定划分为训练 877 例、验证 187 例、内部测试 187 例，三个集合的患者 ID 互斥。清单位于 `/home/hzh/hwh/datasets/BraTS2021/split_seed42.json`，缓存位于 `/home/hzh/hwh/datasets/cache/BraTS2021/`。T1、T1ce、T2、FLAIR 按患者和模态对非零体素做 z-score 归一化，训练时将原始 ET 标签 4 映射到训练类别 3。[数据入口](../../../../README.md#本地-brats-2021-数据) · [运行配置](../../../../results/brats2021/segmamba-baseline/run.json)

## 训练与选模

在 `/home/hzh/hwh/SegMamba` 工作树中运行，代码以 `b20ef08` 为基点，使用工作树中的 BraTS 2021 适配。环境为 `hwh-segmanba`，使用单张 NVIDIA A100 80GB PCIe、PyTorch 2.0.1 和 CUDA 11.8。原始 SegMamba 的扩展模块均关闭。从头训练，采用 `128³` patch、batch size 1、33% 前景过采样、FP16 AMP、四类交叉熵及 Nesterov SGD。初始学习率为 0.01，动量为 0.99，权重衰减为 0.00003，学习率按多项式衰减。[训练入口](../../../../train_brats2021.py) · [训练实现](../../../../train_brats2020.py) · [运行配置](../../../../results/brats2021/segmamba-baseline/run.json)

每轮计划 250 步，100 轮累计完成 24,991 次优化器更新。第 1 轮及每逢 10 的倍数轮做整卷验证。早停设为 `patience=5`、`min_delta=0.0001`，本次未触发。第 90 轮验证平均 Dice 为 86.43%，第 100 轮升至 87.12%，按验证集三区域平均 Dice 保存为 `best.pth`。末轮训练交叉熵为 0.01919。已完成轮次累计耗时 11.23 GPU·小时，其中训练阶段 6.67 小时、验证阶段 4.53 小时。训练进程的 PyTorch 峰值预留显存为 8.41 GiB。[逐轮记录](../../../../results/brats2021/segmamba-baseline/history) · [末轮记录](../../../../results/brats2021/segmamba-baseline/history/epoch_100.json) · [训练日志](../../../../results/brats2021/segmamba-baseline/train.log)

## 验证集结果

| 第 100 轮验证集（187 例） | WT | TC | ET | 三区域宏平均 |
|---|---:|---:|---:|---:|
| Dice（%）↑ | 92.39 | 87.18 | 81.77 | **87.12** |
| HD95（mm）↓ | 4.84 | 5.59 | 12.31 | **7.58** |

181 例 ET 阳性患者的平均 ET Dice 为 83.38%，平均 ET HD95 为 4.48 mm，整例漏检 0/181。6 例无 ET 标注的患者中有 4 例产生误报。[验证摘要](../../../../results/brats2021/segmamba-baseline/validation/epoch_100/summary.json) · [验证逐例评分](../../../../results/brats2021/segmamba-baseline/validation/epoch_100/per_patient.csv)

## 内部测试口径

2026-12-03 在宿主机 GPU 0 的 NVIDIA A100 80GB PCIe 上评估冻结的第 100 轮 `best.pth`。测试输出的患者 ID 与固定清单的 187 例内部测试患者完全一致。整卷推理使用 FP16 AMP、`128³` 窗口、窗口 batch size 1、50% 重叠和高斯加权，在 CPU 端合并，测试时增强关闭。WT、TC、ET 分别对应原始标签 {1, 2, 4}、{1, 4}、{4}。每项指标先逐患者整卷计算，再按患者等权汇总，宏平均在患者内对三区域取算术平均。双侧为空时 Dice 记 1、HD95 记 0。单侧为空时 Dice 记 0、HD95 记整卷对角线长度，本队列为 373.13 mm。HD95 的表面距离按双向六邻域合并。[评估入口](../../../../evaluate_brats2021.py) · [评估实现](../../../../evaluate_brats2020.py) · [测试摘要](../../../../results/brats2021/segmamba-baseline/evaluation/test/summary.json)

训练前，测试病例 `BraTS2021_00016` 曾用于 CPU 数据读取、指标和 NIfTI 导出检查，当时使用探针模型。本次为基线权重的首次全量内部测试，权重按验证集 Dice 选出。以下 ET 分组和误差统计来自此次冻结权重的测试输出。

## 187 例内部测试结果

| 区域 | Dice 均值 ± SD（%）↑ | Dice 均值 95% CI（%） | HD95 均值 ± SD（mm）↓ | HD95 均值 95% CI（mm） | HD95 中位数 [Q1, Q3]（mm） |
|---|---:|---:|---:|---:|---:|
| WT 全肿瘤 | 91.69 ± 10.31 | 90.08–93.03 | 6.05 ± 11.86 | 4.49–7.88 | 2.24 [1.41, 4.58] |
| TC 肿瘤核心 | 86.64 ± 21.04 | 83.43–89.53 | 11.50 ± 47.22 | 5.60–19.12 | 2.24 [1.41, 6.00] |
| ET 增强肿瘤 | 82.19 ± 24.31 | 78.47–85.59 | 17.63 ± 70.48 | 8.80–29.05 | 1.41 [1.00, 2.91] |
| **三区域宏平均** | **86.84 ± 16.02** | **84.42–89.04** | **11.73 ± 37.21** | **7.05–17.68** | **2.57 [1.48, 5.80]** |

SD 为患者间总体标准差（`ddof=0`）。95% CI 用 10,000 次患者级 bootstrap 计算，固定权重并以 seed 42 有放回重抽 187 名患者，保留同一患者的三区域指标，取均值分布的 2.5 和 97.5 百分位。[测试摘要](../../../../results/brats2021/segmamba-baseline/evaluation/test/summary.json) · [测试逐例评分](../../../../results/brats2021/segmamba-baseline/evaluation/test/per_patient.csv)

| ET 标注组 | 平均 Dice | 平均 / 中位 HD95 | 患者级判空 |
|---|---:|---:|---|
| 有 ET（180 例） | 84.83% | 5.88 / 1.41 mm | 整例漏检 1/180 |
| 无 ET（7 例） | 14.29% | 319.82 / 373.13 mm | 误报 6/7 |

整例漏检患者 `BraTS2021_01530` 的真值 ET 为 125 个体素。6 例无 ET 患者的误报分别为 1、416、6、2,220、3,024 和 6,883 个体素。它们触发的 6 次单侧空掩膜罚分，对全部 187 例的 ET 平均 HD95 贡献 11.97 mm，阳性整例漏检另贡献 2.00 mm。[测试逐例评分](../../../../results/brats2021/segmamba-baseline/evaluation/test/per_patient.csv)

## 计算成本与结论

模型有 67,416,196 个可训练参数。首例预热后，从内存影像到标签图的整卷推理平均耗时 4.45 秒/例，中位数为 4.41 秒/例，Q1–Q3 为 4.25–4.53 秒/例。推理峰值显存为已分配 1.91 GiB、预留 2.28 GiB。[测试效率与计时口径](../../../../results/brats2021/segmamba-baseline/evaluation/test/summary.json)

该权重作为 BraTS 2021 固定划分的原始 SegMamba 基线。测试 ET 的 HD95 均值明显高于中位数，6 例无 ET 误报的罚分占均值的约 68%。后续模型比较宜在同一患者划分上同时报告整体分割指标、无 ET 误报和阳性整例漏检。[实验索引](../../../实验索引.md)
