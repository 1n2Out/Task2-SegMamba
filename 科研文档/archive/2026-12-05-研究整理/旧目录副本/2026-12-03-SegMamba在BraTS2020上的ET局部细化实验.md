# SegMamba 在 BraTS2020 上的 ET 局部细化实验

> 状态：已归档（旧目录副本）；归档日期：2026-12-05。实验结果与按数据集记录重复；保留原有溯源文字差异，停止双份维护。 [唯一维护记录](../experiments/brats2020/2026-12-03-SegMamba在BraTS2020上的ET局部细化实验.md)。下文状态、命令和“下一步”保留历史语境，不构成当前任务。

> 2026-12-05 配置迁移说明：旧文曾记载配置已移至[归档目录（缺件说明）](../../README.md#历史配置缺件)，2026-12-05 核查时该配置归档目录不存在，不能将其视为可访问快照；实际设置以运行快照或对应提交为准。下文原命令及提交号保留用于追溯，新实验请使用统一配置入口。

- **状态** 已完成。训练于 2026-12-02 完成，内部测试与结果复核于 2026-12-03 完成。
- **正式运行** `results/brats2020/segmamba-et-local-refinement`，基线为 `results/brats2020/segmamba-baseline`。
- **主要结果** 验证集三区域平均 Dice 从 81.58% 变为 81.13%，内部测试从 82.10% 变为 81.07%。测试 Dice 配对差值为 -1.03 [-2.11, -0.05] 个百分点。

## 实验设计与溯源

研究问题是局部分类能否在已定位的 ET 病灶上补回遗漏体素，并维持整体分割和误报表现。从头训练，在原始 SegMamba 上仅启用 ET 局部细化头（增加 1,092 个参数）。每个滑窗中，候选位置取粗预测 ET 的立方邻域（半径 2 体素）和粗预测为肿瘤且最高类与 ET 的概率差 ≤0.15 的位置。局部头用 T1ce 特征、解码特征和四类粗分数预测残差。候选范围和配置在本次训练前固定。[候选检查与冒烟验证](../experiments/brats2020/2026-12-02-SegMamba局部细化候选区检查.md) · 局部配置（旧归档路径 `科研文档/archive/2026-12-05-配置文件/brats2020-et-local-refinement.json`，当前工作树缺失；以运行快照或历史提交为准） · [运行快照](../../../../results/brats2020/segmamba-et-local-refinement/run.json)

Linux 工作树 `/home/hzh/hwh/SegMamba`，基于 `b20ef08aa6712a78f99cd10fe76d4f71a9528c36` 及未提交的局部细化实现。环境 `hwh-segmanba`，NVIDIA RTX 6000 Ada、PyTorch 2.0.1+cu118、CUDA 11.8。训练与测试使用 GPU 5，独立验证复算使用 GPU 3。固定 seed 42，训练/验证/内部测试 259/55/55 例，清单 `../datasets/BraTS2020/split_seed42.json` 的规范化摘要为 `947f8678605903ce2abf686cf93eddfb4a4357d9c6539ddd67f983fddd5d8ca7`。沿用四模态非零体素 z-score 预处理、`128³` patch、batch size 1、33% 前景过采样、交叉熵、Nesterov SGD 和 FP16 AMP。[实验协议](../../../实验协议.md) · [训练日志](../../../../results/brats2020/segmamba-et-local-refinement/train.log)

完成 100 轮，每轮 250 步，实际优化器更新 24,992 次，未触发早停。按 55 例验证患者 WT、TC、ET 平均 Dice 选择第 80 轮（81.13%），第 100 轮为 80.95%。测试前冻结 `best.pth`，SHA-256 为 `64261aed0da51aa2a840abca893356e519128889cbac11f68a2543592b2ac406`。整卷推理用 `128³` 窗口、50% 重叠、高斯加权，无测试时增强或后处理。[最佳轮验证摘要](../../../../results/brats2020/segmamba-et-local-refinement/validation/epoch_080/summary.json) · [末轮记录](../../../../results/brats2020/segmamba-et-local-refinement/history/epoch_100.json)

## 评价口径

对 WT（1/2/4）、TC（1/4）、ET（4）逐患者整卷评分后等权平均。两侧皆空时 Dice=1、HD95=0，单侧为空时 Dice=0、HD95=整卷对角线 373.13 mm。阳性整例漏检按预测 ET 为空，阴性误报按预测中出现任一 ET 体素。差值均为局部细化减基线，95% CI 用 seed 42、10,000 次患者级配对 bootstrap 百分位法。区间描述固定权重下的患者抽样变动。该内部测试集曾用于基线评价和失败分析，此次按训练前固定的方法和验证选模规则报告测试结果。

## 验证集与固定小 ET 组

| 区域 | 基线 Dice | 局部细化 Dice | 配对 Δ（百分点）[95% CI] | 基线 HD95 | 局部细化 HD95 | 配对 Δ（mm）[95% CI] |
|---|---:|---:|---:|---:|---:|---:|
| WT | 91.00% | 90.91% | -0.09 [-0.63, +0.54] | 4.29 | 4.46 | +0.17 [-0.26, +0.60] |
| TC | 82.15% | 80.19% | -1.96 [-4.46, +0.05] | 7.30 | 8.50 | +1.20 [+0.47, +2.10] |
| ET | 71.58% | 72.30% | +0.71 [-1.31, +3.03] | 26.29 | 26.74 | +0.45 [-0.74, +1.66] |
| 三区域平均 | 81.58% | 81.13% | -0.44 [-1.92, +1.05] | 12.63 | 13.23 | +0.61 [+0.06, +1.22] |

| 模型 | ET 阳性平均 Dice | ET 阳性平均 HD95（mm） | 阳性整例漏检 | 无 ET 患者误报 |
|---|---:|---:|---:|---:|
| 基线 | 74.74% | 6.53 | 0/50 | 3/5 |
| 局部细化 | 75.53% | 7.02 | 0/50 | 3/5 |

[验证逐例评分](../../../../results/brats2020/segmamba-et-local-refinement/evaluation/val/per_patient.csv) · [验证配对统计](../../../../results/brats2020/segmamba-et-local-refinement/comparison/val/comparison.json)

在原诊断固定的较小 ET 阳性 25 例中，按原始标注做三维 26 邻域标记，固定基线已命中的病灶，两模型在同一清单上计算覆盖比例。表中覆盖率先在单个患者的这些病灶内等权平均，再对患者等权平均。百分指标的差值单位为百分点。

| 固定较小 ET 组（25 例） | 基线 | 局部细化 | 配对 Δ [95% CI] | 上升 / 持平 / 下降人数 |
|---|---:|---:|---:|---:|
| ET Dice | 63.32% | 65.46% | +2.14 [-2.25, +7.14] | 11/0/14 |
| ET 召回率 | 64.75% | 70.85% | +6.10 [+2.82, +9.96] | 21/0/4 |
| 基线命中病灶的覆盖率 | 66.27% | 69.07% | +2.79 [-9.31, +12.91] | 17/0/8 |
| ET HD95（mm） | 10.76 | 11.48 | +0.73 [-1.85, +3.32] | 9/7/9 |

基线命中 50/171 个病灶，局部细化命中 56/171 个，新命中 12 个、失去 6 个。逐例核对真值和两组掩膜的形状、仿射矩阵后计数，局部细化补回 13,949 个 ET 体素，同时新漏 2,088 个。新增误报 38,580 个，消除原误报 14,924 个，小 ET 组假阳性总体积由 80,040 变为 103,696 体素。这些是两次独立训练最终预测的差异，包含联合训练对主干的影响。[逐例体素转换](../../../../results/brats2020/segmamba-et-local-refinement/comparison/val-small-et/patients.csv) · [固定病灶清单与覆盖](../../../../results/brats2020/segmamba-et-local-refinement/comparison/val-small-et/lesions.csv) · [复核脚本](../../../../results/brats2020/segmamba-et-local-refinement/comparison/val-small-et/measure.py)

病例 086 的 ET Dice 从 21.85% 升至 62.96%，召回率从 12.26% 升至 48.11%。病例 148 的 ET Dice 从 34.59% 升至 49.57%，剔除该例后其余 24 例的 ET Dice 均值差为 +1.61 个百分点。病例 323 的 ET 召回率仍只有 0.51%。无 ET 的 3 个误报患者与基线相同，但其中病例 281 的假阳性体积从 8,169 增至 32,185 体素。[原基线诊断](../../../experiments/B/brats2020/2026-12-02-BraTS2020小增强区漏检诊断.md) · [本轮验证配对明细](../../../../results/brats2020/segmamba-et-local-refinement/comparison/val/paired_patients.csv)

## 内部测试集（55 例）

| 区域 | 基线 Dice | 局部细化 Dice | 配对 Δ（百分点）[95% CI] | 基线 HD95 | 局部细化 HD95 | 配对 Δ（mm）[95% CI] |
|---|---:|---:|---:|---:|---:|---:|
| WT | 89.86% | 88.53% | -1.32 [-2.30, -0.54] | 6.00 | 6.58 | +0.57 [-0.02, +1.22] |
| TC | 82.08% | 81.59% | -0.49 [-2.59, +1.89] | 6.53 | 6.13 | -0.40 [-3.29, +1.53] |
| ET | 74.38% | 73.10% | -1.28 [-2.66, -0.03] | 32.00 | 31.79 | -0.20 [-1.71, +0.96] |
| 三区域平均 | 82.10% | 81.07% | -1.03 [-2.11, -0.05] | 14.84 | 14.84 | -0.01 [-1.19, +0.96] |

| 模型 | ET 阳性平均 Dice | ET 阳性平均 HD95（mm） | 阳性整例漏检 | 无 ET 患者误报 |
|---|---:|---:|---:|---:|
| 基线 | 80.21% | 5.24 | 0/51 | 4/4 |
| 局部细化 | 78.83% | 5.02 | 0/51 | 4/4 |

阳性 ET 平均 Dice 配对差值为 -1.38 [-2.90, +0.05] 个百分点，阳性 ET 平均 HD95 差值为 -0.22 [-1.86, +0.99] mm。[测试逐例评分](../../../../results/brats2020/segmamba-et-local-refinement/evaluation/test/per_patient.csv) · [测试摘要及权重指纹](../../../../results/brats2020/segmamba-et-local-refinement/evaluation/test/summary.json) · [患者级配对区间](../../../../results/brats2020/segmamba-et-local-refinement/comparison/test/comparison.json) · [配对明细](../../../../results/brats2020/segmamba-et-local-refinement/comparison/test/paired_patients.csv)

验证与测试各导出 55 份原始 BraTS 标签编码的整卷掩膜，保存在本次运行目录。[验证掩膜](../../../../results/brats2020/segmamba-et-local-refinement/evaluation/val/predictions) · [测试掩膜](../../../../results/brats2020/segmamba-et-local-refinement/evaluation/test/predictions)

## 成本与判断

训练（含验证和保存）6.60 GPU·小时。测试记录有 67,417,288 个参数，整卷推理平均 3.70 秒/例，中位数 3.71 秒/例，峰值已分配/预留显存 1.91/2.31 GiB。原基线平均 4.14 秒/例，两次为分别运行的计时。[本轮测试效率](../../../../results/brats2020/segmamba-et-local-refinement/evaluation/test/summary.json) · [基线测试效率](../../../../results/brats2020/segmamba-baseline/evaluation/test/summary.json)

验证结果支持局部细化能在多位小 ET 患者上提高召回，但小组 ET Dice 的个体改善只有 11/25 例，三区域平均 Dice 下降。保留原始 SegMamba 为整体分割对照，优先按已保存的验证掩膜复盘新增误报和 WT/TC 得失，再决定是否投入等参数对照。本轮证据限于固定划分、每种配置各一次训练。
