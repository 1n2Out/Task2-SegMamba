# SegMamba 在 BraTS2020 上的轻量 decoder2 实验

- **研究归属** [A 按尺度轻量化](../../../ideas/A/README.md)
- **实验类型** 完整训练、内部测试、计时
- **关联基线或父实验** [SegMamba在BraTS2020上的基线分割实验](../../baseline/brats2020/2026-11-26-SegMamba在BraTS2020上的基线分割实验.md)
- **结果判定** 验证点估计达到参考线。内部测试存在小 ET 精度代价。

- **状态** 已完成
- **实验日期** 2026-12-03 至 2026-12-04（北京时间）
- **最后更新** 2026-12-04
- **最后复核** 2026-12-04
- **运行标识** `segmamba-lightweight-decoder2`
- **比较对象** 原始 SegMamba，`segmamba-baseline`

轻量版的验证集平均 Dice 为 81.49%（−0.08 个百分点），内部测试为 81.87%（−0.23 个百分点），同卡整卷推理中位数下降 18.12%。验证集新增一例小 ET 整例漏检，内部测试 ET Dice 下降 0.78 个百分点。[验证配对](../../../../results/brats2020/segmamba-lightweight-decoder2/comparison/val/comparison.json) · [测试配对](../../../../results/brats2020/segmamba-lightweight-decoder2/comparison/test/comparison.json) · [同卡计时](../../../../results/brats2020/segmamba-lightweight-decoder2/comparison/trained-profile/summary.json)

## 研究问题与预设标准

用半分辨率的 `1³` 投影和 `3³` 卷积压缩、细化深层特征，再转置卷积上采样，与原分辨率的跳跃特征相加。仅启用 `modules.lightweight_decoder2`，从头训练。免训练初筛的整卷中位数下降 18.73%。正式实验用两套各自训练的冻结权重复测，预设参考线为整卷中位延迟下降约 5%，验证集三区域平均 Dice 相对基线最多下降 0.50 个百分点。同时检查 WT、TC、ET 的 Dice、HD95 和固定 25 例小 ET 验证组。[模型实现](../../../../model_segmamba/segmamba.py#L214) · [预设标准与免训练结果](../../../archive/2026-12-05-研究整理/任务交接/2026-12-03-BraTS2020-SegMamba轻量decoder2免训练计时.md)

## 训练与评价

训练、评估和分析均在 Linux 主机 `ps` 的 `/home/hzh/hwh/SegMamba` 工作树执行。训练代码提交为 `c1b0488c29e4566af716f7920740aa6159f532fd`，训练启动时工作树仅修改 `configs/brats2020.json` 的轻量开关。Conda 环境为 `hwh-segmanba`，PyTorch 2.0.1+cu118、CUDA 11.8。NVIDIA RTX 6000 Ada 的物理编号为训练与验证 GPU 4（`GPU-ce18f1ea-1f14-c109-4d09-88c6bea8701e`），内部测试 GPU 2（`GPU-feb6d3a8-332d-85f3-e204-46e40dea1ffd`）。原始产物位于该工作树下的 `results/brats2020/segmamba-lightweight-decoder2/`。[运行配置](../../../../results/brats2020/segmamba-lightweight-decoder2/run.json) · [训练日志](../../../../results/brats2020/segmamba-lightweight-decoder2/train.log) · [基线记录](../../baseline/brats2020/2026-11-26-SegMamba在BraTS2020上的基线分割实验.md)

固定 seed 42，训练、验证、内部测试为 259、55、55 例。清单为 `/home/hzh/hwh/datasets/BraTS2020/split_seed42.json`，规范化 SHA-256 为 `947f8678605903ce2abf686cf93eddfb4a4357d9c6539ddd67f983fddd5d8ca7`。公用缓存为 `/home/hzh/hwh/datasets/cache/BraTS2020`，预处理版本为 `brats2020-nonzero-zscore-fp16-xyz-to-zcxy-v2`。训练用四模态非零体素 z-score、`128³` patch、batch size 1、33% 前景过采样、四类交叉熵、FP16 AMP 和 Nesterov SGD（初始学习率 0.01、动量 0.99、权重衰减 0.00003、多项式衰减），4 个 CPU 数学线程、4 个数据加载进程。[实验协议](../../../实验协议.md#brats2020)

完成 100 轮 × 250 步，实际优化器更新 24,991 次，未触发早停。第 1 轮及每 10 轮做整卷验证，按三区域平均 Dice 选出第 100 轮 `best.pth`（81.49%）。训练含验证及保存权重共 5.90 GPU·小时，基线为 6.13 GPU·小时，两次运行的 GPU 负载没有做配对控制。[末轮历史](../../../../results/brats2020/segmamba-lightweight-decoder2/history/epoch_100.json) · [本轮训练与测试摘要](../../../../results/brats2020/segmamba-lightweight-decoder2/evaluation/test/summary.json) · [基线摘要](../../../../results/brats2020/segmamba-baseline/evaluation/test/summary.json)

评估从各自冻结的 `best.pth` 恢复模型，使用 `128³` 滑窗、窗口 batch size 1、50% 重叠、高斯加权、CPU 合并和 FP16 AMP，关闭测试时增强及后处理。WT（1/2/4）、TC（1/4）和 ET（4）按患者整卷评分并等权平均。两侧皆空时 Dice=1、HD95=0，单侧为空时 Dice=0、HD95 取整卷对角线 373.13 mm。ET 阳性整例漏检指有标注而预测为空，阴性误报指无标注而预测出现 ET。差值均为轻量模型减基线，95% CI 用同一患者共同重抽样的 10,000 次 bootstrap 百分位法，seed 42。区间描述这两套固定权重下的患者抽样变动。本次内部测试使用冻结模型，固定测试集此前已用于基线评价与失败分析。[评价入口](../../../../evaluate_brats2020.py) · [报告口径](../../../实验协议.md#选模与评价)

## 验证集（55 例）

独立复算结果与第 100 轮训练内验证一致。三区域平均 Dice 的点估计下降 0.08 个百分点，满足最多下降 0.50 个百分点的预设参考线。配对区间下界为 −1.40 个百分点。[验证摘要及权重指纹](../../../../results/brats2020/segmamba-lightweight-decoder2/evaluation/val/summary.json) · [配对统计](../../../../results/brats2020/segmamba-lightweight-decoder2/comparison/val/comparison.json)

| 区域 | 基线 Dice | 轻量 Dice | Δ 百分点 [95% CI] | 基线 HD95（mm） | 轻量 HD95（mm） | Δ mm [95% CI] |
|---|---:|---:|---:|---:|---:|---:|
| WT | 91.00% | 90.31% | −0.69 [−2.65, +0.56] | 4.29 | 5.88 | +1.58 [−0.20, +4.51] |
| TC | 82.15% | 81.98% | −0.17 [−1.38, +1.09] | 7.30 | 13.47 | +6.17 [−1.29, +20.04] |
| ET | 71.58% | 72.20% | +0.61 [−1.14, +2.64] | 26.29 | 33.19 | +6.90 [+0.001, +20.48] |
| 三区域平均 | 81.58% | 81.49% | −0.08 [−1.40, +1.15] | 12.63 | 17.51 | +4.89 [−0.23, +14.41] |

| ET 分组（验证集） | 基线 | 轻量 decoder2 |
|---|---:|---:|
| 阳性 Dice（50 例） | 74.74% | 75.42% |
| 阳性 HD95（50 例，mm） | 6.53 | 14.13 |
| 阳性整例漏检 | 0/50 | 1/50 |
| 阴性误报 | 3/5 | 3/5 |

固定小 ET 组沿用原漏检诊断登记的 25 个患者 ID，按患者等权。以下上升和下降均指指标数值的方向。[固定病例清单](../../brats2020/2026-12-02-BraTS2020小增强区漏检诊断/patients.csv) · [小 ET 配对摘要](../../../../results/brats2020/segmamba-lightweight-decoder2/comparison/val-small-et/summary.json) · [小 ET 逐例结果](../../../../results/brats2020/segmamba-lightweight-decoder2/comparison/val-small-et/patients.csv) · [复核脚本](../../../../results/brats2020/segmamba-lightweight-decoder2/comparison/compare_small_et.py)

| 固定小 ET 组 | 基线 | 轻量 decoder2 | 配对 Δ [95% CI] | 上升 / 持平 / 下降 |
|---|---:|---:|---:|---:|
| ET Dice | 63.32% | 64.61% | +1.29 [−2.58, +5.65] 个百分点 | 7 / 0 / 18 |
| ET 召回率 | 64.75% | 66.54% | +1.79 [−1.87, +6.53] 个百分点 | 8 / 1 / 16 |
| ET HD95（mm） | 10.76 | 25.86 | +15.10 [−0.04, +44.94] mm | 10 / 8 / 7 |

病例 250 的 ET Dice 从 32.82% 升至 66.69%，体现了小组的均值上升可以由少数改善较大的病例拉动。病例 086 的 ET 真值只有 106 个体素，基线预测 13 个 ET 体素，轻量模型预测为空。该例 TC 和 ET 同时触发 373.13 mm 的空掩膜惩罚，对 55 例三区域平均 HD95 的差值贡献 +4.50 mm。仅作敏感性检查，余下 54 例的差值为 +0.40 mm。三例阴性误报的患者 ID 相同，但病例 281 的误报从 8,169 增至 35,707 体素。[验证配对明细](../../../../results/brats2020/segmamba-lightweight-decoder2/comparison/val/paired_patients.csv)

## 内部测试集（55 例）

测试与验证使用同一份第 100 轮轻量权重，SHA-256 为 `c03c160e63601d48fc3ec8a1aa36f7d7bd867a6daeab4578d540c30b92144176`。原始基线同为第 100 轮，SHA-256 为 `c169a9a70ec315ef1ad2528b53e9da6422b0e46f4409f9d44766c61ec83d047d`。[本轮测试摘要](../../../../results/brats2020/segmamba-lightweight-decoder2/evaluation/test/summary.json) · [基线测试摘要](../../../../results/brats2020/segmamba-baseline/evaluation/test/summary.json) · [配对统计](../../../../results/brats2020/segmamba-lightweight-decoder2/comparison/test/comparison.json)

| 区域 | 基线 Dice | 轻量 Dice | Δ 百分点 [95% CI] | 基线 HD95（mm） | 轻量 HD95（mm） | Δ mm [95% CI] |
|---|---:|---:|---:|---:|---:|---:|
| WT | 89.86% | 90.00% | +0.15 [−0.29, +0.64] | 6.00 | 7.75 | +1.75 [−0.29, +5.40] |
| TC | 82.08% | 82.02% | −0.06 [−1.06, +1.00] | 6.53 | 7.13 | +0.60 [−0.63, +2.62] |
| ET | 74.38% | 73.60% | −0.78 [−1.57, −0.08] | 32.00 | 30.88 | −1.11 [−2.90, +0.10] |
| 三区域平均 | 82.10% | 81.87% | −0.23 [−0.80, +0.35] | 14.84 | 15.26 | +0.41 [−0.99, +2.48] |

| ET 分组（内部测试） | 基线 | 轻量 decoder2 |
|---|---:|---:|
| 阳性 Dice（51 例） | 80.21% | 79.37% |
| 阳性 HD95（51 例，mm） | 5.24 | 4.04 |
| 阳性整例漏检 | 0/51 | 0/51 |
| 阴性误报 | 4/4 | 4/4 |

ET 阳性组仍有 −0.84 个百分点 Dice 差值（95% CI −1.65 至 −0.08），说明测试 ET 重叠率的下降也出现在有 ET 的患者中。ET 阳性 HD95 有 −1.20 mm 的点估计改善（95% CI −3.10 至 +0.12），其中病例 331 从 42.70 降至 4.47 mm。WT 边界距离的上涨集中在少数患者，病例 277 从 21.68 增至 109.22 mm。四例阴性仍受 373.13 mm 的空掩膜惩罚。[测试逐例评分](../../../../results/brats2020/segmamba-lightweight-decoder2/evaluation/test/per_patient.csv) · [测试配对明细](../../../../results/brats2020/segmamba-lightweight-decoder2/comparison/test/paired_patients.csv)

## 同卡推理成本

冻结权重在物理 GPU 2（RTX 6000 Ada，驱动 595.71.05）上配对计时，复用验证清单前三例 011、026、027，每例 18 窗。共四轮整卷计时，每轮交替两组先后顺序，切换模型后预热一卷。每组每例保留四次无 hook 的整卷计时，每组共 12 次。计时从内存输入到原始标签图，包含搬运、滑窗合并和 argmax，读取缓存、评分和保存产物在计时区间外。另用 CUDA events 单独测 `decoder2`，每组每例两次，共 108 窗。GPU 启动快照、逐秒进程采样、配置与环境记录保留在分析目录。[计时入口](../../../../results/brats2020/segmamba-lightweight-decoder2/comparison/profile_trained.py) · [独立运行环境与权重指纹](../../../../results/brats2020/segmamba-lightweight-decoder2/comparison/trained-profile/summary.json) · [GPU 逐秒采样](../../../../results/brats2020/segmamba-lightweight-decoder2/comparison/trained-profile/gpu_process_utilization.log)

| 项目 | 原版 | 轻量 decoder2 |
|---|---:|---:|
| 整卷中位耗时（Q25–Q75，秒） | 3.620（3.567–3.636） | 2.964（2.901–3.066） |
| `decoder2` 每窗中位耗时（Q25–Q75，毫秒） | 22.416（22.340–22.507） | 1.998（1.996–2.000） |
| 峰值已分配 / 预留显存（GiB） | 1.913 / 2.311 | 1.724 / 2.123 |
| `decoder2` 参数量 | 228,096 | 27,072 |
| 整模参数量 | 67,416,196 | 67,215,172 |

整卷中位延迟下降 **18.12%**，四轮降幅分别为 14.32%、17.57%、18.45%、20.06%。`decoder2` 每窗中位耗时下降 91.09%，模块参数量下降 88.13%，整模参数量下降 0.30%。开始时 GPU 利用率为 0%，逐秒采样期间唯一的 GPU 计算进程是本轮计时。按相同三例复测，训练后的整卷降幅与免训练初筛的 18.73% 接近。[整卷原始计时](../../../../results/brats2020/segmamba-lightweight-decoder2/comparison/trained-profile/whole_volume_runs.csv) · [逐窗原始计时](../../../../results/brats2020/segmamba-lightweight-decoder2/comparison/trained-profile/decoder2_windows.csv)

测试评估独立记录的轻量模型中位耗时为 3.249 秒/卷（Q25–Q75 3.105–3.388），峰值已分配/预留显存为 1.723/2.123 GiB。原始基线的历史测试中位数为 4.221 秒/卷，实验的加速率按同卡复测计算。[轻量测试效率](../../../../results/brats2020/segmamba-lightweight-decoder2/evaluation/test/summary.json) · [基线测试效率](../../../../results/brats2020/segmamba-baseline/evaluation/test/summary.json)

## 结论与适用范围

四轮同卡复测均达到预设的约 5% 整卷降幅。轻量版也达到验证集平均 Dice 的点估计参考线，配对区间仍覆盖超过 0.50 个百分点的下降。内部测试 ET Dice 下降。验证小 ET 组的平均 Dice 和召回有所上升，改善病例分别只有 7/25 和 8/25，且出现一例整例漏检。整体平均 Dice 应与 ET 检出和边界指标共同报告。

本轮将轻量 `decoder2` 保留为推理加速候选，沿用原始 SegMamba 作为分割精度对照。证据来自固定 seed 42、每组一次训练和同卡三个病例的重复计时。若进一步决定采用轻量版，在开发数据或独立队列上复核小 ET 整例漏检和 WT 边界异常。
