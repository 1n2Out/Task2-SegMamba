# SegMamba 无增强区病例 15% 采样对照

状态：已完成  
实验日期、最后更新与复核：2026-11-28  
运行标识：`segmamba-et-absent-15pct`

## 实验设计

以已完成的 `segmamba-baseline` 为对照，从头训练一次 SegMamba。训练集共 259 人，其中 18 人整例无增强区标注。把每步抽到这组患者的概率由 18/259（6.95%）调至 15%，另 241 人合计占 85%。各组内等概率、有放回抽样，前景 patch 采样概率仍为 33%。每轮实际抽样次数保存在运行目录的 `history/epoch_*.json` 中，字段为 `case_draws`。

沿用 seed 42 固定划分、128³ patch、batch size 1、数据增强、优化器和学习率计划。固定 100 轮 × 250 步，关闭早停。第 1 轮及每 10 轮在原 55 例验证患者上做整卷评价，按 WT、TC、ET 宏平均 Dice 选取最佳权重。55 例内部测试患者已用于先前的失败分析，本实验只使用训练和验证数据。

## 验证集判定标准

从最佳权重对应轮次的逐患者结果计算。四项条件同时满足时，保留 15% 方案进入复验。指标变化以未四舍五入的基线数值计算。这是开发集筛选标准。

| 指标 | 基线 | 进入复验的条件 |
|---|---:|---|
| 无增强区患者整例误报 | 3/5 | ≤2/5 |
| 有增强区患者整例漏检 | 0/50 | 维持 0/50 |
| 有增强区组平均 ET Dice | 74.74% | 下降 ≤1 个百分点 |
| 有增强区组平均 ET HD95 | 6.53 mm | 增加 ≤1 mm |

另保留全体验证患者的三区域 Dice、HD95 和 5 例无增强区患者的逐例预测体素数。基线对照取自[第 100 轮逐患者结果](../../results/brats2020/segmamba-baseline/validation/epoch_100/per_patient.csv)。

## 运行与产物

- Linux 工作目录为 `/home/hzh/hwh/SegMamba`，Conda 环境为 `hwh-segmanba`。
- 代码为分支 `eval_et`、提交 `9c6c6a17aa1a3fe2b9b4bf0acb02f07764149a37` 的工作树，包含本次对 `train_brats2020.py` 和 `light_training/dataloading/base_data_loader.py` 的未提交修改。
- 数据划分为 `../datasets/BraTS2020/split_seed42.json`，缓存为 `../datasets/cache/BraTS2020`。
- 启动参数为 `--et-absent-probability 0.15 --no-early-stopping --run-dir results/brats2020/segmamba-et-absent-15pct --background`。
- [运行目录](../../results/brats2020/segmamba-et-absent-15pct/)保存训练日志 `train.log`、环境与配置 `run.json`、权重 `best.pth` 及 `validation/epoch_*/per_patient.csv`。

2026-11-28 在 Linux 主机 `ps` 提交后台训练，启动 PID 为 `311282`，指定 RTX 6000 Ada（物理 GPU 4，UUID `GPU-ce18f1ea-1f14-c109-4d09-88c6bea8701e`）。

## 结果

训练完成 100/100 轮，共抽取病例 25,000 次，其中无增强区病例 3,854 次（15.42%）。已核对训练日志和两个检查点：`latest.pth` 为第 100 轮，`best.pth` 为第 90 轮。以下对照使用相同的 55 例验证患者，各取预设选模规则下的最佳权重。[训练日志](../../results/brats2020/segmamba-et-absent-15pct/train.log) · [第 90 轮逐患者结果](../../results/brats2020/segmamba-et-absent-15pct/validation/epoch_090/per_patient.csv)

| 预设指标 | 基线（第 100 轮） | 15% 采样（第 90 轮） | 判定 |
|---|---:|---:|---|
| 无增强区患者整例误报 | 3/5 | 3/5 | 未达到 ≤2/5 |
| 有增强区患者整例漏检 | 0/50 | 0/50 | 达到 |
| 有增强区组平均 ET Dice | 74.74% | 74.63% | 下降 0.11 个百分点，达到 |
| 有增强区组平均 ET HD95 | 6.53 mm | 7.95 mm | 增加 1.42 mm，超过 1 mm 上限 |

| 全部 55 例验证患者 | 基线 Dice | 15% 采样 Dice | 基线 HD95（mm） | 15% 采样 HD95（mm） |
|---|---:|---:|---:|---:|
| WT | 91.00% | 91.33% | 4.29 | 6.03 |
| TC | 82.15% | 80.25% | 7.30 | 7.26 |
| ET | 71.58% | 71.48% | 26.29 | 27.58 |
| 三区域宏平均 | 81.58% | 81.02% | 12.63 | 13.62 |

| 无增强区患者尾号 | 基线预测 ET 体素数 | 15% 采样预测 ET 体素数 |
|---|---:|---:|
| 268 | 0 | 0 |
| 272 | 418 | 532 |
| 281 | 8,169 | 23,756 |
| 321 | 0 | 0 |
| 330 | 240 | 126 |

作为末轮核对，第 100 轮仍误报 3/5，并整例漏检了 1/50 例（尾号 086，标注 ET 为 106 个体素）。[第 100 轮逐患者结果](../../results/brats2020/segmamba-et-absent-15pct/validation/epoch_100/per_patient.csv)

四项条件满足两项。15% 采样在本次划分和单次训练中未减少误报，阳性组平均 HD95 也超出容许增幅。按预设规则保留原基线，结束本轮采样实验。验证集仅有 5 例无增强区患者，结论限于本配置。
