# pytorch-3dunet 在 BraTS2020 上的对照实验

- **研究归属** [共同基线与模型对照](../../../实验索引.md#baseline)
- **实验类型** 模型对照
- **关联基线或父实验** [SegMamba在BraTS2020上的基线分割实验](2026-11-26-SegMamba在BraTS2020上的基线分割实验.md)
- **结果判定** 对照已完成。

状态：已完成

最后更新：2026-11-29

最后复核：2026-11-29

运行标识：`unet3d`

## 模型与训练条件

以 `segmamba-baseline` 为参照，从头训练 pytorch-3dunet 的标准 `UNet3D`。模型用四级通道 [32, 64, 128, 256]、GroupNorm 和四类原始 logits。仓库版本为 `1f49c4d3`，使用该工作树已有的 BraTS2020 实验入口。[3D U-Net 实验入口](../../../../../pytorch-3dunet/experiments/brats2020/run.py) · [SegMamba 基线](2026-11-26-SegMamba在BraTS2020上的基线分割实验.md)

- 沿用 seed 42 固定划分（259 例训练、55 例验证、55 例内部测试）、四模态归一化缓存、患者等概率抽样、33% 前景 patch 采样和基线数据增强。启动前在两个独立环境按相同的绝对步索引 0、1、2、10、100、19000 取样，对应输入和标签的字节摘要全部一致。
- 使用 128³ patch、batch size 1、FP16 AMP、四类交叉熵和 Nesterov SGD。初始学习率 0.01、动量 0.99、权重衰减 0.00003、多项式指数 0.9、梯度裁剪 12。每轮 250 步，预算 100 轮，4 个数据进程，4 个 CPU 计算线程。
- 第 1 轮及每 10 轮以 128³ 滑窗、50% 重叠、高斯加权在 55 例验证患者上评价。按 WT、TC、ET 平均 Dice 保存最佳权重。沿用基线早停规则（patience 5 次验证，min_delta 0.0001）。
- GPU 型号同为 RTX 6000 Ada。本次环境 `hwh-3dunet` 使用 PyTorch 2.4.1+cu124、CUDA 12.4；SegMamba 基线为 PyTorch 2.0.1+cu118、CUDA 11.8。

## 启动与复核

Linux 工作目录为 `/home/hzh/hwh/pytorch-3dunet`。使用物理 GPU 2（UUID `GPU-feb6d3a8-332d-85f3-e204-46e40dea1ffd`），后台 PID 为 `2218870`。正式入口参数为 `experiments/brats2020/run.py train --full --workers 4 --cpu-threads 4`。[训练日志](../../../../../pytorch-3dunet/results/brats2020/unet3d/train.log) · [运行配置](../../../../../pytorch-3dunet/results/brats2020/unet3d/run.json)

训练完成 100 轮，共 25,000 步，FP16 AMP 下实际执行 24,991 次优化器更新，未触发早停。单卡训练共 5.11 GPU·小时，含验证和保存权重。第 90 轮验证集三区域平均 Dice 最高（76.95%），第 100 轮为 76.82%。内部测试使用第 90 轮的冻结权重。本次使用 RTX 6000 Ada（GPU 5）测试，测试队列已用于先前的基线失败分析。[最佳轮验证报告](../../../../../pytorch-3dunet/results/brats2020/unet3d/validation/epoch_090/summary.json)

## 内部测试结果

2026-11-29 完成全部 55 例测试。两份逐患者报告的患者 ID、ET 标注体素数和评分规则均一致。下表差值为 3D U-Net 减 SegMamba。95% 区间按患者配对、有放回重抽样 10,000 次（seed 42），反映固定权重下的患者抽样不确定性。[测试报告](../../../../../pytorch-3dunet/results/brats2020/unet3d/evaluation/test/summary.json) · [配对统计](../../../../../pytorch-3dunet/results/brats2020/unet3d/comparison/test/comparison.json)

| 区域 | 3D U-Net Dice | SegMamba Dice | 配对差值［95% 区间］（百分点） | 3D U-Net HD95（mm） | SegMamba HD95（mm） | 配对差值［95% 区间］（mm） |
|---|---:|---:|---:|---:|---:|---:|
| WT | 86.29% | 89.86% | -3.57 ［-5.14, -2.20］ | 16.51 | 6.00 | +10.51 ［+4.97, +17.02］ |
| TC | 75.49% | 82.08% | -6.59 ［-8.64, -4.61］ | 12.28 | 6.53 | +5.75 ［+1.07, +11.57］ |
| ET | 69.73% | 74.38% | -4.64 ［-8.18, +0.31］ | 31.57 | 32.00 | -0.43 ［-17.40, +10.74］ |
| 三区域宏平均 | 77.17% | 82.10% | -4.94 ［-6.41, -3.27］ | 20.12 | 14.84 | +5.28 ［-1.67, +11.73］ |

三区域平均 Dice 低 4.94 个百分点，分区中肿瘤核心（TC）差距最大。平均 HD95 高 5.28 mm，配对区间跨零。

## ET 亚组

4 例无增强区患者中，3D U-Net 正确判空 1 例（尾号 304），误报 3/4，SegMamba 误报 4/4。51 例有增强区患者中，两者整例漏检均为 0/51。该组 3D U-Net 的 ET 平均 Dice 为 73.24%，HD95 为 12.10 mm，SegMamba 分别为 80.21% 和 5.24 mm。少一次单侧空掩膜罚分，使全组 ET 平均 HD95 接近，尽管阳性组的边界差距仍然可见。判空比较的阴性组仅 4 例。[逐患者配对结果](../../../../../pytorch-3dunet/results/brats2020/unet3d/comparison/test/paired_patients.csv)
