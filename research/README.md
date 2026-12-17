# 逐患者配对复核

从 SegMamba 根目录执行。输入为已有 CSV，仅依赖 NumPy。输出到终端，不写回原表，不启动推理，也不沿用旧实验的自动淘汰规则。

## 复核已有 B 结果

```bash
p=科研文档/experiments/B/brats2020/2026-12-16-BraTS2020跨窗共享冻结验证
python -m research.paired "$p/sequence-paired.csv" --arms G N
python -m research.paired "$p/sequence-paired.csv" --arms G I
python -m research.paired "$p/sequence-paired.csv" --arms G P
```

| 同一运行的宽表 | 可配对的列前缀 |
|---|---|
| [sequence-paired.csv](../科研文档/experiments/B/brats2020/2026-12-16-BraTS2020跨窗共享冻结验证/sequence-paired.csv) | G 完整扫描、N 范数剪枝、I 跳过首级、P 固定池化、T 自适应分段 |
| [paired.csv](../科研文档/experiments/B/brats2020/2026-12-16-BraTS2020跨窗共享冻结验证/paired.csv) | G 逐窗、E 共享编码、D 共享解码 |
| [local-paired.csv](../科研文档/experiments/B/brats2020/2026-12-16-BraTS2020跨窗共享冻结验证/local-paired.csv) | G 逐窗、L 共享卷积并恢复两处逐窗归一化 |

`--arms` 先参照、后候选。每行一人，`case` 唯一。每组提供前缀加下划线和字段名，分区 WT、TC、ET 和 macro 各有 `_dice`（百分数）和 `_hd95_mm`，另有 `target` 和 `ET_voxels` 表示 ET 真值与预测体素数。请勿混入 0 到 1 的原始 Dice。

## 复核标准评价报告

对已有 `compare` 输出直接运行下列命令。标准表已记录逐人差值，无需指定前缀。

```bash
python -m research.paired results/brats2020/paired-val/paired_patients.csv
```

也可在两年入口的 `compare` 命令后加 `--review`。以下示例使用既有 BraTS2020 验证报告，输出目录须为新目录。

```bash
python evaluate_brats2020.py compare \
  --baseline results/brats2020/segmamba-baseline/evaluation/val \
  --candidate results/brats2020/analysis/2026-12-04-encoder5-projection-bypass/accuracy/validation \
  --output-dir results/brats2020/paired-val --review
```

## 如何解读

- 先对每人三区等权，再汇总患者差值。Dice 为百分点，正值有利。HD95 为 mm，负值有利。每行列出均值、中位数及改善、持平、变差人数。
- 逐项报告去掉哪一人会使均值变化最大，以及去掉该人后的均值。并列取表中第一人。主分析始终包含全部患者。ET 预测由空转非空可能是检出也可能是误报，仍需核对真值和重叠。
- `ET*` 是真值和两组预测均非空的病例，另列分母。分母为零时不计算指标。该子集仍可能包含零重叠病例，且会随对比方案改变。
- 历史下降人数阈值只用于描述。工具不从 HD95 推断掩膜是否为空。标准配对表未保留各区绝对值，非空零重叠及 WT、TC 共同非空分组须查逐例原表或掩膜。完整区间与效率查各实验的 `comparison.json`、`summary.json` 或独立计时表。

[综合评价协议](../科研文档/实验协议.md#分割质量与效率综合评价) · [B 研究记录](../科研文档/ideas/B/README.md) · [实现](paired.py) · [回归测试](../tests/test_paired_review.py)
