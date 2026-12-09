# BraTS2020 ET 探索归档

归档日期：2026-12-07

病灶均衡与困难区域联合监督、核心内 T1ce 校正、固定 2 mm 分数差加距离校正均已结束筛选。2 mm 校正的五折留出小 ET Dice 相对原版 −0.153 个百分点、相对仅用分数差 +0.035 个百分点，两项均未达继续投入门槛。保留原始 SegMamba，完整训练使用 0/4 是指 12 月 7 日登记的这轮探索。[探索实验索引](../../实验索引.md#第二项创新候选) · [2 mm 去留判断](../../experiments/B/brats2020/2026-12-07-BraTS2020-2mm候选可分性诊断.md#去留判断)

## 已完成的服务器交接

- [病灶均衡与困难区域监督](任务交接/2026-12-05-BraTS2020-病灶均衡与困难区域监督服务器交接.md#服务器回填)
- [局部纠错可达性诊断](任务交接/2026-12-07-BraTS2020局部纠错可达性诊断服务器交接.md#服务器回填)

## 源码与结果

以下独立脚本及配套测试按原字节归档。正式训练及评估由仓库根目录的 BraTS2020/2021 入口提供。公开原版示例与旧 checkpoint 所需模型和配置仍可使用。

| 用途 | 归档文件 | 运行产物与口径 |
|---|---|---|
| 早期逐滑窗候选与增强审计 | [audit_et_candidates.py](scripts/audit_et_candidates.py) · [audit_et_augmentation.py](scripts/audit_et_augmentation.py) | [候选区检查](../2026-12-05-研究整理/experiments/brats2020/2026-12-02-SegMamba局部细化候选区检查.md) |
| 冻结核心内 T1ce 校正 | [export_core_et.py](scripts/export_core_et.py) · [fit_core_et.py](scripts/fit_core_et.py) · [evaluate_core_et.py](scripts/evaluate_core_et.py) · [回归测试](scripts/tests/test_core_et.py) | [核心内校正记录](../../experiments/B/brats2020/2026-12-06-SegMamba核心内T1ce增强区校正方案.md) |
| 2 mm 可达性与错误归因 | [audit_et_reachability.py](scripts/audit_et_reachability.py) · [回归测试](scripts/tests/test_et_reachability.py) | [第一阶段记录](../../experiments/B/brats2020/2026-12-07-BraTS2020局部纠错可达性诊断与一周计划.md) |
| 2 mm 冻结阈值与五折筛选 | [export_et_candidate_scores.py](scripts/export_et_candidate_scores.py) · [audit_et_separability.py](scripts/audit_et_separability.py) | [第二阶段记录](../../experiments/B/brats2020/2026-12-07-BraTS2020-2mm候选可分性诊断.md) |

服务器结果目录为 `/home/hzh/hwh/SegMamba/results/brats2020/analysis/`。核对结果时可直接读取 `2026-12-07-et-reachability/summary.json` 和 `2026-12-07-et-separability/summary.json`，以及相应的逐患者表。第二阶段的分数和登记快照位于同级 `2026-12-07-et-separability-scores/`。

## 恢复运行目录

这些脚本按原先的相对路径寻找公共包和资源。需要复现时，从仓库根目录把历史代码和归档脚本放入临时副本，再传入原产物的绝对路径。以下命令恢复两阶段诊断所用的代码和测试。

```bash
repo="$PWD"
archive="$repo/科研文档/archive/2026-12-07-ET探索/scripts"
repro="$(mktemp -d)"
mkdir "$repro/SegMamba"
git archive 45218d9 | tar -x -C "$repro/SegMamba"
cp "$archive"/*.py "$repro/SegMamba/"
cp "$archive"/tests/*.py "$repro/SegMamba/tests/"
ln -s "$repo/../common" "$repro/common"
cd "$repro/SegMamba"
conda activate hwh-segmanba
python -m pytest tests/test_et_reachability.py tests/test_core_et.py -q
```

复核第二阶段可直接使用原分数运行 CPU 五折，输出单独写入临时副本。

```bash
analysis="$repo/results/brats2020/analysis"
python audit_et_separability.py \
  --stage1 "$analysis/2026-12-07-et-reachability" \
  --scores "$analysis/2026-12-07-et-separability-scores" \
  --output-dir "$repro/et-separability-replay"
```
