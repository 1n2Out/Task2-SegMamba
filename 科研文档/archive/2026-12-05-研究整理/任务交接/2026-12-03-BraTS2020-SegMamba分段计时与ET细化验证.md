# BraTS2020 SegMamba 分段计时与 ET 细化验证

> 状态：已归档（已完成交接）；归档日期：2026-12-05。服务器执行及结果回填已完成，原执行说明不再是待办。 [完成结果](../../../experiments/A/brats2020/2026-12-03-SegMamba分段计时与ET细化验证.md)。下文状态、命令和“下一步”保留历史语境，不构成当前任务。

- **状态** 已在 Linux 服务器完成
- **首次登记** 2026-12-03
- **最后更新** 2026-12-03
- **最后复核** 2026-12-03
- **运行标识** `2026-12-03-segmamba-profile-et-review`

## 执行结果

在 RTX 6000 Ada（GPU 3，UUID `GPU-0cdbc5b8-ee6a-856d-278b-83f4e8da875b`）上执行。工作树起始提交为 `e30594d`，推理使用 `3be1bfc` 源码快照，环境为 `hwh-segmanba`、PyTorch 2.0.1+cu118、CUDA 11.8。两份冻结权重与固定划分清单均通过指纹核对。本轮只使用验证集，BraTS2020 内部测试集此前曾用于基线失败分析。 [完整实验记录](../../../experiments/A/brats2020/2026-12-03-SegMamba分段计时与ET细化验证.md)

### A. 计时结果与结构判断

| 验证患者 | 滑窗数 | 无 hook 整卷中位数（秒） | Q25–Q75（秒） |
|---|---:|---:|---:|
| BraTS20_Training_011 | 18 | 3.652 | 3.631–3.694 |
| BraTS20_Training_026 | 18 | 3.652 | 3.613–3.670 |
| BraTS20_Training_027 | 18 | 3.749 | 3.736–3.759 |

每例每轮预热 1 次、计时 3 次。9 次无 hook 整卷计时合并中位数为 **3.688 秒**。12 个非重叠分段共累计 15.246 秒 GPU 时间，每段测量 162 次。

| 重点模块 | 参数量 | 每窗中位数（ms） | 分段 GPU 占比 |
|---|---:|---:|---:|
| `encoder5` | 24,182,784 | 0.338 | 0.36% |
| `decoder5` | 14,598,144 | 0.692 | 0.74% |
| `decoder2` | 228,096 | 22.561 | 24.00% |
| `decoder1` | 124,416 | 13.517 | 14.41% |

**优先正式验证末级解码简化，从 `decoder2` 开始。** `decoder2` 和 `decoder1` 合计占分段 GPU 时间 **38.41%**。基线总参数为 **67,416,196**。将 `hidden_size` 从 768 降至 384，模型参数量减少 **17,399,808（25.81%）**，涉及的 `encoder5` 和 `decoder5` 合计占分段 GPU 时间 **1.10%**。候选结构的 Dice、HD95 和端到端加速留待正式实验。 [完整分段结果](../../../experiments/A/brats2020/2026-12-03-SegMamba分段计时与ET细化验证.md#a-原始-segmamba-分段计时)

### B. 四组验证结果与 ET 判断

| 指标 | 原始基线 | 关闭局部头 | 原局部头 | TC 约束 |
|---|---:|---:|---:|---:|
| WT Dice / HD95（mm） | 91.00% / 4.29 | 90.40% / 4.56 | 90.91% / 4.46 | 90.40% / 4.56 |
| TC Dice / HD95（mm） | 82.15% / 7.30 | 79.06% / 8.30 | 80.19% / 8.50 | 79.06% / 8.30 |
| ET Dice / HD95（mm） | 71.58% / 26.29 | 69.64% / 26.41 | 72.30% / 26.74 | 70.36% / 26.46 |
| 三区域平均 Dice / HD95（mm） | 81.58% / 12.63 | 79.70% / 13.09 | 81.13% / 13.23 | 79.94% / 13.11 |
| 小 ET Dice / 召回（25 例） | 63.32% / 64.75% | 61.64% / 59.21% | 65.46% / 70.85% | 62.92% / 62.54% |
| 小 ET HD95（mm） | 10.76 | 10.74 | 11.48 | 10.76 |
| 阳性整例漏检 | 0/50 | 0/50 | 0/50 | 0/50 |
| 无 ET 病例误报 | 3/5 | 3/5 | 3/5 | 3/5 |
| 无 ET 病例误报体素 | 8,827 | 11,978 | 34,221 | 15,441 |

- 约束版与关头组的 WT、TC 掩膜在 55 例上逐体素一致。相对关头，小 ET Dice 提高 **1.27** 个百分点（配对 95% 区间 +0.05 至 +2.62），召回提高 **3.34** 个百分点（+2.38 至 +4.34）。相对原局部头，小 ET Dice 和召回分别降低 2.55 和 8.31 个百分点。
- 原局部头相对关头新增 121,727 个 ET 真阳性、178,512 个假阳性，移除 ET 体素为 0。约束保留落在粗 TC 内的 37,469 个新增真阳性和 55,605 个新增假阳性，撤回 **122,907 个新增误报（68.85%）**。无 ET 患者 281 的误报从原头的 32,185 体素降至 14,321，仍高于原始基线的 8,169。
- **TC 约束保留为诊断证据，暂缓专项训练。** 与原始基线相比，约束版 WT、TC、平均 Dice 分别低 0.60、3.09、1.64 个百分点，无 ET 病例误报体素多 6,614。病例 086 被原头补回的 42 个真阳性全部位于粗 TC 外，约束后该例召回回到关头的 8.49%。 [完整配对结果和病例分析](../../../experiments/A/brats2020/2026-12-03-SegMamba分段计时与ET细化验证.md#b-同权重-et-局部细化验证)

### 交付产物

分析目录为 `/home/hzh/hwh/SegMamba/results/brats2020/analysis/2026-12-03-segmamba-profile-et-review/`。`profile/` 保存三例整卷及分段计时 CSV。`et-analysis/` 保存四组摘要、逐例配对和 ET 体素变化表。新掩膜位于 `head-off/predictions/` 和 `et-analysis/tc-constrained/predictions/`，各 55 份。复跑命令见分析目录的 `README.md`。 [产物清单](../../../experiments/A/brats2020/2026-12-03-SegMamba分段计时与ET细化验证.md#产物与复现)

## 原执行说明

本轮只用冻结权重做推理、计时和评分。完成两项验证并给出建议后交回结果，新的结构训练另行安排。两项均使用 BraTS2020 固定验证划分，其中计时可用少量固定病例，ET 比较用全部 55 例。 [实验协议](../../../实验协议.md#brats2020) · [科研宗旨](../../../../README.md#本课题的科研宗旨)

## 环境与输入

- 从 Linux 工作树 `/home/hzh/hwh/SegMamba` 执行，使用 Conda 环境 `hwh-segmanba`。用 `nvidia-smi` 选一张空闲 GPU，优先用与历史记录一致的 RTX 6000 Ada。记录 GPU UUID、工作树提交、未提交改动、PyTorch 和 CUDA 版本。局部头实现和配置见 `3be1bfc`，所用工作树需包含该实现。 [运行环境与研究位置](../../../运行环境与研究位置.md#brats2020)
- 清单为 `/home/hzh/hwh/datasets/BraTS2020/split_seed42.json`，沿用 checkpoint 指定的预处理缓存。以 `load_manifest()` 返回的规范化摘要核对清单，期望值为 `947f8678605903ce2abf686cf93eddfb4a4357d9c6539ddd67f983fddd5d8ca7`。验证集有 55 例，ET 阳性 50 例，无 ET 标注 5 例。 [固定划分与核对记录](../../../experiments/B/brats2020/2026-12-02-BraTS2020小增强区漏检诊断.md#数据权重与复现检查)
- 新产物集中保存到 `results/brats2020/analysis/2026-12-03-segmamba-profile-et-review/`。下列命令从项目根目录运行，示例默认已激活环境并让选定 GPU 对当前进程可见。`evaluate` 要求输出子目录尚不存在，重跑时可以复用已核对的产物或另设子目录。 [评估入口](../../../../evaluate_brats2020.py)

| 权重 | 运行目录中的文件 | 最佳轮 | 权重 SHA-256 |
|---|---|---:|---|
| 原始 SegMamba | `results/brats2020/segmamba-baseline/best.pth` | 100 | `c169a9a70ec315ef1ad2528b53e9da6422b0e46f4409f9d44766c61ec83d047d` |
| ET 局部细化 | `results/brats2020/segmamba-et-local-refinement/best.pth` | 80 | `64261aed0da51aa2a840abca893356e519128889cbac11f68a2543592b2ac406` |

权重和已有掩膜按运行摘要核对来源及患者清单。若其中一项缺少输入，先完成另一项，并在报告中记下具体缺口。 [原始基线权重记录](../../../experiments/B/brats2020/2026-12-02-BraTS2020小增强区漏检诊断.md#数据权重与复现检查) · [局部细化权重记录](../experiments/brats2020/2026-12-03-SegMamba在BraTS2020上的ET局部细化实验.md#实验设计与溯源)

## A. 原始 SegMamba 分段计时

1. 用原始基线权重和 `make_inferer()`、`predict_volume()`，沿用 FP16 AMP、`128³` 滑窗、窗口 batch size 1、50% 重叠、高斯加权和 CPU 合并。可先用验证清单前 3 例，固定病例及顺序。先预热，再重复计时。记录各病例滑窗数、整卷计时中位数及离散程度。整卷计时覆盖内存输入至标签图，包含传输和合并，评分与读盘单独处理。 [基线计时口径](../../../experiments/baseline/brats2020/2026-11-26-SegMamba在BraTS2020上的基线分割实验.md#参数量与计算成本)
2. 另做一轮分段记录。在 `vit`、`encoder1` 至 `encoder5`、`decoder5` 至 `decoder1` 及 `out` 上用 hook 和 CUDA events 计每窗耗时，在每次测量结束后同步并读取事件，避免每层同步。每段记录参数量、输出空间尺寸、调用次数、每窗中位数和累计 GPU 时间。若拆 `vit` 的子阶段，单列子阶段，计算总时间时只计一层。整卷延迟取无 hook 的测量，GPU 分段比例以各非重叠段累计时间为分母。 [模型实现](../../../../model_segmamba/segmamba.py)
3. 核对总参数 **67,416,196**。重点比较 `encoder5`、`decoder5` 与原分辨率的 `decoder2`、`decoder1`。按当前结构计算，`encoder5` 约有 **2,418 万**卷积权重。把 `hidden_size` 从 768 降到 384 时，连同 `decoder5` 的上采样层估算节省约 **1,740 万**参数。依据实测耗时占比，建议优先验证深层瓶颈压缩或末级解码简化中的一项，并说明减参和加速分别由什么证据支持。候选结构的 Dice、HD95 和加速幅度留待后续实验。 [基线参数与效率](../../../experiments/baseline/brats2020/2026-11-26-SegMamba在BraTS2020上的基线分割实验.md#参数量与计算成本)

## B. 复用同一权重比较 ET 局部细化

### 取得四组验证预测

| 组别 | 预测来源 | 用途 |
|---|---|---|
| 原始基线 | 第 100 轮 `best.pth`。优先复用 `results/brats2020/analysis/2026-12-02-small-et-val/baseline/predictions/` | 判断相对现有科研基线的得失 |
| 关闭局部头 | 第 80 轮局部细化 `best.pth`。加载完整权重，局部头直接返回粗分数 | 与原局部头同权重对照，观察局部头在推理时的作用 |
| 原局部头 | 同一第 80 轮权重，默认前向。优先复用 `results/brats2020/segmamba-et-local-refinement/evaluation/val/predictions/` | 复现已有局部细化结果 |
| TC 约束细化 | 用关闭局部头和原局部头的整卷预测离线生成 | 检查只交换 TC 内部标签能否保留 ET 收益 |

已有掩膜的权重指纹和 55 个患者 ID 核对通过后可直接复用。先设置 `audit_dir`。若要补基线或原局部头掩膜，执行对应的 `evaluate` 命令。一次关闭局部头的全量推理加离线评分即可完成主要对照。

```bash
audit_dir=results/brats2020/analysis/2026-12-03-segmamba-profile-et-review

python evaluate_brats2020.py evaluate --split val --save-predictions \
  --run-dir results/brats2020/segmamba-baseline \
  --output-dir "$audit_dir/baseline"

python evaluate_brats2020.py evaluate --split val --save-predictions \
  --run-dir results/brats2020/segmamba-et-local-refinement \
  --output-dir "$audit_dir/head-on"
```

关闭局部头时复用评估入口的 `model_factory`。下面的写法保留局部头模块及参数名称，供原入口严格加载同一 `state_dict`，只在当前评估进程中替换该头的 `forward`。

```bash
python - "$audit_dir/head-off" <<'PY'
import sys

from evaluate_brats2020 import main
from train_brats2020 import build_segmamba_model


def keep_coarse_logits(_decoder_features, _t1ce, logits):
    return logits


def build_coarse_model(config):
    model = build_segmamba_model(config)
    if model.et_refinement is None:
        raise RuntimeError("Expected an ET refinement checkpoint")
    model.et_refinement.forward = keep_coarse_logits
    return model


main(
    ["evaluate", "--split", "val", "--save-predictions",
     "--run-dir", "results/brats2020/segmamba-et-local-refinement",
     "--output-dir", sys.argv[1]],
    model_factory=build_coarse_model,
)
PY
```

### 构造约束预测并比较

1. 对同一患者核对粗预测、原局部头预测和原始标注的大小、体素间距和仿射。三者均使用原始 BraTS 标签 `{0, 1, 2, 4}`。粗预测取关闭局部头组，原局部头预测取默认前向组。以粗预测为底图，对同时满足「粗预测为 `1` 或 `4`」和「原局部头预测为 `1` 或 `4`」的体素采用原局部头标签，其余体素取粗预测标签。处理位置在滑窗融合及 `argmax` 之后，属于整卷掩膜级验证。逐例断言约束版与粗预测的 WT、TC 掩膜逐体素相同。 [局部头与评估代码所在提交和实验设置](../experiments/brats2020/2026-12-03-SegMamba在BraTS2020上的ET局部细化实验.md#实验设计与溯源)
2. 固定原漏检诊断附件 `patients.csv` 中 `et_group=small` 的 25 个 ID。复用 `../common/brats2020` 的 `evaluate_regions`、`summarize` 和 `summarize_et` 计算正式指标，沿用单侧空掩膜规则。报告 55 例整体的 WT、TC、ET 及三区域平均 Dice 和 HD95、50 例阳性整例漏检、5 例无 ET 误报病例数及体素数，并对小 ET 组额外报告 ET Dice、召回和 HD95。原始基线的验证参考为平均 Dice **81.58%**，小 ET Dice **63.32%**、召回 **64.75%**，误报 **3/5**、整例漏检 **0/50**。 [固定小 ET 组](../../../experiments/brats2020/2026-12-02-BraTS2020小增强区漏检诊断/patients.csv) · [原始验证结果](../experiments/brats2020/2026-12-03-SegMamba在BraTS2020上的ET局部细化实验.md#验证集与固定小-et-组)
3. 以关闭局部头组为配对参照，统计原局部头新增 ET 中补回的真阳性和新增假阳性，分别按是否落在粗预测 TC 内计数。也统计被移除的 ET 中新增漏检和消除的假阳性。对照约束版保留或消除的体素数，追查 WT、TC Dice 差异集中在哪些患者。报告约束版相对关闭局部头、原局部头和原始基线的差值。可沿用患者级配对 bootstrap 计算 95% 区间，固定 seed 42、10,000 次重采样。 [原局部头的逐例分析口径](../experiments/brats2020/2026-12-03-SegMamba在BraTS2020上的ET局部细化实验.md#评价口径)
4. 判断是否值得安排后续实验时，确认约束版相对关闭局部头能同时改善小 ET Dice 和召回，并减少原局部头造成的新增误报。结合原始基线检查整体 WT、TC、平均 Dice、阳性整例漏检和无 ET 误报是否守住。若收益集中在少数病例或部分保持条件未达到，报告对应病例及代价，将本轮结果保留为诊断证据。

## 交付

- 在 `科研文档/experiments/brats2020/2026-12-03-SegMamba分段计时与ET细化验证.md` 汇总两项结果，写明工作树、GPU、软件环境、权重指纹、固定划分、指标分母、实际产物路径和下一步判断。标明 BraTS2020 的内部测试曾用于基线失败分析，本轮只使用验证集。
- 服务器分析目录保留可复跑的脚本、分段与整卷计时 CSV、四组验证摘要和逐例对照 CSV、ET 体素变化表及新导出的掩膜。已有掩膜保留原路径并在报告中引用。
- 给出两个决定所需的证据。结构部分说明哪一处值得用一次正式训练验证，或者当前计时不足以支持二选一。ET 部分说明约束是否保住小 ET 收益、减少误报，以及是否值得后续投入。先记录实际结果，再更新实验索引与交接状态。 [科研文档规范](../../../文档规范.md)
