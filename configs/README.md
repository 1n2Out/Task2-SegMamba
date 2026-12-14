# SegMamba 统一配置

更新日期 2026-12-14

`segmamba.json` 是可编辑的统一配置入口，BraTS2020 和 BraTS2021 都可使用。数据集由训练或评估脚本选择，配置文件仅描述实验模块以及可选的 `loss`、`refinement`。必须通过 `--config` 显式传入文件；不传时，新训练使用原始基线，评估恢复 checkpoint 中记录的设置。

统一 JSON 默认使用原始 SegMamba。已结项的 B 损失和模块说明集中在[第一阶段历史配置](../科研文档/archive/B第一阶段/configs/README.md)，包括分界监督与 P42 原配置快照。

## B2 空间自适应双组方向门控

`modules.direction_gate` 默认为 false。首轮只开启该项，A 和 B1 关闭，不附加 loss 或 refinement。遵循原版 128³ 输入与 v3 快速路径，八个 Mamba 层各增加一个逐位置标量门控。项目内的[门控代码](../model_segmamba/direction_gate.py)复用服务器已安装的配套 Mamba 和 CUDA 算子。

优先按[服务器任务单](../科研文档/任务单/2026-12-14-BraTS2021空间自适应双组方向门控.md)执行。零门控预检通过后，用 `results/brats2021/direction-gate.json` 快照启动。正式目录为 `results/brats2021/segmamba-direction-gate`，冒烟目录为 `results/brats2021/smoke-direction-gate`。正式评估和恢复须保留原训练开关，并严格加载全部门控参数。

## B1 层间互补扫描（已结项）

首轮只把 `modules.complementary_scan` 设为 true，其他开关全部为 false，不加 loss 或 refinement。默认 false，旧配置和旧权重缺省时沿用原顺序。每个阶段的第二层执行空间重排，要求 128³ 输入对应各级 D 分别为 64、32、16、8。禁用扫描开关不影响原版及 A。

从头训练用 `python -u train_brats2021.py --config configs/segmamba.json`，前提是已按上文设置。正式目录为 `results/brats2021/segmamba-complementary-scan`，冒烟目录为 `results/brats2021/smoke-complementary-scan`。也可按[任务单](../科研文档/archive/已完成任务交接/2026-12-12-BraTS2021层间互补扫描.md)生成单次运行快照，避免修改默认文件。

扫描开关没有对应的参数键。续跑与评估从原配置恢复，禁止在评估时切换。后续若做 A+B，先同时开启轻量解码和互补扫描训练父模型；深层旁路只在评估时开启。

## 一份文件，四种组合

文件顶部的 `_comments` 保存各开关的中文说明，格式为名称到说明字符串的映射。该字段可修改或删除，解析后不会进入有效实验配置，也不参与父模型配置匹配。实际开关仍修改 `modules` 中的布尔值。文件保持标准 JSON，不支持 `//`、`#` 或 `/* ... */` 注释。

| 组合 | lightweight_decoder2 | encoder5_projection_bypass | 权重来源 |
|---|---|---|---|
| 原始基线 | false | false | 原始基线训练 |
| 仅轻量解码器 | true | false | 轻量模型训练 |
| 仅深层旁路 | false | true | 原始基线权重，零更新转换 |
| 联合模型 | true | true | 轻量模型权重，零更新转换 |

`configs/` 仅保留 `segmamba.json` 和本说明。每次运行前修改同一份 JSON 的开关，不再为组合维护额外文件。上表四组实验的其余模块均保持默认值。省略字段表示 false，不表示继承父权重中该字段的值。新增旁路字段缺省时为 false，旧 checkpoint 无需转换。

旧说明曾记载四份配置已移至 [历史配置归档（缺件说明）](../科研文档/archive/README.md#历史配置缺件)，但当前工作树未找到该归档目录，原文件内容尚待从运行快照或历史版本核对；三个重复组合示例已移除。实际运行设置以各自的 `run.json` 和 checkpoint 为准，后续修改统一文件不会改变已完成实验的记录。

## 训练父模型

命令示例在 Linux 服务器的项目根目录和训练环境中运行。

训练原始基线时全部关闭；训练轻量父模型时仅将 `lightweight_decoder2` 设为 true。设置完成后，两者使用同一条命令：

```bash
python -u train_brats2020.py --config configs/segmamba.json
```

这两种设置分别默认写入 `results/brats2020/segmamba-baseline` 和 `results/brats2020/segmamba-lightweight-decoder2`。已有正式实验可直接用于下面的评估，不必重新训练。重新训练应通过 `--run-dir` 使用新目录；续跑用原目录加 `--resume`，不得中途更改结构开关。

旁路为 true 时训练入口会报错，提示先训练旁路关闭的父模型。此约束也作用于续跑和后台训练。将旁路结构从头训练属于另一个研究实验，当前入口不自动开展。

## 四组验证

下面两份父权重各评估两次。每次执行前先按注释修改并保存统一文件，不要在同一配置状态下连续执行四条命令。`--run-dir` 始终指向提供 `best.pth` 的父模型运行目录。

```bash
# 先设置 lightweight_decoder2=false, encoder5_projection_bypass=false
python evaluate_brats2020.py evaluate --run-dir results/brats2020/segmamba-baseline --config configs/segmamba.json
# 改为 lightweight_decoder2=true, encoder5_projection_bypass=false
python evaluate_brats2020.py evaluate --run-dir results/brats2020/segmamba-lightweight-decoder2 --config configs/segmamba.json
# 改为 lightweight_decoder2=false, encoder5_projection_bypass=true
python evaluate_brats2020.py evaluate --run-dir results/brats2020/segmamba-baseline --config configs/segmamba.json
# 改为 lightweight_decoder2=true, encoder5_projection_bypass=true
python evaluate_brats2020.py evaluate --run-dir results/brats2020/segmamba-lightweight-decoder2 --config configs/segmamba.json
```

默认使用验证集。普通评估保存在父目录的 `evaluation/val`，旁路评估在 `evaluation/encoder5-projection-bypass/val`。已有结果不会覆盖；复跑可指定 `--output-dir`。`--limit 1` 可用于验证流程检查，但不能代替完整验证。内部测试仍要求 `--split test --confirm-test`、完整队列和已完成的正式父模型训练。

BraTS2021 使用同一份 `segmamba.json`，将命令中的脚本和运行目录分别换成 `evaluate_brats2021.py`、`results/brats2021/...`；训练使用 `train_brats2021.py`。配置没有硬编码数据集路径。

## 后续组合消融

例如组合“轻量解码器 + 浅层融合 + 深层旁路”：先将前两个开关设为 true、旁路设为 false，从头训练对应父模型；再使用相同配置，只把旁路改为 true，评估该父模型。各组合使用自己的运行目录。保留父模型的普通评估作为同权重对照。

评估入口允许改变的只有 `encoder5_projection_bypass`。其他模块、`loss` 和 `refinement` 必须匹配父 checkpoint，否则明确报错。不能用轻量模型权重评估原始解码器，也不能用原始基线代替尚未训练的组合父模型。

关闭旁路时，使用原父模型 checkpoint 并省略评估 `--config`，或传入旁路为 false 且其他设置匹配的配置。转换只改变本次内存中的模型，父 `best.pth` 不变，也不保存一个可用于续训的旁路 checkpoint。

## 结果溯源

`summary.json` 中保留父权重路径、epoch、SHA-256、父训练信息，并新增有效配置、实际开关、本次评估更新次数和旁路转换记录。旁路先严格加载完整父模型，再只删除深层主路，核对保留状态逐值一致。缺失或形状不匹配的父权重会报错，即使该权重属于随后要删除的卷积。

`training.optimizer_updates` 是父模型历史训练更新数；`evaluation_optimizer_updates` 以及旁路 `surgery.optimizer_updates` 均为 0。冻结旁路的 `trainable_parameters` 为 0，实际模型大小看 `parameters`。当前实现不会用新 JSON 修改已保存的 checkpoint 配置。

## 回归测试

在项目环境运行 `python -m pytest -q`，覆盖统一配置、父权重加载、冻结旁路和历史模块兼容性。数据与 CUDA 前向使用真实患者和父权重的证据见[实验索引](../科研文档/实验索引.md)。
