# SegMamba 统一配置

更新：2026-12-05

`segmamba.json` 是可编辑的统一配置入口，BraTS2020 和 BraTS2021 都可使用。数据集由训练或评估脚本选择，配置文件仅描述实验模块以及可选的 `loss`、`refinement`。必须通过 `--config` 显式传入文件；不传时，新训练使用原始基线，评估恢复 checkpoint 中记录的设置。

## 一份文件，四种组合

文件顶部的 `_comments` 保存各开关的中文说明，格式为名称到说明字符串的映射。该字段可修改或删除，解析后不会进入有效实验配置，也不参与父模型配置匹配。实际开关仍修改 `modules` 中的布尔值。文件保持标准 JSON，不支持 `//`、`#` 或 `/* ... */` 注释。

| 组合 | lightweight_decoder2 | encoder5_projection_bypass | 权重来源 |
|---|---|---|---|
| 原始基线 | false | false | 原始基线训练 |
| 仅轻量解码器 | true | false | 轻量模型训练 |
| 仅深层旁路 | false | true | 原始基线权重，零更新转换 |
| 联合模型 | true | true | 轻量模型权重，零更新转换 |

`configs/` 仅保留 `segmamba.json` 和本说明。每次运行前修改同一份 JSON 的开关，不再为组合维护额外文件。初始六个模块均为 false；上表四组实验中其他模块均保持 false。省略字段表示 false，不表示继承父权重中该字段的值。新增旁路字段缺省时为 false，旧 checkpoint 无需转换。

旧说明曾记载四份配置已移至 [历史配置归档（缺件说明）](../科研文档/archive/README.md#历史配置缺件)，但当前工作树未找到该归档目录，原文件内容尚待从运行快照或历史版本核对；三个重复组合示例已移除。实际运行设置以各自的 `run.json` 和 checkpoint 为准，后续修改统一文件不会改变已完成实验的记录。

## 训练父模型

在 Linux 服务器项目根目录、现有训练环境中运行。以下为命令示例，本次改造未启动训练。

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

## 其他模块和可选参数

浅层融合与区域监督分别由 `shallow_modality_fusion` 和 `region_dice` 控制。ET 局部细化使用 `et_local_refinement=true`、`et_dense_refinement=false`；全位置对照反过来设置，两者不能同时开启。局部细化默认使用 `radius=2`、`margin=0.15`，需要修改时在同一 JSON 的顶层添加 `"refinement": {"radius": 2, "margin": 0.15}`。关闭局部细化或改用全位置对照时，删除顶层 `refinement` 字段。

缺失区域损失仍使用可选的顶层 `loss` 字段。例如 BraTS2020 历史设置为 `"loss": {"absent_region": {"labels": [4], "channels": [3], "weight": 1.0, "topk_fraction": 0.0001}}`。删除整个 `loss` 字段即关闭该辅助损失；这项配置不属于六个模块布尔开关。添加字段时需在前一字段后补逗号，保持合法 JSON。参数调整后，训练、评估仍传入同一份 `configs/segmamba.json`。

## 病灶均衡与困难区域联合监督（2026-12-05 新增）

这是待验证的第二项设计，仅修改训练损失，不增加推理参数。默认 `segmamba.json` 不含 `loss`，仍为原始基线。在同一文件中、`modules` 后添加顶层 `"loss": {"lesion_hard": {}}` 即可启用首轮默认值。六个模块保持 false，首轮不同时启用旧辅助损失。解析器会将下列全部默认参数写入有效配置、`run.json` 和 checkpoint；空对象不是未记录超参数。

```json
"loss": {
  "lesion_hard": {
    "weight": 0.1,
    "lesion_weight": 1.0,
    "hard_weight": 1.0,
    "component_smoothing": 32.0,
    "gamma": 2.0,
    "negative_fraction": 0.001,
    "boundary_radius": 2
  }
}
```

上面是需要合并到统一 JSON 的字段片段。`weight` 控制辅助总权重；`lesion_weight` / `hard_weight` 分别控制病灶和困难区域项。将 `hard_weight` 设为 0 得到仅病灶监督，将 `lesion_weight` 设为 0 得到仅困难区域监督，两者不能同时为 0。彻底关闭请删除 `loss.lesion_hard`；若没有其他损失，删除整个 `loss`。参数校验拒绝未知字段、非有限值和非法范围。

同一配置适用于两个年份。训练、冒烟、评估示例（仅提供命令，尚未执行服务器训练）：

```bash
python -u train_brats2020.py --config configs/segmamba.json --smoke
python -u train_brats2020.py --config configs/segmamba.json
python evaluate_brats2020.py evaluate --run-dir results/brats2020/segmamba-lesion-hard
```

默认正式目录为 `results/brats2020/segmamba-lesion-hard`，冒烟目录为 `smoke-lesion-hard`；单项消融分别增加 `-lesion-only` / `-hard-only` 后缀。改变数值参数或种子的新运行必须指定新的 `--run-dir`，已有运行拒绝覆盖。续跑指定原目录并加 `--resume`，可省略 `--config` 以恢复快照；指定新参数会被拒绝。后台执行传递规范化后的配置，后续编辑统一 JSON 不会改变已启动的实验。

训练时在 CPU 数据工作进程中，依据增强及标签映射后的 patch 构建 26 邻域 ET 连通域和真值边界带；困难负样本再由当前模型概率选择。损失以 FP32 计算，记录逐轮 `loss_components`：基础 CE、未加权病灶项、正/负 Focal 项、困难区域项、已加权辅助项、每 patch 的 ET 体素数、选中负体素数和连通域数。这里的连通域尺寸是增强后 patch 内尺寸，不是原始整卷病灶体积。公式、局限与筛选规则见[首轮实验记录](../科研文档/experiments/brats2020/2026-12-05-SegMamba病灶均衡与困难区域联合监督.md)。

评估不计算这些辅助损失。显式传入评估配置时，损失设置仍必须与父 checkpoint 一致，以保证运行溯源。后续若组合轻量解码器，需重新训练对应父模型；深层旁路仍只能在训练后的冻结评估中启用。

## 后续组合消融

例如组合“轻量解码器 + 浅层融合 + 深层旁路”：先将前两个开关设为 true、旁路设为 false，从头训练对应父模型；再使用相同配置，只把旁路改为 true，评估该父模型。各组合使用自己的运行目录。保留父模型的普通评估作为同权重对照。

评估入口允许改变的只有 `encoder5_projection_bypass`。其他模块、`loss` 和 `refinement` 必须匹配父 checkpoint，否则明确报错。不能用轻量模型权重评估原始解码器，也不能用原始基线代替尚未训练的组合父模型。

关闭旁路时，使用原父模型 checkpoint 并省略评估 `--config`，或传入旁路为 false 且其他设置匹配的配置。转换只改变本次内存中的模型，父 `best.pth` 不变，也不保存一个可用于续训的旁路 checkpoint。

## 结果溯源

`summary.json` 中保留父权重路径、epoch、SHA-256、父训练信息，并新增有效配置、实际开关、本次评估更新次数和旁路转换记录。旁路先严格加载完整父模型，再只删除深层主路，核对保留状态逐值一致。缺失或形状不匹配的父权重会报错，即使该权重属于随后要删除的卷积。

`training.optimizer_updates` 是父模型历史训练更新数；`evaluation_optimizer_updates` 以及旁路 `surgery.optimizer_updates` 均为 0。冻结旁路的 `trainable_parameters` 为 0，实际模型大小看 `parameters`。当前实现不会用新 JSON 修改已保存的 checkpoint 配置。

## 本次实现验证

2026-12-05 新监督开发后，在完整 Conda 环境运行 `conda run -n segmamba-dev python -m pytest tests -q --disable-warnings`：54 项通过，另有 9 项 subtests 通过。新增 42 项检查覆盖独立损失数值、梯度方向、26 邻域与平滑权重、空/满 ET、单项消融、FP16 输入下的 FP32 计算、基线值及梯度精确一致、合成模型更新和 checkpoint，以及实际训练入口的批次附加字段、配置恢复、运行命名和后台配置传递。涉及训练入口的测试替换仓外数据 I/O；本地仅有 CPU，未执行 CUDA AMP 或真实 BraTS 冒烟。

直接调用环境内 `python.exe` 跑完整套件时，曾在 MONAI 导入的 SciPy/skimage 依赖处发生进程中止；使用上述 `conda run` 完整环境后通过，未修改第三方库或放宽测试断言。

本地 `segmamba-dev` 环境中，`python -m pytest tests/test_scale_lightweight.py tests/test_et_refinement.py -q` 通过 12 项测试。覆盖配置校验、旧配置缺省行为、组合配置匹配、严格父权重加载、旁路投影数值一致、保留权重一致、关闭后恢复父模型，以及原有 ET 细化回归。

四组合结构检查使用真实卷积模块，Mamba 部分因本机没有 CUDA 扩展而使用 Identity 测试替身；各组合输出形状及有限值通过，旁路删除参数量为 23,887,872。此检查不代表完整 Mamba 推理或真实患者结果复现。服务器上的 CUDA 前向、正式权重和数据集复核尚未运行，本次未启动训练或重新评价内部测试集。
