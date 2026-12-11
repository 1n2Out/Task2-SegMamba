# B 第一阶段历史配置

本页保存已结项方案的复现说明。正式结果以各运行的 run.json 和 checkpoint 为准。下文命令从仓库根目录执行。

[分界监督快照](boundary-interface-seed42.json) · [P42 快照](confusion-pair-seed42.json)

## WT 外边界与 TC 内边界监督

外界面取增强后真值中肿瘤与背景的共面相邻体素，内界面取水肿与核心的共面相邻体素。将两个界面各扩展到欧氏距离 2 个体素，内界面的监督限于真值 WT 内。复用四类 logits 计算二元交叉熵，外界面区分背景与肿瘤，内界面在肿瘤内区分水肿与核心。总损失为四类 CE 加 0.05 倍的界面辅助损失。2 个体素指增强后网格中的距离，验证仍以原始图像几何计算 2 mm Surface Dice。

`per_interface` 分别求两个界面的均值，并在存在的界面上等权平均。`pooled` 将两个界面的所有监督项合并求均值。两个配置使用相同的界面带、分类目标和权重。若一个体素同时位于两个界面带内，它参与两种分类目标。逐轮记录 `boundary_interface/wt_outer`、`tc_inner`、两类有效体素数及加权辅助损失。辅助项直接使用分割输出，评估只加载分割模型。

复现该候选的短程检查和正式训练命令如下。已有正式结果位于 `results/brats2020/segmamba-boundary-interface-seed42`，重新运行使用新的 `--run-dir`。

```bash
python -u train_brats2020.py --config "科研文档/archive/B第一阶段/configs/boundary-interface-seed42.json" --seed 42 --smoke --run-dir results/brats2020/replay-boundary-smoke
python -u train_brats2020.py --config "科研文档/archive/B第一阶段/configs/boundary-interface-seed42.json" --seed 42 --background --run-dir results/brats2020/replay-boundary
```

续跑时使用 `--resume --run-dir` 指向实际运行目录。`pooled` 对照保留在配置接口中。正式候选未达到初筛线，本轮在分别归一化候选处结项。

```bash
python evaluate_brats2020.py evaluate --run-dir results/brats2020/segmamba-boundary-interface-seed42 --split val --surface-dice --save-predictions
```

`--surface-dice` 将 WT 和 TC 的 2 mm Surface Dice 写入逐例表及汇总，按表面体素等权，双空病例排除，单侧为空记 0。验证选模仍使用三区域宏 Dice。

## 历史混淆类别对均衡对比学习

P42 已结束筛选。复现使用 [P42 快照](confusion-pair-seed42.json)。训练按需返回 decoder1 特征，投影头 48→64→32，共 5,216 个训练参数，单独保存在 checkpoint 的 `contrast_head` 中。续跑恢复投影头，评估加载 checkpoint 的 `model`。

    "loss": {
      "confusion_contrast": {
        "sampling": "pair_balanced",
        "samples_per_class": 128,
        "hidden_channels": 64,
        "projection_channels": 32,
        "temperature": 0.1,
        "weight": 0.01,
        "warmup_epochs": 10,
        "ramp_epochs": 10,
        "gradient_interval": 250
      }
    }

首轮保持上述参数。sampling=hard 为后续普通困难采样对照，除此之外保持相同。每类至多 128 个体素，错分/判对目标各半，数量不足时在该类内部补齐，不重复抽样。pair_balanced 在错分池内按误预测类别分配名额。首版与 region_dice、其他辅助损失互斥。

正式训练前 10 轮只使用 CE；第 11–20 轮将辅助权重从 0.001 增至 0.01，后续保持 0.01。gradient_interval=250 表示每 250 个绝对训练步采样一次共享特征梯度诊断；0 关闭诊断。它只影响诊断开销，不改变损失。

Linux 服务器上先运行独立的两轮短程检查：

    python -u train_brats2020.py --config "科研文档/archive/B第一阶段/configs/confusion-pair-seed42.json" --smoke --seed 42

该命令默认写入 results/brats2020/smoke-confusion-pair-seed42。为了使两轮检查实际覆盖辅助损失，smoke 运行快照会将 warmup_epochs/ramp_epochs/gradient_interval 改为 0/1/1；正式 JSON 不变。smoke 的更新次数、学习率过程和结果不能作为正式方法效果。

历史首轮完整训练命令如下。

    python -u train_brats2020.py --config "科研文档/archive/B第一阶段/configs/confusion-pair-seed42.json" --seed 42 --background

默认正式目录为 results/brats2020/segmamba-confusion-pair-seed42，完整预算 100 轮×250 步，沿用早停与验证宏 Dice 选模。日志为该目录下的 train.log。已有目录不会覆盖；改参数的新运行须用新 --run-dir。

    python -u train_brats2020.py --resume --run-dir results/brats2020/segmamba-confusion-pair-seed42 --background
    python evaluate_brats2020.py evaluate --run-dir results/brats2020/segmamba-confusion-pair-seed42 --split val --save-predictions

续跑可省略 --config 和 --seed，恢复运行快照；显式改变采样方式、参数或训练 seed 会被拒绝。短程检查的续跑还需 --smoke。辅助采样随机流由训练 seed 与绝对步号派生，不消费患者裁剪、增强或全局 Torch 随机流；辅助头在独立 CPU 随机流内初始化。

仅当第一轮通过筛选，才把 sampling 改为 hard，另行启动对照，默认目录为 segmamba-hard-contrast-seed42。新种子配对可使用 --seed 17，但患者 manifest 始终为原 split_seed42.json；训练种子不改变划分。原版新种子训练省略 --config，默认目录为 segmamba-baseline-seed17。

逐轮 history 记录损失分项、可用/实际选中的 4×4 类别对体素数、有效锚点、辅助权重及稀疏梯度诊断。loss_component_observations 给出每个量的实际观测步数；梯度诊断不按整轮步数稀释。若 AMP 缩放梯度非有限，该诊断步只记录 gradient_finite=0，其余梯度统计不作为有效观测。

短程检查、完整运行及筛选结果已记录。 [服务器交接](../../已完成任务交接/2026-12-07-BraTS2020混淆对比学习首轮训练.md) · [设计与筛选结果](../brats2020/2026-12-07-SegMamba混淆类别对均衡对比学习方案.md)

## 其他模块和可选参数

浅层融合与区域监督分别由 `shallow_modality_fusion` 和 `region_dice` 控制。ET 局部细化使用 `et_local_refinement=true`、`et_dense_refinement=false`；全位置对照反过来设置，两者不能同时开启。局部细化默认使用 `radius=2`、`margin=0.15`，需要修改时在同一 JSON 的顶层添加 `"refinement": {"radius": 2, "margin": 0.15}`。关闭局部细化或改用全位置对照时，删除顶层 `refinement` 字段。

缺失区域损失仍使用可选的顶层 `loss` 字段。例如 BraTS2020 历史设置为 `"loss": {"absent_region": {"labels": [4], "channels": [3], "weight": 1.0, "topk_fraction": 0.0001}}`。删除整个 `loss` 字段即关闭该辅助损失；这项配置不属于六个模块布尔开关。添加字段时需在前一字段后补逗号，保持合法 JSON。参数调整后，训练、评估仍传入同一份 `configs/segmamba.json`。

## 病灶均衡与困难区域联合监督

BraTS2020 首轮正式训练和 55 例验证集筛选已完成，当前配置未达参考门槛并已结项。这项可选配置只影响训练损失。复现时使用顶层 `"loss": {"lesion_hard": {}}` 启用首轮默认值，六个模块设为 false。解析器会将下列参数写入有效配置、`run.json` 和 checkpoint。[首轮验证结果](../brats2020/2026-12-05-SegMamba病灶均衡与困难区域联合监督.md#正式验证与筛选结果)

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

同一配置适用于两个年份。以下为历史配置的复现命令。

```bash
python -u train_brats2020.py --config configs/segmamba.json --smoke
python -u train_brats2020.py --config configs/segmamba.json
python evaluate_brats2020.py evaluate --run-dir results/brats2020/segmamba-lesion-hard
```

默认正式目录为 `results/brats2020/segmamba-lesion-hard`，冒烟目录为 `smoke-lesion-hard`；单项消融分别增加 `-lesion-only` / `-hard-only` 后缀。改变数值参数或种子的新运行必须指定新的 `--run-dir`，已有运行拒绝覆盖。续跑指定原目录并加 `--resume`，可省略 `--config` 以恢复快照；指定新参数会被拒绝。后台执行传递规范化后的配置，后续编辑统一 JSON 不会改变已启动的实验。

训练时在 CPU 数据工作进程中，依据增强及标签映射后的 patch 构建 26 邻域 ET 连通域和真值边界带；困难负样本再由当前模型概率选择。损失以 FP32 计算，记录逐轮 `loss_components`：基础 CE、未加权病灶项、正/负 Focal 项、困难区域项、已加权辅助项、每 patch 的 ET 体素数、选中负体素数和连通域数。这里的连通域尺寸是增强后 patch 内尺寸，不是原始整卷病灶体积。公式、局限与筛选规则见[首轮实验记录](../brats2020/2026-12-05-SegMamba病灶均衡与困难区域联合监督.md)。

评估不计算这些辅助损失。显式传入评估配置时，损失设置仍必须与父 checkpoint 一致，以保证运行溯源。后续若组合轻量解码器，需重新训练对应父模型；深层旁路仍只能在训练后的冻结评估中启用。
