# BraTS2020 SegMamba 轻量 decoder2 免训练计时

- **状态** 待 Linux 服务器执行
- **运行标识** `2026-12-03-segmamba-lightweight-decoder2-profile`
- **本轮目标** 在同一张 GPU 上配对比较原版和轻量 `decoder2` 的整卷推理延迟，判断是否值得安排一次正式训练。本轮跑前向和计时，提交实测结果及建议。

## 同步代码与准备环境

1. 在 `/home/hzh/hwh/SegMamba` 使用 `hwh-segmanba` 环境，优先找空闲的 RTX 6000 Ada。记录 Git 提交、未提交改动、GPU UUID、是否有同卡进程及 PyTorch、CUDA、cuDNN 版本。两组共用同一份源码和同一张卡。
2. 确认服务器代码包含 `LightweightDecoder2` 和 `modules.lightweight_decoder2`。交接编写时，修改还在 Windows 工作树，需同步 `model_segmamba/segmamba.py`、`train_brats2020.py`、`configs/brats2020.json` 及对应的 `README.md` 更新。`origin/idea-02` 的 `769f908` 保存的是上一轮实验结果。若使用补丁，可在 Windows 仓库导出，下发后在服务器用 `git apply --check` 检查再应用。

   ```powershell
   git diff --binary --output=lightweight-decoder2.patch HEAD -- model_segmamba/segmamba.py train_brats2020.py configs/brats2020.json README.md
   ```

3. 使用原始基线第 100 轮的 `results/brats2020/segmamba-baseline/best.pth`。上一轮记录的 SHA-256 为 `c169a9a70ec315ef1ad2528b53e9da6422b0e46f4409f9d44766c61ec83d047d`。沿用 `/home/hzh/hwh/datasets/BraTS2020/split_seed42.json` 和 `/home/hzh/hwh/datasets/cache/BraTS2020/`。核对实际权重指纹和 `load_manifest()` 返回的规范化摘要 `947f8678605903ce2abf686cf93eddfb4a4357d9c6539ddd67f983fddd5d8ca7`。 [上一轮交接与服务器结果](2026-12-03-BraTS2020-SegMamba分段计时与ET细化验证.md#执行结果)

## 构建原版和候选

- 从 `configs/brats2020.json` 复制两份运行配置到本轮分析目录。基线组的 `shallow_modality_fusion`、`region_dice`、`lightweight_decoder2` 全设为 `false`，候选组只将 `lightweight_decoder2` 设为 `true`。解析各自的 JSON 后用 `normalize_experiment()` 校验，再用该组的 `modules` 替换基线 checkpoint 配置副本中的对应字段，交给 `build_segmamba_model()`。测量时使用这两份副本。 [建模入口](../../train_brats2020.py)
- 基线严格加载完整 `best.pth` 模型权重。候选用固定随机种子初始化，复制基线中除 `decoder2.*` 以外的全部模型状态。先核对两边共享键的集合、形状和 dtype 一致，再把共享状态更新到候选自己的 `state_dict()` 并严格加载。候选 `decoder2` 使用初始化权重，记录所用种子。
- 检查实际实例类型和参数量。基线 `decoder2` 预期 **228,096** 个参数，候选预期 **27,072** 个。整模分别预期 **67,416,196** 和 **67,215,172** 个参数。两组切到 `eval()`，在 `torch.inference_mode()` 下跑一次真实整卷，检查预测形状、有限 logits 和原始标签编码。候选的输出检查只用于确认推理路径可运行。

## 计时与报告

1. 使用 `make_inferer()` 和 `predict_volume()`。沿用验证清单前 3 例 `BraTS20_Training_011`、`BraTS20_Training_026`、`BraTS20_Training_027`，预期每例 18 个滑窗。用 `CachedVolumes.read_volume()` 预载病例，按 `validate()` 转为连续的 CPU FP32 张量供两组复用。使用 FP16 AMP、`128³` 滑窗、窗口 batch size 1、50% 重叠、高斯加权和 CPU 合并。每个计时进程通过 `configure_cpu_threads(4)` 固定 CPU 数学线程，两组使用同样的 allocator 设置和后端选项。 [推理及计时入口](../../train_brats2020.py#L188)
2. 每次只保留当前受测模型在 GPU 上。分别预热后交替运行两组，平衡先后顺序，每例每组保留至少 3 次无 hook 的有效计时。计时前后 `torch.cuda.synchronize()`，用 `time.perf_counter()` 统计从内存输入到原始标签图的时间，包含传输、合并和 `argmax`。读取缓存、评分和保存产物放在计时区间外。预热后重置峰值显存统计，记录每组峰值 `allocated`，`reserved` 可一并报告。
3. 另做分段计时，用 `decoder2` 入口和出口的 CUDA events 统计每窗中位耗时。整卷结束后统一同步并读取事件。使用无 hook 的数据计算整卷加速率。若候选通过初筛，下一阶段可复用相同口径复测训练后的权重。
4. 在 `results/brats2020/analysis/2026-12-03-segmamba-lightweight-decoder2-profile/` 保存配置快照、计时脚本、原始逐例重复计时、`decoder2` 每窗耗时以及汇总。回填本文末尾。汇报两组的逐例及合并中位数、Q25–Q75、滑窗数、峰值显存和参数量。合并时使用每个病例等量的有效计时。若基线相对历史 **3.688 秒/卷** 或 **22.561 ms/窗** 有明显偏移，检查 GPU 负载、版本和测量口径，并记录原因或复测结果。历史数值用于核对，收益以本轮同卡基线计算。

## 进入训练的条件

- 预先采用 **整卷合并中位延迟下降约 5%** 的筛选线。计算方法为 `100 × (基线中位数 − 候选中位数) / 基线中位数`。若本轮基线恰为 3.688 秒，5% 对应候选约 3.50 秒。若结果贴近门槛或收益方向随重复变化，增加同卡配对计时；若明显低于门槛，汇报 `decoder2` 和整卷各自的变化后结束本轮。
- 稳定达到速度门槛后，下一阶段只安排轻量 `decoder2` 一次正式训练。按原始基线实际设置对齐固定划分、seed 42、训练预算和评价流程，使用独立的 `results/brats2020/segmamba-lightweight-decoder2` 运行目录。训练后复测整卷延迟，并用 55 例验证集比对 WT、TC、ET 的 Dice 和 HD95。平均 Dice 以 **81.58%** 为基线，建议最多下降 **0.50 个百分点**。同时报告固定 25 例小 ET 的 Dice、召回、HD95 和 50 例阳性患者的整例漏检数。 [实验协议](../实验协议.md#brats2020)

## 服务器回填

| 项目 | 原版 | 轻量 `decoder2` |
|---|---:|---:|
| 整卷中位数与 Q25–Q75（秒） | 待测 | 待测 |
| `decoder2` 每窗中位数（毫秒） | 待测 | 待测 |
| 峰值 `allocated`（GiB） | 待测 | 待测 |
| `decoder2` 参数量 / 整模参数量 | 待核对 | 待核对 |

补充实际执行日期、提交与环境、三个病例各自的计时、输出文件路径和整卷降幅，给出进入一次正式训练、补测或结束本轮的建议。
