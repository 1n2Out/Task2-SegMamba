# BraTS2020 SegMamba 轻量 decoder2 免训练计时

> 状态：已归档（已完成交接）；归档日期：2026-12-05。服务器执行及结果回填已完成，原执行说明不再是待办。 [完成结果](../../../experiments/A/brats2020/2026-12-04-SegMamba在BraTS2020上的轻量decoder2实验.md)。下文状态、命令和“下一步”保留历史语境，不构成当前任务。

> 2026-12-05 配置迁移说明：旧文曾记载配置已移至[归档目录（缺件说明）](../../README.md#历史配置缺件)，2026-12-05 核查时该配置归档目录不存在，不能将其视为可访问快照；实际设置以运行快照或对应提交为准。下文原命令及提交号保留用于追溯，新实验请使用统一配置入口。

- **状态** 免训练计时已在 Linux 服务器完成。正式训练、评估和配对复测已另行登记。[正式实验记录](../../../experiments/A/brats2020/2026-12-04-SegMamba在BraTS2020上的轻量decoder2实验.md)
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

- 从 `configs/brats2020.json` 复制两份运行配置到本轮分析目录。基线组的 `shallow_modality_fusion`、`region_dice`、`lightweight_decoder2` 全设为 `false`，候选组只将 `lightweight_decoder2` 设为 `true`。解析各自的 JSON 后用 `normalize_experiment()` 校验，再用该组的 `modules` 替换基线 checkpoint 配置副本中的对应字段，交给 `build_segmamba_model()`。测量时使用这两份副本。 [建模入口](../../../../train_brats2020.py)
- 基线严格加载完整 `best.pth` 模型权重。候选用固定随机种子初始化，复制基线中除 `decoder2.*` 以外的全部模型状态。先核对两边共享键的集合、形状和 dtype 一致，再把共享状态更新到候选自己的 `state_dict()` 并严格加载。候选 `decoder2` 使用初始化权重，记录所用种子。
- 检查实际实例类型和参数量。基线 `decoder2` 预期 **228,096** 个参数，候选预期 **27,072** 个。整模分别预期 **67,416,196** 和 **67,215,172** 个参数。两组切到 `eval()`，在 `torch.inference_mode()` 下跑一次真实整卷，检查预测形状、有限 logits 和原始标签编码。候选的输出检查只用于确认推理路径可运行。

## 计时与报告

1. 使用 `make_inferer()` 和 `predict_volume()`。沿用验证清单前 3 例 `BraTS20_Training_011`、`BraTS20_Training_026`、`BraTS20_Training_027`，预期每例 18 个滑窗。用 `CachedVolumes.read_volume()` 预载病例，按 `validate()` 转为连续的 CPU FP32 张量供两组复用。使用 FP16 AMP、`128³` 滑窗、窗口 batch size 1、50% 重叠、高斯加权和 CPU 合并。每个计时进程通过 `configure_cpu_threads(4)` 固定 CPU 数学线程，两组使用同样的 allocator 设置和后端选项。 [推理及计时入口](../../../../train_brats2020.py#L188)
2. 每次只保留当前受测模型在 GPU 上。分别预热后交替运行两组，平衡先后顺序，每例每组保留至少 3 次无 hook 的有效计时。计时前后 `torch.cuda.synchronize()`，用 `time.perf_counter()` 统计从内存输入到原始标签图的时间，包含传输、合并和 `argmax`。读取缓存、评分和保存产物放在计时区间外。预热后重置峰值显存统计，记录每组峰值 `allocated`，`reserved` 可一并报告。
3. 另做分段计时，用 `decoder2` 入口和出口的 CUDA events 统计每窗中位耗时。整卷结束后统一同步并读取事件。使用无 hook 的数据计算整卷加速率。若候选通过初筛，下一阶段可复用相同口径复测训练后的权重。
4. 在 `results/brats2020/analysis/2026-12-03-segmamba-lightweight-decoder2-profile/` 保存配置快照、计时脚本、原始逐例重复计时、`decoder2` 每窗耗时以及汇总。回填本文末尾。汇报两组的逐例及合并中位数、Q25–Q75、滑窗数、峰值显存和参数量。合并时使用每个病例等量的有效计时。若基线相对历史 **3.688 秒/卷** 或 **22.561 ms/窗** 有明显偏移，检查 GPU 负载、版本和测量口径，并记录原因或复测结果。历史数值用于核对，收益以本轮同卡基线计算。

## 进入训练的条件

- 预先采用 **整卷合并中位延迟下降约 5%** 的筛选线。计算方法为 `100 × (基线中位数 − 候选中位数) / 基线中位数`。若本轮基线恰为 3.688 秒，5% 对应候选约 3.50 秒。若结果贴近门槛或收益方向随重复变化，增加同卡配对计时；若明显低于门槛，汇报 `decoder2` 和整卷各自的变化后结束本轮。
- 稳定达到速度门槛后，下一阶段只安排轻量 `decoder2` 一次正式训练。按原始基线实际设置对齐固定划分、seed 42、训练预算和评价流程，使用独立的 `results/brats2020/segmamba-lightweight-decoder2` 运行目录。训练后复测整卷延迟，并用 55 例验证集比对 WT、TC、ET 的 Dice 和 HD95。平均 Dice 以 **81.58%** 为基线，建议最多下降 **0.50 个百分点**。同时报告固定 25 例小 ET 的 Dice、召回、HD95 和 50 例阳性患者的整例漏检数。 [实验协议](../../../实验协议.md#brats2020)

## 服务器回填

2026-12-03 16:01–16:05（北京时间）在 Linux 工作树 `/home/hzh/hwh/SegMamba` 执行。提交为 `8628676dff12de3381f04f0cd4bef542d4ba3eaa`，启动时已有 `evaluate_brats2020.py` 和 `train_brats2020.py` 两处未提交改动，两组共用该工作树。使用 Conda 环境 `hwh-segmanba`、Python 3.8.20、PyTorch 2.0.1+cu118、CUDA 11.8、cuDNN 8907、驱动 595.71.05。两组共用 RTX 6000 Ada GPU 4（UUID `GPU-ce18f1ea-1f14-c109-4d09-88c6bea8701e`）、4 个 CPU 数学线程和 18 GiB PyTorch 显存分配上限，采用相同后端设置。

第 100 轮 `best.pth` 的 SHA-256 和 `load_manifest()` 返回的规范化摘要均与上文一致，三个病例的缓存也通过核对。原版 `UnetrUpBlock` 严格加载完整权重，`LightweightDecoder2` 用 seed 42 初始化，并严格加载包含 287 个匹配共享键的模型状态。两组在三例真实整卷上的 logits 均有限，输出形状为 `240 × 240 × 155`，预测取值均属于原始标签集合 `{0, 1, 2, 4}`。本轮使用固定验证集前三例。BraTS2020 内部测试集此前用于基线失败分析。

### 实测结果

| 项目 | 原版 | 轻量 `decoder2` |
|---|---:|---:|
| 整卷中位数（Q25–Q75），秒 | 4.249（3.891–4.582） | 3.453（3.311–3.521） |
| `decoder2` 每窗中位数（Q25–Q75），毫秒 | 25.544（22.701–25.959） | 2.022（2.016–2.418） |
| 峰值 `allocated`（GiB） | 1.913 | 1.724 |
| 峰值 `reserved`（GiB） | 2.311 | 2.123 |
| `decoder2` 参数量 / 整模参数量 | 228,096 / 67,416,196 | 27,072 / 67,215,172 |

每例每组 4 次无 hook 整卷计时，合并统计每组 12 次。每轮两组按相同病例顺序运行，组顺序为原版先、轻量先、原版先、轻量先。每次换组后预热一卷再重置峰值统计。分段单独运行，每例每组 2 次，每组共 108 个窗口。下表均为中位数（Q25–Q75）。

| 验证病例 | 窗/卷 | 原版整卷（秒） | 轻量整卷（秒） | 原版 `decoder2`（毫秒/窗） | 轻量 `decoder2`（毫秒/窗） |
|---|---:|---:|---:|---:|---:|
| BraTS20_Training_011 | 18 | 4.173（4.018–4.473） | 3.467（3.401–3.562） | 22.642（22.528–22.722） | 2.017（2.014–2.022） |
| BraTS20_Training_026 | 18 | 3.889（3.834–4.070） | 3.464（3.390–3.494） | 25.721（25.540–25.959） | 2.299（2.019–2.744） |
| BraTS20_Training_027 | 18 | 4.477（4.340–4.637） | 3.360（3.199–3.546） | 25.951（25.588–27.192） | 2.141（2.018–2.801） |

整卷合并中位数下降 **18.73%**，`decoder2` 每窗中位数下降 **92.08%**。四轮整卷降幅依次为 **18.25%、15.37%、23.34%、10.87%**，12 个同病例同轮次配对均超过 5%，范围为 **5.76%–34.72%**。合并原版先运行的两轮和轻量先运行的两轮分别得到 21.27% 和 13.72% 降幅。

### 历史基线核对与建议

本轮基线比历史 GPU 3 的 3.688 秒/卷和 22.561 毫秒/窗分别慢 **15.20%** 和 **13.22%**。PyTorch、CUDA、cuDNN、驱动和整卷推理入口与历史记录一致。启动时 GPU 4 已有两项计算进程，逐秒 `nvidia-smi pmon` 采样在两组各 9/12 次整卷的计时区间附近记录到同一个进程的非零 SM 利用率，整卷阶段最高 72%，分段阶段最高 82%。共享负载可能解释部分偏移，也使绝对时延和降幅随轮次变化。第 4 轮病例 011 两次计时附近均未采到其他进程的非零 SM 利用率，延迟由 3.844 秒降至 3.426 秒。

**建议安排一次轻量 `decoder2` 正式训练。** 四轮同卡实测均通过约 5% 的速度初筛。训练后在空闲 GPU 上按同一口径复测整卷速度，并按上文协议核对 55 例验证集和固定小 ET 组的精度。

### 产物与复跑

分析目录为 `/home/hzh/hwh/SegMamba/results/brats2020/analysis/2026-12-03-segmamba-lightweight-decoder2-profile/`。

- `profile.py`、`source.sha256`、`run.log` 保存计时脚本、源码指纹和执行日志。
- `run/` 下的 `*.experiment.json` 和 `*.checkpoint_config.json` 为两组的开关及有效 checkpoint 配置快照。另有 `provenance.json`、`worktree.diff`、`prediction_checks.json` 和 GPU 进程采样。
- `run/whole_volume_runs.csv` 和 `run/decoder2_windows.csv` 分别保存 24 次整卷计时和 216 条逐窗记录。`run/whole_volume_summary.csv`、`run/decoder2_summary.csv` 和 `run/summary.json` 保存逐例及合并汇总。

复跑本次计时时，在独立检出中使用上文记录的提交和 `run/worktree.diff` 恢复源码，沿用公共数据、缓存和分析目录布局。从 SegMamba 仓库根目录使用 `hwh-segmanba` 环境运行。下方 UUID 对应本次用卡，复测时可替换为空闲 RTX 6000 Ada 的 UUID。

```bash
analysis_dir=results/brats2020/analysis/2026-12-03-segmamba-lightweight-decoder2-profile
gpu_uuid=GPU-ce18f1ea-1f14-c109-4d09-88c6bea8701e
sha256sum -c "$analysis_dir/source.sha256"
PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES="$gpu_uuid" python -u "$analysis_dir/profile.py" \
  --gpu-uuid "$gpu_uuid" --output "$analysis_dir/rerun"
```
