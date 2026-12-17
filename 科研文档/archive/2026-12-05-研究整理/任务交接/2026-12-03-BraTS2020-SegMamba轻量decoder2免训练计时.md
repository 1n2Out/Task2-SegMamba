# BraTS2020 SegMamba 轻量 decoder2 免训练计时

2026-12-03 已完成 · [旧配置缺件](../../README.md#历史配置缺件) · [原任务单与版本索引](../../README.md#历史版本)

## 输入与预设标准

使用原始基线第 100 轮的 `results/brats2020/segmamba-baseline/best.pth`。上一轮记录的 SHA-256 为 `c169a9a70ec315ef1ad2528b53e9da6422b0e46f4409f9d44766c61ec83d047d`。沿用 `/home/hzh/hwh/datasets/BraTS2020/split_seed42.json` 和 `/home/hzh/hwh/datasets/cache/BraTS2020/`。清单以 `load_manifest()` 返回的规范化摘要为准，SHA-256 为 `947f8678605903ce2abf686cf93eddfb4a4357d9c6539ddd67f983fddd5d8ca7`。 [上一轮交接与服务器结果](2026-12-03-BraTS2020-SegMamba分段计时与ET细化验证.md#执行结果)

## 进入训练的条件

本次速度初筛线为整卷合并中位延迟下降约 5%，计算为 `100 × (基线中位数 − 候选中位数) / 基线中位数`。后续正式训练原定 55 例验证，以 81.58% 宏 Dice 为参照，建议降幅不超过 0.50 个百分点，另报 25 例小 ET 指标和 50 例阳性患者的整例漏检数。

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

### 历史基线核对

本轮基线比历史 GPU 3 的 3.688 秒/卷和 22.561 毫秒/窗分别慢 **15.20%** 和 **13.22%**。PyTorch、CUDA、cuDNN、驱动和整卷推理入口与历史记录一致。启动时 GPU 4 已有两项计算进程，逐秒 `nvidia-smi pmon` 采样在两组各 9/12 次整卷的计时区间附近记录到同一个进程的非零 SM 利用率，整卷阶段最高 72%，分段阶段最高 82%。共享负载可能解释部分偏移，也使绝对时延和降幅随轮次变化。第 4 轮病例 011 两次计时附近均未采到其他进程的非零 SM 利用率，延迟由 3.844 秒降至 3.426 秒。

四轮同卡实测均通过约 5% 的速度初筛。[后续正式训练与验证](../../../experiments/A/brats2020/2026-12-04-SegMamba在BraTS2020上的轻量decoder2实验.md)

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
