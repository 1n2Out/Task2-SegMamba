# SegMamba

## 科研文档入口

本仓库的研究进展、实验状态、问题追踪和历史归档统一从 [`科研文档/README.md`](科研文档/README.md) 进入。先阅读 [`当前科研状态.md`](科研文档/当前科研状态.md)，再按需查看实验索引、问题索引和具体实验记录。

实验记录按数据集查阅。[BraTS2020 实验索引](科研文档/实验索引.md#brats2020) · [BraTS2021 实验索引](科研文档/实验索引.md#brats2021) · [实验协议](科研文档/实验协议.md) · [文档规范](科研文档/文档规范.md)

## 本课题的科研宗旨

在有限的研究时间内，用尽量少的实验找到相对原始 SegMamba 有可量化收益的改进方案，再依据实验结果提炼论文创新点。项目追求更好的分割表现（如提高 Dice、降低 HD95）、更少的模型参数和更高的实际运行效率（如缩短整卷推理时间、降低峰值显存），优先考虑能同时改善多个维度的方案。

1. **优先从基线证据选题。** 先看已有基线结果和失败分析，优先选择有实证、影响较明确的问题。提出方案时说明它为何可能产生预期收益，以及用哪项指标判断改动是否有效。[当前科研状态](科研文档/当前科研状态.md) · [问题索引](科研文档/问题索引.md)
2. **用最少的实验判断方案去留。** 优先复用已有权重、预测掩膜、日志和逐病例结果。需要新实验时，先明确本轮改动、主要指标、需要兼顾的指标和通过条件，优先做能判断方案是否值得继续的单因素验证。通过验证集筛选后，再按需补正式测试或关键消融。收益不足时记录结果并结束本轮，避免反复调参或铺开组合实验。[实验协议](科研文档/实验协议.md)
3. **在可比条件下量化收益与代价。** 沿用同一数据集的固定划分、评价口径和原始 SegMamba 基线，效率实测使用相同硬件与推理设置。同时检查整体分割指标、与目标问题有关的指标、参数量和实际效率。用验证集筛选与选模，冻结方案后再做内部测试。[实验协议](科研文档/实验协议.md)
4. **按证据写创新点。** 交代现有问题或改进动机、具体方法、相对基线的量化收益及主要代价。候选方案先作为待验证假设，论文表述以正式对照结果支持的收益和适用范围为准。

**Recent news: If you are interested in the research about vision language models, please refers to the latest work: https://github.com/MrGiovanni/RadGPT (ICCV2025)**

**Now we have open-sourced the pre-processing, training, inference, and metrics computation codes.**

SegMamba: Long-range Sequential Modeling Mamba For 3D Medical Image Segmentation

[https://arxiv.org/abs/2401.13560](https://arxiv.org/abs/2401.13560)

![](images/method_figure.jpg)

![](images/modules.jpg)

Our advantage in speed and memory.
![](images/segmamba_ablation.jpg)

## Contact 
If you have any questions about our project, please feel free to contact us by email at zxing565@connect.hkust-gz.edu.cn or via WeChat at 18340097191. Furthermore, the data underlying this article will be shared on reasonable request to gaof57@mail.sysu.edu.cn.

## Environment install
Clone this repository and navigate to the root directory of the project.

```bash
git clone https://github.com/ge-xing/SegMamba.git

cd SegMamba
```
### Install causal-conv1d

```bash
cd causal-conv1d

python setup.py install
```

### Install mamba

```bash
cd mamba

python setup.py install
```

### Install monai 

```bash
pip install monai
```

## Simple test

```bash
python 0_inference.py
```

## Preprocessing, training, testing, inference, and metrics computation

### 本地 BraTS 2021 数据

原始 NIfTI 位于 `../datasets/BraTS2021/`，内含 1,251 例带标注病例。`split_seed42.json` 沿用 BraTS 2020 的划分方法，排序后以种子 42 打乱病例 ID，取前两组各 187 例分别用于验证和内部测试，其余 877 例用于训练。三个集合互斥。内部测试来自此训练发布包。

预处理缓存位于 `../datasets/cache/BraTS2021/`，模态顺序为 T1、T1ce、T2、FLAIR，各自对非零体素做 z-score。缓存中的标签为 `0,1,2,4`，训练时将 ET 的 `4` 映射为 `3`，导出预测时映射回 `4`。

在 `SegMamba/` 下激活 `hwh-segmanba` 环境并选择 GPU，随后可直接训练和评价。训练默认采用原始 SegMamba 及 BraTS 2020 的训练设置，`--config` 也可使用下文的模型配置。运行目录默认为 `results/brats2021/segmamba-baseline/`。

```bash
conda activate hwh-segmanba
python -u train_brats2021.py
python evaluate_brats2021.py evaluate --run-dir results/brats2021/segmamba-baseline
python evaluate_brats2021.py evaluate --run-dir results/brats2021/segmamba-baseline --split test --confirm-test
```

评价读取 `best.pth` 并按 WT、TC、ET 计算 Dice 和 HD95。验证可用 `--limit 1` 检查单例，正式内部测试需要已完成或已早停的训练，将评价全部 187 例。使用 `--save-predictions` 可同时导出 NIfTI。

如需重建缓存，从工作区根目录执行下列命令。默认清单缺失时会根据完整的原始数据重建，缓存按病例增量生成。

```bash
python common/brats2021/prepare.py --split train --split val --split test --workers 4
```

### 本地 BraTS 2020 数据

原始数据和固定患者清单位于 `../datasets/BraTS2020/`。训练、验证和内部测试分别为 259、55 和 55 例。各实验共用 `../datasets/cache/BraTS2020/` 的预处理缓存及 `../common/brats2020/` 的数据和评价代码。公共缓存可按[准备说明](../common/brats2020/README.md)生成。

在 SegMamba 目录中启动 BraTS 2020 训练。先用 `nvidia-smi` 确认要用的物理卡，再将该卡的 UUID 设为 `CUDA_VISIBLE_DEVICES`。这里以 `nvidia-smi` 的第 4 号卡为例。

```bash
conda activate hwh-segmanba
export CUDA_VISIBLE_DEVICES="$(nvidia-smi -i 4 --query-gpu=uuid --format=csv,noheader)"
python -u train_brats2020.py
```

默认最多训练 100 轮，每轮 250 步，使用 `128³` patch、batch size 1 和 FP16 AMP。入口以只读方式使用按病例和模态做过非零 z-score 的公共缓存。训练和验证直接使用固定清单的患者 ID。第 1 轮及每 10 轮在 55 例验证病例上做整卷滑窗评价，按 WT、TC、ET 的平均 Dice 选最佳权重。

训练和验证的主进程默认使用 4 个 CPU 计算线程，数据加载默认使用 4 个单线程 worker。可用 `--cpu-threads` 和 `--workers` 调整资源占用；续跑时可调整这两项。

### 模块开关与消融

统一入口为 [`configs/segmamba.json`](configs/segmamba.json)，BraTS2020 和 BraTS2021 共用这一份配置，用 `--config` 显式读取。该文件初始全部关闭，对应原始 SegMamba；新训练不传 `--config` 也默认全部关闭。`configs/` 仅保留该文件和使用说明；旧配置归档目前缺件，见 [历史配置归档（缺件说明）](科研文档/archive/README.md#历史配置缺件)，后续组合直接修改统一文件。

`shallow_modality_fusion` 控制最后一级跳跃连接的浅层模态融合，`region_dice` 控制训练时的 WT、TC、ET 区域 Dice 监督，`lightweight_decoder2` 控制低分辨率卷积与原分辨率相加的轻量 `decoder2`，`encoder5_projection_bypass` 控制深层投影旁路。ET 细化的两个开关见下文。启用实验开关时，默认训练目录名包含启用的选项。

病灶均衡与困难区域联合监督使用独立的顶层 `"loss": {"lesion_hard": {}}`，不属于六个结构/区域监督开关。默认关闭，仅影响训练，两个年份共用实现；首轮保持六个模块为 false。默认参数会完整保存到运行快照，支持仅病灶、仅困难区域消融及分项日志。[配置与运行说明](configs/README.md#病灶均衡与困难区域联合监督2026-12-05-新增) · [首轮实验登记](科研文档/experiments/brats2020/2026-12-05-SegMamba病灶均衡与困难区域联合监督.md)。当前已通过本地合成测试，服务器冒烟及正式训练尚未执行。

和原始基线做单因素对照时，将 `lightweight_decoder2` 设为 `true`，其余模块设为 `false`。使用下方命令训练时，默认输出到 `results/brats2020/segmamba-lightweight-decoder2`。

```bash
python -u train_brats2020.py --config configs/segmamba.json
```

实际开关会保存到 `run.json` 和 checkpoint。续跑时指定原运行目录和 `--resume` 即可恢复开关。如果同时提供配置文件，开关必须与原运行一致。评估根据 `best.pth` 中的配置重建模型。旧基线权重按全部关闭加载。

`encoder5_projection_bypass` 保持当前研究协议中的冻结分析语义：先严格加载完整父模型权重，再替换 `encoder5` 主路径，核验保留状态逐值一致，并冻结参数用于推理，不执行优化器更新。训练入口会拒绝该开关为 `true` 的配置。评估配置中只有这一项可以不同于父模型，其他模块、损失和细化参数必须与 checkpoint 一致。

例如，使用原始基线 checkpoint 评估仅深层旁路：先在统一文件中仅将 `encoder5_projection_bypass` 设为 `true`，其他模块设为 `false`，且不添加 `loss` 或 `refinement`，再执行：

```bash
python evaluate_brats2020.py evaluate \
  --run-dir results/brats2020/segmamba-baseline \
  --config configs/segmamba.json \
  --split val
```

评估联合模型时，在同一文件中将 `lightweight_decoder2` 和 `encoder5_projection_bypass` 都设为 `true`，并将上述 `--run-dir` 改为轻量父模型目录 `results/brats2020/segmamba-lightweight-decoder2`。旁路结果默认保存到父运行目录的 `evaluation/encoder5-projection-bypass/val`，普通结果仍保存到 `evaluation/val`；已存在的输出会拒绝覆盖，复跑请用 `--output-dir` 指定新目录。评估报告记录父权重路径及 SHA-256、有效配置、删除状态键、保留状态核验、参数变化和本次评估零更新标记。两年入口、四种开关组合及组合消融步骤见 [统一配置使用说明](configs/README.md)。

### ET 局部细化与候选区检查

局部细化头读取最后一级解码特征、T1ce 的局部卷积特征和四类粗分数，预测四通道残差。残差输出层从零初始化。每个滑窗内选取粗预测 ET 邻域，以及粗预测为肿瘤且最高类概率与 ET 概率之差不超过 `margin` 的位置。`radius` 是三轴立方邻域的体素半径。默认原型使用半径 2 和概率差 0.15。候选位置分类与全位置分类各增加 1,092 个参数。T1ce 卷积在整窗执行，局部模式只在候选位置执行逐体素分类器。训练、续跑和独立评价沿用原入口。

单因素实验时，局部模式仅开启 `et_local_refinement`，全位置对照仅开启 `et_dense_refinement`，其他模块均关闭，两者不能同时开启。每次修改并保存 `configs/segmamba.json` 后使用同一条命令。局部参数可写入顶层 `refinement`；切换为全位置对照或关闭细化时需删除该字段，详见 [可选参数说明](configs/README.md#其他模块和可选参数)。

```bash
python train_brats2020.py --config configs/segmamba.json
```

使用冻结基线检查候选范围，`--setting` 可重复指定半径与概率差。输出目录需要为新目录。`curve.csv` 报告全卷候选占比、逐窗候选占比、被候选覆盖的漏检 ET 及候选区中原本判对的非 ET 体素数。`per_patient.csv` 可用于固定患者亚组分析。整卷统计按所有重叠滑窗候选取并集，漏检按高斯融合后的基线分割计算。

```bash
python audit_et_candidates.py --split train --limit 24 --output-dir results/brats2020/analysis/et-candidates-train24
python audit_et_augmentation.py --steps 96 --output results/brats2020/analysis/et-spatial-96.csv
```

空间增强检查均匀抽取训练步号，按原裁剪器重放标签旋转和缩放。输出按每次进入 patch 的真值连通域记录整卷体积、变换前后体素数、变换后仍在视野内的原体素中心数，以及按缩放修正的保留比例。镜像保持各病灶体积。未进入 patch 的成分不纳入此项分母。

### 后台训练与早停

```bash
python -u train_brats2020.py --background
tail -f results/brats2020/segmamba-baseline/train.log
```

`--background` 使训练脱离当前终端，日志写入运行目录的 `train.log`。训练进程运行期间将 PID 写入 `train.pid`，正常退出时清理。

早停默认启用。连续 5 次验证的平均 Dice 未比早停参考值提高超过 `0.0001` 时，保存当前轮后退出。新实验可通过 `--patience` 和 `--min-delta` 调整早停，用 `--no-early-stopping` 跑满轮数。`best.pth` 对应验证 Dice 最高的一轮，`latest.pth` 保存最近完结的一轮及早停状态。

后台续跑用 `--resume --background`，并使用原运行目录。迁移前保存的 checkpoint 会映射到公共缓存，续跑恢复原设置与早停计数。已早停的运行视为完成。`--stop-after-epoch` 可在指定轮暂停，保留原学习率计划。`--smoke` 使用单独的运行目录、两轮各三步和一例整卷验证。验证预测可用 `--save-val-predictions` 导出为原始 BraTS 标签编码的 NIfTI。

### 论文评价与效率统计

在同一张 GPU 上分别评价各模型的 `best.pth`。默认用固定验证集，模型和实验方案冻结后可加 `--split test --confirm-test` 评价全部 55 例内部测试患者。正式测试要求训练已完成或已早停，并按需生成公共测试缓存。`--limit 1` 可做单病例验证检查，`--save-predictions` 可导出 NIfTI。

```bash
python evaluate_brats2020.py evaluate \
  --run-dir results/brats2020/segmamba-baseline
```

默认结果位于运行目录的 `evaluation/val/` 或 `evaluation/test/`，包含 `summary.json` 和 `per_patient.csv`。报告包含 WT、TC、ET 的分割指标、整体宏平均、非空 ET 的 Dice、空 ET 病例误报数和误报率。效率报告记录参数量、权重字节数、推理峰值显存和整卷推理时间（秒/例）。用首例整卷预热，计时包含滑窗、设备传输和标签图生成，排除文件读写和指标计算。训练 GPU 小时按已完成轮次累计，包含验证与 checkpoint 写入。旧记录缺少完整计时字段时，GPU 小时留空。

对两份独立评价报告做逐患者配对分析，默认以固定种子进行 10,000 次 bootstrap。

```bash
python evaluate_brats2020.py compare \
  --baseline results/brats2020/segmamba-baseline/evaluation/val \
  --candidate results/brats2020/segmamba-candidate/evaluation/val \
  --output-dir results/brats2020/paired-val
```

`comparison.json` 输出候选模型减去基线的 Mean Dice 差值（百分点）、Mean HD95 差值（mm）和 95% 区间。另附 ET 分组结果及 `paired_patients.csv`。报告会标明两次效率实测的配置是否一致。

### 项目测试与历史脚本

项目回归测试保存在 `tests/`。在已安装项目依赖的环境中运行 `python -m pytest -q`；`pytest.ini` 将默认收集范围限定为该目录，第三方 Mamba、causal-conv1d 的 CUDA 测试按需指定路径单独运行。`test_scale_lightweight.py` 检查配置、严格父权重加载和冻结旁路，`test_et_refinement.py` 检查候选区与空候选反传；结构测试用 Identity 替代 CUDA Mamba，不能代替真实 GPU 推理验证。

`0_inference.py` 至 `5_compute_metrics.py` 来自原始仓库示例，下面的流程使用 BraTS 2023 文件结构。当前两年实验使用 `train_brats2020.py` / `train_brats2021.py` 和对应评估入口。`audit_et_*.py` 与科研文档中的分析脚本保留用于复核历史实验，不属于临时调试文件。

### Data downloading 

Data is from [https://arxiv.org/abs/2305.17033](https://arxiv.org/abs/2305.17033)

Download from Baidu Disk  [https://pan.baidu.com/s/1C0FUHdDtWNaYWLtDDP9TnA?pwd=ty22提取码ty22](https://pan.baidu.com/s/1C0FUHdDtWNaYWLtDDP9TnA?pwd=ty22) 

Download from OneDrive [https://hkustgz-my.sharepoint.com/:f:/g/personal/zxing565_connect_hkust-gz_edu_cn/EqqaINbHRxREuIj0XGicY2EBv8hjwEFKgFOhF_Ub0mvENw?e=yTpE9B](https://hkustgz-my.sharepoint.com/:f:/g/personal/zxing565_connect_hkust-gz_edu_cn/EqqaINbHRxREuIj0XGicY2EBv8hjwEFKgFOhF_Ub0mvENw?e=yTpE9B)

### Preprocessing
In my setting, the data directory of BraTS2023 is : "./data/raw_data/BraTS2023/ASNR-MICCAI-BraTS2023-GLI-Challenge-TrainingData/"

First, we need to run the rename process.

```bash 
python 1_rename_mri_data.py
```

Then, we need to run the pre-processing code to do resample, normalization, and crop processes.

```bash
python 2_preprocessing_mri.py
```

After pre-processing, the data structure will be in this format:

![](images/data_structure.jpg)
### Training 

When the pre-processing process is done, we can train our model.

We mainly use the pre-processde data from last step: **data_dir = "./data/fullres/train"**


```bash 
python 3_train.py
```

The training logs and checkpoints are saved in:
**logdir = f"./logs/segmamba"**




### Inference 

When we have trained our models, we can inference all the data in testing set.

```bash 
python 4_predict.py
```

When this process is done, the prediction cases will be put in this path:
**save_path = "./prediction_results/segmamba"**

### Metrics computation
We can obtain the Dice score and HD95 on each segmentation target (WT, TC, ET for BraTS2023 dataset) using this code:

```bash
python 5_compute_metrics.py --pred_name="segmamba"
```



## Acknowledgement
Many thanks for these repos for their great contribution!

[https://github.com/MIC-DKFZ/nnUNet](https://github.com/MIC-DKFZ/nnUNet)

[https://github.com/Project-MONAI/MONAI](https://github.com/Project-MONAI/MONAI)

[https://github.com/hustvl/Vim](https://github.com/hustvl/Vim)

[https://github.com/bowang-lab/U-Mamba](https://github.com/bowang-lab/U-Mamba)
