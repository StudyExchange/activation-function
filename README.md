# activation-function

本项目研究**高维（跨通道向量值）激活函数**，在相同网络结构、相同数据集、相同训练配置下与 ReLU、SiLU/Swish 等现有标量激活函数做控制变量对比。

当前主推且已验证的方案为 **DNLW-SiLU+**（高维除法归一化 + 可学习侧抑制权重 + 可学习 ReLU 跳连）。

## 1. 核心结果

统一设置：ResNet-34 从零训练，相同数据划分、输入分辨率、数据增强、优化器与学习率调度，**唯一变量是激活函数**；每个配置 3 个随机种子（42/43/44），指标为 test accuracy 均值 ± 样本标准差（%）。

| 激活函数 | CIFAR10 | CIFAR100 | Flowers102 | Food101 | 四数据集平均 |
|---|---:|---:|---:|---:|---:|
| ReLU（原网络基线） | 84.11 ± 0.15 | 53.30 ± 0.73 | 53.88 ± 0.60 | 50.15 ± 0.26 | 60.36 |
| SiLU / Swish（现有强基线） | 84.25 ± 0.55 | 54.01 ± 0.42 | 51.09 ± 0.17 | 48.34 ± 0.82 | 59.42 |
| **DNLW-SiLU+（提出）** | **84.77 ± 0.17** | **56.52 ± 0.22** | **57.15 ± 1.10** | **50.23 ± 0.32** | **62.17** |

**结论**

- 相对 ReLU：CIFAR10 **+0.66pp**、CIFAR100 **+3.22pp**、Flowers102 **+3.27pp**、Food101 **+0.08pp**（标准差内持平）；3/4 数据集提升，四数据集平均 **+1.81pp**。
- 相对 SiLU：**4/4 数据集全部提升**（+0.52 / +2.51 / +6.06 / +1.89pp），四数据集平均 **+2.75pp**。
- 参数量仅增加 22,848（+0.107%）；训练耗时约为 ReLU/SiLU 的 1.8–2.0 倍。
- 边界：结论限于 ResNet-34、上述 4 个数据集与当前中短程训练设置（未做 100+ epoch、ImageNet/更多骨干与学习率搜索）；提升稳定但不是数量级，也不宣称全面 SOTA。

## 2. 方法：DNLW-SiLU+ / DNLW-SiLU

记 $x\in\mathbb{R}^{C}$ 为同一空间位置的通道向量，$\phi(x_i)=\mathrm{SiLU}(x_i)=x_i\sigma(x_i)$，$w_j=\operatorname{softplus}(\tilde w_j)$：

$$
d(x)=\sqrt{\epsilon+\frac{1}{C}\sum_{j=1}^{C} w_j\,\phi(x_j)^2},\qquad
f_i(x)=\gamma_i\,\frac{\phi(x_i)}{d(x)}+\alpha_i\,\mathrm{ReLU}(x_i)
$$

- $\tilde w,\gamma,\alpha\in\mathbb{R}^{C}$ 为每个激活模块独立可学习参数，初始 $w=\gamma=\alpha=1$，$\epsilon=10^{-5}$。
- 第一项是“可学习侧抑制权重的跨通道除法归一化 SiLU”，去掉 $\alpha$ 项即消融版 **DNLW-SiLU**；第二项是可学习 ReLU 跳连，用于在细粒度小样本任务上保留通道幅值信息。
- 每个激活模块增加 $3C$ 个参数，ResNet-34 整网 $21{,}289{,}802 \to 21{,}312{,}650$（+22,848，+0.107%）；计算只是逐空间位置的通道均值与平方根，无额外矩阵乘。
- 代码命名：最终方案 `DNLWPlusReLU`，消融版 `DNLWSiLU`，均位于 `src/novel_activations.py`。

**消融（seed 42）**

| 模型 | CIFAR10 | CIFAR100 | Flowers102 | Food101 |
|---|---:|---:|---:|---:|
| 纯 DNLW-SiLU（$\alpha\equiv0$） | 84.32 | 54.36 | 45.76 | 49.65 |
| **DNLW-SiLU+（含可学习 ReLU 跳连）** | **84.60** | **56.30** | **55.90** | **49.95** |

纯归一化版本在细粒度小样本 Flowers102 上明显退化；加入可学习 ReLU 跳连后恢复并提升（+10.14pp），其余数据集也一致小幅提升，因此最终采用 DNLW-SiLU+。

## 3. 实验设置

所有对比对象共享完全相同的网络、数据划分、输入分辨率、增强、优化器、学习率调度、epoch 数与随机种子：

| 数据集 | 训练 / 测试 | 输入分辨率 | epochs | batch | 优化器 / 调度 | seeds |
|---|---|---:|---:|---:|---|---|
| CIFAR10 | 50,000 / 10,000 | 32×32 | 30 | 128 | AdamW lr=1e-3，cosine，wd=5e-4 | 42 / 43 / 44 |
| CIFAR100 | 50,000 / 10,000 | 32×32 | 30 | 128 | 同上 | 42 / 43 / 44 |
| Flowers102 | 2,040（train+val）/ 6,149 | 128×128 | 50 | 32 | 同上 | 42 / 43 / 44 |
| Food101 | 75,750 / 25,250 | 64×64 | 15 | 256 | 同上 | 42 / 43 / 44 |

- 骨干：ResNet-34 从零训练（标准 7×7 stem），AMP fp16，CrossEntropy。
- 增强：RandomCrop + RandomHorizontalFlip + ImageNet 归一化 + Cutout(1,16)（在 GPU 上以同一实现完成）。
- 数据：CIFAR10/100 直接读取本地 python batches；Flowers102 按 train+val=2040 训练、test=6149 测试；Flowers102 与 Food101 先由 `src/prepare_datasets.py` 预缓存为 136×136 / 72×72 uint8，训练随机裁 128/64，测试中心裁 128/64。
- 每组 3 个 seed，汇报训练全程最高 test accuracy 的均值 ± 样本标准差；逐 seed 数值见 `src/novel_results/multi4ds_summary.csv`（`seed_values` 列）。

## 4. 结果分析与局限

- 优势来自三个部分：跨通道能量归一化稳定了通道尺度并形成软竞争；可学习侧抑制权重让网络自适应调节参与归一化的通道；ReLU 跳连恢复被归一化压掉的幅值信息，在 Flowers102 这类细粒度小样本任务上尤其关键。
- 提升是稳定但中等幅度：相对 ReLU 平均 +1.81pp、相对 SiLU 平均 +2.75pp；Food101 上相对 ReLU 仅 +0.08pp（标准差内持平）。
- 代价：参数 +0.107%，训练耗时约 1.8–2.0 倍。
- 局限：仅 ResNet-34 从零训练；训练为中短程设置（CIFAR 30 epoch、Flowers 50 epoch、Food101 15 epoch；Food101 64px / Flowers 128px）；未做 100–200 epoch、ImageNet/更多骨干、学习率搜索；3 seeds 统计有限。
- 尚未完成：$\alpha,\gamma,w$ 各自必要性的系统消融、L2 vs L1 分母、与 LayerNorm/GroupNorm 的冗余性、学到的 $w_c$/$\alpha_c$ 分布可视化。
- 新激活带按通道参数（需要 `num_channels`），尚未接入旧脚本 `src/main_dataset_model.py` 的 `get_activation_fun()`；当前通过 `src/multidataset_bench.py` 使用。
- `src/` 下早期探索脚本与 notebook 仅作历史留存，不参与本文档结论。

## 5. 文档与文件

| 文件 | 说明 |
|---|---|
| `docs/new-activation-research.md` | 最终研究报告：方法、受控协议、逐 seed 结果、消融、局限与复现 |
| `docs/activation-functions.md` | 当前使用的激活函数清单：公式、出处、源码位置、对应结果 |
| `docs/activation-function-survey.md` | 行业激活函数调研（50 项：名称 / 公式 / 论文出处） |
| `src/novel_activations.py` | 激活函数实现（最终方案 `DNLWPlusReLU`、消融版 `DNLWSiLU` 及实验候选） |
| `src/multidataset_bench.py` | 四数据集统一基准（ResNet-34 + 本地数据管线 + GPU 增强） |
| `src/prepare_datasets.py` | Flowers102 / Food101 图像缓存预处理 |
| `src/novel_results/multi4ds_summary.csv` | 最终四数据集 3-seed 汇总结果 |
| `src/novel_results/final_runs.jsonl` | 最终实验逐 run 原始记录（40 条） |
| `scripts/gpu_run.sh` | 本机 GPU 容器运行封装 |
| `data/` | 数据集目录（未入库）：`cifar-10-batches-py/`、`cifar-100-python/`、`flowers-102/`、`food-101/`；缓存写入 `data/cache/` |

## 6. 环境与复现

当前环境为 Python 3.13 + PyTorch 2.10.0+cu126（GPU：RTX 4090 D，24GB），不依赖 torchvision；预处理额外需要 Pillow 与 SciPy。

```bash
# 1) 生成 Flowers102 / Food101 缓存（约 30 秒；输出到 data/cache/）
./scripts/gpu_run.sh prepare_datasets.py all

# 2) 复现四数据集 3-seed 实验（36 个 run，约 1.3–1.5 小时）
./scripts/gpu_run.sh multidataset_bench.py \
  --datasets CIFAR10,CIFAR100,Flowers102,Food101 \
  --activations relu,silu,DNLWPlusReLU --seeds 42,43,44 --tag final_3seed

# 3)（可选）只跑消融版 DNLW-SiLU（seed 42），用于对照
./scripts/gpu_run.sh multidataset_bench.py \
  --datasets CIFAR10,CIFAR100,Flowers102,Food101 \
  --activations relu,silu,DNLWSiLU --seeds 42 --tag ablation
```

- 单 run 耗时（RTX 4090 D）：CIFAR10/100 约 85–170s，Flowers102 约 42–98s，Food101 约 67–144s，取决于激活函数。
- 新增结果文件会写入 `src/novel_results/{tag}.jsonl`；最终结果已整理为 `multi4ds_summary.csv` 与 `final_runs.jsonl`。
