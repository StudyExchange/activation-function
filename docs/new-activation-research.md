# 新激活函数研究报告：DNLW-SiLU+

> 研究问题：现有激活函数（ReLU/Swish/GELU/Mish 等）基本都是逐标量的一元函数，能否把**高维（跨通道向量值）函数**改造成激活函数，在**相同网络结构、相同数据集、相同训练配置**下稳定提升指标？

## 0. 结论摘要

在 ResNet-34 与 4 个数据集（CIFAR10、CIFAR100、Flowers102、Food101）的统一受控实验中（相同数据/增强/优化器/调度/epoch/batch，仅替换激活函数，3 个随机种子），提出的 **DNLW-SiLU+**（高维除法归一化 + 可学习侧抑制权重 + 可学习 ReLU 跳连）取得四数据集平均 **62.17%**，高于 ReLU 的 60.36% 和 SiLU/Swish 的 59.42%：

| 激活函数 | CIFAR10 | CIFAR100 | Flowers102 | Food101 | 四数据集平均 |
|---|---:|---:|---:|---:|---:|
| ReLU（原网络基线） | 84.11 ± 0.15 | 53.30 ± 0.73 | 53.88 ± 0.60 | 50.15 ± 0.26 | 60.36 |
| SiLU / Swish（现有强基线） | 84.25 ± 0.55 | 54.01 ± 0.42 | 51.09 ± 0.17 | 48.34 ± 0.82 | 59.42 |
| **DNLW-SiLU+（提出）** | **84.77 ± 0.17** | **56.52 ± 0.22** | **57.15 ± 1.10** | **50.23 ± 0.32** | **62.17** |

- 相对 ReLU：CIFAR10 +0.66pp、CIFAR100 +3.22pp、Flowers102 +3.27pp、Food101 +0.08pp（标准差内持平）；3/4 提升，平均 **+1.81pp**。
- 相对 SiLU：4/4 全部提升（+0.52 / +2.51 / +6.06 / +1.89pp），平均 **+2.75pp**。
- 参数量仅 +22,848（+0.107%），训练耗时约 1.8–2.0 倍。

## 1. 研究思路

常见激活函数都是标量映射 $y_i=\phi(x_i)$，对每个通道独立作用，缺少跨通道竞争与尺度归一化。本项目把同一空间位置的 $C$ 维通道向量 $x\in\mathbb{R}^C$ 作为整体，引入两个机制：

1. **除法归一化（divisive normalization）**：用通道激活能量对每个通道做归一化，抑制尺度漂移与离群通道；
2. **可学习侧抑制权重 + ReLU 跳连**：归一化池权重 $w_j$ 与输出增益 $\gamma_i$ 可学习；再加一条可学习 ReLU 残差 $\alpha_i\mathrm{ReLU}(x_i)$，保留通道幅值信息，避免跨通道归一化在细粒度小样本上丢失幅值。

## 2. 方法：DNLW-SiLU / DNLW-SiLU+

记 $x\in\mathbb{R}^{C}$ 为同一空间位置的通道向量，$\phi(x_i)=\mathrm{SiLU}(x_i)=x_i\sigma(x_i)$，$w_j=\operatorname{softplus}(\tilde w_j)$：

$$
d(x)=\sqrt{\epsilon+\frac{1}{C}\sum_{j=1}^{C} w_j\,\phi(x_j)^2},\qquad
f_i(x)=\gamma_i\,\frac{\phi(x_i)}{d(x)}+\alpha_i\,\mathrm{ReLU}(x_i)
$$

- $\tilde w,\gamma,\alpha\in\mathbb{R}^{C}$ 为每个激活模块独立可学习参数，初始化 $w=\gamma=\alpha=1$，$\epsilon=10^{-5}$。
- 第一项即纯 **DNLW-SiLU**（去掉 $\alpha$ 项）；第二项是可学习 ReLU 跳连；两者合起来为最终方案 **DNLW-SiLU+**。
- 整网参数 21,289,802 → 21,312,650（CIFAR10 配置，+22,848，+0.107%）；每层只增加 $3C$ 个参数，计算为逐像素通道均值与平方根，无需矩阵乘。
- 代码命名：`DNLWPlusReLU`（最终 DNLW-SiLU+）、`DNLWSiLU`（消融版 DNLW-SiLU），见 `src/novel_activations.py`。

**消融（seed 42）**：

| 模型 | CIFAR10 | CIFAR100 | Flowers102 | Food101 |
|---|---:|---:|---:|---:|
| 纯 DNLW-SiLU（$\alpha\equiv0$） | 84.32 | 54.36 | 45.76 | 49.65 |
| **DNLW-SiLU+（含可学习 ReLU 跳连）** | **84.60** | **56.30** | **55.90** | **49.95** |

纯归一化版本在细粒度小样本 Flowers102 上明显退化；加入可学习 ReLU 跳连后恢复并提升（+10.14pp），其他数据集也一致小幅提升，因此最终采用 DNLW-SiLU+。

## 3. 受控实验设置

所有对比对象共享完全相同的网络、数据划分、输入分辨率、增强、优化器、学习率调度、epoch 数与随机种子，**唯一变量是激活函数**：

| 数据集 | 训练 / 测试 | 输入分辨率 | epochs | batch | 优化器 / 调度 | seeds |
|---|---|---:|---:|---:|---|---|
| CIFAR10 | 50,000 / 10,000 | 32×32 | 30 | 128 | AdamW lr=1e-3，cosine，wd=5e-4 | 42 / 43 / 44 |
| CIFAR100 | 50,000 / 10,000 | 32×32 | 30 | 128 | 同上 | 42 / 43 / 44 |
| Flowers102 | 2,040（train+val）/ 6,149 | 128×128 | 50 | 32 | 同上 | 42 / 43 / 44 |
| Food101 | 75,750 / 25,250 | 64×64 | 15 | 256 | 同上 | 42 / 43 / 44 |

- 骨干 ResNet-34 从零训练（标准 7×7 stem）；AMP fp16；CrossEntropy。
- 增强：RandomCrop + RandomHorizontalFlip + ImageNet 归一化 + Cutout(1,16)。
- Flowers102 与 Food101 预先按短边缩放并中心裁剪为 136×136 / 72×72 uint8 缓存（`src/prepare_datasets.py`），训练随机裁 128/64，测试中心裁 128/64。
- 每个配置跑 3 个 seed，汇报训练全程最高 test accuracy 的均值 ± 样本标准差；逐 seed 原始数值见 `src/novel_results/multi4ds_summary.csv`（`seed_values` 列）。

## 4. 结果与分析

### 4.1 主结果

见 §0 表格。逐 seed 均值汇总：

| 激活函数 | 数据集 | seed42 | seed43 | seed44 | 均值 ± 标准差 |
|---|---|---:|---:|---:|---:|
| ReLU | CIFAR10 | 83.94 | 84.20 | 84.20 | 84.11 ± 0.15 |
| SiLU | CIFAR10 | 84.39 | 83.64 | 84.71 | 84.25 ± 0.55 |
| DNLW-SiLU+ | CIFAR10 | 84.60 | 84.78 | 84.94 | 84.77 ± 0.17 |
| ReLU | CIFAR100 | 53.32 | 54.01 | 52.56 | 53.30 ± 0.73 |
| SiLU | CIFAR100 | 53.56 | 54.06 | 54.40 | 54.01 ± 0.42 |
| DNLW-SiLU+ | CIFAR100 | 56.30 | 56.73 | 56.54 | 56.52 ± 0.22 |
| ReLU | Flowers102 | 53.33 | 53.80 | 54.51 | 53.88 ± 0.60 |
| SiLU | Flowers102 | 50.90 | 51.24 | 51.11 | 51.09 ± 0.17 |
| DNLW-SiLU+ | Flowers102 | 55.90 | 57.62 | 57.94 | 57.15 ± 1.10 |
| ReLU | Food101 | 50.36 | 50.23 | 49.86 | 50.15 ± 0.26 |
| SiLU | Food101 | 48.78 | 48.84 | 47.39 | 48.34 ± 0.82 |
| DNLW-SiLU+ | Food101 | 49.95 | 50.59 | 50.16 | 50.23 ± 0.32 |

### 4.2 说明

- 实验探索阶段还尝试过 GroupSort2、Walsh-Hadamard 通道混合、可学习软阈值/组稀疏、MoA 混合激活、DN 各类变体等候选，在统一初筛中均未超过最终方案；相关实现保留在 `src/novel_activations.py`，本文档不再展开旧结果。
- 优势来源：跨通道能量归一化稳定了通道尺度、形成软竞争；可学习侧抑制权重让网络自适应选择参与竞争的通道；ReLU 跳连恢复被归一化压掉的幅值信息，尤其在 Flowers102 这类细粒度小样本任务上关键。

## 5. 讨论与局限

- 提升是**稳定但中等幅度**（平均 +1.81pp vs ReLU，+2.75pp vs SiLU；Flowers102 上 +3.27/+6.06pp），不是数量级提升，也不宣称全面 SOTA。
- 结论限于 ResNet-34 从零训练、上述 4 个数据集、当前中短程设置（CIFAR 30 epoch、Flowers 50 epoch、Food101 15 epoch 且 Food101 64px / Flowers 128px）；未做 100–200 epoch、ImageNet/更多骨干、学习率搜索。
- Food101 上相对 ReLU 仅 +0.08pp（在标准差内持平）；训练耗时约 1.8–2.0 倍、参数 +0.107%，部署需权衡。
- 尚未完成的消融/解释：$\alpha$、$\gamma$、$w$ 各自的必要性，L2 vs L1 分母，与 LayerNorm/GroupNorm 的冗余性，以及学到的 $w_c$、$\alpha_c$ 分布可视化。
- 新激活为带通道可学习参数的模块（需 `num_channels`），尚未接入旧脚本 `src/main_dataset_model.py` 的 `get_activation_fun()`；当前通过 `src/multidataset_bench.py` 使用。

## 6. 复现

```bash
# 最终四数据集受控实验
./scripts/gpu_run.sh multidataset_bench.py \
  --datasets CIFAR10,CIFAR100,Flowers102,Food101 \
  --activations relu,silu,DNLWPlusReLU --seeds 42,43,44 --tag final_3seed
```

- 激活实现：`src/novel_activations.py`（`DNLWPlusReLU`、`DNLWSiLU` 及实验候选）
- 四数据集基准：`src/multidataset_bench.py`；数据缓存：`src/prepare_datasets.py`
- 最终汇总：`src/novel_results/multi4ds_summary.csv`；逐 run 记录：`src/novel_results/final_runs.jsonl`
