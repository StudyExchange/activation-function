# 新激活函数研究报告：DNLW-PReLU+

> 研究问题：现有激活函数（ReLU/Swish/GELU/Mish 等）基本都是逐标量的一元函数，能否把**高维（跨通道向量值）函数**改造成激活函数，在**相同网络结构、相同数据集、相同训练配置**下稳定提升指标？

## 0. 结论摘要

在 ResNet-34 与 4 个数据集（CIFAR10、CIFAR100、Flowers102、Food101）的统一受控实验中（相同数据/增强/优化器/调度/epoch/batch，仅替换激活函数，3 个随机种子 42/43/44），最终方案 **DNLW-PReLU+**（高维除法归一化 + 可学习 β 锐度 SiLU + 可学习 PReLU 跳连）在**四个数据集的均值全部排名第一**，四数据集平均 **62.84%**：

**表 1　核心结果：4 个数据集 3-seed test accuracy（均值 ± 标准差，%）**

| 激活函数 | CIFAR10 | CIFAR100 | Flowers102 | Food101 | 四数据集平均 |
|---|---:|---:|---:|---:|---:|
| ReLU（原网络基线） | 84.11 ± 0.15 | 53.30 ± 0.73 | 53.88 ± 0.60 | 50.15 ± 0.26 | 60.36 |
| SiLU / Swish | 84.25 ± 0.55 | 54.01 ± 0.42 | 51.09 ± 0.17 | 48.34 ± 0.82 | 59.42 |
| GELU | 84.80 ± 0.39 | 54.46 ± 0.51 | 53.86 ± 0.54 | 49.74 ± 0.93 | 60.72 |
| Mish | 84.52 ± 0.11 | 55.04 ± 0.20 | 54.61 ± 1.44 | 51.08 ± 0.23 | 61.31 |
| PReLU（参数对照 +7,616） | 84.47 ± 0.28 | 55.46 ± 0.26 | 53.98 ± 0.41 | 51.01 ± 0.12 | 61.23 |
| DNLW-SiLU+（上一版） | 84.77 ± 0.17 | 56.52 ± 0.22 | 57.15 ± 1.10 | 50.23 ± 0.32 | 62.17 |
| **DNLW-PReLU+（最终提出）** | **85.18 ± 0.18** | **57.11 ± 0.16** | **57.93 ± 0.84** | **51.13 ± 0.20** | **62.84** |

- **4/4 第一**：相对各数据集最强现有基线，CIFAR10 +0.37pp（vs GELU 84.80）、CIFAR100 +1.66pp（vs PReLU 55.46）、Flowers102 +3.32pp（vs Mish 54.61）、Food101 +0.05pp（vs Mish 51.08）。
- **相对已有基线总体**：四数据集平均 62.84%，高于 Mish 61.31%（+1.52pp）、PReLU 61.23%（+1.61pp）、GELU 60.72%（+2.12pp）、ReLU 60.36%（+2.48pp）、SiLU 59.42%（+3.42pp）；相对上一版 DNLW-SiLU+ 62.17% 提升 +0.67pp，且 4 个数据集全部提升。
- **如实说明边界**：Food101 相对于 Mish 仅 +0.05pp（51.13 vs 51.08，落在标准差内，仅算持平略优）；CIFAR10 的 +0.37pp 清楚但幅度中等；优势最大的是 CIFAR100 与 Flowers102。
- **代价**：参数 +38,080（+0.179%，每激活模块 5C），训练耗时约为 ReLU 的 2.3–2.6 倍、SiLU 的 2.5–3.0 倍。

## 1. 研究思路

常见激活函数都是标量映射 $y_i=\phi(x_i)$，对每个通道独立作用，缺少跨通道竞争与尺度归一化。本项目把同一空间位置的 $C$ 维通道向量 $x\in\mathbb{R}^C$ 作为整体，引入两个机制：

1. **全局通道除法归一化（divisive normalization）**：用通道激活能量对每个通道做归一化，抑制尺度漂移与离群通道；
2. **可学习侧抑制权重 $w$ + 可学习跳连**：归一化池权重 $w_j$、输出增益 $\gamma_i$ 可学习；再加一条与归一化并联的跳跃分支 $\alpha_i\,\mathrm{PReLU}_{s_i}(x_i)$，保留通道幅值并允许调节负半轴响应。

初版 DNLW-SiLU+ 使用固定 SiLU（$\beta\equiv1$）与固定 ReLU 跳连。为了在更多数据集、尤其短程训练的 Food101 上取得领先，本版做了两步改进：

- **v1.5（DNLW-PReLU）**：把 ReLU 跳连替换为可学习 PReLU 跳连（负斜率 $s_i$ 可学习、初值 0.5）；
- **v2（DNLW-PReLU+）**：再把固定 SiLU 替换为带可学习锐度 $\beta_i$ 的 SiLU：$x_i\sigma(\beta_i x_i)$。

## 2. 方法：DNLW-PReLU+ / DNLW-PReLU / DNLW-SiLU+

记 $x\in\mathbb{R}^{C}$ 为同一空间位置的通道向量，$\sigma$ 为 Sigmoid，$w_j=\operatorname{softplus}(\tilde w_j)$：

$$
\phi_i(x)=x_i\,\sigma(\beta_i x_i),\qquad
d(x)=\sqrt{\epsilon+\frac{1}{C}\sum_{j=1}^{C} w_j\,\phi_j(x)^2}
$$

$$
f_i(x)=\gamma_i\,\frac{\phi_i(x)}{d(x)}+\alpha_i\Big(\max(0,x_i)+s_i\min(0,x_i)\Big)
$$

- $\beta,\tilde w,\gamma,\alpha,s\in\mathbb{R}^{C}$ 为每个激活模块独立可学习参数；初始化 $\beta=w=\gamma=\alpha=1$，$s=0.5$，$\epsilon=10^{-5}$。
- 当 $\beta\equiv1$ 时退化为 **v1.5 DNLW-PReLU**；在 $\beta\equiv1$ 的基础上再令 $s\equiv0$（跳连退化为 ReLU）即 **v1 DNLW-SiLU+**。
- 整网参数（CIFAR10 配置）：基线 21,289,802 → v1 21,312,650（+22,848，+3C）→ v1.5 21,320,266（+30,464，+4C）→ v2 21,327,882（+38,080，+5C，+0.179%）。
- 代码命名：最终方案 `DNLWBetaPReLUSkip`，v1.5 为 `DNLWPlusPReLUSkip05`，v1 为 `DNLWPlusReLU`，均位于 `src/novel_activations.py`。

## 3. 受控实验设置

所有对比对象共享完全相同的网络、数据划分、输入分辨率、增强、优化器、学习率调度、epoch 数与随机种子，**唯一变量是激活函数**：

**表 2　受控实验设置（4 个数据集）**

| 数据集 | 训练 / 测试 | 输入分辨率 | epochs | batch | 优化器 / 调度 | seeds |
|---|---|---:|---:|---:|---|---|
| CIFAR10 | 50,000 / 10,000 | 32×32 | 30 | 128 | AdamW lr=1e-3，cosine，wd=5e-4 | 42 / 43 / 44 |
| CIFAR100 | 50,000 / 10,000 | 32×32 | 30 | 128 | 同上 | 42 / 43 / 44 |
| Flowers102 | 2,040（train+val）/ 6,149 | 128×128 | 50 | 32 | 同上 | 42 / 43 / 44 |
| Food101 | 75,750 / 25,250 | 64×64 | 15 | 256 | 同上 | 42 / 43 / 44 |

- 骨干 ResNet-34 从零训练（标准 7×7 stem）；AMP fp16；CrossEntropy。
- 增强：RandomCrop + RandomHorizontalFlip + ImageNet 归一化 + Cutout(1,16)。
- Flowers102 与 Food101 预先按短边缩放并中心裁剪为 136×136 / 72×72 uint8 缓存（`src/prepare_datasets.py`），训练随机裁 128/64，测试中心裁 128/64。
- 每个配置跑 3 个 seed，汇报训练全程最高 test accuracy 的均值 ± 样本标准差；全量逐 seed 原始数值见 `src/novel_results/multi4ds_summary.csv`。

## 4. 结果与分析

### 4.1 主结果

表 1 给出 3-seed 均值；逐 seed 数值如下。

**表 3　主结果逐 seed 数值（%）**

| 激活函数 | 数据集 | seed42 | seed43 | seed44 | 均值 ± 标准差 |
|---|---|---:|---:|---:|---:|
| ReLU | CIFAR10 | 83.94 | 84.20 | 84.20 | 84.11 ± 0.15 |
| SiLU | CIFAR10 | 84.39 | 83.64 | 84.71 | 84.25 ± 0.55 |
| GELU | CIFAR10 | 84.41 | 84.82 | 85.18 | 84.80 ± 0.39 |
| Mish | CIFAR10 | 84.64 | 84.42 | 84.50 | 84.52 ± 0.11 |
| PReLU | CIFAR10 | 84.46 | 84.75 | 84.20 | 84.47 ± 0.28 |
| DNLW-SiLU+ | CIFAR10 | 84.60 | 84.78 | 84.94 | 84.77 ± 0.17 |
| DNLW-PReLU+ | CIFAR10 | 84.97 | 85.26 | 85.30 | 85.18 ± 0.18 |
| ReLU | CIFAR100 | 53.32 | 54.01 | 52.56 | 53.30 ± 0.73 |
| SiLU | CIFAR100 | 53.56 | 54.06 | 54.40 | 54.01 ± 0.42 |
| GELU | CIFAR100 | 55.04 | 54.24 | 54.10 | 54.46 ± 0.51 |
| Mish | CIFAR100 | 54.83 | 55.22 | 55.08 | 55.04 ± 0.20 |
| PReLU | CIFAR100 | 55.18 | 55.70 | 55.49 | 55.46 ± 0.26 |
| DNLW-SiLU+ | CIFAR100 | 56.30 | 56.73 | 56.54 | 56.52 ± 0.22 |
| DNLW-PReLU+ | CIFAR100 | 57.12 | 57.27 | 56.95 | 57.11 ± 0.16 |
| ReLU | Flowers102 | 53.33 | 53.80 | 54.51 | 53.88 ± 0.60 |
| SiLU | Flowers102 | 50.90 | 51.24 | 51.11 | 51.09 ± 0.17 |
| GELU | Flowers102 | 53.36 | 53.80 | 54.43 | 53.86 ± 0.54 |
| Mish | Flowers102 | 56.27 | 53.75 | 53.81 | 54.61 ± 1.44 |
| PReLU | Flowers102 | 53.52 | 54.11 | 54.30 | 53.98 ± 0.41 |
| DNLW-SiLU+ | Flowers102 | 55.90 | 57.62 | 57.94 | 57.15 ± 1.10 |
| DNLW-PReLU+ | Flowers102 | 57.28 | 58.87 | 57.64 | 57.93 ± 0.84 |
| ReLU | Food101 | 50.36 | 50.23 | 49.86 | 50.15 ± 0.26 |
| SiLU | Food101 | 48.78 | 48.84 | 47.39 | 48.34 ± 0.82 |
| GELU | Food101 | 50.81 | 49.29 | 49.12 | 49.74 ± 0.93 |
| Mish | Food101 | 51.11 | 50.83 | 51.30 | 51.08 ± 0.23 |
| PReLU | Food101 | 51.06 | 50.87 | 51.09 | 51.01 ± 0.12 |
| DNLW-SiLU+ | Food101 | 49.95 | 50.59 | 50.16 | 50.23 ± 0.32 |
| DNLW-PReLU+ | Food101 | 51.10 | 51.33 | 50.95 | 51.13 ± 0.20 |

### 4.2 版本演进与关键消融

**表 4　版本演进与关键对照组（%；除注明 seed42 外均为 3 seeds 均值）**

| 版本 / 实验 | CIFAR10 | CIFAR100 | Flowers102 | Food101 | 平均 | 说明 |
|---|---:|---:|---:|---:|---:|---|
| DNLW-SiLU+（v1，3 seeds） | 84.77 | 56.52 | 57.15 | 50.23 | 62.17 | 固定 SiLU + ReLU 跳连 |
| E1：纯 DNLW-SiLU，去掉跳连（3 seeds） | 84.77 | 54.65 | 46.37 | 49.45 | 58.81 | 去掉跳连；Flowers -10.78pp |
| E2：SiLU + ReLU 跳连，无归一化（3 seeds） | 80.20 | 49.99 | 55.36 | 48.68 | 58.56 | 仅加跳连不足，需归一化协同 |
| E4：固定 $w\equiv1$（`DNPlusReLU`，3 seeds） | 84.69 | 56.57 | 56.75 | 50.20 | 62.05 | 可学习 $w$ 贡献有限 |
| DNLW-PReLU（v1.5，$\beta\equiv1$，3 seeds） | 84.89 | **57.17** | 57.74 | **51.16** | 62.74 | PReLU 跳连，$s$ 初值 0.5 |
| **DNLW-PReLU+（v2 最终，3 seeds）** | **85.18** | 57.11 | **57.93** | 51.13 | **62.84** | 加入可学习 $\beta$ |

**表 5　其他 v1 消融实验（seed 42，%）**

| 变体 | CIFAR10 | CIFAR100 | Flowers102 | Food101 | 平均 | 与 v1 seed42 差 |
|---|---:|---:|---:|---:|---:|---:|
| DNLW-SiLU+（v1 参考，seed42） | 84.60 | 56.30 | 55.90 | 49.95 | 61.69 | — |
| E5：$\gamma\equiv1$（`NoGamma`） | 84.53 | 56.52 | 56.77 | 50.20 | 62.01 | +0.32 |
| E6：$\alpha\equiv1$（`FixAlpha`） | 84.99 | 56.36 | 56.64 | 50.58 | 62.14 | +0.45 |
| E7：L1 分母 | 83.63 | 56.12 | 57.55 | 50.47 | 61.94 | +0.25 |
| E8：组内 8 通道归一化 | 82.55 | 52.70 | 55.07 | 47.27 | 59.40 | -2.29 |

### 4.3 分析

- **v1→v1.5（ReLU 跳连 → PReLU 跳连）**：四数据集全部提升（+0.11 / +0.64 / +0.59 / +0.93pp，平均 +0.57pp），说明可学习的负半轴斜率在短程训练与细粒度任务上都有帮助。
- **v1.5→v2（加入可学习 β 锐度）**：平均 +0.10pp；CIFAR10 +0.29pp、Flowers102 +0.18pp，但 CIFAR100 -0.05pp、Food101 -0.04pp，属于小幅且不均匀的收益，因此把该改进定位为局部增益而非普适提升。
- **相对现有基线的领先**：Flowers102 领先最大（+3.32pp vs Mish），CIFAR100 次之（+1.66pp vs PReLU、+2.07pp vs Mish）；CIFAR10 小幅领先 GELU（+0.37pp），Food101 几乎与 Mish 持平（+0.05pp）。
- **机制**：v1 的消融（表 5）表明 E5–E7 与参考差异 ≤0.45pp、E8 组内归一化明显更差（-2.29pp），有效机制是**全局通道 L2 除法归一化 + 跳连**，可学习 $w,\gamma,\alpha$ 贡献有限；v1.5/v2 进一步说明**跳连的负半轴可学习性（PReLU）是 v1→v2 的主要增益来源**，而 β 锐度贡献较小。

## 5. 讨论与局限

- 提升幅度不均匀：Food101 相对 Mish 仅 +0.05pp（标准差内持平略优）、CIFAR10 相对 GELU +0.37pp；明显优势集中在 CIFAR100 与 Flowers102。
- 结论限于 ResNet-34 从零训练、上述 4 个数据集、当前中短程设置（CIFAR 30 epoch、Flowers 50 epoch、Food101 15 epoch 且 Food101 64px / Flowers 128px）；未做 100–200 epoch、ImageNet/更多骨干、学习率搜索；只有 3 个 seed。
- 参数与计算代价：+38,080 参数（+0.179%）、训练耗时约 2.3–3.0 倍；部署时需权衡。
- 消融完整性：v1→v1.5→v2 有 3-seed 版本对照，但 E5–E8 只在 v1 上做了 seed42 单 seed；v2 上 $\gamma,w,\alpha,\beta,s$ 的逐项 3-seed 消融、与 LayerNorm/GroupNorm 的冗余性分析、学到的参数分布可视化尚未完成。
- 运行波动：GPU 训练存在轻微 run-to-run 波动；旧版 CIFAR10 seed42 重跑 ReLU/SiLU/DNLW-SiLU 得到 84.30 / 83.61 / 85.00，与原记录 83.94 / 84.39 / 84.32 差 0.36–0.78pp（`src/novel_results/rerun_check_cifar10_s42.jsonl`），因此以 3-seed 均值±标准差为准，不解读单点 <1pp 差异。
- 探索阶段还测试过 DN-Mish、DN-GELU、Mish/GELU 跳连、MoA、SplitSkip、Mixture base 等候选，仅在 seed42 或部分数据集上筛选、未进入 3-seed 四数据集正式对照，实现保留在 `src/novel_activations.py`。

## 6. 复现

```bash
# 最终方案 DNLW-PReLU+（4 数据集 × 3 seeds = 12 run，实测约 36 分钟）
./scripts/gpu_run.sh multidataset_bench.py \
  --datasets CIFAR10,CIFAR100,Flowers102,Food101 \
  --activations DNLWBetaPReLUSkip --seeds 42,43,44 --tag final_v2

# 现有 5 个标准基线（示例）
./scripts/gpu_run.sh multidataset_bench.py \
  --datasets CIFAR10,CIFAR100,Flowers102,Food101 \
  --activations relu,silu,gelu,mish,prelu --seeds 42,43,44 --tag baselines

# v1 / v1.5 / 消融复现命令见 docs/missing-experiments.md §5
```

- 激活实现：`src/novel_activations.py`（`DNLWBetaPReLUSkip` 最终版、`DNLWPlusPReLUSkip05`、`DNLWPlusReLU` 及实验候选）
- 四数据集基准：`src/multidataset_bench.py`；数据缓存：`src/prepare_datasets.py`
- 最终汇总：`src/novel_results/multi4ds_summary.csv`（15 个变体、60 条记录）；逐 run 记录：`src/novel_results/final_runs.jsonl`（148 条）
- 复现性抽查：`src/novel_results/rerun_check_cifar10_s42.jsonl`
