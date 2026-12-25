# 补充对照组与消融实验（v1 完整，v2/v3 版本对照）

本文档记录针对主结果 **DNLW-SiLU+（v1）** 缺失的对照组与消融实验（E1–E9，已完成），以及后续版本相对前一版的改进对照：**DNLW-PReLU+（v2）** 的两步改进（v1.5、v2）与 **DNLW-PReLU++（v3）** 的改进（v3），版本对照均 3 seeds。

统一协议：ResNet-34 从零训练；相同数据划分/分辨率/增强（RandomCrop + Flip + ImageNet Normalize + Cutout(1,16)）、AdamW lr=1e-3 + cosine、wd=5e-4、AMP fp16。数据集预设：CIFAR10（30ep，bs128，32px）、CIFAR100（30ep，bs128，32px）、Flowers102（50ep，bs32，128px）、Food101（15ep，bs256，64px）。

## 1. v1（DNLW-SiLU+）实验清单与完成状态

**表 1　v1 补充实验清单、代码名、目的、seeds 与完成状态**

| 编号 | 实验 | 代码名 | 目的 | seeds | 状态 |
|---|---|---|---|---|---|
| E1 | 纯 DNLW-SiLU（补齐 43/44） | `DNLWSiLU` | 量化 ReLU 跳连贡献 | 42/43/44 | 已完成 |
| E2 | 无归一化的 SiLU + ReLU 跳连对照 | `SiLUPlusReLU` | 排除“只加 skip/参数”的解释 | 42/43/44 | 已完成 |
| E3 | 现有强基线 GELU、Mish | `gelu`、`mish` | 补齐主流激活函数横向对比 | 42/43/44 | 已完成 |
| E4 | 固定池权重 w ≡ 1 | `DNPlusReLU` | 隔离可学习侧抑制权重 w 的贡献 | 42/43/44 | 已完成 |
| E5 | 去掉通道增益 γ | `DNLWPlusNoGamma` | 检验 γ 必要性 | 42（快速消融） | 已完成 |
| E6 | 固定跳连系数 α = 1 | `DNLWPlusFixAlpha` | 检验可学习 α 必要性 | 42（快速消融） | 已完成 |
| E7 | L1 分母替代 L2 | `DNLWPlusL1` | 检验能量范数选择 | 42（快速消融） | 已完成 |
| E8 | 组内 8 通道归一化替代全局 | `DNLWPlusGroup` | 检验全局通道竞争是否关键 | 42（快速消融） | 已完成 |
| E9 | 参数对照 PReLU（+7,616） | `prelu` | 排除仅靠增加参数 | 42/43/44 | 已完成 |

## 2. v1 主对照结果

**表 2　v1 主对照结果（3 seeds 均值 ± 标准差，%）**

| 激活函数 | CIFAR10 | CIFAR100 | Flowers102 | Food101 | 四数据集平均 |
|---|---:|---:|---:|---:|---:|
| ReLU | 84.11 ± 0.15 | 53.30 ± 0.73 | 53.88 ± 0.60 | 50.15 ± 0.26 | 60.36 |
| SiLU / Swish | 84.25 ± 0.55 | 54.01 ± 0.42 | 51.09 ± 0.17 | 48.34 ± 0.82 | 59.42 |
| GELU | **84.80 ± 0.39** | 54.46 ± 0.51 | 53.86 ± 0.54 | 49.74 ± 0.93 | 60.72 |
| Mish | 84.52 ± 0.11 | 55.04 ± 0.20 | 54.61 ± 1.44 | **51.08 ± 0.23** | 61.31 |
| PReLU（参数对照 +7,616） | 84.47 ± 0.28 | 55.46 ± 0.26 | 53.98 ± 0.41 | 51.01 ± 0.12 | 61.23 |
| E2：SiLU + ReLU skip（无归一化） | 80.20 ± 0.47 | 49.99 ± 0.16 | 55.36 ± 0.41 | 48.68 ± 0.29 | 58.56 |
| E1：纯 DNLW-SiLU（无 skip） | 84.77 ± 0.43 | 54.65 ± 0.31 | 46.37 ± 0.97 | 49.45 ± 0.20 | 58.81 |
| E4：固定 w ≡ 1 + ReLU skip（`DNPlusReLU`） | 84.69 ± 0.21 | **56.57 ± 0.22** | 56.75 ± 0.97 | 50.20 ± 0.27 | 62.05 |
| **DNLW-SiLU+（v1）** | 84.77 ± 0.17 | 56.52 ± 0.22 | **57.15 ± 1.10** | 50.23 ± 0.32 | 62.17 |

组件消融（E5–E8）固定 seed42 快速对比各组件，结果见表 3：

**表 3　v1 的 E5–E8 组件消融结果（seed 42，%）**

| 变体 | CIFAR10 | CIFAR100 | Flowers102 | Food101 | 四数据集平均 | 与 v1（seed42）差 |
|---|---:|---:|---:|---:|---:|---:|
| DNLW-SiLU+（参考） | 84.60 | 56.30 | 55.90 | 49.95 | 61.69 | — |
| E5：γ ≡ 1（`NoGamma`） | 84.53 | 56.52 | 56.77 | 50.20 | 62.01 | +0.32 |
| E6：α ≡ 1（`FixAlpha`） | 84.99 | 56.36 | 56.64 | 50.58 | 62.14 | +0.45 |
| E7：L1 分母 | 83.63 | 56.12 | 57.55 | 50.47 | 61.94 | +0.25 |
| E8：组内 8 通道归一化 | 82.55 | 52.70 | 55.07 | 47.27 | 59.40 | -2.29 |

## 3. v2 / v3 版本演进对照（3 seeds）

从 v1 到最终版 v3 的三步改动均在完全相同的四数据集协议下做了 3-seed 复验：

- **v1 → v1.5（E10）**：把可学习 ReLU 跳连换成可学习 PReLU 跳连（负斜率 s_i 可学习、初值 0.5；即 `DNLWPlusPReLUSkip05`，令 β ≡ 1）；
- **v1.5 → v2（E11）**：加入可学习 SiLU 锐度 β_i（`DNLWBetaPReLUSkip`）；
- **v2 → v3（E12，最终方案）**：分母能量池加入原始通道能量 v_j·x_j²（v_j = softplus(ṽ_j) 可学习、初值 0.25），并新增可学习逐通道线性残差 ρ_i·x_i（初值 0）（`DNRawEnergyLinearSkip`，别名 `DNLW-PReLU++`）：
  - f_i(x) = γ_i·φ_i(x)/d(x) + α_i·PReLU_{s_i}(x_i) + ρ_i·x_i，
  - φ_i(x) = x_i·σ(β_i·x_i)，d(x) = √(ε + (1/C)·∑_j [w_j·φ_j(x)² + v_j·x_j²])。

**表 4　v1 → v1.5 → v2 → v3 版本演进（3 seeds 均值，%）**

| 版本 | CIFAR10 | CIFAR100 | Flowers102 | Food101 | 四数据集平均 | 相对上一版的逐数据集变化（pp） |
|---|---:|---:|---:|---:|---:|---|
| v1：DNLW-SiLU+ | 84.77 | 56.52 | 57.15 | 50.23 | 62.17 | — |
| v1.5：DNLW-PReLU（β ≡ 1，E10） | 84.89 | **57.17** | 57.74 | **51.16** | 62.74 | +0.11 / +0.64 / +0.59 / +0.93，平均 +0.57 |
| v2：DNLW-PReLU+（E11） | 85.18 | 57.11 | 57.93 | 51.13 | 62.84 | +0.29 / -0.05 / +0.18 / -0.04，平均 +0.10 |
| **v3：DNLW-PReLU++（E12，最终）** | **85.39** | **57.50** | **58.11** | **51.51** | **63.12** | +0.21 / +0.38 / +0.18 / +0.38，平均 +0.29 |

说明：

- v3 的组件拆分目前只有 **seed42 单 seed 筛选**（未纳入 3-seed 正式对照）：仅加入原始能量池（`DNRawEnergyPReLU`）时 CIFAR10 85.11 / Food101 51.86（v2 参考 84.97 / 51.10）；仅加入线性残差（`DNLinearSkip`）时 85.13 / 51.12；两者合并（v3）seed42 筛选 85.34 / 51.93，正式 3-seed 实验 seed42 为 85.32 / 51.74（差异属单 run 波动）。原始能量池是主要增益来源，线性残差主要贡献于 CIFAR10；两者完整的 3-seed 逐项消融留待补做。
- 同轮 seed42 筛选还比较了局部空间池化归一化（3×3 能量池 84.93 / 50.80，5×5 84.59 / 50.96）、归一化幂次 0.25（84.56 / 50.13）、可学习幂次（85.12 / 51.01）、拆分正负跳连权重（84.85 / 51.33 等变体），均未同时超过 v3。
- 在版本定稿前的单 seed 筛选中还比较过其他负斜率初值、DN-Mish、DN-GELU、Mish/GELU 跳连、MoA、SplitSkip、Mixture base 等候选，最终保留 v3 结构；这些探索未全部纳入 3-seed 正式对照，相关实现保留在 `src/novel_activations.py`。

## 4. 结论（对照实验说明了什么）

1. **v1 对照有效性**：E2“SiLU + 可学习 ReLU 跳连、不做归一化”平均 58.56%，低于 ReLU/SiLU；E1 纯 DNLW-SiLU 平均 58.81%，在 Flowers102（46.37%）大幅退化 → 提升不是单纯来自跳连或参数，归一化与跳连需协同。
2. **v3 相对现有基线全面第一**：DNLW-PReLU++ 四数据集平均 63.12% 为所有对比对象最高，高于 Mish 61.31%（+1.81pp）、PReLU 61.23%（+1.90pp）、GELU 60.72%（+2.41pp）、ReLU 60.36%（+2.77pp）、SiLU 59.42%（+3.71pp）；4/4 数据集均值均第一：CIFAR10 +0.59pp（vs GELU）、CIFAR100 +2.04pp（vs PReLU）、Flowers102 +3.50pp（vs Mish）、Food101 +0.43pp（vs Mish）。
3. **v2/v3 内部改进来源**：v1→v1.5 的可学习 PReLU 跳连带来四数据集全提升（平均 +0.57pp），是主要增益；v1.5→v2 的可学习 β 只带来局部小幅增益（平均 +0.10pp）；v2→v3 的原始能量池 + 线性残差带来四数据集全提升（平均 +0.29pp），并把最弱数据集 Food101 的领先从 +0.05pp 扩大到 +0.43pp。
4. **可学习侧抑制权重 w、增益 γ、系数 α 的独立贡献有限**：E4 固定 w ≡ 1 平均 62.05%，与 v1 62.17% 仅差 0.12pp；seed42 下 NoGamma（62.01）、FixAlpha（62.14）、L1（61.94）与 v1（61.69）差异在 ±0.45pp 内且方向混杂（L1 在 CIFAR10 -0.97pp、Flowers +1.65pp）。v3 中 w、v、γ、α、s、ρ、β 的各项独立贡献尚未逐项做 3-seed 消融。
5. **全局通道竞争是关键**：E8 组内 8 通道归一化平均 59.40%，比 v1（seed42 61.69）低 2.29pp；seed42 筛选的 3×3 局部空间池化同样不如全局通道池 → 归一化池必须覆盖全部通道。
6. **仍需保留的边界**：Food101 相对 Mish +0.43pp、CIFAR10 相对 GELU +0.59pp（稳定但中等幅度）；v3 的组件 3-seed 消融、v2 上 γ、w、α、β、s 的逐项 3-seed 消融尚未补齐，E5–E8 仅针对 v1 的 seed42。

## 5. 复现

统一复现命令与结果文件：

```bash
# v3 最终方案（4 数据集 × 3 seeds = 12 run）
./scripts/gpu_run.sh multidataset_bench.py \
  --datasets CIFAR10,CIFAR100,Flowers102,Food101 \
  --activations DNRawEnergyLinearSkip --seeds 42,43,44 --tag final_v3

# 现有 5 个标准基线
./scripts/gpu_run.sh multidataset_bench.py \
  --datasets CIFAR10,CIFAR100,Flowers102,Food101 \
  --activations relu,silu,gelu,mish,prelu --seeds 42,43,44 --tag baselines

# v2（Beta-PReLU+ skip）
./scripts/gpu_run.sh multidataset_bench.py \
  --datasets CIFAR10,CIFAR100,Flowers102,Food101 \
  --activations DNLWBetaPReLUSkip --seeds 42,43,44 --tag final_v2

# v1.5（PReLU skip，无 beta）
./scripts/gpu_run.sh multidataset_bench.py \
  --datasets CIFAR10,CIFAR100,Flowers102,Food101 \
  --activations DNLWPlusPReLUSkip05 --seeds 42,43,44 --tag ablation_prelu

# v1 主对照（3 seeds）
./scripts/gpu_run.sh multidataset_bench.py \
  --datasets CIFAR10,CIFAR100,Flowers102,Food101 \
  --activations DNLWPlusReLU,DNLWSiLU,SiLUPlusReLU,DNPlusReLU --seeds 42,43,44 --tag ablation_v1

# v3 组件 seed42 筛选（可选）
./scripts/gpu_run.sh multidataset_bench.py \
  --datasets CIFAR10,Food101 --activations DNRawEnergyPReLU,DNLinearSkip,DNRawEnergyLinearSkip --seeds 42 --tag v3_screen

# 其余 seed42 消融：DNLWPlusNoGamma,DNLWPlusFixAlpha,DNLWPlusL1,DNLWPlusGroup
```

- 最终汇总：`src/novel_results/multi4ds_summary.csv`（16 个变体、64 条记录）
- 逐 run 原始记录：`src/novel_results/final_runs.jsonl`（160 条）

## 6. 后续扩展（不属于本轮对照）

100+ epoch 长训、ImageNet/更多骨干、Food101 更高分辨率、额外 seeds（45/46）、v3 各组件的逐项 3-seed 消融、v2 各组件在 v3 框架下的复核、学习率敏感性扫描、学到的 w_c / v_c / β_c / s_c / ρ_c 分布可视化。
