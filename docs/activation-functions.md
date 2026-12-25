# 当前使用的激活函数清单与出处

本文档列出当前最终实验（四数据集受控对比）实际使用的激活函数：现有基线与参数对照、本项目最终提出的 DNLW-PReLU++（v3）、上一版 DNLW-PReLU+（v2）与 DNLW-SiLU+（v1）及其消融/对照变体。完整结果与实验设置见 [`README.md`](../README.md)、[`new-activation-research.md`](new-activation-research.md) 与 [`missing-experiments.md`](missing-experiments.md)。

## 1. 激活函数与实现

最终方案 DNLW-PReLU++（v3）的公式（分两行显示）：

```math
\phi_i(x)=x_i\,\sigma(\beta_i x_i),\qquad d(x)=\sqrt{\epsilon+\frac{1}{C}\sum_{j=1}^{C}\left(w_j\,\phi_j(x)^2+v_j\,x_j^2\right)}
```

```math
f_i(x)=\gamma_i\,\frac{\phi_i(x)}{d(x)}+\alpha_i\left(\max(0,x_i)+s_i\min(0,x_i)\right)+\rho_i\,x_i
```

**表 1　当前使用的激活函数：公式、出处与实现**

| 名称（代码名） | 公式 | 出处 | 实现位置 |
|---|---|---|---|
| ReLU（原网络基线） | f(x) = max(0, x) | Nair & Hinton, ICML 2010；Glorot et al., AISTATS 2011 | `torch.nn.ReLU`；`make_activation("relu")` |
| SiLU / Swish | f(x) = x·σ(x) = x / (1 + e^(−x)) | Elfwing et al., Neural Networks 2018, arXiv:1702.03118；Ramachandran et al., 2017, arXiv:1710.05941 | `make_activation("silu")` |
| GELU | f(x) = x·Φ(x) | Hendrycks & Gimpel, *Gaussian Error Linear Units (GELUs)*, 2016, arXiv:1606.08415 | `make_activation("gelu")` |
| Mish | f(x) = x·tanh(ln(1 + e^x)) | Misra, *Mish: A Self Regularized Non-Monotonic Neural Activation Function*, 2019, arXiv:1908.08681 | `make_activation("mish")` |
| PReLU（参数对照） | f(x) = max(0, x) + α_i·min(0, x)，α_i 每通道可学习 | He et al., *Delving Deep into Rectifiers*, ICCV 2015, arXiv:1502.01852 | `make_activation("prelu")`（`nn.PReLU(C)`） |
| **DNLW-PReLU++**（最终方案 v3） | f_i(x) = γ_i·φ_i(x)/d(x) + α_i·(max(0, x_i) + s_i·min(0, x_i)) + ρ_i·x_i；其中 φ_i(x) = x_i·σ(β_i·x_i)，d(x) = √(ε + (1/C)·∑_j [w_j·φ_j(x)^2 + v_j·x_j^2])，w_j = softplus(ũ_j)，v_j = softplus(ṽ_j) | 本项目（2026-12）；全局通道除法归一化（能量池含原始通道能量）+ 可学习 β 锐度 SiLU + 可学习 PReLU 跳连 + 可学习线性残差 | `DNRawEnergyLinearSkip`（别名 `DNLW-PReLU++`） |
| DNLW-PReLU+（上一版 v2） | 最终方案中令 v ≡ 0、ρ ≡ 0（即 d(x) = √(ε + (1/C)·∑_j w_j·φ_j(x)^2)，无 ρ_i·x_i 项） | 本项目（2026-12 上一版）；全局通道除法归一化 + 可学习 β 锐度 SiLU + 可学习 PReLU 跳连 | `DNLWBetaPReLUSkip` |
| DNLW-PReLU（v1.5，消融） | v2 中令 β ≡ 1（即 φ = SiLU），其余同 v2 | 本项目消融（v1→v2 中间版） | `DNLWPlusPReLUSkip05` |
| **DNLW-SiLU+**（上一版 v1） | f_i(x) = γ_i·SiLU(x_i)/√(ε + (1/C)·∑_j w_j·SiLU(x_j)^2) + α_i·ReLU(x_i) | 本项目（2026-12 上一版）；固定 SiLU + 可学习 ReLU 跳连 | `DNLWPlusReLU` |
| 纯 DNLW-SiLU（E1 消融，无跳连） | f_i(x) = γ_i·SiLU(x_i)/√(ε + (1/C)·∑_j w_j·SiLU(x_j)^2) | 本项目消融 | `DNLWSiLU` |
| 仅 ReLU 跳连对照（E2） | f_i = γ_i·SiLU(x_i) + α_i·ReLU(x_i) | 本项目对照（无归一化） | `SiLUPlusReLU` |
| 固定池权重对照（E4） | 上一版 DNLW-SiLU+ 中令 w_j ≡ 1：d = √(ε + (1/C)·∑_j SiLU(x_j)^2) | 本项目消融 | `DNPlusReLU` |
| 固定 γ / 固定 α 消融 | 分别令 γ ≡ 1 / α ≡ 1 | 本项目消融 | `DNLWPlusNoGamma` / `DNLWPlusFixAlpha` |
| L1 分母 / 组内 8 通道归一化消融 | d = (1/C)·∑_j w_j·abs(SiLU(x_j)) + ε；或在 g = 8 通道组内归一化 | 本项目消融 | `DNLWPlusL1` / `DNLWPlusGroup` |
| v3 组件拆分（seed42 筛选） | 仅原始能量池 `DNRawEnergyPReLU`（v3 中令 ρ ≡ 0）；仅线性残差 `DNLinearSkip`（v2 + ρ_i·x_i）；局部能量池 `DNLocalBetaPReLU`（3×3 空间池化）等 | 本项目（2026-12）v3 组件分析 | `src/novel_activations.py` |

记号：x ∈ ℝ^C 为同一空间位置的通道向量，σ 为 Sigmoid，Φ 为标准正态 CDF；最终方案中 β、ũ、ṽ、γ、α、s、ρ ∈ ℝ^C 为每激活模块独立可学习参数，初始化 β = w = γ = α = 1、v = 0.25、s = 0.5、ρ = 0，ε = 10^-5；v2 为 v ≡ 0、ρ ≡ 0；v1.5 为 v2 再令 β ≡ 1；v1 为 β ≡ 1 且 s ≡ 0。

## 2. 对应结果

**表 2　现有基线与 DNLW-PReLU++ 的四数据集结果（3 seeds 均值 ± 标准差，%）**

| 激活函数 | CIFAR10 | CIFAR100 | Flowers102 | Food101 | 四数据集平均 |
|---|---:|---:|---:|---:|---:|
| ReLU | 84.11 ± 0.15 | 53.30 ± 0.73 | 53.88 ± 0.60 | 50.15 ± 0.26 | 60.36 |
| SiLU / Swish | 84.25 ± 0.55 | 54.01 ± 0.42 | 51.09 ± 0.17 | 48.34 ± 0.82 | 59.42 |
| GELU | 84.80 ± 0.39 | 54.46 ± 0.51 | 53.86 ± 0.54 | 49.74 ± 0.93 | 60.72 |
| Mish | 84.52 ± 0.11 | 55.04 ± 0.20 | 54.61 ± 1.44 | 51.08 ± 0.23 | 61.31 |
| PReLU | 84.47 ± 0.28 | 55.46 ± 0.26 | 53.98 ± 0.41 | 51.01 ± 0.12 | 61.23 |
| DNLW-SiLU+（v1） | 84.77 ± 0.17 | 56.52 ± 0.22 | 57.15 ± 1.10 | 50.23 ± 0.32 | 62.17 |
| DNLW-PReLU+（v2） | 85.18 ± 0.18 | 57.11 ± 0.16 | 57.93 ± 0.84 | 51.13 ± 0.20 | 62.84 |
| **DNLW-PReLU++（v3 最终）** | **85.39 ± 0.20** | **57.50 ± 0.47** | **58.11 ± 0.77** | **51.51 ± 0.25** | **63.12** |

- DNLW-PReLU++ **4/4 数据集均值第一**：相对各数据集最强现有基线，CIFAR10 +0.59pp（vs GELU）、CIFAR100 +2.04pp（vs PReLU）、Flowers102 +3.50pp（vs Mish）、Food101 +0.43pp（vs Mish）；四数据集平均 63.12%，比现有基线最好的 Mish（61.31%）高 +1.81pp，比上一版 DNLW-PReLU+（62.84%）高 +0.29pp，4 个数据集相对 v2 全部提升。
- 版本演进：v1 DNLW-SiLU+ 62.17% → v1.5 DNLW-PReLU 62.74% → v2 DNLW-PReLU+ 62.84% → v3 DNLW-PReLU++ 63.12%；v1.5 的 CIFAR100 57.17 / Food101 51.16 略高于 v2 的 57.11 / 51.13，说明 β 只带来局部增益（详见 `missing-experiments.md` 表 4）。
- 参数量：DNLW-PReLU++ 增加 53,312（+0.25%，7C/模块）；v2 增加 38,080（+0.179%，5C/模块）；v1.5 增加 30,464（+0.143%）；v1 增加 22,848（+0.107%）；PReLU 增加 7,616（+0.036%）。
- 训练耗时（相对 ReLU/SiLU）：DNLW-PReLU++ 约为 ReLU 的 2.6–3.3 倍、SiLU 的 2.8–3.8 倍（v2 约 2.3–2.6 / 2.5–3.0 倍）。

## 3. 实现说明

- 新激活需要通道数 `num_channels`，通过 `src/multidataset_bench.py` 使用（默认激活已设为 `DNRawEnergyLinearSkip`）；旧脚本 `src/main_dataset_model.py` 的 `get_activation_fun()` 尚未接入。
- `src/novel_activations.py` 中保留的其它实验候选（GroupSort、WHT 混合、Shrink、MoA、DN 变体、DN-Mish/DN-GELU、Mixture base、DoubleDN、局部池化归一化、非 0.5 幂次归一化等）供复现，不属于当前结论。

## 4. 参考链接

- Nair & Hinton, ICML 2010（ReLU）；Glorot et al., AISTATS 2011：http://proceedings.mlr.press/v15/glorot11a/glorot11a.pdf
- Elfwing et al., Neural Networks 2018（SiLU）：https://arxiv.org/abs/1702.03118
- Ramachandran et al., 2017（Swish）：https://arxiv.org/abs/1710.05941
- Hendrycks & Gimpel, 2016（GELU）：https://arxiv.org/abs/1606.08415
- Misra, 2019（Mish）：https://arxiv.org/abs/1908.08681
- He et al., 2015（PReLU）：https://arxiv.org/abs/1502.01852
- 项目最终汇总：`src/novel_results/multi4ds_summary.csv`
