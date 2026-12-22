# 当前使用的激活函数清单与出处

本文档只列出当前最终实验（四数据集受控对比）实际使用的激活函数：两个现有基线 + 本项目提出的 DNLW-SiLU+ 及其消融版 DNLW-SiLU。完整结果与实验设置见 [`README.md`](../README.md) 与 [`new-activation-research.md`](new-activation-research.md)。

## 1. 最终使用的激活函数

| 名称 | 公式 | 出处 | 源码位置 |
|---|---|---|---|
| ReLU（原网络基线） | $f(x)=\max(0,x)$ | Nair & Hinton, *Rectified Linear Units Improve Restricted Boltzmann Machines*, ICML 2010；Glorot et al., *Deep Sparse Rectifier Neural Networks*, AISTATS 2011 | `torch.nn.ReLU`；`src/novel_activations.py` `make_activation("relu")` |
| SiLU / Swish（现有强基线） | $f(x)=x\sigma(x)=\dfrac{x}{1+e^{-x}}$ | Elfwing, Uchibe & Doya, *Sigmoid-Weighted Linear Units for Neural Network Function Approximation in Reinforcement Learning*, Neural Networks 2018, arXiv:1702.03118；Ramachandran, Zoph & Le, *Searching for Activation Functions*, 2017, arXiv:1710.05941 | `src/novel_activations.py` `make_activation("silu")` |
| **DNLW-SiLU**（消融版） | $f_i(x)=\gamma_i\,\dfrac{\phi(x_i)}{\sqrt{\epsilon+\frac1C\sum_j w_j\,\phi(x_j)^2}}$，$\phi=\mathrm{SiLU}$，$w_j=\operatorname{softplus}(\tilde w_j)$ | 本项目提出（2026-12）；高维跨通道除法归一化 + 可学习侧抑制权重 | `src/novel_activations.py` `DNLWSiLU` / `DNLWActivation` |
| **DNLW-SiLU+**（最终提出） | $f_i(x)=\gamma_i\,\dfrac{\phi(x_i)}{\sqrt{\epsilon+\frac1C\sum_j w_j\,\phi(x_j)^2}}+\alpha_i\,\mathrm{ReLU}(x_i)$ | 本项目提出（2026-12）；在 DNLW-SiLU 上增加可学习 ReLU 跳连，用于细粒度小样本任务保留幅值信息 | `src/novel_activations.py` `DNLWPlusReLU` |

记号：$x\in\mathbb{R}^{C}$ 为同一空间位置的通道向量，$\sigma$ 为 Sigmoid，$\phi(x_i)=\mathrm{SiLU}(x_i)=x_i\sigma(x_i)$，$\tilde w,\gamma,\alpha\in\mathbb{R}^{C}$ 为每个激活模块独立可学习的通道参数，初始 $w=\gamma=\alpha=1$，$\epsilon=10^{-5}$。

## 2. 对应结果（3 seeds 均值 ± 标准差，%）

| 激活函数 | CIFAR10 | CIFAR100 | Flowers102 | Food101 | 四数据集平均 |
|---|---:|---:|---:|---:|---:|
| ReLU | 84.11 ± 0.15 | 53.30 ± 0.73 | 53.88 ± 0.60 | 50.15 ± 0.26 | 60.36 |
| SiLU / Swish | 84.25 ± 0.55 | 54.01 ± 0.42 | 51.09 ± 0.17 | 48.34 ± 0.82 | 59.42 |
| **DNLW-SiLU+** | **84.77 ± 0.17** | **56.52 ± 0.22** | **57.15 ± 1.10** | **50.23 ± 0.32** | **62.17** |

- 相对 ReLU：3/4 数据集提升（CIFAR10 +0.66、CIFAR100 +3.22、Flowers102 +3.27pp，Food101 +0.08pp 持平），平均 +1.81pp。
- 相对 SiLU：4/4 数据集提升（+0.52 / +2.51 / +6.06 / +1.89pp），平均 +2.75pp。
- 消融（seed 42，纯 DNLW-SiLU → DNLW-SiLU+）：CIFAR10 84.32→84.60、CIFAR100 54.36→56.30、Flowers102 45.76→55.90、Food101 49.65→49.95。

## 3. 实现说明

- 每个激活模块参数增加 $3C$（$\tilde w,\gamma,\alpha$），整网在 ResNet-34 上增加 22,848 参数（+0.107%）；训练耗时约 1.8–2.0 倍。
- 新激活需要通道数 `num_channels`，通过 `src/multidataset_bench.py` / `src/activation_bench.py` 使用；旧脚本 `src/main_dataset_model.py` 的 `get_activation_fun()` 尚未接入带通道参数的模块。
- `src/novel_activations.py` 中仍保留若干实验候选函数（GroupSort、WHT 混合、Shrink、MoA、DN 变体等）供复现，但不属于当前结论。

## 4. 参考链接

- Nair & Hinton, ICML 2010（ReLU）；Glorot et al., AISTATS 2011：http://proceedings.mlr.press/v15/glorot11a/glorot11a.pdf
- Elfwing et al., Neural Networks 2018（SiLU）：https://arxiv.org/abs/1702.03118
- Ramachandran et al., 2017（Swish）：https://arxiv.org/abs/1710.05941
- 项目最终汇总：`src/novel_results/multi4ds_summary.csv`
