# 补充对照组与消融实验清单（2026-12）

本文档记录针对主结果 **DNLW-SiLU+**（四数据集 3-seed 受控实验）的缺失对照组与消融实验，按顺序补全并回填结果。统一协议与主实验完全一致：

- ResNet-34 从零训练；相同数据划分、输入分辨率、增强（RandomCrop + Flip + ImageNet Normalize + Cutout(1,16)）、AdamW lr=1e-3 + cosine、wd=5e-4、AMP fp16。
- 数据集与预设：CIFAR10（30 epoch，batch128，32px）、CIFAR100（30 epoch，batch128，32px）、Flowers102（50 epoch，batch32，128px）、Food101（15 epoch，batch256，64px）。
- 主实验基线（3 seeds 均值）：ReLU 四数据集平均 60.36%、SiLU 59.42%、DNLW-SiLU+ 62.17%；seed42 主表数值：CIFAR10 84.60 / CIFAR100 56.30 / Flowers102 55.90 / Food101 49.95。

## 1. 本轮补全的实验

| 编号 | 实验 | 代码名 / 对照关系 | 目的（隔离变量） | 数据集 | seeds | 状态 |
|---|---|---|---|---|---|---|
| E1 | 纯 DNLW-SiLU 补齐 seeds 43/44 | `DNLWSiLU`（$\alpha\equiv0$），与 DNLW-SiLU+ 比 | 量化可学习 ReLU 跳连的贡献，补齐 3-seed 统计 | 4 个 | 43,44（seed42 已有） | 待运行 |
| E2 | 仅 ReLU 跳连对照（无归一化） | `SiLUPlusReLU`：$\gamma_i\mathrm{SiLU}(x_i)+\alpha_i\mathrm{ReLU}(x_i)$ | 排除“提升只是加了一条 ReLU 分支/多 2C 参数” | 4 个 | 42,43,44 | 待运行 |
| E3 | 现有强基线 GELU、Mish | `GELU`、`Mish`，与 ReLU/SiLU 同协议 | 补齐主流激活函数基线，避免只和 SiLU 比 | 4 个 | 42,43,44 | 待运行 |
| E4 | 固定归一化池权重 $w\equiv1$ | `DNPlusReLU`：$\gamma_i\mathrm{SiLU}(x_i)/\sqrt{\epsilon+\frac1C\sum_j\mathrm{SiLU}(x_j)^2}+\alpha_i\mathrm{ReLU}(x_i)$ | 隔离“可学习侧抑制权重”的贡献（相对固定等权归一化） | 4 个 | 42,43,44 | 待运行 |
| E5 | 去掉通道增益 $\gamma$ | `DNLWPlusNoGamma`：$\gamma\equiv1$，$w,\alpha$ 仍可学习 | 检验可学习 $\gamma$ 是否必要 | 4 个 | 42（快速消融） | 待运行 |
| E6 | 固定跳连系数 $\alpha=1$ | `DNLWPlusFixAlpha`：$\alpha\equiv1$，$w,\gamma$ 可学习 | 检验可学习 $\alpha$ 是否优于固定 1 | 4 个 | 42（快速消融） | 待运行 |
| E7 | L1 分母替代 L2 分母 | `DNLWPlusL1`：$d=\frac1C\sum_j w_j\lvert\mathrm{SiLU}(x_j)\rvert+\epsilon$ | 检验能量归一化范数的选择 | 4 个 | 42（快速消融） | 待运行 |
| E8 | 组内 8 通道归一化替代全局通道归一化 | `DNLWPlusGroup`（group=8） | 检验全局通道竞争是否关键 | 4 个 | 42（快速消融） | 待运行 |
| E9 | 参数匹配对照 PReLU | `PReLU`（每通道可学习负斜率，增加 7,616 参数） | 排除提升只来自参数增加 | 4 个 | 42,43,44 | 待运行 |

### 各实验回答的问题

- **E1 + E4**：DNLW-SiLU+ 的增益是否来自可学习 ReLU 跳连与可学习侧抑制权重的组合；
- **E2**：与“普通 SiLU + ReLU 跳连”相比，除法归一化本身是否带来额外收益；
- **E3**：与主流激活函数 GELU/Mish 的横向对比；
- **E5–E8**：DNLW-SiLU+ 内部组件的必要性（$\gamma$、$\alpha$、L2 范数、全局竞争）；
- **E9**：参数匹配下是否仍有优势。

## 2. 复现命令

```bash
# E1：纯 DNLW-SiLU 补 seeds 43/44
./scripts/gpu_run.sh multidataset_bench.py \
  --datasets CIFAR10,CIFAR100,Flowers102,Food101 \
  --activations DNLWSiLU --seeds 43,44 --tag ablation_pure

# E2：无归一化的 SiLU + ReLU skip 对照
./scripts/gpu_run.sh multidataset_bench.py \
  --datasets CIFAR10,CIFAR100,Flowers102,Food101 \
  --activations SiLUPlusReLU --seeds 42,43,44 --tag control_skip

# E3：GELU / Mish 强基线
./scripts/gpu_run.sh multidataset_bench.py \
  --datasets CIFAR10,CIFAR100,Flowers102,Food101 \
  --activations gelu,mish --seeds 42,43,44 --tag baselines

# E4：固定池权重 w=1 消融（3 seeds）
./scripts/gpu_run.sh multidataset_bench.py \
  --datasets CIFAR10,CIFAR100,Flowers102,Food101 \
  --activations DNPlusReLU --seeds 42,43,44 --tag ablation_fixedw

# E5–E8：组件消融（seed42）
./scripts/gpu_run.sh multidataset_bench.py \
  --datasets CIFAR10,CIFAR100,Flowers102,Food101 \
  --activations DNLWPlusNoGamma,DNLWPlusFixAlpha,DNLWPlusL1,DNLWPlusGroup \
  --seeds 42 --tag ablation_components

# E9：参数匹配 PReLU
./scripts/gpu_run.sh multidataset_bench.py \
  --datasets CIFAR10,CIFAR100,Flowers102,Food101 \
  --activations prelu --seeds 42,43,44 --tag control_prelu
```

## 3. 补全结果

待运行完成后回填。

## 4. 不属于本轮缺失对照的后续扩展

以下扩展用于进一步提高泛化性说服力，但不属于“缺失对照组/消融”，本轮不执行：100+ epoch 长训复核、ImageNet 或更多骨干（MobileNetV2/DenseNet121）、Food101 更高分辨率、额外 seeds（45/46）、学习率敏感性扫描、学到的 $w_c/\alpha_c$ 分布可视化。
