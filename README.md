# activation-function

本项目研究**高维（跨通道向量值）激活函数**，在相同网络结构、相同数据集、相同训练配置下与 ReLU、SiLU、GELU、Mish、PReLU 等现有激活函数做控制变量对比，并补全了对照组与消融实验。

最新方案为 **DNLW-PReLU+**（高维除法归一化 + 可学习 β 锐度 SiLU + 可学习 PReLU 跳连），在 4 个数据集 3-seed 受控实验中**全部取得最高均值**。

> 编号约定：每份文档内的表格独立编号（表 1、表 2……），引用时请注明文档名，例如「README 表 2」或「new-activation-research 表 4」；当前文档不含图片/插图。

## 1. 核心结果

统一设置：ResNet-34 从零训练，相同数据划分、输入分辨率、数据增强、优化器与学习率调度，**唯一变量是激活函数**；每个配置 3 个随机种子（42/43/44），指标为 test accuracy 均值 ± 样本标准差（%）。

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

**结论**

- **4/4 数据集均值均为第一**：相对各数据集最强现有基线，CIFAR10 **+0.37pp**（vs GELU 84.80）、CIFAR100 **+1.66pp**（vs PReLU 55.46）、Flowers102 **+3.32pp**（vs Mish 54.61）、Food101 **+0.05pp**（vs Mish 51.08）。
- **四数据集平均 62.84%**：高于现有基线最好成绩 Mish 61.31%（+1.52pp）、PReLU 61.23%（+1.61pp）、GELU 60.72%（+2.12pp）、ReLU 60.36%（+2.48pp）、SiLU 59.42%（+3.42pp）；相对上一版 DNLW-SiLU+ 62.17% 提升 **+0.67pp**，且 4 个数据集全部提升（+0.40 / +0.59 / +0.78 / +0.89pp）。
- **如实说明**：Food101 上相对 Mish 仅 **+0.05pp**（51.13 vs 51.08，在标准差 0.20/0.23 内），只能算持平略优；CIFAR10 的 +0.37pp 明确但幅度中等；优势最大的是 CIFAR100 与 Flowers102。
- 参数仅增加 38,080（+0.179%，每激活模块 5C）；训练耗时约为 ReLU 的 2.3–2.6 倍、SiLU 的 2.5–3.0 倍。
- 边界：结论限于 ResNet-34、上述 4 个数据集与当前中短程训练设置（未做 100+ epoch、ImageNet/更多骨干与学习率搜索），不宣称全面 SOTA。

## 2. 方法：DNLW-PReLU+（v2）

记 $x\in\mathbb{R}^{C}$ 为同一空间位置的通道向量，$\sigma$ 为 Sigmoid，$\beta_i,w_j,\gamma_i,\alpha_i,s_i$ 均为每激活模块独立可学习参数，$w_j=\operatorname{softplus}(\tilde w_j)$：

$$
\phi_i(x)=x_i\,\sigma(\beta_i x_i),\qquad
d(x)=\sqrt{\epsilon+\frac{1}{C}\sum_{j=1}^{C} w_j\,\phi_j(x)^2}
$$

$$
f_i(x)=\gamma_i\,\frac{\phi_i(x)}{d(x)}+\alpha_i\Big(\max(0,x_i)+s_i\min(0,x_i)\Big)
$$

- 初始化：$\beta=w=\gamma=\alpha=1$，PReLU 负斜率 $s=0.5$（seed42 小范围筛选后选择该初值，并完成 3-seed 四数据集正式实验），$\epsilon=10^{-5}$。
- 第一项是“带可学习锐度 $\beta$ 的 SiLU + 可学习侧抑制权重的全局通道除法归一化”；第二项是可学习 PReLU 跳连（含可学习负斜率 $s_i$，替代上一版固定 ReLU 跳连），用于在细粒度/短程训练任务上保留并调节通道幅值。
- 从上一版 DNLW-SiLU+ 到本版的演进：
  1. **v1 DNLW-SiLU+**：固定 SiLU + 可学习 ReLU 跳连，平均 62.17%；
  2. **v1.5 DNLW-PReLU（令 $\beta\equiv1$）**：把 ReLU 跳连换成可学习 PReLU 跳连（$s$ 初值 0.5），平均 62.74%（4/4 数据集提升：+0.11 / +0.64 / +0.59 / +0.93pp）；
  3. **v2 DNLW-PReLU+（最终）**：再加入可学习 SiLU 锐度 $\beta$，平均 62.84%；$\beta$ 主要带来 CIFAR10 +0.29pp、Flowers102 +0.18pp，而 CIFAR100 / Food101 为 -0.05 / -0.04pp（在波动范围内）。
- 代码命名：最终方案 `DNLWBetaPReLUSkip`，v1.5 为 `DNLWPlusPReLUSkip05`，v1 为 `DNLWPlusReLU`，均在 `src/novel_activations.py`；整网参数（CIFAR10 配置）21,289,802 → 21,327,882。

## 3. 版本演进与对照/消融实验

完整清单、命令与逐项分析见 [`docs/missing-experiments.md`](docs/missing-experiments.md)。

**表 2　版本演进与关键对照组（%；除注明 seed42 外均为 3 seeds 均值）**

| 版本 / 实验 | CIFAR10 | CIFAR100 | Flowers102 | Food101 | 平均 | 说明 |
|---|---:|---:|---:|---:|---:|---|
| DNLW-SiLU+（v1，3 seeds） | 84.77 | 56.52 | 57.15 | 50.23 | 62.17 | 固定 SiLU + ReLU 跳连 |
| E1：纯 DNLW-SiLU，去掉跳连（3 seeds） | 84.77 | 54.65 | 46.37 | 49.45 | 58.81 | 跳连是细粒度任务关键（Flowers +10.78pp） |
| E4：固定池权重 $w\equiv1$（3 seeds） | 84.69 | 56.57 | 56.75 | 50.20 | 62.05 | 可学习 $w$ 贡献有限 |
| DNLW-PReLU（v1.5，$\beta\equiv1$，3 seeds） | 84.89 | **57.17** | 57.74 | **51.16** | 62.74 | PReLU 跳连，$s$ 初值 0.5 |
| **DNLW-PReLU+（v2 最终，3 seeds）** | **85.18** | 57.11 | **57.93** | 51.13 | **62.84** | 加入可学习 $\beta$ |

> E5–E8（固定 $\gamma$、固定 $\alpha$、L1 分母、组内 8 通道归一化）为 seed42 单 seed 快速消融，详见 `docs/missing-experiments.md`；E2（仅 SiLU + ReLU 跳连、无归一化）、E3（GELU/Mish 基线）、E9（PReLU）等也在其中。v1.5 在 CIFAR100 / Food101 上略高于 v2（+0.05 / +0.04pp），说明 $\beta$ 并非全数据集普适增益。

**机制结论**：v1 的消融表明主要收益来自**全局通道 L2 除法归一化 + 跳连**，可学习 $w,\gamma,\alpha$ 的独立增益有限；v2 的进一步实验表明，把 ReLU 跳连升级为可学习 PReLU 跳连（负斜率）能稳定带来全数据集提升，而可学习 $\beta$ 锐度只带来小幅局部增益。Food101 上相对最强基线 Mish 的优势仅 +0.05pp，需在更长训练/更多 seeds 下复核。

## 4. 实验设置

所有对比对象共享完全相同的网络、数据划分、输入分辨率、增强、优化器、学习率调度、epoch 数与随机种子：

**表 3　统一受控实验设置（4 个数据集）**

| 数据集 | 训练 / 测试 | 输入分辨率 | epochs | batch | 优化器 / 调度 | seeds |
|---|---|---:|---:|---:|---|---|
| CIFAR10 | 50,000 / 10,000 | 32×32 | 30 | 128 | AdamW lr=1e-3，cosine，wd=5e-4 | 42 / 43 / 44 |
| CIFAR100 | 50,000 / 10,000 | 32×32 | 30 | 128 | 同上 | 42 / 43 / 44 |
| Flowers102 | 2,040（train+val）/ 6,149 | 128×128 | 50 | 32 | 同上 | 42 / 43 / 44 |
| Food101 | 75,750 / 25,250 | 64×64 | 15 | 256 | 同上 | 42 / 43 / 44 |

- 骨干：ResNet-34 从零训练（标准 7×7 stem），AMP fp16，CrossEntropy。
- 增强：RandomCrop + RandomHorizontalFlip + ImageNet 归一化 + Cutout(1,16)（GPU 同一实现）。
- 数据：CIFAR10/100 读取本地 python batches；Flowers102/Food101 由 `src/prepare_datasets.py` 缓存为 136×136 / 72×72 uint8，训练随机裁 128/64，测试中心裁 128/64。

## 5. 局限

- 仅 ResNet-34 从零训练；中短程设置（CIFAR 30 epoch、Flowers 50 epoch、Food101 15 epoch；Food101 64px / Flowers 128px）；未做 100–200 epoch、ImageNet/更多骨干、学习率搜索；3 seeds 统计有限。
- **领先幅度不均**：Food101 相对 Mish 仅 +0.05pp（标准差内，近乎持平）、CIFAR10 相对 GELU +0.37pp；明显优势在 CIFAR100（+1.66pp vs PReLU）与 Flowers102（+3.32pp vs Mish）。
- v2 的组件消融不完整：v1→v1.5（PReLU 跳连）与 v1.5→v2（$\beta$）为 3-seed，但 E5–E8 仅对 v1 做了 seed42 单 seed；v2 上 $\gamma,w,\alpha,\beta,s$ 的逐项 3-seed 消融尚未完成，学到的参数分布也需可视化。
- 训练耗时约 2.3–3.0 倍、参数 +0.179%（+38,080），部署需权衡。
- 新激活带按通道参数（需要 `num_channels`），尚未接入旧脚本 `src/main_dataset_model.py` 的 `get_activation_fun()`；当前通过 `src/multidataset_bench.py` 使用。
- `src/` 下早期探索脚本与 notebook 仅作历史留存，不参与本文档结论。
- **运行波动抽查**：用当前代码重跑 CIFAR10 seed42 的 ReLU/SiLU/DNLW-SiLU 得到 84.30 / 83.61 / 85.00，与原记录 83.94 / 84.39 / 84.32 相差 0.36–0.78pp（见 `src/novel_results/rerun_check_cifar10_s42.jsonl`）；GPU 训练存在轻微 run-to-run 波动，因此结论以 3-seed 均值 ± 标准差为准，不解读单点 <1pp 的差异。
- **数据注记**：`src/novel_results/final_runs.jsonl` 中 CIFAR10 seed42 的 ReLU / SiLU / DNLW-SiLU（旧版）3 条记录，其 per-epoch `history` 在早期结果合并时被 pilot 记录覆盖，已置空并加 `history_note`；它们的 `best_acc / final_acc / secs` 已与原始运行日志核对一致。

## 6. 文档与文件

**表 4　文档与文件清单**

| 文件 | 说明 |
|---|---|
| `docs/new-activation-research.md` | 最终研究报告：方法、v1→v2 演进、协议、结果、机制分析与局限 |
| `docs/missing-experiments.md` | 对照组与消融实验清单、结果与结论（v1 完整 + v2 版本对照） |
| `docs/activation-functions.md` | 当前使用的激活函数清单与对应结果 |
| `docs/activation-function-survey.md` | 行业激活函数调研（49 项：名称 / 公式 / 论文出处） |
| `src/novel_activations.py` | 激活函数实现（`DNLWBetaPReLUSkip` 最终版、旧版及全部对照/消融变体） |
| `src/multidataset_bench.py` | 四数据集统一基准（ResNet-34 + 本地数据管线 + GPU 增强） |
| `src/activation_bench.py` | 早期单数据集筛选基准（CIFAR10 5-epoch/batch8，历史留存的对照参考） |
| `src/prepare_datasets.py` | Flowers102 / Food101 图像缓存预处理 |
| `src/main_dataset_model.py`、`src/dataset_model.py`、`src/cifar100_VGG16*.py`、`src/mnist_Conv2d_1*.py`、`src/modified_resnet/`、`src/demo_*.py`、`src/torchsummary.py` | 2024 早期实验/工具脚本（历史留存，不参与本文档结论） |
| `src/*.ipynb` | 早期激活函数设计与微分曲线推导 notebook（历史留存） |
| `src/.vscode/launch.json`、`settings.json` | 本地 VS Code 调试配置 |
| `src/novel_results/multi4ds_summary.csv` | 全部最终实验汇总（15 个激活函数/变体，含逐 seed 值，60 条记录） |
| `src/novel_results/final_runs.jsonl` | 全部被文档引用的 run 原始记录（148 条） |
| `src/novel_results/rerun_check_cifar10_s42.jsonl` | 复现性抽查：CIFAR10 seed42 重跑 3 个 run |
| `scripts/gpu_run.sh` | 本机 GPU 容器运行封装 |
| `data/` | 数据集目录（未入库）；缓存写入 `data/cache/` |

## 7. 环境与复现

Python 3.13 + PyTorch 2.10.0+cu126（RTX 4090 D，24GB），不依赖 torchvision；预处理需要 Pillow 与 SciPy。
`scripts/gpu_run.sh` 通过 Docker 挂载本机 WorkBuddy Python 环境并访问 NVIDIA GPU；在其他机器运行时需按实际 Python / GPU 环境调整该脚本。

```bash
# 1) 生成 Flowers102 / Food101 缓存（首次需解码约 10 万张图片，通常数分钟）
./scripts/gpu_run.sh prepare_datasets.py all

# 2) 复现最终方案 DNLW-PReLU+（4 数据集 × 3 seeds = 12 run，实测合计约 36 分钟）
./scripts/gpu_run.sh multidataset_bench.py \
  --datasets CIFAR10,CIFAR100,Flowers102,Food101 \
  --activations DNLWBetaPReLUSkip --seeds 42,43,44 --tag final_v2

# 3) 复现现有基线（示例：5 个标准基线 × 4 数据集 × 3 seeds）
./scripts/gpu_run.sh multidataset_bench.py \
  --datasets CIFAR10,CIFAR100,Flowers102,Food101 \
  --activations relu,silu,gelu,mish,prelu --seeds 42,43,44 --tag baselines

# 4) 旧版/消融命令见 docs/missing-experiments.md §5
```

- 单 run 耗时（RTX 4090 D，全 148 个 run 实测范围）：CIFAR10/100 约 82–216s，Flowers102 约 41–133s，Food101 约 66–187s，取决于激活函数。
- 新结果写入 `src/novel_results/{tag}.jsonl`；当前最终结果已整理为 `multi4ds_summary.csv`（15 个变体）与 `final_runs.jsonl`（148 条）。
