# 激活函数调研清单（名称 · 公式 · 论文出处）

> 范围说明：覆盖当前主流深度学习框架内置、经典神经网络文献、近十年代表性新激活函数，以及大模型/视觉/隐式神经表示中常用的激活函数；按类别整理，共 49 项。项目实际采用的激活函数见文末第七节及 [`activation-functions.md`](activation-functions.md)、[`new-activation-research.md`](new-activation-research.md)、[`missing-experiments.md`](missing-experiments.md)。公式中 σ(x) = 1 / (1 + e^(−x))，Φ(x) 为标准正态分布 CDF，ReLU6(x) = min(max(0, x), 6)。少数无原始论文的工程近似在出处中如实标明。

## 一、基础与经典激活函数

**表 1　基础与经典激活函数**

| 名称 | 公式 | 论文出处 |
|---|---|---|
| Identity（线性） | f(x) = x | 无原始论文（线性变换，恒等映射） |
| Binary Step（阶跃） | f(x) = { 1, x ≥ 0；0, x < 0 } | McCulloch & Pitts, *A Logical Calculus of the Ideas Immanent in Nervous Activity*, Bulletin of Mathematical Biophysics, 1943 |
| Sign（符号函数） | f(x) = sgn(x) = { 1, x > 0；0, x = 0；−1, x < 0 } | Rosenblatt, *The Perceptron: A Probabilistic Model for Information Storage and Organization in the Brain*, Psychological Review, 1958 |
| Sigmoid / Logistic | f(x) = σ(x) = 1 / (1 + e^(−x)) | Rumelhart, Hinton & Williams, *Learning Representations by Back-propagating Errors*, Nature, 1986；Han & Moraga, *The Influence of the Sigmoid Function Parameters on the Speed of Backpropagation Learning*, IWANN, 1995 |
| Tanh（双曲正切） | f(x) = tanh(x) = (e^x − e^(−x)) / (e^x + e^(−x)) | LeCun, Bottou, Orr & Müller, *Efficient BackProp*, Neural Networks: Tricks of the Trade, 1998 |
| Hardtanh | f(x) = clip(x, −1, 1) | 无原始论文（PyTorch 等框架内置的分段线性近似） |
| Hard Sigmoid（h-sigmoid） | f(x) = ReLU6(x + 3) / 6 | Howard et al., *Searching for MobileNetV3*, ICCV, 2019, arXiv:1905.02244 |
| Softsign（ElliotSig） | f(x) = x / (1 + abs(x)) | Glorot & Bengio, *Understanding the Difficulty of Training Deep Feedforward Neural Networks*, AISTATS, 2010 |
| Softplus | f(x) = ln(1 + e^x) | Dugas et al., *Incorporating Second-Order Functional Knowledge for Better Option Pricing*, NIPS, 2000 |
| Softmax | f_i(x) = e^(x_i) / ∑_j e^(x_j) | Bridle, *Probabilistic Interpretation of Feedforward Classification Network Outputs, with Relationships to Statistical Pattern Recognition*, NATO ASI Series, 1990 |
| LogSoftmax | f_i(x) = x_i − ln ∑_j e^(x_j) | 由 Softmax 取对数得到，无独立论文；参见 Bridle, 1990 |
| Gaussian / RBF | f(x) = exp(−x^2 / (2σ^2)) 或 exp(−‖x − c‖^2 / (2σ^2)) | Broomhead & Lowe, *Multivariable Functional Interpolation and Adaptive Networks*, Complex Systems, 1988 |

## 二、ReLU 族与分段线性函数

**表 2　ReLU 族与分段线性函数**

| 名称 | 公式 | 论文出处 |
|---|---|---|
| ReLU | f(x) = max(0, x) | Nair & Hinton, *Rectified Linear Units Improve Restricted Boltzmann Machines*, ICML, 2010；Glorot, Bordes & Bengio, *Deep Sparse Rectifier Neural Networks*, AISTATS, 2011 |
| ReLU6 | f(x) = min(max(0, x), 6) | Howard et al., *MobileNets: Efficient Convolutional Neural Networks for Mobile Vision Applications*, 2017, arXiv:1704.04861 |
| Leaky ReLU | f(x) = max(α·x, x)，α 为小常数（常取 0.01） | Maas, Hannun & Ng, *Rectifier Nonlinearities Improve Neural Network Acoustic Models*, ICML, 2013 |
| PReLU | f(x) = max(0, x) + α·min(0, x)，α 为每通道可学习参数 | He, Zhang, Ren & Sun, *Delving Deep into Rectifiers: Surpassing Human-Level Performance on ImageNet Classification*, ICCV, 2015, arXiv:1502.01852 |
| RReLU | f(x) = max(α·x, x)，训练时 α ~ U(l, u) 随机采样，测试时取 (l + u) / 2 | Xu, Wang, Chen & Li, *Empirical Evaluation of Rectified Activations in Convolutional Network*, 2015, arXiv:1505.00853 |
| CReLU | f(x) = [ReLU(x), ReLU(−x)]（拼接） | Shang, Lu, Bai & Li, *Understanding and Improving Convolutional Neural Networks via Concatenated Rectified Linear Units*, ICML, 2016, arXiv:1603.05201 |
| ELU | f(x) = { x, x > 0；α·(e^x − 1), x ≤ 0 } | Clevert, Unterthiner & Hochreiter, *Fast and Accurate Deep Network Learning by Exponential Linear Units (ELUs)*, ICLR, 2016, arXiv:1511.07289 |
| SELU | f(x) = λ·{ x, x > 0；α·(e^x − 1), x ≤ 0 }，α ≈ 1.67326，λ ≈ 1.05070 | Klambauer, Unterthiner, Mayr & Hochreiter, *Self-Normalizing Neural Networks*, NeurIPS, 2017, arXiv:1706.02515 |
| CELU | f(x) = max(0, x) + min(0, α·(e^(x/α) − 1)) | Barron, *Continuously Differentiable Exponential Linear Units*, 2017, arXiv:1704.07483 |
| PELU | f(x) = { (a/b)·x, x ≥ 0；a·(e^(x/b) − 1), x < 0 }，a, b > 0 可学习 | Trottier, Giguère, Chaib-draa & Bengio, *Parametric Exponential Linear Unit for Deep Convolutional Neural Networks*, 2016, arXiv:1605.09332 |
| ISRLU | f(x) = { x, x ≥ 0；x / √(1 + α·x^2), x < 0 } | Carlile et al., *Improving Deep Learning by Inverse Square Root Linear Units (ISRLUs)*, 2017, arXiv:1710.09967 |
| ISRU | f(x) = x / √(1 + α·x^2) | Carlile et al., *Improving Deep Learning by Inverse Square Root Linear Units (ISRLUs)*, 2017, arXiv:1710.09967 |
| SQNL | f(x) = { 1, x > 2；x − x^2/4, 0 ≤ x ≤ 2；x + x^2/4, −2 ≤ x < 0；−1, x < −2 } | Wuraola & Patel, *SQNL: A New Computationally Efficient Activation Function*, IJCNN, 2018, DOI:10.1109/IJCNN.2018.8489043 |
| SReLU | f(x) = { t_l + a_l·(x − t_l), x ≤ t_l；x, t_l < x < t_r；t_r + a_r·(x − t_r), x ≥ t_r }，t_l, t_r, a_l, a_r 可学习 | Jin, Xu, Feng, Wei, Xiong & Yan, *Deep Learning with S-Shaped Rectified Linear Activation Units*, AAAI, 2016, arXiv:1512.07030 |
| Maxout | f(x) = max_j z_j（j = 1…k），z_j = w_jᵀ·x + b_j（对 k 个仿射变换取最大，也可作用于卷积特征图） | Goodfellow, Warde-Farley, Mirza, Courville & Bengio, *Maxout Networks*, ICML, 2013, arXiv:1302.4389 |

## 三、平滑非单调激活函数

**表 3　平滑非单调激活函数**

| 名称 | 公式 | 论文出处 |
|---|---|---|
| GELU | f(x) = x·Φ(x) = (x/2)·(1 + erf(x/√2))；近似式 f(x) ≈ (x/2)·(1 + tanh(√(2/π)·(x + 0.044715·x^3))) | Hendrycks & Gimpel, *Gaussian Error Linear Units (GELUs)*, 2016, arXiv:1606.08415 |
| SiLU | f(x) = x·σ(x) = x / (1 + e^(−x)) | Elfwing, Uchibe & Doya, *Sigmoid-Weighted Linear Units for Neural Network Function Approximation in Reinforcement Learning*, Neural Networks, 2018, arXiv:1702.03118 |
| Swish | f(x) = x·σ(β·x) = x / (1 + e^(−β·x))，β 可取常数或可学习 | Ramachandran, Zoph & Le, *Searching for Activation Functions*, 2017, arXiv:1710.05941 |
| Mish | f(x) = x·tanh(ln(1 + e^x)) = x·tanh(softplus(x)) | Misra, *Mish: A Self Regularized Non-Monotonic Neural Activation Function*, 2019, arXiv:1908.08681 |
| LiSHT | f(x) = x·tanh(x) | Roy, Manna, Dubey & Chaudhuri, *LiSHT: Non-Parametric Linearly Scaled Hyperbolic Tangent Activation Function for Neural Networks*, 2019, arXiv:1901.05894 |
| HardSwish（h-swish） | f(x) = x·ReLU6(x + 3) / 6 | Howard et al., *Searching for MobileNetV3*, ICCV, 2019, arXiv:1905.02244 |
| Snake | f(x) = x + (1/α)·sin^2(α·x) = x − (1/(2α))·cos(2α·x) + 1/(2α) | Liu, Hartwig & Ueda, *Neural Networks Fail to Learn Periodic Functions and How to Fix It*, NeurIPS, 2020, arXiv:2006.08195 |
| Sine / SIREN | f(x) = sin(ω_0·x)，ω_0 为频率超参数 | Sitzmann, Martel, Bergman, Lindell & Wetzstein, *Implicit Neural Representations with Periodic Activation Functions*, NeurIPS, 2020, arXiv:2006.09661 |
| FReLU | f(x) = max(x, T(x))，T(x) 为深度可分离卷积得到的空间上下文 | Ma, Zhang & Sun, *Funnel Activation for Visual Recognition*, ECCV, 2020, arXiv:2007.11824 |

## 四、可学习 / 自适应激活函数

**表 4　可学习 / 自适应激活函数**

| 名称 | 公式 | 论文出处 |
|---|---|---|
| PAU（Padé Activation Unit） | f(x) = (a_0 + a_1·x + … + a_m·x^m) / (1 + b_1·x + … + b_n·x^n)，系数 a_j, b_k 可学习 | Molina, Schramowski & Kersting, *Padé Activation Units: End-to-end Learning of Flexible Activation Functions in Deep Networks*, ICLR, 2020, arXiv:1907.06732 |
| ACON-C | f(x) = (p_1 − p_2)·x·σ(β·(p_1 − p_2)·x) + p_2·x，p_1, p_2, β 可学习 | Ma, Zhang, Liu & Sun, *Activate or Not: Learning Customized Activation*, CVPR, 2021, arXiv:2009.04759 |
| Meta-ACON | f(x) = (p_1 − p_2)·x·σ(β(x)·(p_1 − p_2)·x) + p_2·x，β(x) 由超网络根据输入自适应生成 | Ma, Zhang, Liu & Sun, *Activate or Not: Learning Customized Activation*, CVPR, 2021, arXiv:2009.04759 |
| Dynamic ReLU（DY-ReLU） | f(x) = max_k { a_k(x)·(x − b_k(x)) }（k = 1…K），a_k(x), b_k(x) 由超函数根据全局上下文生成 | Chen, Dai, Liu, Chen, Yuan & Liu, *Dynamic ReLU*, ECCV, 2020, arXiv:2003.10027 |

## 五、门控线性单元与大模型激活

**表 5　门控线性单元与大模型激活**

| 名称 | 公式 | 论文出处 |
|---|---|---|
| GLU | GLU(x) = (xW + b) ⊗ σ(xV + c) | Dauphin, Fan, Auli & Grangier, *Language Modeling with Gated Convolutional Networks*, ICML, 2017, arXiv:1612.08083 |
| Bilinear | Bilinear(x) = (xW + b) ⊗ (xV + c) | Shazeer, *GLU Variants Improve Transformer*, 2020, arXiv:2002.05202 |
| ReGLU | ReGLU(x) = ReLU(xW + b) ⊗ (xV + c) | Shazeer, *GLU Variants Improve Transformer*, 2020, arXiv:2002.05202 |
| GEGLU | GEGLU(x) = GELU(xW + b) ⊗ (xV + c) | Shazeer, *GLU Variants Improve Transformer*, 2020, arXiv:2002.05202 |
| SwiGLU | SwiGLU(x) = Swish(xW + b) ⊗ (xV + c) | Shazeer, *GLU Variants Improve Transformer*, 2020, arXiv:2002.05202 |

## 六、概率化 / 输出层与特殊结构激活

**表 6　概率化 / 输出层与特殊结构激活**

| 名称 | 公式 | 论文出处 |
|---|---|---|
| Sparsemax | Sparsemax(z) = argmin_{p ∈ Δ^(d−1)} ‖p − z‖_2^2，Δ^(d−1) 为概率单纯形 | Martins & Astudillo, *From Softmax to Sparsemax: A Sparse Model of Attention and Multi-Label Classification*, ICML, 2016, arXiv:1602.02068 |
| α-entmax | entmax_α(z) = argmax_{p ∈ Δ^(d−1)} (pᵀ·z + H_αᵀ(p))，H_αᵀ 为 Tsallis 熵；α = 1 退化为 Softmax，α = 2 退化为 Sparsemax | Peters, Niculae & Martins, *Sparse Sequence-to-Sequence Models*, ACL, 2019, arXiv:1905.05702 |
| Gumbel-Softmax | y_i = exp((ln π_i + g_i)/τ) / ∑_j exp((ln π_j + g_j)/τ)，g_i ~ Gumbel(0, 1)，τ 为温度 | Jang, Gu & Poole, *Categorical Reparameterization with Gumbel-Softmax*, ICLR, 2017, arXiv:1611.01144；Maddison, Mnih & Teh, *The Concrete Distribution: A Continuous Relaxation of Discrete Random Variables*, ICLR, 2017, arXiv:1611.00712 |
| Squash（胶囊网络） | v_j = (‖s_j‖^2 / (1 + ‖s_j‖^2))·(s_j / ‖s_j‖) | Sabour, Frosst & Hinton, *Dynamic Routing Between Capsules*, NeurIPS, 2017, arXiv:1710.09829 |

## 七、项目实际采用的激活函数

本调研的完整清单用于背景参考；项目最终方案、对照组与消融结果见 [`new-activation-research.md`](new-activation-research.md) 与 [`missing-experiments.md`](missing-experiments.md)。当前实际使用的基线与提出函数包括：

**表 7　项目实际采用的激活函数与基线**

| 名称 | 公式 | 出处 |
|---|---|---|
| ReLU | max(0, x) | Nair & Hinton, ICML 2010；Glorot et al., AISTATS 2011 |
| SiLU / Swish | x·σ(x) | Elfwing et al., Neural Networks 2018, arXiv:1702.03118；Ramachandran et al., 2017, arXiv:1710.05941 |
| GELU | x·Φ(x) | Hendrycks & Gimpel, 2016, arXiv:1606.08415 |
| Mish | x·tanh(ln(1 + e^x)) | Misra, 2019, arXiv:1908.08681 |
| PReLU | max(0, x) + α_i·min(0, x) | He et al., ICCV 2015, arXiv:1502.01852 |
| DNLW-SiLU（v1 消融） | f_i(x) = γ_i·SiLU(x_i) / √(ε + (1/C)·∑_j w_j·SiLU(x_j)^2)，w = softplus(ũ) | 本项目（2026-12 旧版），见 `docs/new-activation-research.md` |
| DNLW-SiLU+（v1） | f_i(x) = γ_i·SiLU(x_i) / √(ε + (1/C)·∑_j w_j·SiLU(x_j)^2) + α_i·ReLU(x_i) | 本项目（2026-12 旧版），四数据集 3-seed 平均 62.17% |
| DNLW-PReLU+（v2） | f_i(x) = γ_i·φ_i(x) / √(ε + (1/C)·∑_j w_j·φ_j(x)^2) + α_i·(max(0, x_i) + s_i·min(0, x_i))，φ_i(x) = x_i·σ(β_i·x_i)，w_j = softplus(ũ_j) | 本项目（2026-12 上一版），四数据集 3-seed 平均 62.84% |
| **DNLW-PReLU++**（最终方案 v3） | f_i(x) = γ_i·φ_i(x) / √(ε + (1/C)·∑_j [w_j·φ_j(x)^2 + v_j·x_j^2]) + α_i·(max(0, x_i) + s_i·min(0, x_i)) + ρ_i·x_i，φ_i(x) = x_i·σ(β_i·x_i)，w_j = softplus(ũ_j)，v_j = softplus(ṽ_j) | 本项目提出（2026-12），四数据集 3-seed 受控平均 63.12%，4/4 数据集均值第一（ReLU 60.36%、SiLU 59.42%、GELU 60.72%、Mish 61.31%、PReLU 61.23%） |
