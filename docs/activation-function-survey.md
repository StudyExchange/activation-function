# 激活函数调研清单（名称 · 公式 · 论文出处）

> 范围说明：覆盖当前主流深度学习框架内置、经典神经网络文献、近十年代表性新激活函数，以及大模型/视觉/隐式神经表示中常用的激活函数；按类别整理，共 49 项。项目实际采用的激活函数见文末第七节及 [`activation-functions.md`](activation-functions.md)、[`new-activation-research.md`](new-activation-research.md)、[`missing-experiments.md`](missing-experiments.md)。公式中 $\sigma(x)=\frac{1}{1+e^{-x}}$，$\Phi(x)$ 为标准正态分布 CDF，$\mathrm{ReLU6}(x)=\min(\max(0,x),6)$。少数无原始论文的工程近似在出处中如实标明。

## 一、基础与经典激活函数

**表 1　基础与经典激活函数**

| 名称 | 公式 | 论文出处 |
|---|---|---|
| Identity（线性） | $f(x)=x$ | 无原始论文（线性变换，恒等映射） |
| Binary Step（阶跃） | $f(x)=\begin{cases}1,&x\ge 0\\0,&x<0\end{cases}$ | McCulloch & Pitts, *A Logical Calculus of the Ideas Immanent in Nervous Activity*, Bulletin of Mathematical Biophysics, 1943 |
| Sign（符号函数） | $f(x)=\operatorname{sgn}(x)=\begin{cases}1,&x>0\\0,&x=0\\-1,&x<0\end{cases}$ | Rosenblatt, *The Perceptron: A Probabilistic Model for Information Storage and Organization in the Brain*, Psychological Review, 1958 |
| Sigmoid / Logistic | $f(x)=\sigma(x)=\dfrac{1}{1+e^{-x}}$ | Rumelhart, Hinton & Williams, *Learning Representations by Back-propagating Errors*, Nature, 1986；Han & Moraga, *The Influence of the Sigmoid Function Parameters on the Speed of Backpropagation Learning*, IWANN, 1995 |
| Tanh（双曲正切） | $f(x)=\tanh(x)=\dfrac{e^{x}-e^{-x}}{e^{x}+e^{-x}}$ | LeCun, Bottou, Orr & Müller, *Efficient BackProp*, Neural Networks: Tricks of the Trade, 1998 |
| Hardtanh | $f(x)=\operatorname{clip}(x,-1,1)$ | 无原始论文（PyTorch 等框架内置的分段线性近似） |
| Hard Sigmoid（h-sigmoid） | $f(x)=\dfrac{\mathrm{ReLU6}(x+3)}{6}$ | Howard et al., *Searching for MobileNetV3*, ICCV, 2019, arXiv:1905.02244 |
| Softsign（ElliotSig） | $f(x)=\dfrac{x}{1+\lvert x\rvert}$ | Glorot & Bengio, *Understanding the Difficulty of Training Deep Feedforward Neural Networks*, AISTATS, 2010 |
| Softplus | $f(x)=\ln(1+e^{x})$ | Dugas et al., *Incorporating Second-Order Functional Knowledge for Better Option Pricing*, NIPS, 2000 |
| Softmax | $f_i(x)=\dfrac{e^{x_i}}{\sum_j e^{x_j}}$ | Bridle, *Probabilistic Interpretation of Feedforward Classification Network Outputs, with Relationships to Statistical Pattern Recognition*, NATO ASI Series, 1990 |
| LogSoftmax | $f_i(x)=x_i-\ln\sum_j e^{x_j}$ | 由 Softmax 取对数得到，无独立论文；参见 Bridle, 1990 |
| Gaussian / RBF | $f(x)=\exp\left(-\dfrac{x^2}{2\sigma^2}\right)$ 或 $\exp\left(-\dfrac{\lVert x-c\rVert^2}{2\sigma^2}\right)$ | Broomhead & Lowe, *Multivariable Functional Interpolation and Adaptive Networks*, Complex Systems, 1988 |

## 二、ReLU 族与分段线性函数

**表 2　ReLU 族与分段线性函数**

| 名称 | 公式 | 论文出处 |
|---|---|---|
| ReLU | $f(x)=\max(0,x)$ | Nair & Hinton, *Rectified Linear Units Improve Restricted Boltzmann Machines*, ICML, 2010；Glorot, Bordes & Bengio, *Deep Sparse Rectifier Neural Networks*, AISTATS, 2011 |
| ReLU6 | $f(x)=\min(\max(0,x),6)$ | Howard et al., *MobileNets: Efficient Convolutional Neural Networks for Mobile Vision Applications*, 2017, arXiv:1704.04861 |
| Leaky ReLU | $f(x)=\max(\alpha x,x)$，$\alpha$ 为小常数（常取 0.01） | Maas, Hannun & Ng, *Rectifier Nonlinearities Improve Neural Network Acoustic Models*, ICML, 2013 |
| PReLU | $f(x)=\max(0,x)+\alpha\min(0,x)$，$\alpha$ 为每通道可学习参数 | He, Zhang, Ren & Sun, *Delving Deep into Rectifiers: Surpassing Human-Level Performance on ImageNet Classification*, ICCV, 2015, arXiv:1502.01852 |
| RReLU | $f(x)=\max(\alpha x,x)$，训练时 $\alpha\sim U(l,u)$ 随机采样，测试时取 $\frac{l+u}{2}$ | Xu, Wang, Chen & Li, *Empirical Evaluation of Rectified Activations in Convolutional Network*, 2015, arXiv:1505.00853 |
| CReLU | $f(x)=\left[\mathrm{ReLU}(x),\ \mathrm{ReLU}(-x)\right]$（拼接） | Shang, Lu, Bai & Li, *Understanding and Improving Convolutional Neural Networks via Concatenated Rectified Linear Units*, ICML, 2016, arXiv:1603.05201 |
| ELU | $f(x)=\begin{cases}x,&x>0\\ \alpha(e^{x}-1),&x\le 0\end{cases}$ | Clevert, Unterthiner & Hochreiter, *Fast and Accurate Deep Network Learning by Exponential Linear Units (ELUs)*, ICLR, 2016, arXiv:1511.07289 |
| SELU | $f(x)=\lambda\begin{cases}x,&x>0\\ \alpha(e^{x}-1),&x\le 0\end{cases}$，$\alpha\approx1.67326$，$\lambda\approx1.05070$ | Klambauer, Unterthiner, Mayr & Hochreiter, *Self-Normalizing Neural Networks*, NeurIPS, 2017, arXiv:1706.02515 |
| CELU | $f(x)=\max(0,x)+\min\left(0,\ \alpha(e^{x/\alpha}-1)\right)$ | Barron, *Continuously Differentiable Exponential Linear Units*, 2017, arXiv:1704.07483 |
| PELU | $f(x)=\begin{cases}\frac{a}{b}x,&x\ge 0\\ a(e^{x/b}-1),&x<0\end{cases}$，$a,b>0$ 可学习 | Trottier, Giguère, Chaib-draa & Bengio, *Parametric Exponential Linear Unit for Deep Convolutional Neural Networks*, 2016, arXiv:1605.09332 |
| ISRLU | $f(x)=\begin{cases}x,&x\ge 0\\ \dfrac{x}{\sqrt{1+\alpha x^2}},&x<0\end{cases}$ | Carlile et al., *Improving Deep Learning by Inverse Square Root Linear Units (ISRLUs)*, 2017, arXiv:1710.09967 |
| ISRU | $f(x)=\dfrac{x}{\sqrt{1+\alpha x^2}}$ | Carlile et al., *Improving Deep Learning by Inverse Square Root Linear Units (ISRLUs)*, 2017, arXiv:1710.09967 |
| SQNL | $f(x)=\begin{cases}1,&x>2\\ x-\frac{x^2}{4},&0\le x\le 2\\ x+\frac{x^2}{4},&-2\le x<0\\ -1,&x<-2\end{cases}$ | Wuraola & Patel, *SQNL: A New Computationally Efficient Activation Function*, IJCNN, 2018, DOI:10.1109/IJCNN.2018.8489043 |
| SReLU | $f(x)=\begin{cases}t_l+a_l(x-t_l),&x\le t_l\\ x,&t_l<x<t_r\\ t_r+a_r(x-t_r),&x\ge t_r\end{cases}$，$t_l,t_r,a_l,a_r$ 可学习 | Jin, Xu, Feng, Wei, Xiong & Yan, *Deep Learning with S-Shaped Rectified Linear Activation Units*, AAAI, 2016, arXiv:1512.07030 |
| Maxout | $f(x)=\max_{j\in\{1,\dots,k\}} z_j$，$z_j=w_j^{\top}x+b_j$（对 $k$ 个仿射变换取最大，也可作用于卷积特征图） | Goodfellow, Warde-Farley, Mirza, Courville & Bengio, *Maxout Networks*, ICML, 2013, arXiv:1302.4389 |

## 三、平滑非单调激活函数

**表 3　平滑非单调激活函数**

| 名称 | 公式 | 论文出处 |
|---|---|---|
| GELU | $f(x)=x\Phi(x)=\frac{x}{2}\left(1+\operatorname{erf}\frac{x}{\sqrt{2}}\right)$；近似式 $f(x)\approx\frac{x}{2}\left(1+\tanh\left(\sqrt{\frac{2}{\pi}}(x+0.044715x^3)\right)\right)$ | Hendrycks & Gimpel, *Gaussian Error Linear Units (GELUs)*, 2016, arXiv:1606.08415 |
| SiLU | $f(x)=x\sigma(x)=\dfrac{x}{1+e^{-x}}$ | Elfwing, Uchibe & Doya, *Sigmoid-Weighted Linear Units for Neural Network Function Approximation in Reinforcement Learning*, Neural Networks, 2018, arXiv:1702.03118 |
| Swish | $f(x)=x\sigma(\beta x)=\dfrac{x}{1+e^{-\beta x}}$，$\beta$ 可取常数或可学习 | Ramachandran, Zoph & Le, *Searching for Activation Functions*, 2017, arXiv:1710.05941 |
| Mish | $f(x)=x\tanh(\ln(1+e^{x}))=x\tanh(\mathrm{softplus}(x))$ | Misra, *Mish: A Self Regularized Non-Monotonic Neural Activation Function*, 2019, arXiv:1908.08681 |
| LiSHT | $f(x)=x\tanh(x)$ | Roy, Manna, Dubey & Chaudhuri, *LiSHT: Non-Parametric Linearly Scaled Hyperbolic Tangent Activation Function for Neural Networks*, 2019, arXiv:1901.05894 |
| HardSwish（h-swish） | $f(x)=x\cdot\dfrac{\mathrm{ReLU6}(x+3)}{6}$ | Howard et al., *Searching for MobileNetV3*, ICCV, 2019, arXiv:1905.02244 |
| Snake | $f(x)=x+\dfrac{1}{\alpha}\sin^2(\alpha x)=x-\dfrac{1}{2\alpha}\cos(2\alpha x)+\dfrac{1}{2\alpha}$ | Liu, Hartwig & Ueda, *Neural Networks Fail to Learn Periodic Functions and How to Fix It*, NeurIPS, 2020, arXiv:2006.08195 |
| Sine / SIREN | $f(x)=\sin(\omega_0 x)$，$\omega_0$ 为频率超参数 | Sitzmann, Martel, Bergman, Lindell & Wetzstein, *Implicit Neural Representations with Periodic Activation Functions*, NeurIPS, 2020, arXiv:2006.09661 |
| FReLU | $f(x)=\max(x,\ T(x))$，$T(x)$ 为深度可分离卷积得到的空间上下文 | Ma, Zhang & Sun, *Funnel Activation for Visual Recognition*, ECCV, 2020, arXiv:2007.11824 |

## 四、可学习 / 自适应激活函数

**表 4　可学习 / 自适应激活函数**

| 名称 | 公式 | 论文出处 |
|---|---|---|
| PAU（Padé Activation Unit） | $f(x)=\dfrac{\sum_{j=0}^{m}a_jx^j}{1+\sum_{k=1}^{n}b_kx^k}$，系数 $a_j,b_k$ 可学习 | Molina, Schramowski & Kersting, *Padé Activation Units: End-to-end Learning of Flexible Activation Functions in Deep Networks*, ICLR, 2020, arXiv:1907.06732 |
| ACON-C | $f(x)=(p_1-p_2)x\cdot\sigma\left(\beta(p_1-p_2)x\right)+p_2x$，$p_1,p_2,\beta$ 可学习 | Ma, Zhang, Liu & Sun, *Activate or Not: Learning Customized Activation*, CVPR, 2021, arXiv:2009.04759 |
| Meta-ACON | $f(x)=(p_1-p_2)x\cdot\sigma\left(\beta(x)(p_1-p_2)x\right)+p_2x$，$\beta(x)$ 由超网络根据输入自适应生成 | Ma, Zhang, Liu & Sun, *Activate or Not: Learning Customized Activation*, CVPR, 2021, arXiv:2009.04759 |
| Dynamic ReLU（DY-ReLU） | $f(x)=\max_{1\le k\le K}\left\{a_k(x)(x-b_k(x))\right\}$，$a_k(x),b_k(x)$ 由超函数根据全局上下文生成 | Chen, Dai, Liu, Chen, Yuan & Liu, *Dynamic ReLU*, ECCV, 2020, arXiv:2003.10027 |

## 五、门控线性单元与大模型激活

**表 5　门控线性单元与大模型激活**

| 名称 | 公式 | 论文出处 |
|---|---|---|
| GLU | $\mathrm{GLU}(x)=(x W+b)\otimes\sigma(x V+c)$ | Dauphin, Fan, Auli & Grangier, *Language Modeling with Gated Convolutional Networks*, ICML, 2017, arXiv:1612.08083 |
| Bilinear | $\mathrm{Bilinear}(x)=(xW+b)\otimes(xV+c)$ | Shazeer, *GLU Variants Improve Transformer*, 2020, arXiv:2002.05202 |
| ReGLU | $\mathrm{ReGLU}(x)=\mathrm{ReLU}(xW+b)\otimes(xV+c)$ | Shazeer, *GLU Variants Improve Transformer*, 2020, arXiv:2002.05202 |
| GEGLU | $\mathrm{GEGLU}(x)=\mathrm{GELU}(xW+b)\otimes(xV+c)$ | Shazeer, *GLU Variants Improve Transformer*, 2020, arXiv:2002.05202 |
| SwiGLU | $\mathrm{SwiGLU}(x)=\mathrm{Swish}(xW+b)\otimes(xV+c)$ | Shazeer, *GLU Variants Improve Transformer*, 2020, arXiv:2002.05202 |

## 六、概率化 / 输出层与特殊结构激活

**表 6　概率化 / 输出层与特殊结构激活**

| 名称 | 公式 | 论文出处 |
|---|---|---|
| Sparsemax | $\mathrm{Sparsemax}(z)=\arg\min_{p\in\Delta^{d-1}}\lVert p-z\rVert_2^2$，$\Delta^{d-1}$ 为概率单纯形 | Martins & Astudillo, *From Softmax to Sparsemax: A Sparse Model of Attention and Multi-Label Classification*, ICML, 2016, arXiv:1602.02068 |
| α-entmax | $\mathrm{entmax}_\alpha(z)=\arg\max_{p\in\Delta^{d-1}}\left(p^{\top}z+H_\alpha^{T}(p)\right)$，$H_\alpha^{T}$ 为 Tsallis 熵；$\alpha=1$ 退化为 Softmax，$\alpha=2$ 退化为 Sparsemax | Peters, Niculae & Martins, *Sparse Sequence-to-Sequence Models*, ACL, 2019, arXiv:1905.05702 |
| Gumbel-Softmax | $y_i=\dfrac{\exp\left((\ln\pi_i+g_i)/\tau\right)}{\sum_j\exp\left((\ln\pi_j+g_j)/\tau\right)}$，$g_i\sim\mathrm{Gumbel}(0,1)$，$\tau$ 为温度 | Jang, Gu & Poole, *Categorical Reparameterization with Gumbel-Softmax*, ICLR, 2017, arXiv:1611.01144；Maddison, Mnih & Teh, *The Concrete Distribution: A Continuous Relaxation of Discrete Random Variables*, ICLR, 2017, arXiv:1611.00712 |
| Squash（胶囊网络） | $v_j=\dfrac{\lVert s_j\rVert^2}{1+\lVert s_j\rVert^2}\cdot\dfrac{s_j}{\lVert s_j\rVert}$ | Sabour, Frosst & Hinton, *Dynamic Routing Between Capsules*, NeurIPS, 2017, arXiv:1710.09829 |

## 七、项目实际采用的激活函数

本调研的完整清单用于背景参考；项目最终方案、对照组与消融结果见 [`new-activation-research.md`](new-activation-research.md) 与 [`missing-experiments.md`](missing-experiments.md)。当前实际使用的基线与提出函数包括：

**表 7　项目实际采用的激活函数与基线**

| 名称 | 公式 | 出处 |
|---|---|---|
| ReLU | $\max(0,x)$ | Nair & Hinton, ICML 2010；Glorot et al., AISTATS 2011 |
| SiLU / Swish | $x\sigma(x)$ | Elfwing et al., Neural Networks 2018, arXiv:1702.03118；Ramachandran et al., 2017, arXiv:1710.05941 |
| GELU | $x\Phi(x)$ | Hendrycks & Gimpel, 2016, arXiv:1606.08415 |
| Mish | $x\tanh(\ln(1+e^x))$ | Misra, 2019, arXiv:1908.08681 |
| PReLU | $\max(0,x)+\alpha_i\min(0,x)$ | He et al., ICCV 2015, arXiv:1502.01852 |
| DNLW-SiLU（v1 消融） | $f_i(x)=\gamma_i\mathrm{SiLU}(x_i)/\sqrt{\epsilon+\frac1C\sum_j w_j\mathrm{SiLU}(x_j)^2}$，$w=\operatorname{softplus}(\tilde w)$ | 本项目（2026-12 上一版），见 `docs/new-activation-research.md` |
| DNLW-SiLU+（上一版 v1） | $f_i(x)=\gamma_i\mathrm{SiLU}(x_i)/\sqrt{\epsilon+\frac1C\sum_j w_j\mathrm{SiLU}(x_j)^2}+\alpha_i\operatorname{ReLU}(x_i)$ | 本项目（2026-12 上一版），四数据集 3-seed 平均 62.17% |
| **DNLW-PReLU+**（最终方案） | $f_i(x)=\gamma_i\phi_i(x)/\sqrt{\epsilon+\frac1C\sum_j w_j\phi_j(x)^2}+\alpha_i(\max(0,x_i)+s_i\min(0,x_i))$，$\phi_i(x)=x_i\sigma(\beta_i x_i)$，$w_j=\operatorname{softplus}(\tilde w_j)$ | 本项目提出（2026-12），四数据集 3-seed 受控平均 62.84%，4/4 数据集均值第一（ReLU 60.36%、SiLU 59.42%、GELU 60.72%、Mish 61.31%、PReLU 61.23%） |
