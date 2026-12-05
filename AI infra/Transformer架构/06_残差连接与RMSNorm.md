---
title: "06_残差连接与RMSNorm"
aliases:
  - "残差连接与 RMSNorm"
  - "AI Infra 数学基础：残差连接与归一化"
tags:
  - AI-Infra
  - Transformer
  - Residual
  - RMSNorm
status: 已审核
---

# 06_残差连接与RMSNorm

> [!abstract] 本篇核心问题
> Transformer 中为什么既需要残差连接（Residual Connection），又需要归一化（Normalization）？它们分别解决什么问题？

## 1. 残差连接：为什么要把输入加回来？

Transformer Block 的 Attention 和 FFN 都会对输入特征进行变换。

假设某个 Token 的隐藏向量为：

$$
X=[0,1]
$$

Attention 聚合到的上下文信息为：

$$
F(X)=[2,0]
$$

如果直接使用模块输出，得到：

$$
Y=F(X)=[2,0]
$$

而使用残差连接：

$$
\boxed{Y=X+F(X)}
$$

$$
Y=[0,1]+[2,0]=[2,1]
$$

残差连接让模块能够在原有特征的基础上叠加新的计算结果。

但这不代表没有残差就一定会丢失原有信息。模块本身也可能学会保留输入。残差的意义是显式提供一条直接路径。

### 1.1 残差对梯度传播有什么帮助？

先回顾一个简单的求导规则：

$$
\frac{dx}{dx}=1
$$

假设：

$$
Y=X+F(X)
$$

在一维情况下，对 X 求导：

$$
\boxed{\frac{dY}{dX}=1+F'(X)}
$$

其中：

- $1$：来自输入 X 的直接路径。
- $F'(X)$：来自模块内部计算路径。

假设：

$$
F(X)=0.1X
$$

没有残差时：

$$
Y=0.1X,\qquad \frac{dY}{dX}=0.1
$$

有残差时：

$$
Y=X+0.1X=1.1X
$$

$$
\frac{dY}{dX}=1.1
$$

在这个例子中，即使模块内部导数只有 0.1，残差仍提供了导数贡献为 1 的直接路径。

**残差连接让梯度不必完全依赖模块内部的导数逐层传递，因此有助于深层网络的训练。**

> [!note] 向量情况下
> 当 X 是向量时，对应的导数是雅可比矩阵，直接路径贡献的是单位矩阵 $I$，即 $J_Y=I+J_F$。上述例子使用一维标量，帮助直观理解。

残差不保证梯度恒等于 1，也无法彻底消除梯度消失或爆炸。

---

## 2. RMSNorm：为什么需要衡量向量幅度？

残差连接可以保留原有特征，但随着网络逐层计算，隐藏特征的数值尺度可能发生变化。

例如：

$$
X=[100,-100]
$$

它的算术和为：

$$
100+(-100)=0
$$

但这不代表向量的数值幅度很小。

假设后续线性层使用：

$$
W=\begin{bmatrix}1\\-1\end{bmatrix}
$$

那么：

$$
XW=100+100=200
$$

因此，算术和不能可靠衡量向量的整体幅度。

我们需要一个不受正负抵消影响的尺度指标。

### 2.1 从向量长度到 RMS

考虑：

$$
X=[3,4]
$$

根据勾股定理，其欧几里得长度为：

$$
\|X\|_2=\sqrt{3^2+4^2}=5
$$

但向量长度会受到维度数量影响。

例如：

$$
A=[1,1],\qquad B=[1,1,1,1]
$$

A 的长度为 $\sqrt2$，B 的长度为 2。

虽然每个分量的幅度都是 1，但向量长度不同。

如果希望衡量每个维度的典型数值幅度，可以计算 **RMS（Root Mean Square，均方根）**：

$$
\boxed{
\operatorname{RMS}(X)=
\sqrt{\frac{x_1^2+x_2^2+\cdots+x_d^2}{d}}
}
$$

也可以写成：

$$
\boxed{\operatorname{RMS}(X)=\frac{\|X\|_2}{\sqrt d}}
$$

它通过三个步骤衡量向量整体幅度：

| 步骤 | 目的 |
|---|---|
| 平方 | 避免正负数相互抵消 |
| 求平均 | 避免指标仅因维度数量增加而增大 |
| 开平方 | 恢复到原始数值的量纲 |

因此，除以 $\sqrt d$ 并不是额外规定，而是平方平均再开平方的自然结果。

### 2.2 RMSNorm 如何调整向量尺度？

假设：

$$
X=[3,4]
$$

计算 RMS：

$$
\operatorname{RMS}(X)=\sqrt{\frac{9+16}{2}}
$$

$$
=\sqrt{12.5}\approx3.54
$$

每个分量除以 RMS：

$$
X'=\frac{[3,4]}{3.54}
$$

$$
\boxed{X'\approx[0.85,1.13]}
$$

此时：

$$
\operatorname{RMS}(X')\approx1
$$

归一化后的两个分量仍保持 3:4 的比例。

这说明 RMS 归一化不是把所有数字变成 1，而是把**整个向量的均方根尺度调整为 1**。

真实 RMSNorm 还包括可学习参数 $\gamma$ 和用于数值稳定的 $\epsilon$：

$$
\operatorname{RMSNorm}(X)
=
\frac{X}{\sqrt{\frac1d\sum_{i=1}^d x_i^2+\epsilon}}
\odot\gamma
$$

其中 $\gamma$ 用于学习各维度适合的缩放程度，因此实际 RMSNorm 的最终输出不一定具有 RMS 为 1 的性质。

---

## 3. 为什么 Transformer 需要 RMSNorm？

假设两个隐藏向量：

$$
A=[1,-1],\qquad B=[100,-100]
$$

B 只是 A 的 100 倍。

它们通过同一个线性层：

$$
W=\begin{bmatrix}1\\-1\end{bmatrix}
$$

得到：

$$
AW=2,\qquad BW=200
$$

说明输入尺度直接影响线性层输出。

对于 Attention：

$$
Q=XW_Q,\qquad K=XW_K
$$

其匹配分数来自 Q 和 K 的点积。若输入整体尺度发生变化，可能进一步放大匹配分数，从而影响 Softmax 的注意力分配。

RMSNorm 可以在模块计算前调整输入特征的整体尺度，降低后续计算对这种尺度变化的敏感性。

> [!important] 不要误解归一化
> Norm 的目标不是让所有数字尽可能小，而是让模块面对更可控的输入尺度，从而有助于训练稳定性。

---

## 4. Residual 与 RMSNorm 如何协作？

我们已经知道：

- **Residual**：保留直接的信息和梯度传播路径。
- **RMSNorm**：调整模块接收到的隐藏特征尺度。

在常见的 Pre-Norm Transformer Block 中：

$$
\boxed{H=X+\operatorname{Attention}(\operatorname{RMSNorm}(X))}
$$

$$
\boxed{Y=H+\operatorname{FFN}(\operatorname{RMSNorm}(H))}
$$

**图：Pre-Norm Transformer Block（简化结构）**

~~~mermaid
flowchart TD
    X["输入隐藏状态 X"] --> N1["RMSNorm(X)"]
    N1 --> A["Attention"]
    A --> S1(("+"))
    X -->|"残差路径 X"| S1
    S1 --> H["隐藏状态 H"]
    H --> N2["RMSNorm(H)"]
    N2 --> F["FFN"]
    F --> S2(("+"))
    H -->|"残差路径 H"| S2
    S2 --> Y["Block 输出 Y"]
~~~

### 4.1 用“苹果很甜”继续手算

在 [[05_Transformer_Block工作原理|笔记 05]] 中，我们得到 Attention 残差后的特征：

$$
H=[2,1]
$$

现在将它送入 RMSNorm：

$$
\operatorname{RMS}(H)
=
\sqrt{\frac{2^2+1^2}{2}}
=\sqrt{2.5}\approx1.581
$$

所以：

$$
\hat H\approx[1.265,0.632]
$$

假设仍然使用笔记 05 的教学 FFN：

$$
z=\operatorname{ReLU}(f+s-2)
$$

没有 Norm 时：

$$
z=\operatorname{ReLU}(2+1-2)=1
$$

加入 Norm 后：

$$
z=\operatorname{ReLU}(1.265+0.632-2)=0
$$

可以看到，**归一化改变了模块接收到的数值，因此也可能改变模块的计算结果。**

这不表示加入 Norm 会让实际模型表现变差。真实模型的 FFN 权重会与它所采用的归一化结构一起训练。

在 Pre-Norm 中，残差相加仍使用归一化前的 H：

$$
Y=H+\operatorname{FFN}(\hat H)
$$

而不是直接用归一化后的 $\hat H$ 替代 H。

---

## 5. 本篇总结

| 机制 | 主要解决什么问题 | 关键数学原理 |
|---|---|---|
| Residual | 为特征和梯度提供直接路径 | $Y=X+F(X)$ |
| RMS | 衡量向量整体数值幅度 | 平方、平均、开平方 |
| RMSNorm | 调整模块输入特征的整体尺度 | 用向量除以 RMS，再应用可学习缩放 |
| Pre-Norm | 组合归一化与残差机制 | 先归一化进入模块，再与原输入相加 |

> [!success] 本篇最重要的理解
> **Residual 关注信息与梯度如何流动；RMSNorm 关注模块看到的数值尺度。**
>
> 两者并不冲突，而是在 Transformer 中协同工作。

## 相关笔记

- [[05_Transformer_Block工作原理|05：Transformer Block 工作原理]]
- [[04_Token_Embedding到Attention机制|04：Attention 机制]]
- [[03_FFN的原理与张量并行|03：FFN 原理与张量并行]]
