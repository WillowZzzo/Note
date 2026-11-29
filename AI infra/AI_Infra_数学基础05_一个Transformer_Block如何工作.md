---
title: "AI Infra 数学基础（五）：一个 Transformer Block 如何工作？"
aliases:
  - 一个 Transformer Block 如何工作
  - Attention 与 FFN 的协作
tags:
  - AI-Infra
  - 数学基础
  - Transformer
  - Attention
  - FFN
  - QKV
status: 已审核
---

# AI Infra 数学基础（五）：一个 Transformer Block 如何工作？

> [!abstract] 本篇核心问题
> 在 [[AI_Infra_数学基础04_从Token_Embedding到Attention基本原理|笔记 04]] 中，我们学习了 Attention 的计算原理。但 **Attention 与 FFN 究竟怎样协作？为什么 Attention 已经收集了上下文信息，还需要 FFN 进一步处理？**

本篇沿用 **“苹果很甜”** 的一个数字例子，串起 Token 特征、QKV、Attention 加权求和、FFN 和残差连接。暂时不讨论多层 Transformer、Logits 和自回归生成。

> [!warning] 教学模型的边界
> 本文的 Embedding、QKV 权重、特征语义及 FFN 参数均为**人为设计的教学数值**，不是从真实训练模型中读取。为突出主线，暂时**省略位置编码、Norm、Attention 输出投影**等细节，并使用一个极简的单头 Attention。以下近似结果均按两位小数理解。

---

## 1. 从 Token 的初始特征开始

假设输入文本：

> 苹果很甜

为了方便计算，假设 Tokenizer 将其拆成三个 Token：**苹果 / 很 / 甜**。

每个 Token 的 Embedding 只有两个特征。在本例中**人为设定**：

- 第一维 $f$：水果相关特征。
- 第二维 $s$：甜味相关特征。

| Token | 水果相关 $f$ | 甜味相关 $s$ | 特征向量 |
|---|---:|---:|---|
| 苹果 | 2 | 0 | $[2,0]$ |
| 很 | 0 | 0 | $[0,0]$ |
| 甜 | 0 | 1 | $[0,1]$ |

组成矩阵：

$$
\boxed{X=\begin{bmatrix}2&0\\0&0\\0&1\end{bmatrix}}
$$

矩阵形状为 $X\in\mathbb R^{3\times2}$：3 行是三个 Token，2 列是各 Token 的特征。

本篇只追踪最后一个 Token：

$$
X_{\text{甜}}=[0,1]
$$

> [!note] 关于特征的真实含义
> Token ID 是词表索引，Embedding 矩阵是训练得到的参数。实际大模型的隐藏维度一般无法像这个示例一样，人工解释为“水果”“甜味”。这里使用可解释的二维特征仅为观察计算关系。

---

## 2. Attention：让“甜”获得上下文信息

### 2.1 QKV 权重矩阵从哪里来？

在 [[AI_Infra_数学基础01_矩阵与张量并行|笔记 01]] 中，已经学习过：

$$
Y=XW
$$

Attention 使用三套权重，把当前隐藏特征 $X$ 投影为 Q、K、V：

$$
\boxed{Q=XW_Q,\quad K=XW_K,\quad V=XW_V}
$$

**这些 $W_Q,W_K,W_V$ 是模型训练得到的参数。** 训练开始时初始化，通过预测损失和反向传播不断调整；通常在推理期间保持固定。

Q、K、V 则是根据本次输入隐藏状态计算出来的结果。

| 模型参数 | 结果 | 主要作用 |
|---|---|---|
| $W_Q$ | Query（Q） | 发起查询 |
| $W_K$ | Key（K） | 用来匹配查询 |
| $W_V$ | Value（V） | 提供被聚合的信息 |

**W 是训练好的权重；Q、K、V 是此次前向计算的中间结果。**

### 2.2 用具体矩阵计算 QKV

为了方便手算，假设模型的权重为（人为设置的教学值）：

$$
W_Q=\begin{bmatrix}0\\1\end{bmatrix},\quad
W_K=\begin{bmatrix}0.35\\0\end{bmatrix},\quad
W_V=\begin{bmatrix}2&0\\0&0\end{bmatrix}
$$

分别将 $X$ 乘以三套权重：

$$
\begin{aligned}
Q=XW_Q
&=\begin{bmatrix}2&0\\0&0\\0&1\end{bmatrix}
\begin{bmatrix}0\\1\end{bmatrix}
=\boxed{\begin{bmatrix}0\\0\\1\end{bmatrix}}
\end{aligned}
$$

$$
\begin{aligned}
K=XW_K
&=\begin{bmatrix}2&0\\0&0\\0&1\end{bmatrix}
\begin{bmatrix}0.35\\0\end{bmatrix}
=\boxed{\begin{bmatrix}0.7\\0\\0\end{bmatrix}}
\end{aligned}
$$

$$
\begin{aligned}
V=XW_V
&=\begin{bmatrix}2&0\\0&0\\0&1\end{bmatrix}
\begin{bmatrix}2&0\\0&0\end{bmatrix}
=\boxed{\begin{bmatrix}4&0\\0&0\\0&0\end{bmatrix}}
\end{aligned}
$$

| Token | Q | K | V |
|---|---:|---:|---|
| 苹果 | 0 | 0.7 | $[4,0]$ |
| 很 | 0 | 0 | $[0,0]$ |
| 甜 | 1 | 0 | $[0,0]$ |

验证两个元素：

“甜”的 Query：

$$
Q_{\text{甜}}=[0,1]\begin{bmatrix}0\\1\end{bmatrix}=1
$$

“苹果”的 Key：

$$
K_{\text{苹果}}=[2,0]\begin{bmatrix}0.35\\0\end{bmatrix}=0.7
$$

此处 Q 和 K 只有一维，因此点积就是普通乘法；真实模型的 Q、K 通常维度更高。

**图 1：从隐藏特征生成 Q、K、V**

```mermaid
flowchart TD
 X["输入隐藏特征 X"] --> WQ["乘以 W_Q"] --> Q["Q：查询"]
 X --> WK["乘以 W_K"] --> K["K：匹配"]
 X --> WV["乘以 W_V"] --> V["V：提供信息"]
 Q --> S["QK^T 产生匹配分数"]
 K --> S
 S --> A["缩放、Mask、Softmax"]
 A --> O["对 V 加权求和"]
 V --> O
```

### 2.3 Q 与 K 计算匹配分数

现在只观察“甜”如何匹配三个 Key。

$$
Q_{\text{甜}}=1
$$

$$
\begin{aligned}
Q_{\text{甜}}\cdot K_{\text{苹果}}&=1\times0.7=0.7\\
Q_{\text{甜}}\cdot K_{\text{很}}&=1\times0=0\\
Q_{\text{甜}}\cdot K_{\text{甜}}&=1\times0=0
\end{aligned}
$$

得到原始匹配分数：

$$
\boxed{S_{\text{甜}}=[0.7,0,0]}
$$

在这个例子里 $d_k=1$，缩放因子 $\sqrt{d_k}=1$。因为“甜”处于最后一个位置，因果注意力允许它关注全部三个位置。

经过 Softmax 后，得到近似权重：

$$
\boxed{A_{\text{甜}}\approx[0.50,0.25,0.25]}
$$

| 被关注位置 | 匹配分数 | 近似权重 |
|---|---:|---:|
| 苹果 | 0.7 | 0.50 |
| 很 | 0 | 0.25 |
| 甜 | 0 | 0.25 |

这里只需要知道 Softmax 将原始匹配分数变成非负且总和为 1 的权重，**暂时无需推导指数运算**。

### 2.4 根据权重对 V 加权求和

三个 Value：

$$
V_{\text{苹果}}=[4,0],\qquad
V_{\text{很}}=[0,0],\qquad
V_{\text{甜}}=[0,0]
$$

因此：

$$
\begin{aligned}
O_{\text{甜}}
&\approx0.50[4,0]+0.25[0,0]+0.25[0,0]\\
&\approx\boxed{[2,0]}
\end{aligned}
$$

这就是 Attention 给“甜”聚合的上下文信息。

接下来通过**残差连接**，加回输入“甜”的原始隐藏特征：

$$
\begin{aligned}
H&=X_{\text{甜}}+O_{\text{甜}}\\
&\approx[0,1]+[2,0]\\
&\approx\boxed{[2,1]}
\end{aligned}
$$

> [!important] Attention 阶段结束
> 输入时，“甜”的特征是 $[0,1]$。经过 Attention 聚合信息与残差相加，在教学示例中得到约 $[2,1]$，同时包含水果相关和甜味相关特征。

---

## 3. FFN：为什么 Attention 后还要进一步加工？

[[AI_Infra_数学基础03_FFN的数学原理与张量并行实现|笔记 03]] 已经讲过 FFN 的一般形式：

$$
\operatorname{FFN}(H)=\phi(HW_1+b_1)W_2+b_2
$$

Attention 将其他 Token 的信息融合到当前特征中，但**聚合信息**和**进一步进行非线性特征加工**是两种不同的计算能力。

下面构造一个只有一个中间神经元的极简 FFN。

### 3.1 第一层：产生中间特征并激活

现在输入：

$$
H\approx[2,1]
$$

设置：

$$
W_1=\begin{bmatrix}1\\1\end{bmatrix},\qquad b_1=-2
$$

记 $H=[f,s]$，则：

$$
z=\operatorname{ReLU}(HW_1+b_1)
$$

即：

$$
\boxed{z=\operatorname{ReLU}(f+s-2)}
$$

其中：

$$
\operatorname{ReLU}(x)=\max(0,x)
$$

为看清激活函数的作用，比较三组输入：

| 输入情况 | $[f,s]$ | 激活前 $f+s-2$ | ReLU 后 $z$ |
|---|---|---:|---:|
| 只有水果相关特征 | $[2,0]$ | $2+0-2=0$ | **0** |
| 只有甜味相关特征 | $[0,1]$ | $0+1-2=-1$ | **0** |
| 两种特征同时存在 | $[2,1]$ | $2+1-2=1$ | **1** |

**同一个神经元，面对不同的特征组合，产生不同的激活结果。**

- 只有水果相关特征，得到 0。
- 只有甜味相关特征，激活前为负，经 ReLU 后变为 0。
- 两种特征同时存在，产生正激活 1。

因此 FFN 能利用非线性变换，进一步加工 Attention 融合后的特征。

> [!note] 教学简化
> 真实 FFN 包含大量中间神经元，其权重通过训练获得；不是预先写入“水果 + 甜味”这类固定语义规则。

### 3.2 第二层：将中间特征映射回隐藏维度

第一层得到一个标量：

$$
z=1
$$

但输入隐藏向量是二维的，因此再设置输出权重：

$$
W_2=\begin{bmatrix}0&1\end{bmatrix},\qquad b_2=[0,0]
$$

得到 FFN 输出：

$$
F=zW_2+b_2=\boxed{[0,1]}
$$

再通过 FFN 的残差连接：

$$
\begin{aligned}
H'&=H+F\\
&\approx[2,1]+[0,1]\\
&\approx\boxed{[2,2]}
\end{aligned}
$$

至此，一个简化 Block 中的 Attention 与 FFN 已经衔接起来。

---

## 4. 把一个 Block 的计算串起来

**图 2：“甜”的隐藏特征在简化 Block 中如何变化**

```mermaid
flowchart TD
 A["输入文本：苹果 很 甜"] --> B["Embedding：X 是 3×2 矩阵"]
 B --> C["训练好的 W_Q、W_K、W_V 投影出 Q、K、V"]
 C --> D["甜的 Q 与各 Key 匹配：0.7 / 0 / 0"]
 D --> E["Softmax：约 0.50 / 0.25 / 0.25"]
 E --> F["对 V 加权求和：O_甜 约 [2,0]"]
 F --> G["残差相加：H 约 [2,1]"]
 G --> I["FFN：线性 → ReLU → 线性"]
 I --> J["FFN 输出约 [0,1]"]
 J --> K["残差相加：Block 输出约 [2,2]"]
```

| 阶段 | 计算 | 结果 |
|---|---|---|
| 原始输入 | “甜”的特征 | $[0,1]$ |
| QKV 投影 | $Q=XW_Q$、$K=XW_K$、$V=XW_V$ | 得到各位置的 QKV |
| QK 匹配 | “甜”与三个 Key 点积 | $[0.7,0,0]$ |
| Softmax | 转成注意力权重 | 约 $[0.50,0.25,0.25]$ |
| Attention 聚合 | 权重与 V 加权求和 | 约 $[2,0]$ |
| Attention 残差 | $[0,1]+[2,0]$ | 约 $[2,1]$ |
| FFN | Linear → ReLU → Linear | 约 $[0,1]$ |
| FFN 残差 | $[2,1]+[0,1]$ | **约 $[2,2]$** |

> [!warning] 这不是真实 Block 的全部细节
> 本篇假设 Attention 输出可直接与原有二维隐藏状态相加，并略去 Norm、Attention 输出投影和位置编码。真实模型实现通常还涉及这些组件；本篇只保留理解 Attention 与 FFN **协作方式**所需的关键计算。

---

## 5. 本篇总结

| 模块 | 输入 | 核心计算 | 输出 |
|---|---|---|---|
| Attention | 当前 Token 与其他允许关注位置的隐藏特征 | QK 匹配、注意力权重、Value 聚合 | 上下文信息 |
| Attention 残差 | 原有特征 + Attention 输出 | 向量相加 | 融合后的隐藏特征 |
| FFN | 融合后的隐藏特征 | 两层线性变换及中间非线性激活 | 特征更新量 |
| FFN 残差 | FFN 输入 + FFN 输出 | 向量相加 | Block 的更新后特征 |

> [!success] 核心理解
> **Attention 主要负责跨 Token 聚合上下文信息；FFN 主要负责对融合后的特征进行逐 Token 的非线性加工。**
>
> 两者是互补的计算机制，并非绝对的语义分工：Attention 也能够变换特征，FFN 也不只负责某一种固定特征组合。

### 下一节

等这一节理解稳固，再单独学习：**Norm 与残差连接为什么存在，以及实际 Transformer Block 的完整结构。**

目前不继续加入多层 Transformer、Logits、自回归生成、Prefill 和 Decode。

---

## 相关笔记

- [[AI_Infra_数学基础01_矩阵与张量并行|笔记 01：矩阵乘法与张量并行]]
- [[AI_Infra_数学基础02_从线性变换到多层神经网络|笔记 02：多层网络与非线性]]
- [[AI_Infra_数学基础03_FFN的数学原理与张量并行实现|笔记 03：FFN 的数学原理]]
- [[AI_Infra_数学基础04_从Token_Embedding到Attention基本原理|笔记 04：Token Embedding 与 Attention]]
