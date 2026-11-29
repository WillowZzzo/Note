---
title: "AI Infra 数学基础（四）：从 Token Embedding 到 Attention 的基本原理"
aliases:
  - Token Embedding 与 Attention
  - Attention 基础原理
tags:
  - AI-Infra
  - 数学基础
  - Transformer
  - Token
  - Embedding
  - Attention
status: 已审核
---

# AI Infra 数学基础（四）：从 Token Embedding 到 Attention 的基本原理

> [!abstract] 本文要解决的问题
> 大语言模型如何将文本转换为能够参与矩阵运算的数字？为什么 Token 需要位置信息？为什么 Transformer 需要 Attention？Attention 如何让不同 Token 之间的信息发生交互？

本文承接前三篇笔记，从神经网络的输入开始，逐步建立 Transformer 中 Attention 的基本计算思想。本篇暂不展开 Q、K、V、Softmax 和多头注意力的内部计算，这些概念留待后续专题推导。

---

## 1. 为什么文本需要转换成向量？

神经网络的基本计算建立在数值运算之上，例如：

$$
Y=XW
$$

但大语言模型接收的输入通常是文本。例如：

> 我喜欢苹果

文字无法直接作为矩阵中的数值参与计算。模型需要先把文本转换为数值表示。

**图 1：从文本到数值矩阵**

```mermaid
flowchart TD
    A["输入文本：我喜欢苹果"] --> B["Tokenizer：切分并编号"]
    B --> C["示例：我→101，喜欢→205，苹果→308"]
    C --> D["Embedding：按 Token ID 查询向量"]
    D --> E["形成输入特征矩阵 X"]
```

这里的 Token 切分方式和编号仅用于教学示例。实际 Tokenizer 可能把同一句话切成不同的 Token。

### 1.1 Token 与 Token ID

Token 是语言模型处理文本时使用的离散单位。一个 Token 不一定对应一个汉字或完整单词，也可能是词语的一部分、标点或其他文本片段。

Tokenizer 将文本转换成 Token 序列，并为每个 Token 查找对应的整数 ID。

| Token | Token ID（示例） |
|---|---:|
| 我 | 101 |
| 喜欢 | 205 |
| 苹果 | 308 |

但 Token ID 本质上只是**词表索引**。

ID 为 308 的 Token 并不比 ID 为 101 的 Token 具有三倍的语义特征，因此不能把 Token ID 的数值大小理解为语义特征。

---

## 2. Embedding：如何将 Token ID 转换为向量？

Embedding（嵌入）负责将离散 Token ID 映射为连续的数值向量。

一种常见实现是维护可学习的 Embedding 矩阵：

$$
E\in\mathbb R^{V\times d}
$$

其中：

- $V$：词表大小（Vocabulary Size）。
- $d$：Embedding 维度。
- $E$：Embedding 权重矩阵。

假设词表有 1000 个 Token，每个 Token 使用 4 个特征：

$$
E\in\mathbb R^{1000\times4}
$$

可以将它理解成一张查找表。

| Token ID | 特征 1 | 特征 2 | 特征 3 | 特征 4 |
|---|---:|---:|---:|---:|
| 101 | 0.2 | 0.5 | -0.1 | 0.8 |
| 205 | 0.7 | -0.3 | 0.4 | 0.1 |
| 308 | 0.6 | 0.2 | 0.9 | -0.4 |

例如：

$$
\operatorname{Embedding}(308)
=[0.6,\ 0.2,\ 0.9,\ -0.4]
$$

于是一个整数编号被映射为四维向量。这些示例特征列没有预先规定的具体语义；真实模型中的 Embedding 参数通常通过训练学习得到。

### 2.1 Embedding 与普通矩阵乘法的区别

| 运算 | 主要作用 |
|---|---|
| Embedding 查表 | 根据 Token ID 取出对应向量 |
| 线性层 $Y=XW$ | 使用权重重新组合已有特征 |

Embedding 查表在数学上可以表示为独热向量与矩阵相乘，但实际实现通常直接按索引读取。

### 2.2 多个 Token 如何组成输入矩阵？

假设序列包含 3 个 Token，每个 Token 的 Embedding 维度是 4。按行排列：

$$
X=
\begin{bmatrix}
0.2&0.5&-0.1&0.8\\
0.7&-0.3&0.4&0.1\\
0.6&0.2&0.9&-0.4
\end{bmatrix}
$$

因此：

$$
\boxed{X\in\mathbb R^{3\times4}}
$$

- 3 行对应 3 个 Token。
- 4 列对应每个 Token 的 4 个特征。

推广到一般情况：

$$
\boxed{X\in\mathbb R^{L\times d}}
$$

其中 $L$ 为序列长度（Token 数量），$d$ 为每个 Token 的特征维度。

例如 100 个 Token、每个 4096 维：

$$
X\in\mathbb R^{100\times4096}
$$

这就把输入文本转换成了神经网络可以处理的数值矩阵。

---

## 3. 为什么 Transformer 需要位置信息？

考虑：

- 猫追狗
- 狗追猫

两句话包含相同的 Token，但顺序不同，含义也不同。

若仅使用 Token Embedding，每个 Token 的初始向量只由 Token ID 决定。例如，“猫”的 Embedding 不会仅因为它出现在第一或第三个位置就自动改变。

### 3.1 共享线性变换无法自行编码位置

考虑：

$$
Y=XW
$$

如果重新排列 $X$ 的行，$Y$ 的行也会相应重新排列，因为每个 Token 使用同一套权重 $W$。

因此，**共享线性层不会自行产生 Token 所处位置的信息**。类似地，不使用位置编码和位置相关掩码的普通 Self-Attention，也不会天然知道 Token 的绝对位置。

因此需要引入能够表达顺序的机制。

### 3.2 一种直观方案：加入位置向量

假设：

$$
E_{\text{猫}}=[1,0]
$$

位置向量：

$$
P_1=[0.1,0],\qquad P_3=[0.3,0]
$$

如果“猫”在位置 1：

$$
X_1=E_{\text{猫}}+P_1=[1.1,0]
$$

如果“猫”在位置 3：

$$
X_3=E_{\text{猫}}+P_3=[1.3,0]
$$

可以概括为：

$$
\boxed{X_i=E_{\text{Token}_i}+P_i}
$$

同一个 Token 在不同位置，可以得到不同的输入表示。这是一种位置编码方式，不意味着所有 Transformer 都直接使用向量相加。

### 3.3 RoPE：另一种位置编码思路

现代大语言模型常采用 RoPE（Rotary Position Embedding，旋转位置编码）。它通常不是直接在 Embedding 上相加位置向量，而是根据 Token 位置，对 Attention 中的 Query、Key 向量进行旋转。

| 方式 | 基本思想 |
|---|---|
| 位置向量相加 | 把位置向量加入 Token 表示 |
| RoPE | 对 Attention 的 Q、K 进行位置相关旋转 |

RoPE 的具体计算需要先理解 Q、K 与向量点积，故此处只作概念介绍。

> [!important] 位置信息的作用
> 让模型能够利用 Token 的顺序或相对位置关系。

---

## 4. 为什么还需要 Attention？

经过 Embedding 和位置处理后，每个 Token 都有自己的特征表示。但一个 Token 的具体含义往往需要结合其他 Token 才能确定。

例如：

> 我买了一个苹果，它很甜。

> 我买了一部苹果手机，它很贵。

两句话中的“它”，需要参考前文才能理解指代对象。

如果仅使用逐 Token 的 FFN：

$$
Y_i=\operatorname{FFN}(X_i)
$$

每个 Token 的特征在 FFN 中分别进行变换；FFN 的矩阵乘法本身不直接让不同 Token 交换信息。

因此 Transformer 需要一种机制，让 Token 能够利用上下文中其他位置的信息：**Attention（注意力机制）**。

---

## 5. Attention 的核心思想：动态加权求和

可以先将 Attention 理解成两步：

1. **计算注意力权重**：决定当前 Token 对允许关注的其他位置分配多少权重。
2. **对信息向量加权求和**：利用这些权重组合不同位置的信息，生成新的表示。

**图 2：Attention 的概念流程**

```mermaid
flowchart TD
    A["当前 Token 与允许关注的位置"] --> B["计算各位置的注意力权重"]
    B --> C["依据权重对 Value 向量加权求和"]
    C --> D["得到当前 Token 的 Attention 输出"]
```

假设当前 Token 参考三个位置，注意力权重为：

| 位置 | 注意力权重 |
|---|---:|
| Token A | 0.6 |
| Token B | 0.3 |
| Token C | 0.1 |

权重之和：

$$
0.6+0.3+0.1=1
$$

这些数值在此仅作示例。真实模型会根据输入计算注意力权重。

### 5.1 Attention 的数值计算

假设三个位置提供的信息向量为：

$$
V_A=[2,0],\quad V_B=[0,4],\quad V_C=[1,2]
$$

按权重加权求和：

$$
O=0.6V_A+0.3V_B+0.1V_C
$$

代入：

$$
O=0.6[2,0]+0.3[0,4]+0.1[1,2]
$$

分别计算：

$$
\begin{aligned}
0.6[2,0]&=[1.2,0]\\
0.3[0,4]&=[0,1.2]\\
0.1[1,2]&=[0.1,0.2]
\end{aligned}
$$

相加：

$$
O=[1.2,0]+[0,1.2]+[0.1,0.2]
$$

得到：

$$
\boxed{O=[1.3,1.4]}
$$

**图 3：Attention 加权求和**

```mermaid
flowchart TD
    A["Token A：0.6 × [2,0] = [1.2,0]"]
    B["Token B：0.3 × [0,4] = [0,1.2]"]
    C["Token C：0.1 × [1,2] = [0.1,0.2]"]
    A --> SUM["对应位置相加"]
    B --> SUM
    C --> SUM
    SUM --> O["输出 O = [1.3,1.4]"]
```

需要区分：

- **Attention 权重**：决定各位置的信息在当前加权求和中的比例。
- **Value 向量**：提供被加权的信息内容。
- **Attention 输出**：这些信息加权求和形成的新向量。

高注意力权重不必然意味着对应 Value 的数值更大，也不能简单将其解释为模型判断的全部依据。

### 5.2 与普通线性层有什么区别？

普通线性层：

$$
Y=XW
$$

其中 $W$ 是训练得到的权重参数，在通常推理过程中保持固定。

Attention：

$$
\boxed{O_i=\sum_j a_{ij}V_j}
$$

其中：

- $i$：当前需要更新的 Token 位置。
- $j$：可被关注的 Token 位置。
- $a_{ij}$：当前位置对位置 $j$ 的注意力权重。
- $V_j$：位置 $j$ 提供的 Value 向量。

**注意力权重是根据当前输入动态计算的。** 不同句子和不同 Token 的注意力权重可以不同，因此模型能根据上下文灵活组合信息。

> [!note] 因果注意力
> 自回归大语言模型通常使用因果掩码，让当前位置只能关注自己及之前的 Token，而不能查看后续 Token。其具体实现留待 QKV 与 Attention 计算专题。

---

## 6. FFN 与 Attention 的区别

| 维度 | FFN | Attention |
|---|---|---|
| 主要作用 | 特征变换 | 跨 Token 信息交互 |
| 计算对象 | 每个 Token 的隐藏特征 | 多个 Token 的表示 |
| 核心思想 | 线性变换与非线性组合 | 动态计算权重并加权求和 |
| 是否直接混合不同 Token 的信息 | 否 | 是 |

简要理解为：

**Attention 负责从上下文收集信息，FFN 负责进一步处理各 Token 的隐藏特征。**

两者在 Transformer 中协同工作，但具体组合方式属于后续 Transformer Block 的内容。

---

## 7. 全文知识总结

**图 4：从文本到 Attention 的知识链**

```mermaid
flowchart TD
    A["文本：自然语言输入"] --> B["Tokenizer：转换为 Token ID"]
    B --> C["Embedding：映射为连续向量"]
    C --> D["位置信息：利用顺序与位置关系"]
    D --> E["Attention：动态加权收集其他位置的信息"]
    E --> F["新的隐藏表示：包含聚合的上下文信息"]
```

核心结论：

1. Token ID 是离散符号索引，不直接表示语义特征。
2. Embedding 将 Token 映射为可学习的连续向量。
3. 多个 Token 的向量按行组织，可形成形状为 $L\times d$ 的特征矩阵。
4. 位置信息帮助 Transformer 利用输入顺序或相对位置。
5. Attention 的核心计算思想是根据动态权重，对不同位置提供的信息向量进行加权求和。
6. FFN 和 Attention 承担不同职责：前者进行逐 Token 特征变换，后者进行跨 Token 信息交互。

---

## 8. 后续知识衔接

目前的关键问题：

$$
O_i=\sum_j a_{ij}V_j
$$

**注意力权重 $a_{ij}$ 究竟如何计算？**

后续按以下顺序学习：

**向量点积 → Query 与 Key 的相关性计算 → Softmax → Value 加权求和 → 完整 Self-Attention。**

这部分暂不并入笔记 04，避免一次引入过多新知识。

---

## 延伸学习

- [[AI_Infra_数学基础02_从线性变换到多层神经网络]]：线性变换、非线性与隐藏表示。
- [[AI_Infra_数学基础03_FFN的数学原理与张量并行实现]]：FFN 的内部计算与多 GPU 并行。
- [[Query Key Value]]：注意力权重如何生成？
- [[Softmax]]：如何把相关性分数变为归一化的注意力权重？
- [[Transformer Block]]：Attention、FFN 和残差连接如何组合？

> [!info] 笔记定位
> 本篇解释 Attention 为什么需要存在，以及其加权求和的基本数学思想；QKV、Softmax 和多头注意力留待后续专题。
