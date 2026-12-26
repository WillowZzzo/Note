---
title: "12_Transformer中的张量并行"
tags: [AI-Infra, Transformer, Tensor-Parallelism]
status: 已整理
---

# 12_Transformer中的张量并行

## 一、基本原理

一个 Transformer Block 主要包含 Attention 和 FFN 两个计算模块，以及归一化和残差连接。

```mermaid
flowchart TD
    X["输入隐藏状态"] --> N1["Norm"] --> A["Attention<br/>融合不同 Token 的信息"] --> R1["残差连接"]
    R1 --> N2["Norm"] --> F["FFN<br/>进行非线性特征变换"] --> R2["残差连接"] --> Y["输出隐藏状态"]
    classDef attn fill:#EAF2FC,stroke:#91B7D8,color:#315E88
    classDef ffn fill:#E7F4EB,stroke:#93C4AB,color:#36785B
    class A attn
    class F ffn
```

当模型规模较大时，可以将 Attention 和 FFN 中的权重矩阵拆分到不同 GPU 上，由多张 GPU 共同完成计算。

这种方式称为 **张量并行（Tensor Parallelism，TP）**，主要用于分摊权重显存和计算量。

## 二、Attention 的张量并行

假设采用 GQA 架构，使用两张 GPU 进行张量并行（TP = 2）。

| 模型参数 | 数值 |
|---|---:|
| 隐藏层维度 | 4 |
| Q Head 数量 | 4 |
| KV Head 数量 | 2 |
| Head 维度 | 1 |
| FFN 中间维度 | 8 |

本例采用简单的人工权重，省略 Norm、RoPE 等细节，重点观察 GPU 之间如何分配权重与合并结果。

### 2.1 QKV 投影：列并行

Attention 中的不同 Head 可以独立进行计算，因此可以将不同的 Head 分配给不同 GPU。

```mermaid
flowchart TD
    X["完整输入隐藏状态 X"] --> G0["GPU 0<br/>Q1、Q2<br/>共享 K1、V1"]
    X --> G1["GPU 1<br/>Q3、Q4<br/>共享 K2、V2"]
    classDef gpu0 fill:#DBEAFE,stroke:#91B7D8,color:#315E88
    classDef gpu1 fill:#DCFCE7,stroke:#93C4AB,color:#36785B
    class G0 gpu0
    class G1 gpu1
```

但是 Q、K、V 并不是直接存在的，而是由输入隐藏状态与投影权重矩阵相乘得到的。

$$
Q=XW_Q,\qquad K=XW_K,\qquad V=XW_V
$$

为了让不同 GPU 产生不同的 Q、K、V，可以将投影权重矩阵按列拆分。

![QKV 投影的列并行](assets/tp12-qkv-column.svg)

完整 QKV 投影权重矩阵（4 × 8，本例按 GQA 分组排列）拆成两个 4 × 4 的矩阵。两张 GPU 使用相同的完整输入，分别与各自颜色对应的权重相乘。

GPU 0 产生第一组 QKV，GPU 1 产生第二组 QKV。

这种按照输出特征拆分权重矩阵的方式，称为 **列并行（Column Parallelism）**。

### 2.2 各 GPU 独立计算 Attention

由于每张 GPU 已经拥有自己所负责的 Q Head 和对应的 KV Head（包括本地 KV Cache），因此可以独立完成 Attention 计算。

本篇不再展开 Attention 内部的计算过程，直接假设四个 Head 得到以下输出：

```mermaid
flowchart TD
    G0["GPU 0<br/>Q1、Q2"] --> A0["本地 Attention"] --> O0["Head 1、Head 2<br/>输出 [1, 1]"]
    G1["GPU 1<br/>Q3、Q4"] --> A1["本地 Attention"] --> O1["Head 3、Head 4<br/>输出 [2, 2]"]
    classDef gpu0 fill:#DBEAFE,stroke:#91B7D8,color:#315E88
    classDef gpu1 fill:#DCFCE7,stroke:#93C4AB,color:#36785B
    class G0,A0,O0 gpu0
    class G1,A1,O1 gpu1
```

这一过程不需要在两张 GPU 之间交换 Head 的计算结果。

### 2.3 输出投影：行并行

**为什么需要输出投影？**

不同 Attention Head 可以关注不同的信息，但最终需要将这些 Head 的信息融合起来，形成新的隐藏状态。

这一过程称为 **输出投影（Output Projection）**，使用权重矩阵 $W_O$ 进行线性变换。

```mermaid
flowchart TD
    A["Head 1、Head 2<br/>[1, 1]"] --> O["输出投影 Wₒ<br/>融合各 Head 信息"]
    B["Head 3、Head 4<br/>[2, 2]"] --> O
    O --> Y["Attention 输出<br/>[3, 5, 3, 4]"]
    classDef gpu0 fill:#DBEAFE,stroke:#91B7D8,color:#315E88
    classDef gpu1 fill:#DCFCE7,stroke:#93C4AB,color:#36785B
    classDef fusion fill:#EEEAF8,stroke:#B9ADD3,color:#67568A
    class A gpu0
    class B gpu1
    class O fusion
```

输出投影不是简单地拼接，而是利用权重矩阵重新组合各 Head 的信息。计算公式为：

$$
Y=OW_O
$$

其中 $O$ 表示各 Head 逻辑上拼接后的输出。这里的“输出投影”指 Attention 模块的输出投影，不是整个模型生成 Token 时的最终投影。

此时前两个 Head 的输出在 GPU 0，后两个 Head 的输出在 GPU 1。为了避免先将所有 Head 的输出收集起来，可以直接将输出投影权重矩阵按行拆分。

![Attention 输出投影的行并行](assets/tp12-attention-row.svg)

蓝色输入与蓝色权重相乘，绿色输入与绿色权重相乘。每张 GPU 得到的是完整输出的一部分贡献，需要通过 AllReduce（SUM）逐元素求和。

完成 AllReduce 后，两张 GPU 都得到完整且相同的输出 [3, 5, 3, 4]。

这种按照输入特征拆分权重矩阵的方式，称为 **行并行（Row Parallelism）**。

经过残差连接后，将 Attention 输出加回原始输入 [1, 2, 3, 4]，得到新的隐藏状态 [4, 7, 6, 8]，进入 FFN。

## 三、FFN 的张量并行

FFN 通常先将隐藏层映射到更高维的空间，进行非线性特征变换，再恢复到原来的隐藏层维度，以便进行残差连接。

```mermaid
flowchart TD
    X["输入（4 维）"] --> W1["第一层线性变换<br/>4 → 8 · 扩展特征维度"]
    W1 --> A["激活函数"] --> W2["第二层线性变换<br/>8 → 4 · 恢复隐藏层维度"] --> Y["输出（4 维）"]
    classDef first fill:#EAF2FC,stroke:#91B7D8,color:#315E88
    classDef second fill:#E7F4EB,stroke:#93C4AB,color:#36785B
    class W1 first
    class W2 second
```

### 3.1 第一层：列并行

假设 FFN 将隐藏层维度从 4 扩展至 8。

可以将 4 × 8 的权重矩阵按列拆分，每张 GPU 负责产生 4 个中间特征。

![FFN 第一层的列并行](assets/tp12-ffn-column.svg)

两张 GPU 各自完成矩阵乘法与本地激活函数计算，8 个中间特征分别保存在两张 GPU 上，无需卡间通信。

### 3.2 第二层：行并行

接下来需要通过第二层线性变换，将中间维度从 8 恢复至 4。

由于输入特征已经分开，可以直接将 8 × 4 的权重矩阵按行拆分，按照各 GPU 已有的中间特征分别进行计算。

![FFN 第二层的行并行](assets/tp12-ffn-row.svg)

通过 AllReduce 求和后，得到完整的 4 维输出。经过残差连接，完成整个 Transformer Block 的计算，两张 GPU 均拥有完整的输出隐藏状态，可以继续计算下一个 Block。

## 四、总结

### 4.1 为什么先列并行，再行并行？

因为列并行产生的局部特征，可以直接作为行并行的输入，省去中间特征的拼接操作，从而减少卡间通信。

| 概念 | 含义 |
|---|---|
| 列并行 | 按输出特征划分权重 |
| 行并行 | 按输入特征划分权重 |
| AllGather | 收集并拼接数据 |
| AllReduce（SUM） | 对各 GPU 的部分结果求和，并同步完整结果 |

### 4.2 Transformer Block 的完整并行流程

```mermaid
flowchart TD
    X["输入隐藏状态"] --> Q["Attention：QKV 投影<br/>列并行"]
    Q --> A["各 GPU 独立计算 Attention"]
    A --> O["输出投影<br/>行并行"]
    O --> R1["第 1 次 AllReduce"]
    R1 --> C1["残差连接"]
    C1 --> F1["FFN：扩展维度<br/>列并行"]
    F1 --> F2["非线性激活"]
    F2 --> F3["恢复维度<br/>行并行"]
    F3 --> R2["第 2 次 AllReduce"]
    R2 --> C2["残差连接"] --> N["下一个 Transformer Block"]
    classDef attn fill:#EAF2FC,stroke:#91B7D8,color:#315E88
    classDef ffn fill:#E7F4EB,stroke:#93C4AB,color:#36785B
    classDef comm fill:#EEEAF8,stroke:#B9ADD3,color:#67568A
    class Q,A,O attn
    class F1,F2,F3 ffn
    class R1,R2 comm
```

在经典 TP 实现中，一个 Transformer Block 通常包含两次 AllReduce：Attention 输出投影后一次，FFN 第二层线性变换后一次。

假设模型有 32 个 Block，一次前向传播就需要进行 64 次 AllReduce（仅计上述两处，实际通信次数和方式取决于模型结构与框架优化）。

这也是 GPU 之间的通信带宽和延迟会影响张量并行性能的原因。

相关笔记：[[01_矩阵与张量并行]]、[[03_FFN的原理与张量并行]]、[[05_Transformer_Block工作原理]]、[[06_残差连接与RMSNorm]]、[[10_MHA_GQA与MQA的原理]]。
