---
title: "10_MHA_GQA与MQA的原理"
aliases:
  - "MHA、GQA 与 MQA"
  - "分组查询注意力"
tags:
  - AI-Infra
  - Transformer
  - Attention
  - MHA
  - GQA
  - MQA
status: 已整理
---

# 10_MHA_GQA与MQA的原理

> [!abstract] 核心问题
> MHA、GQA、MQA 在注意力头结构上有什么区别？GQA 如何通过组内共享 K、V 完成注意力计算？

前置知识：[[09_多头注意力机制]]、[[08_大模型推理流程与KV Cache]]。

## 一、为什么需要 GQA？

在普通多头注意力（MHA）中，每个 Query Head 都拥有对应的 Key Head 和 Value Head。

由于大模型推理时需要缓存历史 Token 的 K、V，随着注意力头数量、序列长度和并发数增加，KV Cache 会占用大量显存。

因此，可以尝试让多个 Query Head 共享 K、V，从而减少缓存开销。

## 二、三种注意力结构

以 4 个 Q Head 为简化示例：

~~~mermaid
flowchart TB
    subgraph MHA["MHA：一对一"]
        direction LR
        Q1["Q1"] --> KV1["K1、V1"]
        Q2["Q2"] --> KV2["K2、V2"]
        Q3["Q3"] --> KV3["K3、V3"]
        Q4["Q4"] --> KV4["K4、V4"]
    end
    subgraph GQA["GQA：组内共享"]
        direction LR
        A1["Q1"] --> B1["K1、V1"]
        A2["Q2"] --> B1
        A3["Q3"] --> B2["K2、V2"]
        A4["Q4"] --> B2
    end
    subgraph MQA["MQA：全部共享"]
        direction LR
        C1["Q1"] --> D1["K1、V1"]
        C2["Q2"] --> D1
        C3["Q3"] --> D1
        C4["Q4"] --> D1
    end
~~~

这里的连线表示 Query Head 使用对应的 KV Head，并不表示 Q 生成 K 或 V。

| 结构 | Q Head | KV Head | 共享方式 |
|---|---:|---:|---|
| MHA（Multi-Head Attention） | 4 | 4 | 一对一 |
| GQA（Grouped-Query Attention） | 4 | 2 | 分组共享 |
| MQA（Multi-Query Attention） | 4 | 1 | 全部共享 |

GQA 是 MHA 和 MQA 之间的一种折中设计。

## 三、GQA 的完整计算过程

### 3.1 模型配置

| 参数 | 数值 |
|---|---:|
| 隐藏维度 | 4096 |
| Q Head 数量 | 32 |
| KV Head 数量 | 8 |
| 单头维度 | 128 |

首先计算每组的 Query Head 数量：

$$
32\div8=4
$$

因此，整个 Attention 模块共有 8 组，每组包含 4 个 Q Head、1 个 K Head 和 1 个 V Head。

### 3.2 单组 QKV 投影

假设正在处理一个新 Token，其隐藏向量形状为 $1\times4096$。

投影输出维度的计算公式：

$$
\text{输出维度}=\text{头数量}\times\text{单头维度}
$$

| 投影 | 输出维度 | 权重矩阵形状 |
|---|---:|---|
| Q | $4\times128=512$ | $4096\times512$ |
| K | $1\times128=128$ | $4096\times128$ |
| V | $1\times128=128$ | $4096\times128$ |

通过矩阵乘法得到：

$$
Q=XW_Q\quad(1\times512)
$$

$$
K=XW_K\quad(1\times128)
$$

$$
V=XW_V\quad(1\times128)
$$

将 Q 的 512 维按头拆分，就得到 4 个 128 维的 Query 向量。

> [!note] 投影与切分
> 每组的 Q、K、V 投影均使用完整的原始隐藏向量，而不是直接切分原始隐藏向量。实际框架通常将所有头的投影权重合并为更大的矩阵计算，再对结果进行切分。

### 3.3 组内 Attention 计算

假设当前 Token 连同历史 Token，共有 4096 个位置。

单组 K Cache 和 V Cache 的形状均为 $4096\times128$。

以第一个 Query Head 为例，计算 QK 匹配分数：

$$
(1\times128)(128\times4096)=(1\times4096)
$$

经过缩放与 Softmax 得到注意力权重，再对 V 进行加权求和：

$$
(1\times4096)(4096\times128)=(1\times128)
$$

其他三个 Query Head 同样执行上述计算。

~~~mermaid
flowchart LR
    Q1["Q1"] --> A1["Attention"] --> O1["O1"]
    Q2["Q2"] --> A2["Attention"] --> O2["O2"]
    Q3["Q3"] --> A3["Attention"] --> O3["O3"]
    Q4["Q4"] --> A4["Attention"] --> O4["O4"]
    KV["共享 K、V"] --> A1
    KV --> A2
    KV --> A3
    KV --> A4
~~~

虽然 K、V 相同，但由于 Q 不同，计算得到的注意力权重及输出仍然可以不同。

### 3.4 拼接与输出投影

单组包含 4 个注意力头，每个头输出 128 维。

单组输出维度：

$$
4\times128=512
$$

全部 8 组输出拼接：

$$
8\times512=4096
$$

最后通过 $W_O$ 进行输出投影：

$$
(1\times4096)(4096\times4096)=(1\times4096)
$$

至此，整个 GQA 的 Attention 计算完成。

> [!note] 教学边界
> 本例以 Decode 阶段的单个 Token 为例，省略位置编码等其他运算。

## 四、总结

GQA 减少的是 KV Head 数量，而不是 Query Head 数量或单头维度。

它保留了多个 Query Head 独立进行信息匹配和聚合的能力，同时减少了 K、V 投影及缓存开销。

具体能够节省多少资源，将在下一篇笔记中分步计算。
