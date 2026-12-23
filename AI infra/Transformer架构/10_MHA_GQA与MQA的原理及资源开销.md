---
title: "10_MHA_GQA与MQA的原理及资源开销"
aliases:
  - "MHA、GQA 与 MQA"
  - "分组查询注意力及资源开销"
tags:
  - AI-Infra
  - Transformer
  - Attention
  - MHA
  - GQA
  - MQA
  - KV-Cache
status: 已整理
---

# 10_MHA_GQA与MQA的原理及资源开销

> [!abstract] 核心问题
> GQA（Grouped-Query Attention）为什么能够节约 KV Cache？它与 MHA、MQA 的区别是什么？如何从一组注意力头出发，逐步计算模型权重显存、KV Cache 显存及 Attention 计算量？

前置知识：[[09_多头注意力机制]]、[[08_大模型推理流程与KV Cache]]、[[01_矩阵与张量并行]]。

## 一、MHA、GQA、MQA 的结构区别

普通多头注意力（MHA）中，每个 Query Head 都对应自己的 Key Head 和 Value Head。GQA 将多个 Query Head 划分成若干组，每组共享一套 K、V。MQA 是只使用一套 K、V、供所有 Query Head 共享的情况。

以 4 个 Q Head 为简化示例：

| 结构 | Q Head | KV Head | 每组 KV 对应的 Q Head |
|---|---:|---:|---:|
| MHA（Multi-Head Attention） | 4 | 4 | 1 |
| GQA（Grouped-Query Attention） | 4 | 2 | 2 |
| MQA（Multi-Query Attention） | 4 | 1 | 4 |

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

这里的连线表示 Query Head 可以使用对应 KV Head，并不表示 Q 生成 K 或 V。

**共享 K、V 并不意味着多个 Query Head 的输出相同。** 不同 Q 与同一组 K 计算得到的匹配分数可能不同，经 Softmax 后形成不同的注意力权重，进而以不同方式对同一组 V 进行加权求和。

例如：

$$
O_1=\operatorname{Attention}(Q_1,K_1,V_1)
$$

$$
O_2=\operatorname{Attention}(Q_2,K_1,V_1)
$$

两者共享 K、V，但 Q 不同，因此输出仍可能不同。

## 二、完整计算示例：GQA

沿用前面笔记的模型配置。先完整计算 GQA，再保持其他架构参数不变，仅调整 KV Head 数量，比较 MHA 与 MQA。

### 2.1 基本配置

| 参数 | 取值 |
|---|---:|
| Transformer Block 数量 | 32 |
| 模型隐藏维度 | 4096 |
| Q Head 数量 | 32 |
| KV Head 数量 | 8 |
| 单头维度 | 128 |
| 序列长度（含本次处理的位置） | 4096 Token |
| 请求数量 | 1 |
| 权重、KV Cache 精度 | BF16 |

分组数量等于 KV Head 数量，即 8 组。

每组 Q Head 数量：

$$
32\div8=4
$$

因此，每组拥有 4 个 Q Head，并共享一个 K Head 和一个 V Head。三种结构的单头维度均为 128。

~~~mermaid
flowchart TB
    X["Token 隐藏向量：4096 维"] --> WQ["本组 Q 投影：4096 × 512"]
    X --> WK["本组 K 投影：4096 × 128"]
    X --> WV["本组 V 投影：4096 × 128"]
    WQ --> Q1["Q1：128 维"]
    WQ --> Q2["Q2：128 维"]
    WQ --> Q3["Q3：128 维"]
    WQ --> Q4["Q4：128 维"]
    WK --> K["K：128 维"]
    WV --> V["V：128 维"]
~~~

注意，本组 Q、K、V 投影均使用完整的输入隐藏向量，而不是先将原始隐藏向量直接切成几段。

### 2.2 单组的 Attention 计算过程

在 Decode 阶段，假设本次处理一个新 Token。其隐藏向量形状为 $1\times4096$。

先计算各投影的输出维度：

- Q：$4\times128=512$。
- K：$1\times128=128$。
- V：$1\times128=128$。

以 $Y=XW$ 为记法，单组 QKV 的投影过程如下：

| 投影 | 矩阵乘法形状 | 输出 |
|---|---|---|
| Q | $(1\times4096)(4096\times512)$ | $1\times512$ |
| K | $(1\times4096)(4096\times128)$ | $1\times128$ |
| V | $(1\times4096)(4096\times128)$ | $1\times128$ |

将 Q 的投影结果按头切分，得到 4 个 $1\times128$ 的 Query 向量。

读取已有的 4095 个历史位置的缓存，再加入当前 Token 的 K、V。此时共享的 K Cache 和 V Cache 均为 $4096\times128$。

对本组第一个 Q Head：

1. 计算 Q 与全部 K 的点积：

$$
(1\times128)(128\times4096)=(1\times4096)
$$

2. 对匹配分数执行缩放和 Softmax，得到 4096 个注意力权重。
3. 使用注意力权重对 V 加权求和：

$$
(1\times4096)(4096\times128)=(1\times128)
$$

本组剩余 3 个 Q Head 也分别完成以上计算，使用相同 K、V，但可以产生不同权重和输出。将 4 个输出拼接，得到本组 512 维输出。

8 组输出继续拼接：

$$
8\times512=4096
$$

最后使用输出投影矩阵 $W_O$，将拼接结果进行特征变换，得到 Attention 模块的输出。

> [!note] 计算边界
> 本文采用简化的 Decode 计算示例，忽略位置编码等其他运算；实际模型会按具体架构执行相应处理。

## 三、GQA 模型权重显存

> [!tip] 权重与计算结果不同
> $W_Q,W_K,W_V,W_O$ 是训练得到的固定模型参数，通常随模型加载进入显存，并在各请求之间复用。Q、K、V 则是输入隐藏状态经过投影得到的本次计算结果。

### 3.1 计算单组 QKV 权重

对一个权重矩阵，先算矩阵元素数量，再算存储容量：

$$
\text{参数数量}=\text{矩阵行数}\times\text{矩阵列数}
$$

$$
\text{权重显存}=\text{参数数量}\times\text{每个参数的字节数}
$$

BF16 每个元素占用 16 bit，即 2 Byte。

例如，本组 Q 投影权重 $W_Q$ 的形状为 $4096\times512$：

第一步，计算参数数量：

$$
4096\times512=2,097,152
$$

第二步，计算显存：

$$
2,097,152\times2=4,194,304\ \text{Byte}
$$

即 4 MiB。K、V 权重同样计算：

| 权重 | 矩阵形状 | 参数数量 | 显存 |
|---|---|---:|---:|
| $W_Q$ | $4096\times512$ | 2,097,152 | 4 MiB |
| $W_K$ | $4096\times128$ | 524,288 | 1 MiB |
| $W_V$ | $4096\times128$ | 524,288 | 1 MiB |

所以，**单组 QKV 权重显存**：

$$
4+1+1=\boxed{6\ \text{MiB}}
$$

### 3.2 计算单层 Attention 权重

一个 Attention 模块共有 8 组，每组都有其对应的 QKV 投影权重。

$$
6\ \text{MiB}\times8=48\ \text{MiB}
$$

以上还没有包含输出投影。8 组输出拼接后为 4096 维，输出也为 4096 维，因此 $W_O$ 的形状为 $4096\times4096$。

$$
4096\times4096\times2=32\ \text{MiB}
$$

单层 Attention 权重：

$$
48+32=\boxed{80\ \text{MiB}}
$$

> [!note] 两种计算方式等价
> 实际框架常将不同头的投影权重合并为大的矩阵。上面的分组计算也可直接按整个 Attention 模块的权重形状计算：
>
> | 权重 | 完整权重形状 | 显存 |
> |---|---|---:|
> | $W_Q$ | $4096\times4096$ | 32 MiB |
> | $W_K$ | $4096\times1024$ | 8 MiB |
> | $W_V$ | $4096\times1024$ | 8 MiB |
> | $W_O$ | $4096\times4096$ | 32 MiB |
>
> 两种计算均得到 80 MiB。

### 3.3 计算全部 Transformer 层的 Attention 权重

32 个 Transformer Block 通常各自具有独立的 Attention 权重。

公式：

$$
\text{全部Attention权重显存}=\text{单层权重显存}\times\text{层数}
$$

代入：

$$
80\ \text{MiB}\times32=2560\ \text{MiB}
$$

$$
=\boxed{2.5\ \text{GiB}}
$$

~~~mermaid
flowchart TD
    A["单组 QKV：6 MiB"] -->|"× 8 组"| B["单层全部 QKV：48 MiB"]
    B -->|"+ 输出投影 32 MiB"| C["单层 Attention：80 MiB"]
    C -->|"× 32 层"| D["全模型 Attention：2.5 GiB"]
~~~

这仅是 Attention 模块的权重显存，不包含 FFN、Embedding、Norm 和其他模型参数，也不包含 KV Cache。

## 四、GQA 的 KV Cache 显存

KV Cache 存储的是每个 Token 在不同 Transformer 层已经计算得到的 K、V，而不是投影权重矩阵。

### 4.1 单组、单层、单 Token

每组只需要缓存一个 K Head 和一个 V Head，各 128 维。

公式：

$$
\text{KV缓存显存}=(\text{K元素数量}+\text{V元素数量})\times\text{每元素字节数}
$$

代入：

$$
(128+128)\times2=\boxed{512\ \text{Byte}}
$$

### 4.2 扩展到全部 8 组

8 组各自保存一份 K、V：

$$
512\ \text{Byte}\times8=4096\ \text{Byte}
$$

$$
=\boxed{4\ \text{KiB}}
$$

也可以直接从整个 Attention 模块的投影维度理解：K 和 V 各有 $8\times128=1024$ 个 BF16 元素。

> [!note] 区分元素、bit 和 Byte
> 1024 是 K 向量中的浮点数数量，不是 1024 个二进制位。BF16 使用 16 bit 存储一个数值，而 1 Byte = 8 bit，所以每个 BF16 元素占用 2 Byte。
>
> 1 KiB = 1024 Byte；1 MiB = 1024 KiB；1 GiB = 1024 MiB。

### 4.3 扩展到全部 32 层

每个 Transformer Block 都有自己的 K、V 缓存。

公式：

$$
\text{单Token缓存}=\text{单层缓存}\times\text{层数}
$$

代入：

$$
4\ \text{KiB}\times32=\boxed{128\ \text{KiB}}
$$

### 4.4 扩展到整个序列

当前请求包含 4096 个被缓存的位置。

公式：

$$
\text{实际序列缓存}=\text{单Token缓存}\times\text{Token数量}
$$

代入：

$$
128\ \text{KiB}\times4096=524288\ \text{KiB}
$$

$$
=\boxed{512\ \text{MiB}}
$$

~~~mermaid
flowchart TD
    A["一组、一层、一个 Token：512 Byte"] -->|"× 8 组"| B["一层、一个 Token：4 KiB"]
    B -->|"× 32 层"| C["整个模型、一个 Token：128 KiB"]
    C -->|"× 4096 个 Token"| D["整个请求：512 MiB"]
~~~

如果多个等长且独立的请求同时运行，还可以乘以请求数量。不同长度的请求应以实际缓存的 Token 总量计算；实际系统还可能存在前缀共享、缓存分页与额外管理开销。

> [!tip] 回顾
> 完整通用公式见 [[08_大模型推理流程与KV Cache]]。本篇优先采用单组→单层→全部层→全部 Token 的计算方式，避免一次性代入过多参数。

## 五、GQA 的 FLOPs 计算

本文只统计 **Decode 阶段、单个新 Token、单层 Attention** 的主要矩阵运算。忽略 Softmax、RoPE、掩码等其他运算开销。

### 5.1 矩阵乘法计算量

如果矩阵形状分别为：

$$
(m\times n)(n\times p)
$$

输出矩阵有 $m\times p$ 个元素。每个元素需要执行大约 $n$ 次乘法和 $n$ 次加法，因此计算量近似为：

$$
\text{FLOPs}\approx2mnp
$$

这里采用一次乘加约等于 2 FLOPs 的常见计数方式。

### 5.2 QKV 投影及输出投影计算量

第一组 Q 投影的矩阵乘法为：

$$
(1\times4096)(4096\times512)
$$

代入公式：

$$
2\times1\times4096\times512
=4,194,304\ \text{FLOPs}
$$

K、V 投影同理：

| 单组投影 | 计算过程 | FLOPs |
|---|---|---:|
| Q | $2\times1\times4096\times512$ | 4,194,304 |
| K | $2\times1\times4096\times128$ | 1,048,576 |
| V | $2\times1\times4096\times128$ | 1,048,576 |
| 合计 | | 6,291,456 |

全部 8 组的 QKV 投影：

$$
6,291,456\times8=50,331,648
$$

输出投影：

$$
(1\times4096)(4096\times4096)
$$

$$
2\times1\times4096\times4096=33,554,432
$$

将 QKV 投影与输出投影的计算量相加：

$$
50,331,648+33,554,432
=\boxed{83,886,080\ \text{FLOPs}}
$$

约 83.89 MFLOPs，M 表示百万。

### 5.3 QK 匹配与 V 加权求和的计算量

先计算一个 Query Head 再扩展到所有头。

一个 Q Head 的 QK 点积矩阵乘法：

$$
(1\times128)(128\times4096)
$$

代入矩阵乘法计算量公式：

$$
2\times1\times128\times4096=1,048,576\ \text{FLOPs}
$$

然后对 V 进行加权求和：

$$
(1\times4096)(4096\times128)
$$

计算量为：

$$
2\times1\times4096\times128=1,048,576\ \text{FLOPs}
$$

一个 Q Head 的上述两部分计算量之和：

$$
1,048,576+1,048,576=2,097,152
$$

虽然 GQA 共享 KV Head，但 32 个 Q Head 仍然分别执行这些 Attention 运算。

计算全部 32 个 Q Head：

$$
2,097,152\times32
=\boxed{67,108,864\ \text{FLOPs}}
$$

约 67.11 MFLOPs。

### 5.4 单层 Attention 主要计算量

公式：

$$
\text{主要Attention FLOPs}=\text{投影FLOPs}+\text{匹配与聚合FLOPs}
$$

代入：

$$
83,886,080+67,108,864
=\boxed{150,994,944\ \text{FLOPs}}
$$

约 151.00 MFLOPs。

> [!important] 不要混淆计算量和耗时
> FLOPs 是浮点运算量，并不直接等于运行时间。实际推理性能还受到显存带宽、并行度、硬件算力、算子实现、批量大小等因素影响。共享 KV 也可能让优化后的算子减少实际缓存读取，但并不意味着每种实现都能获得相同的带宽收益。

## 六、MHA、GQA、MQA 横向对比

以上已完整计算一个 GQA 模型。现在只改变 KV Head 数量，其余模型配置和统计口径保持不变。

### 6.1 Head 数量和投影维度

| 参数 | MHA | GQA | MQA |
|---|---:|---:|---:|
| Q Head 数量 | 32 | 32 | 32 |
| KV Head 数量 | 32 | 8 | 1 |
| Q 总维度 | 4096 | 4096 | 4096 |
| K、V 各自总维度 | 4096 | 1024 | 128 |

### 6.2 权重显存对比

仍然按矩阵元素数量乘以 2 Byte 计算，输出投影维度保持不变。

| 单层权重 | MHA | GQA | MQA |
|---|---:|---:|---:|
| Q | 32 MiB | 32 MiB | 32 MiB |
| K | 32 MiB | 8 MiB | 1 MiB |
| V | 32 MiB | 8 MiB | 1 MiB |
| O | 32 MiB | 32 MiB | 32 MiB |
| 单层合计 | 128 MiB | 80 MiB | 66 MiB |
| 32 层合计 | 4 GiB | 2.5 GiB | 2.0625 GiB |

### 6.3 KV Cache 对比

使用与 GQA 相同的计算步骤。

| 统计口径 | MHA | GQA | MQA |
|---|---:|---:|---:|
| 单层、单 Token | 16 KiB | 4 KiB | 512 Byte |
| 32 层、单 Token | 512 KiB | 128 KiB | 16 KiB |
| 32 层、4096 Token | 2 GiB | 512 MiB | 64 MiB |

假设可用 KV Cache 空间为 40 GiB，且每个请求均缓存 4096 个 Token：

| 结构 | 单请求 KV Cache | 理论缓存容量上限 |
|---|---:|---:|
| MHA | 2 GiB | 20 个请求 |
| GQA | 0.5 GiB | 80 个请求 |
| MQA | 0.0625 GiB | 640 个请求 |

此处固定 KV Cache 预算，仅比较缓存容量，不代表系统一定能够提供相应的实际并发服务性能。

### 6.4 计算量对比

统计单层 Attention 处理一个新 Token（已有上下文含当前位置共 4096 个 Token）的主要 FLOPs，单位为 MFLOPs。

| 计算 | MHA | GQA | MQA |
|---|---:|---:|---:|
| Q 投影 | 33.55 | 33.55 | 33.55 |
| K 投影 | 33.55 | 8.39 | 1.05 |
| V 投影 | 33.55 | 8.39 | 1.05 |
| O 投影 | 33.55 | 33.55 | 33.55 |
| 全部投影 | 134.22 | 83.89 | 69.21 |
| QK 匹配与 V 聚合 | 67.11 | 67.11 | 67.11 |
| 主要 Attention 计算合计 | 201.33 | 150.99 | 136.31 |

实际数值为未经舍入的各项计算量之和。

### 6.5 节省比例

公式：

$$
\text{节省比例}=\frac{\text{优化前开销}-\text{优化后开销}}{\text{优化前开销}}\times100\%
$$

例如，GQA 相对 MHA 的 KV Cache 节省比例：

$$
\frac{2-0.5}{2}\times100\%=75\%
$$

| 相对 MHA 的节省比例 | GQA | MQA |
|---|---:|---:|
| K、V 投影参数量 | 75% | 96.875% |
| 全部 Attention 权重显存 | 37.5% | 48.4375% |
| KV Cache 显存 | 75% | 96.875% |
| 全部投影计算量 | 37.5% | 48.4375% |
| QK 匹配与 V 聚合计算量 | 0% | 0% |
| 本例主要 Attention 计算量 | 25% | 32.2917% |

## 七、总结与工程意义

- **MHA**：每个 Query Head 有独立的 K、V 表示，KV 投影与缓存开销较大。
- **GQA**：多个 Query Head 分组共享 K、V，保留各 Query Head 的独立注意力计算，在表达灵活性与资源开销之间折中。
- **MQA**：全部 Query Head 共享一套 K、V，缓存开销最小，但 K、V 的独立表示受到更强约束。

> [!success] 核心结论
> GQA 减少的是 KV Head 数量，而不是 Q Head 数量或单头维度。它可以减少 K、V 的投影权重、投影 FLOPs 和 KV Cache 显存容量；由于所有 Query Head 仍执行注意力匹配与 V 聚合，因此这部分理论 FLOPs 不会同比例下降。

在推理资源池规划中，除了模型参数量与权重精度，还需要关注 KV Head 数量、上下文长度及并发请求的缓存需求。不能只根据模型加载所需显存来估算服务容量。

## 八、理解检查

某 GQA 模型有 32 个 Q Head、4 个 KV Head、单头维度 128、32 个 Transformer Block，KV Cache 使用 BF16。

1. 每几个 Q Head 共享一组 K、V？
2. 单层、单 Token 的 KV Cache 占用多少？
3. 相比采用同等配置的 MHA，KV Cache 节省多少？

> [!example]- 显示参考答案
> 1. $32\div4=8$，每 8 个 Query Head 共享一组 K、V。
> 2. K 与 V 各有 $4\times128=512$ 个元素。单层、单 Token 缓存为 $(512+512)\times2=2048$ Byte，即 2 KiB。
> 3. KV Head 数量由 32 减为 4，缓存规模为原来的 $4\div32=12.5\%$，节省 87.5%。

## 延伸学习

- [[09_多头注意力机制]]：注意力头独立进行匹配、融合及输出投影的原理。
- [[08_大模型推理流程与KV Cache]]：Prefill、Decode 和推理缓存机制。
- [[01_矩阵与张量并行]]：后续理解 Attention 的投影及不同注意力头如何分布到多张 GPU。
