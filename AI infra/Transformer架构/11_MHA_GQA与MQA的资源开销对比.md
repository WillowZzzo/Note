---
title: "11_MHA_GQA与MQA的资源开销对比"
aliases:
  - "GQA 资源开销计算"
  - "MHA、GQA、MQA 显存与计算量对比"
tags:
  - AI-Infra
  - Transformer
  - Attention
  - GQA
  - KV-Cache
  - FLOPs
status: 已整理
---

# 11_MHA_GQA与MQA的资源开销对比

> [!abstract] 核心问题
> 如何计算大模型 Attention 的权重显存、KV Cache 显存和计算量？GQA、MQA 相比 MHA 分别节省了哪些资源？

前置知识：[[10_MHA_GQA与MQA的原理]]、[[08_大模型推理流程与KV Cache]]。

## 一、如何计算大模型的资源开销？

### 1.1 显存占用的基本计算原理

大模型的权重矩阵、KV Cache 和中间计算结果，本质上都是由大量数值组成的张量。

因此，计算显存占用的基本公式是：

$$
\boxed{\text{显存占用}=\text{元素数量}\times\text{每元素字节数}}
$$

例如，一个包含 128 个元素的 BF16 向量，其显存占用为：

$$
128\times2=256\ \text{Byte}
$$

BF16 每个数值占用 16 bit，即 2 Byte。这里的 128 是数值数量，不是二进制位数。

常用单位换算：

- 1 Byte = 8 bit。
- 1 KiB = 1024 Byte。
- 1 MiB = 1024 KiB。
- 1 GiB = 1024 MiB。

### 1.2 大模型推理的显存构成

| 资源 | 主要内容 | 计算依据 |
|---|---|---|
| 模型权重 | 训练好的权重矩阵，通常加载模型时分配 | 权重矩阵的元素数量 |
| KV Cache | 各层已计算的 K、V，随缓存 Token 数量增长 | 各层、各 Token 的 K 和 V 元素数量 |
| 运行开销 | 中间激活值、计算工作空间等 | 实际计算过程中的临时数据 |

三者都占用显存，但统计元素数量的方式不同。模型权重通常在多个请求之间共享，而 KV Cache 会随请求数量、缓存长度等因素变化。

### 1.3 本篇研究内容

由于 MHA、GQA、MQA 的 KV Head 数量不同，因此需要比较：

- **权重显存**：存储 Attention 的模型参数需要多少空间？
- **KV Cache 显存**：存储历史 Token 的 K、V 需要多少空间？
- **FLOPs**：完成一次 Attention 计算需要进行多少次浮点运算？

前两项衡量存储空间，第三项衡量计算量。本篇暂不估算其他运行开销。

## 二、模型配置

沿用上一篇的 GQA 模型：

| 参数 | 数值 |
|---|---:|
| 隐藏维度 | 4096 |
| Transformer 层数 | 32 |
| Q Head 数量 | 32 |
| KV Head 数量 | 8 |
| 单头维度 | 128 |
| 序列长度 | 4096 Token |
| 权重及 KV Cache 精度 | BF16（2 Byte） |

整个 Attention 模块共有 8 组，每组包含 4 个 Q Head、1 个 K Head 和 1 个 V Head。

以下先完整计算 GQA 的资源开销，再与 MHA、MQA 对比。计算量部分以 Decode 阶段、单个新 Token 为例，4096 个位置包含当前 Token。

## 三、模型权重显存

### 3.1 单组 QKV 权重

计算公式：

$$
\text{权重显存}=\text{参数数量}\times\text{每参数字节数}
$$

根据上一篇推导出的权重矩阵形状：

| 权重 | 计算过程 | 显存占用 |
|---|---|---:|
| $W_Q$ | $4096\times512\times2$ | 4 MiB |
| $W_K$ | $4096\times128\times2$ | 1 MiB |
| $W_V$ | $4096\times128\times2$ | 1 MiB |

单组 QKV 权重显存为：

$$
4+1+1=6\ \text{MiB}
$$

### 3.2 单层 Attention 权重

8 组 QKV 权重：

$$
6\ \text{MiB}\times8=48\ \text{MiB}
$$

输出投影矩阵 $W_O$ 的形状为 $4096\times4096$，因此其权重显存为：

$$
4096\times4096\times2=32\ \text{MiB}
$$

单层 Attention 权重显存：

$$
48+32=\boxed{80\ \text{MiB}}
$$

### 3.3 整个模型的 Attention 权重

32 个 Transformer Block 各自拥有独立的 Attention 权重。

$$
80\ \text{MiB}\times32=2560\ \text{MiB}
$$

$$
=\boxed{2.5\ \text{GiB}}
$$

~~~mermaid
flowchart TD
    A["单组 QKV：6 MiB"] -->|"× 8 组"| B["单层全部 QKV：48 MiB"]
    B -->|"+ 输出投影权重 32 MiB"| C["单层 Attention：80 MiB"]
    C -->|"× 32 层"| D["全模型 Attention 权重：2.5 GiB"]
~~~

这里的 2.5 GiB 只包含 Attention 权重，不包含 FFN、Embedding、Norm 等其他模型参数，也不包括 KV Cache。

## 四、KV Cache 显存

### 4.1 单组、单层、单 Token

每组 K、V 各有 128 个元素。

计算公式：

$$
\text{缓存显存}=(\text{K元素数}+\text{V元素数})\times\text{每元素字节数}
$$

代入：

$$
(128+128)\times2=512\ \text{Byte}
$$

### 4.2 单层、单 Token

每层包含 8 组：

$$
512\times8=4096\ \text{Byte}
$$

$$
=\boxed{4\ \text{KiB}}
$$

### 4.3 整个模型、单 Token

模型包含 32 层：

$$
4\ \text{KiB}\times32=\boxed{128\ \text{KiB}}
$$

### 4.4 整个请求

假设需要缓存 4096 个 Token：

$$
128\ \text{KiB}\times4096
$$

$$
=524288\ \text{KiB}
$$

$$
=\boxed{512\ \text{MiB}}
$$

~~~mermaid
flowchart TD
    A["单组、单层、单 Token：512 Byte"] -->|"× 8 组"| B["单层、单 Token：4 KiB"]
    B -->|"× 32 层"| C["全模型、单 Token：128 KiB"]
    C -->|"× 4096 Token"| D["单请求 KV Cache：512 MiB"]
~~~

多个等长、独立的请求可以继续乘以请求数量；不同长度的请求则按实际缓存 Token 总数计算。实际缓存管理还可能包括分页、前缀共享等机制。

## 五、计算量（FLOPs）

以下以 Decode 阶段处理一个新 Token 为例，计算单层 Attention 的主要矩阵运算。

### 5.1 矩阵乘法计算量公式

对于矩阵乘法：

$$
(m\times n)(n\times p)
$$

输出矩阵有 $m\times p$ 个元素。每个元素需要执行约 $n$ 次乘法及 $n$ 次加法，因此计算量近似为：

$$
\boxed{\text{FLOPs}\approx2mnp}
$$

一次乘加通常计为两次浮点运算。

### 5.2 投影计算量

以单组 Q 投影为例：

$$
(1\times4096)(4096\times512)
$$

代入公式：

$$
2\times1\times4096\times512=4,194,304
$$

同理：

| 单组投影 | 计算过程 | FLOPs |
|---|---|---:|
| Q | $2\times1\times4096\times512$ | 4,194,304 |
| K | $2\times1\times4096\times128$ | 1,048,576 |
| V | $2\times1\times4096\times128$ | 1,048,576 |
| 合计 | | 6,291,456 |

全部 8 组 QKV 投影：

$$
6,291,456\times8=50,331,648
$$

输出投影：

$$
2\times1\times4096\times4096=33,554,432
$$

全部投影计算量：

$$
50,331,648+33,554,432
$$

$$
=83,886,080\ \text{FLOPs}
$$

$$
\approx\boxed{83.89\ \text{MFLOPs}}
$$

M 表示百万。

### 5.3 QK 匹配与 V 聚合计算量

先计算一个 Query Head。

QK 匹配：

$$
(1\times128)(128\times4096)
$$

代入公式：

$$
2\times1\times128\times4096=1,048,576
$$

V 加权求和：

$$
(1\times4096)(4096\times128)
$$

代入公式：

$$
2\times1\times4096\times128=1,048,576
$$

单个 Query Head 的计算量：

$$
1,048,576+1,048,576=2,097,152
$$

全部 32 个 Query Head：

$$
2,097,152\times32
$$

$$
=67,108,864\ \text{FLOPs}
$$

$$
\approx\boxed{67.11\ \text{MFLOPs}}
$$

### 5.4 总计算量

$$
\text{总计算量}=\text{投影}+\text{匹配与聚合}
$$

$$
83.89+67.11\approx\boxed{151\ \text{MFLOPs}}
$$

## 六、MHA、GQA、MQA 的资源开销对比

保持其他配置不变，仅改变 KV Head 数量。

| 指标 | MHA | GQA | MQA |
|---|---:|---:|---:|
| Q Head | 32 | 32 | 32 |
| KV Head | 32 | 8 | 1 |
| 全模型 Attention 权重 | 4 GiB | 2.5 GiB | 2.0625 GiB |
| 单请求 KV Cache | 2 GiB | 512 MiB | 64 MiB |
| 单层投影 FLOPs | 134.22M | 83.89M | 69.21M |
| 单层匹配与聚合 FLOPs | 67.11M | 67.11M | 67.11M |
| 单层主要 Attention FLOPs | 201.33M | 150.99M | 136.31M |

计算节省比例的公式：

$$
\text{节省比例}=\frac{\text{原开销}-\text{优化后开销}}{\text{原开销}}\times100\%
$$

以 GQA 的 KV Cache 为例：

$$
\frac{2-0.5}{2}\times100\%=75\%
$$

| 相比 MHA 的理论节省比例 | GQA | MQA |
|---|---:|---:|
| Attention 权重显存 | 37.5% | 48.4375% |
| KV Cache 显存 | 75% | 96.875% |
| 投影计算量 | 37.5% | 48.4375% |
| 匹配与聚合计算量 | 0% | 0% |
| 本例 Attention 主要计算量 | 25% | 32.2917% |

## 七、总结

GQA 通过减少 KV Head 数量，降低了 K、V 投影的参数量、计算量和 KV Cache 显存占用。

但 Query Head 数量并未减少，所以 QK 匹配与 V 聚合的理论计算量保持不变。GQA 还可能减少实际缓存读取的带宽开销，具体收益与算子实现有关。

> [!note] 统计边界
> 以上仅统计 Attention 模块的主要开销，不包含 FFN、Embedding、Softmax、RoPE 和其他运行时开销。FLOPs 衡量浮点运算量，不等于实际推理耗时。实际服务容量和性能还受到硬件、带宽、批量大小及调度等因素影响。
