## 点积计数 {#counting-dots}

先从以下形状的向量 $$x$$、$$y$$ 和矩阵 $$A$$、$$B$$ 开始：

$$
\def \red#1{\textcolor{red}{#1}}
\def \green#1{\textcolor{green}{#1}}
\def \blue#1{\textcolor{blue}{#1}}
\def \purple#1{\textcolor{purple}{#1}}
\def \orange#1{\textcolor{orange}{#1}}
\def \gray#1{\textcolor{gray}{#1}}

\begin{array}{cc}
\textrm{array}  & \textrm{shape} \\ \hline
x               & \textrm{[P]}   \\
y               & \textrm{[P]}   \\
A               & \textrm{[N P]} \\
B               & \textrm{[P M]} \\
\hline
\end{array}
$$

- 点积 $$x \cdot y$$ 需要 $$P$$ 次*加法*和*乘法*，即总共 $$2P$$ 次浮点运算。
- 矩阵-向量乘积 $$Ax$$ 沿 $$A$$ 的各行做 $$N$$ 次点积，共 $$2NP$$ FLOPs。
- 矩阵-矩阵乘积 $$AB$$ 对 $$B$$ 的 $$M$$ 列中的每一列做一次矩阵-向量乘积，总共 $$2NPM$$ FLOPs。
- 一般地，若有两个高维数组 $$C$$ 和 $$D$$，其中一些维度是<span style="color:red">收缩（CONTRACTING）</span>维、另一些是<span style="color:blue">批量（BATCHING）</span>维（例如 $$C[\blue{GH}IJ\red{KL}], D[\blue{GH}MN\red{KL}]$$），那么这次收缩的 FLOPs 开销等于 $$C$$ 与 $$D$$ 全部维度乘积的两倍，其中批量维和收缩维只计一次（例如 $$2\blue{GH}IJMN\red{KL}$$）。注意，一个维度只有同时出现在两个乘数中才算批量维。（另请注意，如果没有收缩维、这只是逐元素乘积，那么因子 2 不适用。）[^1]

$$
\begin{array}{ccc}
\textrm{Operation} & \textrm{FLOPs} & \textrm{Data} \\
\hline
x \cdot y  & 2P   & 2P      \\
A x        & 2NP  & NP + P  \\
AB         & 2NPM & NP + PM \\
[c_0,...,c_N] \cdot [d_0,...,d_N] &
2 \prod c_i \times \prod_{\substack{d_j \notin \blue{BATCH} \\ d_j \notin \red{CONTRACT}}} d_j
&
  \prod c_i + \prod d_j \\
\hline
\end{array}
$$

请注意这样一个事实：对于矩阵-矩阵乘法，*计算量*以立方级 $$O(N^3)$$ 增长，而数据传输只以平方级 $$O(N^2)$$ 增长——这意味着随着矩阵乘法规模增大，反而*更容易*达到计算饱和的极限。这极不寻常，也在很大程度上解释了为什么我们使用以矩阵乘法为主导的架构——它们易于扩展！

![](assets/img/matmul-flops.gif)

### 前向与反向 FLOPs {#forward-and-reverse-flops}

在训练中，我们并不特别关心某次矩阵乘法的结果本身；我们真正关心的是它的导数。事实证明，计算这个导数的开销大约是做矩阵乘法本身的 3 倍。

设想 **B** 只是更大网络中的一个矩阵，而 **A** 是我们的输入激活，且 **C = A B**，那么损失 **L** 对 **B** 的导数由链式法则给出：

$$\frac{\partial L}{\partial B} = \frac{\partial L}{\partial C}\frac{\partial C}{\partial B} = A^T \left(\frac{\partial L}{\partial C}\right)$$

计算它需要 $2NPM$ FLOPs（因为它在 $N$ 维上收缩）。类似地，损失对 **A** 的导数为

$$\frac{\partial L}{\partial A} = \frac{\partial L}{\partial C}\frac{\partial C}{\partial A} = \left(\frac{\partial L}{\partial C}\right) B^T$$

这同样是 $2NPM$ FLOPs，因为 **dL/dC** 是大小为 $$[N, M]$$ 的矩阵。虽然这个量不是对某个参数的导数，但它用于计算网络前面各层的导数（例如上面正是用 dL/dC 来计算 dL/dB）。

把这些加起来可以看到，**训练时总共有 6NPM FLOPs**，而推理时是 2NPM：前向传播 2NPM，反向传播 4NPM。由于 PM 就是矩阵中的参数数量，这就是著名的 Transformer 训练 FLOPs 近似式 $$6 * \text{num parameters} * \text{num tokens}$$ 的最简形式：每个 token 需要 $$6 * \text{num parameters}$$ FLOPs。下文我们会给出更严谨的推导。

## Transformer 核算 {#transformer-accounting}

Transformer 是未来。好吧，至少它们已经是现在。也许几年前，它们还只是众多架构之一。但今天，这个架构的几乎每个细节都值得了解。我们不再重新介绍该架构，但[这篇博客](https://jalammar.github.io/illustrated-transformer/)和[最初的 Transformer 论文](https://arxiv.org/abs/1706.03762)可能是有用的参考。

下面是 Transformer 解码器架构的基本示意图：

![](assets/img/transformer-diagram.png)

*图：此图展示了标准 Transformer 的一层，数据自上而下流动。我们用单字母约定来描述 Transformer 中数组的形状与布局，同样以红色表示收缩维、蓝色表示批量维。在给定操作中，左上角给出输入形状，右上角给出参数形状，下方是结果形状，例如 BTD 是门控 einsum 的输入形状，DF 是权重形状。*

**注 [门控 einsum]**：上图使用了"[门控 einsum](https://arxiv.org/abs/2002.05202)"<sup class="cite-ref"><a href="#ref-1">[1]</a></sup>：把上投影矩阵拆成两个矩阵（上面的 $W_\text{In1}$ 和 $W_\text{In2}$），它们的输出逐元素相乘，充当一种"门控函数"。并非所有 LLM 都这样做，因此你有时会看到单个 $W_\text{In}$ 矩阵，MLP 总参数量为 2DF 而不是 3DF。这种情况下通常会放大 D 和 F，使参数量与三矩阵情形保持一致。话虽如此，LLaMA、DeepSeek 以及许多其他模型都使用了某种形式的门控 einsum。

**注 2 [MHA 注意力]**：在自注意力中 T 和 S 相同，但在交叉注意力中它们可能不同。在原始的多头注意力（MHA）中 N 和 K 相同；而在[多查询注意力](https://arxiv.org/abs/1911.02150)（MQA）<sup class="cite-ref"><a href="#ref-2">[2]</a></sup>中 K=1；在[分组 MQA](https://arxiv.org/abs/2305.13245)（GMQA）<sup class="cite-ref"><a href="#ref-3">[3]</a></sup>中，K 只需整除 N。

**注 3 [pre-norm 与 post-norm]：** 上图展示的是所谓的"pre-norm"（前置归一化）架构，归一化发生在残差连接之前，通常写作 `x + attn(norm(x))`。LLaMA-3 等模型如今使用的就是这种结构。最初的 Transformer 论文使用"post-norm"（后置归一化）架构，layernorm 发生在残差连接之后，即 `norm(x + attn(x))`。

## 全局 FLOPs 与参数量计算 {#global-flops-and-params-calculation}

我们来计算 Transformer 每层的 FLOPs（这样就不必到处乘上因子 **L**）。注意，下面的训练 FLOPs 几乎总是推理 FLOPs 的 3 倍，因此把任何总量除以 3 就得到仅前向传播的开销。

### MLP {#mlps}

Transformer 的 MLP 通常由 2 个逐元素组合的输入矩阵乘法和 1 个输出矩阵乘法组成：

$$
\begin{array}{ccc}
\textrm{operation} & \textrm{train FLOPs} & \textrm{params} \\
\hline \\
A[B,T,\red{D}] \cdot W_{in1}[\red{D}, F] & 6BTDF & DF \\[10pt]
A[B,T,\red{D}] \cdot W_{in2}[\red{D}, F] & 6BTDF & DF \\[10pt]
\sigma\left(A_{in1}\right)[B,T, F] * A_{in2}[B,T, F] & \gray{O(BTF)} \\[10pt]
A[B,T,\red{F}] \cdot W_{out}[\red{F}, D] & 6BTDF & DF \\[10pt]
\hline \\
& \approx 18BTDF & 3DF
\end{array}
$$

### 注意力 {#attention}

对于 **Q** 与 **KV** 头数不同的一般分组查询注意力情形，假设 **Q**、**K**、**V** 投影的头维度 H 相同，我们来估算 **QKVO** 矩阵乘法的开销：

$$
\begin{array}{ccc}
\textrm{operation} & \textrm{train FLOPs} & \textrm{params} \\
\hline \\
A[B,T,\red{D}] \cdot W_{Q}[\red{D}, N, H] & 6BTDNH & DNH \\[10pt]
A[B,T,\red{D}] \cdot W_{K}[\red{D}, K, H] & 6BTDKH & DKH \\[10pt]
A[B,T,\red{D}] \cdot W_{V}[\red{D}, K, H] & 6BTDKH & DKH \\[10pt]
A[B,T,\red{N}, \red{H}] \cdot W_{O}[\red{N}, \red{H}, D] & 6BTDNH & DNH \\[10pt]
\hline \\ & 12BTD(N+K)H & 2D(N+K)H
\end{array}
$$

点积注意力操作更微妙一些：它实际上是一个在 $$B$$、$$K$$ 维上批处理的 $$TH \cdot HS$$ 矩阵乘法、一个 softmax，再加上一个同样在 $$B$$、$$K$$ 维上批处理的 $$TS \cdot SH$$ 矩阵乘法。我们用蓝色标出批量维：

$$
\begin{array}{cc}
\textrm{operation} & \textrm{train FLOPs} \\
\hline \\[3pt]
Q[\blue{B}, T, \blue{K}, G, \red{H}] \cdot K[\blue{B}, S, \blue{K}, \red{H}]
& 6BTSKGH = 6BTSNH  \\[3pt]
\textrm{softmax}_S \;\; L[B, T, S, K, G] & \gray{O(BTSKG) = O(BTSN)} \\[3pt]
S[\blue{B}, T, \red{S}, \blue{K}, G] \cdot V[\blue{B}, \red{S}, \blue{K}, H]
& 6BTSKGH = 6BTSNH \\[3pt]
\hline \\
& \approx 12BTSNH = 12BT^2NH \\
\end{array}
$$

**注 [因果掩码]**：最近的大多数 transformer 使用因果掩码，而非完整的双向注意力。这种情况下点积操作的有效 FLOPs 减半。要在实践中实现这一削减，我们需要使用专门的注意力 kernel，而不是朴素的 einsum。

### 其他操作 {#other-operations}

Transformer 中还有若干其他操作。层归一化（layernorm）相对便宜，在一阶开销估算中可以忽略。注意每层通常有两个（一个在注意力之前，一个在 MLP 之前）。此外还有最后那个巨大的（虽然不是每层都有的）反嵌入（unembedding）矩阵乘法。

$$
\begin{array}{ccc}
\textsf{operation} & \textsf{train FLOPs} & \textsf{params} \\
\hline \\
2 \times \textrm{layernorm}_D \;\; A[B,T,\red{D}] & \gray{O\left(BTD\right)} & \gray{2D} \\[10pt]
A[B,T,\red{D}] \cdot W_{unembed}[\red{D}, V] & 6BTDV & DV \\
\end{array}
$$

### Transformer FLOPs 的通用经验法则 {#general-rule-of-thumb-for-transformer-flops}

如果忽略点积注意力的开销（对较短上下文的训练而言这是合理的），那么所有层的总 FLOPs 为

$$
\begin{align*}
(18BTDF + 12BTD(N+K)H)L = 6 *BT * (3DF + 2D(N+K)H)L \\ = 6 * \textrm{num tokens} * \textrm{parameter count}
\end{align*}
$$

这就得到了估算稠密 Transformer FLOP 数量的著名经验法则（忽略注意力 FLOPs）。（反嵌入是另一个简单的矩阵乘法，FLOPs 为 $6BTDV$、参数量为 $DV$，同样遵循这一经验法则。）

### 注意力开销随上下文长度的占比 {#fractional-cost-of-attention-with-context-length}

如果把上面的点积注意力计入，并假设 $$F=4D$$、$$D=NH$$（通常如此）以及 $$N=K$$，那么点积注意力 FLOPs 与全部矩阵乘法 FLOPs（包括注意力投影）之比为：

$$\small{\frac{\textrm{attention FLOPs}}{\textrm{matmul FLOPs}} = \frac{12BT^2NH}{18BTDF + 24BTDNH} = \frac{12BT^2D}{4*18 BTD^2 + 24 BTD^2} = \frac{12BT^2D}{96 BTD^2} = \frac{T}{8D}}$$

结论是：**只有当 T>8D 时，点积注意力的 FLOPs 才会在训练中占据主导**。对 D ~ 8k 而言，这大约是 64K token。这有一定道理：它意味着随着 MLP 规模增大，注意力 FLOPs 就没那么关键了。对大模型来说，注意力的平方级开销其实并不是长上下文训练的巨大障碍。但对较小的模型，例如 D=4608 的 Gemma-27B，注意力在约 37k 序列长度处就会占据主导。[^2] Flash Attention 也有助于缓解长上下文的开销，我们在[附录 A](#appendix-a-how-does-flash-attention-work) 中简要讨论。

## 其他数学知识 {#miscellaneous-math}

### 稀疏性与混合专家 {#sparsity-and-mixture-of-experts}

如果不简要讨论一下混合专家（MoE）模型<sup class="cite-ref"><a href="#ref-4">[4]</a></sup>，那就说不过去了。这类模型把标准 Transformer 中单个稠密 MLP 块替换为一组可动态路由的独立 MLP。作为一阶近似，**MoE 就是每层有 E 个 MLP 块（而不是一个）的普通稠密模型**。每个 token 激活其中 $k$ 个专家，通常 $k \ll E$。比值 $E / k$ 称为稀疏度，通常在 8 到 64 之间（例如 [DeepSeek v3](https://arxiv.org/pdf/2412.19437) 实际上 $k=8$、$E=256$）。相比稠密版本，这使参数量增加 $O(E)$ 倍，同时把每个 token 激活的参数总数乘以 $k$。

![](assets/img/moe.png)

*图：一个含 $n$ 个专家的 MoE 层示例。门控专家把每个 token 路由到其中 $k$ 个专家，这 $k$ 个 MLP 的输出被求和。参数量是每个专家大小的 $n$ 倍，但每个 token 只用到 $k$ 个。<a href="https://deepgram.com/learn/mixture-of-experts-ml-model-guide">来源</a>。*

与稠密模型相比，MoE 引入了新的通信，主要是两次 AllToAll（MoE 块前后各一次），把 token 路由到正确的专家，再把它们送回原属设备。[^3] 不过，正如上一节所见，每次 AllToAll 的开销只有沿单一轴的同类 AllGather 的 1/4（对双向环而言）。

### 梯度检查点 {#gradient-checkpointing}

反向传播作为一种算法，是用内存换计算。反向传播不需要 $$O(n_\text{layers}^2)$$ FLOPs，但**需要 $$O(n_\text{layers})$$ 的内存**，保存前向传播中产生的所有中间激活。虽然这比平方级的计算好，但内存开销极其昂贵：一个 $$B * T=4M$$（每批共 4M token）、L=64、D=8192 的模型，若要避免反向传播中一切不必要的计算，就必须以 bfloat16 保存大约 $$2 * 20 * B * T * D * L = 84TB$$ 的激活。这里的 20 来自（粗略地）数出上面 Transformer 示意图中的每个中间节点，因为例如

$$f(x) = \exp(g(x))$$

$$\frac{df}{dx} = \exp(g(x)) \cdot \frac{dg}{dx}$$

所以为了避免重新计算，我们需要保存前向传播中的 $$g(x)$$ 和 $$\exp(g(x))$$。为了不必保存这么多内存，我们可以选择只保存一部分中间激活。下面是我们常用的几种策略。

* **分块重计算（rematerialization，Block remat）**：只保存每层的输入。这是我们使用的最激进的方法，每层只保存 1 个检查点，意味着上面的例子中只需保存 4.2TB。这迫使我们在反向传播中重复几乎所有前向传播的 FLOPs，即把 FLOPs 从 $$6 \cdot \text{num params} \cdot \text{num tokens}$$ 增加到大约 $$8 \cdot \text{num params} \cdot \text{num tokens}$$。
* **只保存大矩阵乘法：** 另一个简单策略是只保存大矩阵乘法的输出。这样反向传播中就不必重算任何大矩阵乘法，但仍需重算其他激活函数和注意力的部分计算。这把上面每层的 20 降到接近每层 7。

这远非详尽清单。使用 JAX 时，这些通常由 `jax.remat`/`jax.checkpoint` 控制（可在[这里](https://jax.readthedocs.io/en/latest/_autosummary/jax.checkpoint.html)阅读更多）。

### 键值（KV）缓存 {#key-value-kv-caching}

正如我们将在[第 7 节](inference-zh.html)看到的，LLM 推理有两个关键部分：预填充和生成。

* **预填充**处理一段长提示词，并把它的注意力激活保存到键值缓存（KV 缓存）中以供生成使用，具体就是注意力块中的键值投影。
* **生成**把若干这样的 KV 缓存批在一起，并从每个缓存中采样 token。

于是每个 KV 缓存实际上是一个大小为 $[2, S, L, K, H]$ 的数组，其中 2 对应键和值。这相当大！int8 下键值缓存的总大小为 $2SLKH$。对一个中等规模、上下文长度 8k、64 层、$KH = NH = D = 8192$ 的模型，这就是 $2 \cdot 8192 \cdot 64 \cdot 8192 = 8\text{GiB}$。你可以理解为什么我们想使用 $K \ll N$ 的 GMQA 了。

## 本节你应该带走什么？ {#what-should-you-take-away-from-this-section}

* Transformer 的总体参数量和 FLOPs 相当容易计算，这里做个总结（假设 MHA，批大小 B、词表大小 V、序列长度 T、D=d<sub>model</sub>、F=d<sub>ff</sub>）：


<!-- $$
\begin{array}{ccc}
\textrm{Component} & \textrm{Params per layer} & \textrm{Training FLOPs per layer} \\
\hline \\
\textbf{MLP} & 3DF & 18BTDF \\[10pt]
\textbf{Attention} & 4DNH & 24BTDNH + 12BT^2NH \\[10pt]
\textbf{Other} & D & BTD \\[10pt]
\textbf{Vocab} & DB \text{ (total, not per-layer)} & 12BTDV \\[10pt]
\end{array}
$$ -->


| 组件          | 每层参数量                | 每层训练 FLOPs                |
| :------------ | :------------------------ | :---------------------------- |
| **MLP**       | 3DF                       | 18BTDF                        |
| **注意力**    | 4DNH                      | 24BTDNH \+ 12BT<sup>2</sup>NH |
| **其他**      | 2D                        | BTD                           |
| **词表**      | DV（总计，非每层）        | 12BTDV                        |

* MLP 块的参数量在总参数量中占主导；并且只要序列长度 $T < 8D$，MLP 块也在 FLOPs 预算中占主导。
* 在合理的上下文长度下，训练总 FLOPs 预算可以用 $$6 \cdot \text{num_params} \cdot \text{num_tokens}$$ 很好地近似。
* 推理时，每个 KV 缓存大约为 $$2 \cdot S \cdot L \cdot K \cdot H$$（其中 K 是 KV 头数），不过架构上的改动往往能减小这个值。

## 几道练习题 {#a-few-problems-to-work}

**问题 1：** 一个 $D=4096$、$F=4 \cdot D$、$V=32,000$、$L=64$ 的模型有多少参数？其中注意力参数占多大比例？每个 token 的 KV 缓存有多大？*可以假设 $N\cdot H=D$，采用多头注意力且 KV 为 int8。*

<details class="answer-box" markdown="1">
<summary>点击这里查看答案。</summary>

1. 总参数量约为 $$L \cdot (3DF + 4DNH + 2D) + 2DV$$（计入每层两个 layernorm）。代入给定数值，即 $$64 \cdot (3 \cdot 4096 \cdot 16384 + 4 \cdot 4096 \cdot 4096 + 2 \cdot 4096) + 2 \cdot 4096 \cdot 32000 \approx 17.4e9$$，也就是 17.4B 参数。
2. 一般而言，注意力参数与总参数之比为 $$4DNH / (4DNH + 3DF) = 4D^2 / (4D^2 + 12D^2) = 1/4$$。这意味着大约 1/4 的参数用于注意力。
3. 每个 token 的 KV 缓存在 int8 下为 $$2 \cdot L \cdot N \cdot H = 2 \cdot 64 \cdot 4096$$，即 `512 KiB / token`。

</details>

**问题 2：** 在 `{'X': 4, 'Y': 8, 'Z': 4}` 上执行 A[B<sub>X</sub>, D<sub>Y</sub>] \*<sub>D</sub> W[D<sub>Y</sub>, F] 总共需要多少 FLOPs？每个 TPU 执行多少 FLOPs？

<details class="answer-box" markdown="1">
<summary>点击这里查看答案。</summary>

该操作的"理论"总 FLOPs 为 $$2 \cdot B \cdot D \cdot F$$。但由于计算没有沿 Z 维分片，我们实际上做了 Z 倍的 FLOPs，即总共 $$2 \cdot B \cdot D \cdot F \cdot Z$$ FLOPs。由于计算沿其他维度分片，每设备总量约为 $$2 \cdot B \cdot D \cdot F / (X \cdot  Y)$$。

</details>

**问题 3：** 执行 $A[I,J,K,L] * B[I,J,M,N,O] \rightarrow C[K,L,M,N,O]$ 涉及多少 FLOPs？

<details class="answer-box" markdown="1">
<summary>点击这里查看答案。</summary>

按照上面的规则，I 和 J 是收缩维，K、L、M、N、O 是非收缩维。没有"批量维"，所以结果就是 $$2 \cdot I \cdot J \cdot K \cdot L \cdot M \cdot N \cdot O$$，即所有轴的乘积。如果存在共享轴，它只会被计一次。

</details>

**问题 4：** 分组多查询注意力的算术强度是多少（忽略 Q/K/V/O 投影）？*用 Q 与 KV 的序列长度 T、S 以及多查询因子 G 的函数给出答案。* 在什么上下文长度下注意力变为 FLOPs 受限？给定我们 TPU 的 HBM 带宽，画出随上下文长度增长、注意力相对于 FFW 块的有效相对开销。*提示：假设我们使用不做任何多余读写的高效注意力实现。考虑 T = S 和 T << S 两种极限。*

<details class="answer-box" markdown="1">
<summary>点击这里查看答案。</summary>

自注意力需要加载 $$Q$$、$$K$$、$$V$$ 激活，然后计算 $$\text{softmax}(Q \cdot K) \cdot V$$，再把结果写回 HBM。这会借助 Flash Attention 完成，所以下面的数学有一些附加说明，但基本上 bf16 自注意力执行

$$\text{Q[B,T,N,H]} \rightarrow_\text{reshape} \text{Q[B, T, K, G, H]} \cdot \text{K[B, S, K, H]} \rightarrow \text{O[B, T, S, K, G]}$$

$$U=\text{softmax}_S(\text{O[B, T, S, K, G]})$$

$$\text{U[B, T, S, K, G]} \cdot \text{V[B, S, K, H]} \rightarrow \text{X[B, T, K, G, H]}$$

所以总字节数为 $$2 * \text{sizeof}(Q) + 2 * \text{sizeof(K or V)} = 4BTNH + 4BSKH = 4BHK * (TG + S)$$，总 FLOPs 为 $$4BTSNH + O(BTSN)$$，算术强度为 $$4BTSKGH / (4BHK * (TG + S))$$。

因此基本上，预填充时 $$S=T$$，算术强度为 $$4BT^2KGH / 4BHKT \cdot (G+1) = TG/(G + 1) = O(T)$$。生成时 $$T=1$$，于是 $$4BSKGH / (4BHK \cdot (G + S)) = SG / (G + S) \rightarrow G$$（假设 $$S$$ 非常大）。取决于你如何理解题目，在预填充或训练中，假设不做序列分片，自注意力在 S=240 时变为计算受限。生成时我们永远不会计算受限，因为 $$G$$ 很小。尽管如此，可以看出增大 $$G$$ 会让我们更接近计算受限。

</details>

**问题 5：** 序列长度为多少时，自注意力 FLOPs 等于 QKVO 投影的 FLOPs？

<details class="answer-box" markdown="1">
<summary>点击这里查看答案。</summary>

这纯粹是求解 $$24BTDNH = 12BT^2NH$$ 何时成立的问题。化简得 $$2D = T$$，所以例如 $$D=4096$$ 时，答案是 $$8192$$。这告诉我们，在大多数合理的上下文长度下，矩阵乘法的 FLOPs 更大。

</details>

**问题 6：** 假设前向传播中我们只保存 Transformer 层里 7 个主要矩阵乘法各自的输出（Q、K、V、O \+ 三个 FFW 矩阵）。反向传播中需要"重计算"多少额外的 FLOPs？

<details class="answer-box" markdown="1">
<summary>点击这里查看答案。</summary>

只保存七个矩阵乘法输出（Q、K、V、O、W₁、W₂、W₃）意味着反向传播必须重算两个注意力矩阵乘法

$$QK^{\top} \quad\text{and}\quad \operatorname{softmax}(QK^{\top})V$$

才能得到 $\frac{\partial L}{\partial W_\text{O}}$。

每个都是在 $B$ 个序列和 $N$ 个头上批处理的 $T \times T$ 矩阵乘法，所以额外 FLOPs 为

$$4 \; B \, T^{2} \, N \, H.$$

其他被重算的操作是：
1. 为计算 $\frac{\partial L}{\partial W_\text{In1}}$ 和 $\frac{\partial L}{\partial W_\text{In2}}$ 需要 $O(BTD)$。
2. 为计算 $\frac{\partial L}{\partial W_\text{Out}}$ 需要 $O(BTF)$。

</details>

**问题 7：** DeepSeek v3 称其在 14.8T token 上训练用了 2.79M H800 小时（[来源](https://arxiv.org/pdf/2412.19437v1)）。已知它有 37B 激活参数，他们大致达到了怎样的硬件利用率？*提示：注意他们使用 FP8 FLOPs 且不带结构化稀疏。*

<details class="answer-box" markdown="1">
<summary>点击这里查看答案。</summary>

从[这里](https://lenovopress.lenovo.com/lp1814.pdf)的规格表可知，带稀疏的 FP8 性能为 3,026 TFLOPs/s，不带稀疏通常为其一半（`1.513e15` FLOPs/s）。2.79M H800 小时意味着总共 `2.79e6 * 1.513e15 * 60 * 60 = 1.52e25` FLOPs。按 37B 激活参数计，这次训练应使用约 `6 * 37e9 * 14.8e12 = 3.3e24` FLOPs。也就是说 FLOPs 利用率约为 `3.3e24 / 1.52e25 = 21.7%`。

</details>

**问题 8：** 混合专家（MoE）模型有 $E$ 份标准稠密 MLP 块，每个 token 激活其中 $k$ 个专家。在 TPU v5e 上、权重为 int8 的 MoE 需要多大的批大小（以 token 计）才能计算受限？对于有 256 个（路由）专家、$k=8$ 的 DeepSeek，这个数是多少？

<details class="answer-box" markdown="1">
<summary>点击这里查看答案。</summary>

因为有 $E$ 个专家，int8 下每个权重矩阵需要加载 $E \cdot D \cdot F$ 字节。因为每个 token 激活 $k$ 个专家，每个权重矩阵有 $2\cdot k \cdot B \cdot D \cdot F$ FLOPs。要在 int8 权重、bfloat16 FLOPs 下计算受限，需要算术强度（每加载字节的 FLOPs）超过 TPU 的约 240 FLOPs/字节，这发生在 $(2\cdot k \cdot BDF) / EDF > 240$ 即 $k \cdot B / E > 120$ 时。

因此，需要 $B > 120 \cdot E / k$ 才能计算受限。对 DeepSeek，这给出 $B > 120 \cdot 256 / 8 = 3840$。对生成阶段来说，这是一个大得惊人的批大小。

</details>

<h3 markdown="1" class="next-section">第 4 部分到此结束！第 5 部分（关于扩展 Transformer 训练），[请点击这里](training-zh.html)！</h3>

## 附录 {#appendix}

### 附录 A：Flash Attention 是如何工作的？ {#appendix-a-how-does-flash-attention-work}

对把 Transformer 扩展到超长上下文的传统反对意见是：注意力的 FLOPs 和内存占用随上下文长度平方增长。虽然注意力 QK 乘积的形状确实是 $[B, T, S, N]$（B 是批大小，T 和 S 是 Q 与 K 的序列维，N 是头数），但这一说法有几个重要的附加条件：

1. 如前所述，尽管是平方增长，注意力 FLOPs 只有在 $$T > 8 \cdot D$$ 时才占主导；而且训练时单个注意力矩阵的内存，与驻留内存中的全部权重和激活检查点相比是很小的，分片后尤其如此。
2. 我们并不需要完整物化注意力矩阵才能计算注意力！我们可以计算局部的和与最大值，从而任何时候都不必物化超过一小块数组。虽然总 FLOPs 仍是平方级，但内存压力大幅降低。

第二个观察最早由 [Rabe et al. 2021](https://arxiv.org/abs/2112.05682) 提出，随后出现在 [Flash Attention 论文](https://arxiv.org/abs/2205.14135)（Dao et al. 2022）中。基本思想是按 K/V 分块计算注意力：先算出局部 softmax 和一些辅助统计量，再传给下一块，与下一块的局部结果合并。具体地，我们计算

1. **M：** $$q \cdot k$$ 沿序列维的滚动最大值
2. **O：** 沿序列维的滚动完整注意力 softmax
3. **L：** 滚动分母 $$\sum_i \exp(q \cdot k_i - \text{running max})$$

有了这些，我们只需常量级的内存就能计算新的最大值、新的滚动和以及新的输出。粗略地描述其原理：注意力大致是这样一个操作：

$$\text{Attn}(Q, K, V) = \sum_i \frac{\exp(Q \cdot K_i - \max_j Q \cdot K_j) V_i}{\sum_l \exp(Q \cdot K_l - \max_j Q \cdot K_j)}$$

减去最大值是为了数值稳定性，而且减掉它不影响结果，因为 $$\sum_i \exp(a_i + b) = \exp(b) \sum \exp(a)$$。只看上面的分母，设想有两段连续的键向量块 $$K^1$$ 和 $$K^2$$，并分别计算它们的局部 softmax 和 $$L^1$$ 与 $$L^2$$：

$$L^1 = \sum_i \exp(Q \cdot K_i^1 - \max_j Q \cdot K_j^1)$$

$$L^2 = \sum_i \exp(Q \cdot K_i^2 - \max_j Q \cdot K_j^2)$$

那么可以用下式把它们合并成这两块合在一起的完整 softmax 和：

$$L^\text{combined} = \exp(M^1 - \max(M^1, M^2)) \cdot L^1 + \exp(M^2 - \max(M^1, M^2)) \cdot L^2$$

其中

$$M^1 = \max_j Q \cdot K_j^1 \text{ and } M^2 = \max_j Q \cdot K_j^2$$

对完整的 softmax 也可以这样做，于是我们就有了累积任意大 softmax 和的方法。下面是 Flash Attention 论文中的完整算法。

![](assets/img/flash-algo.png)

从硬件角度看，这让我们能把 Q 的分块放进 VMEM（即上面算法所称的片上 SRAM），于是每次迭代只需加载 KV 块，提高了算术强度。我们还可以把滚动统计量保存在 VMEM 中。

最后值得强调一个微妙之处：一个注意力 softmax 的性质被用来让 Flash 的 VJP（反向模式导数）计算在训练中切实可行。我们定义一个中间 softmax 数组：

$$S_{ij} = \frac{e^{\tau q_i \cdot k_j}}{\sum_l e^{\tau q_i \cdot k_l}}$$

在注意力中，我们从反向模式的 *dO* 和 *V* 数组得到 *dS*：

$$dS_{ij} = dO_{id} \cdot_d V_{jd} = \sum_d dO_{id} V_{jd}$$

在把这个梯度反向传播到 Q 和 K 时

$$d(q_i \cdot k_j) = (dS_{ij} - S_{ij} \cdot_j dS_{ij}) S_{ij}$$

我们利用了一个恒等式，把沿很大的键**长度**维的收缩，换成沿特征**深度**维的局部收缩。

$$\begin{align*}
S_{ij} \cdot_j dS_{ij} &= \sum_j \frac{e^{\tau q_i \cdot k_j}}{\sum_k e^{\tau q_i \cdot k_k}} \sum_d dO_{id} V_{jd} \\
&= \sum_d dO_{id} \sum_j \frac{e^{\tau q_i \cdot k_j}}{\sum_k e^{\tau q_i \cdot k_k}} V_{jd} \\
&= \sum_d dO_{id} O_{id} \\
&= dO_{id} \cdot_d O_{id}
\end{align*}$$

这一替换对于实现 VJP 的序列分块*局部*计算至关重要，并使 ring attention 等更巧妙的分片方案成为可能。


[^1]: <b>收缩</b>维是在操作中被求和消去的轴（它们出现在两个输入中但不出现在输出中），比如矩阵乘法的内维。<b>批量</b>维是同时出现在两个输入中、并原样带到输出的共享轴；它们索引相互独立的子问题，在 FLOP 计数中不互相相乘。用 einsum 的话说：同时出现在两个输入和输出中的标签是批量维；出现在两个输入中但在输出中缺席的标签是收缩维。

[^2]: 注意，一些现代开源模型引入了局部注意力或其他降低注意力开销的优化，会改变这条 Roofline。

[^3]: 严格来说，只有当我们沿与专家相同的轴做数据分片或序列分片时才会发生这种情况。

## 参考文献 {#references}

<ol class="references">
<li id="ref-1">Noam Shazeer. <i>GLU Variants Improve Transformer</i>. 2020.</li>
<li id="ref-2">Noam Shazeer. <i>Fast Transformer decoding: One write-head is all you need</i>. 2019.</li>
<li id="ref-3">Joshua Ainslie et al. <i>GQA: Training generalized multi-query transformer models from multi-head checkpoints</i>. 2023.</li>
<li id="ref-4">Noam Shazeer et al. <i>Outrageously large neural networks: The Sparsely-Gated Mixture-of-experts layer</i>. 2017.</li>
</ol>
