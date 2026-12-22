## Transformer 推理基础 {#the-basics-of-transformer-inference}

假设你已经训练好了一个 Transformer，现在想用它来生成一些新的序列。_说到底，基准分数上涨、损失曲线下降，都只是代理指标——真正有意思的事情，要等到真刀真枪跑起来才会发生！_[^1]

采样在概念上很简单。我们输入一个序列，我们心爱的 Transformer 就会吐出 $$\log p(\text{next token}_i \vert \text{previous tokens})$$，也就是所有可能的下一个 token 的对数概率。我们可以从这个分布中采样，得到一个新 token。把这个 token 追加到序列末尾并重复这一过程，我们就得到了一个作为提示词续写的 token 序列。

![](assets/img/naive-inference.png)

*图：从 Transformer 中进行朴素采样。蓝色的 logits 给出了下一个 token 的分布，我们可以从中采样。注意每一步都要重新处理整个前缀，导致该算法的运行时间为 $\Theta(n^2)$。*

我们刚刚描述的就是 Transformer 采样的朴素实现。虽然它能工作，但**实践中我们绝不会这么做**，因为每生成一个 token 都要重新处理整个序列。这个算法在 FFW 上是 $$O(n^2)$$、在注意力机制上是 $$O(n^3)$$——而这一切只是为了生成 $$n$$ 个 token！

**如何避免这一点？**与其每次都做完整的前向传播，我们发现可以保存每次前向传播中的一些中间激活，从而避免重新处理之前的 token。具体来说，由于在点积注意力中一个 token 只关注它之前的 token，我们可以把每个 token 的 key 和 value 投影写入一个称为 **KV 缓存**的新数据结构。一旦保存了过去 token 的这些 key/value 投影，未来的 token 只需计算自己的 $$q_i \cdot k_j$$ 乘积，而无需在更早的 token 上执行任何新的 FLOPs。太妙了！

有了这个思路，推理就包含两个关键部分：

* <b style="color: red;">预填充（Prefill）</b>：给定一个长提示词，我们同时处理提示词中的所有 token，并把得到的激活（具体来说是 key-value 投影）保存在 **"KV 缓存"**中。我们还会保存最后一个 token 的 logits。
* <b style="color: blue;">生成（Generation）</b>：给定 KV 缓存和上一步的 logits，我们从 logits 中增量地采样一个 token，把这个 token 喂回 Transformer，并为下一步产生一组新的 logits。我们还会把这个新 token 的 KV 激活追加到 KV 缓存中。如此重复，直到遇到特殊的 `<EOS>` token 或达到某个最大长度限制。

下面是使用 KV 缓存进行采样的示意图：

![](assets/img/cached-inference.png)

*图：使用 KV 缓存的高效 Transformer 采样示意图。<b style="color: red;">预填充</b>处理我们的提示词，并把所有逐 token 的 key-value 激活保存到缓存中。<b style="color: blue;">生成</b>拿着这个缓存（以及最后一个 token 的 logits），采样一个新 token，让这个新 token 穿过模型，关注 KV 缓存，并把新 token 的 key-value 投影存回缓存。在 MLP 块上这是一个 $O(n)$ 算法。*

通过使用 KV 缓存进行采样，我们把生成 $n$ 个 token 的时间复杂度降到了 FFW 上的 $$O(n)$$ 和注意力上的 $$O(n^2)$$，因为我们从不重新处理之前的 token。不过，生成一个序列仍然需要许多次前向传播——当你向 Gemini 或 ChatGPT 提问、结果逐字流式返回时，背后发生的就是这件事。每个 token（通常）都是一次对庞大模型的独立（但部分缓存的）Transformer 调用。

我们很快就会看到，<b style="color: red;">预填充</b>和<b style="color: blue;">生成</b>是截然不同的两种生物——Transformer 推理其实是伪装成一个任务的两个任务！与训练相比，KV 缓存也是一个全新且重要的复杂性来源。

### 我们到底想优化什么？ {#what-do-we-actually-want-to-optimize}

在继续之前，值得强调推理中一个全新的维度：延迟。训练时我们只关心吞吐量（**每块芯片**每秒处理的总 token 数），而推理时我们必须关心产出 token 的速度（包括**首 token 延迟（Time To First Token, TTFT）**和**逐 token 延迟**）。例如：

* 用于评测和数据生成的**离线批量推理**只关心推理的总体成本，对单个样本的延迟毫不在意。
* **聊天界面/流式任务**需要在大规模下低成本运行，同时保持低 TTFT，并且生成 token 的速度要快过人类的阅读速度。
* **边缘推理**（例如在你笔记本上跑 `llama.cpp`）只需要以尽可能低的延迟一次服务一个用户，可能还面临严苛的硬件约束。

最大化硬件利用率依然至关重要，它有助于降低成本和 TTFT，但与训练不同，它并不*必然*在所有场景下都转化为单个用户更好的体验。加速器、系统和模型架构层面的许多优化，都在延迟、吞吐量、上下文长度乃至模型质量之间做权衡。

### 更细粒度地看 Transformer {#a-more-granular-view-of-the-transformer}

到目前为止，我们大多把 Transformer 当作一堆前馈块的堆叠。从 FLOPs 和内存的角度看这通常是合理的，但要正确建模推理还不够。[^2]正如我们在[第 4 部分](transformers-zh.html)中看到的，Transformer 前向传播的主要组成部分是：

1. **一堆线性运算**，包括 MLP（$W_{in}$、$W_{out}$）以及注意力的 QKV 投影和输出投影（$W_Q$、$W_K$、$W_V$ 和 $W_O$）。这些都要从 HBM 读取参数和一批激活，做一些 FLOPs，再把结果写回 HBM。
2. **点积注意力**。我们需要从 HBM 读取一批 key-value 投影和一批 query 激活，做几个内积和一些 softmax 运算，再把注意力结果写回 HBM。
3. **其他一切**，包括应用层归一化、激活函数、token 采样、更新 KV 缓存以及位置嵌入。这些确实会消耗一些 FLOPs，但要么被上述运算掩盖，要么被融合进上述运算。

在接下来的几节里，我们会在预填充和生成的语境下逐一审视这些部分，并追问什么最可能成为性能瓶颈。在单个加速器内部，我们是计算受限还是内存受限？我们要强调：预填充和生成的答案会有天壤之别。

### 线性运算：瓶颈在哪里？ {#linear-operations-what-bottlenecks-us}

无论位于 MLP 块还是注意力中，我们所有的线性运算在概念上都是一样的。它们的算术强度取决于批大小。我们在[第 1 节](roofline-zh.html)做过这个推导，但值得再重复一遍。来看一个矩阵乘法：一个 $\text{bf16[B, D]}$ 的批次乘以一个 $\text{bf16[D, F]}$ 的矩阵。这可以是大的 MLP 块（$W_\text{in}$ 或 $W_\text{out}$），也可以是某个较小的注意力投影（$W_Q$、$W_K$、$W_V$、$W_O$）。要做这个矩阵乘法，我们需要把这两个数组从 HBM 加载进 MXU，做乘法，再把结果写回 HBM。和之前一样，我们有：

$$T_\text{math} = \frac{\text{Computation FLOPs}}{\text{Accelerator FLOPs/s}} = \frac{2BDF}{\text{Accelerator FLOPs/s}}$$

$$T_\text{comms} = \frac{\text{Communication Bytes}}{\text{Bandwidth Bytes/s}} = \frac{2BD + 2FD + 2BF}{\text{Bandwidth Bytes/s}}$$

TPU 或 GPU 可以边加载边计算，让二者重叠，因此要达到计算受限，我们需要 $$T_\text{math} \geq T_\text{comms}$$，即：

$$\frac{2BDF}{2BD + 2DF + 2BF} \geq \frac{\text{Accelerator FLOPs/s}}{\text{Bandwidth Bytes/s}} \underset{\text{TPU v5e}}{=} \frac{1.97E+14}{8.20E+11} = 240$$

其中右侧就是我们硬件的算术强度。现在假设 $D$ 和 $F$ 相比 $B$ 非常大（通常我们的批次至多 500，而 $D$ 和 $F > 10k$），我们可以利用 $\small{2BD + 2DF + 2BF \approx 2DF}$ 这一事实简化分母，得到

$$\begin{align*}
\frac{2BDF}{2BD + 2DF + 2BF} \approx \frac{2BDF}{2DF} \geq \frac{\text{Accelerator FLOPs/s}}{\text{Bandwidth Bytes/s}} \\
\underset{\text{TPU v5e}}{=} \frac{1.97E+14}{8.20E+11} \implies B \geq 240 = B_{\text{crit}}
\end{align*}$$

如果我们对权重量化，或在矩阵乘法中使用更低精度的 FLOPs，这个临界批大小会发生变化。例如，把权重量化到 int8 或 fp8，$B_\text{crit}$ 会减小 2 倍；如果用 int8 或 fp8 做 FLOPs，$B_\text{crit}$ 会增大 2 倍。因此，若令 $\beta = \text{bits per param} / \text{bits per activation}$、$\alpha_\text{hbm} = C / W_\text{hbm}$，其中 $C$ 始终是 **bf16** 的 FLOPs/s（所以对 TPU v5e 有 $\alpha_\text{hbm} = 240$），我们的临界批大小实际上是 $B_\text{crit} = \beta \alpha_\text{hbm}$。

<p markdown="1" class="takeaway">**要点：**Transformer 的矩阵乘法是计算受限的，*当且仅当*每副本的 **token** 批大小大于 $B_\text{crit} = C / W_\text{hbm} \cdot (\text{bits per param} / \text{bits per activation}) = \beta \cdot \alpha_\text{hbm}$，其中 $C$ 是 bf16 FLOPs/s。对于 TPU v5e 上的 bf16 参数和激活，这个值是 240 个 token；对于 H100，约为 295 个 token。</p>

训练时，我们在所有矩阵乘法中都会有很高的算术强度，因为同一份权重会被一个非常大的批次复用。**这种高算术强度会延续到预填充，因为用户提示词通常有数百乃至数千个 token 长。**如前所述，TPUv5e 的硬件算术强度是 240，所以只要把一个超过 240 token 的序列喂给运行在该硬件上的 bf16 稠密模型，我们就可以预期它是计算受限的，一切安好。比这更短的提示词理论上可以打包成批以获得更高利用率，但通常没有必要。

<p markdown="1" class="takeaway">**要点：**预填充期间，所有矩阵乘法基本上总是计算受限的。因此，只需最大化硬件利用率或 MFU（Model FLOPs Utilization，模型 FLOPs 利用率），就足以最大化每芯片吞吐量（成本）和延迟（以 TTFT 的形式）。除非提示词极短，否则按提示词级别做批处理只会增加延迟，换来的预填充吞吐量提升却很小。</p>

然而在生成期间，对每个请求而言，由于步骤之间存在顺序依赖，我们每次前向传播只能处理一个 token！因此我们只能（轻松地）通过把多个请求批在一起、在批维度上并行来获得良好的利用率。后面我们会详细讨论这一点，但要在不影响延迟的前提下把许多并发请求真正批在一起是很难的。正因如此，**生成时要用满硬件 FLOPs 困难得多。**

<p markdown="1" class="takeaway">**要点：**生成期间，总 token 批大小必须大于 $B_{\text{crit}}$，线性/前馈运算才会是计算受限的（TPU v5e 上 bf16 参数对应 240）。由于生成是逐 token 串行发生的，这要求我们把多个请求批在一起，而这很难！</p>

*值得注意这个数字有多大！*生成长批大小 240 意味着 240 个并发请求同时在生成，对稠密模型来说就是 240 份独立的 KV 缓存。这意味着实践中很难达到，除非在某些批量推理场景。相比之下，预填充时一次推过 240 个以上的 token 相当常规，尽管随着稀疏性增加需要一些额外的注意。

**注意这个具体数值会随量化方式和硬件而不同。**加速器通常能在更低精度下提供更多算力。例如，参数是 int8 但计算用 bf16 时，临界批大小降到 120；激活和参数都是 int8 时，它又跳回 240，因为 TPUv5e 能提供 400 TOPs/s 的 int8 x int8 算力。

### 注意力呢？ {#what-about-attention}

当我们考察点积注意力运算时，事情变得更复杂，尤其是还必须考虑 KV 缓存。来看纯多头注意力中的一个注意力头。在一次 Flash Attention 融合中，我们[^3]：

1. 从 HBM 读取 $Q$ 激活，形状为 $\text{bf16[B, T, D]}$。
2. 从 HBM 读取 $KV$ 缓存，它是一对 $\text{bf16[B, S, D]}$ 张量。
3. 在 $$QK$$ 矩阵乘法中执行 $2BSTD$ 次 FLOPs。使用 Flash Attention 时，我们无需把 $\text{bf16[B, S, T]}$ 的注意力矩阵写回 HBM。
4. 在注意力 $$AV$$ 矩阵乘法中执行 $2BSTD$ 次 FLOPs。
5. 把得到的 $\text{bf16[B, T, D]}$ 张量写回 HBM。

把它们合在一起，我们得到：

$$\text{Multiheaded Attention Arithmetic Intensity} = \frac{4BSTD}{4BSD + 4BTD} = \frac{ST}{S+T}$$

对预填充来说，由于做的是自注意力，$S=T$，于是化简为 $T^2 / 2T = T / 2$。这非常好，因为它意味着**预填充期间注意力的算术强度是 $\Theta(T)$**。也就是说，注意力很容易达到计算受限。只要序列长度相当大，就没问题！

但生成的序列维度是平凡的，而且 $B$ 和 $D$ 维度会相消，我们可以做如下近似：

$$S \gg T = 1 \implies \frac{ST}{S+T} \approx 1$$

这就糟糕了，因为它意味着我们无法做任何事来提升生成期间注意力的算术强度。我们只做了一点点 FLOPs，却要加载庞大的 KV 缓存。**所以注意力在生成期间基本上总是内存带宽受限的！**

<p markdown="1" class="takeaway">**要点：**预填充期间，只要序列长度合理（大约 $\gt 480$ 个 token），注意力通常是计算受限的；而生成期间我们的算术强度很低且恒定，所以总是内存带宽受限。</p>

*从概念上讲，这是为什么？*主要是因为在模型的线性部分我们是计算受限的：参数（内存带宽消耗大户）被许多批内条目复用。然而每个批内条目都有自己的 KV 缓存，所以更大的批大小意味着更多的 KV 缓存。除非对架构做激进的调整，否则这里几乎*总是*内存受限。

这也意味着，一旦参数内存与 KV 缓存内存规模相当，继续增大批大小带来的吞吐量收益就会递减。递减收益伤害你的程度，取决于单个序列的参数字节数与 KV 缓存字节数之比，即大致是 $2DF / SHK$ 这个比值。由于 $HK\approx D$，这大致取决于 $F$ 与序列长度 $S$ 之比。它还取决于那些让 KV 缓存变小的架构改动（我们稍后会详谈）。

### LLM 延迟与吞吐量的理论估计 {#theoretical-estimates-for-llm-latency-and-throughput}

由这些数学，我们可以对优化时应瞄准的步时给出相当好的界。**（注意：如果整章只希望读者记住一件事，那就是下面这个。）**对于生成期间的小批大小（这很常见），我们可以假设注意力和 MLP 块都是内存带宽受限的，从而给出每步延迟的下界：

$$\begin{equation*}
\text{Theoretical Min Step Time} = \frac{\text{Batch Size} \times \text{KV Cache Size} + \text{Parameter Size}}{\text{Total Memory Bandwidth}}
\end{equation*}$$

类似地，对吞吐量：

$$\begin{equation*}
\text{Theoretical Max Tokens/s} = \frac{\text{Batch Size} \times \text{Total Memory Bandwidth}}{\text{Batch Size} \times \text{KV Cache Size} + \text{Parameter Size}}
\end{equation*}$$

最终，随着批大小增长，FLOPs 开始压过参数加载，因此实践中我们有更一般的公式：

$$\begin{align}
\tiny \text{Theoretical Step Time (General)} = \underbrace{\frac{\text{Batch Size} \times \text{KV Cache Size}}{\tiny \text{Total Memory Bandwidth}}}_{\text{Attention (always bandwidth-bound)}} + \underbrace{\max\left(\frac{2 \times \text{Batch Size} \times \text{Parameter Count}}{\text{Total FLOPs/s}}, \frac{\text{Parameter Size}}{\text{Total Memory Bandwidth}}\right)}_{\tiny \text{MLP (can be compute-bound)}}
\end{align}$$

其中注意力部分（左侧）永远不会是计算受限的，因此不需要 FLOPs Roofline。这些公式对粗估计算相当有用，例如：

<b markdown="1" style="color: #57cf57;">随堂测验：</b>假设我们想在 TPU v5e 4x4 切片上，以 int8 参数、bf16 FLOPs，对一个 30B 参数的稠密模型执行一次批大小为 4 个 token 的生成步，上下文 8192，KV 缓存为每 token 100 kB。这次操作延迟的一个合理下界是多少？如果想采样一批 256 个 token 呢？

<details class="answer-box" markdown="1">
<summary>点击这里查看答案。</summary>

**答案：**int8 下参数占 30e9 字节，按给定规格每份 KV 缓存占 `100e3 * 8192 = 819MB`。我们有 16 块芯片，每块带宽 `8.2e11` 字节/s、bf16 算力 `1.97e14` FLOPs/s。由上面的公式，由于批大小很小，我们预期步时至少为 `(4 * 819e6 + 30e9) / (16 * 8.2e11) = 2.5 ms`。到 256 个 token 时，MLP 块已深入计算受限区间，步时约为 `(256 * 819e6) / (16 * 8.2e11) + (2 * 256 * 30e9) / (16 * 1.97e14) = 21ms`。

</details>

可以看到，这里吞吐量与延迟之间存在明显的权衡。小批次快但硬件利用不佳；大批次慢但高效。下面是对一些较老的 PaLM 模型计算出的延迟-吞吐量 Pareto 前沿（来自 [ESTI 论文](https://arxiv.org/pdf/2211.05102)<sup class="cite-ref"><a href="#ref-1">[1]</a></sup>）：

![](assets/img/latency-cost.png)

*图：若干 PaLM 模型的成本（即吞吐量）与延迟的 Pareto 前沿。注意芯片数（C）和批大小（B）如何让你沿 Pareto 前沿移动，唯一的例外是绿点（PaLM 540B 的 C:32 B:16），那里可用内存使该配置无法支撑一个好的批大小，导致吞吐量受损。注意吞吐量通常在批大小 240 之后趋于平坦。int8 权重带来更好的延迟-吞吐量 Pareto 最优，但并没有更高的最大吞吐量。*

我们不仅以批大小为旋钮在延迟和吞吐量之间权衡，当受限于 HBM 时，还可能偏好更大的拓扑而非更小的，以便容纳更大的批次。[下一节](applied-inference-zh.html)会更详细地探讨这一点。

<p markdown="1" class="takeaway">**要点：**如果你在乎生成吞吐量，就使用尽可能大的每芯片批大小。任何高于 TPU 算术强度（$B_\text{crit}$，通常是 120 或 240）的每芯片批大小都能最大化吞吐量。为此你可能需要扩大拓扑。更小的批大小则允许你以吞吐量为代价改善延迟。</p>

<details class="answer-box" markdown="1">
<summary>从硬件角度看这有一些注意事项。点击这里看一些细节。</summary>

这些都相当理论化。实践中我们常常看不到那么陡峭分明的 Roofline 拐点，原因有几个：

* 我们假设 HBM 读取能与 FLOPs 完美重叠，这并不现实，因为我们的编译器（XLA）会犯错。
* 对分片模型，XLA 也常常无法把模型分片矩阵乘法的 ICI 通信与 FLOPs 本身高效重叠，所以超过 $$\text{BS}=32$$ 后线性运算往往开始付出延迟代价。
* 超过理论 Roofline 的批大小仍会因重叠不完美而看到一些吞吐量提升，但这是一个很好的启发式。

</details>

### 内存呢？ {#what-about-memory}

我们花了不少篇幅看带宽和 FLOPs，却还没看内存。得益于我们的新数据结构——KV 缓存，推理时的内存图景大不相同。本节我们挑一个真实模型（LLaMA 2-13B）来展示差异有多大：

| 超参数             | 值     |
| ------------------ | ------ |
| L (num_layers)     | 40     |
| D (d_model)        | 5,120  |
| F (ffw_dimension)  | 13,824 |
| N (num_heads)      | 40     |
| K (num_kv_heads)   | 40     |
| H (qkv_dim)        | 128    |
| V (num_embeddings) | 32,000 |

推理时是什么在占用内存？显然是我们的参数。数一数，我们有：

| 参数             | 公式                                                                                                             | 大小（字节）                                                   |
| ---------------- | ---------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------- |
| FFW 参数         | d_model<sup>2</sup> x ffw_multiplier x 3（对应 SwiGLU 的 gate、up、down 投影）x n_layers                          | 5,120 x 5,120 x 2.7 x 3 x 40 = **8.5e9**                       |
| 词表参数         | 2（输入与输出嵌入）x n_embeddings x d_model                                                                       | 2 x 32,000 x 5,120 = **0.3e9**                                 |
| 注意力参数       | [2（*q 与输出*）x d_model x n_heads x d_qkv + 2（*对应 k 与 v*）x d_model x n\_kv\_heads x d_qkv] x n_layers      | (2 x 5,120 x 40 x 128 + 2 x 5,120 x 40 x 128) x 40 = **4.2e9** |

把这些参数加起来，得到 8.5e9 + 4.2e9 + 0.3e9 = **总计 13e9 参数**，正如预期。前面几节我们看到，训练时我们可能以 bfloat16 存参数、以 float32 存优化器状态，那大约要用 130GB 内存。但与我们的梯度检查点相比就相形见绌了——后者可能用掉数 TB。

**推理有何不同？**推理时我们只存一份参数，假设是 bfloat16，占 26GB——实践中通过量化往往还能远低于此。没有优化器状态或梯度需要跟踪。由于我们不做检查点（不为反向传播保留激活），预填充[^4]和生成的激活占用都微不足道。如果预填充 8k 个 token，单个激活只占约 `8,192 x 5,120 x 2 bytes = 80MB` 内存。更长的预填充可以拆成许多更小的前向传播，所以长上下文也不成问题。生成用的 token 比这还少，激活更是可以忽略。

**主要区别在于 KV 缓存**。它们是所有过去 token 的 key 和 value 投影，其大小只受最大允许序列长度的限制。$$T$$ 个 token 的总大小为

$$\text{KV cache size} = 2 \cdot \text{bytes per float} \cdot H \cdot K \cdot L \cdot T$$

其中 $$H$$ 是每个头的维度，$$K$$ 是 KV 头的数量，$$L$$ 是层数，而 2 来自同时存储 key 和 value。

**即使批大小和上下文长度都不大，这也可能迅速膨胀**。对 LLaMA-13B，单个 8192 长度序列在 bf16 下的 KV 缓存是

$$8192\ (T) \times 40\ (K) \times 128\ (H) \times 40\ (L) \times 2\ (\text{bytes}) \times 2 = 6.7 \text{GB}$$

**仅仅 4 份这样的缓存就超过了参数的内存占用！**说清楚一点：LLaMA 2 并未针对长上下文的 KV 缓存大小做优化（情况并不总是这么糟，因为通常 $K$ 会小得多，比如 LLaMA-3），但这仍很有说明意义。在内存或延迟估计中我们不能忽略它们。

### 为 LLaMA 2-13B 建模吞吐量与延迟 {#modeling-throughput-and-latency-for-llama-2-13b}

来看看在 8 块 TPU v5e 上，以不同批大小尽可能高效地执行生成会发生什么，批大小一路上到前面推导的临界批大小（240），以获得最大理论吞吐量。

| 批大小                            |      1 |      8 |     16 |     32 |     64 |    240 |
| :-------------------------------- | -----: | -----: | -----: | -----: | -----: | -----: |
| KV 缓存内存（GiB）                |    6.7 |   53.6 |  107.2 |  214.4 |  428.8 |   1608 |
| 总内存（GiB）                     |   32.7 |   79.6 |  133.2 |  240.4 |  454.8 |   1634 |
| 理论步时（ms）                    |   4.98 |  12.13 |  20.30 |  36.65 |  69.33 | 249.09 |
| 理论吞吐量（tokens/s）            | 200.61 | 659.30 | 787.99 | 873.21 | 923.13 | 963.53 |

8 块 TPU v5e 给我们 128GiB HBM、6.5TiB/s 的 HBM 带宽（每块 0.82TiB/s）和 1600TF/s 的算力。

对这个模型，增大批大小确实带来更高吞吐量，但收益递减来得很快。批大小超过 16 就会 OOM，要接近 240 需要多一个数量级的内存。更大的拓扑可以改善延迟，但每芯片吞吐量已经撞墙。

假设我们保持总参数量不变，但神奇地把 KV 缓存缩小 5 倍（比如用 1:5 的 [GMQA](#tricks-for-improving-generation-throughput-and-latency)，即 8 个 KV 头被 40 个 Q 头共享——详见下一节）。

| 批大小                            |      1 |        8 |       16 |       32 |       64 |      240 |
| :-------------------------------- | -----: | -------: | -------: | -------: | -------: | -------: |
| KV 缓存内存（GiB）                |   1.34 |    10.72 |    21.44 |    42.88 |    85.76 |    321.6 |
| 总内存（GiB）                     |  27.34 |    36.72 |    47.44 |    68.88 |   111.76 |    347.6 |
| 理论步时（ms）                    |   4.17 |     5.60 |     7.23 |    10.50 |    17.04 |    52.99 |
| 理论吞吐量（tokens/s）            | 239.94 | 1,429.19 | 2,212.48 | 3,047.62 | 3,756.62 | 4,529.34 |

KV 缓存变小后，收益递减依然存在，但每芯片理论吞吐量一直到批大小 240 都在持续上升。我们能容纳大得多的 64 批次，而且所有批大小下的延迟都一致更好。延迟、最大吞吐量和最大批大小全都大幅改善！事实上，后来的 LLaMA 世代正是采用了这一优化——LLaMA-3 8B 有 32 个 query 头和 8 个 KV 头（[来源](https://huggingface.co/MaziyarPanahi/Llama-3-13B-Instruct-v0.1/blob/dfdeb40bdb2c149dfa399ea2be0d56eb120f0831/config.json)）。

<p markdown="1" class="takeaway">**要点：**除参数之外，KV 缓存的大小对模型最终的推理性能影响巨大。我们希望通过架构决策与运行时优化的组合把它控制住。</p>

## 提升生成吞吐量与延迟的技巧 {#tricks-for-improving-generation-throughput-and-latency}

自最初的 [Attention is All You Need 论文](https://arxiv.org/abs/1706.03762)以来，人们发展了许多让模型更高效的技术，往往专门针对 KV 缓存。一般来说，更小的 KV 缓存让我们更容易在不损害延迟的情况下增大生成步的批大小和上下文长度，也让 Transformer 周边的系统（比如请求缓存）更好过。忽略对质量的影响，我们可以看到：

**分组多查询注意力（又称 GMQA、GQA）：**我们可以减少 KV 头的数量，让它们在注意力机制中被许多 Q 头共享。极端情况下，可以让所有 Q 头共享单个 KV 头。相比纯 MHA，这按 Q:KV 的比例缩小 KV 缓存，而且人们观察到模型性能对这一改动相对不敏感。

![](assets/img/gmqa.png)

这也有效地提高了注意力计算的算术强度（见[第 4 节](transformers-zh.html)的问题 4）。

**混入一些局部注意力层：**局部注意力把上下文限制在一个小到中等的最大长度内。在训练和预填充时，这相当于把注意力矩阵的掩码从三角形变成一条对角带。这实际上限制了局部层 KV 缓存的最大长度。通过在模型中把一些局部层与一些全局层混合，在超过局部窗口的长上下文下，KV 缓存的大小会大幅缩小。

**跨层共享 KV：**模型可以学会按某种模式在不同层之间共享同一份 KV 缓存。虽然这确实缩小了 KV 缓存，并在增大批大小、缓存、离线存储等方面带来好处，但共享的 KV 缓存可能需要从 HBM 多次读取，*所以它并不必然改善步时。*

![](assets/img/kv-sharing.png)

*
 <b>左：</b>多层纯全局注意力。<b>右：</b>一种全局/局部交错模式并与相邻层共享的示例。来源：<a href="https://research.character.ai/optimizing-inference/?ref=blog.character.ai">Character.ai 博客</a>。*

**量化：**推理通常对参数和 KV 的精度不那么敏感。通过量化参数和 KV 缓存（例如到 int8、int4、`fp8` 等），我们可以同时节省两者的内存带宽，降低达到计算 Roofline 所需的批大小，并省下内存以运行更大的批次。量化还有一个额外优点：即使模型训练时没有用量化，通常也可以在训练后应用。

**使用不规则（ragged）HBM 读取与 Paged Attention：**上面的计算中我们为每份 KV 缓存分配了 8k 上下文，但通常没必要从内存读取整个 KV 缓存——请求的长度分布范围很广，并不会用满模型的最大上下文，所以我们常常可以实现只读取 KV 缓存非填充部分的内核（例如 Flash Attention 的各种变体）。

Paged Attention<sup class="cite-ref"><a href="#ref-2">[2]</a></sup>是在此基础上的进一步改进：它把 KV 缓存存放在操作系统风格的页表中，基本完全避免了对 KV 缓存做填充。这增加了很多复杂性，但意味着每个批次只使用它实际需要的内存。这是一种运行时优化，因此同样与架构无关。

![](assets/img/paged-attention.png)

*图：生成期间，单个 token（"forth"）关注多个 KV 缓存块/页。通过对 KV 缓存分页，我们避免加载或存储超出所需的内存。取自 <a href="https://arxiv.org/pdf/2309.06180">PagedAttention 论文</a>。*

<p markdown="1" class="takeaway">**全局图景：**总而言之，相比标准 MHA Transformer，这些 KV 缓存优化能把 KV 缓存大小缩小一个数量级以上。这可以带来 Transformer 整体成本一个数量级的改善。</p>

## 把推理分布到多个加速器上 {#distributing-inference-over-multiple-accelerators}

到目前为止，我们对如何扩展到单芯片之外一直语焉不详。沿用[第 5 节](training-zh.html)的思路，我们来探索可用的不同策略及其权衡。一如既往，我们会分别考察预填充和生成。

### 预填充 {#prefill}

从 Roofline 的角度看，**预填充与训练几乎完全相同**，几乎所有相同的技术和权衡都适用——模型（Megatron）并行、序列分片（上下文足够长时）、流水线，甚至 FSDP 都可行！你只需把 KV 留着，以便之后做生成。和训练一样，增加芯片数让我们获得更多 FLOPs/s（可能带来更低的 TTFT），但也增加通信开销（可能降低每芯片吞吐量）。

**预填充分片的一般规则：**这里给出一套预填充的通用规则。我们假设只对单个序列做预填充（没有批维度）：

1. *模型分片：*我们通常先做一定程度的模型并行，直到成为 ICI 受限。正如[第 5 节](training-zh.html)所见，在 TPU v5e 上单轴大约是 $F / 2200$（通常是 4-8 路分片）。
2. *序列并行：*超过这一点后，我们做序列并行（类似数据并行，但沿序列维度分片）。虽然序列并行会在注意力中引入一些额外通信，但在较长上下文下通常相当小。和训练一样，我们可以让通信与计算重叠（分别对 Megatron 使用集合矩阵乘法、对序列并行使用 ring attention）。

<p markdown="1" class="takeaway">**要点：**预填充期间，几乎所有训练中可行的分片都能正常工作。先做模型并行直到 ICI 界，然后做序列并行。</p>

### 生成 {#generation}

生成是比预填充更复杂的生物。首先，它更难获得大批大小，因为我们需要把许多请求批在一起。延迟目标也更低。这两点合在一起意味着我们通常更加内存受限、对通信开销更敏感，从而限制了我们的分片策略：

1. **FSDP 不可行：**由于从 HBM 向 MXU 加载参数和 KV 缓存时我们是内存受限的，我们不希望通过 ICI 搬运它们——ICI 大约比 HBM 慢 9 倍。*我们想搬运的是激活而不是权重。*这意味着类似 FSDP 的方法对生成通常完全不可行。[^5]

2. **没有理由做数据并行：**纯数据并行没有帮助，因为它复制我们的参数，并不能帮我们更快地加载参数。你不如启动模型的多个副本。[^6]

3. **没有序列 = 没有序列分片。**想做序列分片？祝你好运。

_这基本上让稠密模型的生成只剩下模型分片的各种变体_。与预填充一样，最简单的做法是简单模型并行（激活完全复制，MLP 的权重沿隐藏维度完全分片），做到 4-8 路时成为 ICI 受限。不过，由于我们常常是内存带宽受限的，我们实际上可以越过这个界限来改善延迟！

**关于生成的 ICI 界：**训练时我们希望计算受限，所以 Roofline 关注的是 ICI 通信何时比 FLOPs 耗时更长。然而生成期间，如果参数加载让我们内存带宽受限，我们可以把模型分片推过这个点，以极小的吞吐量代价（按 tokens/sec/chip 计）改善延迟！更多的模型分片给我们更多 HBM 来加载权重，而 FLOPs 无关紧要。[^7]来看看模型并行做到多少路才会成为瓶颈。

$$\begin{align*}T_\text{HBM comms} = \frac{2DF}{Y \cdot W_\text{hbm}} && T_\text{ICI comms} = \frac{2BD}{W_\text{ici}}\end{align*}$$

$$T_\text{ICI comms} > T_\text{HBM comms} \rightarrow \frac{W_\text{hbm}}{W_\text{ici}} > \frac{F}{Y \cdot B} \rightarrow Y > F / (B \cdot \beta)$$

其中 $\beta = W_\text{hbm} / W_\text{ici}$。对 TPU v5e 和 TPU v6e，这个数通常在 8 左右。这意味着例如若 $F$ 是 16,384、$B$ 是 32，理论上我们可以把模型并行做到 `16384 / (32 * 8) = 64` 路而吞吐量不受实质性影响。这假设我们能把 KV 缓存完全 64 路分片，而这很难：我们在下面讨论。

对注意力层，我们同样以 Megatron 风格沿头维度对注意力的 $$W_Q$$ 和 $$W_O$$ 做模型分片。KV 权重相当小，超过 $K$ 路分片后，复制它们往往比分片更便宜。

<p markdown="1" class="takeaway">**要点：**生成期间我们唯一的选择是模型并行的各种变体。我们的目标是搬运激活，而不是更大的 KV 缓存或参数。批大小大时，我们做模型并行直到 FLOPs-ICI 界（$F / \alpha$）。批大小较小时，可以通过更多模型分片来改善延迟（付出适度的吞吐量代价）。当模型分片路数想超过 KV 头数时，我们还可以沿批维度分片 KV。</p>

### 分片 KV 缓存 {#sharding-the-kv-cache}

**我们还有一个需要分片的额外数据结构——KV 缓存。**同样，我们几乎总是希望避免复制缓存，因为它是注意力延迟的主要来源。为此，我们首先沿头维度对 KV 做 Megatron 分片。这最多只能做到 $K$ 路分片，所以对头数较少的模型，我们把头维度分片到极限，然后沿批维度分片，即 $\text{KV}[2, B_Z, S, K_Y, H]$。这意味着 KV 缓存被完全分布化了。

![](assets/img/esta-figure.png)

*图：注意力机制的对比：(a) 纯模型分片的多头注意力；(b) KV 缓存按批分片的多查询注意力。注意我们需要两次额外的 AllToAll，把激活从模型分片切换到批分片，以便它们作用于 KV 缓存。*

代价是每个注意力层两次 AllToAll——一次把 Q 激活切换到批分片，使我们能以批分片计算注意力；另一次把批分片的注意力输出切回纯模型分片。

<details class="answer-box" markdown="1">
<summary>完整算法在这里！</summary>

这里我们写出在 $Y$ 和 $Z$ 上都做模型并行的完整注意力算法。抱歉我用 $K$ 同时表示 key 张量和 KV 头维度。令 $M=N/K$。

<div markdown="1" class="algorithm">

1. X[B, D] = ...（已有激活，来自上一层，未分片）
2. K[B<sub>Z</sub>, S, K<sub>Y</sub>, H], V[B<sub>Z</sub>, S, K<sub>Y</sub>, H] = ...（已有 KV 缓存，按批分片）
3. Q[B, N<sub>YZ</sub>, H] = X[B, D] \* W<sub>Q</sub>[D, N<sub>YZ</sub>, H]
4. Q[B<sub>Z</sub>, N<sub>Y</sub>, H] = **AllToAll**<sub>Z->B</sub>(Q[B, N<sub>YZ</sub>, H])
5. Q[B<sub>Z</sub>, K<sub>Y</sub>, M, H] = **Reshape**(Q[B<sub>Z</sub>, N<sub>Y</sub>, H])
6. O[B<sub>Z</sub>, S, K<sub>Y</sub>, M] = Q[B<sub>Z</sub>, K<sub>Y</sub>, M, H] \*<sub>H</sub> K[B<sub>Z</sub>, S, K<sub>Y</sub>, H]
7. O[B<sub>Z</sub>, S, K<sub>Y</sub>, M] = **Softmax**<sub>S</sub>(O[B<sub>Z</sub>, S, K<sub>Y</sub>, M])
8. O[B<sub>Z</sub>, K<sub>Y</sub>, M, H] = O[B<sub>Z</sub>, S, K<sub>Y</sub>, M] \*<sub>S</sub> V[B<sub>Z</sub>, S, K<sub>Y</sub>, H]
9. O[B, K<sub>Y</sub>, M<sub>Z</sub>, H] = **AllToAll**<sub>Z->M</sub>(O[B<sub>Z</sub>, K<sub>Y</sub>, M, H])
10. O[B, N<sub>YZ</sub>, H] = **Reshape**(O[B, K<sub>Y</sub>, M<sub>Z</sub>, H])
11. X[B, D] {U<sub>YZ</sub>} = W<sub>O</sub>[N<sub>YZ</sub>, H, D] \*<sub>N,H</sub> O[B, N<sub>YZ</sub>, H]
12. X[B, D] = **AllReduce**(X[B, D] { U<sub>YZ</sub>})

这相当复杂，但你大致能看出它如何运作。新增的通信开销适中，因为它们作用于我们较小的激活；作为回报，我们在加载（驻留不动的）KV 上省下了大量内存带宽。

</div>

</details>

* **序列分片：**如果批大小太小，或上下文很长，我们可以对 KV 缓存做序列分片。同样，这里我们要为跨分片累积注意力付出集合通信代价。首先需要 AllGather Q 激活，然后以类似 Flash Attention 的方式累积 KV。

## 设计一个高效的推理引擎 {#designing-an-effective-inference-engine}

到目前为止，我们孤立地考察了如何高效地优化和分片单个预填充与生成操作。要真正有效地使用它们，我们需要设计一个推理引擎，能在延迟/吞吐量 Pareto 前沿上我们选定的位置喂养这两种操作。

最简单的方法就是先跑一批预填充，再跑一批生成：

![](assets/img/batched-prefill.png)

*图：在最简单的设置中，请求被聚合起来，服务器交替执行一批预填充和调用生成函数，直到所有序列全部完成。*

这很容易实现，也是大多数代码库中的第一个推理配置，但它有多个缺点：

1. **延迟很糟糕。**我们把预填充和生成的批大小耦合在一起。预填充批大小大时，首 token 延迟（TTFT）很糟糕——必须完成所有预填充，任何用户才能看到任何 token。批大小小时，生成吞吐量很糟糕。
2. **短生成被长生成阻塞。**许多序列会比其他序列先完成，在生成期间留下空的批槽位，进一步损害生成吞吐量。批大小和生成长度越大，这个问题越严重。
3. **预填充要填充。**预填充被填充到最长序列的长度，我们浪费大量算力。这有解决方案，但历史上 XLA 让跳过这些 FLOPs 相当困难。同样，批大小和预填充序列长度越大，问题越严重。
4. **我们被迫让预填充和生成共享同一套分片。**预填充和生成住在同一个切片上，意味着两者使用相同的拓扑和分片（除非你保留两份权重），这通常对性能不利——例如生成想要多得多的模型分片。

因此这种方法只推荐用于边缘应用（通常只关心服务单个用户，且使用 FLOPs/字节更低的硬件），以及 Transformer 代码库生命周期早期的快速迭代（因为它简单）。

一个稍好的做法是以批大小 1 执行预填充（此时它是计算受限的，但延迟合理），而在生成期间把多个请求批在一起：

![](assets/img/interleaving.png)

这避免了批式预填充浪费的 TTFT，同时保持高生成吞吐量。我们称之为**交错（interleaved）**配置，因为我们把预填充和生成步骤"交错"起来。这对评测之类以吞吐量为主要目标的批量生成应用非常强大。编排器可以配置为一旦有生成槽位空出就优先执行预填充，即使生成批大小非常大也能确保高利用率。我们还可以避免把预填充填充到最大长度，因为它不与其他请求批在一起。

主要缺点是：当服务器执行预填充时，所有其他请求的生成都会暂停，因为全部算力都会被预填充吃掉。正在忙着解码回复的用户 A 会被正在预填充的用户 B 阻塞。这意味着尽管 TTFT 改善了，token 生成却会抖动且平均偏慢，对许多应用来说不是好的用户体验——其他用户的预填充处在一个请求整体延迟的关键路径上。

为了解决这个问题，我们把解码和预填充分开。虽然 Transformer 推理可以在一台服务器上完成，但从延迟角度看，把这两个不同任务放到两组 TPU/GPU 上执行往往更好。预填充服务器生成 KV 缓存，通过网络发送给生成服务器；后者把多份缓存批在一起，为每份缓存生成 token。我们称之为**"分离式（disaggregated）"**服务。

![](assets/img/disaggregation.png)

这带来几个优势：

1. **大规模下的低延迟**：一个用户的请求永远不会阻塞在另一个用户的请求上，除非预填充容量不足。请求应当立即被预填充，然后发送到生成服务器，再立即插入生成缓冲区。如果预期会有大量并发请求涌入，我们可以独立于生成服务器数量来扩展预填充服务器数量，让用户不至于在预填充队列里滞留太久。

2. **专门化：**预填充和生成的延迟最优参数分片策略/硬件拓扑往往大不相同（例如更多模型并行对生成有用，对预填充却没用）。强迫两种操作使用相同分片会损害两者的性能，而保留两套权重又占用内存。此外，把预填充挪到它自己的服务器上后，除了当前正在处理的那份，它不需要持有任何 KV 缓存。这意味着我们有更多空闲内存可用于历史缓存（见下一节）或优化预填充延迟。

一个缺点是 KV 缓存现在需要跨网络搬运。这通常可以接受，但再次提供了缩小 KV 缓存大小的动机。

<p markdown="1" class="takeaway">**要点：**对延迟敏感、高吞吐量的服务，我们通常必须把预填充和生成分到不同的服务器上：预填充以批大小 1 运行，生成把许多并发请求批在一起。</p>

### 连续批处理 {#continuous-batching}

上面的问题 (2) 催生了**连续批处理（continuous batching）**的概念。我们优化并编译：

* 一个预填充函数，处理可变的上下文长度，并把结果插入一个具有某个最大批大小和上下文长度/页数的 KV 缓冲区。
* 一个生成函数，接收 KV 缓存，为当前所有活跃请求执行生成步。

然后我们用一个编排器把这些函数组合起来：它把到来的请求排队，根据可用的生成槽位调用预填充和生成，处理历史缓存（见下一节），并把 token 流式输出。

![](assets/img/continuous-batching.gif)

### 前缀缓存 {#prefix-caching}

由于预填充昂贵且计算受限（留给我们的余量更小），降低其成本的最好办法之一就是少做预填充。因为 LLM 是自回归的，查询 ["I", "like", "dogs"] 和 ["I", "like", "cats"] 产生的 KV 缓存在前两个 token 上完全相同。这意味着，原则上如果我们先计算 "I like dogs" 的缓存、再计算 "I like cats" 的缓存，只需要做 1 / 3 的计算。通过复用缓存，我们可以省下大部分工作。这在几种特定场景下尤其强大：

1. **聊天机器人**：大多数聊天对话是严格自我追加的一来一回。这意味着只要能保存每轮对话的 KV 缓存，除了最新的 token，其余计算都可以跳过。
2. **少样本提示**：如果有任何形式的少样本提示，都可以免费保存和复用。系统指令通常也是这种形式。

这件事难做的唯一原因是内存约束。如我们所见，KV 缓存很大（往往数 GB），而要让缓存有用，我们需要把它们保留到后续查询到来。通常，预填充服务器上任何未用的 HBM 都可以用作本地缓存系统。此外，加速器的 CPU 主机上通常有大量内存（例如一台 8xTPUv5e 服务器有 128GiB HBM，但有约 450GiB 主机 DRAM）。这种内存比 HBM 慢得多——通常慢到不足以做生成步——但对缓存读取来说足够快。实践中：

* 由于 KV 缓存局部于处理初始请求的那组 TPU，我们需要某种亲和性路由，确保后续查询到达同一副本。这可能带来负载均衡问题。
* 更小的 KV 缓存（再次）有帮助——它让我们能在同样空间里保存更多 KV 缓存，并缩短读取时间。
* KV 缓存及其查找可以很自然地存放在树或字典树（trie）中。淘汰可以按 LRU 进行。

![](assets/img/prefix-caching-trie.png)

*图：以 LRU 字典树实现的 KV 前缀缓存。通过共享前缀，我们可以避免重复占用 KV 内存。来源：<a href="https://research.character.ai/optimizing-inference/?ref=blog.character.ai">Character.ai 博客</a>。*

### 来看一个实现：JetStream {#lets-look-at-an-implementation-jetstream}

Google 开源了一个实现这套逻辑的库，叫 [JetStream](https://github.com/google/JetStream)。服务器有一组"预填充引擎"和"生成引擎"，通常位于不同的 TPU 切片上，由单个控制器编排。预填充发生在"[预填充线程](https://github.com/AI-Hypercomputer/JetStream/blob/c0f83127c16d7861cacc560303a28404c6cbb24c/jetstream/core/orchestrator.py#L499)"中，生成发生在"[生成线程](https://github.com/AI-Hypercomputer/JetStream/blob/c0f83127c16d7861cacc560303a28404c6cbb24c/jetstream/core/orchestrator.py#L629)"中。我们还有一个"[传输线程](https://github.com/AI-Hypercomputer/JetStream/blob/c0f83127c16d7861cacc560303a28404c6cbb24c/jetstream/core/orchestrator.py#L592)"，负责编排把 KV 缓存从预填充切片复制到生成切片。

Engine 接口（实现见[这里](https://github.com/google/JetStream/blob/445f1aa8e857d0a09d72618e365daf80723bdf4c/jetstream/engine/engine_api.py#L138)）是任何 LLM 都必须提供的通用接口。关键方法是：

* **prefill：**接收一组输入 token，生成 KV 缓存。
* **insert：**接收一份 KV 缓存，把它插入生成正在使用的那批 KV 缓存中。
* **generate：**接收一组批式 KV 缓存，为每个批条目生成一个 token，并把单个 token 的 KV 缓存追加到每个 token 的解码状态中。

我们还提供了 JetStream 的 PyTorch 版本，见[这里](https://github.com/google/jetstream-pytorch)。

## 习题 {#worked-problems}

本节我要基于 LLaMA-2 13B 虚构一个新模型。细节如下：

| 超参数             | 值     |
| :----------------- | :----- |
| L (num_layers)     | 64     |
| D (d_model)        | 4,096  |
| F (ffw_dimension)  | 16,384 |
| N (num_heads)      | 32     |
| K (num_kv_heads)   | 8      |
| H (qkv_dim)        | 256    |
| V (num_embeddings) | 32,128 |

**问题 1：**上面的模型有多少参数？int8 下它每 token 的 KV 缓存有多大？*可以假设输入和输出投影矩阵共享。*

<details class="answer-box" markdown="1">
<summary>点击这里查看答案。</summary>

**参数量：**

* MLP 参数量：$L * D * F * 3$
* 注意力参数量：$L * 2 * D * H * (N + K)$
* 词表参数：$D * V$（因为这些矩阵共享）

因此总参数量为 $L * D * (3F + 2H * (N + K)) + D * V$。代入上面的数字，得到 `64 * 4096 * (3*16384 + 2 * 256 * (32 + 8)) + 4096 * 32128 = 18.4e9`。所以这个模型约有 184 亿参数。

int8 下每 token 的 KV 缓存为 $2 * L * K * H$，即每 token `2 * 64 * 8 * 256 = 262kB`。

</details>

**问题 2：**假设我们想在 TPUv5e 4x4 切片上服务这个模型，并且能把 KV 缓存完全分片到该拓扑上。假设一切用 int8，且要支持 128k 长度的序列，我们能容纳的最大批大小是多少？如果把 KV 头数降到 1 呢？

<details class="answer-box" markdown="1">
<summary>点击这里查看答案。</summary>

int8 下每 token 的 KV 缓存大小为 $2 \cdot L \cdot K \cdot H$，即 `2 * 64 * 8 * 256 = 262kB`。对 128k 序列，这意味着每个批条目 `262e3 * 128e3 = 33.5GB`。由于每块 TPU 有 16GB HBM，算上参数，我们能容纳的最大批大小是 `(16 * 16e9 - 18.4e9) / 33.5e9 = 7`。若 $K=1$，则是这个数的 8 倍，约 56。

</details>

**问题 3：**假设参数在 TPU v5e 4x4 切片上完全分片，把所有参数从 HBM 加载进 MXU 需要多久？假设 int8 参数。*这是每步延迟的一个很好的下界。*

<details class="answer-box" markdown="1">
<summary>点击这里查看答案。</summary>

我们总共有 18.4B 参数，int8 下即 18.4e9 字节。每块芯片有 8.2e11 的 HBM 带宽，所以假设能完全用满 HBM 带宽，大约需要 `18e9 / (8.2e11 * 16) = 1.4ms`。

</details>

**问题 4：**假设我们想在 TPUv5e 4x4 切片上，用 int8 FLOPs 和 int8 参数/激活来服务这个模型。预填充和解码分别该如何分片？*提示：也许先回答这些问题：*

1. 4x4 上的 ICI 是什么样的？
2. 张量并行的 Roofline 界是什么？
3. 我们该如何分片 KV 缓存？

对这种分片，生成的每步延迟大约是多少？

**问题 5：**假设上面的模型其实是一个 MoE。MoE 模型实际上就是一个带 E 份 FFW 块副本的稠密模型。每个 token 穿过其中 k 个 FFW 块，这 `k` 个结果被平均以产生输出。让我们在上面的设定下使用 `E=16`、`k=2`。

1. 它的总参数量和激活参数量各是多少？*激活指被任意给定 token 使用的参数。*
2. 在 TPU v5e 上需要多大的批大小才能成为 FLOPs 受限？
3. 它每 token 的 KV 缓存有多大？
4. 一次含 T 个 token 的前向传播涉及多少 FLOPs？

<details class="answer-box" markdown="1">
<summary>点击这里查看答案。</summary>

(1) 作为 MoE，每个 MLP 块现在有 $3 * E * D * F$ 个参数，是稠密版本的 $E$ 倍。因此总参数量为 $L * D * (3EF + 2H * (N + K)) + D * V$，即 `64 * 4096 * (3*16*16384 + 2 * 256 * (32 + 8)) + 4096 * 32128 = 212e9`，约增加 12 倍。激活参数方面，被激活的是 $k$ 份而不是 $E$ 份，总计 `64 * 4096 * (3*2*16384 + 2 * 256 * (32 + 8)) + 4096 * 32128 = 31.2e9`，相比稠密版本增加不到 2 倍。

(2) 因为参数多了 $E$ 倍而 FLOPs 只多了 $k$ 倍，我们的 HBM Roofline 提高了 $E/k$ 倍。这意味着在 TPU v5e 上我们需要约 `240 * (16 / 2) = 1920` 个 token。

(3) KV 缓存大小保持不变，因为 MoE 特性不改变注意力机制的任何东西。

(4) 这仍然是 $2 \cdot \text{activated params} \cdot T$，即 $2 * \text{31.2e9} * T$。

</details>

**问题 6：**对 MoE，我们可以做"专家分片"，把专家拆分到网格的一个轴上。用我们的标准记号，第一个 FFW 权重形状为 `[E, D, F]`，我们把它分片为 [E<sub>Z</sub>, D<sub>X</sub>, F<sub>Y</sub>]，其中 `X` 只在训练时用作 FSDP 维度。假设我们想在 TPU v5e 上做推理：

1. 在 Y=8、Z=16 的 TPU v5e 8x16 切片上，上面模型的 HBM 权重加载时间是多少？每块 TPU 有多少空闲 HBM？
2. 能装下这个模型的最小切片是什么？

**问题 7 [2D 模型分片]：**这里我们来推导 [ESTI 论文](https://arxiv.org/pdf/2211.05102)所称的 2D 权重驻留（weight-stationary）分片的数学。我们在附录 B 中简要描述了它，但请先尝试做这道题，看看你能否自己推出这些数学。2D 权重驻留分片的基本思想是沿 $D$ 和 $F$ 两个轴分片权重，使每一块大致为方形。这降低了通信负载，让我们能扩展得稍远一些。

下面是 2D 权重驻留的算法：

<div markdown="1" class="algorithm">

1.  In[B, D<sub>X</sub>] = **AllGather**<sub>YZ</sub>(In[B, D<sub>XYZ</sub>])
2.  Tmp[B, F<sub>YZ</sub>] {U<sub>X</sub>} = In[B, D<sub>X</sub>] \*<sub>D</sub> W<sub>in</sub>[D<sub>X</sub>, F<sub>YZ</sub>]
3.  Tmp[B, F<sub>YZ</sub>] = **AllReduce**<sub>X</sub>(Tmp[B, F<sub>YZ</sub>] {U<sub>X</sub>})
4.  Out[B, D<sub>X</sub>] {U<sub>YZ</sub>} = Tmp[B, F<sub>YZ</sub>] \*<sub>F</sub> W<sub>out</sub>[F<sub>YZ</sub>, D<sub>X</sub>]
5.  Out[B, D<sub>XYZ</sub>] = **ReduceScatter**<sub>YZ</sub>(Out[B, D<sub>X</sub>] {U<sub>YZ</sub>})
</div>

你的目标是推导出该算法的 $T_\text{math}$ 和 $T_\text{comms}$，并找出它何时会优于传统的 1D 模型分片？

<details class="answer-box" markdown="1">
<summary>点击这里查看答案！</summary>

我们来推导 $T_\text{math}$ 和 $T_\text{comms}$。所有 FLOPs 都完全分片，所以和之前一样 $T_\text{math} = 4BDF / (N \cdot C)$，但通信现在是

$$\begin{align*}
T_\text{2D comms} = \frac{2BD}{2X \cdot W_\text{ici}} + \frac{4BF}{YZ \cdot W_\text{ici}} + \frac{2BD}{2X \cdot W_\text{ici}} = \frac{2BD}{X \cdot W_\text{ici}} + \frac{4BF}{YZ \cdot W_\text{ici}}
\end{align*}$$

注意 AllReduce 的开销是两倍，并且我们按每个操作所跨的轴数来缩放通信。假设我们可以自由选择拓扑，并假设 $F=4D$（如 LLaMA-2），我们断言（通过一些基本微积分）$X$、$Y$、$Z$ 的最优取值为 $X = \sqrt{N / 8}$、$YZ = \sqrt{8N}$，于是总通信为

$$T_\text{2D comms} = \frac{2B}{W_\text{ici}} \left(\frac{D}{X} + \frac{8D}{YZ}\right) = \frac{\sqrt{128} BD}{\sqrt{N} \cdot W_\text{ici}} \approx \frac{11.3 BD}{\sqrt{N} \cdot W_\text{ici}}$$

首先，照抄上文，普通 1D 模型并行的通信为 $T_\text{model parallel comms} = 4BD / (3 \cdot W_\text{ici})$，那么新通信何时更小？我们有

$$\begin{align*}
T_\text{model parallel comms} > T_\text{2D comms} \iff \frac{4BD}{3 \cdot W_\text{ici}} > \frac{\sqrt{128} BD}{\sqrt{N} \cdot W_\text{ici}} \\
\iff N > 128 \cdot \left(\frac{3}{4}\right)^2 = 72
\end{align*}$$

对一般的 $F$，我们断言该条件为

$$N > 32 \cdot \left(\frac{F}{D}\right) \cdot \left(\frac{3}{4}\right)^2$$

这告诉我们，如果芯片超过 72 块，用这个新方案更划算。这个结果有点奇怪，因为历史上我们发现在约 20 路张量并行时就会 ICI 受限。但在这里，即使我们通信受限，总通信仍随总芯片数继续下降！这告诉我们，可以继续增加芯片、增大批大小、做更多参数扩展，同时看到延迟下降。

</details>

<h3 markdown="1" class="next-section">第 7 部分到此结束！第 8 部分将看看我们如何在 TPU 上服务 LLaMA 3，点击[这里](applied-inference-zh.html)。</h3>

## 附录 {#appendix}

### 附录 A：批大小 > 240 这条规则有多真实？ {#appendix-a-how-real-is-the-batch-size-240-rule}

我们上面给出的简单规则——批大小必须大于 240 个 token 才能计算受限——大致成立，但忽略了 TPU 的一种能力：在其他运算没有用满全部可用 HBM 时（比如做设备间通信时）预取权重。

下面是一个小 Transformer 的层耗时（微秒）实测图，其 d<sub>model</sub> 为 8192、d<sub>ff</sub> 为 32768，每层只有 2 个矩阵乘法。数据来自[这个 Colab 笔记本](https://colab.sandbox.google.com/drive/1_6krERgtolH7hbUIo7ewAMLlbA4fqEF8?usp=sharing)。你会看到步时在批大小约 240 之前增长非常缓慢，之后线性增长。

![](assets/img/batch-scaling-latency.png)

下面是以 tokens / us 计的实际吞吐量。它把论点说得相当清楚。由于我们的层有 `2 * 8192 * 32768 = 537M` 个参数（图标题中向上取整为 600M），这里做 4 路分片，我们预期最小延迟约为 327us。

![](assets/img/batch-scaling-throughput.png)

所以至少在这个模型上，我们确实看到吞吐量一直增长到每个数据并行分片约 BS240。

### 附录 B：2D 权重驻留分片 {#appendix-b-2d-weight-stationary-sharding}

随着拓扑增长，如果我们能用上更高维的网格（比如 TPU 的），就可以通过引入第二个分片轴，用"**2D 权重分片"**进一步改进。我们称之为"**2D 权重驻留（2D Weight Stationary）**"，[Efficiently Scaling Transformer Inference 论文](https://arxiv.org/abs/2211.05102)中有更详细的描述。

因为在 Megatron 中我们只分片隐藏的 $$F$$ 维度，当 1D 分片的芯片数变大时，它可能显著小于 $$E$$（即 $$d_\text{model}$$ 维度）。这意味着在较大批大小下，在 MLP 第一层之后沿隐藏维度执行一部分集合通信可能更划算。

![](assets/img/2d-weight-stationary.png)

此图展示：

1. 1D 权重驻留分片，即纯 Megatron 分片：AllGather 之后激活完全复制，权重沿隐藏 F 维度完全分片。
2. 2D 权重驻留分片：权重同时沿隐藏 F 维度和归约 E 维度分片，激活沿 E 维度分片。我们在第一层之前沿 (yz) 轴做 AllGather，然后沿 (x) 轴做 ReduceScatter。

对注意力层，芯片数较少时 Megatron 风格分片也相对简单。然而 Megatron 是沿 $$n_\text{heads}$$ 维度进行的，这限制了可能的分片程度。把 2D 分片改造用于注意力（不分片隐藏维度，而是分片 $$n_\text{heads}$$ 维度），我们就获得了进一步扩展的能力。

### 附录 C：延迟受限的通信 {#appendix-c-latency-bound-communications}

回顾一下，在[第 3 节](sharding-zh.html)中我们推导了：在链路全双工带宽为 WICI、延迟为 Tmin 的 1D 环上，跨 X 块芯片把数据 AllGather 成每块 TPU 上大小为 B 的张量所需的时间。

$$T_{total} = \max\left(\frac{T_{min} \cdot |X|}{2}, \frac{B}{W_{ICI}}\right)$$

对大 B，实际耗时基本保持不变，因为向系统添加更多芯片时，执行该操作所需的数据搬运量和可用总带宽同时被放大。

![](assets/img/all-gather.gif)

由于延迟优化推理中搬运的数据量相对较小，激活上的集合通信常常受延迟项限制（尤其批大小小时）。通过数一数完成前需要经过多少跳，就能很容易地可视化这个延迟。

在 TPU 上，如果通信中与张量大小相关的部分每跳小于 1 微秒（一跳指两个相邻设备之间的通信），我们就可能被实际发起集合通信的固定开销卡住。在 `4.5e10` 的单向 ICI 带宽下，ICI 通信成为延迟受限的条件是：$$(\text{bytes} / n_\text{shards}) / 4.5e10 < 1e-6$$。对 8 路 Megatron 分片，这对应 `buffer_size < 360kB`。**这在推理中其实并不算小：**int8 下 `BS=16`、`D=8192` 时，激活占 `16*8192=131kB`，所以我们已经延迟受限了。

<p markdown="1" class="takeaway">**要点：**当 $$\text{total bytes} / n_\text{shards} < W_{ICI} \times 1e-6$$（使用单向带宽）时，我们的通信成为延迟受限。例如沿 $$Y$$ 做模型并行时，int8 下当 $$Y > BD / 45,000$$ 时我们就会受限。</p>

这里可以与计算 Roofline 做一个类比——我们都在承担某些小操作的固定成本（通信的延迟、矩阵乘法的内存带宽）。

### 附录 D：投机采样 {#appendix-d-speculative-sampling}

当我们*真正*在乎端到端延迟时，还有一个额外的技巧可用，叫投机采样（speculative sampling）<sup class="cite-ref"><a href="#ref-3">[3]</a></sup><sup class="cite-ref"><a href="#ref-4">[4]</a></sup>。回顾一下，我们通常从一个大 Transformer 中逐个生成 token：

![](assets/img/spec-sampling1.png)

使用投机采样时，我们用一个小而便宜的模型生成 token，然后用大模型检查结果。用*贪心解码*最容易理解：

![](assets/img/spec-sampling2.png)

1. 我们从某个更小、更便宜的模型中贪心采样。理想情况下使用一个被训练来匹配大模型的模型（例如通过蒸馏），但也可以简单到只用 n-gram 或对一小段文本语料做 token 匹配。
2. 生成 K 个 token 后，我们用大模型为迄今生成的所有 token 计算下一 token 的 logits。
3. 由于是贪心解码，我们只需检查小模型生成的 token 是否是所有可能 token 中概率最高的。如果某个 token 错了，我们取最长的正确前缀，把第一个错误 token 替换为正确 token，然后回到 (1)。如果所有 token 都正确，我们可以用最后一个正确的 logit 额外采样一个 token，再回到 (1)。

**为什么这能赢下延迟？**这个方案仍然要求每个 token 付出相当于大模型一次前向传播的 FLOPs，但由于我们可以把一堆 token 批在一起，所有这些 FLOPs 可以在一次前向传播中完成，并利用我们*并非*计算受限这一事实，免费为更多 token 打分。

平均而言，每个被接受的 token 在 FLOPs 上变得更贵（因为有些会被拒绝，而且我们还得调用草稿模型），但我们从硬件中榨出了更多 FLOPs，小模型又便宜，所以总体是赢的。我们还让多个步骤共享 KV 缓存加载，所以**投机解码对长上下文也可以是吞吐量的胜利。**由于一切都经过大模型检查，我们完全不改变采样分布（尽管非贪心时具体轨迹会不同）。

传统上，投机解码依赖存在一个与目标模型采样分布相近的更小模型，例如为 LLaMA-2 70B 配 LLaMA-2 2B，而这种模型往往不存在。即使存在，如果接受率低，较小的起草者仍可能太贵。取而代之，把起草者嵌入主模型内部会有帮助，例如在基础模型某个较后的层上加一个专门的起草头<sup class="cite-ref"><a href="#ref-5">[5]</a></sup><sup class="cite-ref"><a href="#ref-6">[6]</a></sup><sup class="cite-ref"><a href="#ref-7">[7]</a></sup>。由于这个头与主模型共享大部分参数，它运行更快，也更贴近采样分布。

对普通自回归采样，每个请求的 tokens/s 就是步时的倒数。我们仍然受制于本文算术强度一节给出的理论最小步时（事实上，投机采样的步时通常比普通自回归采样慢不少，但由于平均每步能产出多于 1 个 token，我们可以获得好得多的 tokens/s）。

![](assets/img/spec-sampling3.png)

*图：此图展示了 Chinchilla（DeepMind 的 70B 模型）配 4B 参数起草者（小模型）时的每步延迟和投机成功率。对 XSum（自然语言数据集），理想的投机量约为提前 3-4 个 token；而 HumanEval（代码数据集）更可预测，更激进的投机也能获益。*

**非贪心解码怎么办？**这更复杂一些，但本质上归结为一个受 Metropolis-Hastings 启发的算法：我们从 logits 得到 $$P_{\text{draft model}}(\text{chosen token})$$ 和 $$P_{\text{target model}}(\text{chosen token})$$，如果这两个概率之比小于某个阈值，就按概率拒绝所选 token。

这[两](https://arxiv.org/abs/2211.17192)[篇](https://arxiv.org/abs/2302.01318)论文并发地推导了该方法，并给出了它在实践中如何运作的好例子。

<p markdown="1" class="takeaway">**要点：**投机采样是以吞吐量换取更好逐 token 延迟的又一个强大杠杆。不过，在批大小受限的场景（例如硬件规模小或 KV 缓存大），它会变成双赢。</p>


[^1]: 历史上，你可以在完全不碰推理的情况下做相当多的 Transformer 研究——基于打分的多选基准测试无需像样的 KV 缓存或生成循环实现就能高效运行。这意味着尤其在研究代码库中，推理代码路径上往往有很多唾手可得的优化机会。

[^2]: 通读本节你会注意到，推理比训练苛刻得多。我们通常拥有的 FLOPs 少得多、批处理的机会更少，对延迟的敏感度高得多。KV 缓存也让推理复杂得多。

[^3]: 这里我们做了不少简化，忽略了应用 softmax、掩码等的非矩阵乘法 FLOPs。它们应当与计算或 HBM 读取重叠，但在某些 TPU 世代上做到这一点并不简单。虽然这些细节不改变主要结论——KV 缓存通常是内存受限的——但它们值得关注。

[^4]: 尤其要感谢 Flash Attention，它避免了把注意力矩阵实体化

[^5]: 训练后不小心把它留着没关，是一种常见且容易导致数量级性能回退的方式

[^6]: 我们的意思是，以更小的批大小启动多台带有模型副本的服务器。模型层面的数据并行严格更差。

[^7]: 意思是 FLOPs 时间没有卡住我们，所以我们需要担心的是 ICI 时间超过参数加载时间。

## 参考文献 {#references}

<ol class="references">
<li id="ref-1">Reiner Pope et al. <i>Efficiently scaling Transformer inference</i>. 2022.</li>
<li id="ref-2">Woosuk Kwon et al. <i>Efficient memory management for large language model serving with PagedAttention</i>. 2023.</li>
<li id="ref-3">Yaniv Leviathan, Matan Kalman, Yossi Matias. <i>Fast inference from Transformers via speculative decoding</i>. 2022.</li>
<li id="ref-4">Charlie Chen et al. <i>Accelerating large language model decoding with speculative sampling</i>. 2023.</li>
<li id="ref-5">Yuhui Li et al. <i>EAGLE: Speculative Sampling Requires Rethinking Feature Uncertainty</i>. 2024.</li>
<li id="ref-6">Tianle Cai et al. <i>Medusa: Simple LLM Inference Acceleration Framework with Multiple Decoding Heads</i>. 2024.</li>
<li id="ref-7">DeepSeek-AI et al. <i>DeepSeek-V3 Technical Report</i>. 2024.</li>
</ol>
