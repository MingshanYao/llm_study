## 时间都去哪儿了？ {#where-does-the-time-go}

让我们从一个极其简单的问题开始：*为什么一个算法耗时 50ms，而不是 50s 或 5ms*？模型内部究竟发生了什么占用了大量时间，我们又该预期它耗时多久？

**计算：**深度学习模型实际上就是一堆矩阵乘法，每次矩阵乘法由浮点乘法和加法"操作"（FLOPs）组成。加速器的速度决定了这些计算需要多长时间：

$$\begin{equation}
T_\text{math} = \frac{\text{Computation FLOPs}}{\text{Accelerator FLOPs/s}}
\end{equation}$$

举例来说，NVIDIA H100 大约能执行 9.89e14 bfloat16[^1] FLOPs/s，而 TPU v6e 能执行 9.18e14 FLOPs/s。[^2] 这意味着在 H100 上完成 1e12 FLOPs（大约）需要 `1e12 / 9.89e14 = 1.01ms`，而在 TPU v6e 上需要 `1e12 / 9.18e14 = 1.09ms`。[^3]

**芯片内部的通信：***在加速器内部*，张量需要在加速器内存（HBM）与计算核心之间传输。你会看到这条链路的带宽被称为"HBM 带宽"。[^4] 在 H100 上，[这大约是 3.35TB/s](https://www.nvidia.com/en-us/data-center/h100/)；在 TPU v6e 上，[这大约是 1.6TB/s](https://cloud.google.com/tpu/docs/v6e)。

**芯片之间的通信：**当我们把模型分布到*多个*加速器上时，张量经常需要在它们之间传输。我们的硬件上通常有几种可选链路（ICI、DCN 和 PCIe），各自的带宽不同。

无论通信发生在芯片内部还是芯片之间，我们都以字节/秒来度量，并用下式估算总通信时间：

$$\begin{equation}
T_\text{comms} = \frac{\text{Communication Bytes}}{\text{Network/Memory Bandwidth Bytes/s}}
\end{equation}$$

通常（但并非总是如此），单个芯片内的计算可以与芯片内部及芯片之间的通信重叠。这意味着**我们可以用计算时间与通信时间中的最大值作为训练和推理时间的下界**，也可以**用二者之和作为上界**。实践中我们针对最大值进行优化，因为代数更简单，而且通过重叠通信与计算，我们通常能接近这个界。如果我们以最大值为优化目标，那么下界与上界至多相差 2 倍，因为 $T_\text{math} + T_\text{comms} \leq 2 * \max(T_\text{math}, T_\text{comms})$。在此基础上，我们还可以通过建模"重叠区域"和开销来进一步提高精度，这些可以借助对你具体模型和目标系统的性能剖析（profiling）来获得。

$$\begin{equation}
T_\text{lower}=\max(T_\text{math}, T_\text{comms})
\end{equation}$$

$$\begin{equation}
T_\text{upper} = T_\text{math} + T_\text{comms}
\end{equation}$$

假设我们能完美重叠通信与计算，那么当 $T_\text{math} > T_\text{comms}$ 时，硬件得到充分利用。我们称之为"计算受限"（compute-bound）。当 $T_\text{comms} > T_\text{math}$ 时，我们往往处于"通信受限"（communication-bound）状态[^5]，加速器至少有一部分 FLOPs/s 被浪费在等待数据传递上。判断一个操作是计算受限还是通信受限的方法之一，是看它的"**算术强度**"（arithmetic intensity）或"**操作强度**"（operational intensity）。

**定义：**一个算法的算术强度等于它执行的总 FLOPs 与它需要通信的字节数之比——无论通信发生在芯片内部还是芯片之间。

$$\begin{equation}
\text{Arithmetic Intensity} = \frac{\text{Computation FLOPs}}{\text{Communication Bytes}}
\end{equation}$$

算术强度衡量的是给定操作的"每字节 FLOPs 数"。一阶近似下，当算术强度高时，$T_\text{math}$ 相对 $T_\text{comms}$ 更大，我们通常能用上大部分可用 FLOPs。反之，我们会花更多时间在通信上并浪费 FLOPs。这个交叉发生的位置就是硬件的"峰值算术强度"，即加速器峰值 FLOPs/s 与加速器带宽之比。

$$\begin{align*}
T_\text{math} > T_\text{comms} \Leftrightarrow \frac{\text{Computation FLOPs}} {\text{Accelerator FLOPs/s}} > \frac{\text{Communication Bytes}}{\text{Bandwidth Bytes/s}} & \\[0.5em]
\Leftrightarrow \frac{\text{Computation FLOPs}}{\text{Communication Bytes}} > \frac{\text{Accelerator FLOPs/s}}{\text{Bandwidth Bytes/s}} & \\[0.5em]
\Leftrightarrow \text{Intensity}(\text{Computation}) > \text{Intensity}(\text{Accelerator}) & \\
\end{align*}$$

$\text{Intensity}(\text{Accelerator})$ 这个量就是加速器达到其峰值 FLOPs/s 所需的算术强度。**对 TPU v5e 的 MXU 而言，这大约是 240 FLOPs/字节**，因为 TPU 可以执行 `1.97e14` FLOPs/s，并从 HBM 加载 `8.2e11` 字节/秒。[^6] 这意味着如果一个算法的算术强度低于 240 FLOPs/字节，它就会受限于字节加载，从而无法充分利用硬件。[^7] 让我们看一个这样的例子：

**<span style="color:#7ab5ff">示例（点积）</span>：**要以 bfloat16 精度计算两个向量的点积 `x • y: bf16[N], bf16[N] → bf16[1]`，我们需要从内存加载 $x$ 和 $y$（各占 $2 * N = 2N$ 字节），执行 $N$ 次乘法和 $N-1$ 次加法，再把 $2$ 字节写回 HBM
$$\begin{equation}
\text{Intensity}(\text{dot product}) = \frac{\text{Total FLOPs}}{\text{Total Bytes}} = \frac{N + N - 1}{2N + 2N + 2} = \frac{2N - 1}{4N + 2} \rightarrow \frac{1}{2}
\end{equation}$$

（当 $N\rightarrow\infty$ 时）。因此点积的算术强度为 $\frac{1}{2}$，换句话说，每加载 1 字节，点积只执行 0.5 次浮点运算。这意味着我们的算术强度低于硬件的算术强度，因此我们将处于通信受限状态。[^8]

### 可视化 Roofline {#visualizing-rooflines}

我们可以用 **Roofline 图**来可视化内存与计算之间的权衡：它以算法的算术强度为 x 轴，以该算法在硬件上可达到的峰值 FLOPs/s（吞吐量）为 y 轴。下面是一个双对数坐标图的例子：

![](assets/img/roofline-improved.png)

*图：一个 Roofline 图示例，展示了两个算术强度不同的算法（Algo 1 和 Algo 2），以及它们在不同带宽（BW1 和 BW2）下对应的理论峰值吞吐量。在红色区域，算法在两种带宽下都是带宽受限的，浪费了硬件峰值 FLOPs/s 的一部分。黄色区域仅在较低带宽（BW1）下是带宽受限的。绿色区域在所有带宽下都是计算受限的：此时我们用的是加速器的峰值 FLOPs/s，提高带宽或改善算术强度都不会带来收益。*

上图中，随着强度增加（从左向右移动），我们起初会看到算法性能（以 FLOPs/s 计）线性上升，直到触及硬件的临界算术强度——对 TPU v5e 而言是 240。任何强度更低的算法都将是带宽（BW）受限的，受制于峰值内存带宽（红色区域）。任何位于右侧的算法都能充分利用我们的 FLOPs（绿色区域）。这里 Algo 1 是通信受限的，只用到了硬件总 FLOPs/s 的一小部分；Algo 2 则是计算受限的。一般来说，我们可以通过提高算法的算术强度，或提高可用内存带宽（从 BW1 移到 BW2），来改善算法性能。

### 矩阵乘法 {#matrix-multiplication}

来看看我们很快就会爱不释手的算法：矩阵乘法（matmul）。给定两个矩阵 $X$ 和 $Y$，我们可以写出 $X * Y \rightarrow Z$，其中 $X$ 的形状为 $\text{bf16}[B, D]$，$Y$ 的形状为 $\text{bf16}[D, F]$，$Z$ 的形状为 $\text{bf16}[B, F]$。要完成这次矩阵乘法，我们需要加载 $2DF + 2BD$ 字节，执行 $2BDF$ FLOPs，并写回 $2BF$ 字节。[^9] [^10] 因此：

$$\begin{equation}
\text{Intensity}(\text{matmul}) = \frac{2BDF}{2BD + 2DF + 2BF} = \frac{BDF}{BD + DF + BF}
\end{equation}$$

如果假设"批大小" $B$ 相对 $D$ 和 $F$ 很小，就能得到一个漂亮的简化。于是有

$$\begin{equation}
\frac{BDF}{BD + DF + BF} \approx \frac{BDF}{DF} = B
\end{equation}$$

$$\begin{equation}
\text{Intensity}(\text{matmul}) > \text{Intensity}(\text{TPU}) \implies B > \frac{1.97e14}{8.20e11} = 240
\end{equation}$$

对 Transformer 的矩阵乘法来说，这是个合理的假设，因为我们通常有本地（每副本）的 token（词元）批大小 $B < 1024$（*注意，不是序列数*），而 $D$ 和 $F > 8000$。因此，当每副本[^11]批大小超过 240 个 token 时，我们一般就进入计算受限状态——一条非常简单的规则！

<p markdown="1" class="takeaway">**要点：**要让 bfloat16 矩阵乘法在大多数 TPU 上处于计算受限状态，批大小需要大于 240（token）。[^12]</p>

这条规则有一些值得注意的例外，我们会在下面的习题中探讨，尤其是与量化相关的情形（例如，我们把激活量化了，却仍以全精度执行 FLOPs），但它仍是一条值得记住的好规则。对 GPU 而言，这个数字略高（接近 300），但结论大体相同。当我们[把大矩阵乘法分解为小矩阵乘法](https://docs.jax.dev/en/latest/pallas/tpu/matmul.html#your-first-matrix-multiplication-kernel)时，分块（tile）大小也会产生影响。[^13] 我们将在[下一节](tpus-zh.html)讨论更底层的 GPU 与 TPU 细节。

### 网络通信 Roofline {#network-communication-rooflines}

到目前为止我们讨论的所有 Roofline 都是内存带宽 Roofline，_全部发生在单个芯片内部_。但不应把这当成定例。事实上，本书中我们关心的大多数 Roofline 都涉及芯片之间的通信：通常是那些矩阵跨多个 TPU 分片的矩阵乘法。

举一个略显人为的例子：假设我们想乘两个大矩阵 $X\sim \text{bf16}[B, D]$ 和 $Y \sim \text{bf16}[D, F]$，它们沿 $D$ 维度被均匀拆分到 2 个 TPU/GPU 上。要完成这次乘法（正如我们将在[第 3 节](sharding-zh.html)看到的），我们可以在每个 TPU 上乘各自的一半矩阵（TPU 0 上执行 `Z0 = X[:, :D // 2] @ Y[:D // 2, :]`，TPU 1 上执行 `Z1 = X[:, D // 2:] @ Y[D // 2:, :]`），然后把得到的"部分和"复制到另一个 TPU 上相加。假设每个方向可以复制 `4.5e10` 字节/秒，每个芯片可以执行 `1.97e14` FLOPs/s。那么 $T_\text{math}$ 和 $T_\text{comms}$ 各是多少？

$T_\text{math}$ 显然是之前的一半，因为每个 TPU 只做一半的工作，即[^14]

$$T_\text{math} = \frac{2BDF}{2 \cdot \text{Accelerator FLOPs/s}} = \frac{BDF}{1.97e14}$$

那 $T_\text{comms}$ 呢？它现在指的是芯片之间的通信时间！这就是发送的总字节数除以网络带宽，即

$$T_\text{comms} = \frac{2BF}{\text{Network Bandwidth}} = \frac{2BF}{4.5e10}$$

因此，当 $$\text{Intensity}(\text{matmul (2-chips)}) > \text{Intensity}(\text{TPU w.r.t. inter-chip network})$$ 时，我们就进入计算受限状态（现在是相对于芯片间网络而言）；等价地，当 $\frac{BDF}{2BF} = \frac{D}{2} > \frac{1.97e14}{4.5e10} = 4377$ 即 $D > 8755$ 时。注意，与之前不同，现在的临界阈值取决于 $D$ 而不是 $B$！试着想想为什么。这只是其中一个例子，但我们要强调：这类 Roofline 对于判断何时可以把一个操作并行到多个 TPU 上至关重要。

## 几道练习题 {#a-few-problems-to-work}

**问题 1 [int8 矩阵乘法]：**假设我们想以 int8 精度（每参数 1 字节）而非 bfloat16（每参数 2 字节）执行矩阵乘法 $X[B, D] \cdot_D Y[D, F] \rightarrow Z[B, F]$[^15]，因为 TPU/GPU 在更低精度下做矩阵乘法更快。

1. 需要从内存加载多少字节？需要写回内存多少字节？
2. 总共执行多少次 OPs？
3. 算术强度是多少？
4. 对 $T_\text{math}$ 和 $T_\text{comms}$ 的 Roofline 估计是多少？整个操作运行时间的合理上界和下界是什么？

假设我们的 HBM 带宽为 `8.2e11` 字节/秒，int8 峰值 OPs/s 为 `3.94e14`（约为 bfloat16 的 2 倍）。

<details class="answer-box" markdown="1">
<summary>点击此处查看答案。</summary>

1. 由于参数以 int8 存储，每参数占 1 字节，因此从 HBM 加载 $$BD + DF$$ 字节，写回 $$BF$$ 字节。
2. 这与 bfloat16 情形相同，只是理论上 int8 OPs/s 应该更快。所以仍是 $2BDF$ 次 OPs。
3. 算术强度为 $$2BDF / (BD + DF + BF)$$。如果沿用上面关于 $$B \ll D$$ 和 $$B \ll F$$ 的假设，得到的算术强度为 $$2B$$，也就是说我们的规则变为 $B > \text{HBM int8 arithmetic intensity} / 2$。代入给定数字，int8 强度为 `3.94e14 / 8.2e11 = 480`，所以规则是 $B > 480 / 2 = 240$。注意这基本没有变化！
4. $$T_\text{math} = 2BDF / 3.94e14$$，$$T_\text{comms} = (BD + DF + BF) / 8.2e11$$，因此一个合理的下界是 $$\max(T_\text{math}, T_\text{comms})$$，上界是 $$T_\text{math} + T_\text{comms}$$。

</details>

**问题 2 [int8 + bf16 矩阵乘法]：**实践中我们经常对权重和激活采用不同的量化，因此可能以极低精度存储权重，却让激活（和计算）保持较高精度。假设我们想把权重量化为 int8，但激活（和计算）保持 bfloat16。批大小达到多少时我们进入计算受限状态？假设 bfloat16 峰值为 `1.97e14` FLOPs/s。

*提示：这具体指 `bf16[B, D] * int8[D, F] -> bf16[B, F]`，其中 $B$ 是"批大小"。*

<details class="answer-box" markdown="1">
<summary>点击此处查看答案。</summary>

同样假设 B 较小，我们有 2BDF 次 bfloat16 FLOPs，但权重只有 DF 字节（bfloat16 下则是 2DF 字节）。这意味着当 $$2B > 240$$ 即 $$B > 120$$ 时我们就进入计算受限状态。这个阈值低了不少，也就是说，如果我们能做 int8 权重量化（这相当容易实现）而仍以 bfloat16 执行 FLOPs，就能获得可观的效率收益（尽管直接用 int8 OPs 会更好）。

</details>

**问题 3：**沿用问题 2 的设定，画出峰值 FLOPs/s 随 $B$ 变化的 Roofline 图，分别取 $F = D = 4096$ 和 $F = D = 1024$。*使用精确的加载字节数，不要用近似。*

<details class="answer-box" markdown="1">
<summary>点击此处查看答案。</summary>

所求的图如下：

![](assets/img/roofline-plot-q3.png)

注意两种配置最终都能达到硬件峰值 FLOPs/s，但更大的 D/F 更早达到。D=F=1024 几乎让临界批大小翻倍。生成此图的代码如下：

```py
import matplotlib.pyplot as plt
import numpy as np

bs = np.arange(1, 512)

def roofline(B, D, F):
  total_flops = 2*B*D*F
  flops_time = total_flops / 1.97e14
  comms_time = (2*B*D + D*F + 2*B*F) / 8.2e11
  total_time = np.maximum(flops_time, comms_time)
  return total_flops / total_time

roofline_big = roofline(bs, 4096, 4096)
roofline_small = roofline(bs, 1024, 1024)

plt.figure(figsize=(8, 4))
plt.plot(bs, roofline_big, label='F=D=4096')
plt.plot(bs, roofline_small, label='F=D=1024')
plt.legend()
plt.xlabel('batch size')
plt.ylabel('peak bfloat16 FLOPs/s on TPU v5e')
plt.grid()
```

</details>

**问题 4：**如果我们想执行 $\text{int8}[B, D] \cdot_D \text{int8}[B, D, F] \rightarrow \text{int8}[B, F]$，即设想每个批元素各有一个不同的矩阵，这个操作的算术强度是多少？

<details class="answer-box" markdown="1">
<summary>点击此处查看答案。</summary>

先来看总 FLOPs 和总通信量。

1. 总 FLOPs：FLOPs 基本不变，因为我们做的是 $$B$$ 个独立的 $$[D] \times [D, F]$$ 乘积，总工作量与一次 $$[B, D] \times [D, F]$$ 矩阵乘法相同（第 4 节会进一步讨论）。所以仍是 $$2BDF$$。
2. 总通信量：这里的通信量大得多：$$BD + BDF + BF$$。
3. 因此，我们的算术强度现在实际上是 $$2BDF / (BD + BDF + BF)$$。由于 $$BDF$$ 主导分母，这大约等于 $$2$$。也就是说，它不再依赖批大小，而基本是个常数。这很糟糕，因为意味着无论如何我们基本都会处于通信受限状态。

</details>

**问题 5 [GPU 的内存 Roofline]：**利用 [NVIDIA 提供的 H100 SXM 规格表](https://www.nvidia.com/en-us/data-center/h100/)，计算 bfloat16 矩阵乘法进入计算受限状态所需的批大小。*注意 Tensor Core 的 FLOPs 数字是真实值的两倍，因为那只有在结构化稀疏下才能达到。*

<details class="answer-box" markdown="1">
<summary>点击此处查看答案。</summary>

从规格表可以看到，报告的 bfloat16 FLOPs 值为 `1.979e15` FLOPs/s，带星号注明"with sparsity"（稀疏模式）。不带稀疏的真实值是它的一半，即 `9.89e14` FLOPs/s。内存带宽为 3.35TB/s，即 `3.35e12` 字节/秒。因此 $B_\text{crit}$ 为 `9.89e14 / 3.35e12 = 295`，与 TPU 相当接近。

</details>

<h3 markdown="1" class="next-section">第 1 部分到此结束！第 2 部分将看看真实的 TPU 如何处理 FLOPs 与通信，[点击这里](tpus-zh.html)。</h3>


[^1]: bf16 是 <a href="https://en.wikipedia.org/wiki/Bfloat16_floating-point_format">bfloat16</a> 的缩写，一种机器学习中常用的 16 位浮点格式。

[^2]: H100 和 B200 通常只能达到标称峰值 FLOPs 的 80-85% 左右，而 TPU 在正常使用中能达到接近 95%。

[^3]: 注意这些芯片的定价不同，此比较并未按成本归一化。

[^4]: NVIDIA 也把这称为"内存带宽"（memory bandwidth）。

[^5]: 在本书中，"通信受限"（communication-bound、comms-bound）、"内存受限"（memory-bound）和"带宽受限"（bandwidth-bound）这些说法会互换使用。

[^6]: MXU 是 TPU 上的矩阵乘法单元。这里特别指明是因为 TPU 还有其他加速器（如负责逐元素操作的 VPU），它们的峰值 FLOPs/s 不同。

[^7]: 这只有在算法从 HBM 加载权重并运行在 MXU 上时才成立。正如下一节将讨论的，我们有时可以把参数存放在带宽高得多的 VMEM 中。许多算法也运行在 VPU 上，其性能特性不同。

[^8]: 上面的 240 在这里并不是正确的比较对象，因为正如下一节将看到的，点积是在 VPU 而非 MXU 上执行的。TPU v5p 的 VPU 每核心大约能做 7e12 FLOPs/秒，即每芯片 1.4e13，因此其临界强度约为 `1.4e13 / 2.8e12 = 5`，这意味着我们在这里仍有些偏通信受限。无论如何，我们的强度低且恒定这一事实意味着在大多数硬件上都很难做到计算受限。

[^9]: 严格来说我们执行 $BF \times (2D - 1)$ FLOPs，但这已足够接近。它来自 $BDF$ 次乘法和 $BF * (D-1)$ 次加法。第 4 节有更多细节。

[^10]: 虽然矩阵乘法的输出严格来说是 float32，但我们通常在复制回 HBM 之前将其向下转换为 bfloat16。

[^11]: 我们说"每副本"，是因为如果通过某种模型分片来增加参与矩阵乘法的芯片数量，可用算力和内存带宽会按相同比例扩展。因此临界批大小是针对模型权重的每个独立副本而言的。

[^12]: 注意这_不是_通常意义上的批大小（通常指以序列计的批大小）。事实上，大多数 Roofline 只取决于 token 的数量，无论它们属于相同还是不同的序列。例如，在 2048 个 GPU 上，若批大小为 512 条序列、每条 4096 个 token，则总批大小为 `512 * 4096 = 2M` 个 token，本地批大小为 1k 个 token。

[^13]: 做大型矩阵乘法时，我们需要把它拆成能装进 VMEM/SMEM/TMEM（带宽更高的片上内存）的小分块。这会导致某些数据块被多次加载，因此"只加载 $O(N^2)$ 字节"不再严格成立。考虑一个 $(m, k) \cdot (k, n)$ 矩阵乘法，分块大小为 $bm$、$bk$、$bn$。令 $tm = m / bm$，其余类推。则总 FLOPs 为 $2 \cdot tm \cdot tn \cdot tk \cdot bm \cdot bn \cdot bk$，总字节数为 $2 \cdot tm \cdot tn \cdot (tk \cdot (bm \cdot bk + bk \cdot bn) + bm \cdot bn)$。忽略最后一项，强度为 $bm \cdot bn / (bm + bn)$，与上面的结论类似。

[^14]: 我们忽略了把两个部分和相加所需的 FLOPs（另外 BF 次加法），但这基本可以忽略不计。

[^15]: 这里及全书中，我们用记号 $A \cdot_D B$ 表示乘法在 D 维度上做收缩（contraction）。这是对 einsum 记号的一种滥用。
