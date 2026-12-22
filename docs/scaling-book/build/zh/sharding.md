## 分片记号与集合通信操作 {#partitioning-notation-and-collective-operations}

当我们在一万块 TPU 或 GPU 上训练 LLM 时，从抽象层面看，我们做的计算与在单块芯片上训练时完全相同。区别在于**我们的数组放不进单块 TPU/GPU 的 HBM**，所以必须把它们切分开来。[^1] 我们把这称为对数组进行"*分片*（sharding）"或"*分区*（partitioning）"。扩展的艺术就在于弄清楚如何对模型分片，才能让计算保持高效。

下面是一个二维数组 **A** 被分片到 4 块 TPU 上的例子：

![](assets/img/sharding-example.png)

*图：一个形状为 <b>A</b>[I, J] 的示例数组被分片到 4 台设备上。两个维度都均匀地分片到 2 台设备上，分片方案为 <b>A</b>[I<sub>X</sub>, J<sub>Y</sub>]。每块 TPU 持有总内存的 1/4。*

注意，分片后的数组仍然具有与未分片数组相同的*全局形状*（或称*逻辑形状*），比如 `(4, 128)`；但它同时还有一个*设备本地形状*，比如 `(2, 64)`，它给出了每块 TPU 实际持有的字节大小（在上图中，每块 TPU 持有整个数组的 ¼）。现在我们把这一点推广到任意数组。

### 统一的分片记号 {#a-unified-notation-for-sharding}

我们使用一种*命名轴记号*的变体来描述张量是*如何*按块分片到各设备上的：我们假设存在一个由设备组成的二维或三维网格，称为**设备网格**（device mesh），其中每个轴都被赋予了**网格轴名称**，**例如 X**、**Y 和 Z。** 于是，我们就可以通过描述数组的每个命名维度如何沿物理网格轴分区，来指明矩阵数据在设备网格上的布局方式。我们把这种指派称为一个**分片方案**（sharding）。

**示例（上图）**：对于上面那张图，我们有：
* **网格：** 上面的设备网格 `Mesh(devices=((0, 1), (2, 3)), axis_names=('X', 'Y'))`，它告诉我们有 4 块 TPU 排成 2x2 的网格，轴名为 $X$ 和 $Y$。
* **分片方案：** $A[I_X, J_Y]$，它告诉我们把第一个轴 $I$ 沿网格轴 $X$ 分片，把第二个轴 $J$ 沿网格轴 $Y$ 分片。这个分片方案告诉我们，每个分片持有数组的 $1 / (\lvert X\rvert \cdot \lvert Y\rvert)$。

综合起来，我们就知道数组的本地形状（单个设备持有的分片大小）是 $(\lvert I\rvert / 2, \lvert J\rvert / 2)$，其中 $$\lvert I\rvert$$ 是 A 第一个维度的大小，$$\lvert J\rvert$$ 是 A 第二个维度的大小。

<b markdown="1" style="color: #048affff;">随堂测验 [沿 1 个轴的 2D 分片]：</b> 考虑一个数组 `fp32[1024, 4096]`，分片方案为 $A[I_{XY}, J]$，网格为 `{'X': 8, 'Y': 2}`。每台设备持有多少数据？在 H100 上从 HBM 加载这个数组需要多长时间（假设每芯片内存带宽为 `3.4e12`）？

<details class="answer-box" markdown="1">
<summary>点击这里查看答案！</summary>

$A[I_{XY}, J]$ 把第一个维度（I）同时沿 X 和 Y 两个硬件轴分片。在这个例子中，本地形状是 $(\lvert I\rvert /(\lvert X\rvert \cdot \lvert Y\rvert), \lvert J\rvert)$。对于给定的例子，全局形状是 `fp32[1024, 4096]`，所以本地形状是 `fp32[64, 4096]`。

由于每块 GPU 持有 `4 * 64 * 4096 = 1MiB` 字节，这大约需要 `1e6 / 3.4e12 = 294ns`，不过由于数据量太小，各种开销很可能使实际耗时显著更长。

</details>

**可视化这些分片方案：** 让我们通过一个分布在 4 台设备上的二维数据数组，来试着把这些分片方案可视化：

![](assets/img/sharding-colored1.png)

我们把矩阵的*完全复制*形式简单地写作 $A[I, J]$，不带任何分片指派。这意味着*每台*设备都持有整个矩阵的一份完整副本。

![](assets/img/sharding-colored2.png)

我们可以用下标网格轴来表明某个维度已沿该网格轴分区。例如 $A[I_X, J]$ 表示 **I** 逻辑轴已沿 **X** 网格维度分区，而 **J** 维度*没有*被分区，其数据块沿 **Y** 网格轴保持*部分复制*。

![](assets/img/sharding-colored3.png)

$A[I_X, J_Y]$ 表示 **I** 逻辑轴已沿 **X** 网格轴分区，且 **J** 维度已沿 **Y** 网格轴分区。

![](assets/img/sharding-colored4.png)

我们在下图中展示其余的可能性：

![](assets/img/sharding-colored5.png)

这里 $A[I_{XY}, J]$ 表示我们把 **X** 和 **Y** 网格轴当作一个更大的扁平化维度，并把 **I** 命名轴分区到所有设备上。多个网格轴下标的顺序是有意义的，因为它指定了分区在网格上的遍历顺序。

![](assets/img/sharding-colored6.png)

最后，注意我们*不能*把多个命名轴沿*同一个*网格维度分片。例如 $A[I_X, J_X]$ 就是一种无意义、被禁止的分片方案。一个网格维度一旦被用来对数组的某个维度分片，某种意义上就被"用掉"了。

<b markdown="1" style="color: #57cf57;">随堂测验：</b> 设 **A** 是一个形状为 `int8[128, 2048]` 的数组，分片方案为 $A[I_{XY}, J]$，网格为 `Mesh({'X': 2, 'Y': 8, 'Z': 2})`（因此共 32 台设备）。**A** 在每台设备上占用多少内存？**A** 在所有设备上总共占用多少内存？

<details class="answer-box" markdown="1">
<summary>点击这里查看答案！</summary>

**答案：** 我们的数组 **A** 沿 X 和 Y 分片、沿 Z 复制，所以每台设备上的形状是 `int8[128 / (2 * 8), 2048] = int8[8, 2048]`，大小为 `8 * 2048 = 16,384` 字节。由于它沿 Z 复制，而在一个 Z 平面内部又沿 X 和 Y 完全分片，所以原始数组共有 2 份完整副本（每个 Z 平面一份）。因此所有设备上的总大小为：原始数组大小 × Z 副本数 = 128 * 2048 * 2 = 共 512 KiB。另一种验证方式：32 台设备 × 每台设备 16,384 字节 = 共 512 KiB。

</details>

### 如何在代码中描述这一切？ {#how-do-we-describe-this-in-code}

到目前为止我们一直避免谈代码，但现在正是先睹为快的好机会。JAX 使用一种命名分片语法，与我们上面描述的抽象语法非常接近。我们会在[第 10 节](jax-stuff-zh.html)中详细讨论，这里先快速预览一下。你可以在 Google Colab 的[这里](https://colab.research.google.com/drive/15cxw66eABwZPG-V4QFmbLfiykPFf_gaP?usp=sharing)动手运行，并对结果做性能剖析，看看 JAX 如何处理不同的分片方案。这段代码做了 3 件事：

1. 创建一个 **jax.Mesh**，把我们的 8 块 TPU 映射成 4x2 的网格，并把 'X' 和 'Y' 两个名字指派给两个轴。
2. 创建矩阵 A 和 B，其中 A 沿它的两个维度分片，B 沿输出维度分片。
3. 编译并执行一个简单的矩阵乘法，返回一个分片数组。

```py
import jax
import jax.numpy as jnp

# Create our mesh! We're running on a TPU v2-8 4x2 slice with names 'X' and 'Y'.
# The Auto axis type tells JAX to let the XLA compiler infer intermediate shardings.
assert len(jax.devices()) == 8
Auto = jax.sharding.AxisType.Auto
mesh = jax.make_mesh(axis_sizes=(4, 2), axis_names=('X', 'Y'), axis_types=(Auto, Auto))

# A little utility function to help define our sharding. A PartitionSpec is our
# sharding (a mapping from axes to names).
def P(*args):
  return jax.NamedSharding(mesh, jax.sharding.PartitionSpec(*args))

# We shard both A and B over the non-contracting dimension and A over the contracting dim.
A = jnp.zeros((8, 2048), dtype=jnp.bfloat16, device=P('X', 'Y'))
B = jnp.zeros((2048, 8192), dtype=jnp.bfloat16, device=P(None, 'Y'))

# We can perform a matmul on these sharded arrays! out_shardings tells us how we want
# the output to be sharded. JAX/XLA handles the rest of the sharding for us.
y = jax.jit(lambda A, B: jnp.einsum('BD,DF->BF', A, B), out_shardings=P('X', 'Y'))(A, B)
```

JAX 的妙处在于，这些数组的行为就好像它们没有被分片一样！`B.shape` 会告诉我们全局（逻辑）形状 (2048, 8192)。我们必须实际查看 `B.addressable_shards` 才能看到它在本地是如何分片的。我们可以对这些数组执行运算，JAX 会尝试弄清楚如何广播或重塑它们以完成运算。例如在上面的例子中，**A** 的本地形状是 `[2, 1024]`，**B** 的本地形状是 `[2048, 4096]`。JAX/XLA 会在必要时自动为这些数组添加通信，以完成最终的乘法。
## 分片数组上的计算 {#computation-with-sharded-arrays}

如果你有一个分布在许多设备上的数据数组，并想对它执行数学运算，那么同时对数据和计算进行分片会带来哪些开销？

显然，这取决于所涉及的计算。

* 对于*逐元素*运算，在分布式数组上操作**没有任何开销**。
* 当我们希望对驻留在多台设备上的元素执行跨元素运算时，事情就变得复杂了。所幸，对大多数机器学习而言，几乎所有计算都以矩阵乘法的形式发生，而矩阵乘法相对容易分析。

本节的其余部分将讨论如何对分片矩阵做乘法。粗略地说，这涉及把矩阵的各个块搬来搬去，以便你能对每个块做完整的乘法或求和。**每种分片方案都会涉及不同的通信。** 例如，$A[I_X, J] \cdot B[J, K_Y] \to C[I_X, K_Y]$ 可以在没有任何通信的情况下相乘，因为*收缩维度*（J，也就是我们实际要求和的那个维度）没有被分片。然而，如果我们希望输出不分片（即 $A[I_X, J] \cdot B[J, K_Y] \to C[I, K]$），我们就需要把 $A$ 和 $B$ 或者把 $C$ 复制到每台设备上（使用一次 *AllGather*）。这两种选择的通信成本不同，所以我们需要计算这一成本并选出最低的那个。

<details class="answer-box" markdown="1">
<summary>你可以用"分块矩阵乘法"来理解这一点。</summary>

要理解这一点，回顾一下"分块矩阵"（即矩阵嵌套矩阵）的概念会很有帮助：

$$\begin{equation}
\begin{pmatrix}
a_{00} & a_{01} & a_{02} & a_{03} \\
a_{10} & a_{11} & a_{12} & a_{13} \\
a_{20} & a_{21} & a_{22} & a_{23} \\
a_{30} & a_{31} & a_{32} & a_{33}
\end{pmatrix}
=
\left(
\begin{matrix}
\begin{bmatrix}
a_{00} & a_{01} \\
a_{10} & a_{11}
\end{bmatrix} \\
\begin{bmatrix}
a_{20} & a_{21} \\
a_{30} & a_{31}
\end{bmatrix}
\end{matrix}
\begin{matrix}
\begin{bmatrix}
a_{02} & a_{03} \\
a_{12} & a_{13}
\end{bmatrix} \\
\begin{bmatrix}
a_{22} & a_{23} \\
a_{32} & a_{33}
\end{bmatrix}
\end{matrix}
\right)
=
\begin{pmatrix}
\mathbf{A_{00}} & \mathbf{A_{01}} \\
\mathbf{A_{10}} & \mathbf{A_{11}}
\end{pmatrix}
\end{equation}$$

矩阵乘法有一个很好的性质：当相乘的矩阵以块的形式写出时，乘积可以按照标准规则写成块级矩阵乘法：

$$\begin{equation}
\begin{pmatrix}
A_{00} & A_{01} \\
A_{10} & A_{11}
\end{pmatrix}
\cdot
\begin{pmatrix}
B_{00} & B_{01} \\
B_{10} & B_{11}
\end{pmatrix}
=
\begin{pmatrix}
A_{00}B_{00} + A_{01}B_{10} & A_{00}B_{01} + A_{01}B_{11} \\
A_{10}B_{00} + A_{11}B_{10} & A_{10}B_{01} + A_{11}B_{11}
\end{pmatrix}
\end{equation}$$

这意味着，实现分布式矩阵乘法可以归结为：把这些分片的块通过网络搬运、对块执行*本地*矩阵乘法、再把结果求和。**于是问题就变成了：要添加什么通信，以及它有多昂贵。**

</details>

方便的是，我们可以把所有可能的分片方案归纳为大约 4 种需要考虑的情况，每种情况都有一条关于需要添加什么通信的规则：
1. **[情况 1](#case-1-neither-multiplicand-has-a-sharded-contracting-dimension)：** 两个输入都没有沿收缩维度分片。_我们可以在没有任何通信的情况下相乘本地分片。_
2. **[情况 2](#case-2-one-multiplicand-has-a-sharded-contracting-dimension)：** 一个输入的收缩维度被分片。_我们通常沿收缩维度对分片的输入做"AllGather"。_
3. **[情况 3](#case-3-both-multiplicands-have-sharded-contracting-dimensions)：** 两个输入都沿收缩维度分片。_我们可以先相乘本地分片，然后对结果做"AllReduce"。_
4. **[情况 4](#case-4-both-multiplicands-have-a-non-contracting-dimension-sharded-along-the-same-axis)：** 两个输入都有一个非收缩维度沿同一轴分片。不先对两个输入之一做 AllGather，我们就无法继续。

你可以把这些看作只需遵守的规则，但理解这些规则为何成立、以及它们的代价有多大，同样很有价值。我们现在就来逐一详细讨论。

### 情况 1：两个乘数矩阵的收缩维度均未分片 {#case-1-neither-multiplicand-has-a-sharded-contracting-dimension}

**引理：** 相乘分片矩阵时，只要收缩维度没有被分片、且两个矩阵没有沿同一轴分片，计算就是有效的，输出也遵循输入的分片方案。例如，下面这个式子完全没问题：

$$\begin{equation*}
\mathbf{A}[I_X, J] \cdot \mathbf{B}[J, K_Y] \rightarrow \mathbf{C}[I_X, K_Y]
\end{equation*}$$

它不需要任何通信，并得到一个同时沿 X 和 Y 两个硬件维度分片的张量。试着想想这是为什么。基本上，计算与分片*无关*，因为每个批次条目都持有被收缩轴的某个本地块，可以直接相乘并归约。下面这些情况都没问题，都遵循这条规则：

$$\begin{align*}
\mathbf{A}[I, J] \cdot \mathbf{B}[J, K] \rightarrow &\ \mathbf{C}[I, K] \\
\mathbf{A}[I_X, J] \cdot \mathbf{B}[J, K] \rightarrow &\ \mathbf{C}[I_X, K]\\
\mathbf{A}[I, J] \cdot \mathbf{B}[J, K_Y] \rightarrow &\ \mathbf{C}[I, K_Y]\\
\mathbf{A}[I_X, J] \cdot \mathbf{B}[J, K_Y] \rightarrow &\ \mathbf{C}[I_X, K_Y]
\end{align*}$$

由于 **A** 和 **B** 都没有分片的收缩维度 **J**，我们只需对输入执行本地分块矩阵乘法，结果就*已经*按照期望的输出分片方案分片好了。当两个乘数矩阵的非收缩维度沿同一轴分片时，这一点就不再成立（详见[非法分片](#case-4-both-multiplicands-have-a-non-contracting-dimension-sharded-along-the-same-axis)一节）。

### 情况 2：一个乘数矩阵的收缩维度被分片 {#case-2-one-multiplicand-has-a-sharded-contracting-dimension}

来看看当一个输入 **A** 沿收缩维度 **J** 分片、而 **B** 完全复制时该怎么办：

$$\mathbf{A}[I, J_X] \cdot \mathbf{B}[J, K] \rightarrow \mathbf{C}[I, K]$$

我们不能简单地相乘 **A** 和 **B** 的本地块，因为我们需要对 **A** 的整个收缩维度求和，而这个维度被切分在 X 轴上。通常，我们先对 **A** 的分片做"**AllGather**"，让每台设备都有一份完整副本，然后再与 **B** 相乘：

$$\textbf{AllGather}_X \mathbf{A}[I, J_X] \rightarrow \mathbf{A}[I, J]$$

$$\mathbf{A}[I, J] \cdot \mathbf{B}[J, K] \rightarrow \mathbf{C}[I, K]$$

这样，实际的乘法就可以完全在每台设备上完成。

<p markdown="1" class="takeaway">**要点：** 相乘矩阵时，如果其中一个矩阵沿收缩维度分片，我们通常先对它做 AllGather，使收缩不再被分片，然后做本地矩阵乘法。</p>

注意，当 **B** 没有也沿 X 分片时，我们也可以先做本地的部分矩阵乘法，然后对分片的部分和求和（即 *AllReduce*），这让我们能把计算也分片，但通常通信成本更高。在某些情况下这可能更快，不过实践中 **B** 通常也是分片的。[下文](#some-problems-to-work)的问题 4 会详细讨论什么时候这样更好。

**什么是 AllGather？** AllGather 是我们要讨论的第一个核心 [MPI](https://en.wikipedia.org/wiki/Message_Passing_Interface) 通信原语。AllGather *移除*沿某个轴的分片，把散布在该轴各设备上的分片重新组装到该轴的*每台*设备上。用上面的记号来说，AllGather 从一组轴上移除一个下标，例如：

$$\textbf{AllGather}_{XY}(A[I_{XY}, J]) \rightarrow A[I, J]$$

我们不必移除某个维度上的所有下标，例如 $$A[I_{XY}, J] \rightarrow A[I_Y, J]$$ 也是一次 AllGather，只不过只沿单个轴进行。还要注意，我们也可能希望用 AllGather 移除*非收缩*维度的分片，例如在矩阵乘法中：

$$A[I_X, J] \cdot B[J, K] \rightarrow C[I, K]$$

我们既可以一开始就 AllGather **A** 来移除输入分片，也可以先做分片矩阵乘法，然后 AllGather 结果 **C**。

**AllGather 实际上是如何执行的？** 要在单个 TPU 轴（一个环）上执行一维 AllGather，基本上就是让每块 TPU 把自己的分片沿环传递，直到每台设备都有一份副本。[^2] 下面是一个动画：

![](assets/img/all-gather.gif)

*图：一个动画，展示如何在一组 8 块 TPU 或 GPU 设备上沿环执行 AllGather。每台设备起初持有数组的 1/8，最终得到一份完整副本。*

我们可以沿一个方向或两个方向做 AllGather（上图展示的是两个方向）。如果只沿一个方向，每块 TPU 沿环发送大小为 $\text{bytes} / N$ 的块，共 $N - 1$ 跳。如果沿两个方向，则需要 $\lfloor \frac{N}{2} \rfloor$ 跳，每跳大小为 $2 \cdot \text{bytes} / N$。

**这需要多长时间？** 我们以双向 AllGather 为例来计算耗时。设 $$V$$ 为数组的字节数，$X$ 为收缩维度上的分片数。那么由上图可知，每跳在每个方向上发送 $V / \lvert X\rvert$ 字节，所以每跳耗时

$$T_{hop} = \frac{2 \cdot V}{\lvert X \rvert \cdot W_\text{ici}}$$

其中 $W_\text{ici}$ 是**双向** ICI 带宽。[^3] 我们总共需要发送 $\lvert X\rvert / 2$ 跳才能到达每块 TPU[^4]，所以 AllGather 总耗时为

$$T_{total} = \frac{2 \cdot V \cdot X}{2 \cdot X \cdot W_\text{ici}}$$

$$T_{total} = \frac{V}{W_\text{ici}}$$

注意，这**不依赖于 $X$！** 这相当令人惊讶，因为它意味着尽管我们的 TPU 只有局部连接，连接的局部性却无关紧要。我们只受限于每条链路的速度。

<p markdown="1" class="takeaway">**要点：** 在吞吐量受限的区间执行 AllGather（或 ReduceScatter、AllReduce）时，实际通信时间只取决于数组大小和可用带宽，而与数组被分片到多少台设备无关！</p>

**关于 ICI 延迟的说明：** 无论数据量多少，ICI 链路上的每一跳都有某些固有开销，通常约为 1us。这意味着当我们的数组 $$A$$ 非常小、每跳耗时不足 1us 时，就会进入"延迟受限"区间，此时计算_确实_依赖于 $X$。

<details class="answer-box" markdown="1">
<summary>完整细节请点击这里。</summary>

设 $$T_\text{min}$$ 为单跳的最短时间。那么

$$T_{hop} = \max \left[ T_{min}, \frac{2 \cdot V}{X \cdot W_\text{ici}} \right]$$

$$T_{total} = \max \left[ \frac{T_{min} \cdot X}{2}, \frac{V}{W_\text{ici}} \right]$$

因为我们执行 $X / 2$ 跳。对于大型归约或聚集，我们牢牢处于带宽受限区间：发送的数据太多，每跳的开销基本可以忽略。但对于小数组（例如从模型采样时），这一开销不可忽略，ICI 带宽也变得无关紧要——我们完全受限于延迟。换句话说，对于特定的 TPU，例如单向 ICI 带宽为 `4.5e10` 的 TPU v5e，发送任何小于 `4.5e10 * 1e-6 = 45kB` 的缓冲区都会是延迟受限的。

</details>

下面是在 TPU v5e 8x16 切片上对 AllGather 带宽的实测。数组沿大小为 16 的轴分片，因此拥有一个完整的双向环。

![](assets/img/all-gather-bandwidth.png)

*图：TPU v5e 在 AllGather 期间的实测带宽与估算链路带宽。橙色的 BW 是实际每秒 AllGather 的字节数，蓝色曲线则显示根据该集合操作的已知成本反推出的实测单向链路带宽。*

注意，我们不仅达到了标称峰值带宽（`4.5e10`）的约 95%，而且在约 10MB 时就达到了这一峰值——按 16 路分片计算，相当于每台设备约 625kB（*题外话*：这比 GPU 好得多）。

**沿多个轴做 AllGather 会怎样？** 当沿多个轴聚集时，我们有多个 ICI 维度可用来执行聚集。例如 AllGather<sub>XY</sub>([B, D<sub>XY</sub>]) 在两个硬件网格轴上操作。这会把可用带宽提高 $N_\text{axes}$ 倍。

考虑延迟后，我们得到一般规则：

$$T_{total} = \max \left[ \frac{T_{min} \cdot \sum_{i} |X_i|}{2}, \frac{V}{W_\text{ici} \cdot N_\text{axes}} \right]$$

其中 $$\sum_i \lvert X_i \rvert / 2$$ 是 TPU 网格中最长路径的长度。

<b markdown="1" style="color:rgb(144, 92, 255);">随堂测验 2 [AllGather 耗时]：</b> 使用[第 2 部分](tpus-zh.html)中的数字，在网格为 `{'X': 8, 'Y': 4}` 的 TPU v5e 上，对 bfloat16 的 $$E = 2048$$、$$F = 8192$$ 执行 AllGather<sub>Y</sub>([E<sub>Y</sub>, F]) → [E, F] 需要多长时间？如果是 $$E=256, F=256$$ 呢？

<details class="answer-box" markdown="1">
<summary>点击这里查看答案！</summary>

**答案：** 先计算一些基本量：

1) TPU v5e 的每个轴（共 2 个轴）都有 4.5e10 字节/秒的单向 ICI 带宽。
2) 对于 (a)，在 bfloat16 下我们有 $A[E_Y, F]$，所以每台设备持有一个形状为 bf16[512, 8192] 的数组，大小为 512 * 8192 * 2 = 8.4MB。整个数组的大小为 2048 * 8192 * 2 = 34MB。

*对于第 (1) 问*，我们可以使用上面的公式。由于只沿一个轴执行 AllGather，有 $T_{\text{comms}} = \text{34e6} / \text{9e10} = \text{377us}$。为确认我们没有处于延迟受限区间：在大小为 4 的轴上最多有 3 跳，所以延迟下界约为 3us，我们离它还很远。然而，TPU v5e 只有当某个轴大小为 16 时才有环绕连接，所以这里*我们实际上无法做完全双向的 AllGather*。边缘的数据需要 3 跳才能到达另一侧边缘，因此理论上更接近 $T_{\text{comms}} = 3 * \text{8.4e6} / \text{4.5e10} = 560\mu s$。[**这里**](https://imgur.com/a/RkvpRGQ)**是一份实际的性能剖析**，来自[这个 Colab](https://colab.research.google.com/drive/15tDZMfNqm2vJjvSzw5VC9qtSwc5td-oV?usp=sharing)，显示为 $680 \mu s$，这是合理的，因为我们很可能拿不到 100% 的理论带宽！*对于第 (2) 问*，每个分片大小为 `64 * 256 * 2 = 32kB. 32e3 / 4.5e10 = 0.7us`，所以我们处于延迟受限区间。由于有 3 跳，大约需要 3 * 1us = 3us。[实际中更接近 8us。](https://imgur.com/a/HZLQmYs)

</details>

<p markdown="1" class="takeaway">**注意：** 当我们有像 `{'X': 16, 'Y': 4}` 这样的二维网格时，每个轴并不必对应某个特定的_硬件_轴。这意味着例如上面的描述也可以对应一个 4x4x4 的 TPU v5p 立方体，其中 $X$ 轴占用了 2 个硬件轴。当我们后面描述跨多个轴的数据并行时，这一点就会派上用场。</p>

### 情况 3：两个乘数矩阵的收缩维度都被分片 {#case-3-both-multiplicands-have-sharded-contracting-dimensions}

第三种基本情形是两个乘数矩阵的收缩维度都沿同一个网格轴分片：

$$\textbf{A}[I, J_X] \cdot \textbf{B}[J_X, K] \rightarrow C[I, K]$$

在这种情况下，*本地*的分片分块矩阵乘法至少是*可以*执行的，因为它们共享同一组收缩索引。但每个乘积只代表完整目标乘积的一个*部分和*，**X** 维度上的每台设备都会持有最终目标乘积的不同*部分和*。这种情况太常见了，以至于我们扩展记号来显式标记这一状态：

$$\textbf{A}[I, J_X] \cdot_\text{LOCAL} \textbf{B}[J_X, K] \rightarrow C[I, K] \{\ U_X \}$$

记号 **{ U<sub>X</sub> }** 读作"沿 X 网格轴**未归约**"，指的是该运算在某种意义上处于"未完成"状态——还差最后一次求和才算完成。$\cdot_\text{LOCAL}$ 语法表示我们执行本地求和，但让结果保持未归约。

这可以看作关于矩阵乘法与外积的如下结论：

$$A \cdot B = \sum_{i=1}^{P} \underbrace{A_{:,i} \otimes B_{i,:}}_{\in \mathbb{R}^{n \times m}}$$

其中 ⊗ 是外积。于是，如果 **X** 轴上的 TPU **i** 持有 **A** 的第 **i** 列和 **B** 的第 **i** 行，我们就可以做一次本地矩阵乘法得到 $$A_{:,i} \otimes B_{i,:} \in \mathbb{R}^{n \times m}$$。这个矩阵的每个元素都是 **A • B** 在该位置的求和中的第 **i** 项。我们仍需对 **P** 执行那次求和——而 **P** 被分片在网格轴 **X** 上——才能得到完整的 **A • B**。如果我们按块（即分片）写出 **A** 和 **B**，再对结果的每个分片求和，道理完全一样。

我们可以通过沿 **X** 轴做一次完整的 **AllReduce** 来执行这次求和，从而解决这一问题：

$$\begin{align*}
A[I, J_X] \cdot_\text{LOCAL} B[J_X, K] \rightarrow &\ C[I, K] \{ U_X \} \\
\textbf{AllReduce}_X C[I, K] \{ U_X \} \rightarrow &\ C[I, K]
\end{align*}$$

AllReduce 消除部分和，使该轴上的*每台*设备都持有相同的完整求和值。AllReduce 是本节要讨论的几个关键通信中的第二个，第一个是 AllGather，其余的是 ReduceScatter 和 AllToAll。AllReduce 接收一个带有未归约（部分求和）轴的数组，通过把那些分片沿未归约轴传递并累加结果来完成求和。其签名是

$$\textbf{AllReduce}_Y A[I_X, J] \{U_Y\} \rightarrow A[I_X, J]$$

这意味着它只是移除 $\\{U_Y\\}$ 后缀，其余结果保持不变。

**AllReduce 有多昂贵？** 关于 AllReduce 如何执行，一种心智模型是：每台设备把自己的分片发给邻居，并把收到的所有分片加起来。显然，这比 AllGather 更昂贵，因为每个"分片"都与完整数组形状相同。一般来说，**AllReduce 的代价是 AllGather 的两倍。** 理解这一点的一种方式是注意到 **AllReduce** 可以表示为另外两个原语的复合：一个 **ReduceScatter** 加一个 **AllGather**。与 AllReduce 一样，ReduceScatter 也解决数组上的部分和，但输出会沿某个给定维度被"散开"（scattered）或分区。AllGather 则收集所有这些片段，把逻辑轴沿该物理轴"去分区/去分片/复制"。

$$\begin{align*}
\textbf{ReduceScatter}_{Y,J} : A[I_X,J] \{U_Y\} \rightarrow &\ A[I_X, J_Y] \\
\textbf{AllGather}_Y : A[I_X, J_Y] \rightarrow &\ A[I_X, J]
\end{align*}$$

**ReduceScatter 呢？** 正如 AllGather 重新组装一个分片数组（移除一个下标），ReduceScatter 对一个未归约/部分求和的数组求和，然后把另一个逻辑轴沿同一网格轴散开（分片）：$X[F]\\{U_Y\\} \to X[F_Y]$。动画展示了这是如何完成的：注意它与 AllGather 非常相似，只是我们不再保留每个分片，而是把它们加在一起。因此，除去执行归约所需的时间，其延迟大致相同。

![](assets/img/reduce-scatter.gif)

与 AllGather 一样，每跳在每个方向上发送 $$V / Y$$ 字节的分片，因此耗时 $$2V / (Y \cdot W_\text{ici})$$，而我们需要 $$Y / 2$$ 跳。于是有

$$T_{\text{comms per AllGather or ReduceScatter}} = \frac{V}{W_\text{ici}}$$

$$T_{\text{comms per AllReduce}} = 2 \cdot \frac{V}{W_\text{ici}}$$

其中 $$W_\text{ici}$$ 是双向带宽，前提是我们有一个完整的环可供归约。

### 情况 4：两个乘数矩阵的非收缩维度沿同一轴分片 {#case-4-both-multiplicands-have-a-non-contracting-dimension-sharded-along-the-same-axis}

对张量分片时，每个网格维度最多只能出现一次。执行上述规则有时会导致违反这条规则的情形，例如：

$$A[I_X, J] \cdot B[J, K_X] \rightarrow C[I_X, K_X]$$

这是非法的，因为沿 **X** 维度的某个分片（比如第 **i** 个）只会持有 **C** 的第 **(i, i)** 个分片，也就是一个对角线元素。于是，所有分片中的信息不足以恢复结果中除对角线元素以外的任何内容，所以我们不能允许这种分片方案。

解决办法是对某些维度做 AllGather。这里我们有两种选择：

$$\begin{align*}
\textbf{AllGather}_X A[I_X, J] \rightarrow &\ A[I, J] \\
A[I, J] \cdot B[J, K_X] \rightarrow &\ C[I, K_X]
\end{align*}$$

或者

$$\begin{align*}
\textbf{AllGather}_X B[J, K_X] \rightarrow &\ B[J, K] \\
A[I_X, J] \cdot B[J, K] \rightarrow &\ C[I_X, K]
\end{align*}$$

无论哪种情况，结果的形状中都只会出现一次 **X**。选哪一个，取决于后续运算需要什么样的分片方案。

## 深入探讨 TPU 通信原语 {#a-deeper-dive-into-tpu-communication-primitives}

前面 4 种情况引入了几个用于执行分片矩阵乘法的"核心通信原语"：

1. **AllGather：** 从分片方案中移除一个下标，把分片聚集起来。
2. **ReduceScatter：** 通过沿某个轴对分片求和，移除数组的"未归约"后缀，同时让数组沿第二个轴保持分片。
3. **AllReduce：** 移除"未归约"后缀，让数组沿该轴不再分片。

还有一个核心通信原语要提，它出现在混合专家（MoE）模型及其他计算中：**AllToAll**。

### 最后一个通信原语：AllToAll {#our-final-communication-primitive-the-alltoall}

最后一个基本集合操作在考虑分片矩阵乘法时不会自然出现，但在实践中却无处不在，那就是 **AllToAll** 集合操作——更准确地说，是*分片转置*（resharding，重新分片）操作这一特例。例如：

$$\textbf{AllToAll}_{X, J} A[I_X, J] \rightarrow A[I, J_X]$$

AllToAll 通常用于在分片计算的不同区域之间重排分片布局，因为这些区域的布局方案互不兼容。在考虑分片的混合专家模型时，它们会自然出现。*你可以把 AllToAll 理解为把一个下标从一个轴挪到另一个轴*。由于 AllToAll 不需要把每个分片的全部数据复制到环上的所有设备，它实际上比 AllGather *更便宜*（便宜到 ¼）。[^5]

![](assets/img/all-to-all.gif)

如果推广到 ND AllToAll，对于总字节数为 $V$（跨所有设备求和）的数组，在 AxBxC 网格上的总成本为

$$T_\text{comms per AllToAll} = \frac{V \cdot \max(A, B, C, ...)}{4 \cdot N \cdot W_\text{ici}}$$

其中照例 $W_\text{ici}$ 是双向 ICI 带宽，$N = A \cdot B \cdot C \cdot \ldots$ 是设备总数。等价地，用每设备字节数 $V / N$ 表示，成本为 $(V / N) \cdot \max(A, B, C, ...) / (4 \cdot W_\text{ici})$。对于一维网格，这退化为 $V / (4 \cdot W_\text{ici})$，即 AllGather 成本的 1/4。在二维中，成本实际上会随最小轴的大小而下降。

*题外话：如果你想要一个不太严格的推导，可以从一维环面 $\mathbb{Z} / N\mathbb{Z}$ 出发。随机选取一个源节点和一个目标节点，它们平均相距 N / 4 跳，得到成本 $(V \cdot N) / (4 * N)$。现在考虑 ND 环面，每个轴基本上是独立的。每个节点持有 $1 / N$ 的字节，平均需要把数据传 $\max(A, B, C, …) / 4$ 跳。你也可以从对分带宽推导：在一次 AllToAll 中，网格的每一半把自己一半的数据（$V / 4$ 字节）发给另一半。最窄的对分切面垂直于最长的轴，穿过 $2 \cdot N / \max(A, B, …)$ 条链路（两个切面，计入环绕连接），单向带宽为 $N \cdot W_\text{ici} / \max(A, B, …)$。相除即得上面的公式。*

### 关于 ReduceScatter 的更多内容 {#more-about-the-reducescatter}

ReduceScatter 是一个比初看之下更基本的操作，因为它实际上是 AllGather 的导数，反之亦然。也就是说，如果前向传播中我们有：

$$\textbf{AllGather}_X A[I_X] \rightarrow A[I]$$

那么我们就对反向模式导数 **A'**（一般来说每个分片上的值各不相同）做 ReduceScatter，得到分片的 **A'**：

$$\textbf{ReduceScatter}_X A'[I] \{ U_X \} \rightarrow A'[I_X]$$

同样地，前向传播中的 $$\text{ReduceScatter}_X(A[I] \{U_X\}) \to A[I_X]$$ 意味着反向传播中的 $$\text{AllGather}_{X}(A'[I_X]) \to A'[I]$$。

<details class="answer-box" markdown="1">
<summary>关于 AllGather 与 ReduceScatter 互为导数的细节，请点击这里。</summary>

这源于一个事实：作为线性算子，广播与归约互为转置，而 AllGather 和 ReduceScatter 分别是广播与归约的外积（也称 [Kronecker 积](https://en.wikipedia.org/wiki/Kronecker_product)）。具体地，设向量 $x \in \mathbb{R}^n$、任意设备数 $p \in \mathbb{N}$，并令 $u = (1, \ldots, 1) \in \mathbb{R}^p$，我们可以按如下方式定义广播和归约，它应当与你对它们的直觉理解一致：

$$
\begin{align*}
\text{broadcast} &: \mathbb{R}^n \rightarrow \mathbb{R}^{p n} \\
\text{broadcast} &= u \otimes \mathbf{I}_n \\
\text{reduce} &: \mathbb{R}^{p n} \rightarrow \mathbb{R}^n \\
\text{reduce} &= u^T \otimes \mathbf{I}_n
\end{align*}
$$

来看一个例子，其中 $n = 1$、$p = 2$。若 $x = (7)$，则 $$\text{broadcast}(x) = \left(\begin{pmatrix} 1 \\ 1 \end{pmatrix} \otimes \begin{pmatrix} 1 \end{pmatrix}\right) x = \begin{pmatrix} 1 \\ 1 \end{pmatrix} x = \begin{pmatrix}  7\\  7  \end{pmatrix} \in \mathbb{R}^{p n}$$。这与我们的预期一致：把 $\mathbb{R}^n$ 中的向量广播到 $\mathbb{R}^{pn}$。再令 $y = (8, 9)$，则 $$\text{reduce}(y) = \left(\begin{pmatrix} 1 & 1 \end{pmatrix} \otimes \begin{pmatrix} 1\end{pmatrix}\right) y = \begin{pmatrix} 1 & 1  \end{pmatrix} \begin{pmatrix}  8 \\ 9  \end{pmatrix} = \begin{pmatrix}   17    \end{pmatrix}$$。这同样符合预期：把 $\mathbb{R}^{p n}$ 中的向量归约为 $\mathbb{R}^{n}$ 中的向量。由于对任意两个矩阵 $A$ 和 $B$ 都有 $(A \otimes B)^T = A^T \otimes B^T$，我们看到 $\text{reduce} = \text{broadcast}^T$。于是可以把 AllGather 和 ReduceScatter 恢复为如下外积：

$$
\begin{align*}
\text{AllGather} &: \mathbb{R}^{p n} \rightarrow \mathbb{R}^{p^2 n} \\
\text{AllGather} &= \text{broadcast} \otimes \mathbf{I}_p \\
\text{ReduceScatter} &: \mathbb{R}^{p^2 n} \rightarrow \mathbb{R}^{p n} \\
\text{ReduceScatter} &= \text{reduce} \otimes \mathbf{I}_p
\end{align*}
$$

这里我们把 $\mathbb{R}^{p^2 n}$ 看作 $\mathbb{R}^{p \times p n}$，即 $p$ 台设备各对应一个 $\mathbb{R}^{p n}$ 向量。我们建议你动手玩一些小例子，比如 $n = 2$、$p = 3$，看看这些算子作为矩阵长什么样。利用同样的转置性质，我们再次得到 $\text{AllGather}^T = \text{ReduceScatter}$，当然也有 $\text{ReduceScatter}^T = \text{AllGather}$。这种转置关系会在反向传播中出现：若对某个线性算子 $A$（如 AllGather 或 ReduceScatter）有 $y = Ax$，那么反向传播时我们会有损失对 $y$ 的导数 $\frac{\partial L}{\partial y}$，并通过 $\frac{\partial L}{\partial x} = A^T \frac{\partial L}{\partial y}$ 得到 $\frac{\partial L}{\partial x}$。这就说明了为什么 AllGather 的导数是 ReduceScatter，反之亦然。

</details>

把 AllReduce 拆成 AllGather 加 ReduceScatter 还有一个便利的性质：我们可以把最后的 AllGather 推迟到之后的某个时刻。很多时候，我们并不想付出把完整矩阵乘积重新组装并复制到所有设备上的代价。相反，即使在这种两个乘数矩阵的收缩维度都被分片的情形下，我们也希望保持分片状态：

$$A[I, J_X] \cdot B[J_X, K] \rightarrow C[I, K_X]$$

在这种情况下，我们也可以用 ReduceScatter 代替 AllReduce，然后（可选地）在之后某个时刻再执行 AllGather，即

$$\begin{align*}
A[I, J_X] \cdot_{LOCAL} B[J_X, K] \rightarrow &\ C[I, K] \{ U_X \} \\
\textbf{ReduceScatter}_{X,K} C[I, K] \{ U_X \} \rightarrow &\ C[I, K_X]
\end{align*}$$

注意，ReduceScatter *引入*一个分片维度，因此在这种情况下它天然可以自由选择沿 **I** 或 **K** 命名维度分片。使用 ReduceScatter 时，我们通常需要选择给*哪个*命名维度引入新的分片（不过这个选择通常由更大的建模上下文所决定）。这就是我们使用 **ReduceScatter<sub>X,K</sub>** 语法来指定要分片的轴的原因。

### 如何让矩阵乘法的通信与计算重叠 {#how-to-overlap-matmul-communication-with-compute}

正如我们在[第 1 部分](roofline-zh.html)中讨论的，我们通常假设只要通信足够快，就总能把通信与某些有用的计算重叠起来。本节的集合操作一般都可以与矩阵乘法计算本身重叠，但做到这一点并不容易。我们使用的算法叫做**集合矩阵乘法**（collective matmul），最早由 [Wang 等人](https://dl.acm.org/doi/pdf/10.1145/3567955.3567959)描述。下面是一个简化的动画，展示这种重叠可以如何实现：

![](assets/img/ag_matmul.gif)

*图：一个动画，展示单个分片矩阵-向量乘积如何与随后的 AllReduce 重叠（上面的情况 3）。完整的矩阵乘法由多个矩阵-向量乘积组成。*

简单地说，我们可以在对矩阵的一个块做乘法的同时，启动前面那些块的环上归约。在某些情况下，我们还可以沿批维度或矩阵输入维度做分块。我们在[第 10 部分](jax-stuff-zh.html)中给出一个简单的 JAX 实现，[Mosaic 文档](https://docs.jax.dev/en/latest/pallas/gpu/collective_matmul.html)也给出了一个很好的 GPU 示例。我们鼓励你在某个时候亲手实现一个版本。

## 我们学到了什么？ {#what-have-we-learned}

* 数组的分片由一个 **Mesh**（为 TPU 网格的物理硬件轴命名）和一个 **Sharding**（把网格轴名称指派给数组的逻辑轴）共同指定。
  * 例如，**A**[I<sub>XY</sub>, J] 描述了一个抽象数组 **A**，其第一个维度沿 X 和 Y 两个网格轴分片。结合 Mesh(mesh_shape=(4, 8), axis_names=('X', 'Y')) 或其简写 Mesh({'X': 4, 'Y': 8})，这告诉我们数组沿第一个维度被分成 32 份。

* **分片数组上的算术运算与未分片数组完全一样，除非你沿一个被分片的轴执行收缩**。在那种情况下，我们必须引入一些通信。我们考虑四种情况：

  1. *两个数组都没有沿收缩维度分片*：不需要通信。
  2. *一个数组沿收缩维度分片*（或两个收缩维度沿不同轴分片）：在执行运算前先对其中一个输入做 AllGather。
  3. *两个数组沿收缩维度以相同方式分片：* 先在本地相乘分片，然后执行 AllReduce 或 ReduceScatter。
  4. *两个数组的非收缩维度沿同一网格轴分片：* 先对其中一个输入做 AllGather。

* TPU 大致使用 **4 个核心通信原语**：
  1. AllGather：$[A_X, B] \to [A, B]$
  2. ReduceScatter：$[A, B] \\{U_X\\} \to [A_X, B]$
  3. AllToAll：$[A, B_X] \to [A_X, B]$
  4. AllReduce：$[A_X, B]\\{U_Y\\} \to [A_X, B]$（严格来说不算原语，因为它组合了 ReduceScatter + AllGather）

![](assets/img/all-collectives.png)

* 这些操作的代价与延迟**不依赖于轴的大小（只要它们处于带宽受限区间）**，而只取决于输入数组的大小和链路带宽。对于单向 AllGather/ReduceScatter：

$$T_{\text{comm per AllGather or ReduceScatter}} = \frac{\text{Data volume}}{\text{bandwidth}} \cdot \frac{\text{Axis} - 1}{\text{Axis}}
\longrightarrow \frac{\text{Data volume}}{\text{bandwidth (bidirectional)}}$$

* AllReduce 由一个 ReduceScatter 加一个 AllGather 组成，因此代价是上式的 2 倍。AllToAll 只需把分片沿环传一部分路程，因此代价是 AllGather 的 ¼。总结如下：

| 操作              | 描述                                                                                                               | 语法                             | 耗时                                             |
| :---------------- | :----------------------------------------------------------------------------------------------------------------- | :------------------------------- | :----------------------------------------------- |
| **AllGather**     | 沿某个轴聚集分片数组的所有分片，移除一个下标。                                                                     | $[A_X, B] \to [A, B]$            | 字节数 / (双向 ICI 带宽 * 轴数)                  |
| **ReduceScatter** | 沿某个轴对部分求和的数组求和，并沿另一个轴分片（添加一个下标）。                                                   | $[A, B] \\{U_X\\} \to [A_X, B]$  | 与 AllGather 相同                                |
| **AllReduce**     | 沿某个轴对部分求和的数组求和。移除一个 { U<sub>Y</sub> }。组合了 AllGather 和 ReduceScatter。                      | $[A_X, B]\\{U_Y\\} \to [A_X, B]$ | 2 * AllGather                                    |
| **AllToAll**      | 聚集（复制）一个轴，并把另一个维度沿同一轴分片。                                                                   | $[A, B_X] \to [A_X, B]$          | 双向环上为 AllGather / 4                         |

## 一些练习题 {#some-problems-to-work}

*下面是基于本节内容的一些有启发性的习题。我们目前不会给出全部答案，但会尽可能陆续补充更多解答。*

**问题 1 [复制式分片]**：一个数组的分片方案为 $A[I_X, J, K, \ldots]$（即只沿 $X$ 分片），网格为 `Mesh({'X': 4, 'Y': 8, 'Z': 2})`。$A$ 在所有芯片上占用的总字节数与数组单份副本大小之比是多少？

<details class="answer-box" markdown="1">
<summary>点击这里查看答案！</summary>

我们的数组只沿 X 分片，而 X 大小为 4，所以实际上每个分片的大小为 $[I / 4, J, K, \ldots] = \text{sizeof}(A) / 4$。由于数组沿 Y 和 Z 复制，总大小为 $Y \cdot Z \cdot \text{sizeof}(A)$，所以总大小与单芯片大小之比为 $Y \cdot Z \cdot \text{sizeof}(A) / \text{sizeof}(A) = 16$。

</details>

**问题 2 [AllGather 延迟]**：在网格为 `Mesh({'X': 4, 'Y': 4, 'Z': 4})` 的 TPU v4p 4x4x4 切片上，若 $B=1024$、$D=4096$ 且为 bfloat16，$\text{AllGather}_X([B_X, D_Y])$ 应该耗时多久？$$\text{AllGather}_{XY}([B_X, D_Y])$$ 呢？$$\text{AllReduce}_Z([B_X, D_Y] \{U_Z \})$$ 呢？

<details class="answer-box" markdown="1">
<summary>点击这里查看答案！</summary>

因为我们有一个完整的 `4x4x4` 立方体，所有轴上都有环绕链路，所以有 9e10 的双向带宽可用。

1. 因为我们只沿一个轴聚集、另一个轴保持分片，实际上相当于沿 1 个轴聚集 $2BD / Y$ 字节。*如果只考虑沿 Y 轴的单个分片，沿 X 的 AllGather 看起来就是一次字节数为 1 / Y 的未分片 AllGather。* 由于 TPU v4p 的 ICI 双向带宽为 9e10 字节/秒，这将耗时 $2BD / (\text{9e10} \cdot Y) = 2 \cdot 1024 \cdot 4096 / (\text{9e10} \cdot 4) = 23 \mu s$。

2. 带宽是之前的两倍，但我们要 AllGather 完整数组，所以 `T = 2BD / (2 * W) = 2*1024*4096 / (2 * 9e10) = 46us`。这远高于 4us 的延迟下界（每跳 1us），所以没问题。

3. AllReduce 的代价是 AllGather 的两倍。每个分片大小为 $2BD / (X * Y)$，所以代价约为 $4BD / (X * Y * W)$，即大约 `4 * 1024 * 4096 / (16 * 9e10) = 11.6us`。

*趣味知识：* 第 (1) 和第 (2) 问其实并非最优，因为数组还沿未被使用的 Z 轴复制，我们可以利用那些闲置链路：先免费地重新分片 $[B_X, D_Y] \to [B_{XZ}, D_Y]$（每台设备只需丢弃自己分片的一部分），然后执行 $$\text{AllGather}_{XZ}$$（或 $$\text{AllGather}_{XYZ}$$），在更多轴上聚集的同时到达相同的最终状态。这把第 (1) 问缩短到 11.5us、第 (2) 问缩短到 31us——实践中你只需一开始就把数组分片到更多轴上就能获得这一收益，这也是要尽可能细粒度分片数组的原因之一。

</details>

**问题 3 [延迟受限的 AllGather]**：假设我们要执行 $\text{AllGather}_X([B_X])$，但 $B$ 非常小（比如 128）。在网格为 `Mesh({'X': 4, 'Y': 4, 'Z': 4})` 的 TPU v4p 4x4x4 切片上、bfloat16 下，这应该耗时多久？*提示：你很可能处于延迟受限区间。*

<details class="answer-box" markdown="1">
<summary>点击这里查看答案！</summary>

我们的 bfloat16 数组总共只有 256 字节，每台设备只有 64 字节。由于 TPU v4p 上大小为 4 的轴有环绕链路，我们可以沿两个方向发送数组。在 `4.5e10` 的单向带宽下，每跳大约只需 `64 / 4.5e10 ~ 0`，所以我们肯定处于延迟受限区间。数一下跳数：只需 2 跳就能完成整个聚集，所以大约 2us 是一个不错的估计。

</details>

**问题 4 [矩阵乘法策略]**：要执行 $X[B, D] \cdot_D Y[D_X, F] \to Z[B, F]$，本节告诉你先执行 $\text{AllGather}_X(Y[D_X, F])$，再相乘完全复制的矩阵（情况 2，*策略 1*）。另一种做法是像 $X[B, D_X] \cdot_D Y[D_X, F] \to Z[B, F] \\{U_X\\}$ 那样相乘本地分片（情况 3，*策略 2*），然后执行 $\text{AllReduce}_X(Z[B, F] \\{ U_X\\})$。这两种做法各需要多少 FLOPs 和通信？哪种更好，为什么？

<details class="answer-box" markdown="1">
<summary>点击这里查看答案！</summary>

先从基线（*策略 1*）开始。如前所示，AllGather 的代价是 $2DF / W_\text{ici}$。拿到完全复制的数组后，总计算时间为 $2BDF / C$（其中 $C$ 是加速器的 FLOPs/s，因为每块 TPU 做相同的 FLOPs）。于是有

$$T_\text{total (Strategy 1)} = \max\left(\frac{2BDF}{C}, \frac{2DF}{W_\text{ici}}\right)$$

相比之下，新策略（策略 2）对 $2BF$ 字节做 AllReduce，代价为 $4BF / W_\text{ici}$，但 FLOPs 只有原来的 $1 / X$（因为计算被分片了）。这意味着我们做 $2\cdot B\cdot D\cdot F / X$ 次 FLOPs，而随后的 AllReduce 在 bfloat16 下通信 $$2 \cdot 2 \cdot B \cdot F$$ 字节。因此，*策略 2*（不做 AllGather，只在之后做一次 AllReduce）的总时间大约为

$$T_\text{total} = \max\left(\frac{2BDF}{X \cdot C}, \frac{4BF}{W_\text{ici}}\right)$$

问题是：*这两者哪个更大？* 我们用 TPU v5p，其 $C / W_\text{ici}$ 为 `4.59e14 / 1.8e11 = 2550`。当 $D / (X \cdot C) > 2 / W_\text{ici}$，即 $D / 2X > C / W_\text{ici} \approx 2550 \rightarrow X < D / (2 * 2550)$ 时，策略 (2) 是计算受限的。我们可以合理预期 $D \approx 8k$，这意味着大致 $X < 2$，这不太可能——所以策略 2 基本上总是通信受限。对于基线（策略 1），当 $$B < C / W_\text{ici} = 2550$$ 时我们通信受限，这经常成立但并非总是。

所以若 $B < 2550$，两种情况都通信受限，此时有

$$T_\text{comms for Strategy 2} < T_\text{comms for Strategy 1} \Leftrightarrow \frac{4BF}{W_\text{ici}} < \frac{2DF}{W_\text{ici}}$$

当 $D > 2B$（其中 $2B < 5100$）时成立。这经常为真，所以当批很小时策略 2 有时更好。当批很大（$B > 2550$）时，有

$$T_\text{comms for Strategy 2} < T_\text{math for Strategy 1} \Leftrightarrow \frac{4BF}{W_\text{ici}} < \frac{2BDF}{C}$$

当 $2 / W_\text{ici} < D / C$，即 $D > 2 * 2550 = 5100$ 时成立，这对大模型通常成立。所以除非 $D$ 很小，这种替代策略对大模型通常更好。

*为什么我们不总是这么做？* 嗯，实践中我们有时确实会这么做，但矩阵乘法的某个输入的收缩维度沿另一个输入未被分片的轴分片，这种情况通常很少见。例如，如果我们做 FSDP（见[第 5 节](training-zh.html)的解释），我们会沿数据维度分片参数，但激活_同样会沿数据维度分片_。所以从这个意义上说，这种情形并不常见。

</details>

**问题 5 [最低延迟]**：假设我想在 TPU v4p 4x4x4 上以尽可能低的延迟做矩阵乘法 $A[I, J] \cdot_J B[J, K] \to C[I, K]$。假设输入可以任意分片，但结果必须完全复制。我的输入应该如何分片？总 FLOPs 时间和通信时间是多少？

<details class="answer-box" markdown="1">
<summary>点击这里查看（部分）答案！</summary>

我们这里不给出完整答案，但先描述四种最可能的选项：

1. $A[I_{XYZ}, J] \cdot B[J, K]$ + 末尾 AG
2. $A[I, J] \cdot B[J, K_{XYZ}]$ + 末尾 AG
3. $A[I, J_{XYZ}] \cdot B[J_{XYZ}, K]$ + 末尾 AR
4. $A[I, J] \cdot B[J, K]$（完全复制）

我们也可以考虑把不同的轴沿不同的网格轴分片，但那不太可能改变最终成本。除 (4) 之外，每块 TPU 的总 FLOPs 都相同，但各自的通信不同。于是我们只需计算每种方案的通信成本，看哪个最低。简而言之，(1) 和 (2) 一样好。

</details>

**问题 6：** 假设我们想在 TPU v5e 4x4 上执行 $A[I_X, J_Y] \cdot_J B[J_Y, K] \to C[I_X, K]$。我们要执行什么通信？通信与计算各花多少时间？

* 那 $A[I_X, J] \cdot_J B[J_X, K_Y] \to C[I_X, K_Y]$ 呢？这是训练中最标准的设置，我们组合了数据并行、张量并行和 ZeRO 分片。
* 那 $A[I_X, J] \cdot_J B[J, K_Y] \to C[I_X, K_Y]$ 呢？这是推理的标准设置，我们做纯张量并行（+数据并行）。

**问题 7：** 一个典型的 Transformer 块有两个矩阵 $W_\text{in}[D, F]$ 和 $W_\text{out}[F, D]$，其中 $F \gg D$。设批大小为 B，则完整的块为 $In[B, D] \cdot W_\text{in}[D, F] \cdot W_\text{out}[F, D]$。我们取 $D=8192$、$F=32768$、$B=128$，并假设一切都在 bfloat16 下。假设我们运行在 TPU v5e 2x2 切片上，但假装每块 TPU 只有 300MB 空闲内存。In、$W_\text{in}$、$W_\text{out}$ 和 Out 应该如何分片，才能在不超出内存限制的同时最小化总时间？通信和 FLOPs 各花多少时间？*提示：最终输出不必完全复制，但它的分片应与输入相同，这样这个"层"才能重复执行。*

<details class="answer-box" markdown="1">
<summary>点击这里查看（部分）答案！</summary>

先考虑内存。两个大矩阵各占 `2 * 8192 * 32768 = 536MB`。激活 `In` 的大小为 `2 * 128 * 8192 = 2MB`（小到不用担心）。由于每台设备只有 300MB 空闲内存，我们显然需要对矩阵乘法分片。

1. $In[B_X, D] * W_\text{in}[D_{XY}, F] * W_\text{out}[F, D_{XY}] \rightarrow Out[B_X, D]$（这通常称为 FSDP）
2. $In[B, D_{XY}] * W_\text{in}[D, F_{XY}] * W_\text{out}[F_{XY}, D] \rightarrow Out[B, D_{XY}]$（这称为张量并行）

第一种相当糟糕，因为我们需要先 AllGather 大权重或激活。第二种需要在开头做一次 AllGather、在结尾做一次 ReduceScatter（比 AllReduce 便宜）。剩下的数学计算就留作练习了。

</details>

**问题 8 [挑战]**：以上面的简短代码片段为模板，分配一个分片数组，并用 pmap 或 shard_map 对 4 个主要通信原语（AllGather、AllReduce、ReduceScatter 和 AllToAll）分别做基准测试。你会用到 `jax.lax.all_gather`、`jax.lax.psum`、`jax.lax.psum_scatter` 和 `jax.lax.all_to_all`。你理解这些函数的语义吗？它们各耗时多久？

**问题 9 [分片矩阵乘法的另一种策略？]**：[上文](#case-2-one-multiplicand-has-a-sharded-contracting-dimension)我们声称，当矩阵乘法只有一个输入沿其收缩维度分片时，应该 AllGather 那个分片矩阵，然后在本地执行所得的收缩。你可能想到的另一种策略是：先执行分片矩阵乘法，然后 AllReduce 结果（就好像两个输入都沿收缩维度分片一样），即通过以下步骤实现 $A[I, J_X] *_J B[J, K] \to C[I, K]$：

1. $C[I, K] \\{ U_X \\} = A[I, J_X] \cdot B[J_X, K]$
2. $C[I, K] = \text{AllReduce}(C[I, K] \\{ U_X\\})$

回答以下问题：

1. 针对矩阵 $A[N, M]$ 和 $B[M, K]$ 显式写出这个算法，用索引精确表明什么计算在哪台设备上完成。假设 $A$ 以 $A[N, M_X]$ 的形式分片到 ND 台设备上，且你希望输出在所有设备上复制。
2. 现在假设你可以接受最终结果不在每台设备上复制，而是分片（沿 N 或 K 维度均可）。上面的算法会如何变化？
3. 只看上述策略（第 2 问，而非第 1 问）的通信成本，它与"先 AllGather A 再做矩阵乘法"的算法的通信成本相比如何？

<details class="answer-box" markdown="1">
<summary>点击这里查看答案！</summary>

1. 先计算外积，把结果存入 $$O[N, K]: o_{kj} = \sum_i a_{ki} b_{ij}$$。注意重复的索引并不是被收缩的那个，因为我们做的是外积。这里的求和遍历当前所用设备上存储的那组 i 值。举例来说，若收缩轴大小为 16、有 4 台设备，则在设备 0 上 i 遍历 {0, 1, 2, 3}；设备 1 上 i 遍历 {4, 5, 6, 7}；设备 2 上 i 遍历 {8, 9, 10, 11}；设备 3 上 i 遍历 {12, 13, 14, 15}。然后对各设备上 $O[N, K]$ 的部分和做 AllReduce，得到完整的 $O[N, K]$。
2. 第 2 步可以不做 AllReduce，而用更便宜的 ReduceScatter，沿任一轴均可：$[N, K] \\{ U_X \\} \to [N_X, K]$ 或 $[N, K] \\{ U_X \\} \to [N, K_X]$。
3. 如正文所述，（吞吐量受限时）AllGather 的代价与 ReduceScatter 相同，都只由所处理完整矩阵的大小决定。所以在"先聚集再乘法"的算法中，代价按 $NM$ 缩放（因为我们 $\text{AllGather}$ 的是 $A$）；在"先乘法再 reduce-scatter"的算法中，代价按 NK 缩放（因为我们 reduce-scatter 的是 $O$）。因此两种算法的通信成本之比为 `M/K`。

</details>

**问题 10：AllToAll 的乐趣：** 上面的表格指出，（在吞吐量受限区间）执行 AllToAll 的时间比执行 AllGather 或 ReduceScatter 低 4 倍。本题中我们将看到这个 4 倍因子从何而来，并看看如果只有单向 ICI 链路而非双向 ICI 链路，这个因子会如何变化。

1. 先从单向情形开始。想象环拓扑上有 *D* 台设备，我们想对一个 N x N 矩阵 $A[I_X, J]$ 做 AllGather 或 ReduceScatter（为简单起见设 $D$ 整除 $N$）。描述这两个集合操作涉及的通信，并计算整个算法期间跨**单条** ICI 链路传输的标量（浮点数或整数）总数。
2. 现在考虑 AllToAll，仍是单向 ICI 情形。这种情况下算法与 all-gather 情形有何不同？计算该算法中跨单条 ICI 链路传输的标量数。
3. 你应该会发现第 (1) 问与第 (2) 问答案之比是个漂亮的数字。用简单的语言解释这个因子从何而来。
4. 现在加入双向通信。这对 all-gather 情形所需的总时间有何影响？
5. 加入双向通信对 AllToAll 情形所需的总时间有何影响？
6. 现在简单地解释双向环上 AllGather 时间与 AllToAll 时间之比。

<details class="answer-box" markdown="1">
<summary>点击这里查看答案！</summary>

(1) **解答：** 过程很简单：算法的每一步中，每台设备把矩阵的一个单分片"条带"（总大小为 $$\frac{N}{D} \times N$$ 个元素）发给最近的邻居。这会发生 $$D-1$$ 次，因为每个分片都需要被传送到除其起始设备外的所有设备。所以总共每台设备传输 $$\frac{N^2(D-1)}{D}$$ 个标量，也就是流过单条 ICI 链路的量。

**答案：** $$N^2 (1-\frac{1}{D})$$，当 $$D >> 1$$ 时就是 $$N^2$$。

(2) **解答：** 从通信的角度看，AllToAll 与 AllGather 的关键区别在于：AllToAll 中，某台设备上的整个分片不必被传送到所有其他设备。想象某台设备（称为设备 0）上存储的分片是 $$[A, B, C, D]$$（这里 A、B、C、D 是矩阵，我们假想一个 4 台设备的环用于说明）。矩阵 $$A$$ 不需要传去任何地方；矩阵 $$B$$ 最终要到设备 1；矩阵 $$C$$ 到设备 2；矩阵 $$D$$ 到设备 3。于是算法第一步，我们把 $$B$$、$$C$$、$$D$$ 发给设备 1；下一步，设备 1 把 $$C$$ 和 $$D$$ 继续发给设备 2；最后一步，设备 2 只把 $$D$$ 发给设备 3。这种情况下传输的参数总数为 $$(\text{size of A/B/C/D}) * (3 + 2 + 1)$$。A/B/C/D 的大小（现在考虑一般情形）为 $$\frac{N^2}{D^2}$$，而一般情形下 $$(3 + 2 + 1)$$ 这一项变为 $$((D-1) + (D-2) + … + 1)$$，即 $$\frac{(D)(D-1)}{2}$$。所以跨单条 ICI 链路传输的总字节数为 $$\frac{N^2(D-1)}{D \times 2}$$。

**答案：** $$\frac{N^2}{2}(1-\frac{1}{D})$$，当 $$D >> 1$$ 时就是 $$\frac{N^2}{2}$$。

(3) **解答：** 这个因子就是 $$\frac{1}{2}$$，即在单向环拓扑上，AllToAll 的代价是 all-gather/ReduceScatter 的一半。回看上面的推导，这最终源于：all-gather 情形中，我们每次都传输同样大小的块，共 $$(D-1)$$ 次，即求和 $$ \text{tiny block size} * (D + D + D + … + D)$$；而 AllToAll 情形中，我们求的是 $$\text{tiny block size} * (D + D-1 + D-2 + … + 1)$$。因此这个 2 倍因子本质上来自 $$1 + 2 + \ldots + n = n(n+1)/2$$。

(4) **解答**：现在任何一条链路需要承载的标量总数减少到原来的 1/2，因为在双向环中，每个"分片条带"可以同时沿两个方向发送。

(5) **解答**：这种情况下，相比单向情形我们赢得了 4 倍。最容易看清这一点的方式是考察单个分片条带中每个大小为 $$(N^2/D^2)$$ 的块的命运，比如源自设备 0 的那个条带。不再像单向情形那样把一个块传 D-1 的距离、另一个块传 D-2 的距离……一直到 1，我们现在把条带分成向右或向左移动的块，最大移动距离为 floor(D/2)。于是对应的求和变为 $$D/2 + D/2 - 1 + D/2 - 2 + … = D/2 \cdot (D/2+1)/2$$，在 $$D$$ 很大时极限为 $$D^2/8$$。与单向情形的 $$D^2/2$$ 相比，可见我们赢得了 4 倍。

(6) **解答：** 在单向环中，我们已经看到 AllToAll 的时间比 all-gather 快一倍；这源于我们不必把完整条带发给每一台设备。接着加入双向性后，我们看到 AllToAll 获得 4 倍收益，而 all-gather 只获得 2 倍收益。把这些比率合在一起，就得到了我们所求的 4 倍因子。

</details>

<h3 markdown="1" class="next-section">第 3 部分到此结束！第 4 部分（关于 Transformer 的数学）请点击[这里](transformers-zh.html)！</h3>


[^1]: 值得注意的是，我们也可能为了速度而选择并行。即使更少的芯片就能装下模型，扩展到更多芯片也只是给我们更多 FLOPs/s。例如在推理时，我们有时能装进更小的拓扑，却仍选择扩展到更大的拓扑以降低延迟。同样，训练时我们经常扩展到更多芯片以缩短单步时间。

[^2]: GPU 上的 AllGather 也可以这样工作：把一个节点内的 GPU 组成一个环，按那个（任意）顺序传递数据块。

[^3]: 分子中的 2 倍因子来自我们使用双向带宽这一事实：每个方向发送 $V / X$，总共 $2V / X$。

[^4]: 严格来说是 $\lfloor X / 2 \rfloor$

[^5]: 对于偶数大小的双向环，每台设备向右发送 $(N/2 + (N/2-1) + … + 1)$ 个块、向左发送 $((N/2-1) + … + 1)$ 个块 $= 0.5 \cdot (N / 2) \cdot (N/2 + 1) + 0.5 \cdot (N / 2) \cdot (N/2 - 1) = N^2/4$。每个块（即分片的分片）的大小为 $\text{bytes} / N^2$，所以每设备成本为 $(\text{bytes} / N^2) \cdot N^2 / 4 = \text{bytes} / 4$。由于总带宽随设备数扩展，这一结果在所有设备上同样成立。
