## 我们所说的"扩展"是什么意思？ {#what-do-we-mean-by-scaling}

"模型扩展"的目标是：在增加用于训练或推理的芯片数量的同时，吞吐量能够获得成比例的线性增长（我们称之为*强扩展*）。单芯片上的性能取决于内存带宽与 FLOPs 之间的权衡，而集群层面的性能则取决于能否把芯片间通信与有效 FLOPs 重叠起来，从而将其隐藏。这并不简单，因为增加芯片数量会加重通信负载，同时减少每台设备上可用来隐藏通信的计算量。正如我们在[第 3 部分](sharding-zh.html)中看到的，分片的矩阵乘法往往需要昂贵的 AllGather 或 ReduceScatter，它们会阻塞 TPU 执行有效计算。本节的目标就是弄清楚这些通信何时会变得*过于昂贵*。

在本节中，我们将讨论四种常见的并行方案：（纯）**数据并行、完全分片数据并行**（FSDP / ZeRO 分片）、**张量并行**（也称模型并行），以及（简要介绍的）**流水线并行**。对每一种方案，我们都会展示它带来的通信开销，以及这一开销在什么点上开始成为计算开销的瓶颈。[^1] 在本节中，你可以只关注芯片间通信开销，因为只要单芯片批大小足够大，从 HBM 到 MXU 的数据传输就已经与计算重叠了。

我们将在全节使用以下记号来简化计算。

| 记号 | 含义（模型参数）                                             |
| :------- | :--------------------------------------------------------------------- |
| D        | **d**<sub>model</sub>（隐藏维度/残差流维度）      |
| F        | **d**<sub>ff</sub>（前馈维度）                        |
| B        | 批维度（批中的 token（词元）数；是总数，而非每设备数） |
| T        | 序列长度                                                        |
| L        | 模型的层数                                          |

| 记号 | 含义（硬件特性）                                                                 |
| :------- | :------------------------------------------------------------------------------------------------ |
| C        | 每芯片 FLOPS/s                                                                                  |
| W        | 网络带宽（双向，常带下标，如 $W_{\text{ici}}$ 或 $W_{\text{dcn}}$） |
| X        | 沿网格轴 X 的芯片数                                                                 |
| Y        | 沿另一条网格轴（记为 Y）的芯片数                                           |
| Z        | 沿第三条网格轴（记为 Z）的芯片数                                                |

为简单起见，**我们将把 Transformer 近似为一叠 MLP 块**——正如我们在[第 4 部分](transformers-zh.html)中看到的，对较大的模型来说，注意力在 FLOPs 中所占比例相对较小。我们还将忽略门控矩阵乘法，于是每一层就剩下如下简单结构：

![](assets/img/transformer-layer.png)

*图：一个简化的 Transformer 层。我们把每个 FFW 块看作两个矩阵的堆叠：<b>W<sub>in</sub></b>：<code>bf16[D, F]</code>（上投影）和 <b>W<sub>out</sub></b>：<code>bf16[F, D]</code>（下投影），输入为 <b>In</b>：<code>bf16[B, D]</code>。*

<details class="answer-box" markdown="1">
<summary>这是我们这个小 Transformer 在没有任何并行时的完整算法。</summary>

<div markdown="1" class="algorithm">

**前向传播：** 需要计算 Loss[B]

1.  Tmp[B, F] = In[B, D] *<sub>D</sub> W<sub>in</sub>[D, F]
2.  Out[B, D] = Tmp[B, F] *<sub>F</sub> W<sub>out</sub>[F, D]
3.  Loss[B] = ...

**反向传播：** 需要计算 dW<sub>out</sub>[F, D]、dW<sub>in</sub>[D, F]

1.  dOut[B, D] = ...
2.  dW<sub>out</sub>[F, D] = Tmp[B, F] *<sub>B</sub> dOut[B, D]
3.  dTmp[B, F] = dOut[B, D] *<sub>D</sub> W<sub>out</sub>[F, D]
4.  dW<sub>in</sub>[D, F] = In[B, D] *<sub>B</sub> dTmp[B, F]
5.  dIn[B, D] = dTmp[B, F] \*<sub>F</sub> W<sub>in</sub>[D, F] (*前序层需要用到*)

</div>

我们给出这个算法，是为了与后面加入通信的算法作对照。

</details>

下面是我们将讨论的 4 种并行方案。每种方案都可以由上图中 **In**、**W<sub>in</sub>、W<sub>out</sub> 和 Out** 的一种分片方式唯一确定。

**1. 数据并行：** *激活沿批维度分片，参数和优化器状态在每台设备上复制。通信只发生在反向传播中。*

$$\text{In}[B_X, D] \cdot_D W_\text{in}[D, F] \cdot_F W_\text{out}[F, D] \rightarrow \text{Out}[B_X, D]$$

**2. 完全分片数据并行（FSDP 或 ZeRO-3）：** *激活沿批维度分片（与纯数据并行相同），参数沿同一网格轴分片，并在前向传播使用之前即时 AllGather。优化器状态也沿批维度分片。减少重复占用的内存。*

$$\text{In}[B_X, D] \cdot_D W_\text{in}[D_X, F] \cdot_F W_\text{out}[F, D_X] \rightarrow \text{Out}[B_X, D]$$

**3. 张量并行（也称 Megatron 分片或模型并行）：** *激活沿 D（$d_\text{model}$）分片，参数沿 F（$d_{ff}$）分片。在每个块前后分别对激活做 AllGather 和 ReduceScatter。可与 FSDP 兼容。*

$$\text{In}[B, D_Y] \cdot_D W_\text{in}[D, F_Y] \cdot_F W_\text{out}[F_Y, D] \rightarrow \text{Out}[B, D_Y]$$

**4. 流水线并行：** *权重沿层维度分片，激活被切成微批并沿层维度滚动传递。流水线各阶段之间的通信极少（只是把激活跨单跳搬运一下）。滥用一下记号：*

$$\text{In}[L_Z, B, D][i] \cdot_D W_\text{in}[L_Z, D, F][i] \cdot_F W_\text{out}[L_Z, F, D][i] \rightarrow \text{Out}[L_Z, B, D][i]$$

### 数据并行 {#data-parallelism}

**语法：** $$\text{In}[B_X, D] \cdot_D W_\text{in}[D, F] \cdot_F W_\text{out}[F, D] \rightarrow \text{Out}[B_X, D]$$

当你的模型哪怕批大小很小（>240 个 token，以保证计算受限）也能装进单块芯片时，**你应当始终使用简单的数据并行。** 纯数据并行把我们的激活切分到任意数量的 TPU 上，只要 TPU 数量小于批大小即可。前向传播不涉及任何通信，但在每一步结束时，**每块 TPU 都会对其本地梯度执行一次 AllReduce，在更新参数之前完成同步。**

![](assets/img/data-parallelism.png)

*图：纯数据并行（前向传播）示意图。我们的激活（左）沿批维度完全分片，而权重完全复制，因此每块 TPU 都持有一份完全相同的权重副本。这意味着权重的总内存占用增加了 N 倍，但前向传播不需要任何通信。*

<details class="answer-box" markdown="1">
<summary>这是前向与反向传播的完整算法。为了紧凑起见，我们滥用记号，把 dL/dOut 写作 dOut。</summary>

<div markdown="1" class="algorithm">

**纯数据并行算法：**

**前向传播：** 需要计算 Loss[B<sub>X</sub>]

1.  Tmp[B<sub>X</sub>, F] = In[B<sub>X</sub>, D] \*<sub>D</sub> W<sub>in</sub>[D, F]
2.  Out[B<sub>X</sub>, D] = Tmp[B<sub>X</sub>, F] \*<sub>F</sub> W<sub>out</sub>[F, D]
3.  Loss[B<sub>X</sub>] = ...

**反向传播：** 需要计算 dW<sub>out</sub>[F, D]、dW<sub>in</sub>[D, F]

1.  dOut[B<sub>X</sub>, D] = ...
2.  dW<sub>out</sub>[F, D] {U<sub>X</sub>} = Tmp[B<sub>X</sub>, F] \*<sub>B</sub> dOut[B<sub>X</sub>, D]
3.  dW<sub>out</sub>[F, D] = **AllReduce**(dW<sub>out</sub>[F, D] {U<sub>X</sub>}) (*不在关键路径上，可异步执行*)
4.  dTmp[B<sub>X</sub>, F] = dOut[B<sub>X</sub>, D] \*<sub>D</sub> W<sub>out</sub>[F, D]
5.  dW<sub>in</sub>[D, F] {U<sub>X</sub>} = In[B<sub>X</sub>, D] \*<sub>B</sub> dTmp[B<sub>X</sub>, F]
6.  dW<sub>in</sub>[D, F] = **AllReduce**(dW<sub>in</sub>[D, F] {U<sub>X</sub>}) (*不在关键路径上，可异步执行*)
7.  dIn[B<sub>X</sub>, D] = dTmp[B<sub>X</sub>, F] \*<sub>F</sub> W<sub>in</sub>[D, F] (*前序层需要用到*)

</div>

我们忽略损失函数的细节，并把 $\text{Tmp} = W_\text{in} \cdot \text{In}$ 作为简写。注意，尽管最终的损失是取平均的 **AllReduce**(Loss[B<sub>X</sub>])，我们只需要在反向传播中对权重梯度求平均时执行这次 AllReduce。

</details>

注意，前向传播没有任何通信——**通信全在反向传播中**！反向传播还有一个很好的性质：这些 AllReduce 不在"关键路径"上，也就是说每个 AllReduce 都可以在方便的时候执行，不会阻塞你执行后续操作。如果总通信开销超过总计算开销，它_仍然可能成为瓶颈_，但从实现的角度看要宽容得多。我们将会看到，模型/张量并行没有这个性质。

**为什么要这么做？** 纯数据并行通过把激活沿批维度切分来降低激活的内存压力，只要我们有更多芯片来切分批维度，就几乎可以任意增大批大小。尤其是在训练期间，激活往往主导我们的内存占用，这一点非常有帮助。

**为什么不这么做？** 纯数据并行完全无法降低模型参数或优化器状态带来的内存压力，这意味着在大规模训练有意义的模型时——参数加优化器状态装不进单块 TPU——纯数据并行很少有用。给个规模概念：如果我们用 bf16 存参数、fp32 存优化器状态并使用 Adam[^2] 来训练，能装下的最大模型有 $$\text{TPU memory} / 10$$ 个参数，所以例如在拥有 96GB HBM 的 TPUv5p 芯片上使用纯数据并行，这大约是 9B 参数。

<p markdown="1" class="takeaway">**要点**：使用 Adam 和纯数据并行能训练的最大模型满足 $$\text{num_params} = \text{HBM per device} / 10$$。对 TPU v5p 来说约为 9B 参数。[^3]</p>

*要让它在真实模型的训练中有用，我们至少需要对模型参数或优化器做部分分片。*

**我们何时会被通信卡住瓶颈？** 如上所见，每层有两次 AllReduce，每次大小为 $$2DF$$（对 bf16 权重而言）。数据并行什么时候会让我们通信受限？

如上表所示，令 $C$ = 每芯片 FLOPs，$W_{\text{ici}}$ = **双向**网络带宽，$X$ = 批被划分到的分片数[^4]。我们来计算执行相关矩阵乘法所需的时间 $$T_\text{math}$$，以及所需的通信时间 $$T_\text{comms}$$。由于这种并行方案在前向传播中不需要通信，我们只需为反向传播计算这些量。

*通信时间：* 由前面的章节我们知道，在 1D 网格上执行一次 AllReduce 所需的时间只取决于被 AllReduce 数组的总字节数和 ICI 带宽 $W_\text{ici}$；具体来说，AllReduce 时间为 $2 \cdot \text{total bytes} / W_\text{ici}$。由于我们需要对 $W_\text{in}$ 和 $W_\text{out}$ 都做 AllReduce，每层有 2 次 AllReduce。每次 AllReduce 针对一个权重矩阵，即一个含 $DF$ 个参数的数组，也就是 $2DF$ 字节。综合起来，单层中 AllReduce 的总时间为

$$\begin{align}
T_\text{comms} &= \frac{2 \cdot 2 \cdot 2 \cdot D \cdot F}{W_\text{ici}}. \\
\end{align}$$

*矩阵乘法时间：* 每层在前向传播中包含两次矩阵乘法，在反向传播中则是四次，每次需要 $2(B/X)DF$ FLOPs。因此，对反向传播中的单层，我们有

$$\begin{align}
T_\text{math} &= \frac{2 \cdot 2 \cdot 2 \cdot B \cdot D \cdot F}{X \cdot C} \\
\end{align}$$

由于我们做了重叠，每层的总时间是这两个量的最大值：

$$\begin{aligned}
T &\approx \max(\frac{8 \cdot B \cdot D \cdot F}{X \cdot C}, \frac{8 \cdot D \cdot F}{W_\text{ici}}) \\
T &\approx 8 \cdot D \cdot F \cdot \max(\frac{B}{X \cdot C}, \frac{1}{W_\text{ici}})
\end{aligned}$$

当 $$T_\text{math}/T_\text{comms} > 1$$ 时我们计算受限，也就是当

$$\begin{align}
\frac{B}{X} > \frac{C}{W_\text{ici}}.
\end{align}$$

结论是：要在数据并行下保持计算受限，我们需要每设备批大小 $$B / X$$ 超过 ICI 运算强度 $C / W_\text{ici}$。这归根结底是因为计算时间随每设备批大小缩放，而通信时间与这个量无关（因为我们传输的是模型权重）。注意 $B/X > C/W_\text{ici}$ 这个条件与单设备计算受限规则 $B > 240$ 的相似之处；在那种情形下，规则同样源于计算时间随批大小缩放，而数据传输量（在 $B \ll F, D$ 的区间内）与批大小无关这一事实。

我们代入一些真实数字来获得规模概念。对 TPUv5p，在 ICI 上做 1D 数据并行时 `C=4.6e14`、`W=2 * 9e10`，所以**每芯片批大小必须至少为 2,550 才能避免通信受限**。由于我们可以在多个轴上做数据并行，如果把 TPUv5p pod 的全部三个轴都用于纯数据并行，带宽 $W_\text{ici}$ 就变为 3 倍，每 TPU 批大小可以降到仅 BS=850，即整个 pod（8960 块芯片）每批 760 万 token！**这告诉我们，纯数据并行其实相当难成为瓶颈！**

<p markdown="1" class="takeaway">**注 [上下文并行]：** 在本节中，$B$ 始终指以 **token 计**的总批大小。但显然，我们的批由许多不同的序列组成，那这是怎么回事呢？就 MLP 而言，**token 就是 token**！它们属于同一序列还是两个不同序列并不重要。所以我们基本上可以随意地在批维度和序列维度上同时做数据并行：我们称之为上下文并行或序列并行，但你可以把它看作只是另一种数据并行。注意力比 MLP 更棘手，因为我们要做一些跨 token 的计算，但这可以通过在注意力期间聚合 KV 或 Q，并小心地把 FLOPs 与通信重叠来处理（通常使用一种叫"环注意力"（ring attention）的技术）。在本节中，我们将完全忽略序列维度，并假定存在某种程度的批并行或序列并行。</p>

**关于多网格轴的说明：** 我们应当快速说明多个轴如何影响可用带宽。当一种并行策略使用多个网格轴时，我们会获得更多带宽。

* **定义：** $M_X$（$M_Y$、$M_Z$ 等）是某种并行策略所跨越的硬件网格轴数。
* **效果（带宽受限）：** 使用 $M$ 个轴可提供（$\approx M$ 倍）聚合链路带宽，因此集合通信时间按 $\propto 1/M_X$ 缩放。

### 完全分片数据并行（FSDP） {#fully-sharded-data-parallelism-fsdp}

**语法：** $$\text{In}[B_X, D] \cdot_D W_\text{in}[D_X, F] \cdot_F W_\text{out}[F, D_X] \rightarrow \text{Out}[B_X, D]$$

完全分片数据并行（常称 FSDP 或 ZeRO 分片<sup class="cite-ref"><a href="#ref-1">[1]</a></sup>）把模型优化器状态和权重切分到各数据并行分片上，并按需高效地聚合与散布它们。**与纯数据并行相比，FSDP 大幅降低每设备内存占用，并节省反向传播的 FLOPs，而额外开销极小。**

![](assets/img/fsdp.png)

*图：FSDP 把 Win 的收缩维度和 Wout 的输出维度沿数据维度分片。这减少了内存，但（根据第 3 部分）要求我们在执行矩阵乘法之前先聚合 W 的权重。注意激活（左）<i>没有沿收缩维度分片</i>，正是这一点迫使我们做聚合。<b>注意我们的权重优化器状态同样沿收缩维度分片。</b>*

你应该还记得（来自[第 3 部分](sharding-zh.html)），一次 AllReduce 可以分解为一次 AllGather 加一次 ReduceScatter。这意味着，我们可以不做标准数据并行中完整的梯度 AllReduce，而是把权重和优化器状态切分到各芯片上，在前向传播中逐层 AllGather 它们，并在反向传播中对权重做 ReduceScatter，且不产生额外开销。

<details class="answer-box" markdown="1">
<summary>这是 FSDP 的完整算法。</summary>

<div markdown="1" class="algorithm">

**完全分片数据并行（FSDP）：**

**前向传播：** 需要计算 Loss[B<sub>X</sub>]

1.  W<sub>in</sub>[D, F] = **AllGather**(W<sub>in</sub>[D<sub>X</sub>, F]) (*不在关键路径上，可在上一层期间执行*)
2.  Tmp[B<sub>X</sub>, F] = In[B<sub>X</sub>, D] \*<sub>D</sub> W<sub>in</sub>[D, F] (*现在可以丢弃 W<sub>in</sub>[D, F]*)
3.  W<sub>out</sub>[F, D] = **AllGather**(W<sub>out</sub>[F, D<sub>X</sub>]) (*不在关键路径上，可在上一层期间执行*)
4.  Out[B<sub>X</sub>, D] = Tmp[B<sub>X</sub>, F] \*<sub>F</sub> W<sub>out</sub>[F, D]
5.  Loss[B<sub>X</sub>] = ...

**反向传播：** 需要计算 dW<sub>out</sub>[F, D<sub>X</sub>]、dW<sub>in</sub>[D<sub>X</sub>, F]

1.  dOut[B<sub>X</sub>, D] = ...
2.  dW<sub>out</sub>[F, D] {U<sub>X</sub>} = Tmp[B<sub>X</sub>, F] \*<sub>B</sub> dOut[B<sub>X</sub>, D]
3.  dW<sub>out</sub>[F, D<sub>X</sub>] = **ReduceScatter**(dW<sub>out</sub>[F, D] {U<sub>X</sub>}) (*不在关键路径上，可异步执行*)
4.  W<sub>out</sub>[F, D] = **AllGather**(W<sub>out</sub>[F, D<sub>X</sub>]) (*可以提前执行*)
5.  dTmp[B<sub>X</sub>, F] = dOut[B<sub>X</sub>, D] \*<sub>D</sub> W<sub>out</sub>[F, D] *(这里可以丢弃 W<sub>out</sub>[F, D])*
6.  dW<sub>in</sub>[D,F] {U<sub>X</sub>} = In[B<sub>X</sub>, D] \*<sub>B</sub> dTmp[B<sub>X</sub>, F]
7.  dW<sub>in</sub>[D<sub>X</sub>, F] = **ReduceScatter**(dW<sub>in</sub>[D, F] {U<sub>X</sub>}) *(不在关键路径上，可异步执行)*
8.  W<sub>in</sub>[D, F] = **AllGather**(W<sub>in</sub>[D<sub>X</sub>, F]) (*可以提前执行*)
9.  dIn[B<sub>X</sub>, D] = dTmp[B<sub>X</sub>, F] \*<sub>F</sub> W<sub>in</sub>[D, F] (*前序层需要用到) (这里可以丢弃 W<sub>in</sub>[D, F]*)

</div>

</details>

这也被称为"ZeRO 分片"，来自"零冗余优化器"（Zero Redundancy Optimizer），因为我们不执行任何不必要的计算，也不存储任何不必要的状态。ZeRO-{1,2,3} 分别指以这种方式对优化器状态、梯度和权重进行分片。由于三者的通信开销相同[^5]，我们基本上可以总是采用 ZeRO-3 分片，即把参数、梯度和优化器状态都切分到一组设备上。

**我们为什么要这么做？** 标准数据并行包含大量重复工作。每块 TPU 都 AllReduce 完整的梯度，然后更新完整的优化器状态（所有 TPU 上做的工作完全相同），再更新参数（同样完全重复）。而采用 ZeRO 分片（对梯度/优化器状态分片）时，你可以不做 AllReduce，而是对梯度做 ReduceScatter，只更新自己那一份优化器状态分片，更新一份参数分片，然后在前向传播需要时再 AllGather 参数。

**我们何时会被通信卡住瓶颈？** 我们的相对 FLOPs 与通信开销和纯数据并行完全相同，因为反向传播中的每次 AllReduce 都变成了一次 AllGather + ReduceScatter。回想一下，AllReduce 就是由一次 AllGather 和一次 ReduceScatter 实现的，二者各占一半开销。这里我们对前向传播建模，因为它的 FLOPs 与通信之比和反向传播相同：

$$\begin{aligned}
T_\text{math} &= \frac{2 \cdot 2 \cdot B \cdot D \cdot F}{X \cdot C} \\
T_\text{comms} &= \frac{2 \cdot 2 \cdot D \cdot F}{W_\text{ici}} \\
T &\approx \max\left(\frac{4 \cdot B \cdot D \cdot F}{X \cdot C}, \frac{4 \cdot D \cdot F}{W_\text{ici}}\right) \\
T &\approx 4 \cdot D \cdot F \cdot \max\left(\frac{B}{X \cdot C}, \frac{1}{W_\text{ici}}\right)
\end{aligned}$$

因此，与纯数据并行一样，当 $$B / X > C / W_\text{ici}$$ 时我们计算受限，即每设备批大小 $B/X$ 超过"ICI 运算强度" $C/W_\text{ici}$（对 v5p 为 `4.59e14 / 1.8e11 = 2550`）。这对我们非常有利，因为这意味着：只要每设备批大小大到足以让纯数据并行计算受限，我们就可以——无需担心离开计算受限区间——直接升级到 FSDP，为自己省下海量的参数与优化器状态内存！尽管我们确实不得不在前向传播中加入通信，但这一开销无关紧要，因为它只是与前向传播的 FLOPs 重叠而已。

<p markdown="1" class="takeaway">**要点：** 在 TPUv5 上，当每设备批大小小于 $2550 / M_X$ 时，FSDP 和纯数据并行都会变得带宽受限，其中 $M_X$ 是网格轴数。</p>

例如，DeepSeek-V2（近期少有的公开了训练批大小信息的强模型之一）使用了约 4000 万 token 的批大小。**这允许我们扩展到大约 47,000 块芯片，约 5 个 TPUv5 pod，之后才会触及带宽上限。**

对 LLaMA-3 70B，其训练大约消耗 `6.3e24 (15e12 * 70e9 * 6)` FLOPs，我们可以把 1600 万 token 的批切分到大约 `16e6 / (2550 / 3) = 18,823` 块芯片上（约 2 个 8960 芯片的 pod），每块芯片以 `4.59e14` FLOPs 的 50% 峰值 FLOPs 利用率（常称 MFU）运行，**大约 17 天即可训练完成**。不错！但让我们看看如何做得更好。

<p markdown="1" class="takeaway">**关于临界批大小的说明**：有些反直觉的是，（在芯片数固定时）总批大小越小，我们反而越容易受通信瓶颈制约。只要批大小能不断增大，数据并行和 FSDP 就能让我们扩展到任意多的芯片！然而在实践中，随着批大小增大，训练的收益往往递减，因为梯度已经几乎没有噪声了。我们有时还会看到训练不稳定。因此，在"算力无限区间"里寻找最优分片方案的博弈，往往从一个由缩放定律确定的固定批大小和一个已知的（大）芯片数出发，然后设法找到一种划分方式，让这么小的批大小能摊到这么多芯片上。</p>

### 张量并行 {#tensor-parallelism}

**语法：** $$\text{In}[B, D_Y] \cdot_D W_\text{in}[D, F_Y] \cdot_F W_\text{out}[F_Y, D] \rightarrow \text{Out}[B, D_Y]$$（我们用 $$Y$$ 表示，以便之后与 FSDP 组合）

在完全分片数据并行的 AllReduce 中，我们在芯片间搬运的是权重。我们也可以对模型的前馈维度分片，并在层内搬运激活——这称为"1D 模型并行"或 Megatron 分片<sup class="cite-ref"><a href="#ref-2">[2]</a></sup>。这可以让每个 pod 的高效批大小变得更小。下图展示了以这种方式分片单个矩阵的例子：

![](assets/img/model-parallelism.png)

*图：基本张量并行的一个例子。由于我们只把激活沿 Y 分片（不像 FSDP 中沿 X 分片），我们在 X 上复制激活。用我们的标准语法表示，就是 <b>A</b>[B, D<sub>Y</sub>] * <b>B</b>[D, F<sub>Y</sub>] -> <b>C</b>[B, F<sub>Y</sub>]。由于我们只沿其中一个收缩维度分片，通常需要在矩阵乘法之前对激活 <b>A</b> 做 AllGather。*

如前所述，**In\[B, D<sub>Y</sub>\] \*<sub>D</sub> W<sub>in</sub>\[D, F<sub>Y</sub>\] \*<sub>F</sub> W<sub>out</sub>\[F<sub>Y</sub>, D\] \-\> Out\[B, D<sub>Y</sub>\] 意味着我们必须在第一个矩阵乘法之前聚合激活。当激活比权重小时，这比 ZeRO 分片更便宜。** 通常只有在加入一定程度的 ZeRO 分片（它会缩小聚合的数据量）时这才成立。这也是我们倾向于混用 ZeRO 分片与张量并行的原因之一。

<details class="answer-box" markdown="1">
<summary>这是张量并行的算法！</summary>

<div markdown="1" class="algorithm">

**张量并行：**

**前向传播：** 需要计算 Loss[B]

1.  In[B, D] = **AllGather**(In[B, D<sub>Y</sub>]) *(在关键路径上)*
2.  Tmp[B, F<sub>Y</sub>] = In[B, D] \*<sub>D</sub> W<sub>in</sub>[D, F<sub>Y</sub>] *(未沿收缩维度分片，因此无通信)*
3.  Out[B, D] {U<sub>Y</sub>} = Tmp[B, F<sub>Y</sub>] \*<sub>F</sub> W<sub>out</sub>[F<sub>Y</sub>, D]
4.  Out[B, D<sub>Y</sub>] = **ReduceScatter**(Out[B, D] {U<sub>Y</sub>}) *(在关键路径上)*
5.  Loss[B] = ...

**反向传播：** 需要计算 dW<sub>out</sub>[F<sub>Y</sub>, D]、dW<sub>in</sub>[D, F<sub>Y</sub>]

1.  dOut[B, D<sub>Y</sub>] = ...
2.  dOut[B, D] = **AllGather**(dOut[B, D<sub>Y</sub>]) *(在关键路径上)*
3.  dW<sub>out</sub>[F<sub>Y</sub>, D] = Tmp[B, F<sub>Y</sub>] \*<sub>B</sub> dOut[B, D]
4.  dTmp[B, F<sub>Y</sub>] = dOut[B, D] \*<sub>D</sub> W<sub>out</sub>[F<sub>Y</sub>, D] *(这里可以丢弃 dOut[B, D])*
5.  In[B, D] = **AllGather**(In[B, D<sub>Y</sub>]) *(可通过与前向传播的步骤 (1) 共享来跳过)*
6.  dW<sub>in</sub>[D, F<sub>Y</sub>] = In[B, D] \*<sub>B</sub> dTmp[B, F<sub>Y</sub>]
7.  dIn[B, D] {U<sub>Y</sub>} = dTmp[B, F<sub>Y</sub>] \*<sub>F</sub> W<sub>in</sub>[D, F<sub>Y</sub>] *(前序层需要用到)*
8.  dIn[B, D<sub>Y</sub>] = **ReduceScatter**(dIn[B, D] {U<sub>Y</sub>}) *(在关键路径上)*

</div>

</details>

张量并行的一个妙处在于，它与我们 Transformer 前向传播中的两个矩阵配合得很好。朴素做法是在两个矩阵之后各做一次 AllReduce。但这里我们先做 **In[B, D<sub>Y</sub>] \* W<sub>in</sub>[D, F<sub>Y</sub>] -> Tmp[B, F<sub>Y</sub>]**，再做 **Tmp[B, F<sub>Y</sub>] \* W<sub>out</sub>[F<sub>Y</sub>, D] -> Out[B, D<sub>Y</sub>]**。这意味着我们在开头对 **In** 做 AllGather，在结尾对 **Out** 做 ReduceScatter，而不是做一次 AllReduce。

**这有多昂贵？** 我们只对前向传播建模——反向传播只是这里每个操作的转置。在 1D 张量并行中，我们在第一个矩阵乘法之前 AllGather 激活，在第二个之后 ReduceScatter 激活，每次发送两个字节（bf16）。我们来弄清楚何时会被通信卡住瓶颈。

$$\begin{align}
T_\text{math} & = \frac{4 \cdot B \cdot D \cdot F}{Y \cdot C} \\
T_\text{comms} & =
\frac{2 \cdot 2 \cdot (B \cdot D)}{W_\text{ici}}\\
\textnormal{T} & \approx \max \left(\frac{4 \cdot B \cdot D \cdot F}{Y \cdot C}, \frac{2 \cdot 2 \cdot (B \cdot D)}{W_\text{ici}}\right)
\end{align}$$

注意我们希望计算开销大于通信开销，于是得到：

$$\begin{align}
\frac{4 \cdot B \cdot D \cdot F}{Y \cdot C} > \frac{2 \cdot 2 \cdot (B \cdot D)}{W_\text{ici}}
\end{align}$$

$$\begin{align}
\frac{F}{Y \cdot C} > \frac{1}{W_\text{ici}}
\end{align}$$

$$\begin{align}
F > Y \cdot \frac{C}{W_\text{ici}}
\end{align}$$

因此举例来说，对 TPUv5p，bf16 下 $C / W_{ici} = 2550$，所以我们最多只能做到 $Y < F / 2550$ 的张量并行。当我们有多个 ICI 轴时，$T_\text{comms}$ 会缩小 $M_Y$ 倍，于是得到 $Y < M_Y \cdot F / 2550$。

<p markdown="1" class="takeaway">**要点**：当 $Y > M_Y \cdot F / 2550$ 时，张量并行变得通信受限。对大多数模型来说，这对应 8 到 16 路张量并行。</p>

**注意这不依赖于计算精度**，因为例如对 int8，在 TPUv5p 上 $$C_\text{int8} / W_{ici}$$ 是 $$5100$$ 而不是 $$2550$$，但通信量也减半，两个 2 倍因子恰好抵消。

**来看一些例子：**

* 在 TPUv5p 上训练 LLaMA 3-70B，$$D = 8192,$$ $$F \approx 30,000$$，我们可以从容地做 8 路张量并行，但做 16 路张量并行就会通信受限。8 路模型分片所需的 F 为 2 万。

* 对 Gemma 7B，$$F \approx 25k$$，所以做 10 路张量并行就会通信受限。这意味着我们大概可以做 8 路并仍然获得不错的性能。

### 组合 FSDP 与张量并行 {#combining-fsdp-and-tensor-parallelism}

**语法：** $$\text{In}[B_X, D_Y] \cdot_D W_\text{in}[D_X, F_Y] \cdot_F W_\text{out}[F_Y, D_X] \rightarrow \text{Out}[B_X, D_Y]$$

FSDP 与张量并行的妙处在于二者可以组合。通过沿两个轴同时分片 **W<sub>in</sub>** 和 **W<sub>out</sub>**，我们既省内存又省计算。由于我们把 B 沿 X 分片，模型并行的 AllGather 数据量变小了；又由于我们把 F 沿 Y 分片，FSDP 的通信开销也降低了。这意味着二者组合能让我们把有效批大小压得比前面看到的更低。

![](assets/img/mixed-fsdp-model-parallelism.png)

*图：FSDP 与张量并行组合的示意图。与其他情形不同，这里模型参数没有任何重复。*

<details class="answer-box" markdown="1">
<summary>这是混合 FSDP + 张量并行的完整算法。虽然通信不少，但由于我们把激活按批分片、把权重按张量分片得更多，所有 AllGather 和 ReduceScatter 都变小了！</summary>

<div markdown="1" class="algorithm">

**前向传播：** 需要计算 Loss[B]

1.  In[B<sub>X</sub>, D] = **AllGather**<sub>Y</sub>(In[B<sub>X</sub>, D<sub>Y</sub>]) *(在关键路径上)*
2.  W<sub>in</sub>[D, F<sub>Y</sub>] = **AllGather**<sub>X</sub>(W<sub>in</sub>[D<sub>X</sub>, F<sub>Y</sub>]) *(可以提前执行)*
3.  Tmp[B<sub>X</sub>, F<sub>Y</sub>] = In[B<sub>X</sub>, D] \*<sub>D</sub> W<sub>in</sub>[D, F<sub>Y</sub>]
4.  W<sub>out</sub>[F<sub>Y</sub>, D] = **AllGather**<sub>X</sub>(W<sub>out</sub>[F<sub>Y</sub>, D<sub>X</sub>]) *(可以提前执行)*
5.  Out[B<sub>X</sub>, D] {U<sub>Y</sub>} = Tmp[B<sub>X</sub>, F<sub>Y</sub>] \*<sub>F</sub> W<sub>out</sub>[F<sub>Y</sub>, D]
6.  Out[B<sub>X</sub>, D<sub>Y</sub>] = **ReduceScatter**<sub>Y</sub>(Out[B<sub>X</sub>, D] {U<sub>Y</sub>}) *(在关键路径上)*
7.  Loss[B<sub>X</sub>] = ...

**反向传播：** 需要计算 dW<sub>out</sub>[F<sub>Y</sub>, D<sub>X</sub>]、dW<sub>in</sub>[D<sub>X</sub>, F<sub>Y</sub>]

1.  dOut[B<sub>X</sub>, D<sub>Y</sub>] = ...
2.  dOut[B<sub>X</sub>, D] = **AllGather**<sub>Y</sub>(dOut[B<sub>X</sub>, D<sub>Y</sub>]) *(在关键路径上)*
3.  dW<sub>out</sub>[F<sub>Y</sub>, D] {U<sub>X</sub>} = Tmp[B<sub>X</sub>, F<sub>Y</sub>] \*<sub>B</sub> dOut[B<sub>X</sub>, D]
4.  dW<sub>out</sub>[F<sub>Y</sub>, D<sub>X</sub>] = **ReduceScatter**<sub>X</sub>(dW<sub>out</sub>[F<sub>Y</sub>, D] {U<sub>X</sub>})
5.  W<sub>out</sub>[F<sub>Y</sub>, D] = **AllGather**<sub>X</sub>(W<sub>out</sub>[F<sub>Y</sub>, D<sub>X</sub>]) *(可以提前执行)*
6.  dTmp[B<sub>X</sub>, F<sub>Y</sub>] = dOut[B<sub>X</sub>, D] \*<sub>D</sub> W<sub>out</sub>[F<sub>Y</sub>, D] *(这里可以丢弃 dOut[B, D])*
7. In[B<sub>X</sub>, D] = **AllGather**<sub>Y</sub>(In[B<sub>X</sub>, D<sub>Y</sub>]) *(不在关键路径上 + 可通过与前向传播的步骤 (1) 共享来跳过)*
8.  dW<sub>in</sub>[D, F<sub>Y</sub>] {U<sub>X</sub>} = In[B<sub>X</sub>, D] \*<sub>B</sub> dTmp[B<sub>X</sub>, F<sub>Y</sub>]
9.  dW<sub>in</sub>[D<sub>X</sub>, F<sub>Y</sub>] = **ReduceScatter**<sub>X</sub>(dW<sub>in</sub>[D, F<sub>Y</sub>] {U<sub>X</sub>})
10. W<sub>in</sub>[D, F<sub>Y</sub>] = **AllGather**<sub>X</sub>(W<sub>in</sub>[D<sub>X</sub>, F<sub>Y</sub>]) *(可以提前执行)*
11. dIn[B<sub>X</sub>, D] {U<sub>Y</sub>} = dTmp[B<sub>X</sub>, F<sub>Y</sub>] \*<sub>F</sub> W<sub>in</sub>[D, F<sub>Y</sub>] *(前序层需要用到)*
12. dIn[B<sub>X</sub>, D<sub>Y</sub>] = **ReduceScatter**<sub>Y</sub>(dIn[B<sub>X</sub>, D] {U<sub>Y</sub>}) *(在关键路径上)*

</div>

</details>

**FSDP 和 TP 的正确组合是什么？** 一条简单却关键的准则是：FSDP 搬运权重，张量并行搬运激活。这意味着随着批大小缩小（尤其是我们做更多数据并行时），张量并行会变得更便宜，因为每个分片上的激活更小了。

* 张量并行执行 $$\mathbf{AllGather}_Y([B_X, D_Y])$$，它随 $$X$$ 增大而缩小。
* FSDP 执行 $$\mathbf{AllGather}_X([D_X, F_Y])$$，它随 $$Y$$ 增大而缩小。

因此，把两者组合起来，我们可以把每副本的最小批大小压得更低。我们可以用与上面相同的方式计算 FSDP 和 TP 的最优配比：

令 $$X$$ 为分配给 FSDP 的芯片数，$$Y$$ 为分配给张量并行的芯片数。令 $$N$$ 为我们切片中的芯片总数，且 $$N=XY$$。令 $$M_X$$ 和 $$M_Y$$ 分别为我们做 FSDP 和 TP 所用的网格轴数（二者之和应大致为 3）。我们只对前向传播建模，因为它每 FLOP 对应的通信最多。于是把上面算法中的通信加起来，我们有

$$T_\text{FSDP comms}(B, X, Y) = \frac{2\cdot 2\cdot D \cdot F}{Y \cdot W_\text{ici} \cdot M_X}$$

$$T_\text{TP comms}(B, X, Y) = \frac{2 \cdot 2 \cdot B \cdot D}{X \cdot W_\text{ici} \cdot M_Y}$$

同样，我们的总 FLOPs 时间为

$$T_\text{math} = \frac{2\cdot 2 \cdot B \cdot D \cdot F}{N \cdot C}.$$

为简化分析，我们做两个假设：第一，允许 $X$ 和 $Y$ 取非整数值（只要为正且满足 $XY=N$）；第二，假设 $X$ 轴和 $Y$ 轴上的通信可以彼此完全重叠。在第二个假设下，总通信时间为

$$T_\text{comms} = \max\left(T_\text{FSDP comms}, T_\text{TP comms}\right)$$

在追问什么条件下我们会计算受限之前，先找出使总通信最小的 $X$ 和 $Y$ 的最优值。由于我们的 FLOPs 与 $X$、$Y$ 无关，最优设置就是单纯让通信最小的设置。为此，我们把上面的 $T_\text{comms}$ 用 $X$ 和 $N$（N 固定不变，它是系统中的芯片数）而不是 $X$ 和 $Y$ 来表示：

$$T_\text{comms} (X) = \frac{4D}{W_\text{ici}} \max\left(\frac{F \cdot X}{N \cdot M_X}, \frac{B}{X \cdot M_Y}\right)$$

由于 $T_\text{FSDP comms}$ 随 $X$ 单调递增，而 $T_\text{TP comms}$ 随 $X$ 单调递减，二者的最大值必然在 $T_\text{FSDP comms} = T_\text{TP comms}$ 时取得最小，这发生在

$$\begin{align*}
\frac{FX_{opt}}{M_X} = \frac{BN}{X_{opt} M_Y} \rightarrow \\
X_{opt} = \sqrt{\frac{B}{F} \frac{M_X}{M_Y} N}
\end{align*}$$

这非常有用！它告诉我们，对给定的 $B$、$F$ 和 $N$，多少 FSDP 是最优的。我们来获得规模概念。代入现实数值：$N = 64$（对应 4x4x4 的芯片阵列）、$B=48,000$、$F=32768$、$M_X / M_Y = 2$（两个网格轴给 FSDP，一个给 TP），得到大约 $X\approx 13.7$。所以我们会选 $X$ 为 16、$Y$ 为 4，接近计算出的最优值。

<p markdown="1" class="takeaway">**要点：** 一般而言，训练期间 FSDP 的最优规模为 $$X_{opt} = \sqrt{\frac{B}{F} \frac{M_X}{M_Y} N}$$。</p>

现在回到我们对所有并行策略一直在问的问题：**在什么条件下我们会计算受限？** 由于我们可以把 FLOPs 与通信重叠，当下式成立时我们计算受限：

$$\max\left(T_\text{FSDP comms}, T_\text{TP comms}\right) < T_\text{math}$$

令 $\alpha \equiv C / W_\text{ici}$，即 ICI 算术强度，可以化简为：

$$\max\left(\frac{F}{Y \cdot M_X}, \frac{B}{X \cdot M_Y}\right) < \frac{B \cdot F}{N \cdot \alpha}$$

由于我们计算 $X_{opt}$ 时就是让左侧最大值中的两项相等，因此可以把它代入任意一项（注意 $Y_{opt} = N/X_{opt}$），即

$$\frac{F}{N \cdot W_\text{ici} \cdot M_X} \sqrt{\frac{B}{F} \frac{M_X}{M_Y} N} < \frac{B \cdot F}{N \cdot C}$$

进一步化简，我们得到

$$ \sqrt{\frac{B\cdot F}{M_X \cdot M_Y \cdot N}} < \frac{B \cdot F}{N \cdot \alpha},$$

其中左侧正比于通信时间，右侧正比于计算时间。注意，计算时间随批大小线性缩放（无论何种并行都是如此），而通信时间按批大小的平方根缩放。因此计算时间与通信时间之比也按批大小的平方根缩放：

$$ \frac{T_\text{math}}{T_\text{comms}} = \frac{\sqrt{BF}\sqrt{M_X M_Y}}{\alpha \sqrt{N}}. $$

要保证这个比值大于一从而计算受限，我们要求

$$ \frac{B}{N} > \frac{\alpha^2}{M_X M_Y F}$$

要得到近似数值，再次代入 $F=32,768$、$\alpha=2550$、$M_X M_Y=2$（对 3D 网格必然如此）。这给出大约 $B/N > 99$。相比纯数据并行（或 FSDP）的情形，这大约为我们赢得了 8 倍的优势——在 3D 网格假设下，那种情形要求 $B/N$ 超过约 $850$ 才能计算受限。

<p markdown="1" class="takeaway">**要点：** 把张量并行与 FSDP 组合，可以让我们把 $B/N$ 降到 $$2550^2 / 2F$$。这使我们能处理每芯片低至 100 的批大小，大约比仅用 FSDP 所能达到的小 8 倍。</p>

下面我们在一个有代表性的 4x4x4 芯片阵列上，绘制混合 FSDP + TP 的 FLOPs 时间与通信时间之比，并与仅张量并行（TP）和仅数据并行（FSDP）作比较。虽然在批大小非常大时纯 FSDP 并行占优，但在批大小除以芯片数介于大约 100 到 850 之间的区间里，必须采用混合 FSDP + TP 策略才能计算受限。

![](assets/img/mixed-fsdp-comms-2.png)

*图：在 F=30k 的 TPUv5p 4x4x4 切片上，最优混合 FSDP/TP 的 FLOPs 时间与通信时间之比。正如预期，张量并行的比值与批大小无关；理想的混合 FSDP + TP 按 $\sqrt{B}$ 缩放，而 FSDP 按 $B$ 缩放。然而在中等批大小区间，只有 FSDP + TP 的比值能大于一。*

这是另一个 TPU v5p 16x16x16 的例子，展示了不同分片方案下 FLOPs 时间与通信时间随批大小的变化。

![](assets/img/math-comms-time.png)

*图：不同并行方案下通信所花的时间。黑色虚线是矩阵乘法 FLOPs 所花的时间，因此任何位于该线之上的曲线都是通信受限的。我们注意到，所有策略在批大小低于约 6.5e5 时都会通信受限，这略高于我们的理论最小值 4096 * 2550^2 / (2 * 8192 * 4) = 4e5。*

黑色曲线是花在模型 FLOPs 上的时间，这意味着在任何批大小下，只要它低于所有通信开销，就严格通信受限。你会注意到黑色曲线与绿色曲线在大约 `6.5e5` 处相交。这比我们预测的 `4e5` 略高，因为那个界限假设了最优切分 $X_{opt}$，在这里约为 320 路 FSDP 和 13 路 TP。为了适配网格，我们不得不取整到 512 和 8。

这里有一个可交互的动画供你摆弄，展示不同批大小下的总计算时间与通信时间：

<!--WIDGET:plotly-training-roofline-->

*图：TPU v5p 16x16x16（$D=8192$、$F=32768$）上前向传播 MLP 的计算与通信时间随批大小的变化，使用上文的 $T_\text{FSDP comms}$、$T_\text{TP comms}$ 和 $T_\text{math}$。拖动滑块可改变 FSDP/TP 的切分。落在阴影区域内的任何批大小都是通信受限的。*

你会注意到这与上文基本一致：最佳切分 FSDP=512、TP=8 在批大小超过约 6.5e5 后计算受限，而张量并行更多的每一种切分在所有批大小下都通信受限。张量并行更少的切分则需要更大的批。

### 流水线 {#pipelining}

你大概已经注意到，前面几节我们一直避而不谈流水线。流水线是 GPU 并行中的主导策略，但在 TPU 上就没那么必要。简而言之，流水线训练就是把模型的各层切分到多个设备上，并在前向和反向传播期间在流水线各阶段之间传递激活。算法大致如下：

1. 在 TPU 0 上初始化数据，权重沿层维度分片（若要流水线与 FSDP、张量并行组合，则为 $W_\text{in}[L_Z, D_X, F_Y]$）。
2. 在 TPU 0 上执行第一层，然后把得到的激活拷贝到 TPU 1，如此重复直到最后一块 TPU。
3. 计算损失函数及其导数 $\partial L / \partial x_L$。
4. 对最后一个流水线阶段，计算导数 $\partial L / \partial W_L$ 和 $\partial L / \partial x_{L-1}$，然后把 $\partial L / \partial x_{L-1}$ 拷贝到上一个流水线阶段，如此重复直到回到 TPU 0。

<details class="answer-box" markdown="1">
<summary>这里是一些（可运行的）Python 伪代码</summary>

这段伪代码应当能在 Cloud TPU VM 上运行。虽然它并不高效也不贴近实际，但能让你体会数据是如何在设备间传播的。

```python
import jax
import jax.numpy as jnp

batch_size = 32
d_model = 128

# Assume we have num_layers == num_pipeline_stages
num_layers = len(jax.devices())

x_key, *weight_keys = jax.random.split(jax.random.PRNGKey(0), num_layers + 1)

# Pretend each layer is just a single matmul. Layer i's weights live on device i.
x = jax.random.normal(x_key, (batch_size, d_model))
weights = [
    jax.device_put(jax.random.normal(k, (d_model, d_model)), device)
    for k, device in zip(weight_keys, jax.devices())
]

def layer_fn(x, weight):
  return x @ weight

intermediates = []
for i in range(num_layers):
  intermediates.append(x)  # save the input to layer i (on device i) for the backward pass
  x = layer_fn(x, weights[i])

  if i != num_layers - 1:
    x = jax.device_put(x, jax.devices()[i+1])

def loss_fn(batch):
  return jnp.mean(batch ** 2)  # make up some fake loss function

loss, dx = jax.value_and_grad(loss_fn)(x)

for i in range(num_layers - 1, -1, -1):
  _, f_vjp = jax.vjp(layer_fn, intermediates[i], weights[i])
  dx, dw = f_vjp(dx)  # compute the vjp dx @ J(L)(x[i], W[i])
  weights[i] = weights[i] - 0.01 * dw  # update our weights

  if i != 0:
    dx = jax.device_put(dx, jax.devices()[i-1])
```

</details>

**为什么这是个好主意？** 流水线有很多优点：流水线各阶段之间的通信开销很低，这意味着即便互连带宽不高，你也能训练非常大的模型。这在 GPU 上往往非常有用，因为 GPU 不像 TPU 那样通过 ICI 密集互连。

**为什么这很困难/烦人？** 你可能已经注意到，上面的伪代码中 TPU 0 几乎总是空闲的！它只在流水线的最开始和最末尾干活。这段空闲期称为流水线气泡，处理起来非常烦人。通常我们首先尝试用微批化来缓解它：把多个小批送进流水线，让 TPU 0 至少在总步时间的更大比例里保持忙碌。

第二种方法是小心地重叠前向矩阵乘法 $W_i @ x_i$、反向 $dx$ 矩阵乘法 $W_i @ \partial L / \partial x_{i+1}$，以及 $dW$ 矩阵乘法 $\partial L / \partial x_{i+1} @ x_i$。由于每个都需要一些 FLOPs，我们可以把它们重叠起来以完全隐藏气泡。这是近期 DeepSeek v3 论文<sup class="cite-ref"><a href="#ref-3">[3]</a></sup>中的一张图，展示了他们的"无气泡"流水线调度：

![](assets/img/deepseek-pipeline.png)

*图：DeepSeek v3 的流水线调度（来自其<a href="https://arxiv.org/pdf/2412.19437">近期论文</a>）。橙色是前向矩阵乘法，绿色是 dL/dx 矩阵乘法，蓝色是 dL/dW 矩阵乘法。通过优先执行反向的 dL/dx 乘法，我们可以避免让 FLOPs"搁浅"。*

由于它对 TPU（拥有更大的互连 pod）不那么关键，我们不会深入展开，但理解流水线的关键瓶颈是一个很好的练习。

### 跨 pod 扩展 {#scaling-across-pods}

最大的 TPU v5p 切片是一个拥有 8960 块芯片（和 2240 台主机）的 SuperPod。当我们想扩展到超过这个规模时，就需要跨越数据中心网络（DCN）的边界。每台 TPU 主机配备一块或数块 NIC（网络接口卡），通过以太网把主机与其他 TPU v5p pod 连接起来。正如 [TPU 部分](tpus-zh.html)所述，每台主机拥有约 200Gbps（25GB/s）的全双工 DCN 带宽，即每块 TPU 约 6.25GB/s 的全双工（出口）带宽。

通常，当扩展到单个 pod 之外时，我们会在 ICI 域内做某种形式的模型并行或 FSDP，然后在多个 pod 之间做纯数据并行。令 $N$ 为我们想扩展到的 TPU 数量，$M$ 为每个 ICI 互连切片中的 TPU 数量。要在 DCN 上做 AllReduce，我们可以在 pod 集合上做环形归约，于是（在反向传播中）得到：

$$T_\text{math} = \frac{2 \cdot 2 \cdot 2 \cdot BDF}{N \cdot C}$$

$$T_\text{comms} = \frac{2 \cdot 2 \cdot 2 \cdot DF}{M \cdot W_\text{dcn}}$$

通信带宽随 $M$ 缩放，因为与 ICI 不同，随着我们扩大 ICI 域并获得更多 NIC，总带宽也随之增长。化简后，我们发现当

$$\frac{B}{\text{slice}} > \frac{C}{W_\text{dcn}}$$

时 $T_\text{math} > T_\text{comms}$。

对 TPU v5p，$\frac{C}{W_\text{dcn}}$ 约为 `4.59e14 / 6.25e9 = 73,440`。这告诉我们，要高效地跨 DCN 扩展，每个 ICI 域需要有一个最小批大小来从每个节点向外发送数据。

**这有多大问题？** 举个具体例子，假设我们想在 TPU v5p 上以 200 万 token 的批大小训练 LLaMA-3 70B。LLaMA-3 70B 的 $F\approx 30,000$。由前面几节我们知道：

* 张量并行最多可做到 $Y = M_Y \cdot F / 2550 \approx 11 \cdot M_Y$。
* 只要 $B / N > 2550 / M_X$ 就可以做 FSDP。这意味着如果想以 BS=200 万、3 个数据并行轴训练，我们最多能用约 $\approx 2400$ 块芯片，大约是 TPU v5p pod 的四分之一。
* 当组合 FSDP + 张量并行时，在 $B / N < 2550^2 / (2 \cdot 30000) = 108$ 时通信受限，所以这让我们能扩展到大约 1.8 万块芯片！然而 TPU v5p pod 的最大规模是 8 千块芯片，超过之后就必须使用 DCN。

简而言之，对于 BS=100 万的训练我们有一套不错的配方：大约 X（FSDP）= 1024、Y（TP）= 8；但 BS=200 万时就需要使用 DCN。如上所述，DCN 算术强度为 $\text{73,440}$，所以我们只需确保每个 ICI 域的批大小大于这个数。这对我们来说轻而易举，因为用 2 个 pod 时每个 pod 的批大小为 100 万，每 TPU 批大小为 111，非常不错（也许有点紧，但理论上成立）。

<p markdown="1" class="takeaway">**要点：** 只要每个 pod 的批大小至少为 7.3 万 token，用纯数据并行跨多个 TPU pod 扩展就相当直接。</p>

## TPU 上 LLM 训练的要点 {#takeaways-from-llm-training-on-tpus}

* 增加并行度或减小批大小都会让我们更趋于通信受限，因为它们都减少了每块芯片执行的计算量。

* 在合理的上下文长度（约 32k）以内，我们可以把 Transformer 建模为一叠 MLP 块，并用几种并行方案各自如何分片每层的两/三个主要矩阵乘法来定义它们。

* 训练期间我们主要考虑 4 种并行方案，每种都有自己的带宽与计算要求（数据并行、FSDP、张量并行，以及混合 FSDP + 张量并行）。

| **策略**                                 | **描述**                                                                                                                                                                            |
| -------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| **数据并行**                         | 激活按批分片，其余全部完全复制，反向传播期间对梯度做 AllReduce。                                                                      |
| **FSDP**                                     | 激活、权重和优化器都按批分片，权重在使用前即时聚合，梯度做 ReduceScatter。                                                               |
| **张量并行（即 Megatron、模型并行）** | 激活沿 $$d_\text{model}$$ 分片，权重沿 $$d_{ff}$$ 分片，激活在 W<sub>in</sub> 之前聚合，结果在 W<sub>out</sub> 之后做 ReduceScatter。 |
| **混合 FSDP + 张量并行**          | 以上两者兼有，其中 FSDP 聚合按模型分片的权重。                                                                                                                           |

下面是每种方法的"公式"：

$$\small
\begin{array}{cc}
\text{Strategy} & \text{Formula}\\
\hline
\text{DP} & \text{In}[B_X, D] \cdot_D W_\text{in}[D, F] \cdot_F W_\text{out}[F, D] \rightarrow \text{Out}[B_X, D] \\
\text{FSDP} & \text{In}[B_X, D] \cdot_D W_\text{in}[D_X, F] \cdot_F W_\text{out}[F, D_X] \rightarrow \text{Out}[B_X, D] \\
\text{TP} & \text{In}[B, D_Y] \cdot_D W_\text{in}[D, F_Y] \cdot_F W_\text{out}[F_Y, D] \rightarrow \text{Out}[B, D_Y] \\
\text{TP + FSDP}  & \text{In}[B_X, D_Y] \cdot_D W_\text{in}[D_X, F_Y] \cdot_F W_\text{out}[F_Y, D_X] \rightarrow \text{Out}[B_X, D_Y] \\
\hline
\end{array}$$

* 每种策略都有一个基于其每设备计算与通信的极限，超过之后就会变得网络/通信受限。下面是每层的计算与通信，假设 $$X$$ 是 FSDP、$$Y$$ 是张量并行。

$$
\small
\begin{array}{ccc}
\text{Strategy} & \text{Compute per layer} & \text{Comms per layer} \\
& \text{(ignoring gating einsum)} & \text{(bytes, forward + backward pass)}\\
\hline
\text{DP} & 4BDF/X + 8BDF/X & 0 + 8DF \\
\text{FSDP} & 4BDF/X + 8BDF/X & 4DF + 8DF \\
\text{TP} & 4BDF/Y + 8BDF/Y & 4BD + 4BD \\
\text{FSDP + TP} & 4BDF/(XY) + 8BDF/(XY) & (4BD/X + 4DF/Y) + (4BD/X + 8DF/Y) \\
\hline
\end{array}$$

* 纯数据并行很少有用，因为模型及其优化器状态占用的字节数是参数量的 10 倍。这意味着内存里很少能装下超过几十亿参数的模型。

* 当 $$\text{batch size per shard} < C / W$$（网络的算术强度）时，数据并行和 FSDP 变得通信受限。对 ICI 这个值是 2,550，对 DCN 约为 73,000。使用更多并行轴可以提高这个值。

* 当 $$\lvert Y\rvert > F / 2550$$ 时张量并行变得通信受限。**对大多数模型这大约是 8-16 路。** 这与批大小无关。

* 混合 FSDP + 张量并行允许我们把批大小降到低至 $$2550^2 / 2F \approx 100$$。这低得惊人。

* 跨 pod 的数据并行要求每个 pod 的批大小至少约 73,000，否则就会 DCN 受限。

* 基本上，如果你的批大小很大或者模型很小，事情就很简单：你可以做数据并行，或者 FSDP 加跨 DCN 的数据并行。中间地带才是事情变得有趣的地方。

## 一些练习题 {#some-problems-to-work}

我们用 LLaMA-2 13B 作为本节的基础模型。模型细节如下：

| 超参数 | 取值  |
| ---------- | ------ |
| L          | 40     |
| D          | 5,120  |
| F          | 13824  |
| N          | 40     |
| K          | 40     |
| H          | 128    |
| V          | 32,000 |

LLaMA-2 有独立的嵌入矩阵和输出矩阵，以及一个带门控的 MLP 块。

**问题 1：** LLaMA-2 13B 有多少参数（我知道这问题有点傻，但请动手算一算）？*注意，与 [Transformer 数学](transformers-zh.html)中一样，LLaMA-2 有 3 个大的 FFW 矩阵：两个上投影和一个下投影。本节忽略了"门控"einsum 矩阵，但它在本节中的行为与 W<sub>in</sub> 相同。*

<details class="answer-box" markdown="1">
<summary>点击这里查看答案。</summary>

* FFW 参数：$$3LDF$$ = `8.5e9`
* 注意力参数：$$4DNHL$$ = `4.2e9`
* 词表参数：$$2VD$$ = `0.33e9`
* 总计：`8.5e9 + 4.2e9 + 0.33e9 = 13.0e9`，与预期一致！

</details>

**问题 2：** 假设我们以 BS=1600 万 token 并使用 Adam 训练。暂时忽略并行，模型的参数、优化器状态和激活总共占用多少内存？*假设参数以 bf16 存储、优化器状态以 fp32 存储，并且每层做三次激活检查点（在三个大的 FFW 矩阵乘法之后）。*

<details class="answer-box" markdown="1">
<summary>点击这里查看答案。</summary>

参数（bf16）和两份优化器状态（fp32，一阶与二阶矩累积器）占用的总内存为 `(2 + 4 + 4) * 13e9 ~ 130GB`。前两个矩阵乘法之后的激活形状为 $BF$，最后一个之后为 $BD$（依照上面的 Transformer 图），所以 bf16 激活的总内存为 $2 \cdot L \cdot (BD + 2 * BF) = 2LB \cdot (D + 2F)$，即 `2 * 40 * 16e6 * 5,120 * (1 + 2 * 2.7) ~ 4.2e13 = 42TB`，因为 `B=16e6`。其余激活基本可以忽略不计。

</details>

**问题 3：** 假设我们想在 TPUv5p 16x16x16 切片上，以 32k 序列长度和 300 万 token 的总批大小训练。与上面一样，假设使用 bfloat16 权重和 float32 优化器。

1. 我们能使用纯数据并行吗？为什么能/不能？
2. 我们能使用纯 FSDP 而不通信受限吗？为什么能/不能？使用纯 FSDP 时，每台设备将占用多少内存（假设只在 3 个大的 FFW 矩阵之后做梯度检查点）？
3. 我们能使用混合 FSDP + 张量并行吗？为什么能/不能？如果可以，$X$ 和 $Y$ 应该取多少？每台设备将存储多少内存？只用 Roofline FLOPs 估计并忽略注意力，在 40% MFU 下每个训练步需要多长时间？

<details class="answer-box" markdown="1">
<summary>点击这里查看答案。</summary>

首先写下一些数字。序列长度 32k、批大小 300 万，意味着序列批大小为 96。在 TPU v5p 16x16x16 切片上，我们有 `393TB` 的 HBM。

1. 我们不能使用纯数据并行，因为它在每块芯片上复制参数和优化器状态，而它们已经约 130GB（来自问题 2），超过了每芯片的 HBM（96GB）。

2. 先只看内存。把问题 2 中的 BS=1600 万换成 300 万，得到约 `~7.86e12` 的检查点激活总量，加上 1.3e11 的优化器状态，几乎恰好是 8e12 = 8TB。摊到 4096 块芯片上，每设备只有约 `8e12 / 4096 = 2GB`。TPUv5p 切片总共有 `393TB` HBM（每设备 96GB），所以我们安全地处于 HBM 上限之内。接下来看我们会通信受限还是计算受限。有 4096 块芯片和 3 个并行轴，我们能支持的最小批大小为 `850 * 4096 = 3.48M` token。这略高于我们 300 万的批大小。所以我们实际上通信受限，很遗憾。因此总体答案是**不能，我们无法在不通信受限的情况下只用 FSDP**。

3. 现在我们知道首要担忧是通信受限，那就代入一些数字。首先，由上文我们知道混合 FSDP + 张量并行的每芯片批大小需要高于 $2550^2 / 2F = 235$（在这里）。这意味着理论上可行！我们来算算各取多少。

我们有规则 $X_{opt} = \sqrt{(B / F) \cdot (M_X / M_Y) \cdot N}$，所以这里得到 `sqrt(3e6 * 2 * 4096 / 13824) = 1333`，意味着我们大约做 1024 路 DP 和 4 路 TP。每 TPU 内存约 2GB，与 (2) 相同，步时间就是 `6 * 3e6 * 13e9 / (4096 * 4.6e14 * 0.4) = 300ms`。

</details>

<h3 markdown="1" class="next-section">第 5 部分到此结束！第 6 部分将把这些内容应用到真实的 LLaMA 模型上，[点击这里](applied-training-zh.html)！</h3>

## 附录 {#appendix}

### 附录 A：推导反向传播的通信 {#appendix-a-deriving-the-backward-pass-comms}

上面我们把 Transformer 层的前向传播简化为 Out[B, D] = In[B, D] *<sub>D</sub> W<sub>in</sub>[D, F] *<sub>F</sub> W<sub>out</sub>[F, D]。那么反向传播所需的通信该如何推导？

这可以相当自然地从上一节单个矩阵乘法 **Y = X * A** 的规则得出：

$$\frac{dL}{dA} = \frac{dL}{dY}\frac{dY}{dA} = X^T \left(\frac{dL}{dY}\right)$$

$$\frac{dL}{dX} = \frac{dL}{dY}\frac{dY}{dX} = \left(\frac{dL}{dY}\right) A^T$$

利用它，我们得到以下公式（令 Tmp[B, F] 代表 In[B, D] * W<sub>in</sub>[D, F]）：

<div markdown="1" class="algorithm">

1. dW<sub>out</sub>[F, D] = Tmp[B, F] *<sub>B</sub> dOut[B, D]
2. dTmp[B, F] = dOut[B, D] *<sub>D</sub> W<sub>out</sub>[F, D]
3. dW<sub>in</sub>[D, F] = In[B, D] *<sub>B</sub> dTmp[B, F]
4. dIn[B, D] = dTmp[B, F] *<sub>F</sub> W<sub>in</sub>[D, F]

</div>

注意这些公式是数学陈述，完全没有提及分片。反向传播的任务就是计算这四个量。因此，要弄清所需的通信，我们只需取上面四个等式中要参与矩阵乘法的所有量（Tmp、dOut、W<sub>out</sub>、W<sub>in</sub>）的分片方式——它们由我们的并行方案指定——然后用分片矩阵乘法的规则推出必须做哪些通信。注意 dOut 的分片方式与 Out 相同。


[^1]: 我们将聚焦于通信界限——因为虽然内存容量约束很重要，但在预训练期间使用重计算（rematerialization，即激活检查点）和大量芯片时，它们通常不会限制我们。这里也不讨论 MoE 的专家并行——它会大幅扩展设计空间，我们只讨论稠密 Transformer 这一基础情形。

[^2]: Adam 存储参数、一阶和二阶累积器。由于参数是 bfloat16、优化器状态是 float32，这给出每参数 `2 + 8 = 10` 字节。

[^3]: 注意这不包括梯度检查点，所以实际上并不可用。这是批大小为 1 个 token 时的绝对下界。

[^4]: 我们假设这种划分是在 ICI 网格上进行的，因此相关的网络带宽是 $W_\text{ici}$

[^5]: 严格来说，FSDP 在前向传播中增加了纯 DP 没有的通信，但其与反向传播的比例相同，所以应当不影响通信 Roofline。关键在于 ZeRO-3 把反向传播的一次 AllReduce 变成了一次 AllGather 加一次 ReduceScatter，二者总通信量相同。

## 参考文献 {#references}

<ol class="references">
<li id="ref-1">Samyam Rajbhandari et al. <i>ZeRO: Memory optimizations toward training Trillion parameter models</i>. 2019.</li>
<li id="ref-2">Mohammad Shoeybi et al. <i>Megatron-LM: Training multi-billion parameter language models using model parallelism</i>. 2019.</li>
<li id="ref-3">DeepSeek-AI et al. <i>DeepSeek-V3 Technical Report</i>. 2024.</li>
</ol>
