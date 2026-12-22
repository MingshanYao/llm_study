<p markdown="1" class="announce">你可能也会喜欢阅读关于 NVIDIA GPU 的新章节[第 12 节](gpus-zh.html)！</p>

## 什么是 TPU？ {#what-is-a-tpu}

**TPU 本质上就是一个专精于矩阵乘法的计算核心（称为 TensorCore），外挂一组高速内存（称为高带宽内存，即 HBM）<sup class="cite-ref"><a href="#ref-1">[1]</a></sup>。**下面是示意图：

![](assets/img/tpu-chip.png)

*图：TPU 芯片的基本组成。TensorCore 是左侧的灰色方框，包含矩阵乘法单元（MXU）、向量单元（VPU）和向量内存（VMEM）。*

可以把 TensorCore 看作一台非常出色的矩阵乘法机器，但它还有几个值得注意的其他功能。TensorCore 有三个关键单元：

* **MXU**（Matrix Multiply Unit，矩阵乘法单元）是 TensorCore 的核心。在 TPU7x 上，它使用脉动阵列每 `4` 个周期执行一次 `bf16[8,256] @ bf16[256,256] -> f32[8,256]` 矩阵乘法（详见<a href="#appendix-b-how-does-a-systolic-array-work">附录 B</a>）。
  * 在 TPU7x 上以 2.2GHz 运行时，这相当于每个 MXU 约 `5.8e14` bf16 FLOPs/s。每颗 TPU7x 芯片有 2 个 TensorCore，每个 TensorCore 有 2 个 MXU，因此 TPU7x 的总 bf16 FLOPs/s 约为 `2.3e15`。
  * TPU 还支持吞吐量更高的低精度矩阵乘法（例如每颗 TPU7x 芯片可提供 `4.6e15` fp8 OPs/s）。

* **VPU**（Vector Processing Unit，向量处理单元）执行通用数学运算，例如 ReLU 激活、向量间的逐元素加法或乘法。归约（求和）也在这里完成。<a href="#appendix-a-more-on-tpu-internals">附录 A</a> 提供了更多细节。
* **VMEM**（Vector Memory，向量内存）是位于 TensorCore 内部、紧挨计算单元的片上暂存内存。它比 HBM 小得多（例如 TPU7x 上每芯片 128 MiB，而 HBM 有 192 GiB），但到 MXU 的带宽高得多。VMEM 的工作方式有点像 CPU 上的 L1/L2 缓存，但容量大得多，且由程序员显式控制。HBM 中的数据必须先拷贝到 VMEM，TensorCore 才能对其进行任何计算。

**TPU 做矩阵乘法非常非常快**。这基本上就是它们的全部工作，而且做得很好。[TPU7x](https://cloud.google.com/tpu/docs/tpu7x#system_architecture) 是迄今最强大的 TPU 之一，每个核心可达 `1.15e15` bf16 FLOPs/秒，即每芯片 `2.3e15` bf16 FLOPs/秒。一个由 9216 颗芯片组成的 pod 可达 21 bf16 exaFLOPs/s。这是*极其惊人*的数字，相当于世界上最强大的超级计算机之一。而 Google 拥有很多这样的机器。[^1]

上图中还包含 SMEM 和标量单元等其他组件，它们用于控制流处理，在<a href="#appendix-a-more-on-tpu-internals">附录 A</a> 中会简要讨论，但对理解 TPU 并不关键。另一方面，HBM 很重要而且相当简单：

* **HBM**（High Bandwidth Memory，高带宽内存）是一大块高速内存，存放供 TensorCore 使用的张量。HBM 的容量通常在几十到几百 GiB 量级（例如 TPU7x 的 HBM 容量为 [192GiB](https://cloud.google.com/tpu/docs/tpu7x#system_architecture)）。

  * 当计算需要时，张量从 HBM 流出，经过 VMEM（见上文）进入 MXU，结果再从 VMEM 写回 HBM。

  * HBM 与 TensorCore 之间（经过 VMEM）的带宽称为“HBM 带宽”（TPU7x 约为 7TB/秒），它限制了内存受限负载下计算能达到的速度。

**通常，TPU 的所有操作都是流水线化并相互重叠的。**要执行矩阵乘法 $X \cdot A \to Y$，TPU 首先需要把矩阵 $A$ 和 $X$ 的分块从 HBM 拷贝到 VMEM，然后加载进 MXU——MXU 对 8x256（$X$）和 256x256（$A$）的分块做乘法——再把结果逐块拷回 HBM。为了高效完成这一过程，矩阵乘法被流水线化，使进出 VMEM 的拷贝与 MXU 的计算重叠。这样 MXU 就能持续工作而不必等待内存传输，让矩阵乘法保持计算受限而非内存受限。

下面是一个从 HBM 执行逐元素乘法的例子：

![](assets/img/pointwise-product.gif)

*图：动画展示在 TPU 上执行逐元素乘法，字节从 HBM 加载。注意字节如何以分块形式从内存流出，部分结果如何在整个数组尚未完全生成时就被流水线化地写回。*

矩阵乘法的过程几乎一模一样，只是数据会加载进 MXU 而不是 VPU/向量单元，而且加载与存储的顺序不同，因为同一块权重会被用于多块激活。你可以看到数据分块流入 VMEM，再进入 VREG（向量寄存器），然后进入向量单元，再回到 VMEM 和 HBM。正如我们即将看到的，如果从 HBM 到 VMEM 的加载速度慢于向量单元（或 MXU）的 FLOPs 速度，我们就会变成“带宽受限”，因为 VPU 或 MXU 会因缺数据而无活可干。

<p markdown="1" class="takeaway">**要点：**TPU 非常简单。它们把权重从 HBM 加载到 VMEM，再从 VMEM 送入脉动阵列——后者每秒可执行约 290 万亿次乘加运算。HBM $\leftrightarrow$ VMEM 以及 VMEM $\leftrightarrow$ 脉动阵列的带宽，决定了 TPU 能高效执行哪些计算的根本上限。</p>

**VMEM 与算术强度：**VMEM 比 HBM 小得多，但它到 MXU 的带宽高得多。正如我们在[第 1 节](roofline-zh.html)中看到的，这意味着如果一个算法能把全部输入/输出都放进 VMEM，它就不太容易撞上通信瓶颈。当计算的算术强度很差时，这一点尤其有用：TPU7x 的 VMEM 带宽约是 HBM 带宽的 7 倍，这意味着一个读写 VMEM 的 MXU 操作，要达到峰值 FLOPs 利用率所需的算术强度比使用 HBM 的操作低约 7 倍。也就是说，如果我们能把权重放进 VMEM 而不是 HBM，矩阵乘法就能在小得多的批大小下保持 FLOPs 受限。这也意味着那些天生算术强度较低的算法仍然可以高效运行。只是 VMEM 实在太小，这往往是个挑战。[^2]

![](assets/img/tpu-bandwidth.png)

**一颗 TPU 芯片通常（但不总是）包含两个共享内存的 TPU 核心，可以看作一个 FLOPs 翻倍的大加速器**（称为“megacore”配置）。TPU v4 和 v5p 就是如此（TPU7x 也有两个核心，但取消了 megacore，改为在两者之间提供高带宽链路）。较老的 TPU 芯片内存彼此独立，被视为两个独立的加速器（TPU v3 及更早）。面向推理优化的芯片如 TPU v5e 和 v6e 每芯片只有一个 TPU 核心。

![](assets/img/cores.png)

**芯片**以**每 4 颗为一组放在一个“托盘（tray）”上**，通过 **PCIe 网络连接到 CPU 主机。**这是大多数读者熟悉的形态：通过 Colab 或单个 TPU-VM 暴露 4 颗芯片（TPU7x 上是 8 个核心，因为每芯片有两个 TensorCore；不过一些老世代会把它们合并为 4 个逻辑 megacore）。对于 TPU v6e 这类推理芯片，每台主机有 2 个托盘而不是 1 个，但每芯片也只有 1 个核心，因此是 8 颗芯片 = 8 个核心。[^3]

![](assets/img/pcie.png)

**PCIe 带宽有限：**与 HBM $\leftrightarrow$ VMEM 链路一样，CPU $\leftrightarrow$ HBM 的 PCIe 连接也有特定带宽，限制了从主机内存向 HBM（或反向）加载数据的速度。例如 TPU v4 的 PCIe 带宽为单向 16GB/秒，比 HBM 慢近 100 倍。我们*可以*把数据加载/卸载到主机（CPU）RAM，但速度不快。

## TPU 网络 {#tpu-networking}

**在 Pod 内，芯片之间通过 ICI 网络互连**。在 Trillium（TPU v6e）上，ICI（“inter-chip interconnects”，芯片间互连）把每颗芯片连接到最近的 4 个邻居（边缘链路回绕形成 2D 环面），这是推理优化芯片的典型做法。而 TPU7x 的每颗芯片连接到最近的 6 个邻居（形成 3D 环面），为训练负载提供更高的 ICI 带宽。注意这些连接**不**经过主机，它们是芯片之间的直连链路。

![](assets/img/ici-wraparound.png)

环面结构把任意两个节点之间的最大距离从 $N$ 降到 $N / 2$，使通信快得多。TPU 还有一种“扭曲环面（twisted torus）”配置，把环面按类似莫比乌斯带的拓扑回绕，进一步缩短节点间的平均距离。

**TPU pod（由 ICI 连接）可以非常大：**TPU7x 的最大 pod 规模（称为 **superpod**）由 9216 颗芯片组成，由 `4x4x4` 芯片的可重配置立方体[^4]构成，通过[光学回绕链路](https://arxiv.org/pdf/2208.10041)连接，我们可以重新配置它们以连接出非常大的拓扑。

![](assets/img/tpu-rack.png)

也可以申请更小的拓扑（例如 `2x2x1`、`2x2x2`），但没有回绕链路。这是一个重要的注意事项，因为它通常会使大多数通信的时间翻倍。任何完整立方体的整数倍（例如 `4x4x4` 或 `4x4x8`）都会由光交换机提供回绕链路。[^5]

![](assets/img/subslices.png)

TPU v5e 和 Trillium（TPU v6e）的 pod 由单个 `16x16` 的 2D 环面构成，任何尺寸为 16 的轴上都有回绕（也就是说 `8x16` 在长轴上有回绕）。对这些世代，拓扑无法扩展到超过 16x16 的环面，但 pod 之间仍可通过标准数据中心网络（DCN）通信，DCN 把 TPU 主机彼此连接起来。同样，可以申请更小的拓扑，尺寸 $<16$ 的维度上没有回绕。

![](assets/img/more-subslices.png)

**这种最近邻连接方式是 TPU 与 GPU 的一个关键区别**。GPU 通过层级化的交换机互连，近似于任意两颗 GPU 之间的点对点连接，而不是像 TPU 那样使用局部连接。通常，节点内的 GPU（H100 为 8 颗，GB200 NVL72 最多 72 颗）直接互连，而更大的拓扑中每两颗 GPU 之间需要 O(log(N)) 跳。一方面，这意味着 GPU 可以在很少的跳数内发送任意数据。另一方面，TPU 便宜得多（因为 NVLink 交换机很贵）、布线更简单，而且能扩展到更大的拓扑，因为每设备的链路数和每设备带宽都是常数。更多细节见[这里](gpus-zh.html#networking)。

**相对于 DCN，ICI 非常快，但仍慢于 HBM 带宽。**例如，[TPU7x](https://cloud.google.com/tpu/docs/tpu7x#system_architecture) 具有：

* 每芯片 `7.4e12` bytes/s（7380 GB/s）的 HBM 带宽。
* 每轴 `1.8e11` bytes/s（180 GB/s）的双向 ICI 带宽，即全部 3 个轴合计每芯片 `5.4e11` bytes/s（540 GB/s）。[^6]
* 每芯片 `1.25e10` bytes/s（12.5 GB/s）的 DCN（出口）带宽。

这意味着当我们把模型拆分到多颗芯片上时，必须小心避免较慢的跨设备通信成为 MXU 的瓶颈。

**多切片训练：**一组通过 ICI 连接的 TPU 称为一个**切片（slice）**。不同切片之间可以用 DCN 连接，例如把不同 pod 上的切片连起来。由于 DCN 比 ICI 慢得多，我们应尽量减少计算等待 DCN 数据的时间。DCN 是主机到主机的，因此要通过 DCN 把缓冲区从一颗 TPU 传到另一颗 TPU，需要先经 PCIe 传到主机，再经网络出口发出，然后经目标主机网络入口进入，最后经 PCIe 进入 HBM。
## 关键要点 {#key-takeaways}

* TPU 很简单，大多数情况下可以看作一个矩阵乘法单元，连接着内存（极快）、通过 ICI 连接的其他芯片（相当快），以及通过 DCN 连接的数据中心其余部分（还算快）。

* 通信受各级网络带宽限制，按速度排序：
  * HBM 带宽：TensorCore 与其配套 HBM 之间。
  * ICI 带宽：TPU 芯片与其最近的 4 或 6 个邻居之间。
  * PCIe 带宽：CPU 主机与其配套托盘上的芯片之间。
  * DCN 带宽：多台 CPU 主机之间，通常是没有 ICI 连接的主机。

* **在切片内部，TPU 只通过 ICI 与最近的邻居相连。**这意味着切片内相距较远的芯片之间的 ICI 通信，必须先逐跳经过中间的芯片。

* **权重矩阵的两个维度都需要填充到能被 256 整除**（TPU v6e 之前的世代为 128），才能填满 MXU（实际上，较小的轴会被填充到 256）。

* **低精度矩阵乘法往往更快。**TPU v6e 的 int8/int4 矩阵乘法比 bfloat16 快 2 倍/4 倍，TPU7x 的 fp8 矩阵乘法 FLOPs 是 bfloat16 的 2 倍。VPU 操作仍以 fp32 或 bf16 执行（不过 TPU v6e 之前的世代只支持 fp32 的 VPU 操作）。

* 为了避免 TPU 计算单元出现瓶颈，我们需要**确保每条通道上的通信量与其速度成正比**。

### TPU 规格 {#tpu-specs}

下面是我们芯片的一些具体数字：

| 型号                                       | Pod 规模 | 主机规模 | 每芯片 HBM 容量 | 每芯片 HBM 带宽（bytes/s） | 每芯片 FLOPs/s（bf16） | 每芯片 FLOPs/s（int8） |
| :----------------------------------------- | :------: | :-------: | :---------------: | :-------------------: | :-----------------: | :-----------------: |
| <span class="nowrap-header">TPU v3</span>  |  32x32   |    4x2    |       32GiB       |        9.0e11         |       1.23e14       |       1.23e14       |
| <span class="nowrap-header">TPU v4p</span> | 16x16x16 |   2x2x1   |       32GiB       |        1.2e12         |       2.75e14       |       2.75e14       |
| <span class="nowrap-header">TPU v5p</span> | 16x20x28 |   2x2x1   |       96GiB       |        2.8e12         |       4.59e14       |       9.18e14       |
| <span class="nowrap-header">TPU v5e</span> |  16x16   |    4x2    |       16GiB       |        8.2e11         |       1.97e14       |       3.94e14       |
| <span class="nowrap-header">TPU v6e</span> |  16x16   |    4x2    |       32GiB       |        1.6e12         |       9.18e14       |       1.84e15       |
| <span class="nowrap-header">TPU7x</span>   | 4x4x576  |   2x2x1   |      192GiB       |        7.4e12         |       2.31e15       |       4.61e15（fp8） |

主机规模指连接到单台主机的 TPU 拓扑（例如 TPU v5e 的一台 CPU 主机以 4x2 拓扑连接 8 颗 TPU）。关于最新一代的更多细节，请参阅 [TPU7x 文档](https://docs.cloud.google.com/tpu/docs/tpu7x)。下面是互连数据：

| 型号        | 每链路 ICI 带宽（单向，bytes/s） | 每链路 ICI 带宽（双向，bytes/s） |
| :---------- | :----------------------------: | :-------------------------: |
| **TPU v3**  |             1.0e11             |           2.0e11            |
| **TPU v4p** |             4.5e10             |           9.0e10            |
| **TPU v5p** |             9.0e10             |           1.8e11            |
| **TPU v5e** |             4.5e10             |           9.0e10            |
| **TPU v6e** |             9.0e10             |           1.8e11            |
| **TPU7x**   |             9.0e10             |           1.8e11            |

我们同时给出单向（unidirectional）带宽和双向（bidi）带宽，因为单向带宽更贴近硬件实际，而双向带宽更常出现在涉及完整环路的公式中。[^7]

PCIe 带宽通常约为每颗 TPU `1.6e10` bytes/秒（TPU v6e 为 `3.2e10`），而 DCN 带宽通常约为每颗 TPU `6.25e9` bytes/秒（TPU v6e 和 TPU7x 为 `12.5e9`，TPU v5e 为 `3.125e9`）。

## 习题 {#worked-problems}

这些数字有点枯燥，但它们能让你对模型性能做基本的 Roofline 估算。我们来解几道题，说明这为什么有用。第 3 部分会有更多例子。

**问题 1 [LLM 延迟的下界]：**假设你想从一个以 bf16 存储、拆分在 32 颗 TPU v6e 芯片上的 200B 参数模型中采样。把全部参数从 HBM 加载进脉动阵列需要多长时间？*提示：使用上面的数字。*

<details class="answer-box" markdown="1">
<summary>点击此处查看答案。</summary>

**答案：**我们要在 32 颗芯片上加载 `sizeof(bf16) * 200e9 = 400e9` 字节，即每芯片 12.5e9 字节，每颗芯片的 HBM 带宽为 1.6e12。因此加载约需 7.8ms。

这相当酷，因为*这是该模型采样延迟的一个合理下界*。每个采样步都需要从 HBM 加载全部参数，所以不可能少于 7.8 ms。实践中，在小批大小下，这个下界接近可以达到。

</details>

**问题 2 [TPU 细节]：**考虑一个完整的 TPU v5e pod。总共有多少台 CPU 主机？多少个 TPU TensorCore？整个 pod 的总 FLOPs/s 是多少？总 HBM 是多少？对 TPU v5p pod 做同样的计算。

<details class="answer-box" markdown="1">
<summary>点击此处查看答案。</summary>

**答案：**对 TPU v5e，每个 pod 是 `16x16`，每台主机是一个 4x2 切片，因此有 `16*16 / 8 = 32` 台主机。TPU v5e 每颗 TPU 只有一个核心，因此有 256 个 TensorCore。bfloat16 总 FLOPs/s 为 `16*16*2e14 = 5.1e16`。每颗芯片有 16GiB HBM，因此总内存为 `256 * 16 = 4TiB`。

对完整的 TPU v5p pod，有 `16x20x28` 颗芯片，每台主机是 2x2x1，因此有 `(16*20*28) / (2*2) = 2,240` 台主机。TPU v5p 每颗 TPU 有两个 TensorCore，因此有 `8960 * 2 = 17,920` 个核心。bfloat16 总 FLOPs/s 为 `8960 * 4.59e14 = 4.1e18`。每颗芯片有 96GiB HBM，因此总内存为 `8960 * 96 = 840TiB`。

</details>

**问题 3 [PCIe 操作强度]：**假设我们被迫把一个类型为 $\text{bf16}[D, F]$ 的大权重矩阵 $A$ 和一批类型为 $\text{bf16}[B, D]$ 的激活 $x$ 存放在主机 DRAM 中，并想对它们做矩阵乘法。这运行在单台主机上，使用挂在其上的一颗 TPU v6e 芯片。可以假设 $B \ll D$ 且 $F = 4D$（后续章节会说明为什么这些假设合理）。要在 PCIe 上保持 FLOPs 受限，所需的最小批大小 $B$ 是多少？假设 PCIe 带宽为 1.6e10 bytes/秒。

<details class="answer-box" markdown="1">
<summary>点击此处查看答案。</summary>

**答案：**我们需要执行 $2BDF$ 次浮点运算，每颗芯片每秒可执行 `9.2e14` 次浮点运算，因此计算需要 $2BDF / 9.2e14$ 秒。我们需要从 DRAM 加载 $2DF + 2BD$ 字节，并写回 $2BF$ 字节。瓶颈在 PCIe 传输速度，因此向 TPU 传入及传回数据需要 $2 \cdot (BD + DF + BF) / 1.6e10$ 秒。我们希望计算时间长于权重加载时间——假设所有权重加载都能与计算重叠——即要求 $2BDF / 9.2e14 > 2 \cdot (BD + DF + BF) / 1.6e10$。利用假设 $B \ll D$ 和 $F = 4D$ 化简，得到

$$\frac{8BD^2}{9.2 \times 10^{14}} > \frac{8D^2}{1.6 \times 10^{10}}$$

即

$$B > \frac{9.2 \times 10^{14}}{1.6 \times 10^{10}} \simeq 57{,}500$$

</details>

**问题 4 [一般矩阵乘法的延迟]：**假设我们要把权重矩阵 int8[16384, 4096] 乘以大小为 int8[B, 4096] 的激活矩阵，其中 B 是某个未知的批大小。先从 1 颗 TPU v5e 开始。

1. 这次乘法耗时作为 B 的函数是多少？*提示：分别计算从 HBM 加载数组需要多久、乘法本身需要多久，可能会有帮助。哪个是你的瓶颈？*
2. 如果我们想让这个操作在 VMEM 中运行呢？耗时作为 B 的函数是多少？

<details class="answer-box" markdown="1">
<summary>点击此处查看答案。</summary>

**答案：**（1）需要执行的运算次数为 $2 \cdot 4096 \cdot 16384 \cdot B = 1.342 \times 10^{8} \cdot B$。因此 $T_{\text{math}} = (1.342 \times 10^{8} \cdot B) / 3.94 \times 10^{14}$ 秒。我们需要从 HBM 向 VMEM 加载 $16384 \cdot 4096 + 4096 \cdot B$ 字节，并从 VMEM 向 HBM 写回 $16384 \cdot B$ 字节。这意味着 $T_{\text{comms}} = (6.71 \times 10^{7} + 2.05 \times 10^{4} \cdot B) / 8.2 \times 10^{11}$ 秒。假设通信与计算尽可能重叠，整个乘法大约耗时

$$\max\{T_{\text{math}}, T_{\text{comms}}\} = \max\left\{\frac{1.342 \times 10^{8} \cdot B}{3.94 \times 10^{14}}, \frac{6.71 \times 10^{7} + 2.05 \times 10^{4} \cdot B}{8.2 \times 10^{11}}\right\}$$

当 $\frac{6.71 \times 10^{7} + 2.05 \times 10^{4} \cdot B}{8.2 \times 10^{11}} < \frac{1.342 \times 10^{8} \cdot B}{3.94 \times 10^{14}}$ 时我们是 FLOPs 受限的，等价地即 $B > 259$。这比我们在[第 1 节](roofline-zh.html)中推出的 240 略大，因为这里计入了 $D$ 和 $F$ 的完整影响。

（2）如果改为从 VMEM 加载，我们把 VMEM 到 MXU 的带宽视为 HBM $\leftrightarrow$ VMEM 带宽的 22 倍。这使数据加载的分母从 8.2e11 变为 1.80e13，得到 $B > 11$。注意实践中我们无法把全部 VMEM 带宽都用于加载权重矩阵，所以实际值会更接近 20。

</details>

**问题 5 [ICI 带宽]：**假设我们有一个 TPU v5e `4x4` 切片，想把一个类型为 `bf16[8, 128, 8192]` 的数组从 `TPU{0,0}` 发送到 `TPU{3, 3}`。假设 TPU v5e 的每跳延迟为 $1\mu s$。

1. 第一个字节多久能到达目的地？
2. 整个传输需要多长时间？

<details class="answer-box" markdown="1">
<summary>点击此处查看答案。</summary>

**答案：**TPU v5e 是 2D 连接。由于我们只有一个 `4x4` 切片（没有尺寸为 16 的轴），没有回绕连接。因此目标芯片有两个端口可以接收数据，同样源芯片也有两个端口可以发送数据。需要传输的数据量为 `2 * 8 * 128 * 8192 = 1.7e7` 字节。我们可以同时从两个端口传输（即一半数组向右发、一半向下发），因此每秒可传输 `2 * 4.5e10 = 9e10` 字节，这意味着传完整个数组约需 `1.7e7 / 9e10 = 188us`（假设我们是带宽受限的）。在 `4x4` 切片中，芯片 $(0, 0)$ 与 $(3, 3)$ 之间有六跳，因为芯片数少于 16 的轴没有回绕链路。每跳延迟约 $1\mu s$，因此第一个字节约在 `6us` 后到达，整个传输约需 `188 + 6 = 194us`，因为最后一个字节离开源后同样要走完这六跳（一般来说延迟项与带宽项是相加的，不过这里延迟只是一个小修正）。

</details>

**问题 6 [综合题，较难]：**假设你有一个大矩阵 **A**：`int8[128 * 1024, 128 * 1024]`，均匀分片在一个 TPU v5e 4x4 切片上，但被卸载到每颗芯片的主机 DRAM 中。你想把整个数组拷贝到 TPU{0, 0}，再乘以一个向量 `bf16[8, 128 * 1024]`。这需要多长时间？*提示：使用上面的数字。*

<details class="answer-box" markdown="1">
<summary>点击此处查看答案。</summary>

**答案：**先列出必须执行的操作。我们的数组约 16GB。由上表，TPU v5e 主机是 4x2 拓扑，因此 4x4 有 2 台主机。由于数组均匀分片，每台主机实际持有数组的 1/2，即 8GB。我们需要把这些分块全部拷贝到 TPU{0,0}，这给出两个选项：

1. 通过 DCN 拷贝，然后把完整的未分片数组经 PCIe 加载进 HBM。
2. 把各分片数组加载到对应的 TPU 上，然后通过 ICI 执行一次 gather，再在 TPU{0,0} 上做矩阵乘法。

显然选项（2）更好。DCN 比 ICI 慢，而且我们更愿意通过许多条 PCIe 链路而不是少数几条（主机 0 上的 8 条）来加载大数组。下面是系统部分结构的示意图。如上所述，注意 TPU 通过 ICI 与邻居相连（即使跨主机），所有 TPU 都（通过 PCIe）连接到其主机 CPU，主机之间由 DCN 连接。

![](assets/img/challenge-problem.png)

*实际上每颗芯片都有自己的 PCIe 链路连到主机，这里为清晰起见只画出了一条。*

现在逐项计算各部分耗时：

1. **PCIe 加载**：我们通过 16 条 PCIe 链路加载共 16GB 的分块，每条链路带宽为 `1.6e10` bytes/秒。因此约需 63ms。

2. **ICI 拷贝：**现在每颗 TPU 持有数组的 16GB / 16 = 1GB。ICI 带宽为每链路 *双向* 9e10 bytes/秒，从上图中你会注意到，在这个拓扑中 TPU{0,0} 的 4 条 ICI 链路只有 2 条在用。由于 TPU{0,0} 需要沿 2 个轴以每链路 `4.5e10` bytes/s 接收共 15GB，时间下界为 `15e9 / (4.5e10 * 2) = 167ms`。实践中由于负载很不均匀，这可能达不到，但大概会在 2 倍以内。正如第 3 部分将看到的，执行一次完整的 AllGather 也大约需要 `16e9 / (4.5e10 * 2)`，所以这已接近最优。

3. **HBM $\rightarrow$ MXU 加载：**要执行最终的矩阵乘法，我们需要把这 16e9 字节加上 bf16[8, 128 \* 1024] 数组（另外 2MB，可忽略）以 HBM 带宽加载进 MXU，耗时 `16e9 / 8.2e11 = 20ms`。

4. **FLOPs：**我们总共执行 $$2 \cdot 8 \cdot 128 \cdot 1024 \cdot 128 \cdot 1024 = 2.7 \times 10^{11}$$ 次 FLOPs，由于可以执行 `1.97e14` bf16 FLOPs/s，得到 1.4ms。

总时间的上界是上述所有时间之和，但由于 TPU 通常能重叠这些操作，我们可以把它看作一个由最慢环节决定瓶颈的流水线问题。若如此，答案至少为 167ms，考虑到重叠不完美，可能更接近 200ms。

</details>

<h3 markdown="1" class="next-section">第 2 部分到此结束！第 3 部分将介绍模型切分与跨 TPU 通信，[点击这里](sharding-zh.html)。</h3>

## 附录 {#appendix}

### 附录 A：TPU 内部结构详解 {#appendix-a-more-on-tpu-internals}

这里我们将更深入地探讨 TPU 的内部运作。除非另有说明，给出的规格均针对 TPU7x。

### VPU {#vpu}

VPU 是 TPU 的向量算术核心。它由一个二维 SIMD 向量机（即 **VPU**）和一组称为 **VREG** 的向量寄存器组成：前者执行 vadd（向量加法）或 vmax（逐元素取最大值）等逐元素算术操作，后者为 VPU 和 MXU 保存数据。

**VREG：**每个 TPU7x 核心有 64 个 32 位 VREG（TPU v4 为 32 个），因此每核心的 VREG 内存总共约 `64 * 8 * 128 * 4 = 256kB`（整颗芯片是这个数的 2 倍，因为有两个核心）。TPU7x 每周期可以从 VMEM 加载 3 个寄存器、向 VMEM 写入 2 个寄存器，但读写总数限制为 4，因此要么 3 读 + 1 写，要么 2 读 + 2 写。

对于处理 float32 输入的程序，VREG 的每个 32 位字包含一个 float32 元素。处理更低精度的数据类型时，多个元素可以被**打包（pack）**进单个 32 位字，以更高效地利用 VMEM 和 VREG，而且有些操作要求其操作数以这种方式打包。

**VPU：**VPU 是一个形状为 `(8, 128)` 的 2D 向量算术单元，其中 128 那一维称为 lane 轴，8 那一维称为 sublane 轴。TPU7x 上每个 (lane, sublane) 对包含 4 个彼此独立的标准浮点 ALU。VPU 的大多数算术指令（如 vadd，即向量加法）在每个 ALU 中一个周期即可执行，延迟为 2 个周期，因此在 TPU7x 上每周期可以从 VREG 中把 4 对 f32 值相加。一条典型的 VPU 指令形如 `{v2 = vadd.8x128.f32 v0, v1}`，其中 v0、v1 是输入 VREG，v2 是输出 VREG。所有 TPU 世代的 ALU 都支持一组逐元素整数、位运算和逻辑操作，TPU v6e 和 TPU7x 还能对打包的 bfloat16 VREG 执行逐元素算术操作。

所有 lane 和 sublane 每周期以纯 SIMD 方式执行同一条程序，但每个 ALU 可以执行不同的操作。因此我们可以例如在单个周期内处理 1 次 vadd 和 1 次 vsub，各自作用于两个完整的 VREG 并把输出写入第三个。

**随堂测验 [计算 VPU 吞吐量]：**利用上述信息，计算 TPU7x 每秒能执行多少向量 FLOPs。TPU7x 的时钟频率约为 2.2GHz。

<details class="answer-box" markdown="1">
<summary>点击此处查看答案。</summary>

*答案*：每周期每个核心可以在 `8 * 128` 个 ALU 上执行 4 条向量指令。这给出每核心 `8 * 128 * 4` FLOPs/周期，即 `8 * 128 * 4 * 2.2e9 = 9e12 FLOPs/s`（bfloat16 为 1.8e13 FLOPs/s，因为打包的 bfloat16 VREG 包含的元素数是 float32 VREG 的两倍）。注意这比每核心约 `1.2e15` 的 MXU FLOPs/s 小得多（bfloat16 下约差 64 倍）。

</details>

**归约：**一般来说，跨 sublane 维度的通信或归约比跨 lane 维度容易。例如，VPU 支持一种 lane 内 shuffle 操作，可以在约一个周期内沿尺寸为 8 的轴滚动。这可以用来沿 sublane 维度做高效归约（只需按 4、2、1 移位并做 3 对逐元素求和）。

跨 lane 归约则困难得多，需要一个称为 XLU（“cross lane unit”，跨 lane 单元）的独立硬件单元，它速度慢且相当昂贵。

**与 GPU 的对比：**对熟悉 NVIDIA GPU 的读者来说，VPU 中的每个 ALU 类似于一个 CUDA 核心，而单个 VPU lane 类似于一个“Warp Scheduler”，即通常由 32 个 CUDA 核心组成、执行 SIMD 算术的那组单元。lane 内的归约相当容易，但若要跨 lane，就必须至少经过 VMEM/XLU/SMEM，这慢得多。更多细节见 [GPU 章节](gpus-zh.html)。

### 标量核心 {#scalar-core}

标量核心是 TPU 的控制单元。它取指并分发所有指令，执行从 HBM 到 VMEM 的传输，还可以被编程来做标量元数据工作。由于标量核心是单线程的，一个副作用是 TPU 的每个核心每周期只能创建一个 DMA 请求。

放到具体语境中：单个标量核心控制着一个 VPU（含 4096 个 ALU）、2 个 MXU、2 个 XLU 和多个 DMA 引擎。这种控制与算力之间高度倾斜的比例是硬件效率的来源，但也限制了以任何有趣的方式做数据依赖向量化的能力。

### 附录 B：脉动阵列是如何工作的？ {#appendix-b-how-does-a-systolic-array-work}

TPU MXU 的核心是一个 `256x256` 的脉动阵列（TPU v6e 之前为 `128x128`）。完全饱和时，脉动阵列每 4 个时钟周期[^9]可执行一次 `bf16[8,256] @ bf16[256,256] -> f32[8,256]`[^8] 乘法（TPUv6e 之前为 8 个周期）。

* 脉动阵列的核心是一个 2D 的 `256x256`（`=65,536`）ALU 网格，每个 ALU 都能执行一次乘加操作。
* 权重（**W**，`256x256` 的输入）从上方传入（称为 RHS），输入（**X**，`8x256` 的输入）从左侧传入（称为 LHS）。

下面是一个简化动画，展示一组权重（蓝色）与一组激活（绿色）相乘。你会注意到权重（RHS）先沿对角线部分加载，然后激活也沿对角线喂入。在下面的每一帧中，我们把所有重叠的绿色与蓝色单元相乘，把结果与从上方传入的残差相加，然后把结果依次向下传一格。

![](assets/img/systolic-array.gif)

下面是这个动画的更一般版本，展示输出如何从计算中流出：

![](assets/img/systolic-array2.gif)

下面这张图展示了如何在多个 RHS 和 LHS 数组之间流水线化：

![](assets/img/systolic-array-pipelining.png)

在权重（RHS）和激活（LHS）加载时存在一个初始流水线气泡。在这个初始气泡之后，新的输入和权重可以加载进来而不再产生额外气泡。

下面是一个画得不太好的 bf16[2, 3] x bf16[3, 3] 矩阵乘法动画，你可以把它想象成一个 2x3 权重矩阵与批大小为 3、尺寸为 3 的输入激活的矩阵乘法。它相对前面的图做了旋转，输入向右流出而不是向下，但你大致能看出结构。

![](assets/img/systolic-array-bad.gif)

我们可以高效地流水线化这一过程来乘大矩阵，而不会产生太大的流水线气泡。话虽如此，重要的是矩阵的形状要大于 MXU 的边长（128x128 或 256x256）。一些 TPU（自 TPU v3 起）有多个 MXU，2 个（TPU v3、TPU v6e 和 TPU7x）或 4 个（TPU v4/5），因此我们需要确保分块（tiling）维度大于 256（老世代为 128）* MXU 数量。[这里](https://www.youtube.com/watch?v=sJltBQ4MOHA)有一个很好的动画演示。

[这篇博客文章](https://fleetwood.dev/posts/domain-specific-architectures#google-tpu)还有另一个精彩的脉动阵列乘法动画，展示固定权重矩阵的情形。


[^1]: TPU——尤其是它们的脉动阵列——之所以是如此强大的硬件加速器，是因为矩阵乘法是少数用 $O(n^3)$ 计算量处理 $O(n^2)$ 字节的算法之一。这使得普通 ALU 很容易受限于计算而非内存带宽。

[^2]: 我们有时会谈到 VMEM 预取（prefetching），指提前把权重加载到 VMEM 中，从而掩盖矩阵乘法的加载成本。例如在普通 Transformer 中，我们有时可以在注意力计算期间把大的前馈权重加载进 VMEM，如果我们受内存带宽限制，这就能隐藏权重加载的成本。这要求权重足够小或分片足够细，使单层能放进 VMEM 且还有余量。

[^3]: 在 Cloud TPU VM 上，每个托盘作为独立 VM 的一部分暴露，因此可见的核心数又是 4 个。

[^4]: 所谓可重配置，是指它们可以通过共享的光路交换机（OCS）动态重塑为任意 4nx4mx4k 的 3D 拓扑。OCS 只是一个具有相同 ICI 带宽的可重配置连接。它让我们能把立方体连接起来，同时保留回绕链路。

[^5]: 注意 `2x2x4` 不会有任何回绕，因为回绕由光交换机提供，而光交换机只在完整立方体上可用。不过 TPU v6e 的 8x16 _会_在较长的轴上有回绕，因为它不使用可重配置光网络。

[^6]: TPU7x 文档给出的是每芯片 1200 GB/s，那是把全部 6 条链路的两个方向都计入（每链路约 200 GB/s）。这里我们只统计芯片能发送的字节数，即其 6 条链路各一个方向，并采用了略低的每链路带宽。TPU ICI 链路的带宽会因所执行的操作而略有不同。一般可以放心使用本文中的数字。

[^7]: 双向（bidi）带宽指沿单条链路两个方向可发送的总字节数，等价地，在两条链路都能被高效利用的前提下，单颗 TPU 沿某个轴发出的总字节数。当我们有一个正常工作的环路时这一点成立，也就是该轴上存在回绕连接时。对推理芯片，这发生在某个轴为完整的 16 时；对训练芯片（v*p），发生在某个轴是 4 的倍数时。我们更倾向使用双向带宽，因为它频繁出现在涉及双向通信的计算中。

[^8]: 如果你不熟悉这种记法，它的含义是：把一个元素为 bfloat16 的 `8x256` 矩阵乘以一个元素为 bfloat16 的 `256x256` 矩阵，并把结果存入一个元素为 float32 的 `8x256` 矩阵。

[^9]: MXU 每 4 个周期可以加载 8 行 `f32` 输入并转换为 `bf16`，或每 8 个周期加载 16 行 `bf16` 输入。两种情况都相当于每 4 个周期加载 8 行 `bf16` 输入。

## 参考文献 {#references}

<ol class="references">
<li id="ref-1">Norman P Jouppi et al. <i>TPU v4: An optically reconfigurable supercomputer for machine learning with hardware support for embeddings</i>. 2023.</li>
</ol>
