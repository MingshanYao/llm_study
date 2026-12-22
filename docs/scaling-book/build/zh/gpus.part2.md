## GPU 上 LLM 扩展的 Roofline {#rooflines-for-llm-scaling-on-gpus}

现在让我们来看看前面所有铺垫所指向的目标：理解 GPU 上 LLM 扩展的 Roofline。本节与 TPU 训练章节（见[这里](training-zh.html)）互为补充。与那里一样，这里的目标是考察不同并行策略下的总 $T_\text{math}$ 与 $T_\text{comms}$，并理解在什么情况下 $T_\text{comms} > T_\text{math}$。和之前一样，我们只考虑包含如下运算的 MLP 块：

$$\text{MLP}(x) \equiv x[B, D] *_D W_\text{in}[D, F] \cdot_F W_\text{out}[F, D]$$

其中 $B$ 是**以 token 计**的全局批大小（即 $B = \text{batch size} \cdot \text{sequence length}$）。

这里我们重现上面的表格，展示 GPU 级和节点级的有效带宽：

|  节点类型  | 每节点 GPU 数 | GPU 出口带宽 | 节点出口带宽 |
| :---------: | :-----------: | :------------------: | :-------------------: |
|    H100     |       8       |        450e9         |         400e9         |
|    B200     |       8       |        900e9         |         400e9         |
| GB200 NVL72 |      72       |        900e9         |        3600e9         |

**注意：** GPU 与节点的出口带宽共同决定了我们 LLM 的 Roofline。我们将用 $W_\text{collective}$ 一词来指代 GPU 带宽或节点带宽，具体取决于我们是在节点内部还是节点之上进行操作。

让我们像对 TPU 那样，考察**数据并行、张量并行、流水线并行、专家并行**及其组合的计算-通信 Roofline。本节余下部分我们将聚焦 H100 的 Roofline 来做具体计算。GB200-NVL72 的总体 Roofline 相同，但由于节点出口带宽更大，有时瓶颈会出现在节点层面而非其他层面。

### 数据并行 {#data-parallelism}

如前所述，DP 和 ZeRO 分片在反向传播中要么涉及一次权重 AllReduce，要么涉及 ReduceScatter + AllGather。由于两者成本相同，要使*不带网内归约*的纯数据并行或 FSDP 处于计算受限状态，在反向传播中，对于大小为 X 的并行轴，每层有：

$$T_\text{math} = \frac{2 \cdot 2 \cdot 2 \cdot BDF}{X \cdot C}$$

$$T_\text{comms} = \frac{2 \cdot 2 \cdot 2 \cdot DF}{W_\text{collective}}$$

因此，要使 $T_\text{math} > T_\text{comms}$，我们需要 $B / (XC) > 1 / W_\text{collective}$，即

$$\frac{B}{X} > \frac{C}{W_\text{collective}}$$

其中 $W_\text{collective}$ 是 GPU 级或节点级的出口带宽，取决于我们是在节点内还是跨节点分片。于是：

* **节点内**，只需每 GPU 的 **token** 批大小 > $\text{990e12} / \text{450e9} = 2200$。
* **在 SU 内或 spine 层**，BS > $\text{990e12} / \text{400e9} = 2475$。

这比 TPU 上的要求高不少——TPU 上三个轴全开时这个数字是 850。例如，在 16000 块 H100 上训练的 LLaMA-3 需要至少 4000 万 token 的批大小（作为参考，他们实际用的是 1600 万）。

启用网内归约并使用纯数据并行时，理论上 AllReduce 带宽翻倍，可以把上述两个数字都减半。但实践中收益更接近 30%，这基本上只是弥补了我们通常难以达到标称数字这一事实。此外，由于纯数据并行很少有用武之地，这一点在实践中基本无关紧要。

**MoE 模型：** 对于混合专家（MoE）模型，若有 E 个专家、每个 token 激活 k 个专家，上式变为

$$T_\text{math} = \frac{2 \cdot 2 \cdot 2 \cdot k \cdot BDF}{X \cdot C}$$

$$T_\text{comms} = \frac{2 \cdot 2 \cdot 2 \cdot EDF}{W_\text{collective}}$$

这会把每 GPU 的 token 批大小放大 $E/k$ 倍，即

$$\frac{B}{X} > \frac{E}{k} \frac{C}{W_\text{collective}}$$

例如，新的 OpenAI OSS 模型取 $k=4$、$E=128$，跨节点时这个数字升到 `32 * 2475  = 79,200`，高得有些离谱。

**X 很小时会怎样？** 当我们只做例如 2 节点的数据并行时，可以享受 $(X - 1) / X$ 的缩放收益，于是有

$$T_\text{math} = \frac{2 \cdot 2 \cdot 2 \cdot BDF}{N * C}$$

$$T_\text{comms} = \frac{2 \cdot 2 \cdot 2 \cdot DF \cdot (X-1)}{X \cdot W_\text{collective}}$$

其中 X 是节点数，$N = 8 \cdot X$。那么对于稠密模型我们有 $B / N > \alpha \cdot (X - 1) / X$，例如 $B / N > \text{1237}$，是上面数值的一半。正因如此，你会相当频繁地看到 2 路数据并行。

<p markdown="1" class="takeaway">**要点：** 在假设完美重叠和 FLOPs 利用率的前提下，数据并行和 ZeRO 分片要在 H100 上做到计算受限，需要每 GPU 约 2500 token 的批大小（B200 跨节点约需 5600 token）。对于 MoE 模型，这个数字还要乘以 $E / k$，即总参数量与激活参数量之比。当做少量数据并行时，临界批大小会下降。</p>

### 张量并行 {#tensor-parallelism}

张量并行需要对激活做一次 AllGather 和 ReduceScatter，我们需要将它们与 MLP 的 FLOPs 重叠。换言之，在前向传播中，我们有

$$T_\text{math} = \frac{2\cdot 2 \cdot BDF}{Y \cdot C}$$

$$T_\text{comms} = \frac{2\cdot 2 \cdot BD}{W_\text{collective}}$$

要处于计算受限状态，就得到如下规则

$$Y < \frac{F \cdot W_\text{collective}}{C}$$

在节点内，这给出约 $F / 2200$；跨出节点则约为 $F / 2475$。对于 LLaMA-3 那样 $F=\text{28000}$ 的模型，这大约是 11 路 TP（向下取整约 8 路，正好是一个节点的大小）。与上面一样，当恰好跨 2 个节点时我们能获得额外 2 倍带宽，因此通常可以做 16 路张量并行（$F > 2475 \cdot (Y - 8)$），理论上最多可达 19 路模型并行。

<p markdown="1" class="takeaway">**要点：** 沿大小为 Y 的轴做张量并行、前馈维度为 F 时，一旦 $Y > F / 2475$ 就会变成通信受限，这通常把我们限制在节点内 TP，至多 2 节点 TP。</p>

### 专家并行 {#expert-parallelism}

如上文所述，混合专家（MoE）模型的模型权重多了 E 倍，而 FLOPs 只多了 k 倍，这让数据并行变得困难得多。我们可以通过沿专家维度分片权重来部分缓解，即 W<sub>in</sub>[E<sub>Z</sub>, D, F]。要执行 MLP 块，我们需要引入 2 次 AllToAll，把激活发送到对应的专家。

如上所述，若这次 AllToAll<sub>Z->k</sub>([B, D, k]) 跨多个节点，其成本约为 $T_\text{AllToAll} = 2 \cdot B \cdot D \cdot (Z-8)/Z \min(8 * k / Z, 1)$，因此纯专家并行需要

$$T_\text{math} = \frac{4 \cdot B \cdot k \cdot D \cdot F}{Z \cdot C}$$

$$T_\text{comms} = \frac{4 \cdot B \cdot D \cdot (Z-8)}{W \cdot Z} \cdot \min\left(\frac{8 \cdot k}{Z}, 1\right)$$

我们要么需要 $K > Z/8$ 且 $F > \alpha \cdot (Z - 8)/k$，要么需要 $Z \gg K$ 且 $F > 8 \cdot \alpha$，其中 $\alpha = C/W$。这给出了专家并行可行的两个区间：一个是少量专家并行（约 2 节点）配较小的 $F$；另一个是较大的 $F$ 配任意大的 $Z$（最高可达 E 路专家并行）。

实践中两种情况都能见到：要么是少量专家并行（如 DeepSeek v3，其 F 非常小，跨节点专家并行规模较小且受限），要么是 F 很大的模型，这时可以在 TP 之外做相当规模的跨节点 EP。

<p markdown="1" class="takeaway">**要点：** 若 $F < 8 * C / W_\text{node}$，专家并行可以跨 1-2 个节点，成本与 TP 相近（略低）；若 $F > 8 * C / W_\text{node}$，则可以以相对较低的成本做大量专家并行（最高 $E$ 路）。</p>

### 流水线并行 {#pipeline-parallelism}

流水线并行把层拆分到不同节点上，通信成本极低，因为我们只是每隔几层发送一小批微批（microbatch）激活。历史上流水线一直受"流水线气泡"之苦，但随着新的零气泡（zero-bubble）流水线方法出现，通常可以消除气泡。

流水线的总体通信成本微乎其微：设有 $N_\text{MB}$ 个微批和 $N_\text{stages}$ 个阶段，则 $T_\text{comms per hop} = 2 \cdot B \cdot D / (W \cdot N_\text{MB})$，共 $N_\text{MB} + N_\text{stages} - 2$ 跳，因此大约

$$T_\text{total PP comms} = \frac{2BD}{W \cdot N_\text{MB}} \cdot (N_\text{MB} + N_\text{stages} - 2)$$

$$T_\text{per-layer comms} \approx 1.5 \cdot \frac{2BD}{W \cdot N_\text{layers}}$$

由于除以了 $N_\text{layers}$，这远小于其他任何成本。换句话说，从通信角度看，流水线基本是免费的。那我们为什么不干脆全用流水线呢？有几个原因：

(1) **代码复杂度：** 流水线不像其他方法那样能优雅地融入自动并行框架（如 XLA 的 GSPMD）。因为它引入微批来隐藏流水线气泡，改变了程序的结构；而定制的零气泡流水线调度要求前向与反向传播复杂地交错，进一步加剧了这个问题。

(2) **流水线让数据并行和 FSDP 变得困难：** 不做流水线的最大原因可能是它与 FSDP 和数据并行配合糟糕。ZeRO-3 分片尤其糟糕，因为它要求我们在每个微批上都 AllGather 权重，而每个微批只有 $B / N_\text{microbatches}$ 个 token 来摊销 AllGather 成本，根本行不通。此外，在反向传播中，*在最后一个微批通过某个阶段之前，我们无法对梯度做 AllReduce 或 ReduceScatter，这意味着存在大量无法重叠的通信时间。*

![](assets/gpu/pipeline-bubble.png)

*图：一个 2 阶段、2 微批的流水线示例。F 表示某阶段的前向传播，B 表示该阶段的反向传播（成本为 2 倍）。G 表示数据并行的 AllReduce，其耗时可能显著长于单个微批的时间。*

(3) **流水线气泡与步间不均衡：** 正如上面这个（糟糕的）流水线调度所示，朴素的流水线调度很容易出现大量气泡（即浪费的计算）。上图中，第二阶段在第 0 步空闲，第一阶段在第 2 到 3 步空闲，第二阶段在最后一步又空闲。虽然精心调度可以在一定程度上避免这些气泡，但我们通常仍会有一些气泡。此外，我们还必须在关键路径上把激活从一个阶段传到下一个阶段，这会带来额外开销：

![](assets/gpu/pipeline-transfer.png)

*图：一个流水线示例，红色表示传输成本。它使各阶段相对错位，并增大了流水线气泡开销。*

这些问题各有变通办法，但往往实现复杂、维护困难；流水线仍是一种相对其他方法通信成本较低的技术。

**关于延迟的提醒：** 如前所述，即使消息相当大，GPU 也难以达到完整的 AllReduce 带宽。这意味着即使理论上可以把专家并行的 AllToAll 扩展到多个节点，我们可能连总带宽的 50% 都达不到。因此我们确实会尽量把 TP 或 EP 限制在较少的节点内，以最小化延迟开销。

### 示例 {#examples}

**DeepSeek 是怎么做的？** 作为参考，[DeepSeek V3](https://arxiv.org/abs/2412.19437) 在 2048 块 H800 GPU 上训练，采用：

* 64 路专家并行（EP），跨 8 个节点
* 16 路流水线并行（PP）
* 2 路 ZeRO-1 数据并行（DP）

他们的稳态批大小为 `4096 * 15360 = 62,914,560` 个 token，即每 GPU 3 万 token。可以看到这已经相当大，但他们的模型也非常稀疏（k=8，E=256），所以需要相当大的批大小。还可以看到，64 路 EP 加 16 路 PP 总共构成 1024 路模型并行，这意味着 AllReduce 在 spine 层完成；而由于它只有 2 路，实践中我们反而获得 $2 / (2 - 1) = 2$ 倍的带宽。这也有助于降低最后的数据并行 AllReduce 与末尾流水线阶段重叠的成本。

**LLaMA-3 是怎么做的？** LLaMA-3 在 16k 块 GPU 上以 1600 万 token 的批大小训练，即每 GPU 约 1k token。他们采用：

* 节点内 8 路张量并行（TP）
* 16 路流水线并行（PP）
* 128 路 ZeRO-1 数据并行

这也是一个稠密模型，所以总体来说这些都相当简单。16 路 PP 把数据并行 AllReduce 的成本降低了 16 倍，帮助我们降低临界批大小。

### GPU 上 LLM 扩展的要点总结（TLDR） {#tldr-of-llm-scaling-on-gpus}

让我们退后一步，总结到目前为止学到的内容：

* **数据并行或 FSDP（ZeRO-1/3）需要每 GPU 约 2500 token 的本地批大小**，尽管理论上网内归约 + 纯 DP 能在一定程度上降低这个数字。
* **张量并行在约 8 路以内是计算受限的**，但超过这个规模后带宽不足以支撑，很快就会变成通信受限。这基本把我们限制在单个 NVLink 域内（即单节点，或者使用最多 72 块 GPU 的 GB200NVL72）。
* **任何跨多节点的模型并行都能进一步降低 FSDP 的成本**，所以我们常常希望混合 PP + EP + TP 来跨越多个节点、降低 FSDP 成本。
* **如果你能驾驭零气泡流水线的代码复杂度，并保持足够大的批大小以避免数据并行瓶颈，流水线并行效果很好。** 流水线通常让 ZeRO-3 变得不可行（因为你需要在每个流水线阶段都 AllGather），但可以改用 ZeRO-1。

**从高层看，这给了我们在 GPU 上分片大模型的一套配方：**

* 对于相对较小的稠密模型，只要批大小足够，激进的 FSDP 效果很好，必要时可加少量流水线或张量并行。
* 对于更大的稠密模型，1-2 节点 TP + 多节点 PP + 纯 DP 的某种组合效果很好。
* 对于 MoE，上述规则同样适用，但我们还可以做专家并行，而且通常优先于 TP。若 $F > 8 * C / W_\text{node}$，我们可以做大量跨节点专家并行；否则大致只能做 2 节点 EP。

### 习题 5：LLM Roofline {#quiz-5-llm-rooflines}

**问题 1 [B200 Roofline]：** B200 DGX SuperPod（**不是 GB200 NVL72**）节点内带宽翻倍（900GB/s 出口带宽），但横向扩展网络带宽不变（400GB/s）（[来源](https://docs.nvidia.com/dgx-superpod/reference-architecture-scalable-infrastructure-b200/latest/network-fabrics.html)）。总 FLOPs 见上文。这会如何改变模型并行与数据并行的 Roofline？

<details class="answer-box" markdown="1">
<summary>点击此处查看答案。</summary>

**答案：** 我们的 bfloat16 FLOPs/s 从 990 提升到 2250 TFLOPs，提升 2.25 倍。带宽翻倍后，节点内的 Roofline 基本不变。以 TP 为例，临界强度升到 `2250e12 / 900e9 = 2500`，因此上限变为 $Y < F / 2500$，只略高一点（而且除非节点规模增大，否则这对我们没什么帮助）。

然而跨出节点后，带宽没有增加反而让我们更难做到计算受限！例如对数据并行，临界批大小升到 `2250e12 / 400e9 = 5625`，因为我们的 GPU 在相同带宽下能做多得多的 FLOPs。

采用 72 GPU 节点的 GB200 SuperPod 通过增加出口带宽改变了这一点（[来源](https://docs.nvidia.com/dgx-superpod/reference-architecture-scalable-infrastructure-gb200/latest/network-fabrics.html#compute-fabric-576)）。

</details>

**问题 2 [如何分片 LLaMA-3 70B]：** 考虑 LLaMA-3 70B，以 bfloat16 训练，使用 Adam、优化器状态为 fp32。

1. 仅为存储权重和优化器状态，我们至少需要多少块 H100？
2. 假设我们想在 4096 块 H100 GPU 上训练 15T token，并达到了 45% 的 MFU（Model FLOPs Utilization，模型 FLOPs 利用率）。训练需要多长时间？
3. LLaMA-3 70B 的 `F = 28,672`，训练批大小约 400 万 token。在不陷入通信受限的前提下，我们最多能做多少路模型并行？在此基础上加纯 DP，能否在 4k 块芯片上保持计算受限地训练 LLaMA-3？ZeRO-3 呢？加上 8 路流水线呢？*注意：同时考虑通信成本与 GPU 显存占用。*

<details class="answer-box" markdown="1">
<summary>点击此处查看答案。</summary>

1. 权重需要 2 字节，优化器状态需要 8 字节，所以至少 700GB。每块 GPU 有 80GB HBM，因此最少需要 9 块 GPU，即（向上取整）至少 2 个 8xH100 节点。这样训练会遥遥无期，而且也存不下梯度检查点，但这给出了一个下界。
2. 总共需要 `6 * 70e9 * 15e12 = 6.3e24 bf16 FLOPs`。每块 GPU 可提供 `990e12` FLOPs，因此在 45% MFU 下我们能达到 1.8e18 FLOPs/s。于是整个训练需要 3.5e6 秒，即 40 天。
3. 节点内带宽为 450GB/s，所以上限约为 `F / 2200 = 28672 / 2200 = 13.0`。由于这不跨 2 个节点，实际上意味着我们最多做到 8 路模型并行。
   1. 这就需要 512 路 DP。首先看显存够不够。由于模型只做了 8 路分片，这意味着 `700GB / 8 = 87.5GB / GPU`，放不下，所以不行！
   2. 采用 ZeRO-3 加 8 路 TP，就是 512 路 ZeRO-3。由于我们对一切都做了激进分片，显存不会有问题。每 GPU 批大小为 `4e6 / 4096 = 976`。这相当低，远低于 DP 或 ZeRO-3 所需的约 2,475 token。所以不行。
   3. 加上 8 路流水线后，每个模型并行分片现在跨 8 个节点。如前所见，这把叶层 AllGather 的成本降低了 8 倍，因此那里的总体 AllReduce/AllGather 带宽从 400GB/s 变为 `8 * 400GB/s = 3200GB/s`。此时 Roofline 为 `990e12 / 3200e9 = 309`，应该没问题了！我们只需高效地实现流水线。

</details>

**问题 3 [Megatron-LM 超参数]：** 考虑 [Megatron-LM 仓库](https://github.com/NVIDIA/Megatron-LM)中这张展示其高 MFU 数字的图。

![](assets/gpu/megatron-hparams.png)

注意他们的序列长度处处都是 4096。对于 16B、70B 和 314B 模型，每 GPU 的 token 批大小是多少？假设数据并行是最外层的轴、并假设 bfloat16 归约，判断每个配置在理论上是计算受限还是通信受限，以及是否存在更优的配置？

<details class="answer-box" markdown="1">
<summary>点击此处查看答案。</summary>

**答案：** 先算每 GPU 的批大小。

* **16B**：每 GPU `192 * 4096 / 192 = 4096` token
* **70B**：每 GPU `384 * 4096 / 768 = 2048` token
* **314B**：每 GPU `1536 * 4096 / 3072 = 2048` token

这意味着除第一个外，其余都在每批 2k token 左右徘徊，恰好接近我们为 FSDP 算出的临界阈值。我们此前基于 spine 层归约算出的界限是每 GPU 2,475 token，这里大致适用。不过对 70B 和 314B，由于分别有 16 路和 64 路模型（PP + TP）分片，spine 层的吞吐量分别提高 2 倍和 8 倍，这意味着它们分别在约 1k 和 300 token/步时就应处于计算受限。

</details>

## 致谢与延伸阅读 {#acknowledgements-and-further-reading}

本章大量得益于许多资深 GPU 专家的帮助，包括：

* Adam Paszke，帮助解释了 GPU 上 kernel 编程的实际情况。
* Swapnil Patil，最先向我讲解 GPU 网络的工作方式。
* Stas Bekman，指出 GPU 的实测表现往往与宣称的规格不同。
* Reiner Pope，帮助厘清了 GPU 与 TPU 在硬件层面的对比。
* Frédéric Bastien，对芯片层面的内容给出了详细反馈。
* Nouamane Tazi，其在 GPU 上训练 LLM 的经验帮助改进了 Roofline 一节。
* Sanford Miller，帮助我理解 GPU 如何组网，以及 NVIDIA 的规格与现场实际部署之间的差异。

关于 GPU 有很多优秀的阅读材料，我最喜欢的一些包括：

* [SemiAnalysis：NVIDIA Tensor Core 演进史](https://semianalysis.com/2025/06/23/nvidia-tensor-core-evolution-from-volta-to-blackwell/)：一篇精彩的文章，讲述 GPU 如何从视频游戏引擎演变为 ML 加速器。
* [SemiAnalysis 对 Blackwell 性能的分析](https://semianalysis.com/2024/04/10/nvidia-blackwell-perf-tco-analysis/)：想了解下一代 NVIDIA GPU 值得一读。
* [H100 DGX SuperPod 参考架构](https://docs.nvidia.com/dgx-superpod-reference-architecture-dgx-h100.pdf)：关于大型 GPU 集群如何组网的枯燥但有用的读物。[这里](https://docs.nvidia.com/dgx-superpod/reference-architecture-scalable-infrastructure-gb200/latest/network-fabrics.html#compute-fabric-576)是一份关于 GB200 系统的类似文档。
* [Hot Chips 上关于 NVLink Switch 的演讲](https://hc34.hotchips.org/assets/program/conference/day2/Network%20and%20Switches/NVSwitch%20HotChips%202022%20r5.pdf)：关于 NVLink 与 NCCL 集合通信的有趣读物，尤其包括网内归约。
* [DeepSeek-V3 技术报告](https://arxiv.org/pdf/2412.19437)：一份大型半开放 LLM 训练报告的优秀范例，描述了他们如何选择分片方案。
* [如何优化 CUDA 矩阵乘法](https://siboehm.com/articles/22/CUDA-MMM)：一篇很棒的博客，讲述如何用 CUDA Core 实现高效矩阵乘法，并着眼于 GPU 上的缓存一致性。
* [HuggingFace Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook)：GPU 上 LLM 并行的指南，本章部分灵感来源于此。
* [从第一性原理让深度学习 Go Brrrr（Making Deep Learning Go Brrrr From First Principles）](https://horace.io/brrr_intro.html)：更侧重 GPU 与 PyTorch 的 LLM Roofline 与性能工程教程。
* [Cornell《理解 GPU 架构》网站](https://cvw.cac.cornell.edu/gpu-architecture)：与本书类似的指南，更具体地对比 GPU 与 CPU 的内部结构。

## 附录 A：GB200 会带来哪些变化？ {#appendix-a-how-does-this-change-with-gb200}

Blackwell 引入了一系列重大网络变化，包括 NVLink 5，其总 NVLink 带宽翻倍（900GB/s）。B200 仍像 H100 一样采用 8 GPU 节点，但 GB200 系统（将 B200 GPU 与 Grace CPU 组合）引入了大得多的 NVLink 域（NVL72 中为 72 块 GPU，理论上最多 576 块）。更大的 NVLink 域也有效提高了节点出口带宽，从而降低了节点层面之上的集合通信成本。

![](assets/gpu/b200-node.png)

*图：展示 GB200 NVL72 单元如何构成的示意图，包含 18 台交换机和 72 块 GPU。*

节点内，带宽从 450GB/s 提升到 900GB/s 并没有带来太大差别，因为每块 GPU 的总 FLOPs/s 也翻倍了。我们的 Roofline 基本不变，不过由于 NVLink 带宽好得多，专家并行变得更容易。

跨出节点后，变化更大。下面是来自[这里](https://docs.nvidia.com/dgx-superpod/reference-architecture-scalable-infrastructure-gb200/latest/network-fabrics.html#compute-fabric-576)的 SuperPod 示意图。

![](assets/gpu/gb200-superpod.png)

*图：一个包含 576 块 GPU 的 GB200 DGX SuperPod 示意图。*

可以看到，每节点出口带宽升至 `4 * 18 * 400 / 8 = 3.6TB/s`，高于 H100 的 400GB/s。由于每芯片 FLOPs 也翻倍，这把有效的跨节点 Roofline 改善了约 4 倍。现在我们可能开始要担心瓶颈是否出现在节点层面，而非横向扩展层面。

**Grace Hopper：** NVIDIA 还销售 GH200 和 GB200 系统，将若干 GPU 与一颗 Grace CPU 配对。例如，GH200 含 1 块 H200 和 1 颗 Grace CPU，而 GB200 系统含 2 块 B200 和 1 颗 Grace CPU。这种系统的一个优势是 CPU 通过全带宽 NVLink 连接（称为 NVLink C2C）与 GPU 相连，因此 CPU 到 GPU 的带宽非常高，便于把参数卸载到主机 RAM。换句话说，在 GH200 上，访问主机内存的带宽与访问另一块 GPU 的 HBM 相同（在 GB200 上至多为其一半）。

## 附录 B：更多网络细节 {#appendix-b-more-networking-details}

下面是一台 NVLink 4 交换机的示意图。共有 64 个 NVLink4 端口（每个使用 2 条物理通道），以及一个处理通道间交换的大型交叉开关（crossbar）。相比之下，TPU 使用带反射镜的光交换机，可以动态重配置。

![](assets/gpu/nvlink4.png)

*图：单个 NVLink4 交换机的底层视图。*

在每一层，我们都可能受限于可用链路带宽或交换机总带宽。

* **节点层：** 节点层面有 4 * 1.6TB/s = 6.4TB/s 的 NVSwitch 带宽，但 8 块 GPU 每块只能向交换机输出 450GB/s，意味着节点内实际峰值带宽为 450e9 * 8 = 3.6TB/s（全双工）。
* **SU/leaf 层：** SU 层面有 8 台交换机以全互连方式连接 32 个节点，每节点 1x400 Gbps Infiniband。这给出 8 * 32 * 400 / 8 = 12.8TB/s 的节点出口带宽，而交换机层面有 8 * 1.6TB/s = 12.8TB/s，两者恰好一致。
* **Spine 层：** spine 层面有 16 台交换机以 2x400 Gbps 链路连接 32 台 leaf 交换机，因此出口带宽为 32 * 16 * 400 * 2 / 8 = 51.2TB/s。与 leaf 交换机不同，spine 交换机的全部 64 个端口都朝下，因此每台交换机可承载 64 * 400 / 8 = 3.2TB/s 的流量，交换机层面共 16 * 3.2TB/s = 51.2TB/s，再次精确吻合。

折算到每块 GPU，节点层有 450GB/s 的 GPU 到 GPU 带宽，SU 层和 spine 层则各有 50GB/s。

**GPU 实测 AR 带宽：**

![](assets/gpu/gpu-all-reduce-bw.png)

*图：8xH100 集群上的 AllReduce 带宽（节点内，SHARP 关闭）。*

TPU v5p 带宽（1 个轴）：

![](assets/gpu/tpu-all-reduce-bw.png)

*图：TPU v5p 4x4x4 集群上的 AllReduce 带宽（沿一个轴）。*

AllGather 带宽如下：

![](assets/gpu/gpu-all-gather-bw.png)

*图：8xH100 集群上的 AllGather 带宽（节点内）。*

![](assets/gpu/tpu-all-gather-bw.png)

*图：TPU v5e 8x16 集群上的 AllGather 带宽（沿一个轴）。*

**关于 AllToAll 成本的更多讨论：**

这里我们可以把近似式 $\min(K / Z, 1) * (Z - 1) / Z$ 与真实值 $(1 - ((Z - 1) / Z) ** K) * (Z - 1) / Z$ 作比较。除了在 $Z$ 较小时，两者都很接近。

![](assets/gpu/all-to-all-approx.png)

*图：随着分片数增加，不规则（ragged）AllToAll 的近似成本与真实成本的对比。*


[^1]: GPU 的 Tensor Core 是 SM 中的矩阵乘法子单元，而 TPU 的 TensorCore 是包含 MXU、VPU 及其他组件的总括单元。

[^2]: NVIDIA 对此没有一个好名字，所以我们只是在几个糟糕选项中选了最好的一个。Warp Scheduler 主要是向一组 CUDA core 派发工作的单元，但我们在这里用它指代控制单元及其控制的那组核心。

[^3]: 尽管 SM 相互独立，但由于它们共享容量有限的 L2 缓存，为了峰值性能往往被迫协同工作。

[^4]: 较新的 GPU 支持 FMA（Fused-Multiply Add，融合乘加）指令，严格来说每周期执行两个 FLOP，NVIDIA 毫不客气地利用这一点把标称规格翻倍。

[^5]: 历史上，在 Tensor Core 出现之前，CUDA core 是 GPU 的主要组件，用于渲染，包括光线-三角形求交和着色。在今天的游戏 GPU 上，它们仍承担大部分渲染工作，而 TensorCore 用于升采样（DLSS），让 GPU 以较低分辨率渲染（像素更少 = 工作量更小），再用 ML 进行上采样。

[^6]: NVIDIA 不公开太多 TC 硬件细节，所以这更多是猜测而非确凿事实——当然，它也没有说明 TC 是如何实现的。我们知道 V100 每 TC 每周期可执行 256 FLOPs，A100 为 512，H100 为 1024；B200 的细节虽未公布，但似乎很可能约为 2048 FLOPs/TC/周期，因为 `2250e12 / (148 * 4 * 1.86e9)` 约为 2048。更多细节可在<a href='https://forums.developer.nvidia.com/t/how-to-calculate-the-tensor-core-fp16-performance-of-h100/244727'>这里</a>确认。

[^7]: 在 Ampere 中，Tensor Core 可以由单个 warp 喂数据；在 Hopper 中需要整个 SM（warpgroup）；在 Blackwell 中则由 2 个 SM 喂数据。Blackwell 中的矩阵乘法也变得如此之大，以至于参数（特别是累加器）已放不进寄存器内存/SMEM，因此 Blackwell 增加了 TMEM 来解决这个问题。

[^8]: 被调度到给定 SM 上的 warp 称为"驻留"（resident）。

[^9]: 严格来说，L2 缓存一分为二，因此在 H100 上一半的 SM 各自可访问 25MB。两半之间有一条链路相连，但带宽较低。

[^10]: L2 缓存由所有 SM 共享这一事实，实际上迫使程序员以相当协调的方式运行各个 SM，尽管它们在原理上是独立单元。

[^11]: 虽然 NVIDIA 推出过 B100 这一代产品，但它们只短暂销售和生产过，据称是因为设计缺陷使其无法接近宣称的规格运行。由于发热和功耗问题，它们在不降频的情况下难以达到峰值 FLOPs。

[^12]: 在深度学习热潮之前，GPU（"Graphics Processing Units"，图形处理器）做的确实是图形——主要服务于视频游戏。视频游戏用数百万个小三角形表示物体，游戏把这些三角形渲染（或称"光栅化"）成 2D 图像，每秒 30-60 次地显示在屏幕上（这个频率称为帧率）。光栅化需要把这些三角形投影到相机的坐标系中，并计算哪些三角形覆盖哪些像素，每秒数十亿次。可以想象，这非常昂贵，而这还只是开始。接下来还要为每个像素着色，把与光线相交的若干个半透明三角形的颜色混合起来。GPU 被设计为极快地执行这些操作，同时兼顾通用性：你需要同时运行许多不同的 GPU 工作负载（称为"shader"，着色器），没有任何单一操作占主导。因此，面向消费级图形的 GPU 也能做矩阵乘法，但那不是它们的主要功能。

[^13]: node（节点）一词含义过载，可以指两件事：NVLink 域，即通过 NVLink 互连全连接的一组 GPU；或连接到同一 CPU 主机的一组 GPU。在 B200 之前两者通常一致，但在 GB200 NVL72 中，NVLink 域有 72 块 GPU，而每台主机只连接 4 块 GPU。本书中 node 指 NVLink 域，但这一用法存在争议。

[^14]: 有人向我这样描述 NVLink：它像是一条强化版 PCIe 连接，延迟和协议开销都很低，但并非为可扩展性/容错而设计；而 InfiniBand 更像以太网，为更大的有损网络而设计。

[^15]: 这里的全双工指每个方向 25GB/s，两个方向相互独立。链路上总共可传 50GB/s，但每个方向至多 25GB/s。

[^16]: 例如，Meta 训练 LLaMA-3 所用的数据中心网络就与这里的描述大不相同：它使用以太网、三层交换结构，且顶层交换机超额订阅。

[^17]: 也可以这样想：每块 GPU 把自己大小为 $\text{bytes} / N$ 的分块发给其余 $N - 1$ 块 GPU，总通信量为 $(N - 1) * N * bytes / N$ 字节，得到相同的答案。

[^18]: 真实成本其实是

    $$(1 - \left(\frac{Z - 1}{Z}\right)^K) \cdot \frac{Z - 1}{Z}$$

    即 $K$ 次掷骰子中不同结果的期望数量，但它与所给近似非常接近。详见附录。
