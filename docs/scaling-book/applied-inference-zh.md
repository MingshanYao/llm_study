*本节将探讨服务 LLaMA-3 需要哪些条件，以及能做到多高的效率。和上一个"应用"章节一样，请先试着用纸笔自己算出答案，再查看解答！*

## LLaMA 的服务方案是怎样的？ {#whats-the-llama-serving-story}

让我们先回顾一下 LLaMA 3-70B 的结构（参见[第 6 节](applied-training-zh.html)）：

| **超参数**                  | **值** |
| --------------------------- | :-------: |
| $n_\text{layers}$ (L)     |    80     |
| $d_\text{model}$ (D)      |   8,192   |
| $d_{ff}$ (F)              |  28,672   |
| $n_\text{heads}$ (N)      |    64     |
| $n_\text{kv heads}$ (K)   |     8     |
| $d_\text{qkv}$ (H)        |    128    |
| $n_\text{embeddings}$ (V) |  128,256  |

让我们从一个简单的问题开始：**我们应该在什么硬件上提供服务？**答案基本上就是：每美元 FLOPs 最便宜的那个。[^1] 因此，我们通常希望在 TPU v5e 上部署服务，这是我们当前专用的推理芯片（成本来自 [Google Cloud 定价](https://cloud.google.com/tpu/pricing)，截至 2025 年 2 月）：

| **TPU 类型** | **bfloat16 FLOPs/s** | **Google Cloud 美元 / 小时** | **FLOPs / 美元** |
| ------------ | :------------------: | :-------------------------: | :-----------: |
| H100         |        9.9e14        |            10.8 美元            |    3.3e17     |
| v5p          |       4.59e14        |            4.2 美元             |    3.9e17    |
| v5e          |       1.97e14        |            1.2 美元             |  **5.9e17**  |

每块 TPU v5e 只有 16GB 的 HBM，这要求我们对模型进行相当激进的分片。我们先来思考一些可能对我们重要的基本量：

**问题：**LLaMA 3-70B 每个 token（词元）的 KV 缓存有多大？*可以假设我们以 int8 存储它们。这决定了在给定拓扑上我们的批大小能有多大。*

<details class="answer-box" markdown="1">
<summary>想清楚之后点击这里！</summary>

LLaMA 3-70B 有 8 个 KV 头，因此每个 token 的大小为 `2 * K * H * L = 2 * 8 * 128 * 80 = 160kB`。

**注意这个数字有多大！**如果序列长度为 32k token（这是常见情况），就会占用 `160e3 * 32,768 = 5.3GB / sequence`。对于 BS=240，这就是 1.3TB！由于每块 TPU v5e 只有 16GB，仅仅为了装下这么多内存，我们就需要大约 `(70e9 + 1.3e12) / 16e9 = 86` 块 TPU v5e 芯片。还要注意，与 70GB 的模型参数相比，这个数字有多么庞大。

</details>

**问题：**假设我们想以批大小 32、序列长度 8192 来服务 L3 70B，并且所有内容（参数和 KV）都用 int8。这总共会使用多少内存？我们能用来服务它的最小切片是什么？

<details class="answer-box" markdown="1">
<summary>答案</summary>

由于 int8 下我们的 KV 为 `160e3` 字节，KV 总内存为 `160e3 * 8192 * 32 = 41.9e9` 字节。参数为 `70e9` 字节，因为每个参数占 1 字节。因此，总内存用量为 `41.9e9 + 70e9 = 112GB`。

我们能用的最小切片需要 `112e9 / 16e9 = 7` 块 TPU，即（向上取到偶数规模）TPU v5e `4x2`。这会非常紧凑，考虑到其他开销我们可能刚好装不下，所以可能至少需要一个 `4x4`（或者降低批大小）。

</details>

**问题：**在 TPU v5e `4x2` 上、以这个批大小和量化方式，每个解码步骤的延迟大约是多少？吞吐量（token / 秒 / 芯片）是多少？`4x4` 呢？*假设我们的 FLOPs 以 bfloat16 执行，且所有内容完全分片。*

<details class="answer-box" markdown="1">
<summary>答案</summary>

我们可以套用上一节的公式：

$$\begin{align*}
\tiny \text{Theoretical Step Time (General)} = \underbrace{\frac{\text{Batch Size} \times \text{KV Cache Size}}{\tiny \text{Total Memory Bandwidth}}}_{\text{Attention (always bandwidth-bound)}} + \underbrace{\max\left(\frac{2 \times \text{Batch Size} \times \text{Parameter Count}}{\text{Total FLOPs/s}}, \frac{\text{Parameter Size}}{\text{Total Memory Bandwidth}}\right)}_{\tiny \text{MLP (can be compute-bound)}}
\end{align*}$$

这里我们的临界批大小约为 120，因为参数是 int8 而 FLOPs 是 bfloat16。我们也可以手动计算右侧的最大值，但那基本上是我们已经做过好几次的计算。**因此，我们的 MLP 和注意力都深深处于内存受限区间。**

那么严格从内存带宽来看，我们的步时间基本就是 `(KV size + param size) / (8 * HBM bandwidth) = 112e9 / (8 * 8.2e11) = 17ms`。**所以理论上我们的步时间约为 17ms。**吞吐量将是 `32 / .017 = 1882 tokens / sec`，即 `1882 / 8 = 235 tokens / sec / chip`。

这里有一个需要检查的注意点：我们的矩阵乘法是否可能受 ICI 限制。这里我们可以为它分配 2 个轴，因此理论上只有当 $Y > 2 * F / 2200 = 2 * 28672 / 2200 = 26$ 时才会受 ICI 限制，所以我们完全没问题！

如果跑在 `4x4` 上，ICI 方面仍然没问题，延迟会降到 `17 / 2 = 8.5ms`，但每芯片吞吐量保持不变。

</details>
### 思考吞吐量 {#thinking-about-throughput}

让我们花点时间纯粹思考吞吐量。当我们为吞吐量优化时，我们希望处于计算受限状态，也就是接近用满 TPU MXU 的算力。通常这意味着我们希望批大小尽可能大，从而做尽可能多的工作。

**问题：**在 TPU v5e 上，使用 bfloat16 权重和激活时，批大小需要多大才能让我们的矩阵乘法计算受限？如果权重用 int8 但 FLOPs 以 bfloat16 执行呢？int8 权重加 int8 FLOPs 呢？

<details class="answer-box" markdown="1">
<summary>答案</summary>

如第 7 节所讨论的，对任何满足 $B \ll D, F$ 的 bfloat16 矩阵乘法，我们有

$$\begin{equation*}
T_\text{math} > T_\text{comms} \leftrightarrow \frac{2BDF}{2DF} \geq \frac{\text{TPU bfloat16 FLOPs/s}}{\text{HBM bandwidth}} = 240
\end{equation*}$$

当权重为 int8 时，分母少了 2 倍因子，于是 $2BDF / DF = 2B > 240$，等价于 $B > 120$，是之前临界批大小的一半。这对我们非常有帮助！当做 int8 权重加 int8 FLOPs 时，必须使用 TPU FLOPs/s 的 int8 数值，它从 bfloat16 的 1.97e14 变为 3.94e14，几乎翻倍。这意味着我们又回到了起点，约 $B > 240$。

int8 权重加 bfloat16 FLOPs 的情况相当常见，因为无损地量化参数往往比做低精度算术更容易。

</details>

**问题：**使用 bfloat16、int8 和 int4（KV 和参数都用），在 8k 上下文下，能服务 LLaMA 3-70B 的最小 TPU v5e 拓扑是什么？*这一题可以认为 KV 缓存小到可以忽略。*

<details class="answer-box" markdown="1">
<summary>答案</summary>

这很简单！如果我们能接受很小的批大小，那么唯一的限制就是把参数内存装进 HBM，即 `ceil(num_params * sizeof(dtype) / HBM per TPU)`，也就是 `ceil(70e9 * sizeof(dtype) / 16e9)`，再取整到最近的合理拓扑（2 的某个倍数）：

| dtype | 参数大小 | 每 token KV 大小（字节） | 最少 TPU v5e 数 | 实际最小切片 | KV 缓存可用剩余 HBM | 8k 下 KV 缓存数量 |
| :---: | :--------: | :---------------------: | :----------: | :--------------: | :-------------------------: | :----------------: |
| bf16  |   140GB    |          324kB          |     8.75     |  4x4 = 16 芯片  |             116             |         43         |
| int8  |    70GB    |          162kB          |     4.38     |  4x2 = 8 芯片   |             58              |         43         |
| int4  |    35GB    |          81kB           |     2.19     |  2x2 = 4 芯片   |             29              |         43         |

这很酷！它告诉我们，如果愿意，我们可以把 LLaMA 70B 装进一个 TPU v5e 2x2。不过你会注意到 KV 缓存的数量非常少。那就是我们的批大小！这意味着我们的 FLOPs 利用率会非常糟糕。我们会非常乐意使用更大的拓扑，把批大小推到 240。

</details>

**问题：**假设我们使用这些拓扑上能装下的最大批大小，每个生成步骤的延迟大约是多少？

<details class="answer-box" markdown="1">
<summary>答案</summary>

这也很简单，因为我们选择批大小就是为了填满全部 HBM！这只是问把整整一块 TPU v5e 的字节加载进 MXU 需要多久。就是 `v5e HBM / v5e HBM memory bandwidth = 16GB / 8.2e11 = 19ms`，所以是 **19ms / 步**。假设我们生成长度的中位数为 512 token，那么每次解码约需 9 秒。注意，用更小的批大小可以获得略好一些的延迟，例如如果只考虑 int4 的模型参数，我们的最小延迟约为 10ms / 步，因为 HBM 不再被占满。

</details>

<p markdown="1" class="takeaway">**要点**：我们总可以通过"把模型的全部参数从 HBM 加载进 MXU 需要多久"来给出解码延迟的下界。当 KV 缓存很小时，可以把每一层看作只是逐块加载权重然后丢弃。除非我们使用很大的批大小或大量设备间通信，这通常是一个合理的界（1.5 倍以内）。当批大小更大时，我们还需要对 KV 缓存加载建模，因为它会超过参数成为主导。</p>

同样，在 FLOPs 受限区间（例如训练或大批量推理），我们可以使用 $\text{Total FLOPs} / (N \cdot C) = 2 \cdot \text{param count} \cdot B / (N \cdot C)$ 这个下界，它假设没有通信。

**问题：**对上述每种情况，这给出的每芯片吞吐量是多少（以查询 / 秒 / 芯片计）？*可以假设我们的解码长度中位数为 512 token。*

<details class="answer-box" markdown="1">
<summary>答案</summary>

这是个重要的问题，因为它与每 token 成本完全正相关。

在中位解码长度的假设下，我们的吞吐量就是 $B / (\text{per-step latency} \cdot \text{median steps} \cdot N) \approx 43 / (0.019 * 512 * N)$。这给出大约 $(4.42 / N)$ QPS，代入 $N$ 得到：

|  dtype   | QPS / 芯片 |
| :------: | :--------: |
| bfloat16 |    0.27    |
|   int8   |    0.55    |
|   int4   |    1.11    |

注意这相当乐观，因为它完全忽略了前向传播的工作内存（分配给激活和注意力的内存）。有了 Flash Attention 这不算离谱，但也不现实。真实数字可能只有这里的一半左右。要追求绝对最大吞吐量，我们大概想把芯片数增加一倍以上，并显著增大批大小。

</details>

**问题：**如果把上述每个例子的拓扑翻倍，我们的峰值吞吐量会如何变化？

<details class="answer-box" markdown="1">
<summary>答案</summary>

如果在 bfloat16 下使用 4x8 切片，KV 缓存将剩余 372GB，这让我们可以把批大小提高到 140。由于步时间保持不变，吞吐量将是 `14.39 / num_chips`，即

|       dtype       | QPS / 芯片 |
| :---------------: | :--------: |
| bfloat16（4x8 上） |    0.45    |
|   int8（4x4 上）   |    0.90    |
|   int4（2x4 上）   |    1.80    |

进一步增大还能带来更大的收益！最重要的结论是：在受 KV 缓存大小限制时，**最小的拓扑并不总是性能最好的拓扑**。

</details>

**问题：**现在来深入探讨分片问题。假设我们想在 TPU v5e 4x8 上以 bfloat16 提供服务。在生成期间，我们的模型在 TPU v5e 4x8 上应采用什么分片方式？我们能避免通信受限吗？

<details class="answer-box" markdown="1">
<summary>答案</summary>

如上一节所讨论的，生成期间的分片实际上只有一个选择：模型并行。在变成通信受限之前我们能做多少？正如上一节讨论过的，我们的模型大致在满足下式时变为通信受限：

$$Y > \frac{F \cdot M_Y}{2200}$$

对 LLaMA 3-70B，我们有 `F = 28,672`，所以如果做 2 个轴的模型分片，这给出大约 $Y = 28672 \cdot 2 / 2200 = 26$，因此一般来说我们可以扩展到约 16 块芯片而不通信受限，这允许使用 `4x4` 但不能用 `4x8`。通常，由于我们无法完美地重叠计算，这个估计甚至过于乐观。

**要点：我们实际上无法用纯模型并行在 4x8 上提供服务。**这里我们能做到的最好是 4x2，或者_也许_ 4x4。

不过，正如我们讨论过的，当批大小较小时，我们往往可以做更多的模型并行而不显著损害吞吐量，因为我们的模型是内存带宽受限而非 FLOPs 受限。我们之前说过这个值大约是 $Y=F / (8\cdot B)$，所以如果批大小为 64，理论上可以做到 `Y = 28,672 / (8 * 64) = 56` 路模型并行才会受 ICI 限制。为了验证这一点，我们可以看单个矩阵乘法的 $T_\text{ici comms}$、$T_\text{hbm comms}$ 和 $T_\text{math}$。显然有：

$$\begin{align*}T_\text{ici comms} = \frac{2BD}{W_\text{ici}} && T_\text{hbm comms} = \frac{2DF}{Y \cdot W_\text{hbm}} && T_\text{math} = \frac{2BDF}{Y \cdot C}\end{align*}$$

对 `4x8`，这给出 $T_\text{ici comms}$ = `(2 * 64 * 8192) / 9e10 = 12us`，$T_\text{hbm comms}$ = `(2 * 8192 * 28,672) / (32 * 8.2e11) = 18us`，$T_\text{math}$ = `(2 * 64 * 8192 * 28,672) / (32 * 1.97e14) = 5us`，所以理论上我们仍受 HBM 带宽限制，这很好！*注意，从 `4x4` 扩展到 `4x8` 从吞吐量角度看可能没什么帮助，但会降低我们的延迟！*

如果看 int8 和 int4 配置，我们_可以_用纯模型并行来做。所以我们到了一个节点：量化带来的实际优势超越了更快的 FLOPs——它让我们在通信受限之前能使用更大的批大小。**所以这个故事的结局是：我们无法在 4x8 上达到峰值吞吐量，但对 int8 和 int4 配置我们可以做纯模型并行。**

</details>

<p markdown="1" class="takeaway">**提示**：有用的模型并行的最大规模取决于 $d_{ff}$ 以及你对模型分片所用的轴数。最大值通常在 8 到 32 之间，取决于模型大小。你可以超越这个限制来改善延迟，代价是损失一些吞吐量。</p>

### 预填充呢？ {#what-about-prefill}

我们这里基本忽略了预填充，因为它要简单得多。让我们把几个概念结合起来，思考端到端的图景。

**问题：**假设我们在预填充期间达到 40% 的 FLOPs 利用率。在 16 块 TPU v5e 芯片上，长度为 8192 的预填充需要多久？

<details class="answer-box" markdown="1">
<summary>答案</summary>

在 8k token 时，我们牢牢处于计算受限状态，所以只需要考虑 FLOPs。我们知道模型有 `70e9` 个参数，因此每次前向传播使用 `2 * 70e9 * B` FLOPs。假设 40% MFU（FLOPs 利用率），这给出约 `2 * 70e9 * 8192 / (16 * 1.97e14 * 0.4) = 0.91s` 的运行时间。与我们之前看到的那些数字相比，这其实相当长！

</details>

**问题：**假设预填充长度中位数为 8192 token，解码长度中位数为 4096 token。设生成批大小为 32。平均每步有多少序列完成解码？平均每步有多少 token 从我们的 KV 缓存中被逐出？

<details class="answer-box" markdown="1">
<summary>答案</summary>

这比较直接。由于解码长度中位数为 4096 token，大约每 1 / 4096 个 token 就有一个序列完成。给定批大小 32，这意味着每步有 `32 / 4096` 个序列被逐出。由于我们的 KV 缓存长度约为 `8192 + 4096`，这就是每步逐出 `32 * (8192 + 4096) / 4096 = 96` 个 token。通用公式为 $B * (P + G) / G$，其中 $P$ 和 $G$ 是预填充和生成长度。

</details>

**问题：**假设我们做分离式服务，预填充长度中位数为 8192，解码长度中位数为 512。假设采用上面算出的 bfloat16 预填充和生成延迟。要让两者都完全饱和，你需要什么比例的预填充:生成服务器？

<details class="answer-box" markdown="1">
<summary>答案</summary>

这是个挺有趣的问题。设 $P$ 为预填充服务器数量，$G$ 为生成服务器数量。一般来说这是一个流水线问题：我们以 `P / prefill_latency` 的速率输入序列，并以 `B * G / (generate_latency * median_decode_length)` 的速率消费它们。我们之前算出每个预填充步 `910ms`，批大小 43 时每个解码步 `19ms`。因此我们需要 `P / 0.91 = 43 * G / (0.019 * 512)`，即 `P = 4G`，也就是说预填充服务器数量约需是生成服务器的 4 倍！

</details>

## 可视化延迟与吞吐量的权衡 {#visualizing-the-latency-throughput-tradeoff}

继续以 LLaMA 70B 为例，让我们实际看看生成期间不同批大小下的延迟和吞吐量。正如上一节对 PaLM 模型所展示的，这给出一条吞吐量/延迟的帕累托前沿。我们假设 16 路张量并行，因为这是在 MLP 块中保持计算受限的前提下可用规模的一个合理上界。这里我们使用 TPU v5e 4x4 拓扑。**滑块控制序列长度，让你看到更大 KV 缓存的影响。**

> 📊 交互图表（LLaMA 3-70B 延迟/吞吐量 Pareto 前沿（拖动滑块改变上下文长度））：Markdown 无法嵌入交互组件，请打开同目录的 `applied-inference-zh.html` 查看与操作。

*图：LLaMA 3-70B（int8 权重，16 路张量并行）在 TPU v5e 4x4 上的每芯片吞吐量与每 token 延迟的关系，每条曲线沿批大小扫描。拖动滑块改变上下文长度；每条曲线止于 KV 缓存能装进 HBM 的最大批大小。*

* **看看成本与延迟之间的权衡有多剧烈。**以每 token 延迟翻倍为代价，我们可以把每 token 成本降低约 100 倍。此外，我们的延迟范围可以从低批大小时的 5.5ms 一直到超大批大小时的 20ms。
* 注意在 2k 上下文时，吞吐量在触及 BS 120 的 Roofline 后基本在约 1 token / ms / 芯片处进入平台期（这里是 120，因为我们用 int8 权重但 bf16 FLOPs）。然而随着序列长度增加，内存再也装不下这个批大小，所以我们永远达不到完全饱和点。
* 注意在相同吞吐量下，大批大小时的延迟要高得多，因为 KV 加载（而非参数加载）成为主导。

把成本和延迟的来源拆解为参数加载时间、KV 加载时间和 FLOPs 时间，我们可以更好地理解这一点。阴影区域是我们预期 MLP 块处于计算受限的范围。

> 📊 交互图表（LLaMA 3-70B 解码步时间分解（拖动滑块改变上下文长度））：Markdown 无法嵌入交互组件，请打开同目录的 `applied-inference-zh.html` 查看与操作。

*图：LLaMA 3-70B 在 TPU v5e 4x4 上每个解码步的时间随批大小的变化，拆分为参数加载、KV 缓存加载和 FLOPs。总时间为 KV 加载时间加上参数加载与 FLOPs 中较大者。拖动滑块改变上下文长度。*

这讲述了一个相当完整的故事。可以看到最初参数加载占延迟的绝大部分，直到批大小足够大，FLOPs 和 KV 加载才变得更显著。值得注意的是，在所有大于 2048 的序列长度下，我们花在 KV 缓存加载上的时间都比花在 FLOPs 上的多！**所以虽然增大批大小可以提高硬件利用率，但在长上下文下 KV 加载总是主导总步时间。**

<p markdown="1" class="takeaway">**要点：**对 LLaMA 3-70B，在几乎所有这些配置中我们都强烈受 KV 缓存内存带宽限制（也受 HBM 限制），这凸显了减小 KV 缓存大小对生成吞吐量有多么重要。还要注意这里的延迟/吞吐量权衡依然多么剧烈。</p>

<details class="answer-box" markdown="1">
<summary>这段代码相当简单。</summary>

下面是计算这些 Roofline 的代码：

```py
import numpy as np

num_chips = 16  # we fix 16 as the amount of total model parallelism we do
bytes_per_param = 1  # int8 means 1 byte per param
param_count = 70e9
param_size = bytes_per_param * param_count
sequence_length = 8192  # can vary this

hbm_bandwidth = 8.20E+11  # v5e
flops = 1.97E+14  # v5e

def kv_cache_size(bs):
    return 2 * bs * 128 * 8 * 80

def min_topology(bytes):
    return 2 ** np.ceil(np.log2(bytes / 16e9))

def get_max_batch_size(
    num_chips: int,
    sequence_length: int,
    param_size: float,
) -> int:
  batch_sizes = np.arange(1, 1024)
  kv_sizes = kv_cache_size(sequence_length * batch_sizes)
  required_chips = min_topology(kv_sizes + param_size)
  return batch_sizes[required_chips <= num_chips].max()

max_batch_size = get_max_batch_size(
    num_chips=num_chips,
    sequence_length=sequence_length,
    param_size=param_size,
)  # get the largest batch size that can fit
batch_sizes = np.arange(1, max_batch_size + 1)
kv_sizes = kv_cache_size(sequence_length * batch_sizes)

kv_comms_time = kv_sizes / (num_chips * hbm_bandwidth)

param_comms_time = param_size / (num_chips * hbm_bandwidth)
param_comms_time = np.asarray([param_comms_time] * batch_sizes.shape[0])

flops_time = 2 * param_count * batch_sizes / (num_chips * flops)  # roughly true in a 2ND sense

mlp_time = np.maximum(flops_time, param_comms_time)
attn_time = kv_comms_time  # always bandwidth-bound for generate

latency = 1000 * (mlp_time + attn_time)
throughput = batch_sizes / (latency * num_chips)
```

注意我们非常明确地把延迟拆成两个来源：KV 加载和参数加载，以及延迟受 FLOPs 或通信中较大者的限制。

</details>

## 习题 {#worked-problems}

这里有几道例题。其中一些重复了上面已经推导过的内容，但可能有教学价值。

**问题 1：**LLaMA 3-405B 每次前向传播每 token 使用多少 FLOPs？假设我们受 FLOPs 限制，在 TPU v5e 的 N 块芯片上单次前向传播的下界是多少？如果我们受通信限制呢？*忽略模型装不进单块芯片这一事实。*

**问题 2：**假设我们想以 BS240、int8 权重和 int8 KV 缓存来服务 LLaMA 3-8B。(a) 模型参数 (b) KV 缓存 (c) 峰值工作激活（大约）各使用多少字节？能运行它的最小拓扑是什么？

**问题 3：**你会如何在 TPU v5e 上服务 LLaMA 3-405B？假设 int8 权重和 bfloat16 FLOPs。设硬性限制为 15ms / token，我们能达到的最高吞吐量配置是什么？理论最小步时间是多少？

**问题 4：**学习 LLM 最好的方式是从零实现一个。搭建完整的训练流水线既麻烦又昂贵，但把你能[从 HuggingFace 下载](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct/)的训练好的权重变成一个能工作的推理实现，是极具启发性的。大致来说，你应该尝试做以下事情：

1. 下载 LLaMA 3 8B 权重并在 Colab 中加载。可视化这些权重（我喜欢用 [TreeScope](https://github.com/google-deepmind/treescope) 做这件事），看看你能否识别每个张量。数一数参数数量。它与你的预期一致吗？MLP 与注意力各占多少？

2. 实现模型的完整前向传播。你不需要操心预填充/解码或任何花哨的东西。只要做到能输入一个序列并得到合理的下一 token 概率即可。你应该能输入一个提示词、得到概率、选出概率最高的那个，然后重复。这是缓慢但可用的采样。尽量只以 LLaMA-3 论文为参考，但 [`jax-ml/jax-llm-examples/llama3`](https://github.com/jax-ml/jax-llm-examples/tree/main/llama3) 仓库可以作为细节的良好参考（小心位置嵌入和因果掩码）。你的目标是让模型输出连贯的 token。*只要能拿到超过 16GiB 的 HBM，这一切都可以在单块 TPU 上运行。*

3. 现在是让它更快的时候了。实现 KV 缓存：保存一次前向传播的 key/value 激活，并在后续前向传播中对它们做注意力。这会让你的采样循环快得多。

4. 实现独立的预填充和解码服务器。你可以在不同的芯片组上运行它们。预填充一次只处理单个提示词，然后把它发送给处理成批 token 的批式解码服务器。

5. 用 Pallas 实现 Flash Attention。这会让注意力高效得多。*我认为最好尝试不看参考自己实现。*

<h3 markdown="1" class="next-section">第 8 部分到此结束！第 9 部分将深入探讨 XLA 与 TPU 性能剖析，点击[这里](profiling-zh.html)。</h3>


[^1]: 这并不总是成立，有时更多的 HBM 或 ICI 带宽比 FLOPs 更关键，但这是一个不错的经验法则。
