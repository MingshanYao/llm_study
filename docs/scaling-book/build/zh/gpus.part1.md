## GPU 是什么？ {#what-is-a-gpu}

一块现代机器学习 GPU（例如 H100、B200）本质上就是一大堆专精于矩阵乘法的计算核心（称为 **Streaming Multiprocessor**，即 **SM**），连接着一根高速显存（称为 **HBM**）。下面是一张示意图：

[![](assets/gpu/gpu-diagram.png)](assets/gpu/gpu-diagram.png)

*图：H100 或 B200 GPU 的抽象布局示意图。H100 有 132 个 SM，而 B200 有 148 个。我们对 "Warp Scheduler" 一词的使用比较宽泛，指一组 32 个 CUDA SIMD 核心<i>以及</i>向它们分发工作的调度器。注意它看起来和 TPU 有多像！*

每个 SM 就像 TPU 的 Tensor Core 一样，拥有一个专用的矩阵乘法核心（不幸的是它也叫 **Tensor Core**[^1]）、一个向量算术单元（称为 **Warp Scheduler**[^2]），以及一块高速片上缓存（称为 **SMEM**）。与最多只有 2 个独立 "Tensor Core" 的 TPU 不同，现代 GPU 拥有超过 100 个 SM（H100 上是 132 个）。每个 SM 都远不如一个 TPU Tensor Core 强大，但整个系统更加灵活。每个 SM 几乎都是完全独立的，因此一块 GPU 可以同时执行数百个独立任务。[^3]

让我们更仔细地看看 H100 的一个 SM：

[![](assets/gpu/blackwell-sm.png)](assets/gpu/blackwell-sm.png)

*图：H100 SM 的结构图（<a href='https://wccftech.com/nvidia-hopper-gh100-gpu-official-5nm-process-worlds-fastest-hpc-chip-80-billion-transistors-hbm3-memory/'>来源</a>），展示了 4 个<i>子分区</i>，每个子分区包含一个 Tensor Core、一个 Warp Scheduler、一个寄存器堆，以及若干组不同精度的 CUDA Core。靠近底部的 "L1 Data Cache" 就是 256kB 的 SMEM 单元。B200 与之类似，但增加了大量 Tensor Memory（TMEM），用于给体积庞大的 Tensor Core 供给数据。*

每个 SM 被划分为 4 个完全相同的象限，NVIDIA 称之为 **SM 子分区（SM subpartition）**，每个子分区包含一个 Tensor Core、16k 个 32 位寄存器，以及一个称为 Warp Scheduler 的 SIMD/SIMT 向量算术单元，其通道（ALU）被 NVIDIA 称为 **CUDA Core**。每个子分区的核心组件可以说是 Tensor Core，它执行矩阵乘法并贡献了绝大部分 FLOPs/s，但它并不是唯一值得关注的组件。

* **CUDA Core：**每个子分区包含一组称为 CUDA Core 的 ALU，负责 SIMD/SIMT 向量算术。每个 ALU 通常每周期可以执行 1 次算术运算，例如 f32.add。[^4]每个子分区包含 32 个 fp32 核心（以及数量更少的 int32 和 fp64 核心），它们在每个周期都执行同一条指令。与 TPU 的 VPU 类似，CUDA Core 负责 ReLU、逐点向量运算以及归约（求和）。[^5]

* **Tensor Core（TC）：**每个子分区都有自己的 Tensor Core，这是一个类似 TPU MXU 的专用矩阵乘法单元。Tensor Core 贡献了 GPU 绝大部分的 FLOPs/s（例如在 H100 上，bf16 TC 算力为 990 TFLOP/s，而 CUDA Core 只有 66 TFLOPs/s）。
  * [990 bf16 TFLOPs/s](https://www.nvidia.com/en-us/data-center/h100/)、132 个 SM 运行在 1.76GHz，意味着每个 H100 TC 每周期可以做 `7.5e12 / 1.76e9 / 4 ~ 1024` 次 bf16 FLOPs，大致相当于一次 8x8x8 的矩阵乘法。[^6]
  * 与 TPU 一样，GPU 可以以更高的吞吐量执行更低精度的矩阵乘法（例如 H100 的 fp8 FLOPs/s 是 fp16 的 2 倍）。低精度训练或部署可以显著更快。
  * 自 Volta 以来，每一代 GPU 的 TC 尺寸都比上一代更大（[这篇相关文章](https://semianalysis.com/2025/06/23/nvidia-tensor-core-evolution-from-volta-to-blackwell/)）。到了 B200，TC 已经大到其输入无法再放进 SMEM，因此 B200 引入了一块称为 TMEM 的新存储空间。[^7]

**CUDA Core 比 TPU 的 VPU 更灵活：**GPU 的 CUDA Core（自 V100 起）采用所谓的 SIMT（*Single Instruction Multiple Threads*，单指令多线程）编程模型，而 TPU 采用 SIMD（*Single Instruction Multiple Data*，单指令多数据）模型。与 TPU VPU 中的 ALU 一样，同一子分区内的 CUDA Core 在每个周期必须执行相同的操作（例如，若一个核心在做两个浮点数的加法，那么该子分区中所有其他 CUDA Core 也必须如此）。但与 VPU 不同的是，每个 CUDA Core（在 CUDA 编程模型中称为"线程"）拥有自己的指令指针，可以被独立_编程_。当同一个 warp 中的两个线程被要求执行不同操作时，实际上是_两个_操作都会执行，只是把不需要执行分支操作的核心屏蔽掉。

![](assets/gpu/warp-divergence.png)

*图：一组线程内发生 warp 分歧（warp divergence）的示例（<a href='https://images.nvidia.com/content/volta-architecture/pdf/volta-architecture-whitepaper.pdf'>来源</a>）。空白表示至少一部分物理 CUDA Core 处于停顿状态。*

这使得线程级别的灵活编程成为可能，但代价是：如果 warp 分歧过于频繁，性能会悄然下降。线程在可访问的内存上也更灵活：VPU 只能对连续的内存块进行操作，而 CUDA Core 可以访问共享寄存器中的单个浮点数，并维护每线程的状态。

**CUDA Core 的调度也更灵活：**SM 的运行方式有点像多线程 CPU：它们可以并发"调度"许多程序（**warp**，每个 SM 最多 64 个），但每个 _Warp Scheduler_ 在每个时钟周期只执行一个程序。[^8]Warp Scheduler 会在活跃的 warp 之间自动切换，以隐藏诸如显存加载之类的 I/O 操作。相比之下，TPU 通常是单线程的。

### 显存 {#memory}

除了计算单元之外，GPU 还拥有一个多层级的存储体系，最大的是 HBM（GPU 的主显存），然后是一系列更小的缓存（L2、L1/SMEM、TMEM、寄存器存储）。

* **寄存器：**每个子分区都有自己的寄存器堆，在 H100/B200 上包含 16,384 个 32 位字（每个 SM 为 `4 * 16384 * 4 = 256kiB`），可供 CUDA Core 访问。
  * 每个 CUDA Core 一次最多只能访问 256 个寄存器，因此虽然每个 SM 最多可以调度 64 个"驻留 warp"，但如果每个线程使用 256 个寄存器，那么一次只能容纳 8 个（`256 * 1024 / (4 * 32 * 256)`）。

* **SMEM（L1 缓存）：**每个 SM 都有自己的 256kB 片上缓存，称为 SMEM，它既可以由程序员控制作为"共享内存（shared memory）"使用，也可以由硬件用作片上缓存。SMEM 用于存储激活以及 TC 矩阵乘法的输入。

* **L2 缓存：**所有 SM 共享[^9]一块相对较大的约 50MB 的 L2 缓存，用于减少主显存访问。
  * 它的容量与 TPU 的 VMEM 相近，但速度**慢得多**，而且不由程序员控制。这带来了一种"幽灵般的超距作用"：程序员需要修改访存模式，才能确保 L2 缓存被充分利用。[^10]
  * NVIDIA 不公布其芯片的 L2 带宽，但已有[实测](https://chipsandcheese.com/p/nvidias-h100-funny-l2-and-tons-of-bandwidth)表明约为 5.5TB/s。这大约是 HBM 带宽的 1.6 倍，但它是全双工的，因此有效双向带宽接近 3 倍。相比之下，TPU 的 VMEM 容量大 2 倍，*而且*带宽高得多（约 40TB/s）。

* **HBM：**GPU 的主显存，用于存储模型权重、梯度、激活等。
  * HBM 容量从 Volta 的 32GB 大幅增长到 Blackwell（B200）的 192GB。
  * 从 HBM 到 CUDA/Tensor Core 的带宽称为 HBM 带宽或显存带宽，H100 上约为 3.35TB/s，B200 上为 8TB/s。

### GPU 规格汇总 {#summary-of-gpu-specs}

下面是近期各型号 GPU 的规格汇总。同一款 GPU 的不同变体在 SM 数量、时钟频率和 FLOPs 上略有差异。先看显存容量数据：

|  GPU  | 代际 |   时钟频率   | 每芯片 SM 数 | 每 SM SMEM 容量 | 每芯片 L2 容量 | 每芯片 HBM 容量 |
| :---: | :--------: | :-------------: | :------: | :--------------: | :--------------: | :---------------: |
| V100  |   Volta    | 1.25GHz/1.38GHz |    80    |      128kB       |       6MB        |       32GB        |
| A100  |   Ampere   | 1.10GHz/1.41GHz |   108    |      192kB       |       40MB       |       80GB        |
| H100  |   Hopper   | 1.59GHz/1.98GHz |   132    |      256kB       |       50MB       |       80GB        |
| H200  |   Hopper   | 1.59GHz/1.98GHz |   132    |      256kB       |       50MB       |       141GB       |
| B200  | Blackwell  |        ?        |   148    |      256kB       |      126MB       |       192GB       |

所有代际的每个 SM 都有 256kB 的寄存器存储。Blackwell 还为每个 SM 增加了 256kB 的 TMEM。下面是各芯片的 FLOPs 与带宽数据：

|  GPU  | 代际 | 每芯片 HBM 带宽 | 每芯片 FLOPs/s（bf16/fp16） | 每芯片 FLOPs/s（fp8/int8） | 每芯片 FLOPs/s（fp4） |
| :---: | :--------: | :---------: | :----------------------: | :---------------------: | :----------------: |
| V100  |   Volta    |   9.0e11    |          1.1e14          |            —            |         —          |
| A100  |   Ampere   |   2.0e12    |          3.1e14          |         6.2e14          |         —          |
| H100  |   Hopper   |   3.4e12    |          9.9e14          |         2.0e15          |         —          |
| H200  |   Hopper   |   4.8e12    |          9.9e14          |         2.0e15          |         —          |
| B200  | Blackwell  |   8.0e12    |          2.3e15          |         4.5e15          |       9.0e15       |

我们排除了 B100，因为它没有量产。[^11]某些规格会因 GPU 的具体版本而略有不同，因为 NVIDIA GPU 不像 TPU 那样标准化。

下面这张对照表有助于比较 GPU 与 TPU 的组件：

|              GPU              |     TPU     |              这是什么？              |
| :---------------------------: | :---------: | :-----------------------------------: |
| Streaming Multiprocessor (SM) | Tensor Core | 包含其他单元的核心"细胞" |
|        Warp Scheduler         |     VPU     |      SIMD 向量算术单元      |
|           CUDA Core           |   VPU ALU   |               SIMD ALU                |
|        SMEM (L1 Cache)        |    VMEM     |       高速片上缓存       |
|          Tensor Core          |     MXU     |      矩阵乘法单元       |
|        HBM (aka GMEM)         |     HBM     |  高带宽、大容量显存  |

### 芯片层面的 GPU 与 TPU 对比 {#gpus-vs-tpus-at-the-chip-level}

GPU 最初是为渲染电子游戏而生的，但自 2010 年代深度学习兴起以来，它们变得越来越像专用的矩阵乘法机器——换句话说，越来越像 TPU。[^12]在一定程度上，这段历史解释了现代 GPU 为何长成今天这个样子。它们并非纯粹为 LLM 或机器学习模型设计，而是作为通用加速器设计的，其硬件追求一种"通用性"，这既是福也是祸。GPU 在应用于新任务时更常能"直接跑起来"，对优秀编译器的依赖远低于 TPU。但这也使它们更难推理分析、更难榨出 Roofline 性能，因为太多编译器特性都可能造成瓶颈。

**GPU 更加模块化。**TPU 有 1-2 个大的 Tensor Core，而 GPU 有数百个小的 SM。同样，每个 TC 有一个由 4 个可独立编程的 8x128 单元组成的大 VPU（共 4096 个 ALU）；相比之下，H100 有 132 * 4 = 528 个独立的 SIMD 单元，每个宽 32（共 16k 个 ALU）。下面是 GPU 与 TPU 的 1:1 对照，突出体现了这一点：

|              GPU              |           TPU            | H100 数量 | TPU v5p 数量 |
| :---------------------------: | :----------------------: | :----: | :-------: |
| SM (streaming multiprocessor) |       Tensor Core        |  132   |     2     |
|        Warp Scheduler         |        VPU slots         |  528   |     8     |
|        SMEM (L1 cache)        |           VMEM           |  32MB  |   128MB   |
|           Registers           | Vector Registers (VRegs) |  32MB  |   256kB   |
|          Tensor Core          |           MXU            |  528   |     8     |

这种模块化上的差异一方面让 TPU 制造成本低得多、也更易于理解，但另一方面也把"做正确的事"的更多负担压在了编译器身上。由于 TPU 只有单一控制线程，且只支持面向整个 VPU 的向量化指令，编译器需要手动流水线化所有显存加载与 MXU/VPU 工作以避免停顿。GPU 程序员则可以直接启动几十个不同的 kernel，各自运行在完全独立的 SM 上。但另一方面，这些 kernel 可能因为反复冲刷 L2 缓存或未能合并访存加载而性能糟糕；由于硬件掌控了运行时的太多环节，幕后发生的事情变得难以推理。结果是，TPU 往往能以更少的工作更接近 Roofline 峰值性能。

**从历史上看，单块 GPU 比同级别的 TPU 更强大（也更昂贵）：**一块 H200 的 FLOPs/s 接近 TPU v5p 的 2 倍，HBM 是其 1.5 倍。与此同时，Google Cloud 上的标价约为 H200 每小时 10 美元，而 TPU v5p 为每小时 4 美元。TPU 通常比 GPU 更依赖将多块芯片通过网络互连。

**TPU 拥有多得多的快速缓存。**TPU 的 VMEM 也比 GPU 的 SMEM（+TMEM）大得多，而且这块存储可以用来存放权重和激活，使其能够被极快地加载和使用。如果你能持续地把模型权重存入或预取到 VMEM 中，这可以让 TPU 在 LLM 推理上更快。

### 测验 1：GPU 硬件 {#quiz-1-gpu-hardware}

下面是一些习题，用于检验上文的部分内容。答案已给出，但最好还是拿起纸笔，先尝试自己作答再看答案。

**问题 1 [CUDA Core 数量]：**一块 H100 有多少个 fp32 CUDA Core（ALU）？B200 呢？与 TPU v5p 中独立 ALU 的数量相比如何？

<details class="answer-box" markdown="1">
<summary>点击此处查看答案。</summary>

**答案：**H100 有 132 个 SM，每个 SM 有 4 个子分区，每个子分区包含 32 个 fp32 CUDA Core，因此共有 `132 * 4 * 32 = 16896` 个 CUDA Core。B200 有 `148` 个 SM，因此共 `18944` 个。TPU v5p 有 2 个 TensorCore（通常通过 Megacore 连接），每个都有一个含 (8, 128) 条通道、每通道 4 个独立 ALU 的 VPU，因此共 `2 * 4 * 8 * 128 = 8192` 个 ALU。这大约是 H100 向量通道数的一半，而运行频率大致相同。

</details>

**问题 2 [向量 FLOPs 计算]**：一块 H100 有 132 个 SM，时钟频率为 1.59GHz（可加速至 1.98GHz）。假设每个 ALU 每周期能执行一次向量运算。每秒能完成多少向量 fp32 FLOPs？加速频率下呢？与矩阵乘法 FLOPs 相比如何？

<details class="answer-box" markdown="1">
<summary>点击此处查看答案。</summary>

**答案：**`132 * 4 * 32 * 1.59e9 = 26.9TFLOPs/s`。加速频率下为 33.5 TFLOPs/s。这是[官方规格表](https://www.nvidia.com/en-us/data-center/h100/)所报数值的一半，因为严格来说我们可以在一个周期内完成一次 FMA（融合乘加），算作两次 FLOPs，但这在多数情况下用不上。我们可以做 990 bfloat16 矩阵乘法 TFLOPs/s，因此忽略 FMA 的话，Tensor Core 的 FLOPs/s 大约是 30 倍。

</details>

**问题 3 [GPU 矩阵乘法强度]：**H100 的峰值 fp16 矩阵乘法强度是多少？B200 呢？fp8 呢？*这里的强度指矩阵乘法 FLOPs/s 与显存带宽之比。*

<details class="answer-box" markdown="1">
<summary>点击此处查看答案。</summary>

**答案：**对于 H100，峰值 fp16 算力为 990e12 FLOPs，带宽为 3.35e12 字节/秒。因此临界强度为 `990e12 / 3.35e12 = 295`，与 TPU 的 240 相当接近。B200 为 `2250e12 / 8e12 = 281`，非常接近。这意味着与 TPU 类似，我们需要约 280 的批大小才能在矩阵乘法中达到计算受限。

H100 和 B200 的 fp8 FLOPs 都恰好是 2 倍，因此峰值强度也分别翻倍到 590 和 562；不过从某种意义上说，如果考虑到权重很可能也会以 fp8 加载，这个强度其实保持不变。

</details>

**问题 4 [矩阵乘法运行时间]：**利用问题 3 的答案，你预计 `fp16[64, 4096] * fp16[4096, 8192]` 的矩阵乘法在单块 B200 上需要多久？`fp16[512, 4096] * fp16[4096, 8192]` 呢？

<details class="answer-box" markdown="1">
<summary>点击此处查看答案。</summary>

由上可知，批大小低于 281 个 token 时我们将处于通信受限。因此第一个乘法纯粹是带宽受限。我们需要读写 $2BD + 2DF + 2BF$ 字节（`2*64*4096 + 2*4096*8192 + 2*64*8192=69e6`），带宽为 `8e12` 字节/秒，因此大约需要 `69e6 / 8e12 = 8.6us`。实际中我们很可能只能获得总带宽的一部分，因此可能接近 10-12us。当批大小增大后，我们完全处于计算受限，因此预期 `T=2*512*4096*8192/2.3e15=15us`。同样，我们预计只能达到总 FLOPs 的一部分，因此实际可能接近 20us。

</details>

**问题 5 [L1 缓存容量]：**H100 的 L1/SMEM 总容量是多少？寄存器存储呢？与 TPU VMEM 容量相比如何？

<details class="answer-box" markdown="1">
<summary>点击此处查看答案。</summary>

**答案：**每个 SM 有 256kB SMEM 和 256kB 寄存器存储，因此各约 33MB（`132 * 256kB`）。两者合计约 66MB。这大约是现代 TPU VMEM 120MB 的一半，不过 TPU 的寄存器存储总共只有 256kB！TPU VMEM 的延迟低于 SMEM 的延迟，这也是 TPU 上寄存器存储不那么关键的原因之一（向 VMEM 的溢出与回填都很便宜）。

</details>

**问题 6 [推算 B200 时钟频率]：**NVIDIA 在[此处](https://resources.nvidia.com/en-us-blackwell-architecture)报告 B200 可以执行 80TFLOPs/s 的向量 fp32 计算。已知每个 CUDA Core 在一次 FMA（融合乘加）运算中每周期可执行 2 次 FLOPs，请估算峰值时钟频率。

<details class="answer-box" markdown="1">
<summary>点击此处查看答案。</summary>

**答案：**我们知道共有 148 * 4 * 32 = 18944 个 CUDA Core，因此每周期可做 `18944 * 2 = 37888 FLOPs / cycle`。于是 `80e12 / 37888 = 2.1GHz`，这是一个偏高但合理的峰值时钟频率。B200 通常采用液冷，因此更高的时钟频率也更合理。

</details>

**问题 7 [估算 H100 加法运行时间]：**利用上文的数据，计算在单块 H100 上将两个 `fp32[N]` 向量相加应当耗时多久。分别计算 $T_\text{math}$ 和 $T_\text{comms}$。这个操作的算术强度是多少？如果你有条件，也试试在 PyTorch 或 JAX 中运行 `N = 65,536` 和 `N = 1024 * 1024 * 1024` 的这个操作。结果相比如何？

<details class="answer-box" markdown="1">
<summary>点击此处查看答案。</summary>

**答案：**首先，将两个 `fp32[N]` 向量相加执行 N 次 FLOPs，需要加载 `4 * N * 2` 字节并写回 4 * N 字节，总共 `3 * 4 * N = 12N` 字节。计算二者之比，得到 `total FLOPs / total bytes = N / 12N = 1 / 12`，相当糟糕。

如上文所算，忽略 FMA 时我们大约能做 33.5 TFLOPs/s（加速频率）。这只有在全部 CUDA Core 都被使用时才成立。对于像 `N = 1024` 这样非常小的数组，我们*至多*只能用到 1024 个 CUDA Core，即 8 个 SM，这会花更长时间（假设计算受限，大约慢 16 倍）。我们的显存带宽为 3.35e12 字节/秒，因此硬件峰值强度为 `33.5e12 / 3.35e12 = 10`。所以我们将严重通信受限。于是运行时间就是

$$T = \max(T_\text{comms}, T_\text{math}) = \frac{12 \cdot N}{\text{3.35e12}} = \frac{N}{\text{2.8e11}}$$

对于 `N = 65,536`，这约为 0.23us。实际在 JAX 中我们看到的运行时间约为 1.5us，这没问题，因为我们预计这里会严重延迟受限。对于 `N = 1024 * 1024 * 1024`，Roofline 给出的时间约为 3.84ms，而实测为 4.1ms，相当不错！

</details>

## 网络 {#networking}

网络是 GPU 与 TPU 差异最大的领域之一。如我们所见，TPU 以 2D 或 3D 环面（torus）互连，每块 TPU 只与其邻居相连。这意味着在两块 TPU 之间发送消息必须途经中间的每一块 TPU，也迫使我们只能在网格上使用均匀的通信模式。虽然在某些方面不太方便，但这也意味着每块 TPU 的链路数量是恒定的，我们可以扩展到任意大的 TPU "pod" 而不损失带宽。

而 GPU 使用的是更传统的分层树状交换网络。由 8 块 GPU 组成的集合称为**节点**（GB200 可达 72 块[^13]），节点内部通过称为 NVLink 的高带宽互连实现彼此 1 跳可达；这些节点再通过挂在每块 GPU 上的 NIC，经由带宽较低的 InfiniBand（IB）或以太网网络连接成更大的单元（称为 **SU**，即 Scalable Unit，可扩展单元）。这些单元又可以通过更高层级的交换机连接成任意大的系统。

![](assets/gpu/superpod-diagram.png)

*图：典型 H100 网络的示意图。一组 8 块 GPU 通过 NVSwitch（也称 NVLink 交换机）连接成一个节点（即 NVLink 域），这些节点之间再通过交换式 InfiniBand 网络互连。H100 在 NVLink 域内每块约有 450GB/s 的出向带宽，每个节点向 IB 网络有 400GB/s 的出向带宽。*

### 节点层面 {#at-the-node-level}

一个 GPU 节点是一个小单元，通常包含 8 块 GPU（GB200 可达 72 块），通过全互连、全带宽、低延迟的 NVLink 互连。[^14]每个节点包含若干高带宽 NVSwitch，在所有本地 GPU 之间交换数据包。实际的节点级拓扑随时间变化了不少，包括每节点的交换机数量，但对于 H100，每个节点有 4 个 NVSwitch，GPU 以 `5 + 4 + 4 + 5` 的链路模式连接到它们，如下所示：

![](assets/gpu/nvlink-nodes.png)

*图：自 Pascal（P100）以来各代节点（即 NVLink 域）的示意图。自 Volta（V100）起，节点内通过一组交换机实现了全互连。H100 节点有 4 个 NVSwitch，以 25GB/s 的链路连接全部 8 块 GPU。*

对于 Hopper 代（NVLink 4.0），每条 NVLink 链路有 25GB/s 的全双工[^15]带宽（B200 为 50GB/s），因此每块 GPU 向网络提供 `18 * 25=450GB/s` 的全双工带宽。庞大的 NVSwitch 拥有多达 64 个 NVLink 端口，意味着一个带 4 个交换机的 8xH100 节点可以处理高达 `64 * 25e9 * 4=6.4TB/s` 的带宽。下面概览了这些数字随 GPU 代际的变化：

| NVLink 代际 | NVSwitch 代际 | GPU 代际 | NVLink 带宽（GB/s，全双工） | 每 GPU NVLink 端口数 | 节点内 GPU 间带宽（GB/s，全双工） | 节点规模（NVLink 域） | 每节点 NVSwitch 数 |
| :--------: | :----------: | :------------: | :----------------------------------: | :----------------: | :------------------------------------------: | :-----------------------: | :-----------------: |
|  **3.0**   |   **2.0**    |     Ampere     |                  25                  |         12         |                     300                      |             8             |          6          |
|  **4.0**   |   **3.0**    |     Hopper     |                  25                  |         18         |                     450                      |             8             |          4          |
|  **5.0**   |   **4.0**    |   Blackwell    |                  50                  |         18         |                     900                      |           8/72            |        2/18         |

Blackwell（B200）的节点为 8 块 GPU。GB200NVL72 支持 72 块 GPU 的更大 NVLink 域。我们同时给出 8 卡和 72 卡系统的细节。

### 测验 2：GPU 节点 {#quiz-2-gpu-nodes}

下面是更多关于网络的问答题。我觉得这些题特别值得动手算一算，因为它们会让你真正推演实际的通信模式。

**问题 1 [H100 节点的总带宽]：**一个带 4 个交换机的 8xH100 节点，每节点的总带宽是多少？*提示：*同时考虑 NVLink 与 NVSwitch 的带宽。

<details class="answer-box" markdown="1">
<summary>点击此处查看答案。</summary>

**答案：**我们有 4 个第 4 代 NVSwitch，每个的单向带宽为 `64 * 25e9=1.6TB/s`。这在交换机层面给出 `4 * 1.6e12=6.4e12` 的带宽。但注意每块 GPU 只能处理 450GB/s 的单向带宽，因此我们最多只有 `450e9 * 8 = 3.6TB/s` 的带宽。由于后者更小，峰值带宽为 3.6TB/s。

</details>

**问题 2 [对分带宽]**：对分带宽（bisection bandwidth）定义为网络的任意均等二分之间可用的最小带宽。换句话说，如果把网络分成相等的两半，两半之间能通过多少带宽？你能计算一个 8xH100 节点的对分带宽吗？*提示：*对分带宽通常计入两个方向的流量。

<details class="answer-box" markdown="1">
<summary>点击此处查看答案。</summary>

**答案：**任意均等二分的每一半都有 4 块 GPU，每块可向另一半出向 `4 * 450GB/s`。计入双向流量，共有 `8 * 450GB/s` 的字节跨越分割面，即 3.6TB/s 的对分带宽。这正是 NVIDIA 报告的数字，例如[此处](https://hc34.hotchips.org/assets/program/conference/day2/Network%20and%20Switches/NVSwitch%20HotChips%202022%20r5.pdf)。

</details>

**问题 3 [AllGather 开销]**：给定一个 B 字节的数组，在 8xH100 节点上做一次（吞吐量受限的）AllGather 需要多久？对 bf16[D<sub>X</sub>, F]（其中 `D=4096`、`F=65,536`）算一算。*作答前值得先读一读 TPU 集合通信[一节](https://jax-ml.github.io/scaling-book/sharding/)。在这里先自行思考，接下来我们会更详细地讨论集合通信。*

<details class="answer-box" markdown="1">
<summary>点击此处查看答案。</summary>

**答案：**每块 GPU 可出向 450GB/s，每块 GPU 持有 $B / N$ 字节（其中 `N=8`，即节点规模）。我们可以想象每个节点把自己的字节依次发给其余 $N - 1$ 个节点，共 (N - 1) 轮，每轮 $T_\text{comms} = (B / (N * W_\text{unidirectional}))$，即 $T_\text{comms} = (N - 1) * B / (N * W_\text{unidirectional})$。这近似为 $B / W_\text{uni}$，即 $B / \text{450e9}$。

对于给定的数组，`B = 4096 * 65536 * 2 = 536e6` 字节，因此总时间为 `536e6 * (8 - 1) / (8 * 450e9) = 1.04ms`（用近似式则为 `536e6 / 450e9 = 1.19ms`）。这可能是延迟受限的，所以实际耗时可能更长（实际约 1.5ms）。

</details>

### 节点之上 {#beyond-the-node-level}

超出节点层面之后，GPU 网络的拓扑就不那么标准化了。NVIDIA 发布了一份[参考 DGX SuperPod 架构](https://docs.nvidia.com/dgx-superpod/reference-architecture-scalable-infrastructure-h100/latest/network-fabrics.html)，用 InfiniBand 连接比单个节点更多的 GPU，但客户和数据中心供应商完全可以按需定制。[^16]

下面是一个参考的 1024 GPU H100 系统示意图，底行的每个方框是一个 8xH100 节点，包含 8 块 GPU、8 个 400Gbps CX7 NIC（每 GPU 一个）和 4 个 NVSwitch。

![](assets/gpu/h100-superpod.png)

*图：参考的 1024 H100 DGX SuperPod 示意图，共 128 个节点（有时是 127 个），每个节点 8 块 H100 GPU，连接到一个 InfiniBand 横向扩展网络。每 32 个节点（256 块 GPU）称为一个 "Scalable Unit"（SU）。叶（leaf）与脊（spine）IB 交换机提供了足以保证节点间满对分带宽的带宽。*

**可扩展单元（Scalable Unit）：**每 32 个节点称为一个 "Scalable Unit"（即 SU），置于一组 8 个叶级 InfiniBand 交换机之下。这个 SU 有 256 块 GPU，每节点 4 个 NVSwitch，外加 8 个 InfiniBand 叶交换机。图中所有线缆都是 InfiniBand NDR（50GB/s 全双工），使用 64 端口的 NDR IB 交换机（每端口同样 50GB/s）。*注意 IB 交换机的带宽是 NVSwitch 的 2 倍（64 个端口，每端口 400 Gbps 链路）。*

**SuperPod：**整个 SuperPod 再用 16 个顶层"脊"IB 交换机连接 4 个这样的 SU，得到 1024 块 GPU，配有 512 个节点级 NVSwitch、32 个叶 IB 交换机和 16 个脊 IB 交换机，共 512 + 32 + 16 = 560 个交换机。叶交换机以 32 个节点为一组连接节点，因此每组 256 块 GPU 有 8 个叶交换机。所有叶交换机与所有脊交换机全互连。

**我们有多少带宽？**InfiniBand 网络（称为"横向扩展网络"，scale out network）的整体拓扑是一棵**胖树（fat tree）**，线缆与交换机保证了节点层面之上的满对分带宽（这里为 400GB/s）。这意味着如果把节点分成两半，每个节点都能同时以 400GB/s 向另一半中的某个节点出向数据。更重要的是，这意味着横向扩展网络中的 AllReduce 带宽应当大致恒定！虽然实现未必如此，但你可以想象在横向扩展网络中对任意多的节点做环形归约，因为你总能构造一个包含所有节点的环。

| 层级 | GPU 数 | 每单元交换机数 | 交换机类型 | 每单元带宽（TB/s，全双工） | GPU 间带宽（GB/s，全双工） | 胖树带宽（GB/s，全双工） |
| :---: | :------------: | :-------------------------: | :---------: | :------------------------------------------: | :--------------------------------------: | :---: |
| 节点  |       8        |              4              |     NVL     |                     3.6                      |                   450                    | 450
| 叶  |      256       |              8              |     IB      |                     12.8                     |                    50                    | 400 |
| 脊 |      1024      |             16              |     IB      |                     51.2                     |                    50                    | 400 |

相比之下，TPU v5p 每条链路约有 90GB/s 的出向带宽，沿 3D 环面所有轴合计 540GB/s 出向。这不是点到点的，因此只能用于受限的、均匀的通信模式，但它仍然提供了高得多的 TPU 间带宽，并且可以扩展到任意大的拓扑（至少可达 8960 块 TPU）。

理论上，GPU 交换网络可以通过增加交换机或增加间接层级扩展到任意规模，代价是额外的延迟和昂贵的网络交换机。

<p markdown="1" class="takeaway">**要点**：在 H100 节点内部，每块 GPU 享有 450GB/s 的满胖树带宽；而超出节点后，节点到节点降为 400GB/s。这一点对通信原语至关重要。</p>

**GB200 NVL72：**NVIDIA 最近开始生产新的 GB200 NVL72 GPU 集群，把 72 块 GPU 组合在单个 NVLink 域中，GPU 间带宽足有 900GB/s。这些域随后可连接成更大的 SuperPod，其 IB 胖树带宽也按比例提高（9 倍）。下面是该拓扑的示意图：

![](assets/gpu/gb200-superpod.png)

*图：576 块 GPU 的 GB200 DGX SuperPod 示意图。底层每个机架包含 72 块 GB200 GPU。*

统计单个节点的出向带宽（上图中的橙色线），我们得到 `4 * 18 * 400 / 8 = 3.6TB/s` 的到叶层带宽，是 H100 的 9 倍（正如节点内 GPU 数量是 9 倍）。这意味着关键的节点出向带宽高出_很多很多_，我们的跨节点集合通信带宽实际上可能比节点内_更高_。
更多讨论见[附录 A](#appendix-a-how-does-this-change-with-gb200)。

|  节点类型  | 每节点 GPU 数 | GPU 出向带宽 | 节点出向带宽 |
| :---------: | :-----------: | :------------------: | :-------------------: |
|    H100     |       8       |        450e9         |         400e9         |
|    B200     |       8       |        900e9         |         400e9         |
| GB200 NVL72 |      72       |        900e9         |        3600e9         |

<p markdown="1" class="takeaway">**要点**：GB200 NVL72 SuperPod 大幅增加了节点规模与单节点的出向带宽，这会显著改变我们的 Roofline。</p>

### 测验 3：节点之上 {#quiz-3-beyond-the-node-level}

**问题 1 [胖树拓扑]：**利用上面的 DGX H100 示意图，计算整个 1024 GPU pod 在节点层面的对分带宽。证明每条链路的带宽选择都保证了满对分带宽。*提示：务必同时计算链路带宽和交换机带宽。*

<details class="answer-box" markdown="1">
<summary>点击此处查看答案。</summary>

**答案：**我们逐个组件来算：

* 首先，每个节点有 8x400Gbps 的 NDR IB 线缆连接到叶交换机，给每个节点 `8 * 400 / 8 = 400 GB/s` 的到叶层带宽。我们有 8 个叶交换机，每个 3.2TB/s（64 条 400 Gbps 链路），但 64 个端口中只能用 32 个从 SU 入向，因此 32 个节点共 `8 * 32 * 400 / 8 = 12.8TB/s`，同样恰好是每节点 400GB/s。
* 然后在脊层，我们有 `8 * 16 * 2` 条 400Gbps NDR IB 线缆把每个 SU 连到脊，给每个 SU `8 * 16 * 2 * 400 / 8 = 12.8 TB/s` 的到脊层带宽。这同样是每节点 400GB/s。我们有 16 个脊交换机，每个 3.2TB/s，共 `16 * 3.2 = 51.2 TB/s`，摊到 128 个节点上仍是 400GB/s。

因此无论我们如何对节点做二分，节点之间都有每节点 400GB/s。每个组件都恰好具备保证胖树所需的带宽。

</details>

**问题 2 [扩展到更大的 DGX pod]：**假设我们想在 2048 块而不是 1024 块 GPU 上训练。修改上述 DGX 拓扑最简单/最好的方式是什么？4096 块呢？*提示：没有唯一正确答案，但尽量控制成本。留意链路容量。[这份](https://docs.nvidia.com/dgx-superpod-reference-architecture-dgx-h100.pdf)文档可能有帮助。*

<details class="answer-box" markdown="1">
<summary>点击此处查看答案。</summary>

**答案：**一种选择是保持 SU 结构不变（32 个节点接 8 个交换机），只是增加更多 SU 和更多顶层交换机。我们需要 2 倍的脊交换机，于是 8 个 SU 配 32 个脊交换机即可提供足够带宽。

一个问题在于每个叶交换机只有 64 个端口，而上图中已经全部用完了。不过，把每个脊方向的 2 条 400 Gbps NDR 线缆改成 1 条也很容易，总带宽相同，还能省下一些端口。

对于 4096 块 GPU，端口就真的不够用了，因此需要再加一层间接，也就是在层级结构中再加一级。NVIDIA 称之为"核心交换机（core switch）"，并用 128 个脊交换机和 64 个核心交换机构建 4096 GPU 集群。你可以算一算，验证这样带宽是足够的。

</details>

## GPU 上的集合通信如何工作？ {#how-do-collectives-work-on-gpus}

GPU 可以执行与 TPU 完全相同的所有集合通信：ReduceScatter、AllGather、AllReduce 和 AllToAll。与 TPU 不同的是，这些操作的实现方式取决于它们是在节点层面（走 NVLink）还是在更高层级（走 InfiniBand）执行。这些集合通信由 NVIDIA 在 [NVSHMEM](https://developer.nvidia.com/nvshmem) 和 [NCCL](https://developer.nvidia.com/nccl)（读作 "nickel"）库中实现。NCCL 已在[此处](https://github.com/NVIDIA/nccl)开源。虽然 NCCL 会根据延迟需求/拓扑采用多种实现（[细节](https://github.com/NVIDIA/nccl/issues/1415#issuecomment-2310650081)），但从这里开始，我们将讨论一个基于交换式树状网络的理论最优模型。

### 节点内集合通信 {#intra-node-collectives}

**AllGather 或 ReduceScatter：**对于节点层面的 AllGather 或 ReduceScatter，你可以像 TPU 一样沿一个环执行，每一跳都用满 GPU 间带宽。把 GPU 任意排序，用满 GPU 间带宽把数组的一部分沿环发送。[^17]每一跳的开销为 $T_\text{hop} = \text{bytes} / (N * \text{GPU egress bandwidth})$，因此总开销为

$$T_\text{AG or RS comms} = \frac{\text{bytes} \cdot (N - 1)}{N \cdot \text{GPU egress bandwidth}} \rightarrow \frac{\text{bytes}}{\text{GPU egress bandwidth}}$$

你会注意到这与 TPU 上完全相同。对于 AllReduce，可以照常组合一次 RS + AG，开销翻倍。

![](assets/gpu/all-gather.gif)

*图：带宽最优的 1D 环形 AllGather 算法。对于 B 字节，它把 B / X 字节经顶层交换机发送 X - 1 次。*

如果你在意延迟（例如数组非常小），可以做树状归约：先在 2 个一组内 AllReduce，再到 4 个、8 个，总共 $\log(N)$ 跳而不是 $N - 1$ 跳，尽管总开销仍然相同。

<p markdown="1" class="takeaway">**要点：**在单个节点内对 B 字节的数组做 AllGather 或 ReduceScatter 的开销约为 $T_\text{comms} = B * (8 - 1) / (8 * W_\text{GPU egress}) \approx B / W_\text{GPU egress}$。理论上在 H100 上约为 $B  / \text{450e9}$，在 B200 上为 $B / \text{900e9}$。除非启用网内归约，AllReduce 的开销是它的 2 倍。</p>

<b markdown="1" style="color: #57cf57;">随堂小测 1 [AllGather 耗时]：</b>使用一个全双工带宽 450 GB/s 的 8xH100 节点，AllGather(bf16[B<sub>X</sub>, F]) 需要多久？设 $B=1024$、$F=16,384$。

<details class="answer-box" markdown="1">
<summary>点击此处查看答案。</summary>

**答案：**总共 $2 \cdot B \cdot F$ 字节，单向带宽 450e9。这大约需要 $T_\text{comms} = (2 \cdot B \cdot F) / \text{450e9}$，更精确地是 $(2 \cdot B \cdot F \cdot (8 - 1)) / (8 \cdot \text{450e9})$。代入给定数值，粗略为 $(2 \cdot 1024 \cdot 16384) / \text{450e9} = \text{75us}$，更精确则为 $\text{65us}$。

</details>

**AllToAll：**节点内的 GPU 是全互连的，这让 AllToAll 变得——嗯，相当简单。每块 GPU 直接发送到目标节点即可。在节点内，对于 B 字节，每块 GPU 持有 $B / N$ 字节，并向 $N - 1$ 个目标节点各发送 $(B / N^2)$ 字节，总开销为

$$T_\text{AllToAll comms} = \frac{B \cdot (N - 1)}{W \cdot N^2} \approx \frac{B}{W \cdot N}$$

与 TPU 对比，后者的开销为 $B / (4W)$。因此在单个节点内，我们在运行时间上获得 2 倍的理论加速（$B / 4W$ 对 $B / 8W$）。

对于混合专家（MoE）模型，我们经常想做*稀疏或不规则（ragged）AllToAll*：保证输出维度上 $N$ 个分片中至多 $k$ 个非零，也就是说 $T_\text{AllToAll} \rightarrow K[B, N]$，其中每个轴上 $N$ 个条目中至多 $k$ 个非零。其开销降低为原来的 $k/N$，总计约 $\min(k/N, 1) \cdot B / (W \cdot N)$。对于 MoE，我们通常独立随机地选取非零值，因此有一定概率非零项少于 $k$ 个，于是近似为
$(N-1)/N \cdot \min(k/N, 1) \cdot B / (W \cdot N)$。[^18]

<b markdown="1" style="color: #c55404ff;">随堂小测 2 [AllToAll 耗时]：</b>使用一个单向带宽 450 GB/s 的 8xH100 节点，AllToAll<sub>X->N</sub>(bf16[B<sub>X</sub>, N]) 需要多久？如果已知 8 个条目中只有 4 个非零呢？

<details class="answer-box" markdown="1">
<summary>点击此处查看答案。</summary>

**答案：**注意这里 $B$ 是数组的批维度，因此数组总大小为 $V = 2 \cdot B \cdot N$ 字节。由上文可知，稠密情形的开销为 $V \cdot (N-1) / (W \cdot N^2)$，粗略为 $V / (W \cdot N)$。如果已知只有 $\frac{1}{2}$ 的条目是非填充的，我们只需发送 $V \cdot k/N / (W \cdot N) = V / (2 \cdot W \cdot N)$，大约是总开销的一半。

</details>

<p markdown="1" class="takeaway">**要点：**在单个节点内，GPU 上对 $B$ 字节数组做 AllToAll 的开销约为 $T_\text{comms} = (B \cdot (8 - 1)) / (8^2 \cdot W_\text{GPU egress}) \approx B / (8 \cdot W_\text{GPU egress})$。对于不规则（top-$k$）AllToAll，进一步降为 $(B \cdot k) / (64 \cdot W_\text{GPU egress})$。</p>

**实测数据：**下面是在 8xH100 节点上对 AllReduce 带宽的实测。Algo BW 是实测带宽（字节数 / 运行时间），Bus BW 按 $2 \cdot W \cdot (8 - 1) / 8$ 计算，理论上度量的是实际链路带宽。你会注意到我们确实达到了接近 370GB/s，低于 450GB/s 但相当接近——不过这只在每设备约 10GB 时才达到。这意味着尽管理论估计是正确的，却需要很大的消息才能兑现。

![](assets/gpu/gpu-all-reduce-bw.png)

*图：禁用 SHARP 时 8xH100 节点的 AllReduce 吞吐量。蓝色曲线是实测链路带宽，由实测数据按 $2 * \text{bytes} * (N - 1) / (N * \text{runtime})$ 计算。注意即便是高达 10GB 的数组，我们也未能特别接近宣称的 450GB/s 带宽。*

这是一个真实的问题，因为它使我们能做出的任何理论论断都明显复杂化：例如，即便对相当规模的数组做 AllReduce——比如 LLaMA-3 70B 的 MLP（大小为 `bf16[8192, 28672]`，或在 8 路模型分片下为 `bf16[8192, 3584] = 58MB`）——也只能达到约 150GB/s，而峰值是 450GB/s。相比之下，TPU 在小得多的消息尺寸下就能达到峰值带宽（见附录 B）。

<p markdown="1" class="takeaway">**要点：**尽管 NVIDIA 宣称 H100 NVLink 的带宽约为 450GB/s，实践中很难超过 370 GB/s，请据此调整上面的估计。</p>

**网内归约：**自 Hopper 代起，NVIDIA 的交换机支持 ["SHARP"（Scalable Hierarchical Aggregation and Reduction Protocol，可扩展分层聚合与归约协议）](https://developer.nvidia.com/blog/advancing-performance-with-nvidia-sharp-in-network-computing/)，允许"网内归约"。这意味着*网络交换机本身*可以执行归约操作，并把结果多路复用或"多播（MultiCast）"给多个目标 GPU：

![](assets/gpu/sharp-algorithm.png)

*图：不使用 SHARP 的 AllReduce 理论开销是 2 倍，因为数据必须经过每块 GPU 两次。实践中加速只有约 30%（来自 NCCL 2.27.5）。*

理论上，这几乎把 AllReduce 的开销减半，因为每块 GPU 可以把数据发给顶层交换机，由交换机自己执行归约并把结果广播给每块 GPU，而无需每块 GPU 出向两次，同时还降低了网络延迟。

$$T_\text{SHARP AR comms} = \frac{\text{bytes}}{\text{GPU egress bandwidth}}$$

注意这是精确值，不差 $1/N$ 的因子：每块 GPU 先出向 $B \cdot (N - 1) / N$，然后接收其本地分片的部分归约结果（入向 $B/N$），完成归约后再次出向 $B/N$，最后接收完全归约的结果（入向 $B \cdot (N - 1) / N$），入向总量恰好为 $B$ 字节。

然而实践中，启用 SHARP 后我们看到的带宽提升约为 30%，而非预测的 75%。这仅把有效集合通信带宽提升到约 480GB/s，远不到 2 倍。

![](assets/gpu/sharp-all-reduce-cost.png)

*图：节点内启用与不启用 NVIDIA SHARP 时 AllReduce 算法带宽的实测对比。峰值处的收益约为 30% 的吞吐量提升，尽管从算法上看本应能接近 75% 的收益。*

<p markdown="1" class="takeaway">**要点：**理论上，NVIDIA SHARP（大多数 NVIDIA 交换机都支持）应把对 $B$ 字节做 AllReduce 的开销从约 $2 * B / W$ 降到 $B / W$。但实践中我们只看到约 30% 的带宽提升。由于纯 AllReduce 在 LLM 中相当少见，这并没有特别大的用处。</p>

### 跨节点集合通信 {#cross-node-collectives}

超出节点层面后，开销就更微妙一些。在树上做归约时，可以想象自底向上归约：先在节点内，然后在叶层，再在脊层，每一层都用常规算法。尤其对 AllReduce 而言，可以看出这让我们总共传输更少的数据：在节点层面 AllReduce 之后，我们只需向叶层出向 $B$ 字节，而不是 $B * N$。

**这有多贵？**作为一阶近似，由于我们有满对分带宽，AllGather 或 ReduceScatter 的开销大致就是缓冲区字节数除以节点出向带宽（H100 上为 400GB/s），*与树状归约的任何细节无关*。

$$T_\text{AG or RS comms} = \frac{\text{bytes}}{W_\text{node egress}} \underset{H100}{=} \frac{\text{bytes}}{\text{400e9}}$$

其中节点出向带宽 $W_\text{node}$ 对上述 H100 网络通常是 400GB/s（每节点 8x400Gbps IB 链路出向）。最直观的想象方式是：对*集群中的每一个节点*做一次环形归约。得益于胖树拓扑，我们总能构造一个任意两节点间带宽为 $W_\text{node}$ 出向的环，并执行常规归约。节点层面的归约（几乎）永远不会成为瓶颈，因为它的总带宽更高、延迟更好；不过一般而言开销为

$$T_\text{total} = \max(T_\text{comms at node}, T_\text{comms in scale-out network}) = \max\left[\frac{\text{bytes}}{W_\text{GPU egress}}, \frac{\text{bytes}}{W_\text{node egress}}\right]$$

<details class="answer-box" markdown="1">
<summary>更精确的推导见此处。</summary>

更精确地说，我们实际上是在网络的每一层做环形归约，而这些层大多可以相互重叠，因此有：

$$T_\text{AG or RS comms} = \text{bytes} \cdot max_\text{depth i}\left[\frac{D_i - 1}{D_i \cdot W_\text{link i}}\right]$$

其中 $D_i$ 是深度 $i$ 处的度（深度 $i$ 处的子节点数），$W_\text{link i}$ 是把每个子节点连到节点 $i$ 的链路带宽。

据此，对给定拓扑，可用的 AllGather/AllReduce 带宽可计算为 $min_\text{depth i}(D_i * W_\text{link i} / (D_i - 1))$。在上面的例子中：

* **节点：**$D_\text{node}$ = 8，因为一个节点有 8 块 GPU，Wlink i = 450GB/s。因此 AG 带宽为 `450e9 * 8 / (8 - 1) = 514GB/s`。
* **叶：**$D_\text{leaf}$ = 32，因为一个 SU 有 32 个节点，Wlink i = 400GB/s（8x400Gbps IB 链路）。因此带宽为 `400e9 * 32 / (32 - 1) = 413GB/s`。
* **脊：**$D_\text{spine}$ = 4，因为我们有 4 个 SU，$W_\text{link i}$ = 12.8TB/s（来自上面的 `8 * 16 * 2 * 400Gbps` 条链路）。带宽为 `12.8e12 * 4 / (4 - 1) = 17.1TB/s`。

因此我们整体的 AG 或 RS 带宽为 `min(514GB/s, 413GB/s, 17.1TB/s) = 413GB/s`，受限于叶层，所以实际上 $T_\text{AG or RS comms} = B / \text{413GB/s}$，即即便在最高层级我们也有约 413GB/s 的 AllReduce 带宽。对于启用 SHARP 的 AllReduce，会略低于此（约 400GB/s），因为没有 $(N - 1) / N$ 因子。不过，450GB/s 和 400GB/s 已足够接近，可用作近似。

</details>

**其他集合通信：**除非启用 SHARP，AllReduce 的开销仍是上述的 2 倍。NVIDIA 也销售支持 SHARP 的 IB 交换机，但并非所有供应商都有。AllToAll 在跨节点时变化相当大，因为它不像 AllReduce 那样具有"层级性"。如果我们要把数据从每块 GPU 发给每块其他 GPU，就无法利用节点层面的满对分带宽。这意味着，如果一个 N 路 AllToAll 横跨 $M = N / 8$ 个节点，开销为

$$T_\text{AllToAll comms} = \frac{B \cdot (M - 1)}{M^2 \cdot W_\text{node egress}} \approx \frac{B}{M \cdot W_\text{node egress}}$$

其有效带宽实际上是 50GB/s 而非 400GB/s。我们从单个 H100 节点内的 $B / (8 * \text{450e9})$ 变成横跨 2 个节点时的 $B / (2 \cdot \text{400e9})$，退化超过 4 倍。

下面是 1024 GPU DGX H100 SuperPod 架构的汇总：

|   层级   | GPU 数量 | 度（子节点数） | 交换机带宽（全双工，TB/s） | 线缆带宽（全双工，TB/s） | 集合通信带宽（GB/s） |
| :-------: | :------------: | :-----------------: | :----------------------------------: | :---------------------------------: | :-------------------------: |
|   节点    |       8        |          8          |                 6.4                  |                 3.6                 |             450             |
| 叶（SU） |      256       |         32          |                 25.6                 |                12.8                 |             400             |
|   脊   |      1024      |          4          |                 51.2                 |                51.2                 |             400             |

我们用"集合通信带宽"一词描述 GPU 或节点能够有效出向的带宽。它也等于 $\text{bisection bandwidth} / N$，其中 $N$ 是 GPU 或节点的数量，且对分带宽计入两个方向。

<p markdown="1" class="takeaway">**要点：**超出节点层面后，对 B 字节做 AllGather 或 ReduceScatter 的开销约为 $B / W_\text{node egress}$，在 H100 DGX SuperPod 上即 $B / \text{400e9}$；除非启用 SHARP，AllReduce 的开销是两倍。整体拓扑是一棵胖树，旨在让任意两对节点之间保持恒定带宽。</p>

**数组沿另一个轴分片时的归约：**考虑如下归约的开销

$$\text{AllReduce}_X(A[I_Y, J]\ \{ U_X \})$$

即对一个本身沿另一个轴 $Y$ 分片的数组做 AllReduce。在 TPU 上，与未分片版本相比，此操作的总开销降低为 $1 / Y$，因为每个轴上发送的数据只有 $1 / Y$。在 GPU 上，开销取决于哪个轴是"内层"轴（节点内还是跨节点），以及每个分片是否横跨多个节点。假设 $Y$ 是内层轴，数组总字节数为 $\text{bytes}$，则总开销实际上会缩减 $Y$ 倍，但前提是 $Y$ 横跨多个节点：

$$T_\text{comms at node} = \frac{\text{bytes}}{W_\text{GPU egress}} \cdot \frac{1}{\min(Y, D_\text{node})}$$

$$T_\text{comms in scale-out network} = \frac{\text{bytes}}{W_\text{node egress}} \cdot \frac{D_\text{node}}{\max(D_\text{node}, Y)}$$

$$T_\text{total} = \max(T_\text{comms at node}, T_\text{comms in scale-out network})$$

其中 N 是 GPU 数量，$D_\text{node}$ 同样是节点内的 GPU 数（节点的度）。可以看到：若 $Y < D_\text{node}$，我们在节点层面得到收益，但总体运行时间通常不会降低；而若 $Y > D_\text{node}$，我们获得与所横跨节点数成正比的加速。

如果要精确刻画环形归约，对树状 ReduceScatter<sub>X</sub>(A<sub>Y</sub> { U<sub>X</sub> })（假设 Y 是内层轴）的一般规则是

$$T_\text{AG or RS comms} = \text{bytes} \cdot \max_{\text{depth } i}\left[\frac{S_{i-1} \cdot (D_i - 1)}{D_i \cdot \max(Y, S_{i-1}) \cdot W_{\text{link } i}}\right]$$

其中 $S_i$ 是 M * N * …，即树中第 i 层以下子节点的规模。这大致是说：我们横跨的 GPU 或节点越多，可用带宽越大，但仅限于该节点范围之内。

**随堂小测 3 [沿 2 个轴分片]：**假设我们想在单个 SU（256 块芯片）上执行 $\text{AllGather}_X(\text{bf16}[D_X, F_Y])$，其中 $Y$ 是内层轴。耗时作为 $D$、$F$、$Y$ 的函数是多少？

<details class="answer-box" markdown="1">
<summary>点击此处查看答案。</summary>

**答案：**可以分成两种情况：Y <= 8 和 Y > 8。当 $Y <= 8$ 时，我们仍受限于叶交换机，因此答案照常为 $T_\text{comms} = 2 * D * F * (32 - 1) / (32 * 400e9)$。当 Y > 8 时，由上文可得，大致为

$$T_\text{comms} = \frac{2 \cdot D \cdot F \cdot 256}{Y \cdot \text{12.8e12}} = \frac{2DF}{Y \cdot \text{50GB/s}}$$

对于 `D = 8192`、`F = 32,768`，我们有：

![](assets/gpu/sharded-all-gather-cost.png)

*图：随着内层轴横跨更多节点，分片 AllGather 的理论开销。*

注意：如果我们恰好做 8 路模型并行，确实把节点层面归约的开销降到了 1/8，但总开销保持不变——所以它是"免费"的，却无助于提升整体带宽。

</details>

<p markdown="1" class="takeaway">**要点：**当存在多个分片轴时，外层归约的开销会降低，降低倍数等于内层轴所横跨的节点数。</p>

### 测验 4：集合通信 {#quiz-4-collectives}

**问题 1 [SU AllGather]：**只考虑一个含 M 个节点、每节点 N 块 GPU 的 SU。在一次 AllGather 期间，节点级交换机精确地入向和出向多少字节？顶层交换机呢？

<details class="answer-box" markdown="1">
<summary>点击此处查看答案。</summary>

**答案：**我们一步步来，逐个环节推演归约过程：

1. 每块 GPU 向交换机发送 $B / MN$ 字节，总入向为 $NB / MN = B / M$ 字节。
2. 我们把完整的 $B / M$ 字节出向到脊交换机。
3. 我们从脊交换机入向 $B * (M - 1) / M$ 字节。
4. 我们把 $B - B / MN$ 字节出向 $N$ 次，总计 $N * (B - B / MN) = NB - B / M$。

总计入向 $B$、出向 $BN$，因此瓶颈应在出向，总时间为 $T_\text{AllGather} = BN / W_\text{node} = B / \text{450e9}$。

对脊交换机，计算其实更简单。必然有 $B / M$ 字节入向 M 次（总计 $B$ 字节），然后 $B (M - 1) / M$ 字节出向 $M$ 次，总计出向 $B * (M - 1)$。由于后者显著更大，开销为 $T_\text{AllGather} = B \cdot (M - 1) / (M \cdot W_\text{node}) = B \cdot (M - 1) / (M \cdot \text{400e9})$。

</details>

**问题 2 [单节点 SHARP AR]：**考虑一个含 N 块 GPU 的单节点。在使用 SHARP（网内归约）的 AllReduce 期间，交换机精确地入向和出向多少字节？

<details class="answer-box" markdown="1">
<summary>点击此处查看答案。</summary>

**答案：**和前面一样，我们一步步来。

1. 每块 GPU 发送 $B * (N - 1) / N$ 字节，因此入向共 $N * B * (N - 1) / N = B * (N - 1)$。
2. 我们累加部分和，并向每块 GPU 回传 $B / N$ 字节，因此出向 $N * B / N = B$ 字节。
3. 各 GPU 在本地对余量做部分求和，然后把结果发回交换机。这共入向 $N * B / N = B$ 字节。
4. 我们收集所有分片并多播，向 $N$ 个目标各发送 $B * (N - 1) / N$，总计出向 $B * (N - 1) / N * N = B * (N - 1)$。

因此入向与出向总计均为 $B * (N - 1) + B = BN$ 字节。这印证了整体吞吐量恰为 $B / W_\text{egress}$。

</details>

**问题 3 [跨节点 SHARP AR]：**考虑数组 bf16[D<sub>X</sub>, F<sub>Y</sub>]，分片在含 N 块 GPU 的单个节点上。AllReduce(bf16[D, F<sub>Y</sub>] { U<sub>X</sub> }) 需要多久？可以假设使用网内归约。如果不止一个节点，情况有何不同？

<details class="answer-box" markdown="1">
<summary>点击此处查看答案。</summary>

**答案：**我们可以尝试修改上一题的答案。基本上，我们先从每块 GPU 出向 $B * (X - 1) / XY$ 字节，然后向每块 GPU 回传 $B / XY$，再把同样数量发回交换机，最后向每块 GPU 回传 $B * (X - 1) / XY$。入向与出向总计均为 $NB / Y$，因此总时间为 $T_\text{comms} = NB / (Y * N * W_\text{link}) = N * 2DF / (Y * N * W_\text{link}) = 2 * D * F / (Y * W_\text{link})$，总时间确实随 $Y$ 下降。

如果超出单个节点，我们可以做大致相同的归约，但在从节点级交换机出向时，需要发送全部 B 字节，而不只是 $B / Y$。这是因为我们需要保持各分片相互独立。

</details>

**问题 4 [脊层 AR 开销]：**考虑与上面相同的设定，但 $Y = 256$（即 AR 发生在脊层）。AllReduce 需要多久？同样，可以假设网内归约。

<details class="answer-box" markdown="1">
<summary>点击此处查看答案。</summary>

**答案：**这让我们得以利用脊层大得离谱的带宽。脊层在 4 个 SU 之上有 51.2TB/s 带宽，即每 SU 12.8TB/s。使用 SHARP，耗时可低至 `2 * D * F / 12.8e12` 秒。

</details>

**问题 5 [2 路 AllGather 开销]：**计算恰好跨 2 个节点、对 $B$ 字节做 AllGather 的精确开销。*务必计算精确开销而非近似，并同时考虑节点内与跨节点的开销。*

<details class="answer-box" markdown="1">
<summary>点击此处查看答案。</summary>

**答案：**在节点层面，$T_\text{comms} = B * 7 / (8 * \text{450e9}) = B / \text{514e9}$；而在节点之外，实际是 $T_\text{comms} = B * (2 - 1) / (2 * \text{400e9}) = B / \text{800e9}$。因此，真正限制我们的反而是节点层面的归约，而不是叶层！这也解释了例如 DeepSeek v3 采用 2 路数据并行的做法。

</details>
