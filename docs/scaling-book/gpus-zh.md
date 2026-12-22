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