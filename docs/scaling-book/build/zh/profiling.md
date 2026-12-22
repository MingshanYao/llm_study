## TPU 软件栈的千英尺俯瞰 {#a-thousand-foot-view-of-the-tpu-software-stack}

Google 提供了一系列用于 TPU 编程的 API，从高层的 JAX 代码到底层的 Pallas 或 HLO。绝大多数程序员只写 JAX 代码，它让你可以编写抽象的 NumPy 风格线性代数程序，并自动编译为在 TPU 上高效运行的代码。

下面是一个简单的例子，一个将两个矩阵相乘的 JAX 程序：

```py
import jax
import jax.numpy as jnp

def multiply(x, y):
  return jnp.einsum('bf,fd->db', x, y)

y = jax.jit(multiply)(jnp.ones((128, 256)), jnp.ones((256, 16), dtype=jnp.bfloat16))
```

通过调用 `jax.jit`，我们告诉 JAX 追踪（trace）这个函数，并生成一种更底层的 IR，称为 [StableHLO](https://openxla.org/stablehlo)——一种与平台无关的机器学习计算 IR，随后由 XLA 编译器进一步降级为 HLO。编译器会运行许多遍（pass）来确定融合、布局以及其他因素，最终得到在 JAX profile 中可观察到的 HLO。这份 HLO 以 LLVM 风格的图视图表示 JAX 代码中所有核心的线性代数运算（矩阵乘法、逐点运算、卷积等）。例如，下面是上述程序精简后的 HLO 版本[^1]：

```c
ENTRY %main.5 (Arg_0.1: f32[128,256], Arg_1.2: bf16[256,16]) -> f32[16,128] {
  %Arg_1.2 = bf16[256,16]{1,0} parameter(1), metadata={op_name="y"}
  %convert.3 = f32[256,16]{1,0} convert(bf16[256,16]{1,0} %Arg_1.2),
  %Arg_0.1 = f32[128,256]{1,0} parameter(0), metadata={op_name="x"}
  ROOT %dot.4 = f32[16,128]{1,0} dot(f32[256,16]{1,0} %convert.3, f32[128,256]{1,0} %Arg_0.1), lhs_contracting_dims={0}, rhs_contracting_dims={1},
}
```

我们马上就会解释 HLO 的语法，但现在只需注意，它与上面的 JAX 代码实际上相当吻合。例如，

```c
ROOT %dot.4 = f32[16,128]{1,0} dot(f32[256,16]{1,0} %convert.3, f32[128,256]{1,0} %Arg_0.1), lhs_contracting_dims={0}, rhs_contracting_dims={1}
```

就是上面那个实际的矩阵乘法，它分别沿第 0 维和第 1 维将两个 f32 矩阵相乘。

**为了把这份 HLO 转换成可以在 TPU 上执行的代码，XLA 编译器首先将其降级为 LLO**（low-level optimizer，底层优化器）IR。LLO 直接对 TPU 编程，调度各级内存之间的拷贝、把数组送入脉动阵列等。LLO 代码包含把缓冲区推入脉动阵列、把结果取出的原语，以及调度在 TPU 不同内存区域之间通信的 DMA。一旦降级为 LLO，它就会被编译为机器码，加载到 TPU 的 IMEM 中执行。

当程序运行得比我们期望的慢时，我们主要在 JAX 层面做工作来提升性能。然而，这样做往往要求我们理解 HLO 的一些语义，以及代码在 TPU 上实际是如何运行的。当底层出问题时，我们还有另一个逃生舱口：用 [Pallas](https://jax.readthedocs.io/en/latest/pallas/tpu/details.html) 编写自定义内核。要查看程序的 HLO 及其运行时统计信息，我们使用 JAX profiler。

## JAX Profiler：多用途的 TPU 剖析器 {#the-jax-profiler-a-multi-purpose-tpu-profiler}

JAX 提供了一个多用途的 TPU profiler，带有一系列实用工具，帮助你理解程序运行时 TPU 上正在发生什么。你可以使用 `jax.profiler` 模块在程序运行时对其进行追踪，记录每个子组件的耗时、每个程序的 HLO、内存使用量等信息。例如，下面的代码会把 trace 转储到 `/tmp/tensorboard` 下的文件中，可以在 TensorBoard 中查看（[这里](https://docs.jax.dev/en/latest/profiling.html#tensorboard-profiling)有一份分步指南）。

```py
import jax
with jax.profiler.trace("/tmp/tensorboard"):
  key = jax.random.key(0)
  x = jax.random.normal(key, (1024, 1024))
  y = x @ x
  y.block_until_ready()

# Now you can load TensorBoard in a Google Colab with
#
# !pip install -U xprof
# !pip install -U protobuf
# %load_ext tensorboard
# %tensorboard --logdir=/tmp/tensorboard
#
# or externally with
#
# > tensorboard --logdir=/tmp/tensorboard
#
```

下面是 profiler 功能的概览：

![](assets/img/xprof-overview.png)

进入 TensorBoard 后，profiler 有几个关键的标签页，帮助你理解你的程序：

1. **Trace Viewer** 展示 TPU 上实际发生事情的详细时间线。
2. **Graph Viewer** 展示 HLO 图，让你看到程序各部分如何相互衔接，以及数据是如何分片的。
3. **Memory Profile 和 Memory Viewer：**它们展示你的程序使用了多少内存。

虽然分享 profile 稍有不便，但[这里](https://ui.perfetto.dev/#!/?s=fa9f13b487bde622707c1a503f9227c34594760a)是一个 Perfetto 链接，至少包含一个简单 Transformer 的 Trace Viewer 部分。[这个 Colab](https://colab.research.google.com/drive/1_6krERgtolH7hbUIo7ewAMLlbA4fqEF8?usp=sharing) 让你可以生成完整的 JAX/TensorBoard trace 并动手把玩。

### Trace Viewer {#trace-viewer}

**Trace Viewer 大概是 profiler 中最有用的部分。**下面的例子展示了一个简单的 Transformer，并标注了各个部分。名称来自代码中提供的标签。

![](assets/img/trace-viewer.png)

Trace Viewer 按时间顺序展示每个 TPU 核心上所有操作的时间线。这里我们只看 TPU:0，因为通常所有 TPU 都执行相同的指令。几个要点：

1. 最上面一行（XLA Ops）展示实际的 TPU 运算（名称是 HLO 名称）。其余各行是基于 `jax.named_scope`、`jax.named_call` 和 Python 调用栈得到的近似 trace。
2. 注意到重复出现的块，我们可以在这里隔离出单独的一层。我们也能（通过查看代码/理解 Transformer 的工作原理）看出哪些部分是注意力，哪些部分是 MLP。
3. 点击某个 XLA op，可以查看它来自代码中的哪个位置（有助于理解 trace），并看到指向 Graph Viewer 的链接。

<p markdown="1" class="takeaway">**提示：**你可以用"电子游戏"式的按键来操作 Trace Viewer：A/D 左右平移，W/S 放大缩小。这些操作让导航容易得多。</p>
### 如何读懂一个 XLA op {#how-to-read-an-xla-op}

HLO 其实并不难读，而且对理解上面 trace 中某个部分对应什么非常有帮助。下面是一个名为 fusion.3 的示例 op。

```c
%fusion.3 = bf16[32,32,4096]{2,1,0:T(8,128)(2,1)S(1)} fusion(bf16[32,32,8192]{2,1,0:T(8,128)(2,1)S(1)} %fusion.32), kind=kCustom, calls=%all-reduce-scatter.3
```

我们把它拆解成几个部分。

* **Op 名称**：fusion.3
  * dot 或 fusion op 是一组运算，最多包含 1 次矩阵乘法，可能还带有一堆相关的逐点 VPU 运算。
* **形状**：`bf16[32,32,4096]`
  * 这是该 op 的输出形状。可以看到 dtype 是 bf16（每个元素 2 字节），`[32,32,4096]` 是形状。
* **布局：**`{2,1,0:T(8,128)(2,1)}`
  * `{2,1,0:T(8,128)(2,1)}` 告诉我们各轴在内存中的顺序（列主序、行主序等）以及数组的填充（padding）。下文详述。
* **内存位置：**S(1)
  * S(1) 告诉我们这个数组位于 VMEM。S(0)（有时省略）是 HBM。S(2) 和 S(3) 是其他内存空间。
* **参数**：`bf16[32,32,8192]{2,1,0:T(8,128)(2,1)S(1)} %fusion.32`
  * 这个 op 有一个输入：一个名为 fusion.32、具有特定形状的 bf16 数组。这告诉我们哪个函数向这个 op 提供数据。

让我们更深入地理解这套记号。以这个简单的例子为例：

`f32[3,5]{1,0:T(2,2)}`

它同样告诉我们这个 Op 返回一个形状为 `[3, 5]` 的 float32 数组，带有特定的平铺（tiling）`{1,0:T(2,2)}`。虽然平铺*没那么*重要，但简单地说，平铺告诉我们一个 N 维数组如何在内存中按顺序排布。下图展示了这个数组的排布方式：

![](assets/img/tiling.png)

在 `{1,0:T(2,2)}` 中，`1,0` 部分告诉我们数组各维在物理内存中的次序，从最次要（most minor）到最主要（most major）。你可以从右往左读这部分，并在 `f32[3,5]` 中找出对应的维度，从而弄清数组的物理布局。在这个例子中，物理布局是 `[3,5]`，与逻辑形状相同。
之后，`T(2,2)` 告诉我们数组以 `(2, 2)` 的块进行平铺，且在每个块内部，数组先行后列（**行主序**），即 `(0, 0)` 之后是 `(0, 1)`，然后是 `(1, 0)` 和 `(1, 1)`。由于 `T(2, 2)` 平铺，数组被填充到 `[4, 6]`，内存占用扩大约 1.6 倍。对于上面给出的大 bf16 数组 `bf16[32,32,8192]{2,1,0:T(8,128)(2,1)S(1)}`，我们做 `T(8,128)(2,1)`，它告诉我们数组有两级平铺：外层 `(8, 128)` 平铺，以及该单元内部的内层 `(2, 1)` 平铺（用于 bf16，使我们的加载总是 4 字节的倍数）。例如，下面是 `bf16[4,8]{1,0:T(2,4)(2,1)}`（颜色表示 (2,4) 块，红框表示 (2,1) 块）：

![](assets/img/tiling2.png)

平铺会影响张量块被加载进 VMEM 的效率，XLA 有时会在程序内部引入对张量进行"重新平铺"或"重新布局"的拷贝，有时开销不小。[^2]

### Graph Viewer {#graph-viewer}

虽然上面的一些 fusion 看起来复杂，但 XLA Graph Viewer 让它们更容易解析。例如下面是一个相当复杂的 fusion 的视图：

![](assets/img/graph-viewer.png)

多盯着一些 HLO 图看，并尝试把 HLO op 映射到你正在剖析的代码上，这真的很有帮助。把鼠标悬停在某个方框上，你通常会看到定义该函数的那行代码。

### 看一个（近乎）真实的示例 profile {#looking-at-a-realish-example-profile}

[这个 Colab](https://colab.research.google.com/drive/1_6krERgtolH7hbUIo7ewAMLlbA4fqEF8?usp=sharing) 包含一个伪造 Transformer 的示例 profile。如果你赶时间，[这里](https://ui.perfetto.dev/#!/?s=fa9f13b487bde622707c1a503f9227c34594760a)是一个 Perfetto 链接，至少可以看到 Trace Viewer。我比平时花了更多功夫用 `jax.named_scope` 调用为 trace 做标注，方便你辨认各部分在做什么。

![](assets/img/transformer-xprof.png)

看一看这份 profile，试着真正理解每个部分在做什么。我们稍微拆解一下，从 FFW 块开始：

![](assets/img/transformer-ffw.png)

这里我们放大到了 FFW 块。你会看到上投影（up-projection）Op 是一个 fusion（矩阵乘法），输入为 `bf16[8, 1024, 8192]` 和 `bf16[8192, 16384]`，输出为 `bf16[8, 1024, 16384]`。我知道（因为这段代码是我写的）这是一个 4 路数据并行（DP）、2 路模型并行（MP）分片矩阵乘法的局部视图，所以我们实际在做的是

**X:** `bf16[32, 1024, 8192]` \* **W<sub>in</sub>**: `bf16[8192, 32768]` -> **Tmp**: `bf16[32, 1024, 32768]`

**我们预期这要花多长时间？**首先，每个数据并行分片的批大小是 `8 * 1024 = 8192`，所以我们应该稳稳地处于计算受限状态。这是在 8 个 TPU v2 核心上运行的，因此我们预计耗时约 `2 * 32 * 1024 * 8192 * 32768 / (23e12 * 8) = 95.6ms`，而实际耗时几乎正好如此（96ms）。太棒了！这意味着我们获得了极佳的 FLOPs 利用率！

注意 Google Colab 已不再提供 TPU v2-8 切片。要获得一个真实的 8 核切片来跟着操作，你可以使用 [Kaggle](https://www.kaggle.com/)（它仍免费提供），或在 GCP 上开通一个 8 核切片。[^3]

**通信呢？**你会注意到藏在第二个矩阵乘法末尾的小 fusion。点击它，你会看到

```c
%fusion.1 = bf16[8,1024,4096]{2,1,0:T(8,128)(2,1)} fusion(bf16[8,1024,8192]{2,1,0:T(8,128)(2,1)} %fusion.31), kind=kCustom, calls=%all-reduce-scatter.1
```

这基本上是一个小的 ReduceScatter（这是 Graph Viewer 中的样子）；

![](assets/img/reduce-scatter-xprof.png)

我们预期它要花多长时间？我们是在一个 TPU v2 4x2 上做 ReduceScatter，这应该只需要一跳，双向带宽为 1.2e11。数组大小为 `2*32*1024*8192`，批维度被分成 4 份，所以每个分片是 `2*8*1024*8192=128MB`。因此这大约需要 1.1ms。**实际花了多长时间？**profile 中报告为 1.13ms。所以我们非常接近 Roofline！

**我们也来看看注意力！**这是注意力组件的 profile：

![](assets/img/attn-xprof.png)

我点击了 Q 投影 op，它使用一个形状为 [d<sub>model</sub> = 8192, n<sub>heads</sub> = 32, d<sub>qkv</sub> = 256] 的矩阵 $$W_Q$$。我们沿着头维度做 Megatron 分片。试着做同样的练习，计算这些运算应该花多长时间。

### Memory Profile {#memory-profile}

Memory Profile 让你很容易看到程序内存随时间的变化。这对调试 OOM 很有帮助。这里可以看到约 7.5GB 分配给了模型参数，还有约 8.5GB 空闲。所以我们还能往内存里塞下更多内容。

![](assets/img/memory-viewer.png)

## 习题 {#worked-problems}

**问题 1**：看一看[这个](https://colab.research.google.com/drive/1LfLO3OTr-_MWFPxUN36KJ3cqH0BcAoli?usp=sharing) Colab/profile，找出哪些地方看起来可疑，以及这里到底发生了什么。你能准确说出正在发生哪些计算、每个操作在做什么吗？涉及的每个矩阵的真实形状是什么，它们是如何分片的？*试着先不看代码、只看 profile。*

![](assets/img/all-reduce-profile.png)

<details class="answer-box" markdown="1">
<summary>点击这里查看答案。</summary>

这是两次矩阵乘法，具体来说就是：

```py
def matmul(w1, w2, x):
  return jnp.einsum('wf,bf->bw', w2, jnp.einsum('fw,bw->bf', w1, x))
```

你可以看到一个 reduce、两个大的 fusion 和一个 all-reduce。第一个大 fusion 是：

```%fusion.1 = bf16[4096]{0:T(1024)(128)(2,1)} fusion(bf16[4096,8192]{1,0:T(8,128)(2,1)} %param.1, bf16[8192]{0:T(1024)(128)(2,1)} %reduce.6), kind=kLoop, calls=%fused_computation.1```

它告诉我们每分片的形状是 `bf16[8192] * bf16[4096, 8192] -> bf16[4096]`（沿 8192 这一维）。通过观察最后的 AllReduce 带有 `replica_groups={{0,16,32,48,64,80,96,112}, ...}`，我们可以判断我们在做 8 路模型并行，所以真实形状是 `bf16[8, 8192] * bf16[32768, 8192] -> bf16[8, 32768]`。

</details>

**问题 2：**[前面那个 Transformer Colab](https://colab.research.google.com/drive/1_6krERgtolH7hbUIo7ewAMLlbA4fqEF8?usp=sharing) 实现了一个简单的模拟 Transformer。由于 Colab 不再提供 TPU v2-8 切片，你需要在 [Kaggle](https://www.kaggle.com/) 或一个 8 核 GCP 切片上运行它来跟着操作。按照 Colab 中的说明，对使用 GSPMD 分区的朴素 Transformer 做一次基准测试。每个部分花了多长时间？应该花多长时间？使用了什么分片方式？试着修正分片！*提示：使用 `jax.lax.with_sharding_constraint` 来约束行为。修正之后，你能得到的最佳 MFU 是多少？*

作为参考，初始版本大约 184ms/层，优化后的 profile 为 67ms/层。做完之后，试着盯着 profile，看你能否仅凭 profile 回答这些问题：

- 这是什么分片策略？
- 批大小、$$d_\text{model}$$、$$d_\text{ff}$$ 各是多少？
- 注意力与 MLP 块各占多少时间比例？
- 在 Roofline 下，每个 op 应该占多少时间比例？

**注意：**自这道题写成以来，XLA 编译器变得更好了。初始版本现在大约 90ms/层，而优化后的 profile 只好约 10ms/层（80ms/层）。不过，它仍然值得把玩，看看你能否做得更好。

<h3 markdown="1" class="next-section">第 9 部分到此结束。第 10 部分将深入探讨 JAX 并行，点击[这里](jax-stuff-zh.html)。</h3>


[^1]: 要获得这份 HLO，你可以运行 `jax.jit(f).lower(*args, **kwargs).compile().as_text()`。

[^2]: JAX 提供了一个<a href="https://docs.jax.dev/en/latest/notebooks/layout.html">实验性功能</a>来绕过这个问题：允许 XLA 为程序的输入计算其"偏好"的布局。当你用 `jax.jit` 对程序做"即时"编译时，通常会传入"模拟"输入，告诉 JAX 期望的形状和 dtype。这些输入通常还携带平铺信息，而这些信息未必最优。你可以改为把输入布局指定为 AUTO，`jax.jit` 就会返回被 jit 的程序所偏好的布局。然后你可以显式地以该布局加载张量，避免在程序内部引发拷贝。

[^3]: 如果你只是想在虚构的问题上把玩分片，也可以在 CPU 上用 `import jax; jax.config.update("jax_num_cpu_devices", 8)`（需要 jax >= 0.5.0）伪造 8 个设备，然后 `print(jax.devices())`。这只适用于玩具问题，不会反映真实性能。
