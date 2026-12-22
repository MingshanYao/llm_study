## JAX 中的并行是如何工作的？ {#how-does-parallelism-work-in-jax}

JAX 支持多设备编程的三种思路：

1. **编译器，你来掌舵！** 让 XLA 编译器自动切分数组，并决定为支撑给定程序需要添加哪些通信。这让你可以把一个在单设备上运行的程序，不加任何修改地自动运行在数千台设备上。
2. **JAX，你来掌舵！** 自动并行很棒，但有时编译器会做出一些疯狂的举动。显式分片让你可以像平常一样编写单设备代码，但由 JAX（而不是编译器）来处理分片传播。这意味着当你的意图不明确时，JAX 可以反过来向你求证。
3. **就让我直接写出我的本意，该死！** 编译器固然不错，但它们有时会做错事，加入你并不想要的通信。有时我们希望明确指定自己究竟打算执行哪些通信。

| 模式 | 视图？ | 显式分片？ | 显式集合通信？ |
|:---:|:---:|:---:|:---:|
| Auto（自动） | 全局 | ❌ | ❌ |
| Explicit（显式） | 全局 | ✅ | ❌ |
| Manual（手动） | 每设备 | ✅ | ✅ |

相应地，JAX 为每种模式都提供了 API：

1. `jax.jit`（搭配 `Auto` 网格轴）让你可以拿任意现有的 JAX 函数，用分片后的输入来调用它。随后 JAX 会使用 XLA 的 [Shardy](https://openxla.org/shardy) 编译器自动并行化该程序。XLA 会在需要时为你添加通信（AllGather、ReduceScatter、AllReduce 等），以支撑已有的运算。虽然它并不完美，但通常能相当不错地把你的程序自动扩展到任意数量的芯片，而无需改动代码。
2. 使用 `Explicit` 网格轴的 `jax.jit` 看起来与 (1) 类似，但分片传播交由 JAX 而不是 XLA 来处理。这意味着数组的分片实际上是 JAX 类型系统的一部分，JAX 可以在检测到有歧义的通信时报错，并让用户来消除歧义。
3. `jax.shard_map` 是更手动的对应方案。你得到的是程序的设备本地视图，想要的任何通信都必须自己显式写出来。有一个分片数组，想在每个设备上拿到完整数据？加一个 `jax.lax.all_gather`。想把一个数组跨设备求和？加一个 `jax.lax.psum`（即 AllReduce）。编程更难，但做出你不想要的事情的可能性也小得多。

<h3 id="auto-sharding-mode">自动分片模式</h3>

`jax.jit` 在 JAX 内部扮演两个角色。顾名思义，它把函数从 Python“即时”（just-in-time）编译为字节码（经由 XLA/HLO/LLO），让它跑得更快。但如果输入是分片的，或者用户指定了 `in_shardings` 或 `out_shardings`，它还会让 XLA 把计算分布到多个设备上，并按需添加通信。例如，下面是如何用 `jax.jit` 编写一个分片矩阵乘法：

```py
import jax
import jax.numpy as jnp

Auto = jax.sharding.AxisType.Auto

# This creates a fake set of 8 CPU devices so you can run this on a CPU without TPUs.
jax.config.update("jax_num_cpu_devices", 8)

# This creates a 2D 4x2 mesh with axis names X and Y that JAX uses by default.
# We explicitly tell JAX to let the XLA compiler infer sharding along these axes.
mesh = jax.make_mesh(axis_sizes=(4, 2), axis_names=('X', 'Y'), axis_types=(Auto, Auto))
jax.set_mesh(mesh)

# We create a matrix W and input activations In sharded across our devices.
In = jnp.zeros((8, 2048), dtype=jnp.bfloat16, device=jax.NamedSharding(mesh, jax.P('X', 'Y')))
W = jnp.zeros((2048, 8192), dtype=jnp.bfloat16, device=jax.NamedSharding(mesh, jax.P('Y', None)))

def matmul_square(In, W):
  return jnp.einsum('bd,df->bf', jnp.square(In), W)

# We can explicitly compile the sharded matmul function here. This adds all the
# necessary comms (e.g. an AllReduce after the matmul).
jit_matmul = jax.jit(matmul_square, out_shardings=jax.P('X', None)).lower(In, W).compile()

out = jit_matmul(In, W)
```

这会以任意分片自动运行，并把计算切分到我们的各个设备上。**但在硬件层面究竟发生了什么？**

1. 首先我们创建了跨设备分片的 In 和 W[^1]。W 沿收缩维度（contracting dimension）做了 2 路分片，而 In 做了 8 路分片：沿输入维度 4 路、沿收缩维度 2 路。这对应于分片 W[D<sub>Y</sub>, F] 和 In[B<sub>X</sub>, D<sub>Y</sub>]，也就是一种模型并行与数据并行的组合。
2. 如果我们在本地运行（即在单个设备上），`matmul_square` 只会把输入平方，然后做一次简单的矩阵乘法。但由于我们把 `out_shardings` 指定为 `P('X', None)`，输出将沿批维度分片、而在模型维度上复制，因此需要一次 AllReduce 才能算出来。

沿用前面章节的记号，这大概会做这样的事情：

1. Out[B<sub>X</sub>, F] { U<sub>Y</sub> } = In[B<sub>X</sub>, D<sub>Y</sub>] \*<sub>D</sub> W[D<sub>Y</sub>, F]
2. Out[B<sub>X</sub>, F] = **AllReduce**<sub>Y</sub>(Out[B<sub>X</sub>, F] { U<sub>Y</sub> })

`jax.jit` 会自动为我们加上这些！我们其实可以用 `jit_matmul.as_text()` 打印 HLO，看到如下 HLO（已大幅精简）：

```py
# This fusion is the actual matmul of the sharded inputs and matrix
%fusion = bf16[2,8192]{1,0:T(4,128)(2,1)S(1)} fusion(bf16[2,1024]{1,0:T(4,128)(2,1)} %param, bf16[8192,1024]{1,0:T(8,128)(2,1)S(1)} %copy-done)

# We reduce the partially summed results across devices
ROOT %AllReduce = bf16[2,8192]{1,0:T(4,128)(2,1)} AllReduce(bf16[2,8192]{1,0:T(4,128)(2,1)S(1)} %fusion)
```

上面可以看到矩阵乘法（那个 fusion）和 AllReduce。请特别注意形状。`bf16[2, 1024]` 是激活的本地视图，因为我们的 `batch_size=8` 被拆到了 4 个设备上，而 `d_model=2048` 同样被拆成了 2 份。

**这相当神奇！** 无论我们的程序有多复杂，[Shardy](https://openxla.org/shardy) 和 jit 都会尝试为所有中间激活找出分片方式，并按需添加通信。话虽如此，Shardy 也有缺陷。它会犯错。有时你看一份性能剖析（profile），会发现有些东西不对劲：一个巨大的 AllGather 占掉了剖析的 80%，而它本无必要。遇到这种情况，我们可以用 `jax.lax.with_sharding_constraint` 显式标注中间张量，试着纠正编译器。例如，对于两次矩阵乘法，我可以强制中间激活沿 `y` 维度分片（倒不是说这是个好主意），写法如下：

```py
import jax
import jax.numpy as jnp

Auto = jax.sharding.AxisType.Auto

mesh = jax.make_mesh((4, 2), ('X', 'Y'), (Auto, Auto))
jax.set_mesh(mesh)

def matmul(x, W_in, W_out):
  hidden = jnp.einsum('bd,df->bf', x, W_in)
  hidden = jax.lax.with_sharding_constraint(hidden, jax.P('X', 'Y'))
  return jnp.einsum('bf,df->bd', hidden, W_out)
```

在自动切分的世界里，你通过 `jax.lax.with_sharding_constraint` 控制中间分片，这大约构成了 JAX 并行编程的 60%。但“调教编译器”（compiler tickling）是出了名不好玩的编程模型。你可以给每个中间变量都加上标注，却仍然不知道能否得到想要的结果。那么，如果让 JAX 自己来处理并控制分片传播，会怎样呢？

<h3 id="explicit-sharding-mode">显式分片模式</h3>

显式分片（或者说“类型中的分片”）看起来与自动分片很像，但分片传播发生在 JAX 这一层！每个 JAX 运算都有一条分片规则，它接收该运算各参数的分片，并产出该运算结果的分片。你可以用 `jax.typeof` 查看结果的分片：

```py
import jax
import jax.numpy as jnp
import numpy as np

Explicit = jax.sharding.AxisType.Explicit

# Running on a TPU v5e 2x2. This assigns names to the two physical axes of the hardware.
mesh = jax.make_mesh(axis_sizes=(2, 2), axis_names=('X', 'Y'), axis_types=(Explicit, Explicit))

# This tells JAX to use this mesh for all operations, so you can just specify the PartitionSpec P.
jax.set_mesh(mesh)

x = jax.device_put(np.arange(16, dtype=np.float32).reshape(8, 2), jax.P('X', 'Y'))

@jax.jit
def f(x):
  print(jax.typeof(x))  # float32[8@X,2@Y]
  out = x * 2
  print(jax.typeof(out))  # float32[8@X,2@Y]
  return out

f(x)
```

可以看到，JAX 把分片从输入（`x`）传播到了输出（`out`），而且它们在追踪期（trace-time）就能通过 `jax.typeof` 查看。对大多数运算来说，这些规则简单而显然，因为只有一种合理的选择（例如逐元素运算保持相同的分片）。但对某些运算，结果该如何分片是有歧义的，这时 JAX 会在追踪期抛出错误，要求程序员显式提供 `out_sharding` 参数（例如 jnp.einsum、jnp.reshape 等）。我们再看一个存在冲突的例子：

```py
# We create a matrix W and input activations In sharded across our devices.
In = jnp.zeros((8, 2048), dtype=jnp.bfloat16, out_sharding=jax.P('X', 'Y'))
W = jnp.zeros((2048, 8192), dtype=jnp.bfloat16, out_sharding=jax.P('Y', None))

@jax.jit
def matmul_square(In, W):
  print(jax.typeof(In))  # bfloat16[8@X, 2048@Y]
  print(jax.typeof(W))  # bfloat16[2048@Y, 8192]
  return jnp.einsum('bd,df->bf', jnp.square(In), W)

matmul_square(In, W)  # This will error
```

这段代码会报错：

```
Contracting dimensions are sharded and it is ambiguous how the output should be sharded.
Please specify the output sharding via the `out_sharding` parameter.
Got lhs_contracting_spec=('Y',) and rhs_contracting_spec=('Y',)
```

这非常棒，因为 einsum 的输出该如何分片确实是有歧义的。输出分片可以是：
* P('X', 'Y')，这会引发一次 ReduceScatter；或者
* P('X', None)，这会引发一次 AllReduce

与自动模式不同，显式模式在检测到有歧义的通信时会直接报错，要求用户来解决。所以这里你可以这样写：

```py
@jax.jit
def matmul_square(In, W):
  return jnp.einsum('bd,df->bf', jnp.square(In), W, out_sharding=jax.P('X', 'Y'))

out = matmul_square(In, W)
print(jax.typeof(out))  # bfloat16[8@X,8192@Y]
```

自动模式与显式模式可以通过 `jax.sharding.auto_axes` 和 `jax.sharding.explicit_axes` API 组合使用。想了解更多信息，[这篇文档很值得一读](https://docs.jax.dev/en/latest/notebooks/explicit-sharding.html)。

<h3 id="manual-sharding-mode-via-shard-map">通过 shard_map 实现手动分片模式</h3>

Shardy 是“编译器掌舵”模式，而 jax [shard_map](https://jax.readthedocs.io/en/latest/jep/14273-shard-map.html) 则把一切都交到你手上。你像在 jax.jit 中那样指定输入的分片，但随后所有通信都要自己显式写出来。`jax.jit` 留给你的是程序的全局跨设备视图，而 `shard_map` 给你的是每设备的本地视图。

来看一个例子。试着推理一下这个函数做了什么：[^2]

```py
import jax
import jax.numpy as jnp

Explicit = jax.sharding.AxisType.Explicit

mesh = jax.make_mesh((2, 4), ('x', 'y'), (Explicit, Explicit))
jax.set_mesh(mesh)

x = jnp.arange(0, 512, dtype=jnp.int32, out_sharding=jax.P(('x', 'y')))

# This function will operate on 1/8th of the array.
@jax.shard_map(in_specs=jax.P(('x', 'y')), out_specs=jax.P())
def slice_and_average(x):
  assert x.shape == (512 // 8,)
  return jax.lax.pmean(x[:4], axis_name=('x', 'y'))

out = slice_and_average(x)
assert out.shape == (4,)
```

**这做了什么？** `slice_and_average` 在每块 TPU 上以数组的 1/8 运行，我们从中切出前 4 个元素，并在整个网格上求平均。这意味着我们实际上在做 `mean(x[:4], x[64:68], x[128:132], …)`。这挺酷的，因为用 JAX 的其他方式并不容易表达这个操作。

**为什么用它而不是 jax.jit？** 如果我们用的是 `jax.jit`，`slice_and_average` 看到的会是数组的全局视图（完整的 `[512,]` 数组）。我们就得先切出这个非均匀的切片，再求平均，而 XLA 必须正确地理解这一切。XLA 可能会加入错误的通信，或者干脆搞混。而在这里我们看到的是本地视图，只写我们需要的通信。

**示例 [集合矩阵乘法]：** 举一个更贴近实际的例子，假设我们想实现模型并行，其中激活一开始就按模型维度分片，即 A[B<sub>X</sub>, D<sub>Y</sub>] \*<sub>D</sub> W[D, F<sub>Y</sub>] -> Out[B<sub>X</sub>, F<sub>Y</sub>]。朴素的做法是先对 A 做 AllGather，然后做一次本地矩阵乘法：

1. A[B<sub>X</sub>, D] = **AllGather**<sub>Y</sub>(A[B<sub>X</sub>, D<sub>Y</sub>])
2. Out[B<sub>X</sub>, F<sub>Y</sub>] = A[B<sub>X</sub>, D] *<sub>D</sub> W[D, F<sub>Y</sub>]

遗憾的是，这样做不好，因为它无法让通信与计算重叠。要让两者重叠，可以用“集合矩阵乘法”（collective matmul），如 [Wang et al. 2023](https://dl.acm.org/doi/pdf/10.1145/3567955.3567959) 所述。算法基本如下：

* 对每个 Y 分片，用 A 的本地块与 W 的本地块做矩阵乘法，得到形状为 `[B / X, F / Y]` 的结果。与此同时，对 A 做置换（permute），让你在本地拿到下一块，做矩阵乘法，并把结果累加。

用 `jax.shard_map` 可以相当容易地实现它：

```py
import functools

import jax
import jax.numpy as jnp
import numpy as np

Explicit = jax.sharding.AxisType.Explicit

# This is intended to run on a TPU v5e-8 runtime. If you can't get this,
# try setting jax.config.update('jax_num_cpu_devices', 8).
#
mesh = jax.make_mesh(axis_sizes=(2, 4), axis_names=('X', 'Y'), axis_types=(Explicit, Explicit))
jax.set_mesh(mesh)

B, D, F = 1024, 2048, 8192
A = jnp.arange(np.prod((B, D))).reshape((B, D))
W = jnp.arange(np.prod((D, F))).reshape((D, F))

A = jax.device_put(A, jax.P('X', 'Y'))
W = jax.device_put(W, jax.P(None, 'Y'))

@functools.partial(jax.jit, out_shardings=jax.P('X', 'Y'))
def matmul(lhs, rhs):
  return lhs @ rhs

def collective_matmul_allgather_lhs_contracting(lhs, rhs):
  # lhs is the looped operand; rhs is the local operand
  axis_size = jax.lax.axis_size('Y')  # axis_size = 4 for this example
  idx = jax.lax.axis_index('Y')

  chunk_size = lhs.shape[1]
  assert rhs.shape[0] % chunk_size == 0

  def f(i, carrys):
    accum, lhs = carrys
    rhs_chunk = jax.lax.dynamic_slice_in_dim(rhs, (idx + i) % axis_size * chunk_size, chunk_size)
    # Matmul for a chunk
    update = lhs @ rhs_chunk
    # Circular shift to the left
    lhs = jax.lax.ppermute(
        lhs,
        axis_name='Y',
        perm=[(j, (j - 1) % axis_size) for j in range(axis_size)]
    )
    return accum + update, lhs

  accum = jnp.zeros((lhs.shape[0], rhs.shape[1]), dtype=lhs.dtype)
  accum = jax.lax.pcast(accum, ('X', 'Y'), to='varying')
  accum, lhs = jax.lax.fori_loop(0, axis_size - 1, f, (accum, lhs), unroll=True)

  # Compute the last chunk after the final permute to leave lhs in the state we found it
  i = axis_size - 1
  rhs_chunk = jax.lax.dynamic_slice_in_dim(rhs, (idx + i) % axis_size * chunk_size, chunk_size)
  update = lhs @ rhs_chunk
  return accum + update

jit_sharded_f = jax.jit(jax.shard_map(
  collective_matmul_allgather_lhs_contracting,
  in_specs=(jax.P('X', 'Y'), jax.P(None, 'Y')), out_specs=jax.P('X', 'Y')))

shmapped_out = jit_sharded_f(A, W)
expected_out = matmul(A, W)

np.testing.assert_array_equal(shmapped_out, expected_out)
```

这相当漂亮！我们可以对它做基准测试，发现它也快得多！[这里](https://imgur.com/a/e9I6SrM)是默认 jit 矩阵乘法的性能剖析，耗时 311us，开头有一个很大的阻塞式 AllGather：

![](assets/img/not-overlapped.png)

而[这里](https://imgur.com/a/21iy0Sv)是上面那个版本，耗时 244us。可以看到剖析里没有 AllGather，全是有用的计算！我们的 FLOPs 利用率也高得多。

![](assets/img/overlapped.png)

同样值得注意的是，收缩维度上不做分片时矩阵乘法耗时为 [224us](https://imgur.com/a/i3gNKfq)，所以我们这里已经非常接近未分片的基线了。这是一个很好的例子，展示了为提升 TPU 利用率你可能最终要做的那类性能工程。想看更多 `shard_map` 示例，[这篇笔记很棒](https://jax.readthedocs.io/en/latest/notebooks/shard_map.html#example-1-all-gather-on-one-side)。

下面是几道有用的实战题，试着用 `jax.jit` 或 `shard_map` 来实现它们！

## 实战题 {#worked-problems}

这里是一些随机的 JAX 相关题目。我之后还会再补充一些。所有这些题目都需要若干块 TPU。Colab 不再发放 TPU v2-8 切片了，所以请使用 [Kaggle](https://www.kaggle.com/)（它仍然免费提供）或者一个 8 核的 GCP 切片。[^3] 从现在起，我们假设你有 N 个设备可用。

**题目 1：** 设 **A** 是一个激活数组，形状为 float32[S<sub>X</sub>, D<sub>Y</sub>]，且 `X * Y = N`。请完成以下任务：

1. 用 JAX 写一个函数，计算每个 `(X, Y)` 分片内部的平均值，即返回一个大小为 [X, Y] 的数组，其中 `arr[i, j]` 是分片 `(i, j)` 上的平均值。分别用 `jax.jit` 和 `shard_map` 实现。对两者做性能剖析，看看各自花了多长时间。有没有加入任何通信？*提示：本不该有，但有时 XLA 还是会加。*

2. 用 JAX 写一个函数，对**沿 X 的每个分片内部**的某个位移量返回 `roll(x, shift, axis=0) - x`。我还没自虐到非要你用 jax.jit 来做这件事，所以只用 `shard_map` 实现就好。

<details class="answer-box" markdown="1">
<summary>点击此处查看答案。</summary>

**第 1 部分：** 下面是第 1 部分的一个解法。注意 `jax.jit` 解法中我们不得不做的那些相当复杂的 reshape。

```py
import numpy as np

import jax
import jax.numpy as jnp

Auto = jax.sharding.AxisType.Auto

mesh = jax.make_mesh((4, 2), ('X','Y'), (Auto, Auto))

average_shmap = jax.shard_map(
    lambda x: x.mean(keepdims=True),
    mesh=mesh,
    in_specs=jax.P('X','Y'), out_specs=jax.P('X','Y')
)

def average(x):
  X, Y = mesh.axis_sizes
  return x.reshape(X, x.shape[0] // X, Y, x.shape[1] // Y).mean(axis=(1, 3))

average_jit = jax.jit(average, out_shardings=jax.NamedSharding(mesh, jax.P('X','Y')))

x = jnp.arange(8 * 64 * 8, dtype=jnp.float32).reshape(8 * 64, 8)
x = jax.device_put(x, jax.NamedSharding(mesh, jax.P('X','Y')))

y1 = average_shmap(x)
y2 = average_jit(x)

np.testing.assert_array_equal(y1, y2)
```

**第 2 部分：** 下面是第 2 部分的类似解法。题目要求的是 `shard_map` 版本，但这里也附上了一个 `jax.jit` 版本以供对比。

```py
import numpy as np

import jax
import jax.numpy as jnp

import functools

Auto = jax.sharding.AxisType.Auto

mesh = jax.make_mesh((4, 2), ('X','Y'), (Auto, Auto))

def shift_shmap(x, shift: int):
  shmapped = jax.shard_map(
      lambda x: jnp.roll(x, shift, axis=0) - x,
      mesh=mesh,
      in_specs=jax.P('X','Y'), out_specs=jax.P('X','Y')
  )
  return shmapped(x)

@functools.partial(jax.jit, static_argnames=['shift'], out_shardings=jax.NamedSharding(mesh, jax.P('X','Y')))
def shift_jit(x, shift: int):
  X, Y = mesh.axis_sizes
  reshaped = x.reshape(X, x.shape[0] // X, -1)
  return (jnp.roll(reshaped, shift, axis=1) - reshaped).reshape(x.shape[0], x.shape[1])

x = jnp.arange(8 * 64 * 8, dtype=jnp.float32).reshape(8 * 64, 8)
x = jax.device_put(x, jax.NamedSharding(mesh, jax.P('X','Y')))

y1 = shift_shmap(x, 5)
y2 = shift_jit(x, 5)

np.testing.assert_array_equal(y1, y2)
```

</details>

**题目 2：** 这里我们一起来搭一个基础的“专家混合”（mixture of experts）模型。设 **W**: float32[E<sub>X</sub>, D, F] 是一组 E 个“专家”矩阵。设 **A**: float32[S<sub>X</sub>, D]（我们的激活），并设 **B**: int32[S<sub>X</sub>] 是一组“路由分配”，其中 B[i] 是 `[0, E)` 范围内的一个整数，告诉我们想用哪个矩阵来处理该激活。我们想用 JAX 写一个函数，返回 `Out[i] = A[i] @ W[B[i]]`。

1. 先完全忽略分片。把这些张量都做得足够小，让它们能装进单个设备。写出这个函数的本地实现。*确保不要物化（materialize）一个形状为 `[S, D, F]` 的数组！提示：有几种做法。最简单的是遍历专家，把整个 **A** 乘以 `W[e]`，然后把没有路由到专家 `e` 的 token 掩掉。另一种做法是按专家把 token 排序，放进一个形状为 `[E, S, D]` 的带填充（padded）缓冲区，做一次批量矩阵乘法，并把填充部分掩掉（为什么第二维的大小必须是 S？）。`jax.lax.ragged_dot` 能实现排序版本而无需填充。*

2. 如果你只是把上面的方法用 `jax.jit` 包起来，会发生一些事情。对它做性能剖析，看看它决定做哪些通信。耗时多久？

3. 你会注意到上面做法的一个问题：它很可能把完整的激活集合 **A** 收集到本地，即 AllGather<sub>X</sub>([S<sub>X</sub>, D])。这不仅在通信上昂贵，如果我们无法在本地装下完整的激活集合，在内存上也极其昂贵。请用 `shard_map` 和显式通信来实现上面的功能。

      1. 第一遍实现，最简单的可能是用 `jax.lax.all_gather`，然后像第 1 步那样重排。

      2. 第二遍实现，试着避免物化任何大小为 `[E, S, D]` 的数组，即试着在 `jax.lax.while_loop` 内部用 `jax.lax.all_to_all`，以不规则（ragged）的方式完成计算。这样你就能避免物化完整激活，也不会在填充上浪费算力。这比你最初的实现快多少？

4. 大多数 MoE 会路由到多个（k 个）专家，然后对结果求平均。重构上面的代码来实现这一点。此时设 **B**: int32[S<sub>X</sub>, k]，表示要路由到的 k 个专家。

<details class="answer-box" markdown="1">
<summary>点击此处查看（部分）答案。</summary>

**第 1 部分：** 这里你有很多选择。下面是最简单的一种，它只是带掩码地遍历专家，从不对 token 排序：

```py
def moe_local(W: jnp.ndarray, A: jnp.ndarray, B: jnp.ndarray) -> jnp.ndarray:
    S, _ = A.shape
    E, _, F = W.shape

    def expert_forward(carry, e):
        output = carry  # [S, F]
        mask = (B == e)[:, None]  # [S, 1]
        expert_result = A @ W[e]  # [S, F] - this expert's transform of ALL tokens
        output = output + expert_result * mask  # Only keep results for assigned tokens
        return output, None

    output = jnp.zeros((S, F))
    output, _ = jax.lax.scan(expert_forward, output, jnp.arange(E))

    return output
```

这会浪费算力，因为每个专家都处理每个 token。更高效的选项是按专家对 token 排序，然后使用 `jax.lax.ragged_dot`：它接收排序后的激活以及每个专家的 token 数量，无需任何填充或掩码就能完成矩阵乘法。

**第 3 部分：** 这里我只勾勒一下伪代码（如果你有干净的解法，欢迎补充）：

```py
chunk_size = 128
def matmul(W, x, B):
  i = 0
  outs = []
  x = # sort x according to assignments
  while (chunk := x[i:i+chunk_size]).any():
     chunk = all_to_all(chunk)
     outs.append(matmul_local(W, chunk))
     i += chunk_size
  return concat(outs)
```

基本思路是遍历数组的各个块，把它们排序并做一次 all_to_all，然后执行本地的 FLOPs。

</details>

**题目 3：** 上面的集合矩阵乘法例子对真实的 LLM 其实非常相关。我们来改造这个例子，实现完整的 Transformer 堆叠。

1. 作为练习，先实现一个 AllReduce 集合矩阵乘法，即 A[B<sub>X</sub>, D<sub>Y</sub>] \*<sub>D</sub> W[D<sub>Y</sub>, F] -> Out[B<sub>X</sub>, F]。注意输出只沿 X 分片，也就是说它在 Y 上是复制的。朴素算法上面已经讨论过，基本就是一次本地矩阵乘法后跟一次 AllReduce。试着做出这个操作的通信重叠“集合”版本。*提示：沿输出维度做分块（tile），并尽管使用 `jax.lax.psum`（即 AllReduce）。* *注意：由于 XLA 处理这类问题的方式，它实际上未必比基线更快。*

2. 与上面 AllReduce 集合矩阵乘法互补的是 ReduceScatter 集合矩阵乘法，即 Tmp[B<sub>X</sub>, F<sub>Y</sub>] \*<sub>F</sub> W2[F<sub>Y</sub>, D] -> Out[B<sub>X</sub>, D<sub>Y</sub>]。这出现在 Transformer 的下投影（down-projection）矩阵中。用 JAX 实现它的一个集合式、重叠版本。注意只传递你所需的最少数据量。*提示：试着在累加结果的同时对它做置换。*

3. 把正文中的 AllGather 集合矩阵乘法与 (2) 中的 ReduceScatter 集合矩阵乘法组合起来，构成一个端到端的 Transformer 块，执行 In[B<sub>X</sub>, D<sub>Y</sub>] \*<sub>D</sub> W<sub>in</sub>[D, F<sub>Y</sub>] \*<sub>F</sub> W<sub>out</sub>[F<sub>Y</sub>, D] -> Out[B<sub>X</sub>, D<sub>Y</sub>]，并让通信重叠。[^4] 这比 `jax.jit` 实现快多少？

**题目 4：** 上面实现的所有集合矩阵乘法都是单向的：它们只朝一个方向做置换。重写集合 AllReduce 矩阵乘法和集合 ReduceScatter 矩阵乘法，改用双向通信。它们能快多少？

### 第 10 部分到此结束。基本就是这些了！要看最终结论与延伸阅读，请点击[这里](conclusion-zh.html)。 {#thats-all-for-part-10-thats-basically-it-for-final-conclusions-and-further-reading-click-here}


[^1]: 注意我们是怎么做的。这是创建具有特定分片的数组的一种方式（即在创建函数中加上 device 参数）。另一种是先用 `jnp.array(....)` 正常创建数组，然后再做例如 `jax.device_put(..., jax.P('X', 'Y'))`。还有一种是写一个创建你想要的数组的函数，然后用你想要的 `out_shardings` 对它做 jit 编译。

[^2]: 如果你想自己在 colab 里通过模拟一个网格来玩这个例子，可以用下面这个单元格做到：`import jax; jax.config.update('jax_num_cpu_devices', 8)`

[^3]: 如果你只是想在假问题上模拟一个网格，也可以在 CPU 上伪造 8 个设备：`import jax; jax.config.update('jax_num_cpu_devices', 8)`（需要 jax >= 0.5.0），不过这不会反映真实性能。

[^4]: 和前面一样，我们不能先做 $W_{in} \cdot W_{out}$，因为这里省略了一个非线性。
