# 超大规模训练手册

The Ultra-Scale Playbook：在 GPU 集群上训练大语言模型

> 📊 交互横幅（各并行配置的吞吐/显存散点云）：Markdown 无法嵌入交互组件，请打开同目录的 `ultrascale-playbook-zh.html` 查看。

我们在多达 512 块 GPU 上进行了超过 4000 次扩展实验，并测量了吞吐量
（标记的大小）和 GPU 利用率（标记的颜色）。请注意，在这张可视化图中，两者
都按模型规模做了归一化。

数千块 GPU 和谐共鸣、齐声运转。这就是训练当今最强大 AI 模型所需要的条件——一场算力的交响乐，而直到不久前，这还只是顶尖研究实验室的专属领域。开源改变了这一格局，但还没有彻底改变。是的，你可以下载最新的 [Llama](https://huggingface.co/meta-llama) 或 [DeepSeek](https://huggingface.co/deepseek-ai) 模型。是的，你可以阅读它们的[技术报告](https://ai.meta.com/research/publications/the-llama-3-herd-of-models/)和[实验报告](https://github.com/deepseek-ai/DeepSeek-R1/blob/main/DeepSeek_R1.pdf)。但最具挑战性的部分——训练代码，以及协调 GPU 来训练这些庞大系统所需的知识与技巧——仍然笼罩在复杂性之中，散落在一系列互不关联的论文和往往不公开的代码库里。

阅读时间：2-4 天。  
为了获得最佳阅读体验，我们建议不要使用手机阅读。

这本开源的书就是为了改变这一现状。我们将从基础讲起，带你逐步掌握把大语言模型的训练从一块 GPU 扩展到几十块、几百块甚至几千块 GPU 所需的知识，并用实际的代码示例和可复现的基准测试来阐释理论。

随着训练这些模型所用的集群规模不断增长，人们发明了各种技术，例如数据并行（DP）、张量并行（TP）、流水线并行（PP）、上下文并行（CP），以及 ZeRO 或内核融合，以确保 GPU 始终得到高度利用。这大幅缩短了训练时间，也让这些昂贵的硬件物尽其用。更重要的是，扩展 AI 训练的挑战并不止于构建最初的模型——各团队发现，在专门数据上微调大模型往往能取得最好的效果，而这通常也涉及同样的分布式训练技术。在本书中，我们会循序渐进地讲解所有这些技术——从最简单的到最精巧的——同时保持一条连贯的故事线，让你理解每种方法的来龙去脉。

如果你有任何问题或意见，欢迎在[社区讨论区（Community tab）](https://huggingface.co/spaces/nanotron/ultrascale-playbook/discussions?status=open&type=discussion)发起讨论！

我们假设你对当前的 LLM 架构有一些简单的基础知识，并大致熟悉深度学习模型的训练方式，但你完全可以是个分布式训练的新手。如果需要补课，模型训练的基础知识可以在 [DeepLearning.ai](https://www.deeplearning.ai) 的优秀课程或 [PyTorch 教程入门部分](https://pytorch.org/tutorials/beginner/basics/intro.html)中找到。本书可以看作三部曲的第二部，前作是我们关于预训练数据处理的博客，也就是所谓的“[FineWeb 博客文章](https://huggingface.co/spaces/HuggingFaceFW/blogpost-fineweb-v1)”。读完这两篇博客，你就应该几乎掌握了充分理解当今高性能 LLM 是如何构建的全部核心知识，只差关于数据配比和架构选择的最后几味调料就能凑齐整个配方了（敬请期待第三部……）。

我们非常感谢整个 [distill.pub](https://distill.pub/) 团队，本博客文章所基于的模板正是他们创建的。

本书建立在以下**三大基础**之上：

**理论与概念的快速入门：**在深入代码和实验之前，我们想先从宏观层面理解每种方法的工作原理，以及它的优势和局限。你会了解到语言模型的哪些部分在吞噬你的显存，以及这发生在训练的哪个阶段。你会学到如何通过并行化模型来解决显存约束，并通过扩展 GPU 数量来提升吞吐量。学完之后，你就能理解下面这个用于计算 transformer 模型显存占用明细的小组件是如何工作的：

请注意，这个小组件里还缺少流水线并行。这就留给读者作为练习来补充了。

> 📊 **交互组件：Transformer 显存计算器**（可调注意力头数、批大小、隐藏维度、层数、序列长度、TP/DP/ZeRO、重计算、序列并行等，实时 treemap 分解）。请打开同目录的 `ultrascale-playbook-zh.html` 操作。

（如果你完全看不懂这个小组件在干什么，别担心。这正是我们写这本书的原因。）

这个小组件给出的是理论上的显存明细，我们还制作了[下面这个工具](https://huggingface.co/spaces/nanotron/predict_memory)，可以用来预测一次训练运行中的显存占用：

[ ![显存预测工具](assets/images/predict_memory_tool.png) ](https://huggingface.co/spaces/nanotron/predict_memory)

**清晰的代码实现：**理论是一回事，但在动手实现时，我们会发现各种边界情况和重要细节。因此我们会尽可能链接到实现参考。视具体情况，我们会使用两套代码参考：

  * [picotron](https://github.com/huggingface/picotron) 仓库是为教学而构建的，因此它通常把各个概念实现在单个、自包含的短文件中。

  * 另一方面，如果想看生产级代码，我们会参考 [nanotron](https://github.com/huggingface/nanotron) 的实现，这是 Hugging Face 使用的生产级训练代码库。

如果你更想看分布式训练的视频而不是阅读博客或 picotron 代码，可以去看看 [Ferdinand 的 YouTube 频道](https://www.youtube.com/watch?v=u2VSwDDpaBM&list=PL-_armZiJvAnhcRr6yTJ0__f3Oi-LLi9S)。

**真实的训练效率基准测试：**最后，_实际_如何扩展你的 LLM 训练取决于你的基础设施，比如芯片类型、互连方式等等，我们无法给出一个统一通用的配方。但我们能给出的是一套对多种配置进行基准测试的方法，而这正是我们在自己的集群上所做的！我们运行了超过 4100 次分布式实验（算上测试运行则超过 1.6 万次），动用了多达 512 块 GPU，扫描了大量可能的分布式训练布局和模型规模。

> 📊 交互图表（benchmarks_interactive）：请打开同目录的 `ultrascale-playbook-zh.html` 查看与操作。

如你所见，要讲的内容相当多。在扎进分布式训练的战壕之前，让我们先从宏观上快速看看本书将要涵盖的挑战。

## 宏观概览（High level overview）

本书要讲的所有技术，都是为了应对以下三大关键挑战中的一个或多个，这些挑战会在全书中反复出现：

  1. **显存占用**：这是一个硬性限制——如果一个训练步骤装不进显存，训练就无法进行
  2. **计算效率**：我们希望硬件把大部分时间花在计算上，因此需要减少花在数据传输或等待其他 GPU 完成工作上的时间。
  3. **通信开销**：我们希望尽量减少通信开销，因为它会让 GPU 闲置。为此，我们会尽量充分利用节点内（快）和节点间（慢）的带宽，并尽可能让通信与计算重叠。

在很多地方我们会看到，可以用其中一种资源（计算、通信、显存）去换取另一种（例如重计算或张量并行）。找到合适的平衡点是扩展训练的关键。

由于本书内容非常庞大，我们制作了一份[速查表](assets/images/ultra-cheatsheet.svg)来帮助你在书中导航并抓住总体要点。在这片惊涛骇浪中航行时，请把它贴身带好！

[![速查表](assets/images/ultra-cheatsheet.svg)](assets/images/ultra-cheatsheet.svg)

## 第一步：在单块 GPU 上训练（First Steps: Training on one GPU）

<div class="audio-container">
<audio controls preload="none"><source src="https://huggingface.co/spaces/nanotron/ultrascale-playbook/resolve/main/assets/audio/Single%20GPU%20Model%20Training_%20Memory%2C%20Batch%20Size%2C%20and%20Optimization.wav" type="audio/wav"></audio>
<div class="figure-legend"><p>如果你想给阅读体验增添一点播客的感觉，不妨在阅读的同时，听听 NotebookLM 的主持人讨论本书前几节的内容。</p><p class="audio-src"><a href="https://huggingface.co/spaces/nanotron/ultrascale-playbook/resolve/main/assets/audio/Single%20GPU%20Model%20Training_%20Memory%2C%20Batch%20Size%2C%20and%20Optimization.wav">音频源（需联网播放）</a></p></div>
</div>

在开始向多块 GPU 扩展之前，让我们先快速回顾一下模型训练的最基本流程。当模型在单块 GPU 上训练时，训练通常包含三个步骤：

  1. 前向传播（forward pass）：把输入送进模型，得到输出，
  2. 反向传播（backward pass）：计算梯度，以及
  3. 优化步骤（optimization step）：利用梯度更新参数

后面我们会看到，这些步骤可能会被重复或交织进行，但现在我们先从简单情形开始。

它大致看起来是这样的：

![first_steps_simple_training](assets/images/first_steps_simple_training.svg)

> 📊 交互示意图（first_steps_simple_training）：悬停查看元素细节请打开同目录的 `ultrascale-playbook-zh.html`。


在这张图中，顶行的方框可以看作模型内部依次排列的层（底行同理）。粉色方框是这些层各自对应的梯度，在反向传播过程中计算得到。

**batch size（bs）**是模型训练的重要超参数之一，它同时影响模型的收敛性和吞吐量。

在训练早期，较小的 batch size 很有用，可以在训练的“地形”上快速移动，迅速到达一个较优的学习点。然而到了训练后期，较小的 batch size 会让梯度一直充满噪声，模型可能无法收敛到最优的最终性能。而在另一个极端，较大的 batch size 虽然能给出非常精确的梯度估计，却往往不能充分利用每个训练 token，使收敛变慢，还可能浪费算力。关于这个话题，你可以在 OpenAI 关于 large-batch training 的论文，或 MiniMax-01 [技术报告](https://filecdn.minimax.chat/_Arxiv_MiniMax_01_Report.pdf)的 4.2 节中找到很好的早期讨论。

例如，在 DeepSeek-V3/R1 的训练中，“在前 469B token 的训练过程中，batch size 从 3072 个输入序列逐步增加到 15360，之后的训练中则保持在 15360 个输入样本”。

batch size 还会影响在给定文本数据集上训练所需的时间：batch size 越小，训练同样数量的样本就需要更多的优化器步骤。优化器步骤（在计算时间上）代价不菲，因此相比使用更大的 batch size，总训练时间会增加。话虽如此，需要注意的是，batch size 通常可以在最优 batch size 附近相当大的范围内调整，而不会对模型性能产生重大影响，也就是说，在最优 batch size 附近，最终模型性能对具体 batch size 数值的敏感度通常相当低。

在 LLM 预训练社区中，batch size 通常以 token 数而不是样本数来报告（bst = Batch Size Tokens，即以 token 计的 batch size），这使得训练数字基本不受训练时所用具体输入序列长度的影响。

在最简单的情形——单机训练——下，bs（以样本计）和 bst 可以根据模型输入序列长度（seq）按如下方式计算：

bst = bs \cdot seq

从这里开始，我们给出的 batch size 公式都以样本为单位，但你随时可以把它乘以序列长度，得到以 token 为单位的对应值。

近期 LLM 训练的一个理想区间通常是每批 400 万到 6000 万 token 的量级。这些年来，batch size 和训练语料规模都在稳步增长：Llama 1 以约 400 万 token 的 batch size 训练了 1.4 万亿 token，而 DeepSeek 则以约 6000 万 token 的 batch size 训练了 14 万亿 token。

**当我们把模型训练扩展到这样的 large batch 时，第一个挑战已经迎面而来：显存不足（out-of-memory）问题。当我们的 GPU 显存装不下目标 batch size 的一整批数据时，该怎么办？**

让我们先快速弄清楚，究竟是什么导致了显存不足。这会帮助我们建立一些关于训练一个模型所需显存的有用直觉。

### Transformer 中的显存占用（Memory usage in Transformers）

训练神经网络模型时，需要在显存中存放几类东西：

  * 模型权重
  * 模型梯度
  * 优化器状态
  * 计算梯度所需的激活值

📝 注意

你可能以为可以精确计算出一个模型的显存需求，但还有一些额外的显存占用者，让精确计算变得困难：

  * CUDA 内核通常需要 1-2 GB 显存，你可以很快验证这一点：运行 `import torch; torch.ones((1, 1)).to("cuda")`，然后用 `nvidia-smi` 查看显存。
  * 还有一些来自缓冲区、中间结果的零散显存占用，以及因碎片化而无法使用的一部分显存

我们会忽略后面这两项贡献，因为它们通常是小而恒定的因素。

这些东西都以张量的形式存储，而张量有不同的_形状_和_精度_。_形状_由 batch size、序列长度、模型隐藏维度、注意力头数、词表大小等超参数决定，还取决于后面会讲到的可能的模型分片方式。_精度_指的是 FP32、BF16 或 FP8 这类格式，它们分别需要 4、2 或 1 个字节来存储张量中的每一个数值。我们会在混合精度训练一节中完整讨论各种精度及其权衡，现在只需记住：这些不同格式的显存需求各不相同，而这会影响我们需要存储的那些东西的显存占用。

那么，如何根据这些变量快速确定显存占用呢？一个简单的办法是靠经验行事——直接测一下。

#### 剖析显存占用

借助 PyTorch 剖析器（profiler），我们可以了解训练过程中显存（GPU memory）是如何分配的。可以看到，显存占用（memory usage）并不是一个静态的东西，而是在整个训练过程中、乃至在一个训练步内部都会大幅波动：

请参阅 A1：分布式训练剖析（Distributed Training Profiling），那里有一份如何剖析你的模型的完整教程。

> 📊 交互图表（memory-profile）：请打开同目录的 `ultrascale-playbook-zh.html` 查看与操作。

显然，第一步看起来和后续各步非常不同，不过我们先来看看一个训练步的总体结构：首先在前向传播时激活值（activations）迅速增加，然后在反向传播期间梯度（gradients）逐步累积，而随着反向传播的推进，那些用来计算梯度的已存储激活值会被逐渐清空。最后，我们执行优化步，在这期间我们需要全部梯度，然后更新优化器状态（optimizer states），之后才开始下一次前向传播。

为什么第一步看起来不一样：激活值迅速增加，然后会在一段时间内保持平稳。在这第一步里，torch 缓存分配器做了大量准备工作，预先准备好显存分配，以加速后续各步，让它们之后不必再去搜索空闲显存块（参见 [Zach 的博客](https://zdevito.github.io/2022/08/04/cuda-caching-allocator.html)）。第一步之后我们还会看到优化器状态出现，它通常会抬高后续训练步的显存占用。

有没有注意到，有时训练在第一步能成功，却在随后的训练步中 OOM（显存溢出）？这可以用第一步之后优化器状态的逐步建立来解释。

现在我们对显存有了初步的认识，接下来看看：扩大训练规模往往就是一个在把各项（激活值、参数、梯度、优化器状态）的显存需求控制在 GPU 显存约束之内的同时，最大化计算效率的问题。

#### 权重/梯度/优化器状态的显存占用

我们先从清单里的前 3 项开始：模型的权重（weights）、梯度和优化器状态。它们所需的显存其实相当容易估算。

对于一个简单的 transformer 大语言模型，参数量由[下面的公式](https://michaelwornow.net/2024/01/18/counting-params-in-transformer)给出：

N = h * v + L * (12 * h^2 + 13 * h) + 2*h  我们没有计入位置嵌入的参数量，因为我们不使用固定的位置嵌入。

在这个等式中，h 是隐藏维度，v 是词表大小，L 是模型的层数。注意观察这个等式可以发现，在隐藏维度很大时占主导的将是 h^2 项，因为随着我们扩大参数规模，它是唯一按二次方增长的项。

参数和梯度的显存需求很简单，就是参数量乘以每个参数所占的字节数。在经典的全精度（FP32）训练中，参数和梯度各需要 4 字节；而优化器如果使用 Adam，则需要存储动量和方差，这又给每个参数增加了两个 4 字节。总结一下：

\begin{aligned} & m_{params} = 4 * N \\\ & m_{grad} = 4 * N \\\ & m_{opt} =
(4+4) * N \end{aligned}

现在我们来看看，如果使用更低的精度，情况会有什么变化。出于稳定性考虑（参见下文的混合精度训练一节），我们通常不会采用完全低精度训练，而是把较高精度和较低精度混着用，这就是所谓的「混合精度（mixed precision）」。如今混合精度训练的默认做法通常是：大部分计算使用 BF16——每个参数和梯度需要 2 字节——同时再额外保留一份 FP32 的模型权重和梯度副本，因此每个参数总共需要 12 字节。除了参数和梯度之外，我们还需要存储优化器状态：对于 Adam 优化器，这需要存储动量和方差，为了数值稳定性它们通常以 FP32 存储，各占 4 字节。

更多细节请参见下文我们介绍 ZeRO 方法的部分。

总结如下：

\begin{aligned} & m_{params} = 2 * N \\ & m_{grad} = 2 * N \\ &
m_{params\_fp32} = 4 * N \\ & m_{opt} = (4+4) * N \end{aligned}

📝 注意

有些库会把梯度存成 fp32，这会额外需要 $m_{params\_fp32} = 4 * N$ 的显存。例如 nanotron 就是这么做的，因为 `bf16` 对较小的数值是有损的，而我们始终把稳定性放在第一位。更多信息参见[这个 DeepSpeed issue](https://github.com/microsoft/DeepSpeed/issues/1773)。

📝 注意

参数的 FP32 副本（$m_{params\_fp32}$）在文献和代码库中有时被称为「主权重（master weights）」。

有趣的是，混合精度本身并不节省总体显存，它只是把显存以不同的方式分配到这三个组成部分上；而且如果我们在 FP32 中累积梯度，它实际上比全精度训练还多出 4 字节。但它仍然是有利的，因为用半精度计算前向/反向传播让我们能够：(1) 使用 GPU 上经过优化的低精度运算，速度更快；(2) 降低前向传播期间的激活值显存需求——正如上面和下面的图中所见，这是显存占用中很大的一部分。

我们来感受一下一个模型大概需要多少显存（全精度和混合精度给出的总量相同）：

**模型参数量** | **FP32 或 BF16（无 FP32 梯度累积）** | **BF16（有 FP32 梯度累积）**  
---|---|---  
1B | 16 GB | 20 GB  
7B | 112 GB | 140 GB  
70B | 1120 GB | 1400 GB  
405B | 6480 GB | 8100 GB  
  
用 FP8 训练代替 BF16 可以进一步降低显存占用，但它不够稳定，而且是一个非常活跃的研究课题（参见[这条推文](https://x.com/xariusrke/status/1826669126955278401)），我们稍后会更详细地介绍它。

可以看到，只要达到 **7B**（！），权重和优化器的显存需求就已经开始显著累加，并超出一块典型 GPU 的显存容量，例如 H100 GPU 的 80GB。

不过眼下，我们先从还能装进单块 GPU 的模型开始，来看看显存预算中最后一个大头：激活值显存。

#### 激活值显存占用

激活值显存比权重、梯度和优化器状态要难算一些，部分原因在于它依赖于模型的输入。如果你不确定我们为什么需要为反向传播存储激活值，[这篇参考资料](https://www.determined.ai/blog/act-mem-2)是一个很好的快速回顾。在仔细考察反向传播的计算方式之后，我们可以估算出混合精度下激活值所需的总显存，得到如下等式：

m_{act} = L \cdot seq \cdot bs \cdot h \cdot (34 + \frac{5 \cdot n_{heads} \cdot
seq}{h})

这里 L 是层数，seq 是序列长度，bs 是以样本数计的 batch size，h 是模型的隐藏维度，n_{heads} 是注意力头的数量。

关于这些数字的确切推导，你可以参阅 NVIDIA 那篇关于重计算的原始论文，它本质上要求你对 transformer 层中每个操作之间所有中间激活值的大小做一番记账。

这里一个有趣的观察是：对于给定的模型，显存占用并不是静态的；相反，它随 batch size 线性增长，随序列长度二次方增长。这意味着当我们增大 batch size 或用更长的序列训练时，激活值显存就是那个会爆炸的部分。我们可以用这个等式来看看不同序列长度下显存占用如何变化，例如对 Llama 模型（`bs=1`）：

> 📊 交互图表（memusage_activations）：请打开同目录的 `ultrascale-playbook-zh.html` 查看与操作。

这张图讲述了一个引人注目的故事：对于短序列（batch size 较小的情况也类似），激活值几乎可以忽略不计；但从大约 2-4k token 开始，它们就占据了相当可观的显存，而参数、梯度和优化器状态的占用（我们稍后会讨论）则基本与序列长度和 batch size 无关。

**对于大量输入 token（也就是较大的 batch size /长序列），激活值会成为遥遥领先的最大显存负担。**

有没有办法驯服这场「激活值爆炸」？问得好，读者！

是时候介绍我们的第一项技术了——它叫做**_激活重计算（activation recomputation）_ _–_ **它将帮助我们给激活值的显存占用设上限。这是当今大模型训练工具箱中一件必不可少的工具。

### 激活重计算（Activation recomputation）

**_激活重计算_**——也叫 _梯度检查点（gradient checkpointing）_ 或 _重物化（rematerialization）_——的总体思路是：在前向传播时丢弃一部分激活值以节省显存，并花费一些额外的计算，在反向传播期间即时把它们重新算出来。如果不做重计算，我们会存储每两个可学习操作（例如前馈、layernorm 等）之间的每一个隐藏状态，以便在反向传播时用它们来计算梯度。而使用重计算时，我们通常只在模型架构上的少数关键点存储激活值，丢弃其余的激活值，并在反向传播期间从最近保存的激活值出发即时重算它们——基本上就是把前向传播的一个子部分再执行一遍，用计算换显存。它大致看起来是这样的：

![activation_recomputation](assets/images/activation_recomputation.svg)

> 📊 交互示意图（activation_recomputation）：悬停查看元素细节请打开同目录的 `ultrascale-playbook-zh.html`。


选择要存储的关键激活值有几种策略：

  * **完全（Full）**：我们在 Transformer 模型每一层之间的过渡点对激活值做检查点。这通常被称为 `full` 策略，因为它需要对每一层再做一次前向传播，本质上相当于在反向传播期间额外增加了一整次前向传播。这个策略节省的显存最多，但在计算方面也是最昂贵的。它通常会把计算开销和时间增加多达 30-40%，这是非常明显的。
  * **选择性（Selective）**：一般来说我们可以比完全重计算做得更好。重计算论文的作者做了细致的分析，研究哪些激活值增长得最大、同时以 FLOPs 计的重计算代价最低。结果发现注意力计算恰好属于这一类，因此我们通常可以丢弃它们，把检查点集中在昂贵的前馈计算上。对于 GPT-3（175B）模型，这意味着**以 2.7% 的计算代价换取 70% 的激活值显存削减**。

在 DeepSeek V3 这样的近期模型中，采用的就是选择性检查点，它存储的注意力激活值尺寸甚至更小——使用了所谓的「多头潜在注意力（Multi-Head Latent Attention，MLA）」——以优化激活值显存占用。

我们来看看重计算策略在实践中能多么大幅地降低显存占用，以及选择性重计算（selective recomputation）如何在节省显存和重计算代价之间取得漂亮的平衡：

> 📊 交互图表（memory-recomputation）：请打开同目录的 `ultrascale-playbook-zh.html` 查看与操作。

这里还能清楚看到另一个趋势：长序列的激活值对较小的模型影响更大，因此重计算的效果会变得更加明显。

📝 注意

当你在衡量你的训练配置使用 GPU/TPU/加速器的效率时，通常会把重计算也算进去来计算总 FLOPS（每秒浮点运算次数），并与 GPU/TPU/加速器的理论最大 FLOPS 作比较。在计算一个训练步的 FLOPS 时把重计算计入，得到的值称为「硬件 FLOPS（hardware FLOPS）」，也就是加速器上实际执行的运算次数。把这个数除以训练步的时长，再除以加速器的最大 FLOPS，就得到了**_硬件 FLOPS 利用率（Hardware FLOPS Utilization，HFU）。_**

然而，归根结底真正重要的，是在给定数据集上训练一个模型所需的端到端时间。所以在比较各种 GPU/TPU/加速器时，如果其中某个加速器提供了足够的显存，让我们可以跳过重计算，从而每秒执行更少的运算（更低的 HFU）却训练得更快，那它应该得到奖励而不是惩罚。因此，另一种做法是计算所谓的**_模型 FLOPS 利用率（Model FLOPS Utilization，MFU）_**：与 HFU 不同，它只考虑模型前向+反向传播所必需的运算，不把重计算计入所测得的 FLOPs。因此这个值更多地取决于模型本身，而不是训练实现。

如今大多数训练框架都使用 FlashAttention（我们在下文会进一步介绍），它在自己的优化策略中原生集成了激活重计算：在反向传播中重算注意力分数和矩阵，而不是把它们存下来。因此，大多数使用 FlashAttention 的人其实已经在用选择性重计算了。

**正如你现在所理解的，激活重计算由于要重算而略微增加了 FLOPs 数量，却显著减少了显存访问开销。**

这种权衡在高速显存容量较小的硬件（比如 GPU）上尤其划算，因为访问显存通常比执行计算更慢。尽管多了额外的运算，总体效果往往反而是计算也更快了，同时显存占用还大幅降低。

现在我们已经学过了重计算，就能像上面的图中那样驯服激活值显存占用了！

然而，激活值仍然对 batch size 有线性依赖，而上面柱状图里的所有剖析用的都是 `bs=1`，所以当我们转向更大的 batch size 时，它可能又会成为问题。别灰心，我们的工具箱里还有第二件工具——**_梯度累积（gradient accumulation）_**前来救场！

### 梯度累积（Gradient accumulation）

梯度累积是一种避免显存爆炸的非常直接的方法，其做法是把我们的 batch 拆分成 micro-batch。我们会依次对每个 micro-batch 执行前向和反向传播、计算梯度，并且——顾名思义——在执行一次优化器步之前，把所有 micro-batch 的梯度加起来。实践中，优化步并不是在梯度之和上进行的，而是在梯度的平均值上进行的，这样结果就与梯度累积步数无关。

我们把每次前向传播的 batch size 称为 `micro-batch size`（mbs），把每两次优化器步之间的总体 batch size 称为 `global batch size`（gbs）。如果我们每做 8 次前向/反向传播才执行一次优化器步，那么 `global batch size` 就是 `micro-batch size` 的 8 倍。

我们现在所说的 ` global batch size `，对应的就是此前为了简单起见一直称为 ` batch size ` 的那个东西（现在我们把术语说得更精确，以避免歧义）。

有了梯度累积，global batch size 可以简单地按如下方式计算：

bs = gbs = mbs \times grad\_acc

梯度累积让我们能把 batch size 有效地增大到无穷大（甚至更大！），而显存占用保持不变。梯度累积还与激活重计算兼容，可以进一步降低显存。

![image.png](assets/images/gradaccumulation_diag.png)

使用梯度累积意味着我们需要保留用于累积梯度的缓冲区，它们会在整个训练步期间一直存在。而不用梯度累积时，反向传播中一边计算梯度、一边释放激活值显存，这意味着更低的峰值显存。

梯度累积让我们通过依次处理更小的 micro-batch（任一时刻只需保留一个 micro-batch 的激活值），来降低随 batch size 线性增长的激活值显存。

**不过有一个缺点：梯度累积要求每个优化步执行多次连续的前向/反向传播，从而增加了计算开销、拖慢了训练。天下没有免费的午餐！**

但如果你一直仔细跟着读，你大概已经注意到，每个 micro-batch 的前向/反向传播其实是可以并行运行的。各次前向/反向传播彼此独立，唯一的区别只是输入样本不同。看来是时候把我们的训练扩展到不止一块 GPU 上了！

在那之前，我们先快速看看如何可视化计算与通信，简短地游览一下分布式训练工具箱中最有用的工具之一：**剖析器（profiler）**。这个工具对于理解和验证 GPU 之间的通信与计算是如何发生的、瓶颈在哪里，将极其有用。

#### 剖析 GPU 计算与通信

PyTorch 的[剖析器](https://pytorch.org/tutorials/recipes/recipes/profiler_recipe.html)让我们能够精确地追踪并可视化训练期间 CPU 和 GPU 上发生的事情。它原生集成在 PyTorch 中。我们来看看怎么用：

```python
with torch.profiler.profile(
    activities=[
        torch.profiler.ProfilerActivity.CPU,
        torch.profiler.ProfilerActivity.CUDA,
    ],
    schedule=torch.profiler.schedule(wait=1, warmup=1, active=3),
    on_trace_ready=torch.profiler.tensorboard_trace_handler('./log/profile'),
    with_stack=True
) as prof:
    for step in range(steps):
        train_step()
        prof.step()
```

这会生成一份轨迹（trace），我们可以在 TensorBoard 或 Chrome 的 trace viewer 中可视化它。轨迹展示了：

  * CPU 线程向 GPU 异步发射内核（kernel）
  * 多条 CUDA 流并行处理计算与通信
  * 内核执行时间和显存分配

![profile_trace_annotated.png](assets/images/profile_trace_annotated.png)

示例轨迹：展示 CPU 线程向 GPU 异步发射内核，计算内核与通信在不同的 CUDA 流上并行发生

这份轨迹有助于识别诸如下面这些瓶颈：

  * 本可以重叠（overlap）却串行执行的计算与通信
  * GPU 等待数据传输的空闲时间
  * CPU 与 GPU 之间的内存搬移
  * 来自 CPU 的内核发射开销

理解这些模式对于优化分布式训练性能至关重要。例如，轨迹会清楚地显示梯度同步是否与反向计算恰当地重叠了——我们稍后会讨论这一点。

现在，让我们换一台更大的工作站 🖥️，配上几块 GPU，开始研究我们的第一项扩展技术——_**数据并行（data parallelism，DP）**，我们将会看到，它其实就是梯度累积的并行版本_。

## 数据并行（Data Parallelism）

<div class="audio-container">
<audio controls preload="none"><source src="https://huggingface.co/spaces/nanotron/ultrascale-playbook/resolve/main/assets/audio/Data%20Parallelism%20and%20ZeRO_%20Scaling%20Model%20Training.wav" type="audio/wav"></audio>
<div class="figure-legend"><p>为了给阅读增添一点播客的感觉，欢迎你在阅读的同时，收听 NotebookLM 主持人对本书以下章节的讨论。</p><p class="audio-src"><a href="https://huggingface.co/spaces/nanotron/ultrascale-playbook/resolve/main/assets/audio/Data%20Parallelism%20and%20ZeRO_%20Scaling%20Model%20Training.wav">音频源（需联网播放）</a></p></div>
</div>

数据并行（DP）背后的想法是把模型复制到多块 GPU 上（我们把这些副本称为“模型实例”），并让每块 GPU 在不同的数据 micro-batch 上并行地执行前向和反向传播，数据并行也因此得名。你很可能已经在简单的训练示例中见过数据并行了，但正如你很快会看到的，本节我们会深入得多，所以即便你已经了解大致思路，也请继续读下去。

![图片](assets/images/dp_diagram.png)

如果你还不熟悉广播（broadcast）、收集（gather）或全归约（all-reduce）这类分布式通信模式，我们在附录 A0：并行编程速成课（A0: Parallel Programming Crash Course）中准备了一份小小的速成教程。

每块 GPU 使用不同的 micro-batch，意味着各块 GPU 上会得到不同的梯度。因此，为了让不同 GPU 上的模型实例保持同步，各模型实例的梯度会通过一种叫作“全归约（all-reduce）”的操作取平均，这一步发生在反向传播期间、优化器更新之前。

这就引出了我们的第一个“分布式通信”原语：_**全归约（all-reduce）_**，它负责 GPU 实例与节点之间的同步和通信。

![图片](assets/images/dp_overlap1.svg)

朴素的 DP 实现会一直等到反向传播结束、拿到所有梯度之后，才在所有 DP rank 上触发一次全归约来同步这些梯度。但这种“先计算、后通信”的顺序执行方式是**绝对不行的！**因为我们不希望 GPU 在通信进行时闲置着，就像上图那样。

相反，我们应该尽可能让通信与计算重叠（overlap），让它们尽量同时进行。

下面来看三项优化，它们能让我们做得比朴素的初版实现好得多！

#### **第一项优化：**让梯度同步与反向传播重叠

我们刚才描述的朴素 DDP 方案的主要缺点在于：反向传播（_计算_）结束之后，我们必须等待梯度同步（_通信_）完成，才能更新参数。能不能让这段通信与计算重叠呢？答案是可以！

如上图所示，某一层的梯度（红色方块）甚至可以在更早层的梯度（左边的红色方块）还没算出来之前，就先被收集并求和。举例来说，只要最后一层的反向传播完成（最右边的方块），这些梯度就可以开始收集和求和，与此同时更早层的反向计算还在继续，一路向左推进。

![图片](assets/images/dp_overlap2.svg)

在 pytorch 中，这可以通过给每个参数挂上一个 _all-reduce 钩子函数（hook）_来实现。某个参数的梯度一旦就绪，就立刻触发一次全归约操作，而其他参数的梯度仍在计算中。这种方式让大部分全归约操作与梯度计算重叠，从而提升效率。下面是一个挂接钩子的简单函数：

```python
def register_backward_hook(self, hook):
    """
    Registers a backward hook for all parameters of the model that
    require gradients.
    """
    for p in self.module.parameters():
        if p.requires_grad is True:
            p.register_post_accumulate_grad_hook(hook)
```

让计算与通信重叠，减少了整个模型等待梯度同步所花的时间。梯度同步可以（至少部分地）与反向传播并行进行，从而显著加速数据并行。下面是带同步重叠的朴素 DP 的完整实现：

<details class="picotron-embed" markdown="1"><summary>👉 Picotron 中带重叠的朴素 DP 实现（点击展开）</summary>
[picotron/data_parallel/data_parallel.py · L10–L60](https://github.com/huggingface/picotron/blob/0035cce0e04afd6192763b11efe50010d8ad0f71/picotron/data_parallel/data_parallel.py#L10-L60)

```python
class DataParallelNaive(nn.Module):
    """
    Naive Data Parallelism. Not used in practice. But it is a good starting point to understand how data parallelism works.
    It implements a simple all-reduce operation to synchronize gradients across multiple processes.
    And `no_sync` context manager to disable gradient synchronization.
    """
    def __init__(self, module):
        """
        Initializes the DataParallel wrapper for a given module.

        Args:
            module (nn.Module): The model to be wrapped for data parallelism.
            process_group (torch.distributed.ProcessGroup): The process group used for gradient synchronization. 
                                                            It could be a data parallel or context parallel group.
        """
        super().__init__()
        self.module = module
        self.require_backward_grad_sync = True # whether to synchronize gradients during backward pass. Set to False when using gradient accumulation
        self.register_backward_hook(self._allreduce_grads)
    
    def forward(self, *inputs, **kwargs):
        return self.module(*inputs, **kwargs)
    
    def register_backward_hook(self, hook):
        """
        Registers a backward hook for all parameters of the model that require gradients.    
        """
        for p in self.module.parameters():
            if p.requires_grad is True:
                p.register_hook(hook)
                
    def _allreduce_grads(self, grad):
        """
        Performs an all-reduce operation to synchronize gradients across multiple processes.    
        """
        # No synchronization needed during gradient accumulation, except at the final accumulation step.
        if self.require_backward_grad_sync:
            dist.all_reduce(grad, op=dist.ReduceOp.SUM, group=pgm.process_group_manager.cp_dp_group)
            grad /= pgm.process_group_manager.cp_dp_world_size
        return grad 
    
    @contextlib.contextmanager
    def no_sync(self):
        """
        A context manager to temporarily disable gradient synchronization. 
        This is useful for performing multiple backward passes during gradient accumulation without synchronizing 
        gradients in between.
        """
        self.require_backward_grad_sync = False
        yield
        self.require_backward_grad_sync = True
```
</details>

这是我们第一个“_计算与通信重叠_”的例子。本篇博文中我们会多次讨论这一话题，它是把扩展效率做到极致的一项关键技术。不过，效率还能进一步提升！

#### **第二项优化：**梯度分桶（Bucketing）

GPU 操作通常在大张量上执行时更高效，而不是让许多操作跑在一堆小张量上。通信操作也是如此。因此，我们可以把梯度分组装进一个个桶（bucket）里，对同一个桶内的所有梯度只发起一次全归约，而不是对每个梯度分别做独立的全归约。整体看起来大致如下：

![分桶示意图](assets/images/dp_overlap3.svg)

可以把它想象成寄快递前先把物品装箱：寄几个大箱子比寄许多小包裹更高效。对每个桶只执行一次全归约操作，可以显著减少通信开销、加快通信操作。

下面是带分桶的代码实现：

<details class="picotron-embed" markdown="1"><summary>👉 Picotron 中的分桶 DP 实现（点击展开）</summary>
[picotron/data_parallel/data_parallel.py · L62–L171](https://github.com/huggingface/picotron/blob/0035cce0e04afd6192763b11efe50010d8ad0f71/picotron/data_parallel/data_parallel.py#L62-L171)

```python
class DataParallelBucket(nn.Module):
    """
    Data Parallelism with gradient grouped into buckets to reduce the communication overhead.
    """
    def __init__(self, module, bucket_cap_mb=25, grad_type = torch.float32):
        """
        Initialize the DataParallelBucket module.
        
        Args:
            module (nn.Module): The model to be parallelized.
            process_group: The process group for gradient synchronization, which can be either 
                           a data parallel group or a context parallel group.
            bucket_cap_mb (int, optional): The maximum size of each gradient synchronization bucket in megabytes. 
                                           Defaults to 25 MB.
            grad_type (torch.dtype, optional): The data type of gradients, defaulting to float32.
        """
        super().__init__()
        self.module = module
        self.require_backward_grad_sync = True # whether to synchronize gradients during backward pass. Set to False when using gradient accumulation
        grad_size = 2 if grad_type == torch.bfloat16 else 4 # float32 gradient: 4 bytes
        bucket_size = bucket_cap_mb * 1024 * 1024 // grad_size # number of gradients in one bucket
        self.bucket_manager = BucketManager(module.parameters(), pgm.process_group_manager.cp_dp_group, bucket_size, grad_type)
        self.register_backward_hook()
        self._post_backward_callback_set = False # whether the callback for wait gradient synchronization is set
        
    def forward(self, *inputs, **kwargs):
        return self.module(*inputs, **kwargs)

    def backward(self, input_tensor, output_tensor, output_tensor_grad):
        return self.module.backward(input_tensor, output_tensor, output_tensor_grad)
    
    def register_backward_hook(self):
        """
        Registers a backward hook to manually accumulate and synchronize gradients.
        
        This hook serves two main purposes:
        1. PyTorch does not natively support gradient accumulation with mixed precision.
        2. After gradient accumulation, it flags parameters as ready for synchronization.
        
        The gradient accumulation functions are stored to prevent them from going out of scope.
        
        References:
        - https://github.com/NVIDIA/Megatron-LM/issues/690
        - https://pytorch.org/docs/stable/generated/torch.autograd.graph.Node.register_hook.html
        - https://arxiv.org/abs/2006.15704 (page 5)
        """
        self.grad_accs = []
        for param in self.module.parameters():
            if param.requires_grad:
                # Expand so we get access to grad_fn.
                param_tmp = param.expand_as(param)
                # Get the gradient accumulator function.
                grad_acc_fn = param_tmp.grad_fn.next_functions[0][0]
                grad_acc_fn.register_hook(self._make_param_hook(param, self.bucket_manager))
                self.grad_accs.append(grad_acc_fn)
                
    def _make_param_hook(self, param: torch.nn.Parameter,bucket_manager: BucketManager):
        """
        Creates the a hook for each parameter to handle gradient accumulation and synchronization.
        """
        def param_hook(*unused):
            """
            The hook called after the gradient is ready. It performs the following:
            1. Accumulates the gradient into the main gradient.
            2. Adds a post-backward callback to wait for gradient synchronization completion.
            3. Marks the parameter as ready for synchronization.
            """
            if param.requires_grad:
                assert param.grad is not None
                param.main_grad.add_(param.grad.data) # accumulate the gradients
                param.grad = None
                
                # skip the gradient synchronization (gradient accumulation/PP micro batches)
                if self.require_backward_grad_sync:
                    # Add a callback to wait for gradient synchronization. Ensures the callback is added only once.
                    # Callback is executed after the backward pass. It should be added per backward pass.
                    if not self._post_backward_callback_set:
                        Variable._execution_engine.queue_callback(self._post_backward)
                        self._post_backward_callback_set = True
                        
                    # mark the parameter as ready for gradient synchronization. 
                    bucket_manager.mark_param_as_ready(param) 
        return param_hook
    
    @contextlib.contextmanager
    def no_sync(self):
        """A context manager to disable gradient synchronization."""
        self.require_backward_grad_sync = False
        yield
        self.require_backward_grad_sync = True
        
    def _post_backward(self):
        """
        A post-backward callback that waits for gradient synchronization to finish, then copies 
        the synchronized gradients back to the parameters' grad attribute.
        
        This method is called after the backward pass and before the optimizer step.
        """
        self.bucket_manager.wait()
        self._post_backward_callback_set = False
        # copy to params.grad so we can use the optimizer to update the parameters
        for p in self.module.parameters():
            if p.requires_grad:
                p.grad = p.main_grad.to(p.dtype) # In PyTorch, you cannot assign a gradient with one data type to a tensor of another data type.

    def reset(self):
        """
        Reset the bucket manager and zero out gradients in the model
        """
        self.bucket_manager.reset() 
```
</details>

#### **第三项优化：**与梯度累积的配合

最后，正如我们之前看到的，梯度累积（gradient accumulation）的工作方式是：先执行多次前向和反向传播，然后再用 `optimizer.step()` 更新参数。把梯度累积和数据并行结合起来时，我们要小心选择梯度同步的时机。

在朴素版本中，累积期间每次反向传播之后都会自动触发一次全归约操作，这并不理想：只在最后一步之后做一次归约就能达到同样的效果，还能减少开销。

在 PyTorch 中，通常的解决办法是在那些不需要归约的反向传播上加一个 [`model.no_sync()`](https://github.com/pytorch/pytorch/blob/5ea67778619c31b13644914deef709199052ee55/torch/nn/parallel/distributed.py#L1408-L1435) 装饰器，用来禁用梯度同步。

📝 注意

执行通信操作时，张量在显存中必须是连续的，以避免多余的显存拷贝。为了把这件事做到最优，我们常常会专门为通信预分配一段连续缓冲区，大小与激活值或模型参数相当。这虽然加快了通信，但也在一定程度上推高了训练期间的峰值显存占用。

现在我们来看看这对 global batch size 意味着什么。

### 重新审视 global batch size

我们可以把新加入的数据并行和梯度累积参数补进 batch size 公式：

bs = gbs = mbs \times grad\_acc \times dp

这里 $grad\_acc$ 是梯度累积的步数，$dp$ 是用于数据并行的并行实例数量。

给定一个目标 global batch size，我们就可以用数据并行进程数来换取梯度累积步数，从而加速训练。

实践中，人们倾向于尽可能把数据并行度（DP）拉满，而不是依赖梯度累积，因为数据并行天生就是并行的，而梯度累积本质上是串行的。当单靠扩展数据并行还不够、GPU 却已经用完时，再在数据并行之上叠加梯度累积，以达到目标 global batch size。

关于数据并行，进一步阅读的好资料是
<https://siboehm.com/articles/22/data-parallel-training>。

能够把训练分布到不同的样本上，给了我们第一个并行化维度，因此这就是 1D 并行（后面我们还会逐步介绍另外 4 个维度）。

### 我们迄今的旅程

让我们快速总结一下如何搭建第一个 1D 并行训练，给出一份最优数据并行配置的草案配方：

  1. 我们首先应确定以 token 计的最佳（全局）batch size（`GBST`），可以通过查阅文献，或运行衡量模型收敛性的实验来确定。
  2. 然后选定训练的序列长度，同样是查阅文献或做实验。一般来说，2-8k token 对如今的评测基准来说都能稳定适用（这里不展开训练配方，但各团队通常会在训练末期加长序列，在数据中混入一些更长上下文的样本，以适配如今更长的上下文长度）。
  3. 现在我们知道了 batch size（gbs）。可以通过不断增大单块 GPU 上的本地 batch size 直到显存耗尽，来找到最大的本地 batch size（mbs）。
  4. 最后，确定目标 DP 可用的 GPU 数量。GBS 与 DP 的比值就给出了达到期望 GBS 还需要的梯度累积步数。

例如，DeepSeek 和 Llama 模型在主预训练阶段都使用 4k token 的序列长度进行训练。

2-8k 之所以适合预训练，是因为网络上更长的文档非常罕见。详细分析见 [Harm 的博客文章](https://www.harmdevries.com/post/context-length/)。

如果梯度累积比值小于一，也就是说 GPU 太多了，俗称“GPU 富豪”🤑（！），我们可以选择不用满所有 GPU、探索更大的 global batch size，或者测试更小的 MBS 能否加速训练。在最后这种情况下，我们会把吞吐量置于单块 GPU 的计算效率之上，故意使用比上限更小的 MBS 来加快训练。

来举个具体的例子：假设我们要训练一个近期的模型，GBS 为 4M token，序列长度为 4k。那么 batch size 就是 1024 个样本（我们取最接近的 2 的幂）。假设我们观察到单块 GPU 的显存只装得下 MBS=2，而我们有 128 块 GPU 可用于训练。这意味着只需 4 步梯度累积，就能达到每个训练步 1024 个样本、即 4M token 的目标。那如果突然有了 512 块 GPU 呢？我们可以保持 MBS=2，把梯度累积步数设为 1，就能达到同样的 GBS、实现完全相同的训练，而且训练更快！

📝 注意

请记住，在 512+ 块 GPU 的规模上，取决于所用的网络，通信操作会开始受制于_环延迟（ring latency）_（信号沿环传播一圈所需的时间），这意味着我们再也无法完全重叠 DP 通信了。这会降低计算效率、拖累吞吐量。此时我们就应该开始探索其他可并行化的维度了。

虽然数据并行能很好地把全归约梯度同步与反向计算重叠以节省时间，但这一收益在大规模下开始失效。为什么？因为随着我们加入越来越多的 GPU（成百上千块），它们之间的协调开销显著增长，网络需求也变得过大，得不偿失。结果就是，每往系统里多加一块 GPU，我们的配置就变得越来越低效。

让我们通过一些基准测试来看看实际发生的情况：

> 📊 交互图表（dp_scaling）：请打开同目录的 `ultrascale-playbook-zh.html` 查看与操作。

可以看到，超过某个界限后，我们的吞吐量开始明显下降，而每块 GPU 的显存占用保持不变，不受增加更多 DP rank 的影响。

**数据并行是我们把训练扩展到更多 GPU 的第一种（简单的）策略。这项技术的工作方式类似梯度累积，但把 micro-batch 上的前向和反向传播并行化了，从而提升吞吐量！**

不过，敏锐的读者可能已经注意到，这一切的前提是：我们的 GPU 显存至少装得下一个输入样本的前向传播（mbs _=1)_。而这并不总是成立！可以看到，更大的模型即便开启了激活重计算，也塞不进单块 GPU：

小贴士：把参数量乘以 2，就能快速估算模型参数所需的最小显存，例如 70B → 140GB（=133GiB）。

> 📊 交互图表（dp_ourjourney_memoryusage）：请打开同目录的 `ultrascale-playbook-zh.html` 查看与操作。

我们也已经看到，数据并行在超过一定扩展规模后，会出现制约扩展的通信开销。对于这些更大的模型或更大的 batch size，我们还有别的选择吗？幸运的是，确实有一些解决方案。它们要么把部分张量搬到 CPU 上，要么把权重/梯度/优化器状态张量拆分到多块 GPU 设备上！让我们开始深入了解它们。

拆分主要有两条路线：并行化（张量并行、上下文并行或流水线并行）和分片（sharding，DeepSpeed ZeRO 或 PyTorch FSDP）。这两条路线在某种程度上是正交的，实际上还可以组合使用！

分片范式与 DP 关系密切，所以我们先来看它，研究一下 ZeRO 方法！

### ZeRO（零冗余优化器，**Ze**ro **R**edundancy **O**ptimizer）

在本节中，我们将介绍 DeepSpeed ZeRO（**Ze**ro **R**edundancy **O**ptimizer，零冗余优化器），这是一项旨在减少 LLM 训练中显存（GPU memory）冗余的显存优化技术。

虽然数据并行（DP）是扩展训练规模的高效方式，但朴素地在每个 DP rank 上复制优化器状态（optimizer states）、梯度（gradients）和参数（parameters）会带来显著的显存冗余。ZeRO 通过在数据并行维度上划分优化器状态、梯度和参数来消除显存冗余，同时仍然允许使用完整的参数集合进行计算。这有时需要在 DP rank 之间进行更多通信，而正如我们接下来会看到的，这些通信未必能被完全重叠（overlap）掉！

本篇博客将聚焦于 ZeRO-1 到 ZeRO-3，这应该能让你全面了解它如何帮助减少显存，同时展示需要考虑的各种权衡。你可以在 [DeepSpeed 文档](https://www.deepspeed.ai/tutorials/zero/)中找到更多 ZeRO 变体。

这一方法被组织为 ZeRO 的三个可选优化阶段：

  * ZeRO-1：划分优化器状态
  * ZeRO-2：划分优化器状态 + 梯度
  * ZeRO-3（也称为 FSDP，即 "Fully-Sharded Data Parallelism"，完全分片数据并行）：划分优化器状态 + 梯度 + 参数

我们说的划分，指的是沿 DP 轴划分，因为 ZeRO 是数据并行的一部分。稍后我们会看到还可以沿其他轴进行划分。

你可能注意到，可分片的对象列表里少了激活值（activations）。由于模型的每个 DP 副本接收的是不同的 micro-batch，每个 DP rank 上的激活值也各不相同，所以它们并没有被重复存储，因此也就无法被分片！

让我们仔细看看每个 ZeRO 阶段的划分到底能省下多少显存！

#### 重温显存占用

你大概还记得上一节中标准训练期间优化器状态、梯度和参数的显存占用。我们把模型的参数量记作 \Psi（之前用的是 N，但这里我们采用 ZeRO 原始论文的记号）。在使用 Adam 优化器的混合精度训练（更多细节见后面的章节）中，我们需要存储的每一项的显存占用为：

  * 模型参数（半精度，即 bf16/fp16）：2\Psi
  * 模型梯度（半精度，即 bf16/fp16）：2\Psi
  * fp32 的模型参数和优化器状态：4\Psi + (4\Psi + 4\Psi)
  * fp32 的模型梯度：4\Psi（可选，只有当我们想用 fp32 累积梯度时才计入）

如果我们不用 fp32 累积梯度，总显存消耗就是 2\Psi + 2\Psi + 12\Psi；如果要累积，则是 2\Psi + 6\Psi + 12\Psi。为简单起见，我们先聚焦于不做 fp32 梯度累积（gradient accumulation）的情况，不过你只需把额外的字节数加到梯度项上即可，该项会受 ZeRO-2 和 ZeRO-3 的影响。

ZeRO 的想法是把这些对象分片到各个 DP rank 上，每个节点只存储其中的一片，在需要时再重建它们，从而把显存占用除以数据并行度 N_d：

![ZeRO 各阶段显存占用](assets/images/zero_memory.svg)

这里 \Psi 表示参数数量，k 表示优化器状态的显存倍数（正如我们刚看到的，Adam 的 k=12），N_d 表示 DP 并行度。

让我们通过探究每个 ZeRO 阶段的工作原理，来解释这张图及其中的数值。我们从 ZeRO-1 开始。

#### ZeRO-1：划分优化器状态

在朴素 DP 中，所有 rank 在反向传播后收集到相同的梯度，并同时执行完全相同的优化器步骤。这看起来是大量重复的工作。我们能否既避免这种重复，又同时减少显存占用呢？

在 ZeRO-1 中，优化器状态被划分为 N_d 个相等的部分，其中 N_d 是 DP 并行度。这意味着分布在每个 DP rank 上的每个模型副本只需维护 \frac{1}{N_d} 的优化器状态。在优化步骤中，只有 \frac{1}{N_d} 的 float32 权重会被更新。

然而在前向传播时，每个副本都需要全部参数，因此我们需要在优化器步骤之后额外增加一次 **_全收集（all-gather）_**（这是我们遇到的第二种集合通信原语！），让每个模型副本都拿到完整的更新后权重。

这就解释了我们在上图中看到的显存公式 2\Psi + 2\Psi + \frac{k\Psi}{N_d}！下面是单个训练步骤的操作序列总结：

  * 前向传播：每个副本使用相同的、完整的 bf16 参数集合，但各副本处理不同的 micro-batch
  * 反向传播：每个副本得到相同的、完整的梯度集合，但各副本处理不同的 micro-batch
  * 对梯度执行一次归约散射（reduce-scatter）（我们将在下图中解释 reduce-scatter 原语）
  * 每个副本在其本地优化器状态上执行优化器步骤（只有 \frac{1}{N_d} 的优化器状态），得到更新后的 \frac{1}{N_d} 的 fp32 参数，随后可以将其转换为完整 bf16 参数集合中的 \frac{1}{N_d}。
  * 对 bf16 参数执行一次全收集，把缺失的分片发回给每个副本。这是 ZeRO 中的新操作，朴素 DP 中并不使用。

注意：归约散射比全归约（all-reduce）快 2 倍！_耶，第三种通信原语！_

你可能想知道这个"归约散射"操作到底是什么、整个过程看起来是怎样的，那就让我们用下面的图把它画得更直观些。我们会走一遍前向/反向传播周期的所有步骤：

![ZeRO-1 前向/反向传播流程动画](assets/images/dp_zero1.gif)

就实际通信而言，与朴素 DP 相比，ZeRO-1 把我们的"全归约"梯度通信改成了"归约散射"操作，并在优化器步骤之后增加了一次对全部参数的全收集操作。它看起来是这样的：

![ZeRO-1 通信与重叠示意图](assets/images/dp_zero1_overlap.svg)

如果你一直跟着读到这里，你应该还记得在朴素 DP 中，我们可以把全归约梯度通信与反向传播计算重叠起来。在 ZeRO-1 中，我们也可以研究如何高效地重叠新增的 bf16 参数全收集。对此主要有两种策略：

  * 在优化器步骤期间：我们可以在优化器更新完一部分参数后立即发起全收集。这样通信就有可能与其他参数的更新重叠。
  * 在前向传播期间：我们可以把每一层参数的全收集与前向传播重叠起来。

📝 注意

遗憾的是，这些技术实现起来并不简单，需要精巧地使用钩子（hooks）/分桶（bucketing）。实践中我们可以直接使用 PyTorch 原生的 ZeRO-3/FSDP 实现，并把 FSDPUnit 设置为整个模型，更多细节稍后介绍。

在 ZeRO-1 中，优化器状态已经被划分，这意味着每个副本只更新 \frac{1}{N_d} 的优化器状态。细心的读者一定已经注意到：既然优化步骤只需要梯度的一个子集，那么一开始根本没有必要让所有 DP rank 都持有全部梯度。有请 ZeRO-2 登场！

#### ZeRO-2：加入**梯度划分**

既然每个副本只需要持有与其优化器状态分片相对应的那部分梯度分片，那么像优化器状态一样把梯度也分片就是顺理成章的了。在反向传播期间，我们不再对梯度执行全归约，而只执行一次**_归约散射_**操作！这样我们只在显存中保留所需的 \frac{1}{N_d} 的梯度，从而比 ZeRO-1 省下更多显存。

如果采用 FP32 梯度累积，我们只需保留 \frac{1}{N_d} 的 `fp32_grads`，用来累积来自归约散射的 bf16 梯度。而在优化器步骤中，我们使用的就是这 \frac{1}{N_d} 的 `fp32_grads`。

![ZeRO-2 前向/反向传播流程动画](assets/images/dp_zero2.gif)

现在很容易看出，对梯度分片后显存占用变为 2\Psi + \frac{2\Psi+k\Psi}{N_d}，并且随着 N_d 增大，相比基线我们最多可以节省 8 倍显存。在通信方面，流程与 ZeRO-1 相同，唯一的区别是我们边通信边即时释放显存。总的来说，ZeRO-2 在通信量上也与朴素 DP 训练等价。

在通信方面 ZeRO-2 与 ZeRO-1 类似：两者都需要对梯度做一次归约散射，以及对全部参数做一次全收集。

![ZeRO-2 通信与重叠示意图](assets/images/dp_zero2_overlap.svg)

注意：你可能已经发现，使用 ZeRO-2 相比 ZeRO-1 并没有真正的额外开销，事实上 ZeRO-2 通常是最佳选择。

现在我们把梯度也分片了，这就到头了吗，还能继续这么玩下去吗？嗯，差不多还能。ZeRO-3 来了！

#### ZeRO-3：加入**参数划分**

在第 3 阶段，我们把上面在 DP 副本间分片优化器状态和梯度的做法，进一步扩展到分片模型的参数。

📝 注意

这个阶段在 PyTorch 原生实现中也被称为 FSDP（Fully Sharded Data Parallelism，完全分片数据并行）。本篇博客中我们统一称之为 ZeRO-3，但你在任何看到它的地方都可以把它理解为 FSDP。

那么，如果模型的所有部分都是分布式存放的，实践中我们该怎么做前向或反向传播呢？很简单：在需要它们的时候按需收集。前向传播的过程如下图所示：

![ZeRO-3 前向传播示意图](assets/images/dp_zero3_fwd.svg)

于是，当我们执行前向传播、依次经过各层时，我们按需取回必要的参数，并在不再需要它们时立即将其从显存中清除。反向传播的工作方式相同，只是流程方向相反，并且我们会产出梯度分片：

![ZeRO-3 反向传播示意图](assets/images/dp_zero3_bwd.svg)

另一个问题是，我们需要在整个前向和反向步骤中持续进行这些全收集，相比 ZeRO-2，这相当于在**一个训练步骤**中多出 2\cdot \text{num_layers} -1 次全收集，每次都会带来一点小小的**基础延迟**开销，如下图所示：

![ZeRO-3 通信与重叠示意图](assets/images/dp_zero3_overlap.svg)

在前向传播中，我们在需要参数时对它们执行全收集操作，因此要付出 \Psi 的通信税。由于我们在前向传播中用完参数后就立即丢弃它们，反向传播时还需要再来一次全收集，又产生 \Psi 的通信税。最后，我们还需要和 ZeRO-2 一样的对梯度的**_归约散射_**，这同样花费 \Psi 的通信量，于是总通信成本达到 3\Psi，而 ZeRO-2 是 2\Psi。

这听起来通信开销好像很大，但其实还好，因为我们可以把下一层参数的通信与当前层的前向传播重叠起来，这就是所谓的**预取（prefetching）**。有了预取，在前向传播中，我们会在对 _Layer n_ 做前向计算的同时，"全收集" *Layer n+1* 的权重；类似地，在反向传播中，我们会在对 _Layer n_ 做反向计算的同时，"全收集" _Layer n-1_ 的权重。当然，这种重叠只有在 DP 规模不太大时才成立。（经验法则是 DP 不应超过 512。）

在显存方面，可以看到我们的公式现在达到了最终形态 \frac{2\Psi +2\Psi+k\Psi}{N_d}，这意味着只要能增加 DP rank 数量，我们就能把显存占用无限压低——至少对模型相关的参数而言是如此。注意它对中间激活值并没有帮助，对于激活值，我们可以使用前面章节介绍过的激活值检查点（activation checkpointing）和梯度累积。

**让我们总结一下到目前为止的 DP 与 ZeRO 之旅：我们已经看到，通过 DP 可以显著提高训练的吞吐量（throughput），只需增加更多模型副本就能扩展训练规模。而借助 ZeRO，通过在 DP 维度上分片参数、梯度和优化器状态，我们甚至可以训练通常放不进单块 GPU 的模型，代价只是很小的通信开销。**

如果你想进一步了解 FSDP1、FSDP2 以及它们周边的一些实现复杂性，值得花点时间读一读[这篇很棒的博客](https://christianjmills.com/posts/mastering-llms-course-notes/conference-talk-012/)。

不过，这里存在一个限制：DP 只有在模型的单层能放进单块 GPU 时才有效，而且 ZeRO 只能划分参数、梯度和优化器状态，却无法划分激活值显存！回想我们关于激活值显存的讨论：这部分显存随序列长度和 batch size 增长。当然我们可以直接限制这两者，但实践中我们不希望被硬件束缚，只能用很短的序列长度来训练。

> 📊 交互图表（zero3_memoryusage）：请打开同目录的 `ultrascale-playbook-zh.html` 查看与操作。

为了克服这个问题，是时候探索一个新的、正交的并行维度了——张量并行（TP）。与依赖大量参数通信的 ZeRO-3 不同，TP 提出把参数、梯度、优化器状态**以及**激活值都分片到各个设备上，而且不需要在 GPU 之间通信任何模型参数。

什么？这怎么可能？！让我们一起来探索这个看似魔法般的方法吧！🙂

## 张量并行（Tensor Parallelism）

<div class="audio-container">
<audio controls preload="none"><source src="https://huggingface.co/spaces/nanotron/ultrascale-playbook/resolve/main/assets/audio/Tensor%2C%20Sequence%2C%20and%20Context%20Parallelism%20for%20Distributed%20Training.wav" type="audio/wav"></audio>
<div class="figure-legend"><p>为了给您的阅读体验增添一点播客的感觉，欢迎在阅读的同时收听 NotebookLM 主持人们讨论本书以下章节的内容。</p><p class="audio-src"><a href="https://huggingface.co/spaces/nanotron/ultrascale-playbook/resolve/main/assets/audio/Tensor%2C%20Sequence%2C%20and%20Context%20Parallelism%20for%20Distributed%20Training.wav">音频源（需联网播放）</a></p></div>
</div>

我们已经用 ZeRO 对模型的参数、梯度和优化器状态做了分片，但一旦激活值（activations）占用的显存超出我们的显存预算，就撞上了天花板。有请张量并行（Tensor Parallelism，TP）登场——这种方法不仅对权重、梯度和优化器状态分片，还对激活值分片，而且在计算之前无需把它们全部收集起来。听起来像做梦一样美好！我们先来看看张量并行是如何处理简单的矩阵乘法的。

张量并行利用了矩阵乘法 A \times B 的数学性质。要理解它的工作原理，我们来看两个让这种并行化成为可能的基本等式：

\begin{aligned} &\text{1.} \quad A\cdot B = A \cdot \begin{bmatrix} B_1 & B_2 &
\cdots \end{bmatrix} = \begin{bmatrix} AB_1 & AB_2 & \cdots \end{bmatrix} \\\
&\text{2.} \quad A\cdot B =\begin{bmatrix} A_1 & A_2 & \cdots \end{bmatrix}
\begin{bmatrix} B_1 \\\ B_2 \\\ \vdots \end{bmatrix} = \sum_{i=1}^n A_i B_i
\end{aligned}

这意味着我们可以通过两种方式计算矩阵乘积：1）分别与 B 的每一列相乘，或者 2）分别与每一行相乘再把结果组合起来。在神经网络中，矩阵乘法更常见的表示形式是 X \times W，其中：

  * X 表示输入或激活值
  * W 表示 `nn.Linear` 的权重

在实践中，这个运算的一个小例子长这样：

![TP 示意图](assets/images/tp_diagram.svg)

来看看我们如何把这个运算并行化！在张量并行中，张量会沿某个特定维度被切分成 N 份分片，分布到 N 块 GPU 上。矩阵既可以按列切分，也可以按行切分，由此产生行并行和列并行。接下来我们会看到，选择按行还是按列分片，会需要不同的通信原语。

第一个选项是按列分片（也叫**_列并行线性层（column-linear）_**）：我们把完整的输入矩阵复制到每个工作节点上，这需要一个叫**_广播（broadcast）_**的操作，然后把权重矩阵按列切分。输入随后与各份局部权重矩阵相乘，最后通过一个**_全收集（all-gather）_**操作把结果组合起来。

![image.png](assets/images/tp_diagram2.png)

下面是按列张量并行的代码实现：

<details class="picotron-embed" markdown="1"><summary>👉 Picotron 中的列并行 TP 实现（点击展开）</summary>
[picotron/tensor_parallel/tensor_parallel.py · L54–L123](https://github.com/huggingface/picotron/blob/1004ae37b87887cde597c9060fb067faa060bafe/picotron/tensor_parallel/tensor_parallel.py#L54-L123)

```python
class ColumnParallelLinear(torch.nn.Module):
    """Column Parallel Linear layer
    Y = XW + b, where weight matrix W is parallelized along its second dimension. W = [W_1, ..., W_p]
    This module returns the results of Y_i = XW_i + b_i in the forward method, Y_i is parallelized in the second dimension.
    Arguments:
        in_features: first dimension of weight matrix W.
        out_features: second dimension of weight matrix W.
        bias: If true, add bias
        init_method: method to initialize weights
        gather_output: If true, gather the output from all the partitions. This is used for the last linear layer
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = False,
        gather_output: bool = False,
        async_all_reduce: bool = False,
    ) -> None:
        super(ColumnParallelLinear, self).__init__()

        self.tp_world_size = pgm.process_group_manager.tp_world_size
        self.tp_rank = pgm.process_group_manager.tp_rank 

        self.in_features = in_features
        self.out_features = out_features
        assert out_features % self.tp_world_size == 0, "Hidden dimension must be divisible by the tensor parallel world size"
        self.output_size_per_partition = out_features // self.tp_world_size
        self.gather_output = gather_output
        self.async_all_reduce = async_all_reduce
        # Allocate space for the weight and bias
        # Note: torch.nn.functional.linear performs XW^T + b so we exchange the order of dimensions
        self.weight = nn.Parameter(torch.Tensor(self.output_size_per_partition, self.in_features)) # W_i
        if bias:
            self.bias = nn.Parameter(torch.Tensor(self.output_size_per_partition))
            with torch.no_grad():
                self.bias.zero_()
        else:
            self.register_parameter("bias", None)

        self.reset_parameters()

    def reset_parameters(self):
        # Initialize weight tensor with the default initialization method used for nn.Linear in PyTorch
        master_weight = torch.empty(
            self.out_features, 
            self.in_features, 
            dtype=self.weight.dtype,
            device=self.weight.device,
            requires_grad=False
        )
        
        # Calculate bound based on master weight's input dimension
        k = 1 / master_weight.size(1)
        bound = math.sqrt(k)
        torch.nn.init.uniform_(master_weight, -bound, bound)
        
        # Split the model into size of self.output_size_per_partition
        weight_list = torch.split(master_weight, self.output_size_per_partition, dim=0)
        self.weight.data = weight_list[self.tp_rank].contiguous()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:  
        if self.async_all_reduce:
            output = linear_with_async_all_reduce(x, self.weight, self.bias) 
        else:
            output = linear_with_all_reduce(x, self.weight, self.bias) 
        if self.gather_output:
            output = GatherFromModelParallelRegion.apply(output)
        return output
```
</details>

第二个选项叫按行分片（也叫**_行并行线性层（row-linear）_**）：细心的读者可能已经猜到了，行并行线性层意味着我们把权重矩阵切成若干行块。不过，这同时也要求我们切分输入，因此需要的是**_散射（scatter）_**操作，而不是列并行分片中使用的广播。每个工作节点上的结果形状已经是正确的，但需要求和才能得到最终结果，所以这种场景下需要一个全归约（all-reduce）操作。

这里我们见到了第四个分布式原语：**_散射（scatter）_**！

![image.png](assets/images/tp_diagram3.png)

下面是按行张量并行的实现：

<details class="picotron-embed" markdown="1"><summary>👉 Picotron 中的行并行 TP 实现（点击展开）</summary>
[picotron/tensor_parallel/tensor_parallel.py · L125–L189](https://github.com/huggingface/picotron/blob/1004ae37b87887cde597c9060fb067faa060bafe/picotron/tensor_parallel/tensor_parallel.py#L125-L189)

```python
class RowParallelLinear(nn.Module):
    """Linear layer with row parallelism.
    Y = XW + b. W is parallelized along its first dimension and X along its second dimension as:
               -   -
              | W_1 |
              | .   |
          W = | .   |        X = [X_1, ..., X_p]
              | .   |
              | W_p |
               -   -
    We assume that X is already parallelized. This is the case after ColumnParallelLinear.
    This module returns the results of Y = sum(X_i * W_i + b_i) in the forward method.
    Arguments:
        in_features: first dimension of matrix W.
        out_features: second dimension of matrix W.
        bias: If true, add bias
        init_method: method to initialize weights.
    """
    def __init__(self, in_features: int, out_features: int, bias: bool):
        super(RowParallelLinear, self).__init__()

        self.tp_world_size = pgm.process_group_manager.tp_world_size
        self.tp_rank = pgm.process_group_manager.tp_rank 

        self.in_features = in_features
        self.out_features = out_features
        assert in_features % self.tp_world_size == 0, "Hidden dimension must be divisible by the tensor parallel world size"
        self.input_size_per_partition = in_features // self.tp_world_size

        self.weight = nn.Parameter(torch.Tensor(self.out_features, self.input_size_per_partition))
        if bias:
            self.bias = nn.Parameter(torch.Tensor(self.out_features))
            # Always initialize bias to zero.
            with torch.no_grad():
                self.bias.zero_()
        else:
            self.register_parameter("bias", None)

        self.reset_parameters()

    def reset_parameters(self):
        # Initialize weight tensor with same dtype and device as self.weight
        master_weight = torch.empty(
            self.out_features, 
            self.in_features, 
            dtype=self.weight.dtype,
            device=self.weight.device,
            requires_grad=False
        )
        
        # Calculate bound based on master weight's input dimension
        k = 1 / master_weight.size(1)
        bound = math.sqrt(k)    
        torch.nn.init.uniform_(master_weight, -bound, bound)
        
        # Split the model into size of self.input_size_per_partition
        weight_list = torch.split(master_weight, self.input_size_per_partition, dim=1)
        self.weight.data = weight_list[self.tp_rank].contiguous()

    def forward(self, x):
        # X_i * W_i^T + b
        output_parallel = F.linear(x, self.weight)
        # All-reduce across all the partitions.
        output = ReduceFromModelParallelRegion.apply(output_parallel)
        return output if self.bias is None else output + self.bias
```
</details>

现在我们有了 TP 的基本积木，来看看如何在一个 Transformer 层内部把它们高效地组合起来！

### Transformer 块中的张量并行（Tensor Parallelism in a Transformer Block）

为了确定一个可遵循的策略，让我们从玩具示例转向真实的模型构建块。一个 Transformer 模型由两大构建块组成：前馈层（MLP）和多头注意力（Multi-Head Attention，MHA）。我们可以对这两者都应用张量并行。

前馈部分可以通过「列并行线性层」接「行并行线性层」的方式来并行化，这相当于在前向传播中用一次广播复制输入，再加一次全归约。注意，在实际训练中广播并不是必需的，因为我们可以确保输入已经在各个 TP rank 之间同步好了。这种安排比先「行并行线性层」再「列并行线性层」更高效，因为我们可以省掉两个切分运算之间的那次中间全归约。

![image.png](assets/images/tp_diagram4.png)

既然我们已经为 Transformer 的前馈部分找到了高效的方案，再来看看多头注意力块（MHA）。

我们通常可以采用类似的做法：Q、K、V 矩阵按列并行的方式切分，输出投影则沿行维度切分。对于多头注意力，列并行的做法有一个非常自然的解释：每个工作节点计算一个或一部分注意力头（attention heads）的注意力。同样的做法也适用于[**_多查询注意力_**（MQA）](https://arxiv.org/abs/1911.02150)或[**_分组查询注意力_**（GQA）](https://arxiv.org/abs/2305.13245)，其中键和值在多个查询之间共享。

不过值得注意的是，张量并行度不应超过注意力头的数量，因为我们是沿 $num\_attention\_heads$ 维度对 QKV 投影做分片的。使用分组查询注意力（GQA）时，有 $num\_attention\_heads$ 个查询头，但只有 $num\_kv\_heads$ 个 Key/Value 头（$num\_attention\_heads \geq num\_kv\_heads$）。这种情况下我们仍可设 $TP = num\_attention\_heads$，但需要确保 K/V 头在各 GPU 之间保持正确同步。例如 Llama-3 8B 有 32 个查询头但只有 8 个 Key/Value 头，因此 TP 度理论上最高可达 32，只是需要精心实现，以维持各张量并行 worker 之间的 K/V 头同步。

![image.png](assets/images/tp_full_diagram.png)

最后要注意，张量并行仍然不是训练的银弹。我们在模型的计算路径中直接加入了若干分布式通信原语，因此它们很难像 ZeRO 那样被计算完全隐藏/重叠（overlap）。最终的性能将是计算与显存收益和额外通信开销之间权衡的结果。我们来直观感受一下：

![张量并行中的前向传播](assets/images/tp_overlap.svg)

通过分块矩阵乘法配合异步通信/计算，可以部分隐藏这些通信。

观察张量并行 MLP 中运算的时间线（注意力同理），我们能更好地理解其中的权衡。在每个解码器层的前向传播中，我们会遇到一个由 AllReduce 操作带来的同步点，它无法与计算重叠。这段_暴露的通信_开销是必需的：在应用最终的 LayerNorm 之前，必须先把各张量并行 rank 上的部分结果合并起来。

例如，Megatron-LM/Nanotron 实现了全收集与 FC1 计算的部分重叠：矩阵乘法结果的一部分开始发送到其他 GPU 时，另一部分还在计算中。

张量并行确实有助于减少矩阵乘法的激活值显存，因为中间激活值被分片到了各块 GPU 上。然而，对于 LayerNorm 这样的操作，我们仍然需要收集完整的激活值，这意味着我们没能拿到全部本可获得的显存收益。此外，TP 引入了可观的通信需求，而这些需求高度依赖网络基础设施。这个特定的 AllReduce 无法完全隐藏在计算背后，意味着它会直接叠加到前向传播的关键路径上。

这一领域仍是活跃的研究方向，近期的工作如 Domino 正在探索最大化这种重叠的新技术。

让我们更仔细地看看随着 TP 并行度扩大时的权衡：

> 📊 交互图表（tp_scaling）：请打开同目录的 `ultrascale-playbook-zh.html` 查看与操作。

提高 TP 并行度会降低单 GPU 的吞吐量（左图），但它使处理更大的 batch size 成为可能（右图），这展示了分布式训练中计算效率与可用显存之间的权衡。

在实践中，正如上面左图所示，当我们把规模扩展到超过 8 块 GPU 时，张量并行的通信开销会变得格外明显。单节点内的张量并行可以利用高速的 NVLink 互连，而跨节点则要走更慢的网络连接。我们观察到从 TP=8 到 TP=16 时性能显著下降，从 TP=16 到 TP=32 时下降得更陡。在更高的并行度下，通信开销高到很快就会主导计算时间。

话虽如此，张量并行通过把模型参数、梯度、优化器状态以及（某种程度上的）激活值分布到各块 GPU 上，为显存占用带来了重要收益。让我们在一个 70B 参数的模型上看看这个效果：

> 📊 交互图表（tp_memoryusage）：请打开同目录的 `ultrascale-playbook-zh.html` 查看与操作。

提高张量并行度会减少每块 GPU 上模型参数、梯度和优化器状态所需的显存，直到我们能把一个大模型装进单个 8 GPU 节点。

有没有办法从这项技术中榨取更多收益？我们已经看到，层归一化和 Dropout 仍然需要在每块 GPU 上收集完整的激活值，这部分抵消了显存节省。我们可以做得更好——想办法把这些剩余的运算也并行化。

📝 注

关于张量并行训练中的层归一化，有一个有趣的细节——由于每个 TP rank 在全收集之后看到的是相同的激活值，层归一化的权重实际上不需要在反向传播后用全归约来同步梯度。它们在各 rank 之间天然保持同步。不过，对于 Dropout 操作，我们必须确保在各 TP rank 之间同步随机种子，以维持确定性行为。

接下来我们探索张量并行的一个小而自然的扩展，叫做**序列并行（Sequence Parallelism）**，它做的正是这件事。

### 序列并行（Sequence Parallelism）

**序列并行（Sequence Parallelism，SP）**是指对模型中未被张量并行（TP）覆盖的部分——比如 Dropout 和 LayerNorm——的激活值和计算进行切分，但切分的是输入序列维度，而不是隐藏维度。

📝 注

「序列并行」这个术语有点被滥用了：本节中的序列并行与张量并行紧密耦合，作用于 Dropout 和层归一化操作。然而，当我们转向更长的序列时，注意力计算会成为瓶颈，这就需要 Ring-Attention 之类的技术——它们有时也被称为_序列并行_，但为了区分这两种方法，我们会把它们称为_上下文并行（Context Parallelism）_。所以每当你看到序列并行时，记住它是与张量并行配合使用的（与之相对，上下文并行可以独立使用）。

之所以需要这样做，是因为这些运算需要访问完整的隐藏维度（hidden dimension）才能正确计算。例如，LayerNorm 需要完整的隐藏维度来计算均值和方差：

\text{LayerNorm}(x) = \gamma \cdot \frac{x - \mu}{\sqrt{\sigma^2 + \epsilon}} +
\beta

其中 \mu = \text{mean}(x) 和 \sigma^2 = \text{var}(x) 是沿隐藏维度 h 计算的。

所以，尽管这些运算在计算上很便宜，它们仍然需要可观的激活值显存，因为它们需要完整的隐藏维度。SP 让我们可以改为沿序列维度切分，把这份**显存**负担分片到各块 GPU 上。

在实践中，我们会从左图变成右图：

![TP 与 SP 区域切换示意图](assets/images/tp_sp_diagram.png)

这张图展示了我们如何使用不同的集合操作（标记为 "f" 和 "g"）在张量并行区域和序列并行区域之间切换。关键的挑战在于高效地管理这些切换，同时保持较低的显存占用并保证正确性。

在前向传播中：

  * "f" 是无操作（no-op），因为激活值已经在各 rank 之间有副本
  * "f*" 是一次全归约，用于同步激活值并确保正确性

在反向传播中：

  * "f*" 是无操作，因为梯度已经在各 rank 之间有副本
  * "f" 是一次全归约，用于同步梯度

"f" 和 "f*" 这两个操作被称为**共轭（conjugate）**对，因为它们互为补充——一个在前向中是无操作时，另一个在反向中就是全归约，反之亦然。

对于序列并行（SP），我们使用标记为 "g" 和 "g*" 的不同操作。具体来说，我们在 SP 区域避免使用全归约，因为那会要求收集完整的激活值，抬高峰值显存占用，从而违背 SP 的初衷。

那这里到底发生了什么？正如某个著名的大语言模型会说的那样，让我们一步一步来：

**初始 LayerNorm（SP 区域）**

  * 输入张量 X1 _和 X2_（形状 (b,s/2,h)）进入 LayerNorm，此时已沿序列维度切分
  * 每块 GPU 在自己的序列块上独立计算 LayerNorm，得到 Y1 _和 Y2_

**第一次切换（SP → TP）**

  * "g" 操作（全收集）把 Y1 _和 Y2_ 合并回完整的序列长度
  * 恢复出 Y (b,s,h)，因为列并行线性层需要完整的隐藏维度 h

**第一个线性层（TP 区域）**

  * A1 是列并行线性层，因此它沿隐藏维度切分 Y
  * GELU 在每块 GPU 上独立应用
  * Z1* 的形状是 (b,s,h/2)

**第二个线性层（TP 区域）**

  * B1 是行并行线性层，因此它恢复隐藏维度
  * W1 的形状是 (b,s,h)

**最后一次切换（TP → SP）**

  * "g*" 操作（归约散射（reduce-scatter））：既为前面的行并行线性层做归约以保证正确性，又沿序列维度做散射
  * W1* 的形状是 (b,s/2,h)

![image.png](assets/images/tp_sp_diagram_zoomed.png)

序列并行的一个关键优势是它降低了我们需要存储的最大激活值尺寸。在只有张量并行时，我们不得不在多个位置存储形状为 (b,s,h) 的激活值。而有了序列并行，最大激活值尺寸降到了 \frac{b \cdot s \cdot
h}{tp}，因为我们总是沿序列维度或隐藏维度之一进行切分。

要记清 TP 和 TP/SP 中各部分不同的分片方式有点难——相信我们，我们自己也觉得很难对上号，所以做了这张小表，总结前向传播过程中激活值（也就是 `hidden_states`）的形状在隐藏维度 h 和序列维度 s 上如何变化：

区域 | 仅 TP | TP + SP
---|---|---
进入 TP（列并行线性层） | h：分片（`weight_out` 已分片）<br>s：完整 | h：分片（`weight_out` 已分片）<br>s：**全收集**至完整
TP 区域 | h：分片<br>s：完整 | h：分片<br>s：完整
离开 TP（行并行线性层） | h：完整（`weight_out` 完整 + **全归约**保证正确性）<br>s：完整 | h：完整（`weight_out` 完整 + **归约散射**保证正确性）<br>s：**归约散射**至分片
SP 区域 | h：完整<br>s：完整 | h：完整<br>s：分片
  
再看嵌入层：

区域 | 普通 TP | TP + SP
---|---|---
嵌入层（按词表分片的行并行线性层） | h：完整（`weight_out` 完整 + **全归约**保证正确性）<br>s：完整 | h：完整（`weight_out` 完整 + **归约散射**保证正确性）<br>s：**归约散射**至分片
  
通过使用序列并行，我们可以进一步节省激活值显存，让我们能把 batch size 和序列长度提得比仅用张量并行时更高。来看看这对我们之前的 70B 模型例子意味着什么：

> 📊 交互图表（tp_sp_memoryusage）：请打开同目录的 `ultrascale-playbook-zh.html` 查看与操作。

可以看到，我们再次大幅降低了每块 GPU 的最大显存占用，使得在 TP/SP=16 时能装下 16k token 的序列长度，相比普通 TP 是一个进步！（正如上一节所见，TP=16 仍然有点大，但我们会在下一节看到如何改进这一点。）

你可能会问自己一个问题：使用 TP+SP 会比普通 TP 带来更多通信吗？嗯，既是也不是。在普通 TP 的前向传播中，每个 Transformer 块有两次全归约；而在 SP 中，每个 Transformer 块有两次全收集和两次归约散射。所以 SP 的通信操作次数是 TP 的两倍。但由于一次全归约操作可以拆解为一次全收集 + 一次归约散射（参见附录中的「快速聚焦 Ring AllReduce」一节），它们在通信量上其实是等价的。反向传播同理，因为我们只是使用每个操作的共轭（无操作 ↔ 全归约，全收集 ↔ 归约散射）。

如果你一直在仔细阅读，会注意到我们说的是每层 4 次通信操作（注意力 2 次，MLP 2 次）。下面是使用张量并行 + 序列并行时 MLP 的性能剖析图：

![tp_sp_overlap.svg](assets/images/tp_sp_overlap.svg)

和普通 TP 一样，TP+SP 也不容易与计算重叠，这使得吞吐量（throughput）高度依赖通信带宽（bandwidth）。同样地，就像普通 TP 一样，TP+SP 通常只在节点内部使用（把 TP 并行度控制在每节点 GPU 数量以内，例如 TP≤8）。

我们可以通过基准测试来看看，随着张量并行规模扩大，这种通信开销如何变得越来越成问题。让我们对一个序列长度为 4096 的 3B 模型，测量随 TP+SP 扩展时的吞吐量和显存利用率：

> 📊 交互图表（tp_sp_scaling）：请打开同目录的 `ultrascale-playbook-zh.html` 查看与操作。

这里同样存在计算效率（左图）与显存容量（右图）之间的权衡。更高的并行度通过减少激活值显存，使我们能处理大得多的 batch size，但也降低了单 GPU 的吞吐量——尤其是在超过每节点 GPU 数量这个阈值之后。

让我们总结一下观察结果：

  * 对两种方法，我们都注意到从 TP=8 到 TP=16 时性能下降最严重，因为这正是我们从只在单节点内通信（NVLink）转向跨节点通信（EFA）的时刻
  * 使用 TP + SP 时激活值的显存节省，帮助我们装下比仅用 TP 时大得多的 batch size

**我们已经看到，TP 通过沿隐藏维度切分注意力和前馈运算，帮助我们把激活值分片到多块 GPU 上；而 SP 通过沿序列维度切分，为剩余的运算提供了天然的补充。**

📝 注

由于 SP 区域中的 LayerNorm 作用于序列的不同部分，它们的梯度在各 TP rank 之间会不一样。为了确保权重保持同步，我们需要在反向传播中对它们的梯度做全归约，就像 DP 确保权重同步那样。不过这只是一笔很小的通信开销，因为 LayerNorm 的参数相对很少。

然而，TP 和 SP 有两个局限：1）如果我们扩大序列长度，TP 区域的激活值显存仍然会爆炸；2）如果模型大到 TP=8 都装不下，那么跨节点互连会带来严重的性能下降。

我们可以用上下文并行（CP）解决问题 1），用流水线并行（Pipeline Parallelism，PP）解决问题 2）。先来看看上下文并行！

## 上下文并行（Context Parallelism）

有了张量并行（TP）和序列并行（SP），由于模型权重和激活值（activations）都分布在多块 GPU 上，我们可以显著降低每块 GPU 的显存需求。然而，当我们在越来越长的序列上训练模型时（比如把每条序列扩展到 128k 甚至更多 token），我们仍可能超出单个节点的可用显存，因为在 TP 区域内部，我们依然要处理完整的序列长度（sequence length）。

此外，即便我们对激活值采用完全重计算（这会带来约 30% 的高昂计算开销），我们仍然需要在显存中保留层边界处的一些激活值，而它们随序列长度线性增长。让我们来看看上下文并行（CP）能如何帮到我们：

> 📊 交互图表（cp_8Bmemoryusage）：请打开同目录的 `ultrascale-playbook-zh.html` 查看与操作。

上下文并行的核心思想，是把序列并行的思路（也就是沿序列长度切分）应用到那些我们已经使用张量并行的模块上。这样我们就会沿两个维度切分这些模块，从而也削弱序列长度带来的影响。在读完前面所有内容之后，你会发现这个方法相当直观，不过……这里有个小陷阱，所以别打瞌睡！

对于上下文并行，和序列并行一样，我们会沿序列维度切分输入，但这次我们把这种切分应用到整个模型，而不是像之前张量并行 + 序列并行那样，只在模型的序列并行区域进行切分。

切分序列并不会影响 MLP 和 LayerNorm 这类大多数模块，因为其中每个 token 都是独立处理的。它也不像 TP 那样需要昂贵的通信，因为被切分的只是输入，而不是权重矩阵。和数据并行（DP）一样，在计算完梯度之后，会发起一次 all-reduce 操作，在上下文并行组内同步梯度。

不过有一个重要的例外：我们需要特别关注**注意力模块**（Attention blocks，哈哈……这个双关是故意的 :D）。在注意力模块中，每个 token 都需要访问序列中**所有**其他 token 的 key/value 对；而在因果注意力的情形下，至少要关注它之前的每一个 token。

由于上下文并行把输入沿序列维度切分到了各块 GPU 上，注意力模块就需要 GPU 之间进行充分的通信，来交换必要的 key/value 数据。

如果朴素地实现，这听起来开销非常大。有没有办法做得既高效又快速呢！谢天谢地，还真有：高效处理这种 key/value 对通信的一项核心技术叫做 _Ring Attention_。

📝 注

上下文并行与 Flash Attention（后文会有更多细节）在概念上有一些相似之处——两种技术都依赖在线 softmax（online softmax）计算来降低显存占用。Flash Attention 专注于优化单块 GPU 上的注意力计算本身，而上下文并行则通过把序列分布到多块 GPU 上来实现显存削减。

### 初识 Ring Attention

在注意力机制的这种实现中，每块 GPU 首先发起一次异步通信操作，把自己的 key/value 对发送给其他 GPU。在等待其他 GPU 数据的这段时间里，它先对已经在显存中的那部分数据计算注意力分数。理想情况下，在这次计算结束之前，就能从另一块 GPU 收到下一组 key/value 对，这样 GPU 在完成第一轮计算后就能立刻开始下一轮计算。

我们来具体演示一下。假设我们有 4 块 GPU 和一个包含 4 个 token 的输入。最初，输入序列沿序列维度被均匀切分，因此每块 GPU 只拥有一个 token 及其对应的 Q/K/V 值。假设 Q1、K1 和 V1 分别表示第一个 token 的 query、key 和 value，它们位于第 1 块 GPU 上。整个注意力计算需要 4 个时间步才能完成。在每个时间步，每块 GPU 依次执行以下三个操作：

  1. 以非阻塞方式把"当前的 keys 和 values"发送给下一台机器（最后一个时间步除外），这样我们就能在这一步完成之前开始下一步
  2. 在本地对已经持有的"当前 keys 和 values"计算注意力分数，通常需要执行 Softmax(\frac{QK^T}{\sqrt{d}}) * V。
  3. 等待接收来自上一块 GPU 的 keys 和 values，然后回到步骤 1。此时"当前的 keys 和 values"就是刚从上一块 GPU 收到的 key/value。

我们把这 3 个步骤执行四次，就完成了注意力计算。

4 块 GPU 的完整过程如下面的动画所示：

![ring-attention.gif（Ring Attention 动画）](assets/images/ring-attention.gif)

看了这个动画，你大概就明白作者们为什么把这种方法叫做 Ring Attention 了。

不过有一个大问题：Ring Attention 的朴素实现会导致 GPU 之间严重的负载不均衡（load imbalance），这源于因果注意力矩阵的形状。让我们结合带因果掩码（causal mask）的注意力分数矩阵，来看看 SoftMax 的计算：

![cp_attnmask.svg（带因果掩码的注意力分数矩阵）](assets/images/cp_attnmask.svg)

SoftMax 是按行计算的，也就是说，只要一块 GPU 收到了某一行的全部 token，这一行就可以计算了。我们看到 GPU1 可以立即计算，因为它一开始就持有 token 1-4，实际上 GPU1 根本不需要从其他任何 GPU 接收信息。然而，GPU2 需要等到第二轮才能也收到 1-4，从而凑齐 token 1-8 的全部值。另外，GPU1 的工作量看起来比其他所有 GPU 都少得多。

来看看我们能不能把计算量分配得更均衡：

### Zig-Zag Ring Attention——计算均衡的实现

我们需要一种更好的输入序列分配方式。要做到这一点，可以不把 token 纯粹按顺序分给各块 GPU，而是把顺序稍微打乱混合一下，让每块 GPU 上都均匀混有靠前和靠后的 token。这种方法叫做 Zig-Zag attention。在这种新的排布下，注意力掩码（attention mask）会呈现出均匀分布的计算量——如果你数一数有色方块的个数，就会发现计算现在在所有 GPU 之间是均衡的。

![cp_zigzagmask.svg（Zig-Zag 排布下的注意力掩码）](assets/images/cp_zigzagmask.svg)

同时我们也会看到，为了算完所有的行，每块 GPU 都需要来自其他所有 GPU 的信息。

要让计算和通信重叠（overlap），大体上有两种方式：要么执行一次通用的全收集（all-gather），同时把所有 KV 块（KV blocks）汇集到每块 GPU 上（类似 Zero-3 的方式）；要么按需从每块 GPU 向每块 GPU 逐一收集：

![cp_overlap_allgather.svg（all-gather 方式的计算通信重叠）](assets/images/cp_overlap_allgather.svg)

![cp_overlap_all2all.svg（all-to-all 方式的计算通信重叠）](assets/images/cp_overlap_all2all.svg)

这两种实现的关键区别在于它们的通信模式和显存占用：

**1\. AllGather 实现：**

  * 所有 GPU 同时从其他所有 GPU 收集完整的 key/value 对
  * 需要更多的临时显存，因为每块 GPU 都要一次性存下完整的 KV 对
  * 通信在一步内完成，但显存开销更大

**2\. All-to-All（环形）实现：**

  * GPU 以类似环形的方式交换 KV 对，每次交换一个分块
  * 显存效率更高，因为每块 GPU 只需临时多存一个分块
  * 通信被分散开并与计算重叠，不过多次通信步骤会带来一些额外的基础延迟开销

All-to-All 方式通常能提供更好的显存效率，代价是通信模式稍微复杂一些；而 AllGather 方式更简单，但在注意力计算期间需要更多的临时显存。

现在我们已经看到，可以用 TP 把模型切分到单个节点内的多块 GPU 上，从而驯服大模型；也可以用 CP 驯服长序列带来的激活值爆炸。

然而，我们仍然知道 TP 在跨节点时扩展性不佳，那么如果模型权重没法轻松装进 1 个节点，该怎么办呢？这时就轮到另一种并行维度——我们的第四种并行方式，**流水线并行（Pipeline Parallelism）**——登场救场了！

## 流水线并行（Pipeline Parallelism）

<div class="audio-container">
<audio controls preload="none"><source src="https://huggingface.co/spaces/nanotron/ultrascale-playbook/resolve/main/assets/audio/5D%20Parallelism_%20Scaling%20Deep%20Learning%20Model%20Training%20Strategies.wav" type="audio/wav"></audio>
<div class="figure-legend"><p>为了给阅读体验增添一点播客的感觉，欢迎在阅读本书以下章节的同时，收听 NotebookLM 主持人对这些内容的讨论。</p><p class="audio-src"><a href="https://huggingface.co/spaces/nanotron/ultrascale-playbook/resolve/main/assets/audio/5D%20Parallelism_%20Scaling%20Deep%20Learning%20Model%20Training%20Strategies.wav">音频源（需联网播放）</a></p></div>
</div>

在张量并行（TP）一节中我们看到，试图把张量并行扩展到超过单节点 GPU 数量
（通常是 4 或 8）时，会撞上一个带宽更低的网络——所谓的「节点间互连」
（inter-node connection），它会相当严重地拖累我们的性能。这一点在比如
all-reduce 操作上看得很清楚：我们在集群上跨多个节点（每个节点有 8 块 GPU）
对它做基准测试时就能观察到：

> 📊 交互图表（pp_comm_bandwidth）：请打开同目录的 `ultrascale-playbook-zh.html` 查看与操作。

不同节点数量下的节点间通信带宽测量结果，展示了 AllReduce、AllGather 和
ReduceScatter 操作的中位数（实线）以及第 5 到第 95 百分位区间（阴影区域）。

序列并行和上下文并行（CP）对长序列有帮助，但如果显存问题的根源不是序列
长度，而是模型本身的大小，那它们就帮不上太多忙了。对于大模型（70B+），
光是权重的体量就可能超出单节点 4-8 块 GPU 的极限。要解决这个问题，我们
可以召唤出第四个（也是最后一个）并行维度：「流水线并行（PP）」。

流水线并行是一种简单却强大的技术——我们把模型的各个层切分到多块 GPU 上！
举个例子，如果我们有 8 块 GPU，可以把第 1-4 层放在 GPU 1 上，第 5-8 层放在
GPU 2 上，以此类推。这样一来，每块 GPU 只需要存储和处理模型的一部分层，
从而显著降低每块 GPU 的显存需求。让我们看看流水线并行对一个 8B 模型显存
占用的实际效果：

这项技术可能会让你想起我们讨论过的 ZeRO-3——那时我们把模型参数切分到各块
GPU 上。稍后在「5D 并行速览」一节中，我们会详细比较这两种技术。

> 📊 交互图表（pp_memoryusage）：请打开同目录的 `ultrascale-playbook-zh.html` 查看与操作。

观察上图，我们会注意到一个有趣的现象：虽然模型参数被漂亮地切分到了各块 GPU 上，但每块 GPU 上的激活值显存却保持不变！这意味着这种方法并没有为我们节省任何激活值显存。

📝 注

这是因为每块 GPU 在开始第一次反向传播之前，需要先执行 PP 次前向传播。由于每块 GPU 只负责 1/PP 的层，却要在第一次反向传播之前处理 PP 个 micro-batch，它最终会存储 PP \times (activs / PP) \approx activs 的激活值，也就是说激活值显存需求与不使用流水线并行时大致相同。

这引入了一种新的通信模式：不同于数据并行中 ZeRO-3 那样通信参数，我们现在
是在一条「流水线」中，在 GPU 之间按顺序传递激活值张量。虽然概念上很简单，
但要高效地实现这项技术却相当棘手。让我们直接深入细节吧！

### 把层切分到多个节点上——全前向、全反向（All forward, all backward）

那么，假设我们只是简单地把层摊到多个设备上，比如第一块 GPU 负责前面几层，
第二块 GPU 负责模型的第二部分，以此类推。这时，模型的前向传播就简单地
变成了让一批数据沿着模型依次传递，从而一个接一个地使用每块计算设备。

我们立刻得到了第一个好处：所需的互连带宽相当低，因为我们只在模型深度方向
的少数几个位置发送中等大小的激活值。相比张量并行中每层内部都要发生好几次
的通信，这可能带来巨大的差别。

不过，也许你已经开始隐约察觉到麻烦要来了：**「依次」**和**「一个接一个」**？！？
在并行计算的世界里，这听起来可不太高效，尤其是在我们刚刚讨论完计算与通信
重叠之后。

没错，读者朋友！流水线并行的主要挑战，就是如何巧妙地绕开 PP 的这种顺序性，
让我们的 GPU 时刻保持忙碌，避免出现一块 GPU 在计算而其他 GPU 都在干等的
情况。下面就是我们用最朴素、最简单的方式对模型做一遍前向和反向传播时的
GPU 利用率（图中的数字表示模型的层号）：

![image.png](assets/images/pp_afab.svg)

一个流水线并行的例子：一个 16 层的模型分布在 4 块 GPU 上。数字对应层的编号。

图中灰色的空闲时间通常被称为「气泡（bubble）」，在我们花了那么多时间优化
吞吐量之后，看到这一幕大概会让你心碎。

我们可以通过计算因气泡而损失的时间，来量化一个流水线配置的效率。设 t_f 和
t_b 分别是前向传播和反向传播的耗时，按一个 micro-batch 在流水线的
一个阶段（stage）上测得（一个常用的简单假设是 t_b \approx 2 \times t_f，你
可以从上图中看出来）。如果我们能完美并行化，理想的总耗时将是
t_{id}=t_f + t_b。然而，从图上可以数出来，由于流水线气泡的存在，还额外多出
了 t_{pb}=(p-1)*(t_f+t_b) 的时间（其中 p 是流水线并行度，也就是上图中的 GPU
数量），即每块 GPU 在其他 GPU 计算时的等待时间。

我们可以计算额外气泡时间与理想时间的比值：

r_{bubble} = \frac{(p-1)*(t_f+t_b)}{t_f+t_b} = p-1

可见，随着阶段数增加，气泡时间也随之增加，利用率则不断下降。可以看到，在
朴素的实现中气泡可以非常大！

幸运的是，人们已经设计出各种流水线并行调度方案来**缩小气泡的大小**。

让我们从工具箱里拿出第一件工具：想一想把批数据切成更小的块，
让它们可以（或者几乎可以）并行处理，就像我们之前在数据并行里做的那样。
这样，当第二块 GPU 忙于处理 micro-batch 1 时，第一块 GPU 就已经可以开始处理 micro-batch
2 了。下面是一个使用 8 个 micro-batch 的调度：

![pp_afab2.svg](assets/images/pp_afab2.svg)

之前图中的数字表示的是层，但从现在起，包括这张图在内的所有流水线并行图中，
数字表示的都是 micro-batch。你可以把这里的每个方块想象成包含若干层，就像上一张
图中那样。

上面这种调度被称为**_全前向-全反向（all-forward-all-backward，AFAB）_**调度，
因为我们先做完所有前向传播，然后再统一执行所有反向传播。它的好处在于，前向和
反向步骤大体上仍然是顺序进行的，因此我们保留了模型训练代码的整体组织
结构。这使得这种 PP 实现成为最容易实现的方案之一。

你可以在 picotron 中找到 AFAB 流水线的完整实现：

<details class="picotron-embed" markdown="1"><summary>👉 Picotron 中的 AFAB PP 实现（点击展开）</summary>
[picotron/pipeline_parallel/pipeline_parallel.py · L54–L83](https://github.com/huggingface/picotron/blob/0035cce0e04afd6192763b11efe50010d8ad0f71/picotron/pipeline_parallel/pipeline_parallel.py#L54-L83)

```python
def train_step_pipeline_afab(model, data_loader, tensor_shapes, device, dtype):
    logging_loss: torch.float32 = 0.0
    input_tensors, output_tensors = [], []
    requires_grad_sync = pgm.process_group_manager.cp_dp_world_size > 1

    for _ in range(data_loader.grad_acc_steps): # All forward passes
        input_tensor = pipeline_communicate(operation='recv_forward', shapes=tensor_shapes, device=device, dtype=dtype)
        batch = next(data_loader)
        batch["hidden_states"] = input_tensor.to(device) if input_tensor is not None else input_tensor
        output_tensor = model.forward(input_ids=batch["input_ids"].to(device), position_ids=batch["position_ids"].to(device), hidden_states=batch["hidden_states"])
        pipeline_communicate(operation='send_forward', tensor=output_tensor, device=device, dtype=dtype)
        
        # calculate loss on the last stage
        if pgm.process_group_manager.pp_is_last_stage:
            output_tensor = F.cross_entropy(output_tensor.transpose(1, 2), batch["target_ids"].to(device), reduction='mean')
            logging_loss += output_tensor.item() / data_loader.grad_acc_steps

        input_tensors.append(input_tensor)
        output_tensors.append(output_tensor)

    for ith_microbatch in range(data_loader.grad_acc_steps): # All backward passes
        if requires_grad_sync:
            is_last_iteration = (ith_microbatch == data_loader.grad_acc_steps - 1)
            model.require_backward_grad_sync = is_last_iteration
        output_tensor_grad = pipeline_communicate(operation='recv_backward', shapes=tensor_shapes, device=device, dtype=dtype)
        input_tensor, output_tensor = input_tensors.pop(0), output_tensors.pop(0)
        input_tensor_grad = model.backward(input_tensor, output_tensor, output_tensor_grad)
        pipeline_communicate(operation='send_backward', tensor=input_tensor_grad, device=device, dtype=dtype)

    return logging_loss
```
</details>

我们来估算一下这个例子中的气泡。与第一个例子的不同之处在于，处理 m 个
micro-batch 的理想时间现在是 t_{id} = m*(t_f+t_b)：

r_{bubble} = \frac{(p-1)*(t_f+t_b)}{m*(t_f+t_b)} = \frac{p-1}{m}

可以看到，通过增加 micro-batch 数量，我们能对抗流水线阶段带来的一些低效，把气泡
大小缩小到原来的 1/m。

然而，和气泡一样恼人的，是存储所有激活值所需的显存。我们必须把所有激活值
一直保存在显存里，直到进入反向阶段，这会导致这类 PP 实现中的显存迅速爆炸。
我们能不能做得更好，避免这种显存爆炸呢？

既然显存爆炸是由我们为反向传播保存的激活值引起的，那就来看看能不能在还在
执行其他部分的前向计算时，就开始执行反向传播。这样我们就能尽早释放掉一些
反向传播所需的激活值。

### 1F1B（一前一后）与 Llama 3.1 调度方案

这种调度被称为**_一前一后（one-forward-one-backward，1F1B）_**，因为中间的
稳态阶段是交替执行一次前向和一次反向传播。总体思路是尽早开始执行反向传播。
调度看起来是这样的：

![image.png](assets/images/pp_1f1b.svg)

如果你仔细数一数，会发现气泡的大小仍然一样，所以训练效率并没有显著提升。
不过，我们只需要为 p 个 micro-batch（p 是流水线并行度）保存激活值，而不是 m 个
（m 是 micro-batch 的数量），这可以缓解我们在 AFAB 调度中遇到的激活值显存爆炸。
于是，我们就能加入更多 micro-batch，从而真正缩小气泡。

这种配置的一个主要复杂之处（在上图中也能看出来）在于：前向和反向传播不再
是干净的先后顺序，而是在各设备之间并行、交错地进行。这意味着我们必须在
每块设备上独立地调度从前向到反向的切换，而不是像往常那样在一个简单、统一
的中心训练循环里完成。

这也是实现流水线并行通常需要对训练代码以及建模代码做相当大规模修改的原因
之一。

你同样可以在 picotron 中找到 1F1B 的完整实现：

<details class="picotron-embed" markdown="1"><summary>👉 Picotron 中的 1F1B PP 实现（点击展开）</summary>
[picotron/pipeline_parallel/pipeline_parallel.py · L85–L145](https://github.com/huggingface/picotron/blob/0035cce0e04afd6192763b11efe50010d8ad0f71/picotron/pipeline_parallel/pipeline_parallel.py#L85-L145)

```python
def train_step_pipeline_1f1b(model, data_loader, tensor_shapes, device, dtype):    
    num_warmup_microbatches = min(pgm.process_group_manager.pp_world_size - pgm.process_group_manager.pp_rank - 1, data_loader.grad_acc_steps)
    num_microbatches_remaining = data_loader.grad_acc_steps - num_warmup_microbatches
    logging_loss, input_tensors, output_tensors  = 0.0, [], []
    requires_grad_sync = pgm.process_group_manager.cp_dp_world_size > 1
    
    def _forward_step(input_tensor):
        batch = next(data_loader)
        batch["hidden_states"] = input_tensor.to(device) if input_tensor is not None else input_tensor
        output_tensor = model.forward(input_ids=batch["input_ids"].to(device), position_ids=batch["position_ids"].to(device), hidden_states=batch["hidden_states"])
        
        # calculate loss on the last stage
        if pgm.process_group_manager.pp_is_last_stage:
            output_tensor = F.cross_entropy(output_tensor.transpose(1, 2), batch["target_ids"].to(device), reduction='mean')
            nonlocal logging_loss
            logging_loss += output_tensor.item() / data_loader.grad_acc_steps
        return output_tensor

    for _ in range(num_warmup_microbatches): # Warmup forward passes
        input_tensor = pipeline_communicate(operation='recv_forward', shapes=tensor_shapes, device=device, dtype=dtype)
        output_tensor = _forward_step(input_tensor)
        pipeline_communicate(operation='send_forward', tensor=output_tensor, device=device, dtype=dtype)
        input_tensors.append(input_tensor)
        output_tensors.append(output_tensor)

    if num_microbatches_remaining > 0:
        input_tensor = pipeline_communicate(operation='recv_forward', shapes=tensor_shapes, device=device, dtype=dtype)
    
    if requires_grad_sync:
        model.require_backward_grad_sync = False

    for ith_microbatch in range(num_microbatches_remaining):  # 1F1B steady state
        is_last_iteration = (ith_microbatch == num_microbatches_remaining - 1)
        output_tensor = _forward_step(input_tensor)
        output_tensor_grad = bidirectional_pipeline_communicate(operation='send_fwd_recv_bwd', send_tensor=output_tensor, recv_shapes=tensor_shapes, device=device, dtype=dtype)
        input_tensors.append(input_tensor)
        output_tensors.append(output_tensor)
        input_tensor, output_tensor = input_tensors.pop(0), output_tensors.pop(0)
        
        # Trigger gradient sync on the last microbatch but only when last rank (the one that has num_warmup_microbatches = 0) has finished computing its backward pass.
        if num_warmup_microbatches == 0 and is_last_iteration:
            model.require_backward_grad_sync = True

        input_tensor_grad = model.backward(input_tensor, output_tensor, output_tensor_grad)
        
        if is_last_iteration:
            input_tensor = None
            pipeline_communicate(operation='send_backward', tensor=input_tensor_grad, device=device, dtype=dtype)
        else:
            input_tensor = bidirectional_pipeline_communicate(operation='send_bwd_recv_fwd', send_tensor=input_tensor_grad, recv_shapes=tensor_shapes, device=device, dtype=dtype)

    for ith_warmup_microbatches in range(num_warmup_microbatches): # Cooldown backward passes
        if requires_grad_sync:
            is_last_iteration = (ith_warmup_microbatches == num_warmup_microbatches - 1)
            model.require_backward_grad_sync = (ith_warmup_microbatches == num_warmup_microbatches - 1)
        input_tensor, output_tensor = input_tensors.pop(0), output_tensors.pop(0)
        output_tensor_grad = pipeline_communicate(operation='recv_backward', shapes=tensor_shapes, device=device, dtype=dtype)
        input_tensor_grad = model.backward(input_tensor, output_tensor, output_tensor_grad)
        pipeline_communicate(operation='send_backward', tensor=input_tensor_grad, device=device, dtype=dtype)

    return logging_loss
```
</details>

让我们通过在集群上的一些基准测试，看看 1F1B 流水线并行调度在实践中的扩展
表现：

![流水线并行在不同 micro-batch size 下的吞吐量扩展](assets/images/pp_1f1b_scaling.png)

左图中，当 micro-batch 数量等于——或小于——PP 并行度减一（m = p - 1）时，我们能
看到流水线气泡的杀伤力有多大：性能很低，而且随着 PP 扩展甚至还会下降。
右图则表明，使用远多于 PP 并行度的 micro-batch（m = 32 \gg p - 1）有助于改善低 PP
并行度下的性能，但在非常大的 PP 并行度下仍然受限。实践中，我们不可能任意
增加 micro-batch 数量来维持 m \gg p - 1 的比例，因为最终会受到目标 global batch size 的
约束。当 micro-batch 数量已达上限而我们继续增加 PP 并行度时，气泡大小最终不得不
按照 r_{bubble} = \frac{p - 1}{m} 增长。

有意思的是，在 micro-batch 数量较少时，从单节点（p = 8）扩展到双节点（p = 16），
性能只下降了 14%——这比张量并行的扩展性好得多，后者在类似的跨节点场景中
通常会出现约 43% 的性能退化。这种在撞上低带宽节点间网络时的表现，使得
流水线并行对跨多节点的分布式训练格外有吸引力。

虽然 1F1B 显著降低了激活值的显存占用，但从最后这张图可以看到，流水线气泡
仍然是效率的主要瓶颈。气泡大小依然与流水线阶段数成正比，我们仍在让宝贵的
GPU 算力闲置。我们能不能设计一种更聪明的调度，把这部分浪费的计算时间降到
最低呢？

### 交错阶段（Interleaving stages）

1F1B 调度改善了显存占用，但对空闲气泡的大小改善不多。还有什么办法能进一步突破这一限制吗？

事实证明，只要我们愿意引入一些额外的通信操作，这是可以做到的。是时候聊聊
**_交错阶段（interleaved stages）_**了。

到目前为止，我们一直是沿模型深度维度朴素地切分模型，比如把第 1-4 层放在
第一块 GPU 上，第 5-8 层放在第二块 GPU 上。但切分层的方式还有别的思路，
例如把奇数层 1、3、5、7 放在第一块 GPU 上，把偶数层 2、4、6、8 放在第二块
GPU 上。

一般来说，这可以看作一种「循环流水线」：一个 micro-batch 在完成模型前向传播的
过程中，会绕着圈子从一块 GPU 走到下一块 GPU。让我们通过图示来看看它是
如何工作的：

![pp_1f1b_interleaved.svg](assets/images/pp_1f1b_interleaved.svg)

一个交错流水线并行的例子：模型的各层分布在 4 块 GPU 上。数字仍然对应微
batch 的编号，但为了清晰起见，我们给模型的第一批层和最后一批层涂上了不同的
颜色，以展示各层是如何分散到各块 GPU 上的。

由此带来的结果是出现了额外的通信：对于以前只需一次遍历就能完成的同样计算，
模型现在要多次经过每块 GPU。不过，由于我们能更好地交错前向和反向传播，
每次前向和反向传播的耗时都缩小为原来的 1/v，其中 v 是每块 GPU 上的阶段数
（即模型块数）。

\begin{aligned} &t;_{pb} = \frac{(p-1)*(t_f+t_b)}{v} \\\ &r;_{bubble} =
\frac{1}{v}\frac{(p-1)*(t_f+t_b)}{m*(t_f+t_b)} = \frac{p-1}{v*m} \end{aligned}

所以现在我们可以通过增加 micro-batch 和交错阶段来缩小气泡，但请注意，从量上看，
通信量也会增加 v 倍，因此这是一种权衡。在下图中你可以看到一个 p=8 的 PP
配置的若干种设置：其中 m=1、v=1 的特例对应朴素的流水线并行，v=1 的配置
是 AFAB 或 1F1B 方案，而 v \neq 1 的则是交错配置。

> 📊 交互图表（pp_bubblesize）：请打开同目录的 `ultrascale-playbook-zh.html` 查看与操作。

这里的调度也变得更复杂了：我们必须在某块 GPU 的某个时刻决定，是优先让
较早的 micro-batch 通过较靠后的层——也就是尽快闭合前向和反向的循环（所谓的
「深度优先」，即优先让批数据尽快走出模型）——还是优先让较晚的 micro-batch 先通过
较靠前的层（所谓的「广度优先」，即优先尽可能把流水线填满）。这个选择在
优秀的《Breadth-First Pipeline》论文中有详细的解释。

现在你已经具备了理解 Llama 3.1 流水线并行方案的全部要素：它采用一前一后
（1F1B）加交错阶段的配置，并且优先级可以在深度优先和广度优先之间调节。

![pp_llama3.1_schedule.png](assets/images/pp_llama3.1_schedule.png)

不过，流水线调度的可能性还远没有到头。最近有人提出了一些方法，能够**把
气泡缩减到几乎为零**！这些技术就被用在了 DeepSeek V3/R1 的实现中。勾起
你的好奇心了吗？在离开流水线并行的世界之前，让我们最后快速看一眼这些
神奇的调度吧！

### Zero Bubble 与 DualPipe

最近人们提出了更精巧的缩小气泡的方法，达到了接近「零气泡（zero bubble）」
的状态。这里的秘诀是在更细的粒度上拆分所涉及的运算，以便用最高效的方式
交错它们。例如，DeepSeek V3/R1 中的流水线实现方案 DualPipe，就达到了接近
零气泡的状态。

DeepSeek V3 技术报告中的终极「炫技」：作者表示他们的配置「实现了近乎为零
的 all-to-all 通信开销」。

让我们通过概述 ZeroBubble 的工作来简要看看这是如何做到的——它是 DualPipe
的先驱。ZeroBubble 的基本观察是：矩阵乘法的反向传播实际上包含两个独立的
运算：针对输入的反向运算（B）和针对权重的反向运算（W）：

虽然 B（即输入梯度（input gradient）的反向传播）的输出是执行更低层反向传播
所必需的，但权重的反向传播 W 对后续的反向传播并不是必需的，一般只需要在
优化器更新步骤之前完成即可。我们可以在下图中看到这一点：

![image.png](assets/images/pp_zerobubble_compgraph.png)

这意味着 W 可以灵活地调度到同一阶段对应的 B 之后的任何位置。这就允许我们
战略性地安放 W 来填补流水线气泡。右上角的 ZB-H2 调度就是一个利用这种细
粒度分解实现（理论上）零气泡的调度示例。

![image.png](assets/images/pp_zerobubble_ppschedule.png)

上方（ZeroBubble 论文中的图 2）：经典的 1F1B 调度，交错前向和反向传播，但
反向传播仍保持粗粒度。下方两张图（ZeroBubble 论文中的图 3）：ZeroBubble
调度的两种变体，把反向运算拆分为更细粒度的「B」和「W」运算。最后一种调度，
即所谓的「ZB-H2」，是利用这种细粒度分解实现（理论上）零气泡的调度示例。

DeepSeek 在其 V3 技术报告中提出的 DualPipe，把这种分解式方法进一步扩展到
了另一种情形：两条计算流分别从 PP 维度的两端向中间传播，这两条流被交错
起来，以进一步压缩 GPU 的空闲时间。这种调度展示在下面的调度图中，比之前
的那些还要复杂：

![image.png](assets/images/pp_zerobubble_dualpipe.png)

一般来说，要充分优化这类复杂的调度，需要仔细测量各种细粒度运算的耗时，
并求解一个整数线性规划（ILP）来最小化最终的气泡时间。例如可以参见
ZeroBubble 论文中关于执行此类调度的启发式方法和算法的讨论。因此，
ZeroBubble 和 DualPipe 的调度过于复杂，我们在这里就不给出代码片段了，但你
应该已经开始对其中的概念有了大致的了解。

至此，我们在流水线调度与气泡世界中的旅程就结束了。希望你喜欢这趟导览之旅！

现在是时候转向我们要详细介绍的最后一种并行方法了，它同样能用来高效训练
大模型：**专家并行（Expert parallelism）**。

## 专家并行（Expert Parallelism）

这是我们要讨论的最后一种并行方法。在开始之前，如果你还没有接触过混合专家（Mixture-of-Experts，MoE），不妨读一读我们前段时间发布的[这篇简短得多的博客文章](https://huggingface.co/blog/moe)，它应该能帮助你更好地理解 MoE 架构的总体思路。

随着 GPT-4、Mixtral 以及最近的 DeepSeek-V3/R1 等模型的出现，混合专家模型获得了越来越多的关注和曝光。它的基本想法是：每层不再只有一个前馈模块，而是可以有多个并行的模块，并把 token 路由到其中一个或另一个模块，以不同的方式进行处理。

![ep_moe.png](assets/images/ep_moe.png)

MoE 层示意图，取自 Switch Transformer 论文

MoE 层的设计使得沿专家维度实现并行变得相当容易——这就是我们所说的**专家并行**（EP）。由于各个前馈层完全相互独立，我们可以简单地把每个专家的前馈层放到不同的 worker 上。与张量并行（TP）相比，它要轻量得多：我们不需要拆分矩阵乘法，只需要把 token 的隐藏状态路由到正确的专家即可。

在实践中，EP 通常会与其他形式的并行结合使用——例如数据并行（DP）。这是因为 EP 只影响 MoE 层，并不切分输入 token（不像上下文并行（CP）那样沿序列长度维度切分 token）。这意味着如果只用 EP，我们的 GPU 在所有非 MoE 块上都会做重复计算。把 EP 和 DP 结合起来，我们就能高效地把专家和输入 batch都切分到各块 GPU 上，如下面这张简化示意图所示：

![ep_schema.png](assets/images/ep_schema.png)

来源：A Survey on Mixture of Experts

不过我们先别操之过急——接下来的一节会专门讨论不同并行策略之间的各种相互作用，所以如果你现在还看不懂最后这张图，也不用担心。

在实践中，要让 EP 高效工作有一些小技巧，而且它们与模型设计紧密相关。例如，DeepSeek-V3 在路由器中施加了一个约束，确保每个 token 最多被发送到 M 个节点（在他们的设定中是 4 个），从而把 token 保持在单个节点上并减少通信开销。虽然专家并行已经存在了一段时间，但随着 MoE 架构越来越流行，它如今才重新获得新的关注。

我们计划很快在 picotron/nanotron 中加入一个更完整的 EP 示例，敬请期待更多内容！

## 5D 并行速览

恭喜你，读者朋友，你现在已经见过了可用于扩展模型训练的全部 5 种并行策略：

  1. 数据并行（DP）——沿 batch 维度
  2. 张量并行（TP）——沿隐藏维度
  3. 序列并行与上下文并行（SP/CP）——沿序列维度
  4. 流水线并行（PP）——沿模型层
  5. 专家并行（EP）——沿模型专家

以及可以与数据并行结合以降低显存占用的 3 种 ZeRO 策略：

  1. ZeRO-1——在 DP 副本之间切分优化器状态
  2. ZeRO-2——在 DP 副本之间切分优化器状态和梯度
  3. ZeRO-3——在 DP 副本之间切分优化器状态、梯度和参数

到了这个阶段，你可能很好奇的一个问题是：所有这些并行和 ZeRO 策略彼此之间如何比较、又如何相互作用？换句话说，哪些应该拿来使用并高效地组合在一起，哪些又最好保持分开？

让我们来看看它们的相似之处和相互影响。我们先把流水线并行和 ZeRO-3 放在一起对比，因为它们既有非常相近的相似点，也有重要的差异。

**流水线并行 vs. ZeRO-3 -** PP 和 ZeRO-3 都是把模型权重划分到多块 GPU 上、并沿模型深度轴进行通信/计算的方法（例如在 ZeRO-3 中，我们在计算的同时预取下一层）。这意味着在这两种情况下，每个设备上计算的都是完整层的操作；而 TP 或 EP 则不同，它们的计算是在子层单元上进行的。

在下文中，我们说「一层」是为了简化表述——严格来说一般应该叫「一组层」（作为模型的基本切分单元）。

不过，PP 和 ZeRO-3 两种方法之间有几个主要差异：

|  | **ZeRO-3** | **流水线并行** |
| --- | --- | --- |
| 每个计算单元存储 | 一层的一部分 | 完整的一层 |
| 通信用于传输 | 权重 | 激活值 |
| 编排方式 | 与模型无关 | 与模型无关 |
| 实现难点 | 模型划分与通信的处理很复杂 | 高效 PP 调度的处理很复杂 |
| 扩展考量 | 偏好较大的 $mbs$ 和 $seq\_len$ 以隐藏通信 | 偏好较大的 $grad\_acc$ 以隐藏气泡 |
  
如你所见，ZeRO-3 和 PP 解决的是同一个挑战，但采用的方法不同，二者之间的选择取决于你决定把通信重点放在权重上还是激活值上。虽然它们可以组合使用，但实践中并不常这么做，因为这样做需要显著增大 global batch size 来摊薄通信成本，从而在 global batch size、模型大小、网络带宽和训练效率之间形成权衡。如果你决定把它们组合起来，应该把 ZeRO-3 配置为在这一系列 PP micro-batch 期间把权重保留在显存中，以尽可能减少不必要的通信开销。

另一方面，专注于优化器状态和梯度的 ZeRO-1 和 ZeRO-2 可以很容易地与流水线并行组合，并且与之互补。把它们组合起来不会带来任何特别的新挑战。例如，DeepSeek-v3 的训练就使用了 PP 搭配 ZeRO-1（原文如此）。

**张量并行**（配合序列并行）天然具有互补性，可以与流水线并行和 ZeRO-3 组合使用，因为它依赖矩阵乘法的分配律，这使得权重和激活值可以先被切分并独立计算，然后再合并。

![TP 与 SP 示意图](assets/images/5d_nutshell_tp_sp.svg)

我们不想只用 TP 来做并行的主要原因在于，实践中 TP 有两个我们在前面章节讨论过的局限：第一，由于它的通信操作位于计算的关键路径上，超过某个点之后就很难继续良好扩展，通信开销开始占据主导。第二，不像与模型无关的 ZeRO 和 PP，TP 需要仔细处理激活值的切分——有时沿隐藏维度（在 TP 区域），有时沿序列维度（在 SP 区域）——这使得正确实现更加繁琐，并且需要针对具体模型的知识来确保全程采用正确的切分模式。

因此，在组合并行策略时，TP 通常被保留用于高速的节点内通信，而 ZeRO-3 或 PP 则可以用于跨越较慢节点间通信的并行组，因为它们的通信模式要么需要更少的带宽（PP），要么更容易与计算重叠（ZeRO-3）。组合这些技术时的主要考量，是把 GPU 高效地组织成对应各个并行维度的分组，以最大化吞吐量并最小化通信开销，同时留意 TP 的扩展局限。例如，为 TP 进行通信的 GPU 组应该保持在节点内部。

**上下文并行**和**专家并行**也能帮助我们切分激活值，可以看作是对 TP 的补充。前者处理长序列，后者则支持分布式的混合专家训练，而且它们可以组合在一起，不会有什么特别的问题。

**上下文并行（CP）**专门针对超长序列训练的挑战，做法是把激活值沿序列维度切分到各块 GPU 上。虽然 MLP 和 LayerNorm 等大多数操作可以独立处理这些切分后的序列，但注意力层需要通信，因为每个 token 都需要访问完整序列的 key/value。正如我们在 CP 一节中看到的，这通过 Ring Attention 模式得到高效处理，该模式让计算与通信重叠。当扩展到极端序列长度（128k+ token）时，CP 尤其有价值：在这种情况下，即便使用完整的激活值重计算，注意力所需的显存在单块 GPU 上也会高得难以承受。

![CP 示意图](assets/images/5d_nutshell_cp.svg)

**专家并行（EP）**专门针对混合专家（MoE）模型训练的挑战，做法是把专门的「专家」切分到各块 GPU 上，并在计算过程中动态地把 token 路由到相关的专家。EP 中关键的通信操作是 `all-to-all`（全交换）操作，它把 token 路由到分配给它们的专家，并把结果收集回来。虽然这一操作会带来一些通信开销，但它让我们能显著扩展模型容量，因为每个 token 在推理（以及训练）时只由总参数中小得多的一个子集来处理。就分布式训练/推理而言，当模型扩展到大量专家时，把专家划分到各块 GPU 上就变得有意义了。

例如，DeepSeek V3 使用了 256 个专家。

![EP 示意图](assets/images/5d_nutshell_ep.svg)

📝 注

EP 和 DP 在输入处理上的这种相似性，正是一些实现把专家并行视为数据并行一个子类的原因，关键区别在于 EP 使用专门的专家路由，而不是让所有 GPU 通过完全相同的模型副本处理输入。

**作用范围与侧重点** 我们也快速总结一下这些不同并行策略各自影响最大的模型子部分：

  * 张量并行（以及序列并行）通过同时切分权重和激活值，影响整个模型的计算。
  * 上下文并行主要影响注意力层，因为那里需要跨序列的通信，其他层则在切分后的序列上独立运作。
  * 专家并行主要影响 MoE 层（它们替代了标准的 MLP 块），注意力和其他组件保持不变。
  * 流水线并行和 ZeRO 并不特别针对某个子模块或组件，唯一的例外是流水线并行中各模块和各层需要保持均衡，因此第一层和最后一层由于额外的嵌入层往往会被区别对待。

**张量 + 序列并行** | **上下文并行** | **专家并行**  
---|---|---  
沿隐藏/序列维度切分权重和激活值 | 沿序列维度切分激活值 | 切分专门的专家权重和激活值  
为矩阵乘法操作（列/行线性层）通信 | 为注意力的 key/value 通信 | 为 token 路由到专家通信  
需要针对具体模型的实现 | 除注意力外与模型无关 | 除 MoE 层外与模型无关  
偏好高带宽的节点内通信 | 偏好较长的序列长度 | 需要 MoE  
  
**全部总结一下–** 那么，把我们见过的所有技术汇集到一张图里组合展示，怎么样？没错，我们接受这个挑战！

在这张总结图中，你会看到单个 Transformer 层——它的 MoE 变体——的激活值和模块的图示。我们还画出了前面所有章节中讨论过的各个并行方向以及通信操作。

![image.png](assets/images/5d_full.svg)

我们还可以把这些策略各自的显存节省效果并排做一个**完整总览**。我们会在不同序列长度下绘图，并分别展示选择性重计算（上图）和完全重计算（下图）的情况，让你看清它们各自是如何与激活值相互作用的：

![5Dparallelism_8Bmemoryusage.svg](assets/images/5Dparallelism_8Bmemoryusage.svg)

让我们用一个高层视角来结束本节，纵览所有这些技术、它们的核心思想以及主要瓶颈：

**方法** | **显存节省具体作用于** | **并行/切分维度** | **缺点**  
---|---|---|---  
DP | 激活值（减小本地 batch size） | batch | 受最大 batch size 限制
PP | 模型参数 | 模型层 | 空闲气泡与复杂的调度  
TP/SP | 模型参数和激活值 | 隐藏维度 / 序列长度 | 需要高带宽通信  
CP | 激活值 | 序列长度 | 在注意力模块中增加通信开销  
EP | 专家参数 | 专家维度 | 需要 MoE 层，增加路由通信开销  
ZeRO-1 | 优化器状态 | 在 DP 副本之间切分 | 参数通信开销  
ZeRO-2 | 优化器状态和梯度 | 在 DP 副本之间切分 | 参数通信开销  
ZeRO-3 | 优化器状态、梯度和模型参数 | 在 DP 副本之间切分 | 参数通信开销  
  
显然，这些技术中没有哪一个是能神奇扩展的银弹，我们往往不得不以某种方式把它们组合起来。我们能不能真的总结出几条规则，帮我们找到一个好的起点，在这些技术之间做出选择——并把它们组合起来？这将是我们下一节的主题。

## 寻找最佳训练配置

到目前为止，我们已经介绍了实际用来分布式训练更大模型的所有并行技术，也讲了它们如何以及为什么可以组合在一起使用。剩下一个普遍的问题：我们最终该选哪些技术，又该如何决定一个具体的组合？

上一节我们稍微提到过这一点，但现在让我们一步一步、详细地走一遍可能的决策过程。同时要记住：考虑到你的计算集群的各种物理特性——网络带宽（bandwidth）、每节点 GPU 数、每 GPU 显存（GPU memory）等等——你总是需要跑一些实验，才能为你的集群找到最终的最优配置。

### 第 1 步：让一个训练步装进显存

首先，我们需要弄清楚如何把一个完整的模型实例装进我们的 GPU。这里有两种常见情况。

**GPU 富裕的情况 🤑** \- 当你手头有大量 GPU 可用时：

  * 对于 10B 参数以下的模型，你可以只用一种并行技术，例如在 8 块 GPU 上使用张量并行（tensor parallelism，TP），或者带完全重计算的 ZeRO-3/数据并行（data parallelism，DP）
  * 对于 10B–100B 参数、需要超过 8 块 GPU 的模型，你有几种选择：
    * 把张量并行（TP=8）与流水线并行（pipeline parallelism，PP）结合
    * 把张量并行（TP=8）与数据并行（ZeRO-3）结合
    * 只用 ZeRO-3（也就是纯数据并行）
  * 在 512+ GPU 的规模下，纯数据并行/ZeRO-3 会因为通信开销而开始变得低效——这时把 DP 与张量并行或流水线并行结合可能更好
  * 在 1024+ GPU 的规模下，一个推荐的配置是张量并行 TP=8，配合数据并行（ZeRO-2）和流水线并行

我们目前只关注装下单个模型实例——即便我们可能会借助 DP 的 ZeRO 来达成这个目标——这里我们只关心它与 ZeRO-3 一起使用时在模型参数显存上带来的节省。

特殊考虑：

  * 对于非常长的序列，你可能会想跨节点加上上下文并行（context parallelism，CP）。
  * 对于混合专家（Mixture of Experts）架构，跨节点使用专家并行（expert parallelism，EP）会很有好处。

**GPU 紧张的情况 😭** \- 当你的 GPU 资源可能不够用时：

  * 你可以开启完全激活重计算（activation recomputation），用一些计算换显存（训练会稍微慢一点）。
  * 你可以增加梯度累积（gradient accumulation），在有限显存下处理更大的 batch size。

现在我们已经让第一个模型实例跑起来了，接下来需要确保 batch size 是合适的。

### 第 2 步：达到目标 global batch size

根据第 1 步确定的 micro-batch size 和 DP 配置，我们当前的 batch size 可能太小，也可能太大。现在是时候达到目标 batch size 了。

要增大当前的 global batch size：

  * 我们可以扩大数据并行或增加梯度累积步数
  * 对于长序列，我们可以利用上下文并行

要减小当前的 global batch size：

  * 我们可以缩减数据并行，把资源让给其他并行策略
  * 对于长序列，我们可以缩减上下文并行

好了，现在模型已经按我们想要的模型规模和 batch size 的总体配置跑起来了，但我们是在用最快的方式训练它吗？接下来让我们开始尽可能地优化吞吐量（throughput）。

### 第 3 步：优化训练吞吐量

我们希望确保训练跑得尽可能快，让所有宝贵的 GPU 时刻都被充分利用。只要显存和通信还不是瓶颈，我们就可以尝试以下做法：

  * 扩大张量并行（利用节点内的高速带宽），直到并行度接近节点大小，这样我们就可以缩减其他并行
  * 在保持目标 batch size 的同时，用 ZeRO-3 增大数据并行
  * 当数据并行的通信开始成为瓶颈时，转而使用流水线并行
  * 逐一尝试扩大不同的并行维度
  * 试验几种 micro-batch size（mbs），力求在最大 GBS、模型规模、计算和通信之间取得最优平衡。

### 对数千种配置进行基准测试

既然分步流程已经讲完了，让我们把这个搜索过程在现实中落地实现。

在 [nanotron](https://github.com/huggingface/nanotron) 仓库里，你可以找到若干脚本，用来运行我们上面讨论的所有实验，从而在真实环境中对你自己的模型和集群进行基准测试（benchmarking）。

我们自己实际上对**数千种分布式配置**跑了基准测试，覆盖了上面讨论过的每一种模型规模，以及我们能尝试的非常多的集群配置（具体是 1–64 个节点、每节点 8xH100），以此得出本书到目前为止展示的那些结果。

我们想借此机会向同事们道个歉——因为我们霸占了科研集群的大部分资源——同时也原谅那些可能在私下里嘀咕过的威胁。

现在让我们退后一步，汇总并分析所有基准测试的结果，看看在理论之外，我们能否从真实世界的数据中发现各种配置彼此之间的表现究竟如何。

以下所有基准测试都是在序列长度 4096、global batch size 1M token 的条件下进行的。我们为每种模型规模和集群规模收集了所有最优配置，并把它们绘制成下面的热力图：

![图片.png](assets/images/what_we_learnt_heatmap.svg)

热力图可视化展示了在不同模型规模和计算节点数量下的最优训练配置（每节点 8 块 GPU）。对每一种组合，配置详情包括数据并行（DP）、张量并行（TP）、流水线并行（PP）、梯度累积步数（GAS）、micro-batch size（MBS）以及 ZeRO 优化阶段。颜色深浅表示模型 FLOPs 利用率（MFU），颜色越亮代表效率越高。

从这张宏观的可视化图中，我们可以得出几个重要的洞察：

首先，随着节点数量增加（并行度更高），我们观察到效率在下降。这种效应对较小的模型尤其明显，因为它们的计算量与模型规模之比更低。虽然通常我们可以通过增大 batch size 来弥补模型偏小的问题，但我们受限于 1M token 的 global batch size 上限。

其次，更大的模型带来的是另一种挑战。随着模型规模增大，显存需求急剧增长。这在节点数较少时会造成两种情形：要么模型根本装不下，要么勉强装下但因为在 GPU 显存上限附近运行而效率低下（例如可以看 80B 参数模型在 4 个节点上训练的情况）。

最后，我们的基准测试表明，性能在很大程度上取决于实现质量。当我们最初实现这两种并行策略时，张量并行（TP）优于流水线并行（PP）。在优化了 PP 代码之后，它变成了更快的选项。而现在我们正在改进 TP 实现中的通信重叠（overlap），预计它会重新夺回性能领先地位。

### 基准测试中的经验教训

本书的目标不只是讨论理论和实现，还要提供真实的数据点。所以计划很简单：为每一种模型和若干集群规模（具体是 1–64 个节点、每节点 8xH100）跑遍所有可能的分布式配置。即便排除了不可行的配置，我们仍然需要跑数千个实验。

纸面上这听起来挺容易：我们可以轻松地在集群上启动一大批作业。然而，第一批实验刚一启动，麻烦就来了：

  * PyTorch 进程有时无法正确清理
  * Slurm 作业管理器会强制终止作业，导致节点故障
  * 本该几分钟完成的简单基准测试会拖到几个小时
  * 有些作业会无限期挂起

要在有限时间内跑完所有实验，需要额外的工程投入，我们最终在以下这些事情上花了大量时间：

  * 尽量缩短集群重启时间并优化空闲时间
  * 分析详细的 NCCL 调试日志
  * 理解显存使用模式和 CUDA 显存分配器的行为
  * 改进多节点上流水线并行的性能

这些挑战值得单独讲一个故事，但它们让我们学到了关于分布式训练基础设施复杂性的宝贵经验。理论上看似简单的东西，在实践中往往需要对许多环节格外留心。

在实践中复现理论结果是有挑战的，尤其考虑到可用的生产级训练代码有限。通过 [nanotron](https://github.com/huggingface/nanotron) 和 [picotron](https://github.com/huggingface/picotron) 这样的开源项目，我们希望能让分布式训练技术更容易上手，也希望大家能在简单而高效的代码库上协作，帮助研究者和从业者把硬件资源用到极致。

* * *

至此，我们对 5D 并行各种分布式方法的深入探索就告一段落了。

退一步看，我们到目前为止的讨论常常依赖一个关键假设——计算和通信可以在 GPU 上高效重叠（overlap），且不影响计算吞吐量。现实要更微妙一些。当使用像 NCCL send/recv 这样的常见通信原语时，我们会面临计算与通信资源之间的隐性争用，因为通信内核通常也会占用用于计算的那些 GPU 流式多处理器（SM），导致通信与计算重叠时吞吐量下降。要真正优化我们的分布式训练，我们需要更深入地钻研 GPU 架构本身。

此外，重叠计算与通信时的同步模式，对我们的并行策略而言未必总是最优的。比如你可以在 PyTorch 团队的[这篇博客文章](https://discuss.pytorch.org/t/distributed-w-torchtitan-introducing-async-tensor-parallelism-in-pytorch/209487)中找到一个例子。

是时候关灯，开启 CUDA 模式了！

## 深入 GPU——融合、线程与混合精度

<div class="audio-container">
<audio controls preload="none"><source src="https://huggingface.co/spaces/nanotron/ultrascale-playbook/resolve/main/assets/audio/GPU%20Deep%20Dive_%20Optimizing%20Model%20Performance%20and%20Memory%20Efficiency.wav" type="audio/wav"></audio>
<div class="figure-legend"><p>为了给阅读体验增添一点播客的感觉，欢迎你在阅读的同时，收听 NotebookLM 的主持人讨论本书接下来这些章节的内容。</p><p class="audio-src"><a href="https://huggingface.co/spaces/nanotron/ultrascale-playbook/resolve/main/assets/audio/GPU%20Deep%20Dive_%20Optimizing%20Model%20Performance%20and%20Memory%20Efficiency.wav">音频源（需联网播放）</a></p></div>
</div>

到目前为止，我们的讨论一直聚焦在模型运算的高层组织方式上。我们在各种加速器之间搬运计算，考虑的是总体的显存约束以及计算单元的高层调度。

但这就忽略了我们在更低的层面上所能做的全部优化——只要我们仔细理解模型运算是如何在每块 GPU 上被调度和执行的，就能施展这些优化。

本节将深入探讨 GPU 架构的更多细节，尤其是 NVIDIA 的 GPU 架构；不过和往常一样，这些通用思想也可以复用到类似的加速器单元上。

我们会先简要解释 GPU 的组织方式，然后介绍 Flash-Attention 革命、如何在 GPU 上高效调度工作负载，最后解释如何在 GPU 上高效使用各种数值精度。

### GPU 入门

一般来说，GPU 的组织结构具有很强的层次性。在这篇入门介绍中，我们会把讨论保持在后续内容所必需的概念层面上。

在计算这一侧，GPU 由一组计算单元构成，它们被称为**流式多处理器**（Streaming Multiprocessors，SM）。每个 SM 包含并控制一组流处理器，也就是我们常说的核心（core）。例如，一块 Nvidia H100 GPU 拥有 132 个 SM，每个 SM 有 128 个核心，总计 16,896 个核心（详见 [Tensor Core 文档](https://resources.nvidia.com/en-us-tensor-core)），每个核心都能同时处理多个线程。

![图片.png](assets/images/diving_primergpu.svg)

来源：https://blog.codingconfessions.com/p/gpu-computing

内存这一侧同样高度层次化，包含多级缓存和存储：**寄存器（Register）**是最小的存储单元，在执行期间为线程私有；**共享内存（Shared Memory）**和 **L1 缓存**由运行在同一个 SM 上的线程共享；再往上是所有 SM 共享的 **L2 缓存**；最后是**全局内存（Global Memory）**，它是 GPU 上容量最大的存储（比如 H100 宣传的 80 GB 显存指的就是它），但也是访问和查询最慢的一层。

![图片.png](assets/images/diving_primergpu2.svg)

来源：https://www.youtube.com/watch?v=ZQKMZIP3Fzg

GPU 的目标是利用这种计算/内存的层次化组织，在 GPU 核心上尽可能并行地运行更多的工作负载。

在 GPU 核心上运行的一段代码被称为**内核（kernel）**。它可以用 **CUDA** 或 **Triton** 这样的高级语言来编写，然后被编译成并行线程执行（Parallel Thread Execution，PTX）——NVIDIA GPU 使用的底层汇编。

要运行内核，你还需要一段专门的代码，称为**主机代码（host code）**，它在 **CPU/主机**上执行，负责准备数据的分配、加载数据和代码。

```cpp
// Host code
void vecAdd(float* h_A, float *h_B, float *h_c, int n) {
    // Allocate vectors in device memory
    int size = n * sizeof(float);
    float *d_A, *d_B, *d_C;
    cudaMalloc(&d_A, size);
    cudaMalloc(&d_B, size);
    cudaMalloc(&d_C, size);

    // Copy vectors from host memory to device memory
    cudaMemcpy(d_A, h_A, size, cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, h_B, size, cudaMemcpyHostToDevice);

    // Invoke kernel
    int threadsPerBlock = 256;
    int blocksPerGrid =
            (N + threadsPerBlock - 1) / threadsPerBlock;
    VecAdd<<<blocksPerGrid, threadsPerBlock>>>(d_A, d_B, d_C, N);

    // Copy result from device memory to host memory
    // h_C contains the result in host memory
    cudaMemcpy(h_C, d_C, size, cudaMemcpyDeviceToHost);

    // Free device memory
    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);
}
```

用于将两个向量相加的 CUDA 内核的主机代码。改编自
https://docs.nvidia.com/cuda/cuda-c-programming-guide/ 和
https://blog.codingconfessions.com/p/gpu-computing

```cpp
// Device code
__global__ void VecAdd(float* A, float* B, float* C, int N)
{
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i < N)
        C[i] = A[i] + B[i];
}
```

包含向量加法内核定义的设备代码，改编自
https://docs.nvidia.com/cuda/cuda-c-programming-guide/ 和
https://blog.codingconfessions.com/p/gpu-computing

内核通常按如下方式调度：

  * 线程被分组为大小为 32 的 **warp（线程束）**。一个 warp 中的所有线程同步执行相同的指令，但作用于数据的不同部分。
  * **warp** 又被分组为更大的**线程块（block）**，其大小更加灵活（例如 256），每个线程块仍然只会被分配给单个 SM。一个 SM 可以并行运行多个线程块；不过受资源限制，并不是所有线程块都能立即被分配执行，有些可能需要排队等待资源。

从这些细节中最需要记住的一点是：存在各种尺寸和分配上的约束（各级存储的大小、并发线程块的数量、warp 中线程的数量等），要想以最高效的方式使用 GPU 架构，就必须把这些约束考虑在内。

大多数时候你并不需要深入到这个精细程度，幸运的是你可以直接复用社区其他成员准备好的内核和代码。但无论如何，我们还是想给你一份关于如何上手编写内核的入门指南！

### 如何用内核提升性能？

如果你想添加一个尚无优化内核的新算子，或者想给现有的 PyTorch 函数提速，从零开始写内核看起来似乎是最直接的路线。然而，从零打造高性能 CUDA 内核需要丰富的经验，学习曲线也相当陡峭。通常更好的入门方式是借助 `torch.compile`：它会捕获你的运算，动态优化 PyTorch 代码，并生成更底层、高性能的 triton 内核。

假设你想为一个叫指数线性单元（Exponential Linear Unit）的激活函数写一个内核：

\text{ELU}(x) = \begin{cases} e^x - 1 & \text{if } x < 0 \\\ x & \text{if } x
\geq 0 \end{cases}

你可以先写一个简单的 pytorch 实现，然后只需在上面加上 `@torch.compile` 装饰器：

```python
@torch.compile
def elu(x, alpha=1.0):
    return torch.where(x < 0, alpha * (torch.exp(x) - 1), x)
```

编译版与未编译版之间的差异非常惊人，尤其考虑到我们只加了一个装饰器。下图展示了这一显著差异（N 是列数）：

![图片.png](assets/images/torch-compile-triton.png)

不过，如果这样的性能提升还不够，你可以考虑自己实现 Triton 内核。作为起点，你可以先看看 @torch.compile 生成的 triton 内核。要做到这一点，只需把环境变量 `TORCH_LOGS` 设置为 `"output_code"`：

```bash
export TORCH_LOGS="output_code"
```

一旦你运行带有 `@torch.compile` 装饰器的 Python 脚本，它就会生成并输出对应的 Triton 内核，在这个例子中是：

```python
@triton.jit
def triton_(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 100000000
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), xmask)
    tmp1 = 0.0
    tmp2 = tmp0 < tmp1
    tmp3 = tl_math.exp(tmp0)
    tmp4 = 1.0
    tmp5 = tmp3 - tmp4
    tmp6 = tl.where(tmp2, tmp5, tmp0)
    tl.store(out_ptr0 + (x0), tmp6, xmask)
```

为了增强可读性，我们可以修改变量名、添加注释并做些微调（或者让 LLM 帮我们做），如下所示：

```python
@triton.jit
def elu_kernel(input_ptr, output_ptr, num_elements, BLOCK_SIZE: tl.constexpr):
    # Calculate the starting index for this block
    block_start = tl.program_id(0) * BLOCK_SIZE
    # Create an array of indices for this block
    block_indices = block_start + tl.arange(0, BLOCK_SIZE)[:]
    # Create a mask to ensure only valid indices are processed
    valid_mask = block_indices < num_elements
    # Load input values from the input pointer based on valid indices
    input_values = tl.load(input_ptr + block_indices, valid_mask)
    # Define the ELU parameters
    zero_value = 0.0  # Threshold for ELU activation
    negative_mask = input_values < zero_value
    exp_values = tl.math.exp(input_values)
    # Define the ELU output shift
    one_value = 1.0
    shifted_exp_values = exp_values - one_value

    output_values = tl.where(negative_mask, shifted_exp_values, input_values)

    # Store the computed output values back to the output pointer
    tl.store(output_ptr + block_indices, output_values, valid_mask)
```

这里，`tl.program_id(0)` 提供了一个唯一的块 ID，我们用它来确定该块要处理哪一段数据。利用这个块 ID，`block_start` 计算出每个块所负责区段的起始索引，而 `block_indices` 指定了该区段内的索引范围。`valid_mask` 确保只处理 `num_elements` 范围内的索引，从而用 `tl.load` 安全地加载数据。接着应用 ELU 函数，根据数值是否为负来修改它们，最后用 `tl.store` 把结果写回内存。

当我们用 `triton.testing.Benchmark` 对生成的内核进行基准测试时，得到了如下性能：

![图片.png](assets/images/torch-compile-triton-kernel.png)

这个独立内核在较小的数据规模下甚至表现出比 `@torch.compile` 更好的性能，但这很可能只是 `torch.compile` 编译时间造成的假象。无论如何，请记住：与其从零开始，你可以从这类生成的内核出发，把精力集中在优化它的性能上，这能为你节省大量时间。

即便使用 Triton，有时我们也无法完全发挥设备的峰值性能，因为这门语言在处理底层细节（比如共享内存以及流式多处理器（SM）内部的调度）方面存在局限。Triton 的能力被限制在线程块以及线程块在 SM 之间的调度这一层。要获得更深层的控制，你就需要直接用 CUDA 实现内核，在那里你可以触及所有底层的细节。

下沉到 CUDA 之后，可以采用多种技术来提升内核的效率。这里我们只介绍其中几种：优化内存访问模式以降低延迟、用共享内存存放频繁访问的数据，以及管理线程的工作负载以尽量减少空闲时间。

在深入 CUDA 示例之前，先总结一下我们见过的、能让我们编写内核代码在 GPU 上执行指令的工具：

  1. Pytorch：简单但慢
  2. torch.compile：简单、快，但不够灵活
  3. triton：更难、更快，也更灵活
  4. CUDA：最难、最快，也最灵活（前提是你用得对）

我们来聊聊 CUDA 中最常用的技术之一：优化内存访问。GPU 中的全局内存（也就是上面那张图里容量最大的存储）与缓存相比延迟高、带宽低，这往往成为大多数应用的主要瓶颈。高效地从全局内存访问数据可以大幅提升性能。

#### 内存合并访问（Memory Coalescing）

要有效利用全局内存的带宽，就必须理解它的架构。在 CUDA 设备中，全局内存是用 DRAM 实现的。

内存合并访问利用了 DRAM 以突发（burst）方式交付数据的特性：每当一个内存地址被访问时，DRAM 会交付一段连续内存位置的数据。每次访问一个 DRAM 位置时，包含所请求位置在内的一段连续位置会被 DRAM 芯片中的多个传感器并行读出。读出之后，这些数据就可以作为一个突发快速传输给处理器。在 CUDA 中，合并访问正是利用这种突发行为来最大化内存访问效率：确保一个 warp 中的线程——32 个以锁步方式（SIMD）执行相同指令的线程——访问连续的内存位置。例如，如果线程 0 访问位置 M，线程 1 访问 M + 1，线程 2 访问 M + 2，依此类推，GPU 硬件就会把这些请求合并成一个针对 DRAM 突发的大而高效的访问请求，而不是逐个处理每次访问。

我们以矩阵乘法为例。一个简单直接的实现会让每个线程计算输出矩阵的一个元素，像这样：

```cpp
__global__ void matmul_naive(int M, int N, int K, const float *A, const float *B, float *C) {
    const uint x = blockIdx.x * blockDim.x + threadIdx.x;
    const uint y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < M && y < N) {
        float tmp = 0.0;
        for (int i = 0; i < K; ++i) {
            tmp += A[x * K + i] * B[i * N + y];
        }
        C[x * N + y] = tmp;
    }
}
```

这篇[精彩的博客文章](https://siboehm.com/articles/22/CUDA-MMM)中给出了该内核的一幅绝佳可视化图：

![图片.png](assets/images/memorycoalescing.png)

然而，当我们用 `ncu` 这样的工具对这个内核进行性能剖析时，就能看到一些问题，包括内存吞吐量低和未合并的内存访问。

![图片.png](assets/images/memorycoalescing2.png) ![图片.png](assets/images/memorycoalescing3.png)

原因在于，在这个内核中，同一个线程块里线程 ID 为 `(0, 0)` 和 `(1, 0)` 的两个线程（它们最终会落在同一个 warp 中）都会从矩阵 `B` 的同一列加载数据，但从矩阵 `A` 的不同行加载。由于矩阵元素按行主序存储（也就是说同一行的元素位于连续的内存地址中，如下图所示），在第一次迭代 `i = 0` 时，线程 `(0, 0)` 会加载 A_{0,0}，而线程 `(1, 0)` 会加载 A_{1,0}。这两个元素在内存中并不相邻，而且这种错位在每次迭代中都会存在，从而导致内存访问无法被合并。

![图片.png](assets/images/memorycoalescing4.png)

为了提升内核的性能，我们可以把坐标 `x` 和 `y` 的计算方式改成下面这样：

```cpp
const int x = blockIdx.x * BLOCKSIZE + (threadIdx.x / BLOCKSIZE);
const int y = blockIdx.y * BLOCKSIZE + (threadIdx.x % BLOCKSIZE);

if (x < M && y < N) {
float tmp = 0.0;
for (int i = 0; i < K; ++i) {
    tmp += A[x * K + i] * B[i * N + y];
}
C[x * N + y] = tmp;
}
```

我们不再使用二维线程块，而是改用一维线程块，并重新定义 `x` 和 `y` 的取值方式。在这种新方法中，同一个 warp 内的线程（它们的 `threadIdx.x` 值相近）会共享相同的 `x` 值，但拥有不同的 `y` 值。这意味着它们会加载矩阵 `A` 的同一行、矩阵 `B` 的不同列。这样一来，对于行主序存储的矩阵，内存访问就可以被合并了。

当我们对新的内核进行性能剖析时，会注意到关于未合并内存访问的警告消失了，而且 **GPU 的内存吞吐量提升了大约 10 倍**。

![图片.png](assets/images/memorycoalescing5.png)

我们还注意到内核的执行时间**缩短了 10 倍**！太棒了。

现在我们来介绍另一种你在文献中经常见到被提及的技术：**分块（tiling）**。

#### 分块（Tiling）

分块是一种利用_共享内存_来优化内存访问模式的技术。正如上面提到的，共享内存是一块小而快的存储，线程块内的所有线程都可以访问它。它让数据可以被多个线程复用，减少了反复从较慢的全局内存加载数据的需要。

以矩阵乘法为例，线程块中的每个线程可能都需要来自两个矩阵（比如 A 和 B）的元素。如果每个线程都独立地从全局内存加载自己需要的行和列，就会产生大量冗余加载，因为块内多个线程访问的数据是重叠的。相反，我们可以用分块技术，把 A 和 B 的一个块（或者说一个 tile）只加载进共享内存一次，让该线程块中的所有线程复用同一份共享数据。

在分块方法中，每次迭代都由线程块内的所有线程协作，把两个 tile——一个来自矩阵 A，另一个来自矩阵 B——加载进共享内存。具体来说，线程们加载矩阵 A 的一个 tile（大小为 `BLOCK_SIZE_M` × `BLOCK_SIZE_K`）和矩阵 B 的一个 tile（大小为 `BLOCK_SIZE_K` × `BLOCK_SIZE_N`）。一旦这些 tile 进入共享内存，线程们就在这些 tile 上执行矩阵乘法；由于所有必需的数据都能快速访问到，计算得以高效进行。tile 乘法的结果被存入一个保存中间结果的累加矩阵中。每次迭代之后，当前 tile 乘法的结果都会被加到这个累加矩阵上，如此继续，直到两个矩阵的所有 tile 都处理完毕。

![图片.png](assets/images/tiling.png)

来自 <https://cnugteren.github.io/tutorial/pages/page4.html>

我们来看看这份实现中你需要理解的关键部分：

```cpp
// Set pointers to the starting elements
A += blockRow * TILE_SIZE * K; // Start at row = blockRow, column = 0
B += blockCol * TILE_SIZE; // Start at row = 0, column = blockCol
C += blockRow * TILE_SIZE * N + blockCol * TILE_SIZE; // Start at row = blockRow, column = blockCol
float sum = 0.0;
// The outer loop moves through tiles of A (across columns) and B (down rows)
for (int tileIdx = 0; tileIdx < K; tileIdx += TILE_SIZE) {
sharedA[localRow * TILE_SIZE + localCol] = A[localRow * K + localCol];
sharedB[localRow * TILE_SIZE + localCol] = B[localRow * N + localCol];

// Ensure all threads in the block have completed data loading
__syncthreads();

// Shift pointers to the next tile
A += TILE_SIZE;
B += TILE_SIZE * N;

// Compute the partial dot product for this tile
for (int i = 0; i < TILE_SIZE; ++i) {
    sum += sharedA[localRow * TILE_SIZE + i] * sharedB[i * TILE_SIZE + localCol];
}
// Synchronize again to prevent any thread from loading new data
// into shared memory before others have completed their calculations
__syncthreads();
}
C[localRow * N + localCol] = sum;
```

每个线程首先从**矩阵 A** 和**矩阵 B** 中各加载一个元素到共享内存。在这种情形下，实现合并内存访问很简单：只要把 `threadIdx.x` 用作**局部列索引（localCol）**，同一个 warp 内的线程就会访问两个矩阵中相邻的元素。当块内每个线程都把自己的元素加载进共享内存之后（通过调用 `__syncthreads()` 来保证），它们就开始计算这两个 tile 的点积。当线程们遍历完所有 tile——对**矩阵 A** 沿水平方向、对**矩阵 B** 沿垂直方向——最终的求和结果就被存到**矩阵 C** 的对应位置。

用 ncu 对这个内核做基准测试时，我们注意到内存吞吐量提升到了 410 Gb / s，内核执行时间缩短了约 43%，达到了约 6.6 TFLOPs（每秒万亿次浮点运算）的性能。

#### 线程粗化（Thread Coarsening）

分块技术显著提升了我们内核的性能。然而，当我们分析 warp 状态（它量化了在每种状态上花费了多少周期）时，观察到如下情况：

![图片.png](assets/images/threadcoarsening.png)

这些晦涩的状态名称的含义可以在 [NVidia 的性能剖析指南](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html#metrics-reference)中的 **Warp Stall Reasons**（warp 停顿原因）一节找到。在那里我们可以读到：

_`"smsp__pcsamp_warps_issue_stalled_mio_throttle`：warp 因等待 MIO（内存输入/输出）指令队列不满而停顿。当 MIO 流水线被极度占用时，这种停顿原因的比例会很高；MIO 流水线包括特殊数学指令、动态分支以及共享内存指令。如果停顿是由共享内存访问引起的，尝试使用更少但更宽的加载可以减轻流水线压力。"_

看来 warp 是在停顿等待共享内存访问返回！要解决这个问题，我们可以采用一种叫**线程粗化**的技术，即把多个线程合并成一个粗化后的线程。这将显著减少共享内存访问，因为每个粗化后的线程可以处理多个输出元素。

最后我们再简要谈谈编写或改进自定义内核时的另一个重要考量：**最小化控制流分歧（Minimizing Control Divergence）**。

#### 最小化控制流分歧（Control Divergence）

流式多处理器（Streaming Multiprocessor，SM）的设计初衷，是按照单指令多数据
（Single Instruction, Multiple Data，SIMD）模型来执行一个 warp 中的所有线程。
这意味着在任意时刻，一条指令会被取出并同时为 warp 内的所有线程执行。当一个
warp 被执行时，其中的线程处理数据的不同片段，但遵循同一条指令——「单指令、
多数据」的名字正是由此而来。SIMD 的主要优势在于效率：负责取指和指令分发的
控制硬件由多个执行单元共享。这种设计把控制功能相关的硬件开销降到最低，让更
大比例的硬件可以专注于提升算术吞吐量。

当同一个 warp 内的线程走上不同的执行路径时，就会发生控制流分歧
（control divergence）。举个例子，如果一个条件语句（比如 `if` 语句）导致
一部分线程执行某个代码块，而另一部分线程执行另一个代码块，那么 warp 就必须
把这些执行串行化，结果就是一部分线程闲置着等待其他线程完成。为了最小化控制
流分歧，我们在设计内核（kernel）时需要确保同一个 warp 内的线程走相同的执行
路径。可以通过重构代码来减少分支、使用能保证所有线程走相似执行路径的数据
结构，或者采用谓词化（predication）之类的技巧来做到这一点。

* * *

我们已经介绍了编写自定义内核、提升 GPU 操作性能并降低其显存占用时的一些主要
考量。但在进入一个真实示例之前，还有一个重要概念要讲，那就是「融合内核」。

### 融合内核（Fused Kernels）

前面我们已经多次提到，GPU 和 CPU 的操作可以是异步的。特别是，CPU 上的主机
代码可以用非阻塞的方式向 GPU 调度工作负载。

非阻塞对于重叠通信与计算很有用——这一点我们在旅途中已经见过很多次了——但它
还可以推广到一个更一般的思路：不惜一切代价避免在主机与 GPU 内核命令之间来回
往返。

这个思路在 [Horace He](https://horace.io/brrr_intro.html) 的这几张示意图中得到了精彩的展示：

![image.png](assets/images/fused_kernels1.png)

一连串内核需要在全局内存与计算单元之间来回搬运数据

![image.png](assets/images/fused_kernels2.png)

与其把我们的三角形送回全局内存、只是为了再把它读回来，不如一口气把所有操作
全部做完。

怎样才能避免这种来回往返呢？最好的办法就是让我们的 GPU 尽可能地「自主」。
具体做法是把尽可能多的连续计算操作打包进同一个内核里让 GPU 运行，这就是所谓
的「融合内核（Fused Kernel）」。

对于一连串逐点（point-like）操作——它们在每个输入 token 上彼此独立地执行——
融合内核写起来尤其高效且简单。在这种情况下，把算好的值搬回全局内存，然后再
把它们搬进 SM 的存储、启动一个新内核，完全没有必要。把所有值都留在本地，直到
这一连串计算全部完成，效率要高得多。

在 Transformer 模型中，有很多地方可以应用这种「融合」思路：每当遇到一连串
逐点操作时都可以，比如层归一化（Layer norm）中涉及的计算。

现在，我们已经具备了欣赏一件真正的内核工程杰作所需的全部知识：**_Flash Attention_**

### Flash Attention 1-3

Flash attention 由 [Tri Dao](https://tridao.me) 提出，其思路是通过编写自定义 CUDA 内核来优化注意力计算，让它既快得*多*、又更省显存。Flash Attention 背后的想法是高效利用 GPU 的各级存储，避免过度依赖其中最慢的那一级：GPU 的全局内存。

注意，GPU 的全局内存有个容易让人困惑的名字——「高带宽显存」，即 HBM
（High Bandwidth Memory）🫠

注意力机制的一个基础实现需要在存储与计算单元之间进行大量传输。它要求把 S 和
P 矩阵物化（materialize）到 HBM 中，这意味着计算结果需要先送到 HBM，然后再
搬回 SRAM（片上静态存储）进行下一步计算：

![image.png](assets/images/flashattn.png)

由于 HBM 的带宽低得多，这在注意力计算中引入了严重的瓶颈。我们能做得更好吗？
Tri Dao 说：能！

关键要素是把 S 矩阵切成能装进 SM 较小的共享内存里的小块来计算。但我们还能做得
更好：干脆完全不物化那个巨大的 S 矩阵，只保留计算 softmax 归一化因子所需的
统计量。这样我们就可以在 SRAM 中一次性直接算出 O 的一部分，而不必来回搬运
中间结果。如此一来，我们不仅用上了共享内存，还解除了物化模型中最大的激活矩阵
之一（在长上下文场景下）——也就是注意力矩阵——所带来的显存瓶颈。

![image.png](assets/images/flashattn2.png)

来源：FlashAttention 论文

Flash attention 的思路一举解决了模型训练中的太多瓶颈，以至于它迅速成为所有
Transformer 执行注意力计算的默认方式：

  * 通过避免物化 S 矩阵，我们**降低了注意力的显存负担**
  * 我们还大幅消除了**朴素实现中注意力 $O(S^2)$ 开销带来的影响**

结果就是，各种线性注意力变体以及次二次复杂度的注意力近似方法——它们在
Transformer 架构问世后不久就被提了出来——大多被搁置一旁，让位给了这个精确
且快速的 flash attention 实现与机制。

在 Flash-attention 1 之后，同一个实验室又接连发布了两个改进版本：
Flash-attention 2 和 3。相比 Flash-attention 1，Flash-attention 2 和 3 的改进
更多不在于注意力机制本身，而在于把底层实现更贴合 GPU 进行定制：（1）尽可能
减少非矩阵乘法操作的数量；（2）仔细地在 warp 和线程块之间划分工作负载
（Flash Attention 2），以及针对最新的 Hopper（H100）架构上的 FP8 与
Tensor Core 支持进行精细优化（Flash Attention 3）。

Flash attention 对哪些注意力模式能被加速施加了一些限制。可以看看 [FlexAttention](https://pytorch.org/blog/flexattention/)，它是一个既快_又_灵活的变体。

Flash-Attention 是一次大师级的示范，展示了当你把当前 GPU 加速器内部的
存储/计算设计纳入考量时，能带来何等突破性的改进。

* * *

到目前为止，本节「操作融合」中介绍的技术都要求我们修改建模代码，并为某些操作
编写自定义内核，以加速训练。

在这趟深入计算操作本身的底层之旅的最后一节里，我们将看看一系列与建模代码无关、
可用于任何模型的方法。它们的应用如此广泛，已经成为业界的标准：**混合精度训练
（Mixed Precision Training）**！

### 混合精度训练（Mixed Precision Training）

在本书的多个章节里，我们都谈到过更低精度的格式，以及它们对存储激活值、参数和
优化器状态的显存需求的影响。现在是时候更深入地研究这些格式的细节，更好地理解
它们的取舍、优势与局限了。

混合精度训练，顾名思义，就是在训练时混用不同的精度。PyTorch 张量的默认数值
精度是单精度浮点格式，也叫 FP32 或 float32，意味着存储的每个数占用 32 位、
即 4 字节。用来表示一个数的这些位被分成 3 部分：

  * 符号位（Sign）：第一位决定这个数是正还是负
  * 尾数（Mantissa）：决定一个数的有效数字
  * 指数（Exponent）：控制这个数的量级

![sign-mantissa-exponent.svg](assets/images/sign-mantissa-exponent.svg)

浮点数的原理可以很容易地通过回忆科学计数法来理解，例如 - 5.734 \times 10^{7}：
最前面是符号，接着是尾数和指数。这样一来，我们就能以一种自适应的精度表示跨越
极宽量级范围的数。虽然 float32 是默认格式，PyTorch 中还提供了一系列其他浮点
格式：

**格式** | **总位数** | **符号位** | **指数** | **尾数**  
---|---|---|---|---  
float32 | 32 | 1 | 8 | 23  
float16 | 16 | 1 | 5 | 10  
bfloat16 | 16 | 1 | 8 | 7  
float8 (e4m3) | 8 | 1 | 4 | 3  
float8 (e5m2) | 8 | 1 | 5 | 2  

注：你可能会好奇 bfloat16 里的「b」是从哪儿来的。这个格式是在 Google Brain
开发的，所以「b」代表「brain」。

减少总位数是有代价的（这里也没有免费的午餐），但我们可以在「怎么付这个代价」
上做一些选择：要么在尾数上多牺牲几位，要么在指数上多牺牲几位。正因如此，才存在
两种 float8 格式，按指数和尾数的位数命名，让我们可以灵活选择最合适的格式。
我们可以看看每种格式能表示的数值范围：

![image.png](assets/images/mixedprecision.png)

可以看到，float32 横跨 80 个数量级，float16 牺牲了大量范围，而 bfloat16 则
保留了完整的范围。两种 float8 格式把范围缩得更小，其中 e5m2 能保住 float16
的范围，而 e4m3 的范围更小。

为什么有的格式能保住范围而有的不行？我们来研究一下分辨率：在 1 和 2 之间画出
10,000 个点，每个点都会被舍入到各格式中最接近的可表示数：

![image.png](assets/images/mixedprecision_2.png)

从这里可以看到，bfloat16 相比 float16 保住了 float32 的范围，但代价是牺牲了
更多精度。到了 float8，情况就更加严峻了：在 1 到 2 这个区间上，e4m3 只能表示
7 个数，而 e5m2 只能表示 3 个。

衡量一种格式分辨率的常用指标是 epsilon：1.00 之后第一个可表示的数。可以看到，
对 float32 格式来说 10^{-4} 是一个上界（实际上是 1.19^{-7}）。float16 大约是
10^{-3}，而 bfloat 还要再高 10 倍。

混合精度训练的想法，就是使用其中一些更低精度的格式，同时保持全精度训练的
效果。

事实证明，我们**不能**完全抛弃 float32，通常仍需把某些部分保持在全精度。这也
正是低精度训练通常被称为**_混合精度_**训练的原因。

现在，让我们先看看用 16 位精度训练模型，然后再看能不能更进一步，一路降到
8 位。

#### FP16 与 BF16 训练

很不幸，简单粗暴地把所有张量和操作都切换到 float16 是行不通的，结果通常是
损失发散。不过，最初的混合精度训练论文提出了三个技巧，让训练效果能追平
float32：

  1. **权重的 FP32 副本**：float16 权重有两个潜在问题。训练过程中，一些权重可能变得非常小，从而被舍入为 0。而即便权重本身并不接近零，如果更新量非常小，量级上的差异也可能导致权重在加法过程中下溢（underflow）。一旦权重变成零，它们在整个后续训练中都会保持为 0，因为再也没有梯度信号传过来了。
  2. **损失缩放（Loss scaling）**：梯度也有类似的问题——梯度往往远小于 1，因此有下溢的风险。一个简单却有效的策略是：在反向传播之前对损失进行缩放，在反向传播之后再把梯度缩放回来。这保证了反向传播过程中不会发生下溢，而且由于我们在进一步处理梯度（例如裁剪）和执行优化器步骤之前就已经把缩放还原了，所以缩放不会影响训练。
  3. **累加（Accumulation）**：最后，当以 16 位精度执行某些算术操作（比如求平均或求和）时，我们也可能遇到下溢或上溢（overflow）。解决方案是在操作过程中用 float32 累加中间结果，只在最后把最终结果转换回 16 位精度。

有了这些技术，我们就能获得稳定的训练，同时受益于更快的低精度算术运算带来的
更高吞吐量。自然地，作为一位好奇的读者——而且到现在已经有点沉迷于榨干吞吐量
了——你可能会问：我们能不能比 16 位精度走得更远、更快？

也许可以！

#### FP8 预训练

即便我们把通信与计算重叠得完美无缺，最终也总会撞上硬件本身底层的理论 FLOPS
上限，也就是硬件上每个单独操作的执行效率。这正是数值精度变得至关重要的地方。
例如，在 NVIDIA 的 H100 GPU 上，FP8 矩阵乘法（GEMM 操作）的理论 FLOPS 是
bfloat16 的两倍，这让更低精度的训练成为一条颇具吸引力的进一步优化路径。

近期的研究——包括 FP8-LM、torchao 和 DeepSeek-V3——已经展示了 FP8 训练在
大规模模型上的潜力。不过，FP8 预训练也带来了一个重大挑战：稳定性。在更低的
精度下，数值不稳定性常常导致损失发散，使得训练很难达到更高精度训练的准确度。

我们知道，对于固定的模型规模，学习率越高，不稳定性就越严重，这让 FP8 预训练
尤其棘手。

下面是一个 FP8 训练中典型的发散损失曲线的例子：

> 📊 交互图表（fp8_training_loss_curves）：请打开同目录的 `ultrascale-playbook-zh.html` 查看与操作。

首个成功的、公开的超大规模 FP8 混合精度训练来自 DeepSeek-V3。作者们仔细分析
了前向传播（Fprop）以及激活值反向传播（Dgrad）和权重反向传播（Wgrad）中的
每一个操作。与 BF16 混合精度训练类似，一些聚合运算和主权重（FP32 权重副本，
master weights）保持在更高精度，而操作本身则以 FP8 执行。

![image.png](assets/images/fp8_diagram.png)

为了从高精度（如 FP32 或 BF16）切换到范围更小的低精度（如 FP16 或 FP8），
我们需要对激活值的范围做归一化，例如计算它们的绝对值最大值。DeepSeek-V3
进一步引入了一种特定的量化方案，按分块（tile）归一化范围：输入/激活值采用
1x128 的分块，权重和缩放因子采用 128x128 的分块。这使得归一化受激活值中离群值
的影响更小。他们还提出了不少额外的技巧来进一步降低显存和通信开销，你可以在
DeepSeek-V3 技术报告的 3.3 节中跟进这些细节。

下面总结了几种已知的 FP8 训练方案：

|  | GEMM 精度 | 主模型权重 | 累加梯度 | 模型权重 | 梯度 | 优化器状态 | 总显存 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| BF16 加 FP32 混合精度基线 | BF16 | FP32 | FP32 | BF16 | BF16 | FP32 + FP32 | 4 + 4 + 2 + 2 + 4 + 4 = 20 字节 |
| 同上但不用 FP32 梯度累加 | BF16 | FP32 | n/a | BF16 | BF16 | FP32 + FP32 | 4 + 2 + 2 + 4 + 4 = 16 字节（减少 20%） |
| Transformer Engine | FP8 | n/a | n/a | FP32 | FP32 | FP32 + FP32 | 4 + 4 + 4 + 4 = 16 字节（减少 20%） |
| FP8-LM 的 O3 级别 | FP8 | FP16 | FP16 | FP8 | FP8 | FP8 + FP16 | 2 + 2 + 1 + 1 + 1 + 2 = 9 字节（55%） |
| DeepSeek-V3 | FP8 | FP32 | FP32 | FP8 | BF16 | BF16 + BF16 | 4 + 4 + 1 + 2 + 2 + 2 = 15（25%） |
| nanotron 的 FP8 | FP8 | BF16 | FP32 | FP8 | FP8 | FP8 + FP8 | 2 + 4 + 1 + 1 + 1 + 1 = 10 字节（50%） |
  
总的来说，截至 2025 年初，FP8 仍是一项实验性技术，各种方法还在不断演进。鉴于
它的收益显而易见，它很可能会成为标准，并很快取代 bf16 混合精度。想跟进 FP8
训练技术的开源实现，请前往 nanotron 在[这个 PR](https://github.com/huggingface/nanotron/pull/70) 中的实现。

再把目光投向更远的未来：NVIDIA 的下一代芯片 Blackwell [已经宣布](https://www.nvidia.com/en-us/data-center/technologies/blackwell-architecture)将支持 FP4 训练，进一步加速训练，但毫无疑问也会带来新的训练稳定性挑战。

* * *

这最后一节为我们的漫长旅程画上了句号——这趟旅程带我们穿越了在数十到数千块
GPU 上进行快速、大规模模型训练的国度。是时候让我们的 GPU 集群慢慢歇下来了，
退后一步，总结一路上学到的一切。

## 结论

恭喜你，亲爱的读者，你读到最后了！我们完成了一段相当精彩的旅程：从理解如何在单张 GPU 上训练一个简单模型开始，一路走到掌握在数千张 GPU 上高效训练 Llama-405B 和 DeepSeek-V3 这类大规模语言模型所需的各种复杂技术。现在，你已经可以（相对）轻松地读懂像 Llama-3 的 4D 并行配置这样的示意图了：

![图片](assets/images/conclusion_llama3_parallelism.png)

*图 5：4D 并行示意图。GPU 按 [TP, CP, PP, DP] 的顺序划分进各并行组，其中 DP 指 FSDP。本例中 16 块 GPU 的组大小为 [TP]=2、[CP]=2、[PP]=2、[DP]=2。一块 GPU 在 4D 并行中的位置用向量 [D₁, D₂, D₃, D₄] 表示，其中 Dᵢ 是第 i 个并行维度上的索引。本例中 GPU0 [TP0, CP0, PP0, DP0] 与 GPU1 [TP1, CP0, PP0, DP0] 在同一 TP 组，GPU0 与 GPU2 在同一 CP 组，GPU0 与 GPU4 在同一 PP 组，GPU0 与 GPU8 在同一 DP 组。（图内英文为原版图片自带，此段为中文图注。）*

编排大规模 GPU 集群来高效训练 LLM 绝非易事。我们学习了如何优化 GPU 之间的计算与通信，让它们始终保持最高利用率。这包括为给定的模型和集群规模选择合适的并行化策略、尽可能让通信与计算重叠，以及编写考虑硬件布局的自定义 kernel，从而在 GPU 上以尽可能快的速度执行某个操作。

你可能仍然觉得这些知识有点小众，只与预训练 LLM 的那一小群人有关。从历史上看，这或许没错，但随着 [AI 开发者社区](https://huggingface.co)和模型规模都在快速增长，将分布式技术用于推理、微调和训练的人群也在呈指数级扩大，分布式训练环境正变得越来越普遍。因此，深入钻研分布式相关的一切，可能正当其时。

这是一段漫长的学习旅程，但不仅仅是对你而言！在 GPU 集群上运行数千次基准测试比我们预想的更具挑战性，我们也想分享一些我们自己学习经历中的亮点。

### 那么，下一步是什么？

你现在已经对分布式训练的主要概念有了很好的整体认识，但与此同时，对于其中的许多工具和技术，我们也只是浅尝辄止。深入钻研一个主题的方式有很多，这里是我们推荐的一些步骤：

  * 仔细阅读一些里程碑式的或最新的论文。你可以在参考文献部分找到一份非常详尽的、最具影响力的论文、博客文章和书籍清单。
  * 从零开始，亲手实现一个算法。通常只有当你自己实现过之后，你才会真正吃透一个方法。
  * 深入一个被广泛使用的框架并开始贡献：修复 bug、回答 issue，或者实现一个新特性。这是进入任何机器学习领域的最佳途径！

我们希望这本书能帮助你入门分布式训练，也期待你在 GPU 集群的嗡鸣声中，训练出下一代出色的模型！

* * *

**最后再说一句**，献给我们最早的一批读者。我们对这部作品非常满意，因此决定限量印制一批实体书，作为礼物送给我们最早的读者。

如果你是前 50 位在下方填写电子邮箱地址的人之一，我们会在今年晚些时候联系你，待我们把内容排版成印刷版之后，给你寄一本真正的实体书。

我们预计这本书大约 100-150 页，内容与这篇博文相同，但我们也可能根据作为印刷品的实际需要，决定对其进行删减或扩充。

要获得你的实体书，请在下面的 [google 表单](https://forms.gle/e1GkAShUCtgcwnne8)中填写你的电子邮箱地址。

无论你是我们最早的一批读者，还是很久之后才读到这篇博文，我们都非常高兴看到你喜欢这次知识分享。愿开源与开放科学的力量永远与你同在。

### 致谢

我们感谢 [Elie](https://huggingface.co/eliebak) 进行了细致的审阅，并使用 NotebookLM 制作了音频内容。特别感谢 [Hynek](https://huggingface.co/hynky) 对前端性能的优化。我们还要感谢 [Simon](https://huggingface.co/sbrandeis) 解决了 hub 上的一些问题。

### 讨论页面

如果你想讨论这篇博文的内容、提出问题、建议修改，或者只是打个招呼，请在[讨论页面](https://huggingface.co/spaces/nanotron/ultrascale-playbook/discussions)开一个帖子。

## 参考文献

### LLM 扩展的里程碑论文

[**Megatron-LM**](https://arxiv.org/abs/1909.08053)

提出了张量并行（TP）以及用于训练大语言模型的高效模型并行技术。

[**Megatron-Turing NLG 530B**](https://developer.nvidia.com/blog/using-deepspeed-and-megatron-to-train-megatron-turing-nlg-530b-the-worlds-largest-and-most-powerful-generative-language-model/)

介绍了结合 DeepSpeed 和 Megatron-LM 框架训练一个 530B 参数模型的过程。

[**PaLM**](https://arxiv.org/abs/2204.02311)

介绍了 Google 的 Pathways 语言模型，展示了其在数百项语言任务上的强大表现和推理能力。

[**Gemini**](https://arxiv.org/abs/2312.11805)

展示了 Google 的多模态模型架构，能够处理文本、图像、音频和视频输入。

[**Llama 3**](https://arxiv.org/abs/2407.21783)

The Llama 3 Herd of Models（Llama 3 模型家族）。

[**DeepSeek-V3**](https://arxiv.org/abs/2412.19437v1)

DeepSeek 关于 DeepSeek-V3 模型架构与训练的报告。

### 训练框架

[**Nanotron**](https://github.com/huggingface/nanotron)

我们用于训练大语言模型的框架，支持多种并行策略。

[**Megatron-LM**](https://github.com/NVIDIA/Megatron-LM)

NVIDIA 用于训练大语言模型的框架，支持多种并行策略。

[**DeepSpeed**](https://www.deepspeed.ai/)

Microsoft 的深度学习优化库，提供 ZeRO 优化的各个阶段以及多种并行策略。

[**FairScale**](https://github.com/facebookresearch/fairscale/tree/main)

面向大规模训练的 PyTorch 扩展库，提供多种并行与优化技术。

[**ColossalAI**](https://colossalai.org/)

集成多种优化技术的大规模模型训练系统。

[**torchtitan**](https://github.com/pytorch/torchtitan)

用于大模型训练的 PyTorch 原生库。

[**GPT-NeoX**](https://github.com/EleutherAI/gpt-neox)

EleutherAI 用于训练大语言模型的框架，曾用于训练 GPT-NeoX-20B。

[**LitGPT**](https://github.com/Lightning-AI/litgpt)

Lightning AI 对最先进开源 LLM 的实现，注重可复现性。

[**DiLoco**](https://github.com/PrimeIntellect-ai/OpenDiLoCo)

使用 DiLoCo 跨计算集群训练语言模型。

[**torchgpipe**](https://github.com/kakaobrain/torchgpipe)

GPipe 的 PyTorch 实现。

[**OSLO**](https://github.com/EleutherAI/oslo)

OSLO: Open Source for Large-scale Optimization（面向大规模优化的开源项目）。

### 调试

[**Speed profiling**](https://pytorch.org/tutorials/recipes/recipes/profiler_recipe.html)

PyTorch 官方教程，介绍如何使用 profiler 分析模型性能和瓶颈。

[**Memory profiling**](https://pytorch.org/blog/understanding-gpu-memory-1/)

理解和优化 PyTorch 中 GPU 显存使用的全面指南。

[**Memory profiling walkthrough on a simple example**](https://huggingface.co/blog/train_memory)

通过简单示例可视化并理解 PyTorch 中的 GPU 显存。

[**TensorBoard Profiler Tutorial**](https://pytorch.org/tutorials/intermediate/tensorboard_profiler_tutorial.html)

针对 PyTorch 模型使用 TensorBoard 性能分析工具的指南。

### 分布式技术

[**Data parallelism**](https://siboehm.com/articles/22/data-parallel-training)

对深度学习中数据并行（DP）训练的全面讲解。

[**ZeRO**](https://arxiv.org/abs/1910.02054)

提出了零冗余优化器（Zero Redundancy Optimizer），通过显存优化来训练大模型。

[**FSDP**](https://arxiv.org/abs/2304.11277)

PyTorch 中完全分片数据并行（Fully Sharded Data Parallel）训练的实现。

[**Tensor and Sequence Parallelism + Selective Recomputation**](https://arxiv.org/abs/2205.05198)

结合不同并行策略、实现高效大规模模型训练的进阶技术。

[**Pipeline parallelism**](https://developer.nvidia.com/blog/scaling-language-model-training-to-a-trillion-parameters-using-megatron/#pipeline_parallelism)

NVIDIA 关于为大模型训练实现流水线并行（PP）的指南。

[**Breadth first Pipeline Parallelism**](https://arxiv.org/abs/2211.05953)

包含对 PP 调度策略的广泛讨论。

[**All-reduce**](https://andrew.gibiansky.com/blog/machine-learning/baidu-allreduce/)

对分布式训练中使用的环形 all-reduce 算法的详细讲解。

[**Ring-flash-attention**](https://github.com/zhuzilin/ring-flash-attention)

将环形注意力机制与 flash attention 相结合以实现高效训练的实现。

[**Ring attention tutorial**](https://coconut-mode.com/posts/ring-attention/)

讲解环形注意力（ring attention）概念与实现的教程。

[**ZeRO and 3D**](https://www.deepspeed.ai/tutorials/large-models-w-deepspeed/#understanding-performance-tradeoff-between-zero-and-3d-parallelism)

DeepSpeed 关于理解 ZeRO 与 3D 并行策略之间权衡的指南。

[**Mixed precision training**](https://arxiv.org/abs/1710.03740)

提出了深度学习模型的混合精度训练技术。

[**Visualizing 6D Mesh Parallelism**](https://main-horse.github.io/posts/visualizing-6d/)

讲解 6D 并行网格中涉及的集合通信。

### 硬件

[**Fire-Flyer - a 10,000 PCI chips cluster**](https://www.arxiv.org/abs/2408.14158)

DeepSeek 关于设计一个包含 1 万张 PCI GPU 的集群的报告。

[**Meta's 24k H100 Pods**](https://engineering.fb.com/2024/03/12/data-center-engineering/building-metas-genai-infrastructure/)

Meta 对其基于 NVIDIA H100 GPU 构建的大规模 AI 基础设施的详细概述。

[**Semianalysis - 100k H100 cluster**](https://www.semianalysis.com/p/100000-h100-clusters-power-network)

对大规模 H100 GPU 集群及其对 AI 基础设施影响的分析。

[**Modal GPU Glossary**](https://modal.com/gpu-glossary/readme)

写给人看的 CUDA 文档。

### 其他

[**Stas Bekman's Handbook**](https://github.com/stas00/ml-engineering)

涵盖 LLM 训练各个方面内容的综合手册。

[**Bloom training chronicles**](https://github.com/bigscience-workshop/bigscience/blob/master/train/tr11-176B-ml/chronicles.md)

对 BLOOM 模型训练过程及其挑战的详细记录。

[**OPT logbook**](https://github.com/facebookresearch/metaseq/blob/main/projects/OPT/chronicles/OPT175B_Logbook.pdf)

Meta 记录 OPT-175B 模型训练过程的详细日志。

[**Harm's law for training smol models longer**](https://www.harmdevries.com/post/model-size-vs-compute-overhead/)

对模型规模与训练开销之间关系的研究。

[**Harm's blog for long context**](https://www.harmdevries.com/post/context-length/)

从数据和训练成本角度对长上下文训练的研究。

[**GPU Mode**](https://www.youtube.com/@GPUMODE/videos)

一个 GPU 读书会与社区。

[**EleutherAI Youtube channel**](https://youtube.com/playlist?list=PLvtrkEledFjqOLuDB_9FWL3dgivYqc6-3&si=fKWPotx8BflLAUkf)

机器学习可扩展性与性能读书会（ML Scalability & Performance Reading Group）。

[**Google Jax Scaling book**](https://jax-ml.github.io/scaling-book/)

How to Scale Your Model（如何扩展你的模型）。

[**@fvsmassa & @TimDarcet FSDP**](https://github.com/facebookresearch/capi/blob/main/fsdp.py)

约 500 行代码的独立 FSDP 实现。

[**thonking.ai**](https://www.thonking.ai/)

Horace He 的部分博客文章——Making GPUs go BRRR..（让 GPU 火力全开……）。

[**Aleksa's ELI5 Flash Attention**](https://gordicaleksa.medium.com/eli5-flash-attention-5c44017022ad)

对 Flash Attention 的通俗讲解。

[**TunibAI's 3D parallelism tutorial**](https://github.com/tunib-ai/large-scale-lm-tutorials)

基于 PyTorch 的大规模语言建模教程。

## 附录

### A0：并行编程速成课

在整篇博文中，我们把 LLM 训练从一块 GPU 扩展到数百块 GPU。这就需要在所有机器之间通信并同步权重、梯度和数据。有一组分布式模式恰好能实现这一点，它们被称为**_集合操作（collective operations）_**。在本节中，我们会对 _Broadcast、AllReduce、Scatter_ 等所有操作做一个小小的速成课。让我们开始吧！

一般的设定是：我们有若干独立的节点，它们可以是 CPU 核心、GPU 或计算节点。每个节点执行一些计算，然后我们希望把计算结果或其中的一部分传递给其他节点，用于下一个计算步骤（t+1）。

![图片](assets/images/a0_general.png)

也许我们需要把某个节点的结果发送给所有其他节点，或者需要把每个节点的中间结果求和以得到总体结果。通常会有一个地位特殊的节点扮演核心角色，这里用 `root`（根进程）表示，它是某些操作的目标或来源。让我们从最简单的原语（primitive）之一开始：广播（broadcast）操作。

#### 广播（Broadcast）

一种非常常见的模式是：你在节点 1 上有一些数据，想把它分享给所有其他节点，好让它们用这些数据做计算。广播（Broadcast）操作做的正是这件事：

![图片](assets/images/a0_broadcast.png)

PyTorch 原生提供了集合通信（collective communication）操作，所以我们可以轻松写一个小例子来演示广播是如何工作的。我们首先需要用 `dist.initi_process_group` 初始化一个进程组，它会设置通信后端（我们稍后会讲 NCCL），确定有多少个工作进程（也就是节点），并给每个进程分配一个 rank（进程编号）（可以用 `dist.get_rank` 获取）。最后，它会在各工作进程之间建立连接。

为了展示 `dist.broadcast` 操作，我们在 `rank=0` 上创建一个非零值的张量，在其他工作进程上创建全零张量。然后用 `dist.broadcast(tensor, src=0)` 把 `rank=0` 的张量分发给所有其他 rank：

```python
import torch
import torch.distributed as dist

def init_process():
    dist.init_process_group(backend='nccl')
    torch.cuda.set_device(dist.get_rank())

def example_broadcast():
    if dist.get_rank() == 0:
        tensor = torch.tensor([1, 2, 3, 4, 5], dtype=torch.float32).cuda()
    else:
        tensor = torch.zeros(5, dtype=torch.float32).cuda()
    print(f"Before broadcast on rank {dist.get_rank()}: {tensor}")
    dist.broadcast(tensor, src=0)
    print(f"After broadcast on rank {dist.get_rank()}: {tensor}")

init_process()
example_broadcats()
```

你可以用 `torchrun --nproc_per_node=3 dist_op.py` 运行上面的脚本（这需要 3 块 GPU，或者相应地修改 `nproc_per_node`），你应该会看到如下输出：

```python
Before broadcast on rank 0: tensor([1., 2., 3., 4., 5.], device='cuda:0')
Before broadcast on rank 1: tensor([0., 0., 0., 0., 0.], device='cuda:1')
Before broadcast on rank 2: tensor([0., 0., 0., 0., 0.], device='cuda:2')

After broadcast on rank 0: tensor([1., 2., 3., 4., 5.], device='cuda:0')
After broadcast on rank 1: tensor([1., 2., 3., 4., 5.], device='cuda:1')
After broadcast on rank 2: tensor([1., 2., 3., 4., 5.], device='cuda:2')
```

太好了，看起来一切符合预期。注意，各 rank 的消息打印顺序可能是乱的，因为我们无法控制哪条 print 语句先执行（这里为了便于阅读做了排序）。现在让我们继续看归约（Reduce）与全归约（AllReduce）模式！

#### 归约与全归约（Reduce & AllReduce）

归约（Reduce）模式是分布式数据处理中最基础的模式之一。它的想法是：你想通过一个函数 `f()` 把每个节点上的数据合并起来，这个函数可以是求和或求平均等。在 Reduce 范式中，结果只发送给根节点；而在 AllReduce 的情形下，结果会被广播给所有节点：

![图片](assets/images/a0_reduce_allreduce.png)

当然，并不存在什么能凭空执行这一操作的"飞在天上的魔法"节点——一般来说，每个节点在环形或树形的节点结构中完成一部分计算。举个简单的例子：假设我们需要对每个节点上的数字求和，而节点以环形（ring）方式相连。第一个节点把自己的数字发给邻居，邻居把自己的数字加到收到的数字上，再转发给下一个邻居。沿着节点环走完一圈后，第一个节点就会收到总和。

下面是运行一个简单 Reduce 操作对张量求和的代码，我们用 `op=dist.ReduceOp.SUM` 指定要使用的操作（关于支持的操作，可以在 [PyTorch 文档](https://pytorch.org/docs/stable/distributed.html#torch.distributed.ReduceOp)中找到更多信息）：

```python
def example_reduce():
    tensor = torch.tensor([dist.get_rank() + 1] * 5, dtype=torch.float32).cuda()
    print(f"Before reduce on rank {dist.get_rank()}: {tensor}")
    dist.reduce(tensor, dst=0, op=dist.ReduceOp.SUM)
    print(f"After reduce on rank {rank}: {tensor}")

init_process()
example_reduce()
```

注意，在 Reduce 操作中，只有 `dst` 节点上的张量会被更新：

```python
Before reduce on rank 0: tensor([1., 1., 1., 1., 1.], device='cuda:0')
Before reduce on rank 1: tensor([2., 2., 2., 2., 2.], device='cuda:1')
Before reduce on rank 2: tensor([3., 3., 3., 3., 3.], device='cuda:2')

After reduce on rank 0: tensor([6., 6., 6., 6., 6.], device='cuda:0')
After reduce on rank 1: tensor([2., 2., 2., 2., 2.], device='cuda:1')
After reduce on rank 2: tensor([3., 3., 3., 3., 3.], device='cuda:2')
```

类似地，我们可以执行 AllReduce（这种情况下不需要指定目标节点）：

```python
def example_all_reduce():
    tensor = torch.tensor([dist.get_rank() + 1] * 5, dtype=torch.float32).cuda()
    print(f"Before all_reduce on rank {dist.get_rank()}: {tensor}")
    dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
    print(f"After all_reduce on rank {dist.get_rank()}: {tensor}")

init_process()
example_all_reduce()
```

这种情况下，所有节点上都能拿到结果：

```python
Before all_reduce on rank 0: tensor([1., 1., 1., 1., 1.], device='cuda:0')
Before all_reduce on rank 1: tensor([2., 2., 2., 2., 2.], device='cuda:1')
Before all_reduce on rank 2: tensor([3., 3., 3., 3., 3.], device='cuda:2')

After all_reduce on rank 0: tensor([6., 6., 6., 6., 6.], device='cuda:0')
After all_reduce on rank 1: tensor([6., 6., 6., 6., 6.], device='cuda:1')
After all_reduce on rank 2: tensor([6., 6., 6., 6., 6.], device='cuda:2')
```

现在来看下一个分布式通信操作。在许多真实场景中，每个节点各自执行大量复杂计算，我们需要在节点之间共享最终结果。收集（Gather）与全收集（AllGather）就是这种情况下要用的操作。一起来看看吧！

#### 收集与全收集（Gather & AllGather）

收集（Gather）与全收集（AllGather）和广播（Broadcast）颇为相似，因为它们都是在节点之间分发数据而不做修改。与 Broadcast 的主要区别在于：不是一个节点上有一份值要分享给所有其他节点，而是每个节点各有一块独立的数据，我们想把所有数据收集到一个节点上（Gather 的情形），或者收集到所有节点上（AllGather 的情形）。一图胜千言，我们来看看：

![图片](assets/images/a0_gather_allgather.png)

注意，虚线表示某些数据其实根本没有移动（因为它本来就在该节点上）。

对于 gather 操作，我们需要准备一个容器对象来存放收集到的张量，在这个例子里就是 `gather_list`：

```python
def example_gather():
    tensor = torch.tensor([dist.get_rank() + 1] * 5, dtype=torch.float32).cuda()
    if dist.get_rank() == 0:
        gather_list = [
            torch.zeros(5, dtype=torch.float32).cuda()
            for _ in range(dist.get_world_size())
            ]
    else:
        gather_list = None
    print(f"Before gather on rank {dist.get_rank()}: {tensor}")
    dist.gather(tensor, gather_list, dst=0)
    if dist.get_rank() == 0:
        print(f"After gather on rank 0: {gather_list}")

init_process()
example_gather()
```

可以看到，`gather_list` 确实包含了所有 rank 的张量：

```python
Before gather on rank 0: tensor([1., 1., 1., 1., 1.], device='cuda:0')
Before gather on rank 1: tensor([2., 2., 2., 2., 2.], device='cuda:1')
Before gather on rank 2: tensor([3., 3., 3., 3., 3.], device='cuda:2')

After gather on rank 0: [tensor([1., 1., 1., 1., 1.], device='cuda:0'),
                         tensor([2., 2., 2., 2., 2.], device='cuda:0'),
                         tensor([3., 3., 3., 3., 3.], device='cuda:0')]
```

对于 AllGather 的例子，唯一需要改动的地方是：每个节点都需要一个用于存放结果的占位容器：

```python
def example_all_gather():
    tensor = torch.tensor([dist.get_rank() + 1] * 5, dtype=torch.float32).cuda()
    gather_list = [
        torch.zeros(5, dtype=torch.float32).cuda()
        for _ in range(dist.get_world_size())
        ]
    print(f"Before all_gather on rank {dist.get_rank()}: {tensor}")
    dist.all_gather(gather_list, tensor)
    print(f"After all_gather on rank {dist.get_rank()}: {gather_list}")

init_process()
example_all_gather()
```

果然，现在每个节点都拥有了全部数据：

```python
Before all_gather on rank 0: tensor([1., 1., 1., 1., 1.], device='cuda:0')
Before all_gather on rank 1: tensor([2., 2., 2., 2., 2.], device='cuda:1')
Before all_gather on rank 2: tensor([3., 3., 3., 3., 3.], device='cuda:2')

After all_gather on rank 0: [tensor([1., 1., 1., 1., 1.], device='cuda:0'),
                             tensor([2., 2., 2., 2., 2.], device='cuda:0'),
                             tensor([3., 3., 3., 3., 3.], device='cuda:0')]
After all_gather on rank 1: [tensor([1., 1., 1., 1., 1.], device='cuda:1'),
                             tensor([2., 2., 2., 2., 2.], device='cuda:0'),
                             tensor([3., 3., 3., 3., 3.], device='cuda:0')]
After all_gather on rank 2: [tensor([1., 1., 1., 1., 1.], device='cuda:2'),
                             tensor([2., 2., 2., 2., 2.], device='cuda:2'),
                             tensor([3., 3., 3., 3., 3.], device='cuda:2')]
```

那么收集的逆操作是什么呢？这种情况下，所有数据都在一个节点上，我们想把它分发/切片给各个节点，中间可能还要做一些处理？这时可以用散射（Scatter），或者在中间带一步归约操作的情形下，用归约散射（ReduceScatter）模式：

#### 散射与归约散射（Scatter & ReduceScatter）

顾名思义，散射（Scatter）操作的目标是把一个节点上的数据切片后分发给所有其他节点。因此它不同于广播（Broadcast）操作——后者是不切片地复制数据——而它在逻辑上正是收集（Gather）操作的逆操作。

归约散射（ReduceScatter）模式稍微复杂一点：想象你像 Reduce 那样执行一个操作，但结果不是只送到一个节点，而是同时均匀地分发给所有节点：

![图片](assets/images/a0_scatter_reducescatter.png)

Scatter 操作在代码里就是 Gather 的反向写法：不是准备一个张量列表作为目标，而是把要分发的源数据准备成一个张量列表。我们还需要指定 `src`：

```python
def example_scatter():
    if dist.get_rank() == 0:
        scatter_list = [
            torch.tensor([i + 1] * 5, dtype=torch.float32).cuda()
            for i in range(dist.get_world_size())
            ]
        print(f"Rank 0: Tensor to scatter: {scatter_list}")
    else:
        scatter_list = None
    tensor = torch.zeros(5, dtype=torch.float32).cuda()
    print(f"Before scatter on rank {dist.get_rank()}: {tensor}")
    dist.scatter(tensor, scatter_list, src=0)
    print(f"After scatter on rank {dist.get_rank()}: {tensor}")

init_process()
example_scatter()
```

结果显示，那些空张量被 `scatter_list` 的内容填满了：

```python
Rank 0: Tensor to scatter: [tensor([1., 1., 1., 1., 1.], device='cuda:0'),
                            tensor([2., 2., 2., 2., 2.], device='cuda:0'),
                            tensor([3., 3., 3., 3., 3.], device='cuda:0')]
Before scatter on rank 0: tensor([0., 0., 0., 0., 0.], device='cuda:0')
Before scatter on rank 1: tensor([0., 0., 0., 0., 0.], device='cuda:1')
Before scatter on rank 2: tensor([0., 0., 0., 0., 0.], device='cuda:2')

After scatter on rank 0: tensor([1., 1., 1., 1., 1.], device='cuda:0')
After scatter on rank 1: tensor([2., 2., 2., 2., 2.], device='cuda:1')
After scatter on rank 2: tensor([3., 3., 3., 3., 3.], device='cuda:2')
```

让我们造一些更有意思的数据来演示 ReduceScatter 的逻辑：在每个节点上创建一个由 2 元素向量组成的列表，其幂指数和偏移量都是节点 rank 的函数（这有点难以想象，直接看下面的例子就好）：

```python
def example_reduce_scatter():
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    input_tensor = [
        torch.tensor([(rank + 1) * i for i in range(1, 3)], dtype=torch.float32).cuda()**(j+1)
        for j in range(world_size)
        ]
    output_tensor = torch.zeros(2, dtype=torch.float32).cuda()
    print(f"Before ReduceScatter on rank {rank}: {input_tensor}")
    dist.reduce_scatter(output_tensor, input_tensor, op=dist.ReduceOp.SUM)
    print(f"After ReduceScatter on rank {rank}: {output_tensor}")

init_process()
example_reduce_scatter()
```

我们把构造出来的数据模式打印出来。同时也能立刻看出 ReduceScatter 的模式：第一个 rank 收到的是每个节点第一个张量的和，第二个 rank 拿到的是每个节点第二个张量的和，以此类推：

```python
            Before ReduceScatter on rank 0: [tensor([1., 2.], device='cuda:0'),
											                       tensor([1., 4.], device='cuda:0'),
											                       tensor([1., 8.], device='cuda:0')]
            Before ReduceScatter on rank 1: [tensor([2., 4.], device='cuda:1'),
                                             tensor([4., 16.], device='cuda:1'),
                                             tensor([8., 64.], device='cuda:1')]
            Before ReduceScatter on rank 2: [tensor([3., 6.], device='cuda:2'),
                                             tensor([9., 36.], device='cuda:2'),
                                             tensor([27., 216.], device='cuda:2')]

            After ReduceScatter on rank 0: tensor([6., 12.], device='cuda:0')
            After ReduceScatter on rank 1: tensor([14., 56.], device='cuda:1')
            After ReduceScatter on rank 2: tensor([36., 288.], device='cuda:2')
```

让我们快速看一种常见的 AllReduce 实现，它用到了 ReduceScatter 和 AllGather：Ring AllReduce。

#### 聚焦 Ring AllReduce

**_Ring AllReduce_** 是 AllReduce 的一种特定实现，针对可扩展性做了优化。与其让所有设备彼此直接通信（这可能造成通信瓶颈），Ring AllReduce 可以拆解为两个关键步骤：ReduceScatter 和 AllGather。它的工作方式如下：

  1. **ReduceScatter**
     * 每个设备把自己的数据（例如梯度）切分成若干块，并把其中一块发给它的邻居。与此同时，每个设备也从另一侧的邻居接收一块数据。
     * 每当设备收到一块数据，就把自己对应的那块加（归约）到收到的数据上。
     * 这个过程沿着环持续进行，直到每个设备都持有一块完成了归约的数据块，它代表所有设备上该块梯度的总和。
  2. **AllGather**
     * 现在，每个设备需要从其他设备收集已完成归约的数据块。
     * 各设备开始把自己归约好的数据块发给邻居。
     * 每个设备转发收到的数据块，直到每个设备都拥有全部完成归约的数据块，从而每个设备都得到完整的、求和后的梯度。

让我们用下面的动图来说明：这里有 5 块 GPU，每块各有一个长度为 5 的张量。第一个动画展示 ReduceScatter 步骤，结束时每块 GPU 都收到某一特定数据块的归约结果（橙色矩形）。

![图片](assets/images/a0_reduce_scatter.gif)

下一个动画展示 AllGather 步骤，结束时每块 GPU 都获得了 AllReduce 操作的完整结果：

![图片](assets/images/a0_all_gather.gif)

你可能已经注意到，在 reduce-scatter（归约散射）和 all-gather（全收集）两个步骤中，N 块 GPU 中的每一块都要发送和接收 N-1 次值。每次传输每块 GPU 发送 \frac{K}{N} 个值，其中 K 是跨 GPU 求和的数组中的值的总数。因此，每块 GPU 收发的数据总量为 2 \times (N-1) \times \frac{K}{N}。当 N（GPU 数量）很大时，每块 GPU 收发的数据总量约为 2 \times K，其中 K 是参数总数。

**关于 AllReduce，有两件关键的事情要记住：**

  1. 当 N（GPU 数量）很大时，AllReduce 的通信开销约为 2xK。
  2. 一次 AllReduce 操作可以拆解为一次 reduce-scatter 加一次 all-gather。这两个操作各自的通信开销是 AllReduce 的一半，约为 K。

可以看到，这种实现即使在节点间带宽（bandwidth）有限的情况下也能高效利用带宽。

至此我们已经看过了分布式操作的主要构件，但在看它们实战之前，先来看一个用于同步的特殊操作：屏障（Barrier）。

#### 屏障（Barrier）

屏障（Barrier）是一个用于同步所有节点的简单操作。在所有节点都到达屏障之前，屏障不会解除；只有到那时，它们才被允许继续后面的计算：

![图片](assets/images/a0_barrier.png)

我们可以很容易地模拟"迟到"的节点：给每个节点设置不同的休眠时间，然后看看所有节点通过屏障需要多久：

```python
def example_barrier():
    rank = dist.get_rank()
    t_start = time.time()
    print(f"Rank {rank} sleeps {rank} seconds.")
    time.sleep(rank)  # Simulate different processing times
    dist.barrier()
    print(f"Rank {rank} after barrier time delta: {time.time()-t_start:.4f}")

init_process()
example_barrier()
```

可以看到，尽管第一个 rank 完全没有休眠，它通过屏障也花了 2 秒：

```python
Rank 0 sleeps 0 seconds.
Rank 1 sleeps 1 seconds.
Rank 2 sleeps 2 seconds.

Rank 0 after barrier time delta: 2.0025
Rank 1 after barrier time delta: 2.0025
Rank 2 after barrier time delta: 2.0024
```

像这样同步所有节点时我们要小心，因为这违背了并行独立操作的初衷，可能拖慢整个处理流程。在很多情况下，让快的节点先开始处理下一个任务完全没问题，因为快节点在下一轮迭代中可能会变慢，从而在整个过程中把延迟摊平。

在转向实际的分布式训练实现之前，让我们先解开一个谜：NCCL 到底是个啥？

#### NCCL：NVIDIA 集合通信库

在很多 GPU 上训练大模型时，我们有时可能会挖到金子（gold），但我们总会遇到镍（nickel）（也就是 NCCL 🥁）！那是什么东西？

有好几个库实现了集合通信，并且都被 PyTorch 支持：有经典的 **_MPI_**（Message Passing Interface，消息传递接口），有 Meta 的 **_Gloo_**，最后还有 `NCCL`（NVIDIA Collective Communications Library，NVIDIA 集合通信库）。它们在集合通信模式方面提供的功能类似，但针对不同的硬件配置做了优化：NCCL 旨在高效服务于 GPU 与 GPU 之间的通信，而 MPI 和 Gloo 则面向 CPU-CPU 或 CPU-GPU 通信。PyTorch 提供了一份[很棒的指南](https://pytorch.org/docs/stable/distributed.html#which-backend-to-use)来帮你决定用哪一个：

  * GPU 训练：用 NCCL
  * CPU 训练：用 Gloo

这个决策树里还有一些更细的要点，我们留给读者去上面引用的 PyTorch 指南中自行探索。

现在我们已经讲完了分布式训练的基础操作，你应该可以轻松跟上这篇博文的后续内容了。

### A1：分布式训练性能剖析

#### 内核（Kernels）

我们先假设内核（kernel）已经集成进了 PyTorch。作为一个简单的例子，我们可以看看 PyTorch 中实现的层归一化（Layer Normalization）函数 `torch.nn.functional.layer_norm`。有好几种方法可以对支撑这个函数的内核做性能剖析（profiling）。最直接的办法可能是使用 Python 的 `time` 模块。不过，由于 CUDA 操作是异步的，用这种方法计时只能捕捉到在 Python 中启动内核所带来的开销，而不是内核本身的实际执行时间。

为了解决这个问题，我们可以利用 `torch.cuda.Event` 来精确计时，并使用 `torch.cuda.synchronize()` 指令来确保等到内核执行完成。下面的代码片段演示了这种做法：

```python
def profile_pytorch(func, input):
    # Create CUDA events to track time. CUDA operations are asynchronous.
    start = torch.cuda.Event(enable_timing=True)  # Event to mark the start time
    end = torch.cuda.Event(enable_timing=True)    # Event to mark the end time
    # Warm up to eliminate any overhead from the first run, which might not reflect
    # the actual performance
    for _ in range(10):
        func(input)
    # Record the start time before executing the function
    start.record()
    func(input)  # Call the function we want to profile
    # Record the end time after the function has completed
    end.record()
    # Synchronize the CUDA operations to ensure all operations are completed
    # before measuring the elapsed time
    torch.cuda.synchronize()
    # Calculate and return the elapsed time in milliseconds
    return start.elapsed_time(end)
```

一种更有效的性能剖析方法是使用前文介绍过的 PyTorch Profiler。例如，考虑下面这段代码：

```python
import torch
import torch.nn.functional as F

def pytorch_layer_norm(input):
    return F.layer_norm(input, input.size()[1:])

a = torch.randn(10000, 10000).cuda()

with torch.profiler.profile(
    activities=[
        torch.profiler.ProfilerActivity.CPU,  # Profile CPU activities
        torch.profiler.ProfilerActivity.CUDA,  # Profile CUDA activities
    ],
    # Define a schedule for the profiler
    schedule=torch.profiler.schedule(
        wait=1,      # Wait for 1 iteration before starting to profile
        warmup=3,    # Warm up for 3 iterations to stabilize performance
        active=2,    # Profile for 2 active iterations
        repeat=1,    # Repeat the profiling schedule once
    ),
    on_trace_ready=torch.profiler.tensorboard_trace_handler('.'),

) as p:
    for iter in range(10):
        pytorch_layer_norm(a)
        p.step()

# Print a table of the profiling results, sorted by total CUDA time, limited to the top 10 entries
print(p.key_averages().table(sort_by="cuda_time_total", row_limit=8))
```

这会打印按 CUDA 总时间排序的汇总剖析结果，输出如下：

![图片.png](assets/images/a1_kernels.png)

你也可以像我们之前提到的那样，在 `chrome://tracing/` 上查看追踪（trace）。

💡 提示

如果你是第一次使用这个工具，可以用左右方向键在追踪中导航。此外，按住 **Alt** 键并用鼠标左右滚动，就可以放大和缩小。

放大之后，你可以在这条追踪中观察到调用 `layer_norm` 时各个操作的执行流程：

![图片.png](assets/images/a1_profile_trace.png)

这一序列从 CPU（上半部分）的 `aten::layer_norm` 开始，接着进入 `aten::native_layer_norm`，然后转到 `cudaLaunchKernel`。从这里我们来到 GPU，`vectorized_layer_norm_kernel` 内核在此被调用。

📝 注意

你可以在剖析器中把 `profile_memory` 设为 `True` 来启用显存剖析。不过，这可能会产生更复杂的追踪。

PyTorch Profiler 能快速给出性能概览，而 **NVIDIA Nsight Compute（ncu）** 则能提供更深入的 GPU 性能洞察，包括每个内核的详细执行时间和显存使用情况。运行这个剖析器非常简单：

```bash
ncu --set full python layer_norm.py
```

其中 `layer_norm.py` 是一个执行层归一化函数的简单文件。这条命令会生成日志输出，但更有效的结果可视化方式是设置输出标志：

```bash
ncu --set full -o output python layer_norm.py
```

然后用 Nsight Compute 打开 `output.ncu-rep` 文件，你会看到类似这样的视图：

![图片.png](assets/images/a1_ncu.png)

其中会清楚地警示计算和显存的利用率情况，并告诉你如何改进内核，让它在计算与显存之间取得更好的平衡，并达到最大占用率。

#### C++ 扩展

如果你想剖析的内核还没有集成进 PyTorch，可以使用 PyTorch 的 `cpp_extension` 模块，轻松编译并运行自定义 CUDA 代码。流程很简单——只需把 CUDA 内核写在一个 `.cu` 文件里，然后用 `cpp_extension` 模块的 `load` 函数在 Python 中加载它。

对于一个简单的 `add` 内核，`.cu` 文件大致长这样：

```cpp
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>

__global__ void add_kernel(float* x, float* y, float* output, int size) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < size) {
        output[index] = x[index] + y[index];
    }
}

void add_cuda(torch::Tensor x, torch::Tensor y, torch::Tensor output) {
    int threads = 1024;
    int blocks = (x.size(0) + threads - 1) / threads;

    add_kernel<<<blocks, threads>>>(x.data_ptr<float>(), y.data_ptr<float>(), output.data_ptr<float>(), x.size(0));
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("add_cuda", &add_cuda, "Vector addition (CUDA)");
}
```

加载该内核的 Python 文件如下：

```python
import torch
from torch.utils.cpp_extension import load

# Load and compile the CUDA extension
vector_add = load(
    name="vector_add",
    sources=["add_kernel.cu"],
    verbose=True
)

# Define input tensors
size = 10000
x = torch.randn(size, device='cuda')
y = torch.randn(size, device='cuda')
output = torch.empty(size, device='cuda')

# Run the CUDA kernel
vector_add.add_cuda(x, y, output)
```

用这种方法，你就可以像前面演示的那样，用 PyTorch 的剖析器或 NVIDIA 的工具来剖析自定义 CUDA 内核。

### A2：LLM 训练的典型规模

让我们来感受一下 LLM 训练中各种东西的典型规模。当我们谈论显存或计算量时，经常是在数"元素"——可以把它们理解为张量里的数字。要得到以字节为单位的实际显存占用，你需要乘以每个数字的大小（例如 bf16 是 2 字节，fp32 是 4 字节）。

下面是一些粗略的数量级参考：

  * **输入 token：** 每个 batch 我们处理 seq \cdot mbs 个 token，其中 mbs 是 micro-batch size，seq 是序列长度。
  * **激活值（activations，隐藏状态）：** 对于单个层，隐藏状态张量的大小为 seq \cdot mbs \cdot h 个元素。
  * **模型权重和梯度：** 模型中的每个权重矩阵（比如线性层里的）大约包含 h^2 个元素。这是按每个权重矩阵计的。梯度的大小与权重相同。
  * **优化器状态：** 对于每个权重矩阵（含 h^2 个元素），如果你使用 Adam 这类优化器进行混合精度训练，它会以 fp32 精度保存动量和方差状态（2 \cdot h^2），外加 fp32 的主权重（h^2）。因此每个权重矩阵的优化器状态总量约为 (6 \cdot h^2)。
  * **模型总参数量：** 对于每个 transformer 块： 
    * 注意力参数： 
      * QKV 投影：3h^2 个参数
      * 输出投影：h^2 个参数
    * 带 GLU 的 MLP 参数： 
      * 门控（gate）和上投影（up）：8h^2 个参数（2 个大小为 h \times 4h 的矩阵）
      * 下投影（down）：4h^2 个参数（1 个大小为 4h \times h 的矩阵）
    * 每块总计：使用 GLU MLP 时为 16h^2，不使用 GLU 时为 12h^2
    * 整个模型：16h^2 \cdot num\_layers（使用 GLU 时）
    * 额外参数： 
      * 输入嵌入：vocab\_size \cdot h
      * LM 头：vocab\_size \cdot h（如果不与输入嵌入共享权重）
      * 位置嵌入（如果使用）：max\_seq\_len \cdot h
  * **前向和反向传播计算量（FLOPs）：** 前向传播 FLOPs 的一个非常粗略的估计是 2 \cdot num\_tokens \cdot num\_params。反向传播的计算量是它的两倍：4 \cdot num\_tokens \cdot num\_params。

📝 注

前向+反向传播更精确的 FLOPs 公式应为 6 \cdot seq\_len \cdot num\_params + 12 \cdot num\_layers \cdot h \cdot seq\_len^2，它计入了整个序列上注意力运算带来的二次方缩放；但为了简化数学推导，我们假设 seq\_len^2 项可以忽略。

### A3：计算/通信重叠的数学

利用上一节的公式，我们可以估计在分布式训练中计算与通信何时能够有效地重叠（overlap）。我们以数据并行（DP）（Zero-0）为例来看看。

#### 数据并行通信分析

需要通信的梯度总大小为：

  * 梯度 = 参数量 ≈ num\_layers \cdot 16h^2

在反向传播过程中，这些梯度按桶（bucket，默认 25MB）进行通信。对每个桶做全归约（all-reduce）的通信时间为：

t_{comm} = t_{comm\_bucket} = \frac{bucket\_size \cdot 2(DP-1)}{DP \cdot
peak\_bw}

📝 注意

在带宽（bandwidth）计算中，我们使用 [NCCL 文档](https://github.com/NVIDIA/nccl-tests/blob/master/doc/PERFORMANCE.md#summary)中的总线带宽公式。这些公式在计算 GPU 之间的有效带宽时，考虑了具体的通信模式。

反向传播的计算时间为：

t_{compute} = \frac{4 \cdot num\_tokens \cdot num\_params}{peak\_flops}

要实现有效的重叠，我们需要：

\frac{t_{comm}}{t_{compute}} = \frac{num\_params}{2 \cdot num\_tokens} \cdot
\frac{DP-1}{DP} \cdot \frac{peak\_flops}{peak\_bw} \leq 1

这个比值有助于判断通信是否会成为训练的瓶颈。当比值小于 1 时，通信可以完全与计算重叠。

#### ZeRO-3（FSDP）通信分析

对于 ZeRO-3，参数和梯度被分片到各个 GPU 上。我们来分析一个模型的通信模式，其中每个 transformer 块含有 16h^2 个参数：

  * 前向传播中的每个 transformer 块： 
    * 全收集（all-gather）参数：每个 rank 16h^2/DP 字节
  * 反向传播中的每个 transformer 块： 
    * 全收集参数：每个 rank 16h^2/DP 字节
    * 归约散射（reduce-scatter）梯度：每个 rank 16h^2/DP 字节
  * 每块总通信量：3 \cdot 16h^2/DP 字节
  * 整个模型的总通信量：3 \cdot num\_layers \cdot 16h^2/DP 字节

全收集操作的通信时间为：

t_{comm} = 16h^2 \cdot \frac{DP-1}{DP \cdot peak\_bw}

一个解码器层前向传播的计算时间为：

t_{compute} = \frac{32 \cdot seq\_len \cdot mbs \cdot h^2}{peak\_flops}

要实现计算与通信之间的有效重叠，我们需要：

\frac{t_{comm}}{t_{compute}} = \frac{1}{2 \cdot seq\_len \cdot mbs} \cdot
\frac{DP-1}{DP} \cdot \frac{peak\_flops}{peak\_bw} \leq 1

当这个比值小于 1 时，下一层参数的通信就可以隐藏在当前层的计算背后。

#### TP 通信分析

对于张量并行（TP），线性层计算期间激活值被分片到各个 GPU 上。我们来分析其通信模式：

  * 前向传播中的每个列线性层（column linear）： 
    * 全收集激活值：每个 rank seq \cdot mbs \cdot h/TP 字节
  * 反向传播中的每个列线性层： 
    * 归约散射梯度：每个 rank seq \cdot mbs \cdot h/TP 字节
  * 行线性层（row linear）则正好相反。每个 transformer 块有 2 个列线性层和 2 个行线性层。
  * 每块总通信量：8 \cdot seq \cdot mbs \cdot h/TP 字节
  * 整个模型的总通信量：8 \cdot num\_layers \cdot seq \cdot mbs \cdot h/TP 字节

我们来分析能否把某一层的全收集通信与下一个线性层的计算重叠。全收集操作的通信时间为：

t_{comm} = \frac{seq \cdot mbs \cdot h \cdot (TP-1)}{TP \cdot peak\_bw}

而下一个线性层（参数量为 h^2）的计算时间为：

t_{compute} = \frac{2 \cdot seq \cdot mbs \cdot h^2}{TP \cdot peak\_flops}

要实现有效的重叠，我们希望通信时间小于计算时间：

\frac{t_{comm}}{t_{compute}} = \frac{TP-1}{2 \cdot h} \cdot
\frac{peak\_flops}{peak\_bw} \leq 1

这个比值告诉我们能否成功地把全收集通信隐藏在下一个线性层的计算背后。有趣的是，这个比值只取决于隐藏维度 h 和张量并行度 TP，而与序列长度或 batch size 无关。

#### PP 通信分析

对于流水线并行（PP），激活值和梯度在流水线各阶段之间传递。我们来分析其通信模式：

  * 前向传播中的每个 micro-batch：
    * 接收和发送激活值：2 \cdot seq \cdot mbs \cdot h 字节
  * 反向传播中的每个 micro-batch：
    * 接收和发送梯度：2 \cdot seq \cdot mbs \cdot h 字节
  * 每个 micro-batch 的总通信量：4 \cdot seq \cdot mbs \cdot h 字节
  * 对于梯度累积步数（gas），总通信量为：4 \cdot gas \cdot seq \cdot mbs \cdot h 字节

我们来分析能否把激活值/梯度的通信与下一个 transformer 块的计算重叠。下一个流水线阶段中 transformer 块的计算时间为：

t_{compute} = \frac{32 \cdot seq \cdot mbs \cdot h^2 \cdot
num\_layers\_in\_next\_pp}{peak\_flops}

而 P2P 传输的通信时间为：

t_{comm} = \frac{seq \cdot mbs \cdot h}{peak\_bw}

要实现有效的重叠，我们希望：

\frac{t_{comm}}{t_{compute}} = \frac{peak\_flops}{32 \cdot h \cdot
num\_layers\_in\_next\_pp \cdot peak\_bw} \leq 1

与 TP 类似，这个比值与序列长度和 batch size 无关。它取决于隐藏维度 h、下一个流水线阶段的层数，以及硬件的计算能力与 P2P 带宽能力之比。

### 引用

在学术场景中署名引用时，请按如下方式引用本工作：

    
    
    Tazi et al., "The Ultra-Scale Playbook: Training LLMs on GPU Clusters", 2025.
