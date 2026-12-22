**感谢你读完全文，恭喜你一路坚持到了最后。** 在收尾之前，先表达一些致谢：

## 致谢 {#acknowledgments}

这份文档凝聚了 Google DeepMind 许多同事的大量集体投入，我们想在此简要致谢！

- James Bradbury、Reiner Pope、Noam Shazeer 和 Blake Hechtman 最早推导出了本文稿中的许多想法，并且很早就理解了 Transformer 的系统视角。
- Sholto Douglas 撰写了本文档的第一个版本，并启动了整个项目。他对本文档整体叙事脉络的贡献超过其他任何人。
- Jacob Austin 主导了把最初版本从粗略笔记打磨成更完善、更全面作品的工作。他完成了本文档大部分的编辑、排版和发布工作，并协调了其他作者的贡献。
- 大部分图表和动画由 Anselm Levskaya 和 Charlie Chen 制作。
- Charlie Chen 撰写了推理部分，并绘制了许多推理相关的图表。
- Roy Frostig 在发布、编辑以及这一旅程中的许多其他环节提供了帮助。

我们还要感谢在整个过程中给出关键反馈的许多其他人，特别是 Zak Stone、Nikhil Sethi、Caitlin Stanton、Alek Dimitriev、Sridhar Lakshmanamurthy、Albert Magyar、Diwakar Gupta、Jeff Dean、Corry Wang、Matt Johnson、Peter Hawkins，以及许多其他同事。感谢 Ruiqi Gao 在 HTML 排版方面提供的帮助。

**感谢大家！**

<p markdown="1" class="announce">在你离开之前，也许你还有兴趣阅读新推出的关于 NVIDIA GPU 的[第 12 部分](gpus-zh.html)！</p>

## 延伸阅读 {#further-reading}

有不少相关的文章，包括以下这些：

- [**TPU Deep Dive**](https://henryhmko.github.io/posts/tpu/tpu.html)：秉承本书精神，对 TPU 架构的一次精彩的深入剖析。
- [**Domain specific architectures for AI inference**](https://fleetwood.dev/posts/domain-specific-architectures)：秉承本书精神，对硬件与模型的一次深入探讨。
- [**A Domain-Specific Supercomputer for Training Deep Neural Networks**](https://dl.acm.org/doi/pdf/10.1145/3360307)：最早的 TPU 论文之一，包含大量本书未涉及的 Google TPU 项目的精彩细节。
- [**Making Deep Learning Go Brrrr From First Principles**](https://horace.io/brrr_intro.html)：一篇更侧重 GPU 和 PyTorch 的教程，讲解 LLM 的 Roofline 与性能工程。
- [**Writing TPU Kernels with Pallas**](https://jax.readthedocs.io/en/latest/pallas/tpu/details.html)：如今 TPU 编程越来越多地涉及用 Pallas 编写自定义内核。这个系列讨论了如何编写内核，以及许多本书未提及的 TPU 底层细节。
- [**How to Optimize a CUDA Matmul Kernel for cuBLAS-like Performance: a Worklog**](https://siboehm.com/articles/22/CUDA-MMM)：虽然专门针对 GPU 和 CUDA，但这篇优秀的博文展示了如何在 CUDA 中优化矩阵乘法内核。它也许是深入了解 TPU 与 GPU 差异的好材料。
- [**Distributed arrays and automatic parallelization**](https://jax.readthedocs.io/en/latest/notebooks/Distributed_arrays_and_automatic_parallelization.html)：这是一份非常出色的 JAX 并行 API 指南，也是学习如何真正实现我们在此讨论的一些想法的好途径。
- [**Rafi Witten's High Performance LLMs 2024 Class**](https://github.com/rwitten/HighPerfLLMs2024)：我们的前同事 Rafi 开设了一门关于 TPU 性能工程的精彩课程，全部幻灯片都在 GitHub 上。其中不少内容比本书讲得更深入。
- [**\[2211.05102\] Efficiently Scaling Transformer Inference**](https://arxiv.org/abs/2211.05102)：一篇详细论述 Transformer 推理数学原理的论文。本文档的许多内容都受它启发。
- [**Huggingface Ultra-Scale Playbook**](https://huggingface.co/spaces/nanotron/ultrascale-playbook)：可以看作本书的 GPU 版本，更深入地讨论了 PyTorch 如何在训练中实现并行技术和节省内存的技术。
- [**Transformer Inference Arithmetic**](https://kipp.ly/transformer-inference-arithmetic/)：一篇博客，包含许多与本书相同的想法，并配有一些出色的插图。
- [**Stanford CS336 Slides and Videos**](https://stanford-cs336.github.io/spring2025/index.html#coursework)：一门精彩的斯坦福课程，涵盖 LLM 训练与部署的许多细节，还配有一些实用的练习。作业 1 和作业 2 尤其相关。
- [**Stas Bekman's ML Engineering Handbook**](https://github.com/stas00/ml-engineering)：一份非常实用的机器学习基础设施指南，涵盖本书未涉及的主题，例如如何与云服务商谈判、集群管理，以及 GPU 吞吐量的实测方法。
- [**ezyang's blog**](https://blog.ezyang.com/2026/01/computing-sharding-with-einsum/)：一位 PyTorch 核心开发者的博客，内容围绕分片与 PyTorch 的方方面面，包括一份 [PyTorch 内部机制指南](https://blog.ezyang.com/2019/05/pytorch-internals/)和一篇[分片矩阵乘法的详解](https://blog.ezyang.com/2026/01/computing-sharding-with-einsum/)。这里还有许多其他好内容。
- [**The Anatomy of Collective Communication**](https://www.aleksagordic.com/blog/collective-operations)：秉承本书精神，对 GPU 和 TPU 集合通信的一次精彩讲解。其中关于 N 维和 GPU 集合通信的论述比本书更详尽。

这一领域仍有大量空间值得系统性地撰写文章，我们希望这份文稿能激发更多这样的作品！我们也相信这是一个成果丰硕的研究与学习领域。在许多情况下，即使手头没有很多硬件加速器，也可以开展相关研究。

## 反馈 {#feedback}

欢迎留下评论或问题，帮助我们进一步改进本文档。你可以通过
jacobaustin123 [at] gmail [dot] com 联系我们的通讯作者 Jacob Austin，
或者在 [GitHub](https://github.com/jax-ml/scaling-book) 上提交 issue、
pull request 或参与讨论来提出修改建议。