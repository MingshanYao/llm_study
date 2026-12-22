# 翻译规则（《How to Scale Your Model》中文复刻）

任务：把指定章节的英文 Markdown 逐段 1:1 翻译为简体中文。这是写文件的翻译任务，不是摘要。

## 硬性规则

1. **完整翻译**：每个段落、标题、列表项、表格单元格、图注、`<summary>` 文本、脚注定义都要翻译为流畅的简体中文。不总结、不省略、不重排。保留原 Markdown 结构（标题层级、列表、引用块、表格、代码围栏）。
2. **数学神圣不可侵犯**：所有 `$...$` 与 `$$...$$` 片段逐字节保留（包括 `\text{...}` 内的英文标签、`\begin{equation}` 等）。不在数学内部翻译，不增删 `$` 定界符。独立显示公式块保持原样独占段落。
3. **标题 ID**：每个标题尾部的 `{#...}` 属性原样保留，只翻译它前面的标题文本。
4. **原样保留**：图片路径 `![](assets/...)`、所有链接 URL（含本地 `*-zh.html` 链接与锚点）、HTML 标签及属性（`<details class="answer-box" markdown="1">`、`<summary>`、`<p markdown="1" class="takeaway">`、`class="announce"`、`class="next-section"`、`<sup class="cite-ref">`、`<ol class="references">`、`<li id="ref-N">`、带 style 的 `<b>` 等）、交互占位注释 `<!--WIDGET:...-->`（独占一行，前后留空行）、脚注标记 `[^N]` 与定义标签。
5. **翻译这些 HTML 元素内部的可见文本**（takeaway 段落、summary 标签、next-section 标题、彩色 `<b>` 内文本等）。
6. **图注**：源文中的斜体段落 `*Figure: ...*` → 译为 `*图：...*`（保留斜体星号；内部链接/数学/粗体保留）。
7. **脚注定义** `[^N]:`：翻译内容，保留标签。
8. **参考文献**：标题译为 `## 参考文献 {#references}`；`<ol class="references">` 内的条目保持英文原样。
9. **代码围栏与行内代码**：代码一律不动（不翻译代码与注释）。
10. ** prose 中不得出现字面美元符号**：货币 "$5" → "5 美元"（数学定界符 `$` 当然保留）。
11. **术语表（全书统一）**：
    - roofline → Roofline（保留英文）；compute-bound → 计算受限；memory-bound → 内存受限；bandwidth-bound → 带宽受限；communication-bound / comms-bound → 通信受限
    - arithmetic intensity → 算术强度；sharding / sharded → 分片；data parallelism → 数据并行；tensor parallelism → 张量并行；pipeline parallelism → 流水线并行；expert parallelism → 专家并行；sequence parallelism → 序列并行；context parallelism → 上下文并行
    - FSDP、ZeRO、Megatron 保留；rematerialization → 重计算（首次出现写"重计算（rematerialization）"）；gradient accumulation → 梯度累积；host offload → 主机卸载
    - KV cache → KV 缓存；prefill → 预填充；decode → 解码；batch size → 批大小；throughput → 吞吐量；latency → 延迟；strong scaling → 强扩展；systolic array → 脉动阵列
    - 集合通信名 AllGather / AllReduce / ReduceScatter / AllToAll 保留英文；HBM / VMEM / MXU / VPU / ICI / DCN / NVLink / MFU / HFU / FLOPs / FLOPs/s 保留
    - token → token（首次出现可写"token（词元）"）；weights → 权重；activations → 激活；checkpoint → 检查点；overhead → 开销；overlap → 重叠；bottleneck → 瓶颈；bandwidth → 带宽；mesh → 网格；topology → 拓扑；slice → 切片；pod 保留
    - inference → 推理；training → 训练；serving → 服务/部署；attention → 注意力；feed-forward → 前馈；layer → 层；head → 头；embedding → 嵌入；logits / softmax / Transformer 保留；accelerator → 加速器；chip → 芯片；device → 设备；host → 主机
    - HBM 语境 memory → 内存；GPU 显存语境 → 显存
12. **文风**：专业技术书籍的简体中文，保留粗体/斜体强调与链接；专有名词、产品名保留英文。英文引号可转为中文引号。译文忠实通顺，不添加原文没有的内容。
13. **写文件方法**：文件较长。先用 Write 写第一块到输出路径，之后用 Bash 追加：
    `cat >> <输出路径> <<'ZHEOF'`（引号定界符，内容原样，结尾单独一行 `ZHEOF`）。
    块之间不重复、不遗漏；最终文件必须是完整译文。
14. **自检**：完成后对比源文件与译文的标题数量（含 `{#id}`）、`$$` 块数量、`[^N]` 定义数量、图片数量、`<!--WIDGET` 数量，必须一致；不得残留未翻译的英文正文段落（代码、参考文献、HTML 属性除外）。
15. 不修改其它任何文件。