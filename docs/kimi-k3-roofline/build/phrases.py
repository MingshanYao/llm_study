#!/usr/bin/env python3
"""Phrase-table translation for formulaic labels/tooltips (TIP/TITLE/SVGT/TXT
and short HTML labels). Longest-first replacement on text only; every remaining
English word must be in ALLOWLIST, else the unit falls back to manual."""
import re, html as _html

# (pattern, replacement) — applied in order, regex on text nodes / plain text.
PHRASES = [
    (r'Posts', '文章列表'),
    (r'([\d.]+) GB under one GB300', r'比单卡 GB300 低 \1 GB'),
    (r'([\d.]+) s to ([\d.]+) s', r'\1 s → \2 s'),
    (r'([\d.]+)x one microbatch', r'\1 × 一个 micro-batch'),
    (r' x ', ' × '),
    (r'GB left for activations', 'GB 留给激活'),
    (r'Left for activations', '留给激活'),
    (r'GB under the budget', 'GB，低于预算'),
    (r'GB left', 'GB 剩余'),
    (r'GB over', 'GB 超出'),
    (r'GB for activations', 'GB 用于激活'),
    (r'GB per GPU', 'GB/卡'),
    (r'Master weights \+ optimizer', '主权重 + 优化器'),
    (r'Master weights', '主权重'),
    (r'Optimizer state', '优化器状态'),
    (r'Compute weights', '计算权重'),
    (r'Weights \+ working set', '权重 + 工作集'),
    (r'Weights \+ CUDA/NCCL', '权重 + CUDA/NCCL'),
    (r'DistMoE scratch', 'DistMoE 暂存'),
    (r'DistMoE inputs', 'DistMoE 输入'),
    (r'DistMoE output', 'DistMoE 输出'),
    (r'DistMoE intermediates', 'DistMoE 中间量'),
    (r'Layer inputs', '层输入'),
    (r'Other activations', '其他激活'),
    (r'Activations in flight', '在途激活'),
    (r'Stashed activations', '暂存激活'),
    (r'Outside PyTorch', 'PyTorch 之外'),
    (r'KDA attention', 'KDA 注意力'),
    (r'MLA attention', 'MLA 注意力'),
    (r'Routed experts', '路由专家'),
    (r'routed experts', '路由专家'),
    (r'Dense layers', 'Dense 层'),
    (r'rest of the model', '模型其余部分'),
    (r'No DistMoE', '无 DistMoE'),
    (r'all stash', '全部暂存'),
    (r'all recompute', '全部重计算'),
    (r'our DistMoE setting', '我们的 DistMoE 设置'),
    (r'our setting', '我们的设置'),
    (r'nothing else recomputed or offloaded', '其余均不重计算、不卸载'),
    (r'rows per expert', '行/专家'),
    (r'local tokens', '本地 token'),
    (r'([\d.]+)% of MXFP8 peak', r'MXFP8 峰值的 \1%'),
    (r'([\d.]+)% of peak', r'峰值的 \1%'),
    (r'x one microbatch', '× 一个 micro-batch'),
    (r'one (8K|64K|32K) sequence', r'单条 \1 序列'),
    (r'one GB300', '单卡 GB300'),
    (r'one GB200', '单卡 GB200'),
    (r'move (\d+):', r'移动 \1：'),
    (r'([\d.]+) s added', r'增加 \1 s'),
    (r'([\d.]+) s per update', r'\1 s/次更新'),
    (r'microbatches per step', '个 micro-batch/步'),
    (r'Remat / offload', '重计算 / 卸载'),
    (r'GEMMs \+ attention', 'GEMM + 注意力'),
    (r'Recompute \(remat, DistMoE\)', '重计算（remat、DistMoE）'),
    (r'Offload slowdown', '卸载减速'),
    (r'Offload copies, exposed', '卸载拷贝，暴露部分'),
    (r'Offload copies', '卸载拷贝'),
    (r'Memory-bound kernels', '内存带宽受限 kernel'),
    (r'Weight prep: FSDP copies \+ weight quantization', '权重准备：FSDP 拷贝 + 权重量化'),
    (r'FSDP copies \+ weight quantization', 'FSDP 拷贝 + 权重量化'),
    (r'FSDP, exposed', 'FSDP，暴露部分'),
    (r'FSDP, compute slowdown', 'FSDP，计算减速'),
    (r'FSDP, collective slowdown', 'FSDP，集合通信减速'),
    (r'TP, exposed', 'TP，暴露部分'),
    (r'TP / CP, overlap slowdown', 'TP / CP，重叠减速'),
    (r'CP, exposed', 'CP，暴露部分'),
    (r"EP: DistMoE's dispatch \+ combine over the links", 'EP：DistMoE 的 dispatch + combine 走链路'),
    (r'dispatch \+ combine over the links', 'dispatch + combine 走链路'),
    (r'Bubble \(fill and drain\)', '气泡（填充与排空）'),
    (r'fill and drain', '填充与排空'),
    (r'Hops, exposed', 'Hop，暴露部分'),
    (r'Hops, compute slowdown', 'Hop，计算减速'),
    (r'ZeRO-1 gather \+ reduce-scatter', 'ZeRO-1 gather + reduce-scatter'),
    (r'DistMuon step', 'DistMuon 步进'),
    (r'compute slowdown', '计算减速'),
    (r'collective slowdown', '集合通信减速'),
    (r'overlap slowdown', '重叠减速'),
    (r'Interleaved, v = (\d+)', r'交错式，v = \1'),
    (r'interleaved v = (\d+)', r'交错式 v = \1'),
    (r'interleaved', '交错式'),
    (r'(\d+) sequences per microbatch', r'每 micro-batch \1 条序列'),
    (r'sequences per microbatch', '条序列/micro-batch'),
    (r'layer (\d+) dense', r'层 \1 为 dense'),
    (r'E \+ layers', 'E + 层'),
    (r'layers', '层'),
    (r'Layer (\d+):', r'层 \1：'),
    (r'final norm \+ LM head', '最终 norm + LM head'),
    (r'bar width', '条宽'),
    (r'offload up to', '卸载至多'),
    (r'Kept on the GPU', '留在 GPU'),
    (r'Offloaded', '已卸载'),
    (r'Recomputed', '已重计算'),
    (r"the greedy's pick", '贪心的选择'),
    (r'the best the greedy can do', '贪心能做到的最好'),
    (r'the greedy per rank', '逐 rank 贪心'),
    (r'freeing moves, until the rank fits', '腾挪移动，直到该 rank 放得下'),
    (r'buy-back moves', '回买移动'),
    (r'\((\d+)% less\)', r'（少 \1%）'),
    (r'until the rank fits', '直到该 rank 放得下'),
    (r'fits', '放得下'),
    (r'Side note', '旁注'),
    (r'Caveat', '注意'),
    (r'Contents', '目录'),
    (r'Charts at', '图表上下文'),
    (r'min read', '分钟阅读'),
    (r"solid: forward \(1\); light: backward \(2\)", '实色：前向（1）；浅色：后向（2）'),
    (r"idle: waiting for the other stage's compute", '空闲：等待另一 stage 的计算'),
    (r"waiting for that microbatch's hop", '等待该 micro-batch 的 hop'),
    (r'arrows: hops \(([\d.]+)\)', r'箭头：hop（\1）'),
    (r'dotted: arrived early, waiting to be used', '虚线框：提前到达、等待使用'),
    (r'microbatch (\d+)', r'micro-batch \1'),
    (r'no split', '不切分'),
    (r'rank (\d+) of (\d+), budget', r'rank \1/\2，预算'),
    (r'ZeRO-1 over (\d+)', r'ZeRO-1 跨 \1'),
    (r'Budget per rank ([\d.]+) GB \(one GB300 less memory outside PyTorch and the ([\d.]+) GB margin\); host budget ([\d.]+) GB per GPU\. Step ([\d.]+) s\. Bold: the rank that adds the most time\.',
     r'每 rank 预算 \1 GB（单卡 GB300 减去 PyTorch 之外的显存和 \2 GB 余量）；主机预算每 GPU \3 GB。步时 \4 s。粗体：新增时间最多的 rank。'),
    (r'In flight', '在途'),
    (r'Host per GPU', '每 GPU 主机内存'),
    (r'Added per update', '每次更新新增'),
    (r'Peak \(worst rank\)', '峰值（最糟 rank）'),
    (r'Peak: before → after', '峰值：前 → 后'),
    (r'Activations', '激活'),
    (r'activations', '激活'),
    (r'Layers', '层'),
    (r'Microbatches', 'micro-batch 数'),
    (r'Move', '移动'),
    (r'Layer', '层'),
    (r'Region', '区域'),
    (r'Goes to', '去向'),
    (r'Memory change', '显存变化'),
    (r'Time change', '时间变化'),
    (r'Total time', '总时间'),
    (r'Stashed by', '暂存方'),
    (r'back on the GPU', '回到 GPU'),
    (r'attention projections', '注意力投影'),
    (r'feed-forward linears', '前馈线性层'),
    (r'core attention', '核心注意力'),
    (r'no remat \(DistMoE recomputing\)', '无 remat（DistMoE 重计算中）'),
    (r'Attention residuals', '注意力残差'),
    (r'Attention', '注意力'),
    (r'Shared experts', '共享专家'),
    (r'Everything else', '其余所有'),
    (r'Bytes per parameter', '每参数字节数'),
    (r'Per GPU', '每 GPU'),
    (r'Persistent state', '持久状态'),
    (r'Working set', '工作集'),
    (r'No sharding', '不分片'),
    (r'unsharded', '未分片'),
    (r'whole model', '整个模型'),
    (r'(\d+) communicators', r'\1 个 communicator'),
    (r'the floor', '下限'),
    (r'however many GPUs', '无论多少张 GPU'),
    (r'over by', '超出'),
    (r'new: expert parallelism', '新增：专家并行'),
    (r'(\d+)x smaller', r'缩小 \1 倍'),
    (r'(\d+) layers', r'\1 层'),
    (r'(\d+) experts', r'\1 个专家'),
    (r'\(whole\)', '（整份）'),
    (r'Interleaved', '交错式'),
    (r'From the TP table above', '来自上面的 TP 表'),
    (r'layer (\d+)', r'层 \1'),
    (r'TP cannot shrink', 'TP 压不动的部分'),
    (r'host', '主机'),
    (r'recompute', '重计算'),
    (r'Recompute', '重计算'),
    (r'Total', '总计'),
    (r'Family', '家族'),
    (r'Schedule', '调度'),
    (r'Sort by', '排序'),
    (r'Communication', '通信'),
    (r'Pipeline', '流水线'),
    (r'Optimizer', '优化器'),
    (r'Compute', '计算'),
    (r'Config', '配置'),
    (r'Step', '步时'),
    (r'memory', '显存'),
    (r'Memory', '显存'),
    (r'the stage', '该 stage'),
    (r'Gradients', '梯度'),
    (r'dense weights', 'dense 权重'),
    (r'Weights', '权重'),
    (r'weights', '权重'),
    (r'exposed', '暴露'),
    (r'activations', '激活'),
    (r'Adds', '新增'),
    (r'adds', '新增'),
    (r'Animesh Jain', 'Animesh Jain'),
]

ALLOW = set('''GB TB s ms us GPU GPUs KDA MLA MoE DistMoE EP PP TP CP DP FSDP ZeRO CUDA NCCL
MXFP8 FP8 bf16 fp32 fp8 GEMM GEMMs DistMuon Muon Rank rank ranks M E H B F K N v k n t e
PyTorch TorchTitan NIC NICs HBM NVLink NVL InfiniBand 1F1B FFN dense remat hop hops
dispatch combine token tokens micro batch microbatch microbatches LM head norm embedding
scratch peak Kimi K3 GB300 GB200 B200 H100 H200 Qwen3 DeepSeek V3 R1 A100 A800 LLM LLMs
AI API APIs CPU CPUs host GB/s TB/s PFLOPS TFLOPS FLOPs FLOPS MFU HFU SM SMs warp warps
kernel kernels CUDA-graph CUDA-graphs NCCL's NVLink's IB Ethernet PCIe C2C DMA TMA SM90
SM100 norms loss communicator F1B Hop Hops gather reduce scatter core proj ffn moe gpu Animesh Jain Dense Blackwell Hopper Ada Ampere GB300s GB200s NVL72 NVL36 Transformer transformers
attention Attention MLP MLPs softmax Softmax logit logits vocab embedding embeddings
RoPE ALiBi SWA GQA MQA MHA KDA's MLA's KV latent latents router routing top Top expert
experts Expert shared Shared routed Routed seq seqs sequence sequences ctx context
inter intra node nodes rack racks pod pods cluster Cluster all-gather all-reduce
reduce-scatter all-to-all allgather allreduce broadcast send recv P2P ring tree
overlap overlapped bubble bubbles fill drain steady warmup cooldown schedule schedules
interleaved vH vF zero ZeRO-1 ZeRO-2 ZeRO-3 stage stages chunk chunks virtual
optimizer Optimizer Adam AdamW SGD Muon's DistMuon's lr LR weight weights Weight
Weights gradient gradients Gradient grad grads param params parameter parameters
activation activations Activation stash stashed offload offloaded offloading rematerialization
remat recomputation recompute recomputed bandwidth BW latency latencies throughput
roofline Roofline arithmetic intensity bound memory-bound compute-bound bandwidth-bound
peak sustained achieved efficiency util utilization percentage percent share Share
component Component Parameters param share total Total left over budget Budget
margin Margin fit fits fitting greedy Greedy move moves freeing buy-back pick
step steps Step Steps update updates per of the and or with without within for from to
'''.split())
# note: function-word leftovers (the/and/...) are NOT acceptable in phrase output;
# they are listed here only to be rejected by the strict check below.
ALLOW_STRICT = ALLOW - set('the of and or with without within for from to per'.split())

ALLOW_RE = re.compile(r'^(?:GB\d+|B\d+|H\d+|A\d+|Qwen\d*|K\d+|v\d+|SM\d+|fp\d+|bf\d+|\d+[A-Za-z]+|[A-Z]\d+)$')

def allowed(w):
    return w in ALLOW_STRICT or bool(ALLOW_RE.match(w))

CONFIG_PUNCT = [
    (r'(PP \d+|EP \d+|CP \d+|TP \d+|DP \d+|FSDP \d+|1F1B|交错式 v = \d+|条序列), ', r'\1，'),
    (r'(EP \d+|CP \d+|TP \d+|条序列): ', r'\1：'),
]

CJK = re.compile(r'[\u4e00-\u9fff]')

def zh_punct(t):
    """Normalize half-width punctuation in phrase output that contains Chinese.
    Skips digit-list numbering ('1. ') and thousands separators ('8,192')."""
    if not CJK.search(t):
        return t
    t = t.replace(', ', '，').replace('; ', '；').replace(': ', '：')
    t = re.sub(r'(?<!\d)\. ', '。', t)
    t = re.sub(r'(?<!\d)\.$', '。', t)
    t = re.sub(r'\(([^()]*[\u4e00-\u9fff][^()]*)\)', r'（\1）', t)
    t = re.sub(r' +（', '（', t)
    return t

def phrase_translate_text(t):
    for pat, rep in PHRASES:
        t = re.sub(pat, rep, t)
    for pat, rep in CONFIG_PUNCT:
        t = re.sub(pat, rep, t)
    return zh_punct(t)

def coverage_ok(t):
    """After phrase translation, every remaining English word must be allowed."""
    for w in re.findall(r'[A-Za-z][A-Za-z0-9\-]*', _html.unescape(t)):
        for part in w.split('-'):
            if part and not part.isdigit() and not allowed(part):
                return False, w
    return True, None

def _tr_text(t, force=False):
    t = _html.unescape(t)
    t = phrase_translate_text(t)
    if force:
        t = zh_punct(t)
    return t.replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')

def translate_html_fragment(html):
    """Replace text outside tags only."""
    force = bool(CJK.search(re.sub(r'<[^>]+>', '', html)))
    out = []
    pos = 0
    for m in re.finditer(r'<[^>]+>', html):
        out.append(_tr_text(html[pos:m.start()], force))
        out.append(m.group(0))
        pos = m.end()
    out.append(_tr_text(html[pos:], force))
    return ''.join(out)