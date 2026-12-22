#!/usr/bin/env python3
"""Restore flattened code blocks and picotron accordions in the translated markdown."""
import json, re, urllib.parse
from pathlib import Path

BUILD = Path(__file__).parent
blocks = json.load(open('/tmp/ultrascale/code_blocks.json'))
md_path = BUILD / 'ultra_blog_zh.md'
text = md_path.read_text()
lines = text.split('\n')

# paragraph segmentation
paras = []
cur, start = [], 0
for i, l in enumerate(lines):
    if l.strip() == '':
        if cur:
            paras.append((start, i - 1, cur)); cur = []
    else:
        if not cur:
            start = i
        cur.append(l)
if cur:
    paras.append((start, len(lines) - 1, cur))

SIGS = [
    ('with torch.profiler.profile(', 0), ('def register_backward_hook', 1),
    ('// 主机代码', 2), ('// 设备代码', 3), ('@torch.compile', 4),
    ('export TORCH_LOGS', 5), ('@triton.jit def triton_', 6), ('@triton.jit def elu_kernel', 7),
    ('__global__ void matmul_naive', 8), ('const int x = blockIdx', 9),
    ('// 将指针设置到起始元素', 10), ('import torch import torch.distributed as dist', 11),
    ('Before broadcast on rank 0', 12), ('def example_reduce():', 13),
    ('Before reduce on rank 0', 14), ('def example_all_reduce', 15),
    ('Before all_reduce on rank 0', 16), ('def example_gather', 17),
    ('Before gather on rank 0', 18), ('def example_all_gather', 19),
    ('Before all_gather on rank 0', 20), ('def example_scatter', 21),
    ('Rank 0: Tensor to scatter', 22), ('def example_reduce_scatter', 23),
    ('Before ReduceScatter on rank 0', 24), ('def example_barrier', 25),
    ('Rank 0 sleeps 0 seconds', 26), ('def profile_pytorch', 27),
    ('import torch import torch.nn.functional as F', 28),
    ('ncu --set full python', 29), ('ncu --set full -o output', 30),
    ('#include', 31), ('import torch from torch.utils.cpp_extension', 32),
]
LANG = {'python': 'python', 'bash': 'bash', 'clike': 'cpp'}
replacements = []
used = set()
for sig, bi in SIGS:
    hits = [(a, b) for a, b, pl in paras if pl[0].lstrip().startswith(sig)]
    if len(hits) != 1:
        raise SystemExit(f'signature {sig!r} matched {len(hits)} paragraphs')
    a, b = hits[0]
    lang = 'cpp' if bi in (2, 3) else LANG[blocks[bi]['lang']]
    fence = f'```{lang}\n{blocks[bi]["code"]}\n```'
    replacements.append((a, b, fence))
    used.add(bi)
assert used == set(range(33)), used ^ set(range(33))

EMBEDS = [
    ('👉 Picotron 中带重叠的朴素 DP 实现（点击展开）', 'https://github.com/huggingface/picotron/blob/0035cce0e04afd6192763b11efe50010d8ad0f71/picotron/data_parallel/data_parallel.py#L10-L60'),
    ('👉 Picotron 中的分桶 DP 实现（点击展开）', 'https://github.com/huggingface/picotron/blob/0035cce0e04afd6192763b11efe50010d8ad0f71/picotron/data_parallel/data_parallel.py#L62-L171'),
    ('👉 Picotron 中的列并行 TP 实现（点击展开）', 'https://github.com/huggingface/picotron/blob/1004ae37b87887cde597c9060fb067faa060bafe/picotron/tensor_parallel/tensor_parallel.py#L54-L123'),
    ('👉 Picotron 中的行并行 TP 实现（点击展开）', 'https://github.com/huggingface/picotron/blob/1004ae37b87887cde597c9060fb067faa060bafe/picotron/tensor_parallel/tensor_parallel.py#L125-L189'),
    ('👉 Picotron 中的 AFAB PP 实现（点击展开）', 'https://github.com/huggingface/picotron/blob/0035cce0e04afd6192763b11efe50010d8ad0f71/picotron/pipeline_parallel/pipeline_parallel.py#L54-L83'),
    ('👉 Picotron 中的 1F1B PP 实现（点击展开）', 'https://github.com/huggingface/picotron/blob/0035cce0e04afd6192763b11efe50010d8ad0f71/picotron/pipeline_parallel/pipeline_parallel.py#L85-L145'),
]
for summary, url in EMBEDS:
    hits = [i for i, l in enumerate(lines) if l.strip() == summary]
    if len(hits) != 1:
        raise SystemExit(f'embed summary {summary!r} matched {len(hits)} lines')
    i = hits[0]
    target = urllib.parse.quote(url, safe='')
    html = (f'<details class="picotron-embed"><summary>{summary}</summary>\n'
            f'<script src="https://github.com/embed-v2.js?target={target}'
            f'&style=github&type=code&showBorder=on&showLineNumbers=on&showFileMeta=on&showFullPath=on&showCopy=on"></script>\n'
            f'</details>')
    replacements.append((i, i, html))

for a, b, rep in sorted(replacements, reverse=True):
    lines[a:b + 1] = rep.split('\n')
md_path.write_text('\n'.join(lines))
print('restored 33 code blocks + 6 picotron embeds')