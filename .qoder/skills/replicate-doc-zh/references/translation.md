# Translation fluency & asset reconciliation

Two defect classes that a rendering audit cannot catch: a faithful-but-unidiomatic
translation, and a silently dropped visual asset. Both are mandatory passes before delivery.

## A. Fluency / glossary pass

The 1:1 translation must read as native Chinese prose, not a word-for-word glossary lookup.

### Keep professional terms in English (do NOT force a calque)

A Chinese ML reader expects established technical terms in English. Translating them into
Chinese coinages reads worse than leaving them English. **Default: keep the English term and
wrap Chinese grammar around it**, with pangu spacing (one space between CJK and the English
term, no space between the term and CJK punctuation):

- batch size → **batch size** (NOT 批大小 / 批次大小 / 批量大小). "a large batch size" →
  "较大的 batch size"; "batch size 越小"; "目标 batch size"; "全局 batch size".
- micro-batch (size) → **micro-batch (size)**; global batch size → **global batch size**.
- Already-English tokens stay English: ZeRO, FSDP, TP/PP/DP/SP/CP/EP, bf16/fp8,
  all-reduce / all-gather / reduce-scatter / all-to-all, FlashAttention, mbs/gbs/bs.
- When the original gives "中文（English）" and you switch the term to English, DROP the now
  redundant parenthetical: "批大小（batch size，bs）" → "batch size（bs）", not
  "batch size（batch size，bs）".

Terms WITH a natural, standard Chinese rendering stay Chinese (don't over-anglicize):
梯度 gradient, 激活值 activation, 显存 GPU memory, 吞吐量 throughput, 张量并行 tensor
parallelism, 前向/反向传播 forward/backward pass, 气泡 bubble, 分片 sharding. The test:
does a Chinese practitioner say the English word aloud, or a settled Chinese word? batch size
is said in English; 梯度 is said in Chinese.

Apply the choice consistently across the WHOLE book (grep every variant), and keep CJK
spacing clean: "较大的 batch size 很有用", "时间：batch size 越小" (no gap after ，/：).

### Calque patterns to hunt (grep the finished md)

| English | Wrong (calque) | Native |
|---|---|---|
| a large batch size | 大批大小 / 较大的批大小 | 较大的 batch size |
| a small batch size | 小批大小 | 较小的 batch size |
| large/long sequence | 大序列长度 | 较长的序列 / 更大的序列长度 |
| memory usage (GPU) | 内存使用 | 显存占用 |
| pink (figure color) | 红色 | 粉色 |

General rule: an English adjective+noun compound ("large batch size") is NOT a Chinese
adjective+noun compound ("大批大小"). Either keep the English term with a Chinese degree
phrase (较大的 batch size) or, for terms that stay Chinese, use a measure/degree phrase
(较大的 / 更大的 / 较小的). Re-read each sentence aloud; if it sounds like a dictionary entry
rather than a sentence, rewrite it.

### Terminology glossary (pick ONE rendering, apply everywhere)

- batch size → **batch size** (English; NOT 批大小/批次大小/批量大小 mixed across sections)
- micro-batch size → **micro-batch size**; global batch size → **global batch size**
- gradient → 梯度; gradient accumulation → 梯度累积
- activation → 激活值; activation recomputation/checkpointing → 激活重计算
- throughput → 吞吐量; latency → 延迟
- GPU memory → 显存; host/CPU memory → 内存 (legitimately different — do NOT unify)
- tensor/pipeline/data/sequence/context parallelism → 张量/流水线/数据/序列/上下文并行
- ZeRO / sharding → ZeRO / 分片; checkpoint → 检查点
- forward/backward pass → 前向/反向传播; bubble → 气泡

Build this glossary BEFORE translating, then grep the finished md for every variant of each
term to catch drift. Consistency across a 14-section book is a real defect source.

### Native-reader review checklist

- Every paragraph reads as a sentence, not a glossary entry (no calques above).
- No awkward 的-chains (的的的), no mistranslated colors/quantities/units.
- Professional terms kept English per the policy above; no leftover English *sentences/clauses*
  in body prose (individual English terms and figure-internal English are intentional).
- Technical terms match the glossary everywhere; 显存 vs 内存 used correctly by context.
- Headings, captions, note-boxes, UI chrome Chinese; figure-internal text English.

This pass is separate from the rendering audit: a page can render perfectly and still read
badly. Delegate a full-book fluency read to a subagent if the document is long, then review
each proposed fix before editing the source md.

## B. Asset reconciliation vs the original

A rendering audit only checks what IS present; it cannot tell you a figure is MISSING.
Reconcile against the original deployed HTML, section by section.

```bash
python3 scripts/reconcile_assets.py original.html replica.html [--ignore extra,basenames]
```

The script:
1. Strips `<!--.*?-->` from both docs (originals comment out draft/placeholder figures).
2. Splits at `<h2>` boundaries; section order must match.
3. Per section compares: content `<img>` basenames, interactive hover-SVG containers
   (`class="svg-container" id="svg-…"`), and `<audio>` element counts.
4. Excludes theme icons (sun/moon) and the static fallback `<img>` each original ships for
   an interactive widget — auto-detected from the replica's Plotly div ids and `svg-` ids,
   because the replica renders the LIVE widget instead of the fallback image.

Exit 0 = every section's content images/svg/audio match. Any mismatch names the section and
the missing/extra asset. Restore dropped interactive SVGs and audio per `pitfalls.md`
(Assets & embeds), then re-run until reconciled.

### Why naive counts over-report

Counting raw `<img>` against the original flags ~19 "missing" figures that are NOT content:
commented-out placeholders, per-widget static fallbacks, and theme icons. Always strip
comments and exclude widget-fallbacks/icons first; only then is the count meaningful
(here: 78 content images, 2 interactive SVGs, 5 audio — all matched).