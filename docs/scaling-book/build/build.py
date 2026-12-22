#!/usr/bin/env python3
"""Build the Chinese replica of "How to Scale Your Model" (jax-ml/scaling-book, MIT).
One self-contained HTML page per chapter + Markdown deliverables. Never hand-edit
the deliverables; edit build/zh/*.md and rerun."""
import re, json, sys
from pathlib import Path
import markdown
from markdown.extensions.toc import slugify_unicode
import mathwrap

BUILD = Path(__file__).parent
OUT = BUILD.parent
META = json.loads((BUILD / 'meta.json').read_text())
ORDER = [m['slug'] for m in META]

ZH_TITLES = {
    'index': ('如何扩展你的模型', 'TPU 上 LLM 的系统观 · 第 0 部分：引言'),
    'roofline': ('Roofline 分析简介', '算法受限于三件事：计算、通信与内存。用它们估算算法能跑多快。'),
    'tpus': ('如何理解 TPU', 'TPU 如何工作？这又如何影响我们能训练和部署的模型？'),
    'sharding': ('分片矩阵及其乘法', '以我们最喜欢的运算——（分片）矩阵乘法——来讲清楚模型分片与多 TPU 并行。'),
    'transformers': ('你需要知道的全部 Transformer 数学', 'Transformer 前向与反向各用多少 FLOPs？参数量怎么算？KV cache 多大？'),
    'training': ('如何为训练并行化 Transformer', 'FSDP、Megatron 分片、流水线并行：给定芯片数，如何最高效地训练给定规模的模型？'),
    'applied-training': ('在 TPU 上训练 LLaMA 3', '如何在 TPU 上训练 LLaMA 3？要多久？花多少钱？'),
    'inference': ('Transformer 推理全解', '训练好的模型要部署服务。推理引入了延迟这一新维度，也改变了内存格局。'),
    'applied-inference': ('在 TPU 上服务 LLaMA 3', '在 TPU v5e 上服务 LLaMA 3 要花多少钱？延迟与吞吐量如何权衡？'),
    'profiling': ('如何剖析 TPU 代码', '真实 LLM 从不象理论那么简单。讲清 JAX + XLA 栈，并用 profiler 调试真实问题。'),
    'jax-stuff': ('用 JAX 为 TPU 编程', 'JAX 提供了一组神奇的并行 API，但你得知道怎么用。有趣的例子与习题。'),
    'conclusion': ('结语与延伸阅读', '关于 TPU 与 LLM 的收尾思考与延伸阅读。'),
    'gpus': ('如何理解 GPU', '番外篇：GPU 如何工作、如何组网，以及它们的 roofline 与 TPU 有何不同。'),
}
PART_LABEL = {s: (f'第 {i} 部分' if i else '第 0 部分') for i, s in enumerate(ORDER)}
SHORT_TITLE = {
    'index': '引言', 'roofline': 'Roofline 简介', 'tpus': 'TPU 全解', 'sharding': '分片矩阵乘法',
    'transformers': 'Transformer 数学', 'training': '训练并行化', 'applied-training': '训练 LLaMA 3',
    'inference': '推理全解', 'applied-inference': '服务 LLaMA 3', 'profiling': '性能剖析',
    'jax-stuff': 'JAX 编程', 'conclusion': '结语', 'gpus': 'GPU 全解',
}
AUTHORS = [('Jacob Austin', 'https://www.jacobaustin.org/'), ('Sholto Douglas', 'https://x.com/_sholtodouglas'),
           ('Roy Frostig', 'https://cs.stanford.edu/~rfrostig/'), ('Anselm Levskaya', 'https://anselmlevskaya.com/'),
           ('Charlie Chen', 'https://x.com/charliexychen'), ('Sharad Vikram', 'https://sharadvikram.com/'),
           ('Federico Lebron', 'https://fedelebron.com/'), ('Peter Choy', 'https://x.com/pchoy95'),
           ('Vinay Ramasesh', 'https://x.com/vinayramasesh'), ('Albert Webson', 'https://representation.ai/'),
           ('Reiner Pope', 'https://x.com/reinerpope')]

WIDGET_TITLES = {
    'plotly-training-roofline': '混合 FSDP/TP 的 MLP roofline（拖动滑块改变 FSDP/TP 切分）',
    'plotly-pareto': 'LLaMA 3-70B 延迟/吞吐量 Pareto 前沿（拖动滑块改变上下文长度）',
    'plotly-latency_breakdown_log': 'LLaMA 3-70B 解码步时间分解（拖动滑块改变上下文长度）',
}

def page(slug):
    return 'index-zh.html' if slug == 'index' else f'{slug}-zh.html'

def read_zh(slug):
    if slug == 'gpus':
        parts = [BUILD / 'zh' / 'gpus.part1.md', BUILD / 'zh' / 'gpus.part2.md']
        return '\n\n'.join(p.read_text().strip() for p in parts)
    return (BUILD / 'zh' / f'{slug}.md').read_text()

# ---- math wrap: like mathwrap.wrap_math but passes through already-delimited
# display paragraphs (the book source ships explicit $$...$$) ----
def demote_inline_display(text):
    # Jekyll converts $$...$$ to display \[...\] only when the block is its own
    # paragraph; glued into a paragraph (even multi-line) it becomes inline.
    # Single-line $$ embedded in prose is always inline. Demoted multi-line
    # blocks collapse to one line so the inline stash regex stays line-safe.
    fence_spans = []
    in_fence = False
    off = 0
    for l in text.split('\n'):
        if re.fullmatch(r'`{3,}[^`]*', l.strip()):
            if not in_fence:
                fence_start = off
            else:
                fence_spans.append((fence_start, off + len(l)))
            in_fence = not in_fence
        off += len(l) + 1
    def in_code(a, b):
        return any(s <= a and b <= e for s, e in fence_spans)
    def own_paragraph(a, b):
        ls = text.rfind('\n', 0, a) + 1
        le = text.find('\n', b)
        prv = text[:ls]
        nxt = text[le + 1:] if le >= 0 else ''
        prev_blank = prv == '' or prv.endswith('\n\n')
        next_blank = nxt == '' or nxt.startswith('\n')
        la = text[ls:text.find('\n', a)].strip()
        lb = text[text.rfind('\n', 0, b) + 1:le if le >= 0 else len(text)].strip()
        whole_line = la == m.group(0) if '\n' not in m.group(0) else la.startswith('$$')
        return prev_blank and next_blank and whole_line and lb.endswith('$$')
    out, pos = [], 0
    for m in re.finditer(r'\$\$.*?\$\$', text, re.S):
        a, b = m.start(), m.end()
        if in_code(a, b) or own_paragraph(a, b):
            continue
        inner = m.group(0)[2:-2].replace('\n', ' ')
        out.append(text[pos:a]); out.append('$' + inner + '$'); pos = b
    out.append(text[pos:])
    return ''.join(out)

def wrap_book(text):
    text = demote_inline_display(text)
    # escaped currency dollars must not pair into math spans; entity survives markdown
    out, in_fence = [], False
    for l in text.split('\n'):
        if re.fullmatch(r'`{3,}[^`]*', l.strip()):
            in_fence = not in_fence
        elif not in_fence:
            l = l.replace('\\$', '&#36;')
        out.append(l)
    text = '\n'.join(out)
    # normalize multi-line $$ blocks glued to prose into standalone paragraphs
    lines, in_fence, in_display = [], False, False
    for l in text.split('\n'):
        if re.fullmatch(r'`{3,}[^`]*', l.strip()):
            in_fence = not in_fence; lines.append(l); continue
        if in_fence:
            lines.append(l); continue
        s = l.strip()
        if not in_display and s.startswith('$$') and not (s.endswith('$$') and len(s) > 4):
            if lines and lines[-1].strip() != '':
                lines.append('')
            in_display = True
            lines.append(l)
            if s == '$$':
                pass
            continue
        if in_display:
            if s == '':
                continue  # blank lines inside a display block must not split it
            lines.append(l)
            if s.endswith('$$'):
                in_display = False
                lines.append('')
            continue
        lines.append(l)
    text = '\n'.join(lines)
    out_lines, para, in_fence = [], [], False
    def flush():
        nonlocal para
        if not para:
            return
        joined = '\n'.join(para)
        if mathwrap.MEDIA.fullmatch(joined):
            out_lines.append(joined); para = []; return
        stripped = joined.strip()
        if stripped.startswith('$$') and stripped.endswith('$$') and len(stripped) > 4:
            out_lines.append(joined); para = []; return
        # The original typesets only explicit delimiters; bare TeX in prose or
        # code stays plain text. No seeding, no bare-paragraph display promotion.
        out_lines.extend(para)
        para = []
    for l in text.split('\n'):
        if re.fullmatch(r'`{3,}[^`]*', l.strip()):
            flush(); in_fence = not in_fence; out_lines.append(l); continue
        if in_fence:
            out_lines.append(l); continue
        if mathwrap.WIDGET.search(l):
            flush(); out_lines.append(l); out_lines.append(''); continue
        if l.strip() == '':
            flush(); out_lines.append(l); continue
        para.append(l)
    flush()
    text = '\n'.join(out_lines)
    store = []
    def stash(m):
        store.append(m.group(0))
        return f'MATHZ{len(store) - 1}Z'
    text = re.sub(r'\$\$.*?\$\$', stash, text, flags=re.S)
    text = re.sub(r'\$[^$\n]+?\$', stash, text)
    return text, store

def render_toc(tokens):
    out = ['<ul>']
    for t in tokens:
        out.append(f'<li><a href="#{t["id"]}" data-level="{t["level"]}">{t["name"]}</a>')
        if t.get('children'):
            out.append(render_toc(t['children']))
        out.append('</li>')
    out.append('</ul>')
    return ''.join(out)

def build_chapter(slug):
    text = read_zh(slug)
    text = text.replace('(/assets/', '(assets/')
    # drop authoring HTML comments (e.g. commented-out old equations) but keep widget tokens
    text = re.sub(r'<!--(?!WIDGET:).*?-->', '', text, flags=re.S)
    text, store = wrap_book(text)
    md = markdown.Markdown(extensions=['tables', 'fenced_code', 'sane_lists', 'toc',
                                       'attr_list', 'md_in_html', 'footnotes'],
                           extension_configs={'toc': {'slugify': slugify_unicode, 'permalink': False}})
    body = md.convert(text)
    body = mathwrap.restore(body, store)

    # widgets -> local plotly iframes (figure-internal text stays English)
    for name, title in WIDGET_TITLES.items():
        token = f'<!--WIDGET:{name}-->'
        if token in body:
            fname = name.removeprefix('plotly-')
            body = body.replace(token,
                f'<div class="widget-frame l-body-outset"><iframe src="assets/plotly/{fname}.html" '
                f'title="{title}" loading="lazy" style="aspect-ratio:16/10"></iframe></div>')
    if '<!--WIDGET:' in body:
        raise SystemExit(f'{slug}: unreplaced widget token')

    # standalone image paragraphs -> outset figures
    body = re.sub(r'<p>(<a[^>]*>)?\s*(<img[^>]+>)\s*(</a>)?</p>',
                  lambda m: f'<figure class="l-body-outset">{m.group(1) or ""}{m.group(2)}{m.group(3) or ""}</figure>',
                  body)
    # italic 图 captions -> figcaption inside preceding figure
    body = re.sub(r'(<figure class="l-body-outset">.*?</figure>)\s*<p><em>(图[：:].*?)</em></p>',
                  lambda m: m.group(1)[:-len('</figure>')] + f'<figcaption>{m.group(2)}</figcaption></figure>',
                  body, flags=re.S)
    # tables
    body = body.replace('<table>', '<div class="table-wrap"><table>').replace('</table>', '</table></div>')
    # headerless tables in the original (empty header row added for markdown): drop the empty thead
    def drop_empty_thead(m):
        t = m.group(0)
        head = re.search(r'<thead>.*?</thead>', t, re.S)
        if head and not re.sub(r'<[^>]+>|\s', '', head.group(0)):
            return t.replace(head.group(0), '')
        return t
    body = re.sub(r'<table>.*?</table>', drop_empty_thead, body, flags=re.S)
    def add_colgroup(m):
        table = m.group(0)
        head = table.split('</thead>')[0]
        ncol = len(re.findall(r'<th\b', head))
        if ncol >= 2:
            w = round(100 / ncol, 2)
            cols = ''.join(f'<col style="width:{w}%">' for _ in range(ncol))
            cls = ' class="cols-8"' if ncol >= 8 else ''
            return table.replace('<table>', '<table' + cls + '>' + cols, 1)
        return table
    body = re.sub(r'<table>.*?</table>', add_colgroup, body, flags=re.S)

    # hero
    zh_title, subtitle = ZH_TITLES[slug]
    idx = ORDER.index(slug)
    author_html = '、'.join(f'<a href="{u}">{n}</a>' for n, u in AUTHORS)
    byline = (f'<div class="byline"><div class="byline-grid">'
              f'<div><h3>作者</h3><p>{author_html}</p></div>'
              f'<div><h3>发布时间</h3><p>2025 年 2 月 4 日</p></div>'
              f'<div><h3>原文许可</h3><p><a href="https://opensource.org/license/mit">MIT</a>（Google LLC）</p></div>'
              f'</div></div>')
    hero = (f'<header class="title-block"><div class="title-inner">'
            f'<p class="part-label">{PART_LABEL[slug]} · {SHORT_TITLE[slug]}</p>'
            f'<h1>{zh_title}</h1><p class="subtitle">{subtitle}</p></div>{byline}'
            f'<div class="article-rule"></div></header>')

    # pager
    def pager_link(i, direction):
        if i < 0 or i >= len(ORDER):
            return f'<a class="{direction} disabled"></a>'
        s = ORDER[i]
        label = '上一章' if direction == 'prev' else '下一章'
        return (f'<a class="{direction}" href="{page(s)}"><span class="pager-dir">{label} · {PART_LABEL[s]}</span>'
                f'<span class="pager-title">{ZH_TITLES[s][0]}</span></a>')
    pager = f'<nav class="pager">{pager_link(idx-1, "prev")}{pager_link(idx+1, "next")}</nav>'

    body = hero + '<main class="l-body">' + body + pager + '</main>'

    # header bar
    prev_a = (f'<a href="{page(ORDER[idx-1])}">← 上一章</a>' if idx > 0 else '<a class="disabled">← 上一章</a>')
    next_a = (f'<a href="{page(ORDER[idx+1])}">下一章 →</a>' if idx < len(ORDER) - 1 else '<a class="disabled">下一章 →</a>')
    header = (f'<a class="book-title" href="index-zh.html">如何扩展你的模型</a>'
              f'<span class="bar-part">{PART_LABEL[slug]} · {zh_title}</span>'
              f'<span class="bar-nav">{prev_a}{next_a}</span>')

    booktoc = ''
    for s in ORDER:
        cur = ' class="current"' if s == slug else ''
        booktoc += f'<li><a href="{page(s)}"{cur}>{PART_LABEL[s]} · {SHORT_TITLE[s]}</a></li>'

    toc_tokens = md.toc_tokens
    toc_html = render_toc(toc_tokens)

    attribution = (
        f'本页为 <a href="https://jax-ml.github.io/scaling-book/{"" if slug == "index" else slug}">《How to Scale Your Model》'
        f'{PART_LABEL[slug]}</a> 的中文翻译副本，原文作者 Austin et al.（Google DeepMind，2025），'
        f'原文以 <a href="https://github.com/jax-ml/scaling-book/blob/main/LICENSE">MIT 许可</a>发布。'
        f'翻译保留原文结构、公式与图片；图内文字保留英文。译文仅供参考，如有歧义以原文为准。')
    footer = (
        f'《How to Scale Your Model》中文版 · 原文：Austin et al., Google DeepMind, 2025 · '
        f'<a href="https://jax-ml.github.io/scaling-book/">英文原书</a> · '
        f'<a href="https://github.com/jax-ml/scaling-book">源码仓库</a> · '
        f'引用格式：Austin et al., "How to Scale Your Model", Google DeepMind, online, 2025.')

    template = (BUILD / 'template.html').read_text()
    page_html = (template.replace('{{TITLE}}', f'{zh_title} · 如何扩展你的模型')
                 .replace('{{HEADER}}', header).replace('{{BOOKTOC}}', booktoc)
                 .replace('{{TOC}}', toc_html).replace('{{CONTENT}}', body)
                 .replace('{{ATTRIBUTION}}', attribution).replace('{{FOOTER}}', footer))
    (OUT / page(slug)).write_text(page_html)

    # markdown deliverable
    md_text = read_zh(slug)
    md_text = re.sub(r'<!--(?!WIDGET:).*?-->', '', md_text, flags=re.S)
    md_text = demote_inline_display(md_text)
    for name in WIDGET_TITLES:
        md_text = md_text.replace(f'<!--WIDGET:{name}-->',
                                  f'> 📊 交互图表（{WIDGET_TITLES[name]}）：Markdown 无法嵌入交互组件，请打开同目录的 `{page(slug)}` 查看与操作。')
    (OUT / f'{slug}-zh.md').write_text(md_text)
    disp = sum(1 for m in store if m.startswith('$$'))
    print(f'{slug}: math spans {len(store)} (display {disp}, inline {len(store) - disp}), '
          f'headings {len(toc_tokens)}, {len(page_html)/1e6:.2f} MB')
    return {'total': len(store), 'display': disp, 'inline': len(store) - disp}

if __name__ == '__main__':
    targets = sys.argv[1:] or ORDER
    counts = {}
    for slug in targets:
        counts[slug] = build_chapter(slug)
    (BUILD / 'math_counts.json').write_text(json.dumps(counts))
    print('done')