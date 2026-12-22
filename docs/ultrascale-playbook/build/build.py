#!/usr/bin/env python3
"""Build the Chinese replica of The Ultra-Scale Playbook (original: Apache-2.0, HuggingFace)."""
import re, html as htmlmod, json
from pathlib import Path
import markdown
from markdown.extensions.toc import slugify_unicode

BUILD = Path(__file__).parent
OUT = BUILD.parent
SRC = BUILD / 'ultra_blog_zh.md'

text = SRC.read_text()
text = text.replace('(/assets/images/', '(assets/images/')

# ---------- 1. widget placeholders ----------
text = text.replace('{{{fragment-banner}}}', '<!--WIDGET:banner-->')

lines = text.split('\n')
# calculator: replace label block from "显存占用明细" through "预设：" line
try:
    a = next(i for i, l in enumerate(lines) if l.strip() == '显存占用明细')
    b = next(i for i, l in enumerate(lines) if l.startswith('预设：'))
    lines[a:b + 1] = ['<!--WIDGET:calculator-->']
except StopIteration:
    raise SystemExit('calculator block not found')
text = '\n'.join(lines)

ANCHORS = [
    ('扫描了大量可能的分布式训练布局和模型规模', 'benchmarks_interactive'),
    ('那里有一份如何剖析你的模型的完整教程', 'memory-profile'),
    ('例如对 Llama 模型', 'memusage_activations'),
    ('如何在节省显存和重计算代价之间取得漂亮的平衡：', 'memory-recomputation'),
    ('让我们通过一些基准测试来看看实际发生的情况：', 'dp_scaling'),
    ('例如 70B → 140GB（=133GiB）', 'dp_ourjourney_memoryusage'),
    ('只能用很短的序列长度来训练', 'zero3_memoryusage'),
    ('让我们更仔细地看看随着 TP 并行度扩大时的权衡：', 'tp_scaling'),
    ('让我们在一个 70B 参数的模型上看看这个效果：', 'tp_memoryusage'),
    ('来看看这对我们之前的 70B 模型例子意味着什么：', 'tp_sp_memoryusage'),
    ('测量随 TP+SP 扩展时的吞吐量和显存利用率：', 'tp_sp_scaling'),
    ('让我们来看看上下文并行（CP）能如何帮到我们：', 'cp_8Bmemoryusage'),
    ('（每个节点有 8 块 GPU）', 'pp_comm_bandwidth'),
    ('我们会详细比较这两种技术', 'pp_memoryusage'),
    ('的则是交错配置', 'pp_bubblesize'),
    ('下面是一个 FP8 训练中典型的发散损失曲线的例子：', 'fp8_training_loss_curves'),
    ('它大致看起来是这样的：', 'first_steps_simple_training', 0),
    ('它大致看起来是这样的：', 'activation_recomputation', 1),
]
lines = text.split('\n')
for anchor, name, *occ in ANCHORS:
    idx = [i for i, l in enumerate(lines) if anchor in l]
    if not idx:
        raise SystemExit(f'anchor not found for {name}: {anchor}')
    i = idx[occ[0] if occ else 0]
    while i + 1 < len(lines) and lines[i + 1].strip() != '':
        i += 1
    lines[i + 1:i + 1] = ['', f'<!--WIDGET:{name}-->']
text = '\n'.join(lines)

# ---------- 2. math ----------
# md export hard-wrapped some formulas mid-expression; rejoin so wrapping sees them whole
while '\\cdot\n' in text:
    text = text.replace('\\cdot\n', '\\cdot ')
CJK = re.compile(r'[\u4e00-\u9fff\u3000-\u303f\uff00-\uffef]')
MATH_CHARS = set('ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_{}()^+-*/=.,:<>|\\')
SUBSUP = re.compile(r'(?:[A-Za-z][A-Za-z0-9]*|\d+(?:\.\d+)?)\\?[_^](?:\{[^}]*\}|[A-Za-z0-9]+)')

def has_backslash(s):
    return re.search(r'\\[a-zA-Z]+', s)

def has_math(s):
    return has_backslash(s) or SUBSUP.search(s)

def word_ok(w):
    return len(w) == 1 or any(c in w for c in '_0123456789\\^{}()+-*/=<>')

def wrap_inline(line):
    # skip regions already inside explicit math, and markdown link URLs
    existing = [(m.start(), m.end()) for m in re.finditer(r'\$\$.*?\$\$|\$[^$\n]+?\$', line)]
    url_spans = [(m.start(), m.end()) for m in re.finditer(r'\]\([^)]*\)', line)]
    url_spans += [(m.start(), m.end()) for m in re.finditer(r'!\[[^\]]*\]\([^)]*\)', line)]
    url_spans += [(m.start(), m.end()) for m in re.finditer(r'<[^>]*>', line)]
    url_spans += [(m.start(), m.end()) for m in re.finditer(r'https?://[^\s)<>\]]+', line)]
    def in_skip(i):
        return any(a <= i < b for a, b in existing + url_spans)
    seeds = [(m.start(), m.end()) for m in re.finditer(r'\\[a-zA-Z]+', line)]
    seeds += [(m.start(), m.end()) for m in SUBSUP.finditer(line)]
    spans = []
    for s, e in seeds:
        if in_skip(s):
            continue
        while s > 0 and line[s - 1] in MATH_CHARS:
            s -= 1
        while e < len(line) and line[e] in MATH_CHARS:
            e += 1
        changed = True
        while changed:
            changed = False
            # extend right across space
            if e < len(line) and line[e] == ' ':
                j = e
                while j < len(line) and line[j] == ' ':
                    j += 1
                k = j
                while k < len(line) and line[k] in MATH_CHARS:
                    k += 1
                w = line[j:k]
                if w and word_ok(w):
                    e = k; changed = True
            # extend left across space
            if s > 0 and line[s - 1] == ' ':
                j = s - 1
                while j > 0 and line[j - 1] == ' ':
                    j -= 1
                k = j
                while k > 0 and line[k - 1] in MATH_CHARS:
                    k -= 1
                w = line[k:j]
                if w and word_ok(w):
                    s = k; changed = True
        spans.append((s, e))
    # merge overlaps
    merged = []
    for s, e in sorted(spans):
        if merged and s <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(e, merged[-1][1]))
        else:
            merged.append((s, e))
    out, prev = [], 0
    for s, e in merged:
        span = line[s:e].replace('\\\\_', '\\_')
        out.append(line[prev:s]); out.append('$' + span + '$'); prev = e
    out.append(line[prev:])
    return ''.join(out)

def protect_code(line):
    """split off inline code spans; return list of (is_code, chunk)"""
    parts = re.split(r'(`[^`]*`)', line)
    return [(p.startswith('`') and p.endswith('`') and len(p) > 1, p) for p in parts]

lines = text.split('\n')
out_lines = []
in_fence = False
para = []  # accumulate paragraph lines for display-math detection

def flush_para():
    global para
    if not para:
        return
    joined = '\n'.join(para)
    if re.fullmatch(r'\s*!?\[[^\]]*\]\([^)]*\)\s*', joined):
        out_lines.append(joined)
        para = []
        return
    is_table = any(l.lstrip().startswith('|') for l in para)
    is_list = any(re.match(r'^\s*([*+-]|\d+\.)\s', l) for l in para)
    if has_math(joined) and not CJK.search(joined) and not is_table and not is_list and not joined.lstrip().startswith('#') and not re.search(r'<[a-zA-Z/]', joined):
        body = joined.replace('\\\\_', '\\_')
        out_lines.append('$$' + body + '$$')
    else:
        for l in para:
            if has_math(l) and not l.lstrip().startswith('#'):
                chunks = protect_code(l)
                l = ''.join(c if is_code else wrap_inline(c) for is_code, c in chunks)
            out_lines.append(l)
    para = []

for l in lines:
    if l.strip().startswith('```'):
        flush_para(); in_fence = not in_fence; out_lines.append(l); continue
    if in_fence:
        out_lines.append(l); continue
    if l.strip().startswith('<!--WIDGET:'):
        flush_para(); out_lines.append(l); out_lines.append(''); continue
    if l.strip() == '':
        flush_para(); out_lines.append(l); continue
    para.append(l)
flush_para()
text = '\n'.join(out_lines)

# protect math from markdown
math_store = []
def stash(m):
    math_store.append(m.group(0))
    return f'MATHZ{len(math_store) - 1}Z'
text = re.sub(r'\$\$.*?\$\$', stash, text, flags=re.S)
text = re.sub(r'\$[^$\n]+?\$', stash, text)

# ---------- 3. markdown -> html ----------
md = markdown.Markdown(extensions=['tables', 'fenced_code', 'sane_lists', 'toc'],
                       extension_configs={'toc': {'slugify': slugify_unicode, 'permalink': False}})
body = md.convert(text)
for i, m in enumerate(math_store):
    body = body.replace(f'MATHZ{i}Z', m)

# ---------- 4. widgets ----------
# figure-internal text (titles, axes, legends, hover) stays in the original English
calculator = (BUILD / 'calculator.html').read_text()
def widget_html(name):
    if name == 'calculator':
        return f'<div class="calc-frame">{calculator}</div>'
    frag = (BUILD / 'fragments' / f'{name}.html').read_text()
    if name == 'banner':
        frag = frag.replace('"type":"scattergl"', '"type":"scatter"')
        return f'<div class="banner-frame">{frag}</div>'
    return f'<div class="widget-frame l-body-outset"><div class="widget-scroll">{frag}</div></div>'

# interactive hover-SVGs: inline the original SVG (its fetch() fails on file://)
SVG_WIDGETS = ['first_steps_simple_training', 'activation_recomputation']
hover_js = (BUILD / 'svgjs' / 'hover.js').read_text()
for name in SVG_WIDGETS:
    svg = (BUILD / 'svgjs' / f'{name}.svg').read_text()
    (BUILD / 'fragments' / f'{name}.html').write_text(
        f'<div class="svg-container" id="svg-{name}">{svg}</div>'
        f'<div class="info" id="svg-{name}-info">Hover over the network elements to see their details</div>'
        f'<script>{hover_js.replace("__NAME__", name)}</script>')

for name in ['banner', 'calculator', 'benchmarks_interactive', 'memory-profile', 'memusage_activations',
             'memory-recomputation', 'dp_scaling', 'dp_ourjourney_memoryusage', 'zero3_memoryusage',
             'tp_scaling', 'tp_memoryusage', 'tp_sp_memoryusage', 'tp_sp_scaling', 'cp_8Bmemoryusage',
             'pp_comm_bandwidth', 'pp_memoryusage', 'pp_bubblesize', 'fp8_training_loss_curves'] + SVG_WIDGETS:
    token = f'<!--WIDGET:{name}-->'
    if token not in body:
        raise SystemExit(f'widget token missing in html: {name}')
    body = body.replace(token, widget_html(name))

# picotron code embeds: GitHub embed-v2.js cannot load from file://, render the pinned source statically
import urllib.parse
def embed_repl(m):
    target = urllib.parse.unquote(m.group(1))
    mm = re.search(r'blob/([0-9a-f]{40})/([^#]+)#L(\d+)-L(\d+)', target)
    commit, path, a, b = mm.group(1), mm.group(2), int(mm.group(3)), int(mm.group(4))
    src = (BUILD / 'picotron' / Path(path).name).read_text().split('\n')
    b = min(b, len(src))
    code = htmlmod.escape('\n'.join(src[a - 1:b]))
    gutter = '\n'.join(str(i) for i in range(a, b + 1))
    url = f'https://github.com/huggingface/picotron/blob/{commit}/{path}#L{a}-L{b}'
    return (f'<div class="picotron-code"><div class="picotron-meta">'
            f'<a href="{url}" target="_blank" rel="noopener">{path} · L{a}–L{b}</a></div>'
            f'<div class="picotron-body"><pre class="picotron-gutter" aria-hidden="true">{gutter}</pre>'
            f'<pre><code class="language-python">{code}</code></pre></div></div>')
body, n_embeds = re.subn(r'<script src="https://github\.com/embed-v2\.js\?target=([^"]+)"></script>', embed_repl, body)
if n_embeds != 6:
    raise SystemExit(f'picotron embeds replaced: {n_embeds}, expected 6')

# ---------- 5. postprocess ----------
# standalone image paragraphs -> outset figures
body = re.sub(r'<p>(<a[^>]*>)?\s*(<img[^>]+>)\s*(</a>)?</p>',
              lambda m: f'<figure class="l-body-outset">{m.group(1) or ""}{m.group(2)}{m.group(3) or ""}</figure>',
              body)
# italic figure captions (图 N：…) become figcaption inside the preceding figure
body = re.sub(r'(<figure class="l-body-outset">.*?</figure>)\s*<p><em>(图\s*\d+：.*?)</em></p>',
              lambda m: m.group(1)[:-len('</figure>')] + f'<figcaption>{m.group(2)}</figcaption></figure>',
              body, flags=re.S)
# tables scroll wrapper
body = body.replace('<table>', '<div class="table-wrap"><table>').replace('</table>', '</table></div>')

# deliberate column widths per table (auto layout squeezes CJK cells into orphan lines)
TABLE_COLS = [
    ('模型参数量', [16, 42, 42]),
    ('仅 TP', [24, 38, 38]),
    ('普通 TP', [24, 38, 38]),
    ('张量 + 序列并行', [34, 33, 33]),
    ('显存节省具体作用于', [14, 28, 25, 33]),
    ('流水线并行', [22, 39, 39]),
    ('总位数', [24, 19, 19, 19, 19]),
    ('GEMM 精度', [18, 12, 9, 9, 8, 8, 16, 20]),
]
def add_colgroup(m):
    table = m.group(0)
    head = table.split('</thead>')[0]
    for sig, widths in TABLE_COLS:
        if sig in head:
            cols = ''.join(f'<col style="width:{w}%">' for w in widths)
            cls = ' class="cols-8"' if len(widths) == 8 else ''
            return table.replace('<table>', '<table' + cls + '>' + cols, 1)
    return table
body = re.sub(r'<table>.*?</table>', add_colgroup, body, flags=re.S)

# note boxes: 📝/💡 title paragraph + following block(s), mirroring the original note-box markup
def take_block(s, i):
    while i < len(s) and s[i] in ' \n\t':
        i += 1
    m = re.match(r'<(p|ul|ol)\b', s[i:])
    if not m:
        return None, i
    tag = m.group(1)
    pat = re.compile(rf'<{tag}\b|</{tag}>')
    depth, j = 0, i
    while True:
        mm = pat.search(s, j)
        if not mm:
            return None, i
        if mm.group(0).startswith('</'):
            depth -= 1
            if depth == 0:
                return s[i:mm.end()], mm.end()
        else:
            depth += 1
        j = mm.end()

def wrap_notes(body):
    out, pos = [], 0
    for m in re.finditer(r'<p>(📝 注意|📝 注|💡 提示)</p>', body):
        out.append(body[pos:m.start()])
        b, i = take_block(body, m.end())
        if b is None:
            out.append(m.group(0)); pos = m.end(); continue
        blocks = [b]
        if b.startswith('<p>你可能以为可以精确计算'):      # note incl. list + closing paragraph
            for _ in range(2):
                b, i = take_block(body, i); blocks.append(b)
        elif b.startswith('<p>当你在衡量你的训练配置'):    # HFU/MFU note spans two paragraphs
            b, i = take_block(body, i); blocks.append(b)
        out.append(f'<div class="note-box"><p class="note-box-title">{m.group(1)}</p>'
                   f'<div class="note-box-content">{"".join(blocks)}</div></div>')
        pos = i
    out.append(body[pos:])
    return ''.join(out)
body = wrap_notes(body)

# gutter-style sidenotes (reading time, community, distill thanks)
for prefix in ['阅读时间：', '如果你有任何问题或意见', '我们非常感谢整个']:
    body = re.sub(r'<p>(' + re.escape(prefix) + r'.*?)</p>', r'<p class="sidenote">\1</p>', body, count=1, flags=re.S)

# header: white title block + banner + italic caption, order buttons, byline (as in the original)
m = re.match(r'\s*(<h1[^>]*>.*?</h1>)\s*(<p>.*?</p>)\s*(<div class="banner-frame">.*?</div></div>)\s*(<p>我们在多达.*?</p>)', body, re.S)
if not m:
    raise SystemExit('hero pattern not matched')
h1, subtitle, banner, caption = m.groups()
caption = caption.replace('<p>', '<p class="banner-caption">', 1)
authors = [('Nouamane Tazi', 'nouamanetazi'), ('Ferdinand Mom', '3outeille'), ('Haojun Zhao', 'zzhhjjj'),
           ('Phuc Nguyen', 'neuralink'), ('Mohamed Mekkouri', 'medmekk'), ('Leandro Werra', 'lvwerra'), ('Thomas Wolf', 'thomwolf')]
author_html = ', '.join(f'<a href="https://huggingface.co/{u}">{n}</a>' for n, u in authors)
byline = (f'<div class="byline"><div class="byline-grid">'
          f'<div><h3>作者</h3><p class="author">{author_html}</p></div>'
          f'<div><h3>发布时间</h3><p>2025 年 2 月 19 日</p></div>'
          f'<div><h3>原文许可</h3><p><a href="https://www.apache.org/licenses/LICENSE-2.0">Apache-2.0</a></p></div>'
          f'</div></div>')
hero = (f'<header class="title-block"><div class="title-inner">{h1}{subtitle}</div>{banner}{caption}</header>'
        f'<div class="order-button-container">'
        f'<a class="order-button" href="https://www.lulu.com/shop/nouamane-tazi-and-ferdinand-mom-and-haojun-zhao-and-phuc-nguyen/the-ultra-scale-playbook/paperback/product-45yk9dj.html?page=1&amp;pageSize=4" target="_blank" rel="noopener">订购纸质书</a>'
        f'<a class="order-button" href="https://huggingface.co/nanotron" target="_blank" rel="noopener">获取 PDF</a>'
        f'</div>{byline}<div class="article-rule"></div>')
body = hero + '<main class="l-body">' + body[m.end():] + '</main>'

# ---------- 6. toc ----------
def render_toc(tokens):
    out = ['<ul>']
    for t in tokens:
        out.append(f'<li><a href="#{t["id"]}" data-level="{t["level"]}">{t["name"]}</a>')
        if t.get('children'):
            out.append(render_toc(t['children']))
        out.append('</li>')
    out.append('</ul>')
    return ''.join(out)
toc_html = render_toc(md.toc_tokens[0]['children'] if md.toc_tokens and md.toc_tokens[0]['level'] == 1 else md.toc_tokens)

template = (BUILD / 'template.html').read_text()
page = template.replace('{{TOC}}', toc_html).replace('{{CONTENT}}', body)
(OUT / 'ultrascale-playbook-zh.html').write_text(page)

# markdown deliverable: widget positions become notes pointing to the HTML version
md_lines = SRC.read_text().split('\n')
md_lines = ['> 📊 交互横幅（各并行配置的吞吐/显存散点云）：Markdown 无法嵌入交互组件，请打开同目录的 `ultrascale-playbook-zh.html` 查看。'
            if l.strip() == '{{{fragment-banner}}}' else l for l in md_lines]
a = next(i for i, l in enumerate(md_lines) if l.strip() == '显存占用明细')
b = next(i for i, l in enumerate(md_lines) if l.startswith('预设：'))
md_lines[a:b + 1] = ['> 📊 **交互组件：Transformer 显存计算器**（可调注意力头数、批大小、隐藏维度、层数、序列长度、TP/DP/ZeRO、重计算、序列并行等，实时 treemap 分解）。请打开同目录的 `ultrascale-playbook-zh.html` 操作。']
for anchor, name, *occ in ANCHORS:
    idx = [i for i, l in enumerate(md_lines) if anchor in l]
    if not idx:
        raise SystemExit(f'md anchor not found for {name}')
    i = idx[occ[0] if occ else 0]
    while i + 1 < len(md_lines) and md_lines[i + 1].strip() != '':
        i += 1
    if name in SVG_WIDGETS:
        note = [f'![{name}](assets/images/{name}.svg)', '',
                f'> 📊 交互示意图（{name}）：悬停查看元素细节请打开同目录的 `ultrascale-playbook-zh.html`。']
    else:
        note = [f'> 📊 交互图表（{name}）：请打开同目录的 `ultrascale-playbook-zh.html` 查看与操作。']
    md_lines[i + 1:i + 1] = [''] + note
md_out = '\n'.join(md_lines).replace('(/assets/images/', '(assets/images/')
def md_embed_repl(m):
    target = urllib.parse.unquote(m.group(1))
    mm = re.search(r'blob/([0-9a-f]{40})/([^#]+)#L(\d+)-L(\d+)', target)
    commit, path, a, b = mm.group(1), mm.group(2), int(mm.group(3)), int(mm.group(4))
    src = (BUILD / 'picotron' / Path(path).name).read_text().split('\n')
    b = min(b, len(src))
    url = f'https://github.com/huggingface/picotron/blob/{commit}/{path}#L{a}-L{b}'
    return f'[{path} · L{a}–L{b}]({url})\n\n```python\n' + '\n'.join(src[a - 1:b]) + '\n```'
md_out = re.sub(r'<script src="https://github\.com/embed-v2\.js\?target=([^"]+)"></script>', md_embed_repl, md_out)
md_out = md_out.replace('<details class="picotron-embed">', '<details class="picotron-embed" markdown="1">')
(OUT / 'ultrascale-playbook-zh.md').write_text(md_out)
print('built:', OUT / 'ultrascale-playbook-zh.html', f'{len(page)/1e6:.1f} MB')
print('headings:', len(md.toc_tokens), 'math spans:', len(math_store))