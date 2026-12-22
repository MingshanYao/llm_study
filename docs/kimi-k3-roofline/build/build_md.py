#!/usr/bin/env python3
"""Generate ../kimi-k3-roofline-zh.md + ../assets/images/*.svg from the translated HTML."""
import os, re
import lxml.html
from lxml.html import tostring

SRC = '../kimi-k3-roofline-zh.html'
OUT = '../kimi-k3-roofline-zh.md'
IMG = '../assets/images'
os.makedirs(IMG, exist_ok=True)

doc = lxml.html.parse(SRC).getroot()

TAG_FIX = {'animatemotion': 'animateMotion', 'animatetransform': 'animateTransform',
           'lineargradient': 'linearGradient', 'radialgradient': 'radialGradient',
           'clippath': 'clipPath', 'textpath': 'textPath', 'foreignobject': 'foreignObject'}
ATTR_FIX = {'viewbox': 'viewBox', 'refx': 'refX', 'refy': 'refY',
            'markerwidth': 'markerWidth', 'markerheight': 'markerHeight',
            'markerunits': 'markerUnits', 'attributename': 'attributeName',
            'keytimes': 'keyTimes', 'calcmode': 'calcMode', 'repeatcount': 'repeatCount',
            'keypoints': 'keyPoints', 'keysplines': 'keySplines',
            'patternunits': 'patternUnits', 'patterntransform': 'patternTransform',
            'patterncontentunits': 'patternContentUnits', 'gradientunits': 'gradientUnits',
            'gradienttransform': 'gradientTransform', 'spreadmethod': 'spreadMethod',
            'stddeviation': 'stdDeviation', 'textlength': 'textLength',
            'lengthadjust': 'lengthAdjust', 'startoffset': 'startOffset',
            'pathlength': 'pathLength'}
SVG_STYLE = ('<style>svg{--muted:#898781;--text-secondary:#52514e;--text-primary:#0b0b0b;'
             '--wash:rgba(11,11,11,0.04);}'
             'text{font-family:system-ui,-apple-system,"Segoe UI",sans-serif;}</style>')

svg_n = 0
def save_svg(svg):
    global svg_n
    svg_n += 1
    name = f'k3_fig_{svg_n:02d}.svg'
    import copy
    s = copy.deepcopy(svg)
    s.set('xmlns', 'http://www.w3.org/2000/svg')
    for e in s.iter():
        if not isinstance(e.tag, str):
            continue
        if e.tag in TAG_FIX:
            e.tag = TAG_FIX[e.tag]
        for a in list(e.attrib):
            if a in ATTR_FIX:
                e.set(ATTR_FIX[a], e.get(a))
                del e.attrib[a]
    s.insert(0, lxml.html.fragment_fromstring(SVG_STYLE, create_parent=False))
    txt = tostring(s, encoding='unicode')
    open(os.path.join(IMG, name), 'w').write('<?xml version="1.0" encoding="UTF-8"?>\n' + txt + '\n')
    alt = svg.get('aria-label') or '图'
    return f'![{alt}](assets/images/{name})'

def inline(el):
    out = el.text or ''
    for c in el:
        if not isinstance(c.tag, str):
            out += c.tail or ''
            continue
        t = inline(c)
        tag = c.tag
        if tag in ('b', 'strong'):
            t = f'**{t}**' if t.strip() else t
        elif tag in ('i', 'em'):
            t = f'*{t}*' if t.strip() else t
        elif tag == 'code':
            t = f'`{t}`'
        elif tag == 'a':
            href = c.get('href', '')
            t = f'[{t}]({href})'
        elif tag == 'sub':
            t = f'<sub>{t}</sub>'
        elif tag == 'br':
            t = ' '
        elif tag == 'span' and 'toc-min' in (c.get('class') or ''):
            t = f'（{t}）'
        elif tag == 'span' and {'sub', 'row-detail'} & set((c.get('class') or '').split()):
            t = '<br>' + t
        out += t + (c.tail or '')
    return re.sub(r'[ \t]+', ' ', out).strip()

def cell_text(td):
    s = inline(td)
    return s.replace('|', '\\|').replace('\n', ' ')

def table_md(t):
    rows = []
    pending = {}   # col -> (text, remaining) from rowspans
    for tr in t.xpath('.//tr'):
        cells = tr.xpath('./td|./th')
        row = []
        ci = 0
        it = iter(cells)
        c = next(it, None)
        while c is not None or ci in pending:
            if ci in pending:
                txt, rem = pending[ci]
                row.append(txt)
                if rem <= 1:
                    del pending[ci]
                else:
                    pending[ci] = (txt, rem - 1)
                ci += 1
                continue
            txt = cell_text(c)
            cs = int(c.get('colspan', 1))
            rs = int(c.get('rowspan', 1))
            for k in range(cs):
                row.append(txt if k == 0 else '')
                if rs > 1:
                    pending[ci + k] = (txt if k == 0 else '', rs - 1)
            ci += cs
            c = next(it, None)
        rows.append(row)
    if not rows:
        return ''
    w = max(len(r) for r in rows)
    rows = [r + [''] * (w - len(r)) for r in rows]
    lines = ['| ' + ' | '.join(rows[0]) + ' |',
             '|' + '|'.join(['---'] * w) + '|']
    for r in rows[1:]:
        lines.append('| ' + ' | '.join(r) + ' |')
    return '\n'.join(lines)

def list_md(el, depth=0):
    out = []
    ordered = el.tag == 'ol'
    for i, li in enumerate(el.xpath('./li')):
        marker = f'{i+1}.' if ordered else '-'
        parts = [li.text or '']
        for c in li:
            if isinstance(c.tag, str) and c.tag in ('ul', 'ol'):
                parts.append(c.tail or '')
                continue
            parts.append(inline_child(c) + (c.tail or ''))
        txt = re.sub(r'[ \t]+', ' ', ''.join(parts)).strip()
        out.append('  ' * depth + marker + ' ' + txt)
        for c in li.xpath('./ul|./ol'):
            out.append(list_md(c, depth + 1))
    return '\n'.join(out)

def inline_child(c):
    t = inline(c)
    if c.tag in ('b', 'strong'):
        return f'**{t}**' if t.strip() else t
    if c.tag in ('i', 'em'):
        return f'*{t}*' if t.strip() else t
    if c.tag == 'code':
        return f'`{t}`'
    if c.tag == 'a':
        return f'[{t}]({c.get("href", "")})'
    if c.tag == 'sub':
        return f'<sub>{t}</sub>'
    if c.tag == 'br':
        return ' '
    return t

def explorer_md(box):
    out = []
    ctrl = box.find('.//div[@class="pr-controls"]')
    if ctrl is not None:
        opts = ' / '.join(b.text_content().strip() for b in ctrl.xpath('.//button'))
        out.append(f'*交互选项（见 HTML 版）：{opts}*')
    for p in box.xpath('.//div[contains(@class,"pr-panel")]'):
        pp, v = p.get('data-pp'), p.get('data-v')
        sched = {'1': '1F1B', '2': '交错式 v = 2', '4': '交错式 v = 4'}.get(v, v)
        out.append(f'**PP {pp} · {sched}**')
        rows = p.xpath('.//div[contains(@class,"pr-row")]')
        tbl = p.find('.//table')
        if tbl is not None:
            out.append(table_md(tbl))
            continue
        lines = ['| rank | 内容 | 剩余 |', '|---|---|---|']
        for r in rows:
            lab = r.find('.//span[@class="pr-lab"]')
            val = r.find('.//span[@class="pr-val"]')
            title = r.get('title', '')
            lines.append('| ' + cell_text(lab) + ' | ' + title.replace('|', '\\|') + ' | '
                         + (val.text_content().strip() if val is not None else '') + ' |')
        out.append('\n'.join(lines))
    note = box.find('.//div[@class="pr-note"]')
    if note is not None:
        out.append('*' + inline(note) + '*')
    leg = box.find('.//div[@class="pr-legend"]')
    if leg is not None:
        out.append('*图例：' + inline(leg) + '*')
    return '\n\n'.join(out)

def formulas_md(box):
    out = []
    for r in box.xpath('.//div[contains(@class,"f-row")]'):
        lhs = r.find('.//span[@class="f-lhs"]')
        rhs = r.find('.//span[@class="f-rhs"]')
        note = r.find('.//span[@class="f-note"]')
        l = inline(lhs)
        line = (f'**{l}**' if '*' not in l else l) + ' = ' + inline(rhs)
        if note is not None:
            line += f'　—— *{inline(note)}*'
        out.append(line)
    return '\n\n'.join(out)

def rk_chart_md(box):
    out = ['*（交互排序图：完整数据见下方“全部配置（表格）”，悬停/点击/筛选见 HTML 版。）*']
    leg = box.find('.//div[@class="rk-legend"]')
    if leg is not None:
        items = [inline(x) for x in leg.xpath('.//span[@class="rk-leg-item"]')]
        out.append('图例：' + '；'.join(items))
    for d in box.xpath('./details'):
        out.append(block(d))
    return '\n\n'.join(out)

SKIP_CLASSES = {'ctx-toggle', 'rk-filters', 'rk-legend', 'rk-head', 'rk-rows',
                'tpfix-lines', 'ppa-lines', 'replay', 'rk-sorts'}

def block(el, depth=0):
    if not isinstance(el.tag, str):
        return ''
    cls = set((el.get('class') or '').split())
    tag = el.tag
    if cls & SKIP_CLASSES or tag in ('script', 'style'):
        return ''
    if tag == 'svg':
        return save_svg(el)
    if tag in ('h1', 'h2', 'h3', 'h4', 'h5', 'h6'):
        return '#' * (int(tag[1]) + 1) + ' ' + inline(el)
    if tag == 'p':
        return inline(el)
    if tag in ('ul', 'ol'):
        return list_md(el)
    if tag == 'hr':
        return '---'
    if tag == 'pre':
        return '```\n' + el.text_content().strip() + '\n```'
    if tag == 'table':
        return table_md(el)
    if tag == 'nav' and 'toc' in cls:
        return '**目录**\n\n' + list_md(el.find('.//ol'))
    if tag == 'details':
        s = el.find('summary')
        head = '### ' + inline(s) if s is not None else ''
        body = '\n\n'.join(block(c) for c in el if c is not s)
        return head + '\n\n' + body
    if tag == 'summary':
        return '**' + inline(el) + '**'
    if 'ctx-fig' in cls:
        lab = '**8K：**' if el.get('data-ctx') == '8K' else '**64K：**'
        body = '\n\n'.join(block(c) for c in el)
        return lab + '\n\n' + body
    if 'formulas' in cls:
        return formulas_md(el)
    if 'pr-explorer' in cls:
        return explorer_md(el)
    if 'rk-chart' in cls:
        return rk_chart_md(el)
    if 'note' in cls or 'caveat' in cls:
        lab = el.find('./*[@class="note-label"]')
        if lab is None:
            lab = el.find('./*[@class="caveat-label"]')
        head = inline(lab) if lab is not None else ''
        body = '\n\n'.join(block(c) for c in el if c is not lab)
        return '\n\n'.join('> ' + x for x in (head + '\n\n' + body).split('\n\n') if x)
    if 'rule-label' in cls:
        return '**' + inline(el) + '**'
    if 'sec-meta' in cls:
        return '*' + inline(el) + '*'
    if 'trans-note' in cls:
        return '> ' + inline(el)
    if 'errata' in cls:
        return '\n\n'.join(block(c) for c in el)
    if tag in ('div', 'section', 'figure', 'article', 'span', 'header', 'main'):
        parts = []
        if el.text and el.text.strip():
            parts.append(el.text.strip())
        for c in el:
            b = block(c)
            if b:
                parts.append(b)
            if c.tail and c.tail.strip():
                parts.append(c.tail.strip())
        return '\n\n'.join(parts)
    if tag == 'button':
        return ''
    return inline(el)

art = doc.find('.//article')
head = art.find('.//header[@class="post-head"]')
parts = ['# ' + inline(head.find('.//h1')),
         '*' + inline(head.find('.//p[@class="post-dates"]')) + '*']
blog = doc.find('.//div[@class="blog"]')
for c in blog:
    b = block(c)
    if b:
        parts.append(b)
post = art.find('.//div[@class="post"]')
for c in post:
    b = block(c)
    if b:
        parts.append(b)

md = '\n\n'.join(p for p in parts if p.strip()) + '\n'
md = re.sub(r'\n{3,}', '\n\n', md)
open(OUT, 'w').write(md)
print('wrote', OUT, len(md), 'chars;', svg_n, 'svg files')