#!/usr/bin/env python3
"""Preprocess jax-ml/scaling-book Jekyll markdown into clean English markdown
for translation: figures -> image+caption, details -> <details markdown="1">,
d-footnote -> [^n], d-cite -> numbered references, plotly iframes -> widget
tokens, stable heading ids, cross-chapter links rewritten to local pages."""
import re, json, html
from pathlib import Path

SRC = Path('/Users/mingshan.yao/llm_study/scaling-book-src')
BUILD = Path(__file__).parent
EN = BUILD / 'en'
EN.mkdir(exist_ok=True)

CHAPTERS = ['index', 'roofline', 'tpus', 'sharding', 'transformers', 'training',
            'applied-training', 'inference', 'applied-inference', 'profiling',
            'jax-stuff', 'conclusion', 'gpus']
SLUGS = set(CHAPTERS)

def page_name(slug):
    return 'index-zh.html' if slug == 'index' else f'{slug}-zh.html'

def gh_slug(text, seen):
    t = re.sub(r'`([^`]*)`', r'\1', text)
    t = re.sub(r'\$[^$]*\$', '', t)
    t = re.sub(r'\[([^\]]*)\]\([^)]*\)', r'\1', t)
    t = re.sub(r'<[^>]+>', '', t)
    t = re.sub(r'[*_~#]', '', t)
    t = t.strip().lower()
    t = re.sub(r'[^\w\- ]', '', t)
    t = re.sub(r'\s+', '-', t)
    base = t or 'section'
    s = base
    i = 1
    while s in seen:
        s = f'{base}-{i}'; i += 1
    seen.add(s)
    return s

def rewrite_link(target):
    t = target.strip()
    if t.startswith(('http://', 'https://', 'mailto:', '#', 'assets/')):
        return target
    t2 = t.removeprefix('../')
    m = re.fullmatch(r'([a-z-]+)(#.*)?', t2)
    if m and m.group(1) in SLUGS:
        return page_name(m.group(1)) + (m.group(2) or '')
    return target

def parse_attrs(s):
    return dict(re.findall(r'(\w+)="((?:[^"\\]|\\.)*)"', s))

def figure_repl(m):
    a = parse_attrs(m.group(1))
    path = a.get('path', '')
    cap = a.get('caption', '')
    cap = cap.replace('\\"', '"')
    cap = re.sub(r'<b>\s*Figure:\s*</b>\s*', 'Figure: ', cap)
    img = f'![]({path})'
    if a.get('link'):
        img = f'[![]({path})]({path})'
    out = img
    if cap:
        out += f'\n\n*{cap}*'
    return out

def details_repl(m):
    cap, body = m.group(1).strip(), m.group(2).strip()
    return (f'<details class="answer-box" markdown="1">\n<summary>{cap}</summary>\n\n'
            f'{body}\n\n</details>')

def plotly_repl(m):
    name = m.group(1)
    cap = m.group(2) or ''
    cap = re.sub(r'<b>\s*Figure:\s*</b>\s*', 'Figure: ', cap)
    out = f'<!--WIDGET:plotly-{name}-->'
    if cap:
        out += f'\n\n*{cap.strip()}*'
    return out

# ---- bibliography ----
bib = (SRC / 'assets/bibliography/main.bib').read_text()
def bib_entry(key):
    m = re.search(r'@\w+\{' + re.escape(key) + r',', bib)
    if not m:
        return None
    i = m.end(); depth = 1; j = i
    while j < len(bib) and depth:
        if bib[j] == '{': depth += 1
        elif bib[j] == '}': depth -= 1
        j += 1
    body = bib[i:j-1]
    def field(name):
        mm = re.search(name + r'\s*=\s*[{"]', body)
        if not mm:
            mm2 = re.search(name + r'\s*=\s*([0-9A-Za-z]+)\s*,?', body)
            return mm2.group(1) if mm2 else ''
        k = mm.end(); d = 1; q = body[mm.end()-1] == '"'
        start = k
        while k < len(body):
            c = body[k]
            if q:
                if c == '"': break
            else:
                if c == '{': d += 1
                elif c == '}':
                    d -= 1
                    if d == 0: break
            k += 1
        return re.sub(r'\s+', ' ', body[start:k].replace('{', '').replace('}', '')).strip()
    url = field('url') or field('howpublished')
    eprint = field('eprint')
    if not url.startswith('http') and eprint:
        url = f'https://arxiv.org/abs/{eprint}'
    return {'title': field('title'), 'author': field('author'),
            'year': field('year'), 'url': url,
            'journal': field('journal') or field('booktitle')}

def fmt_authors(a):
    if not a:
        return ''
    parts = [p.strip() for p in a.split(' and ')]
    out = []
    for p in parts:
        if ',' in p:
            last, first = p.split(',', 1)
            out.append(f'{first.strip()} {last.strip()}')
        else:
            out.append(p)
    if len(out) > 3:
        return out[0] + ' et al.'
    return ', '.join(out)

meta = []
for slug in CHAPTERS:
    raw = (SRC / f'{slug}.md').read_text()
    fm = re.match(r'^---\n(.*?)\n---\n', raw, re.S)
    front = fm.group(1)
    body = raw[fm.end():]
    def ffield(name):
        m = re.search(r'^' + name + r':\s*(.+)$', front, re.M)
        return m.group(1).strip().strip('"') if m else ''
    title = ffield('title')
    desc = ffield('description')
    secno = ffield('section_number')
    prev_url = ffield('previous_section_url')
    prev_name = ffield('previous_section_name')
    next_url = ffield('next_section_url')
    next_name = ffield('next_section_name')

    # raw tags
    body = body.replace('{% raw %}', '').replace('{% endraw %}', '')
    # normalize markdown=1 attrs
    body = re.sub(r'markdown=1\b', 'markdown="1"', body)
    # footnotes
    footnotes = []
    def fn_repl(m):
        footnotes.append(m.group(1).strip())
        return f'[^{len(footnotes)}]'
    body = re.sub(r'<d-footnote>(.*?)</d-footnote>', fn_repl, body, flags=re.S)
    # citations
    cites = []
    def cite_repl(m):
        key = m.group(1)
        if key not in cites:
            cites.append(key)
        return f'<sup class="cite-ref"><a href="#ref-{cites.index(key)+1}">[{cites.index(key)+1}]</a></sup>'
    body = re.sub(r'<d-cite key="([^"]+)"></d-cite>', cite_repl, body)
    # figures
    body = re.sub(r'{% include figure\.liquid\s+(.*?)\s*%}', figure_repl, body, flags=re.S)
    # details
    body = re.sub(r'{% details (.*?)%}(.*?){% enddetails %}', details_repl, body, flags=re.S)
    # plotly embeds
    body = re.sub(
        r'<figure class="plotly-embed">\s*<iframe src="\{\{ \'assets/plotly/([a-z_-]+)\.html\' \| relative_url \}\}"[^>]*></iframe>\s*(?:<figcaption>(.*?)</figcaption>)?\s*</figure>',
        plotly_repl, body, flags=re.S)
    # heading ids (skip fenced code blocks)
    seen = set()
    out, in_fence = [], False
    for line in body.split('\n'):
        if re.fullmatch(r'`{3,}[^`]*', line.strip()):
            in_fence = not in_fence
            out.append(line); continue
        m = re.match(r'^(#{1,6})\s+(.+)$', line) if not in_fence else None
        if m:
            hashes, text = m.group(1), m.group(2).strip()
            text = re.sub(r'\s*\{#[^}]*\}\s*$', '', text)
            line = f'{hashes} {text} {{#{gh_slug(text, seen)}}}'
        out.append(line)
    body = '\n'.join(out)
    # links (skip fenced code blocks)
    out, in_fence = [], False
    for line in body.split('\n'):
        if re.fullmatch(r'`{3,}[^`]*', line.strip()):
            in_fence = not in_fence
        elif not in_fence:
            line = re.sub(r'\]\(([^)\s]+)\)', lambda m: '](' + rewrite_link(m.group(1)) + ')', line)
        out.append(line)
    body = '\n'.join(out)
    # footnote definitions
    if footnotes:
        body += '\n\n' + '\n\n'.join(f'[^{i+1}]: {t}' for i, t in enumerate(footnotes))
    # references
    if cites:
        items = []
        for i, key in enumerate(cites):
            e = bib_entry(key) or {}
            auth = fmt_authors(e.get('author', '')).rstrip('.')
            t = e.get('title', key)
            yr = e.get('year', '')
            url = e.get('url', '')
            link = f' <a href="{url}">{url}</a>' if url.startswith('http') else ''
            items.append(f'<li id="ref-{i+1}">{auth}. <i>{html.escape(t)}</i>. {yr}.{link}</li>')
        body += ('\n\n## References {#references}\n\n<ol class="references">\n'
                 + '\n'.join(items) + '\n</ol>')
    (EN / f'{slug}.md').write_text(body.strip() + '\n')
    meta.append({'slug': slug, 'page': page_name(slug), 'title_en': title,
                 'description_en': desc, 'section_number': secno,
                 'prev_url': prev_url, 'prev_name': prev_name,
                 'next_url': next_url, 'next_name': next_name,
                 'footnotes': len(footnotes), 'cites': cites,
                 'words': len(body.split())})
    print(f'{slug}: {len(body.split())} words, {len(footnotes)} footnotes, {len(cites)} cites')

(BUILD / 'meta.json').write_text(json.dumps(meta, ensure_ascii=False, indent=1))
print('meta.json written')