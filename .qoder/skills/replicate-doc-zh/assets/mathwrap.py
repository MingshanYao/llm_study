#!/usr/bin/env python3
"""Math wrapping for zh doc replicas: turn bare TeX in translated Markdown into
$...$ / $$...$$ without touching code, links, images, HTML tags or widget tokens.

Usage as a module:
    from mathwrap import wrap_math, restore
    text, store = wrap_math(md_text)          # before markdown conversion
    html = markdown_convert(text)             # your converter
    html = restore(html, store)               # put TeX back after conversion

Usage as a CLI (sanity check on a source .md):
    python3 mathwrap.py path/to/source.md     # prints span counts + leak scan

Guards encoded here were each earned by a real rendering bug; do not remove one
without reproducing the bug it prevents (see references/pitfalls.md).
"""
import re
import sys

CJK = re.compile(r'[一-鿿　-〿＀-￯]')
# NOTE: square brackets deliberately absent so extension cannot cross image `![`.
MATH_CHARS = set('ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_{}()^+-*/=.,:<>|\\')
SUBSUP = re.compile(r'(?:[A-Za-z][A-Za-z0-9]*|\d+(?:\.\d+)?)\\?[_^](?:\{[^}]*\}|[A-Za-z0-9]+)')
MEDIA = re.compile(r'\s*!?\[[^\]]*\]\([^)]*\)\s*')
WIDGET = re.compile(r'<!--WIDGET:[A-Za-z0-9_-]+-->')
RAW_HTML = re.compile(r'<[a-zA-Z/]')


def has_backslash(s):
    return re.search(r'\\[a-zA-Z]+', s)


def has_math(s):
    return has_backslash(s) or SUBSUP.search(s)


def word_ok(w):
    return len(w) == 1 or any(c in w for c in '_0123456789\\^{}()+-*/=<>')


def wrap_inline(line):
    existing = [(m.start(), m.end()) for m in re.finditer(r'\$\$.*?\$\$|\$[^$\n]+?\$', line)]
    skip = [(m.start(), m.end()) for m in re.finditer(r'\]\([^)]*\)', line)]
    skip += [(m.start(), m.end()) for m in re.finditer(r'!\[[^\]]*\]\([^)]*\)', line)]
    skip += [(m.start(), m.end()) for m in re.finditer(r'<[^>]*>', line)]
    skip += [(m.start(), m.end()) for m in re.finditer(r'https?://[^\s)<>\]]+', line)]

    def in_skip(i):
        return any(a <= i < b for a, b in existing + skip)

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
    parts = re.split(r'(`[^`]*`)', line)
    return [(p.startswith('`') and p.endswith('`') and len(p) > 1, p) for p in parts]


def demote_inline_display(text):
    """For sources that ship explicit $$...$$ (Jekyll books): display only when
    the block is its own paragraph AND occupies whole lines; glued into a
    paragraph (even multi-line) or embedded in prose it is inline. Demoted
    multi-line blocks collapse to one line so line-safe stash regexes work."""
    fence_spans, in_fence, off = [], False, 0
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
    out, pos = [], 0
    for m in re.finditer(r'\$\$.*?\$\$', text, re.S):
        a, b = m.start(), m.end()
        if in_code(a, b):
            continue
        ls = text.rfind('\n', 0, a) + 1
        le = text.find('\n', b)
        prv, nxt = text[:ls], (text[le + 1:] if le >= 0 else '')
        la = text[ls:text.find('\n', a)].strip()
        lb = text[text.rfind('\n', 0, b) + 1:le if le >= 0 else len(text)].strip()
        whole = la == m.group(0) if '\n' not in m.group(0) else la.startswith('$$')
        own = (prv == '' or prv.endswith('\n\n')) and (nxt == '' or nxt.startswith('\n'))
        if own and whole and lb.endswith('$$'):
            continue
        out.append(text[pos:a]); out.append('$' + m.group(0)[2:-2].replace('\n', ' ') + '$')
        pos = b
    out.append(text[pos:])
    return ''.join(out)


def protect_escaped_dollars(text):
    """Escaped currency \\$ must not pair into math spans; entity survives markdown."""
    out, in_fence = [], False
    for l in text.split('\n'):
        if re.fullmatch(r'`{3,}[^`]*', l.strip()):
            in_fence = not in_fence
        elif not in_fence:
            l = l.replace('\\$', '&#36;')
        out.append(l)
    return '\n'.join(out)


def wrap_math(text, widget=WIDGET, seed=True):
    """Return (wrapped_text, math_store). Stash placeholders survive markdown.
    seed=False for sources that already delimit all math: bare TeX in prose or
    code must stay plain text exactly as the original renders it."""
    # rejoin formulas hard-wrapped mid-expression by the source export
    while '\\cdot\n' in text:
        text = text.replace('\\cdot\n', '\\cdot ')

    out_lines, para, in_fence = [], [], False

    def flush():
        nonlocal para
        if not para:
            return
        joined = '\n'.join(para)
        # standalone image / link paragraph: never math-wrap
        if MEDIA.fullmatch(joined):
            out_lines.append(joined); para = []; return
        is_table = any(l.lstrip().startswith('|') for l in para)
        is_list = any(re.match(r'^\s*([*+-]|\d+\.)\s', l) for l in para)
        display = (seed and has_math(joined) and not CJK.search(joined) and not is_table
                   and not is_list and not joined.lstrip().startswith('#')
                   and not RAW_HTML.search(joined))
        if display:
            out_lines.append('$$' + joined.replace('\\\\_', '\\_') + '$$')
        else:
            for l in para:
                if seed and has_math(l) and not l.lstrip().startswith('#'):
                    l = ''.join(c if is_code else wrap_inline(c)
                                for is_code, c in protect_code(l))
                out_lines.append(l)
        para = []

    for l in text.split('\n'):
        if re.fullmatch(r'`{3,}[^`]*', l.strip()):
            flush(); in_fence = not in_fence; out_lines.append(l); continue
        if in_fence:
            out_lines.append(l); continue
        # widget placeholder is a hard paragraph boundary: never let it merge
        # into a following equation paragraph (would swallow it into $$...$$)
        if widget.search(l):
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


def restore(html, store):
    for i, m in enumerate(store):
        html = html.replace(f'MATHZ{i}Z', m)
    return html


if __name__ == '__main__':
    src = open(sys.argv[1]).read()
    wrapped, store = wrap_math(src)
    disp = sum(1 for m in store if m.startswith('$$'))
    print(f'math spans: {len(store)} (display {disp}, inline {len(store) - disp})')
    print('leftover literal $ after stash:', wrapped.count('$'))