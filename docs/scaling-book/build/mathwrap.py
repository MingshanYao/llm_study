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


def wrap_math(text, widget=WIDGET):
    """Return (wrapped_text, math_store). Stash placeholders survive markdown."""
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
        display = (has_math(joined) and not CJK.search(joined) and not is_table
                   and not is_list and not joined.lstrip().startswith('#')
                   and not RAW_HTML.search(joined))
        if display:
            out_lines.append('$$' + joined.replace('\\\\_', '\\_') + '$$')
        else:
            for l in para:
                if has_math(l) and not l.lstrip().startswith('#'):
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