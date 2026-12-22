#!/usr/bin/env python3
"""Static (no-browser) scan of a built single-file replica HTML.

Usage: python3 static_scan.py page.html [--assets-root DIR]

Checks that do not need a renderer: local image assets exist, table header/body
column counts agree, and no markdown/math wrapping artifacts leaked into prose.
Runtime-only issues (un-typeset math, plot sizing, overflow) are audit.mjs's job.
Exit code 0 = clean, 1 = problems found.
"""
import re
import sys
from pathlib import Path

def main():
    path = Path(sys.argv[1])
    root = Path(sys.argv[sys.argv.index('--assets-root') + 1]) if '--assets-root' in sys.argv else path.parent
    h = path.read_text()
    problems = []

    # local images resolve on disk
    imgs = re.findall(r'<img[^>]+src="([^"]+)"', h)
    missing = []
    for s in imgs:
        if s.startswith(('http://', 'https://', 'data:')):
            continue
        if not (root / s.lstrip('/')).exists() and not (root / s).exists():
            missing.append(s)
    if missing:
        problems.append(f'missing image assets: {missing}')

    # table column consistency
    for i, t in enumerate(re.findall(r'<table.*?</table>', h, re.S)):
        head = re.search(r'<thead>.*?</thead>', t, re.S)
        ncol = len(re.findall(r'<th\b', head.group(0))) if head else 0
        for r in re.findall(r'<tr\b.*?</tr>', t.split('</thead>')[-1], re.S):
            n = len(re.findall(r'<td\b', r))
            if ncol and n != ncol:
                problems.append(f'table {i}: body row {n} cols != header {ncol}')

    # prose artifacts (code/pre/script/style and math delimiters excluded)
    prose = re.sub(r'<(script|style|pre)\b.*?</\1>', '', h, flags=re.S)
    prose = re.sub(r'<code\b.*?</code>', '', prose, flags=re.S)
    prose = re.sub(r'\$\$.*?\$\$', '', prose, flags=re.S)
    prose = re.sub(r'\$[^$\n]+?\$', '', prose)
    prose = re.sub(r'<[^>]+>', '\n', prose)
    for name, pat in [('literal image syntax', r'!\['),
                      ('escaped underscore', r'\\_'),
                      ('stray backtick', r'`'),
                      ('stray bold marker', r'\*\*'),
                      ('raw pipe table', r'^\s*\|.*\|')]:
        hits = re.findall(pat, prose, re.M)
        if hits:
            problems.append(f'prose artifact {name}: {len(hits)}')

    noscript = re.sub(r'<(script|style)\b.*?</\1>', '', h, flags=re.S)
    disp = len(re.findall(r'\$\$.*?\$\$', noscript, re.S))
    inline = len(re.findall(r'\$[^$\n]+?\$', re.sub(r'\$\$.*?\$\$', '', noscript, flags=re.S)))
    ntable = len(re.findall(r'<table', h))
    nfig = len(re.findall(r'<figure', h))
    ncap = len(re.findall(r'<figcaption', h))
    nnote = len(re.findall(r'class="note-box"', h))
    print(f'imgs={len(imgs)} missing={len(missing)} tables={ntable} '
          f'figures={nfig} figcaptions={ncap} note-boxes={nnote} '
          f'math_display={disp} math_inline={inline}')
    if problems:
        print('PROBLEMS:')
        for p in problems:
            print(' -', p)
        sys.exit(1)
    print('static scan: clean')

if __name__ == '__main__':
    main()