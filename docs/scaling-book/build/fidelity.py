#!/usr/bin/env python3
"""Compare rendered MathJax TeX (multiset + display flag) against the deployed original."""
import json, re, subprocess, sys, collections
from pathlib import Path
BUILD = Path(__file__).parent
ORDER = ['index','roofline','tpus','sharding','transformers','training','applied-training',
         'inference','applied-inference','profiling','jax-stuff','conclusion','gpus']
def probe(url):
    r = subprocess.run(['node', str(BUILD / 'fidelity_probe.mjs'), url], capture_output=True, text=True)
    return json.loads(r.stdout.strip().split('\n')[-1])
def norm(items):
    # display === null: MathJax recorded the span but never typeset it (orig-side
    # artifact, e.g. escaped currency \$ leaves a lone $ span). Not ground truth.
    return collections.Counter((i['t'], bool(i['d'])) for i in items if i['d'] is not None)
targets = sys.argv[1:] or ORDER
cache = BUILD / 'orig_math.json'
orig = json.loads(cache.read_text()) if cache.exists() else {}
bad = []
for slug in targets:
    if slug not in orig:
        orig[slug] = probe(f'https://jax-ml.github.io/scaling-book/{slug}/')
        cache.write_text(json.dumps(orig))
    page = 'index-zh.html' if slug == 'index' else f'{slug}-zh.html'
    ours = probe(str(BUILD.parent / page))
    co, cu = norm(orig[slug]), norm(ours)
    miss, extra = co - cu, cu - co
    # intentional improvement: author-written single-$ inline math is literal
    # text on the original (its MathJax only knows \( \)); we typeset it.
    src = open(f'/Users/mingshan.yao/llm_study/scaling-book-src/{slug}.md').read()
    src = re.sub(r'<!--.*?-->', '', src, flags=re.S)
    author = {re.sub(r'\s+', ' ', t[1:-1]).strip()
              for t in re.findall(r'\$[^$\n]+?\$', re.sub(r'\$\$.*?\$\$', '', src, flags=re.S))}
    dep = subprocess.run(['curl', '-s', f'https://jax-ml.github.io/scaling-book/{slug}/'],
                         capture_output=True, text=True).stdout
    dep = re.sub(r'<!--.*?-->', '', dep, flags=re.S)
    deployed = {re.sub(r'\s+', ' ', t).strip() for t in
                re.findall(r'\\\[(.*?)\\\]|\\\((.*?)\\\)', dep, re.S) for t in t if t}
    # orig-side typeset failures: delimiters present but MathJax skipped them
    origfail = deployed - {t for (t, d) in co}
    unexplained = [(t, d, n) for (t, d), n in extra.items()
                   if t not in author and t not in origfail]
    print(f'=== {slug}: orig {sum(co.values())} ours {sum(cu.values())} missing {sum(miss.values())} extra {sum(extra.values())} (author-$ improvement {sum(extra.values()) - sum(n for _, _, n in unexplained)})')
    for (t, d), n in list(miss.items())[:12]: print('   MISS', 'D' if d else 'I', n, t[:95])
    for t, d, n in unexplained[:12]: print('   EXTRA', 'D' if d else 'I', n, t[:95])
    if miss or unexplained: bad.append(slug)
print('FIDELITY FAILS:', bad if bad else 'none')
