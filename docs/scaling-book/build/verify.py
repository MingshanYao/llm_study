#!/usr/bin/env python3
"""Run static scan + headless-Chrome runtime audit for every built chapter."""
import json, subprocess, sys
from pathlib import Path

BUILD = Path(__file__).parent
OUT = BUILD.parent
SKILL = Path('/Users/mingshan.yao/llm_study/.qoder/skills/replicate-doc-zh/scripts')
counts = json.loads((BUILD / 'math_counts.json').read_text())
ORDER = ['index', 'roofline', 'tpus', 'sharding', 'transformers', 'training',
         'applied-training', 'inference', 'applied-inference', 'profiling',
         'jax-stuff', 'conclusion', 'gpus']
targets = sys.argv[1:] or ORDER
fails = []
for slug in targets:
    page = 'index-zh.html' if slug == 'index' else f'{slug}-zh.html'
    f = OUT / page
    print(f'=== {slug} ===', flush=True)
    r = subprocess.run([sys.executable, str(SKILL / 'static_scan.py'), str(f)],
                       capture_output=True, text=True)
    print(r.stdout.strip())
    if r.returncode:
        fails.append(slug + ':static')
    shots = BUILD / 'shots' / slug
    r = subprocess.run(['node', str(SKILL / 'audit.mjs'), str(f),
                        '--expect-math', str(counts[slug]['total']),
                        '--expect-display', str(counts[slug]['display']),
                        '--shots', str(shots)],
                       capture_output=True, text=True)
    tail = r.stdout.strip().split('\n')
    print('\n'.join(tail[-12:]))
    if r.returncode:
        fails.append(slug + ':runtime')
print('FAILS:', fails if fails else 'none')
sys.exit(1 if fails else 0)