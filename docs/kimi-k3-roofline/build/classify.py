#!/usr/bin/env python3
"""Classify units: PASS (no English), PHRASE (formulaic, fully covered), MANUAL.
Dumps manual batches and a phrase-coverage report."""
import json, re, os
from phrases import phrase_translate_text, translate_html_fragment, coverage_ok

u = json.load(open('units.json'))
for i, x in enumerate(u):
    x['id'] = i

def words(s):
    return re.findall(r'[A-Za-z]{2,}', re.sub(r'<[^>]+>', ' ', s))

manual, phrase, pas = [], [], []
fails = []
for x in u:
    en = x['en']
    if not words(en):
        x['mode'] = 'pass'; pas.append(x); continue
    if x['kind'] in ('TIP', 'HTML'):
        zh = translate_html_fragment(en)
    else:
        zh = phrase_translate_text(en)
    ok, bad = coverage_ok(re.sub(r'<[^>]+>', ' ', zh))
    is_label = x['kind'] in ('TIP','TITLE','SVGT','TXT') or len(en) < 90
    if ok and is_label:
        x['mode'] = 'phrase'; x['zh_auto'] = zh; phrase.append(x)
    else:
        x['mode'] = 'manual'; manual.append(x)
        if x['kind'] in ('TIP','TITLE','SVGT','TXT'):
            fails.append((x['id'], x['kind'], bad, en[:100]))

json.dump(u, open('units_classified.json','w'), ensure_ascii=False, indent=1)
os.makedirs('batches', exist_ok=True)
B = 90
for bi in range(0, len(manual), B):
    chunk = manual[bi:bi+B]
    json.dump([{'id': x['id'], 'kind': x['kind'], 'en': x['en']} for x in chunk],
              open(f'batches/batch_{bi//B:02d}.json','w'), ensure_ascii=False, indent=1)
print(f"pass={len(pas)} phrase={len(phrase)} manual={len(manual)} batches={(len(manual)+B-1)//B}")
print("formulaic coverage failures:", len(fails))
for f in fails[:40]: print('  ', f)
json.dump([{'id': x['id'], 'zh': x['zh_auto']} for x in phrase],
          open('trans_phrase.json','w'), ensure_ascii=False, indent=1)