#!/usr/bin/env python3
"""Extract translation units from original.html -> units.json.

Unit kinds:
  HTML  : inner HTML of a block/inline-prose element (p, li, td, th, h*, ...)
  TIP   : data-tip attribute (HTML fragment)
  TITLE : title attribute on non-SVG elements
  SVGT  : <title> inside SVG (hover tooltip; SVG <text> stays English)
  TXT   : orphan text nodes with English words not covered by any unit
"""
import json, re, sys
import lxml.html
from lxml.html import tostring

SRC = 'original.html'
UNIT_TAGS = {'p','h1','h2','h3','h4','h5','h6','li','td','th','figcaption',
             'summary','button','dt','dd','caption'}
UNIT_CLASSES = {'f-lhs','f-rhs','f-note','rule-label','ctx-label'}
SKIP_SUBTREE = {'script','style'}

def norm(s):
    return re.sub(r'\s+', ' ', s).strip()

def inner_html(el):
    parts = [el.text or '']
    for c in el:
        parts.append(tostring(c, encoding='unicode'))
    return ''.join(parts)

def has_unit_desc(el):
    for d in el.iter():
        if d is el: continue
        if d.tag in UNIT_TAGS or (isinstance(d.tag, str) and
           set((d.get('class') or '').split()) & UNIT_CLASSES):
            return True
    return False

def is_unit(el):
    if not isinstance(el.tag, str): return False
    if el.tag in UNIT_TAGS: return True
    return bool(set((el.get('class') or '').split()) & UNIT_CLASSES)

def in_svg(el):
    for a in el.iterancestors():
        if a.tag == 'svg' or (isinstance(a.tag, str) and a.tag.endswith('}svg')):
            return True
    return False

def english_words(s):
    return re.findall(r'[A-Za-z]{2,}', s)

def main():
    doc = lxml.html.parse(SRC).getroot()
    units = {}   # key -> {kind, en, ctx}
    order = []

    def add(kind, en, ctx):
        en_n = norm(en)
        if not en_n: return
        key = kind + '::' + en_n
        if key not in units:
            units[key] = {'kind': kind, 'en': en_n, 'ctx': ctx}
            order.append(key)

    def walk(el, path):
        if el.tag in SKIP_SUBTREE: return
        if is_unit(el) and not has_unit_desc(el):
            add('HTML', inner_html(el), path)
            return
        # orphan direct text
        if el.text and english_words(el.text) and not in_svg(el):
            add('TXT', el.text, path + '/' + str(el.tag))
        for c in el:
            if isinstance(c.tag, str):
                walk(c, path + '/' + c.tag)
            if c.tail and english_words(c.tail) and not in_svg(el):
                add('TXT', c.tail, path + '/' + str(el.tag) + '[tail]')

    body = doc.find('.//body')
    walk(body, 'body')

    # attributes
    for el in doc.iter():
        if not isinstance(el.tag, str): continue
        if el.get('data-tip'):
            add('TIP', el.get('data-tip'), el.tag + '.' + (el.get('class') or ''))
        if el.get('title') and not in_svg(el):
            add('TITLE', el.get('title'), el.tag)
    for t in doc.xpath('//*[local-name()="svg"]//*[local-name()="title"]'):
        if t.text and norm(t.text):
            add('SVGT', t.text, 'svg')

    out = [{'key': k, **units[k]} for k in order]
    json.dump(out, open('units.json','w'), ensure_ascii=False, indent=1)
    from collections import Counter
    print(Counter(u['kind'] for u in out))
    print('total units:', len(out))
    print('total words:', sum(len(u['en'].split()) for u in out))

if __name__ == '__main__':
    main()