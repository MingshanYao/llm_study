#!/usr/bin/env python3
"""Apply translations to original.html -> ../kimi-k3-roofline-zh.html (single file)."""
import json, glob, re
import lxml.html
from lxml.html import tostring
from extract_units import (is_unit, has_unit_desc, inner_html, norm, in_svg,
                           english_words, SKIP_SUBTREE)
from phrases import phrase_translate_text, coverage_ok

SRC = 'original.html'
OUT = '../kimi-k3-roofline-zh.html'
ORIGIN = 'https://anijain2305.github.io'
POST_URL = ORIGIN + '/posts/kimi-k3-roofline/'

units = json.load(open('units_classified.json'))
manual = {}
for f in sorted(glob.glob('trans/batch_*.json')) + sorted(glob.glob('trans/rem_*.json')):
    manual.update(json.load(open(f)))
aria = json.load(open('trans/aria.json'))
zh_by_key = {}
for u in units:
    zh = manual.get(str(u['id'])) or u.get('zh_auto')
    if zh:
        zh_by_key[u['key']] = zh

doc = lxml.html.parse(SRC).getroot()
stats = {'HTML': 0, 'TXT': 0, 'TIP': 0, 'TITLE': 0, 'SVGT': 0, 'ARIA': 0}
miss = []

def keep_ws(orig, zh):
    lead = orig[:len(orig) - len(orig.lstrip())]
    trail = orig[len(orig.rstrip()):]
    return lead + zh + trail

def set_inner(el, zh):
    orig = inner_html(el)
    frag = lxml.html.fragment_fromstring(keep_ws(orig, zh), create_parent='div')
    for c in list(el):
        el.remove(c)
    el.text = frag.text
    for c in frag:
        el.append(c)

def walk(el):
    if el.tag in SKIP_SUBTREE:
        return
    if is_unit(el) and not has_unit_desc(el):
        key = 'HTML::' + norm(inner_html(el))
        zh = zh_by_key.get(key)
        if zh:
            set_inner(el, zh)
            stats['HTML'] += 1
        elif english_words(re.sub(r'<[^>]+>', ' ', inner_html(el))):
            miss.append(('HTML', key[:100]))
        return
    if el.text and english_words(el.text) and not in_svg(el):
        key = 'TXT::' + norm(el.text)
        zh = zh_by_key.get(key)
        if zh:
            el.text = keep_ws(el.text, zh)
            stats['TXT'] += 1
        else:
            miss.append(('TXT', key[:100]))
    for c in el:
        if isinstance(c.tag, str):
            walk(c)
        if c.tail and english_words(c.tail) and not in_svg(el):
            key = 'TXT::' + norm(c.tail)
            zh = zh_by_key.get(key)
            if zh:
                c.tail = keep_ws(c.tail, zh)
                stats['TXT'] += 1
            else:
                miss.append(('TXT-tail', key[:100]))

walk(doc.find('.//body'))

for el in doc.iter():
    if not isinstance(el.tag, str):
        continue
    if el.get('data-tip'):
        key = 'TIP::' + norm(el.get('data-tip'))
        zh = zh_by_key.get(key)
        if zh:
            el.set('data-tip', zh)
            stats['TIP'] += 1
        else:
            miss.append(('TIP', key[:100]))
    if el.get('title') and not in_svg(el):
        key = 'TITLE::' + norm(el.get('title'))
        zh = zh_by_key.get(key)
        if zh:
            el.set('title', zh)
            stats['TITLE'] += 1
        else:
            miss.append(('TITLE', key[:100]))
    if el.get('aria-label'):
        a = el.get('aria-label')
        if a in aria:
            el.set('aria-label', aria[a])
            stats['ARIA'] += 1
        else:
            zh = phrase_translate_text(a)
            ok, _ = coverage_ok(zh)
            if ok:
                el.set('aria-label', zh)
                stats['ARIA'] += 1
            else:
                miss.append(('ARIA', a[:100]))
for t in doc.xpath('//*[local-name()="svg"]//*[local-name()="title"]'):
    if t.text and norm(t.text):
        key = 'SVGT::' + norm(t.text)
        zh = zh_by_key.get(key)
        if zh:
            t.text = zh
            stats['SVGT'] += 1
        else:
            miss.append(('SVGT', key[:100]))

print('applied:', stats)
print('misses:', len(miss))
for m in miss[:30]:
    print('  ', m)

# ---- head / chrome ----
doc.set('lang', 'zh-CN')
doc.find('.//title').text = '在 512 张 GB300 上训练 Kimi K3，怎样最快？| Animesh Jain（中文翻译）'
for m in doc.xpath('//meta[@name="description"]'):
    m.set('content', '从第一性原理构建的性能模型，以及用它为 2.78T 参数的 Kimi K3 在 512 张 GB300 上的训练排序并行配置的手册：显存、计算与通信。（非官方中文翻译）')

for l in doc.xpath('//link[@rel="stylesheet"]'):
    href = l.get('href')
    if href.startswith('https://fonts.'):
        continue
    path = {'/css/site.css': 'site.css',
            '/posts/kimi-k3-roofline/article.css': 'article.css',
            '/posts/kimi-k3-roofline/shell.css': 'shell.css'}[href]
    style = lxml.html.Element('style')
    style.text = '\n' + open(path).read() + '\n'
    l.getparent().replace(l, style)
for l in doc.xpath('//link[@rel="alternate"]'):
    l.set('href', ORIGIN + l.get('href'))

js = open('article.js').read()
assert '&#10005; Unpin' in js
js = js.replace('&#10005; Unpin', '&#10005; 取消固定')
for s in doc.xpath('//script[@src]'):
    assert s.get('src').endswith('article.js')
    del s.attrib['src']
    s.text = '\n' + js + '\n'

for a in doc.xpath('//a[@href]'):
    h = a.get('href')
    if h.startswith('/'):
        a.set('href', ORIGIN + h)

# attribution banner, first thing in the blog column
blog = doc.find('.//div[@class="blog"]')
banner = lxml.html.fragment_fromstring(
    '<div class="trans-note" style="max-width:860px;margin:0 0 18px;padding:10px 14px;'
    'background:#fdf1d6;border-radius:8px;color:#52514e;font-size:13px;line-height:1.6;">'
    '本文为非官方中文翻译，仅供个人学习交流。原文：<a href="' + POST_URL + '">'
    'What Is the Fastest Way to Train Kimi K3 on 512 GB300s?</a>，作者 Animesh Jain'
    '（2026-11-03 发布，2026-12-09 更新）。译文保留原文的结构、公式、表格与交互组件；'
    '图内文字保留英文。翻译如有错漏，以原文为准。</div>', create_parent=False)
blog.insert(0, banner)

html = tostring(doc, encoding='unicode', doctype='<!DOCTYPE html>')
open(OUT, 'w').write(html)
print('wrote', OUT, len(html), 'bytes')