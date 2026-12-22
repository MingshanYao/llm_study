#!/usr/bin/env python3
"""Reconcile visual assets between the ORIGINAL deployed HTML and the replica.

Usage: python3 reconcile_assets.py original.html replica.html [--ignore a,b,c]

Splits both documents at <h2> boundaries (section order must match) and compares,
per section: content <img>, interactive hover-SVG containers, and <audio> elements.
Excludes HTML comments (originals comment out draft figures), theme icons, and the
static fallback <img> that originals ship for each interactive widget (the replica
renders the live widget instead, so those imgs are legitimately absent).
Exit 0 = reconciled, 1 = missing/extra assets.
"""
import re
import sys
from pathlib import Path


def sections(path):
    h = Path(path).read_text()
    h = re.sub(r'<!--.*?-->', '', h, flags=re.S)
    parts = re.split(r'(<h2[^>]*>)', h)
    secs, cur, title = [], parts[0], '(front)'
    for i in range(1, len(parts), 2):
        secs.append((title, cur))
        title = re.sub(r'<[^>]+>', '', parts[i + 1].split('</h2>')[0])[:40]
        cur = parts[i + 1]
    secs.append((title, cur))
    return secs


def widget_names(replica_html):
    names = set(re.findall(r'class="plotly-graph-div[^"]*"\s+id="([^"]+)"', replica_html))
    names |= set(re.findall(r'id="([^"]+)"\s+class="plotly-graph-div', replica_html))
    names |= {m[len('svg-'):] for m in re.findall(r'class="svg-container" id="(svg-[^"]+)"', replica_html)}
    return names


def counts(sec, ignore):
    imgs = []
    for s in re.findall(r'<img[^>]+src="([^"]+)"', sec):
        b = s.split('/')[-1].rsplit('.', 1)[0]
        if b in ignore:
            continue
        imgs.append(b)
    svgs = re.findall(r'class="svg-container" id="(svg-[^"]+)"', sec)
    audio = len(re.findall(r'<audio', sec))
    return imgs, svgs, audio


def main():
    orig, rep = sys.argv[1], sys.argv[2]
    ignore = {'sun', 'moon'}
    if '--ignore' in sys.argv:
        ignore |= set(sys.argv[sys.argv.index('--ignore') + 1].split(','))
    rh = Path(rep).read_text()
    ignore |= widget_names(rh)
    o, r = sections(orig), sections(rep)
    problems = []
    if len(o) != len(r):
        problems.append(f'section count differs: original {len(o)} vs replica {len(r)}')
    for (ot, os), (rt, rs) in zip(o, r):
        oi, osvg, oa = counts(os, ignore)
        ri, rsvg, ra = counts(rs, ignore)
        if oi != ri:
            missing = [x for x in oi if x not in ri]
            extra = [x for x in ri if x not in oi]
            problems.append(f'[{ot}] images missing={missing} extra={extra}')
        if osvg != rsvg:
            problems.append(f'[{ot}] interactive svgs original={osvg} replica={rsvg}')
        if oa != ra:
            problems.append(f'[{ot}] audio original={oa} replica={ra}')
    if problems:
        print('RECONCILE PROBLEMS:')
        for p in problems:
            print(' -', p)
        sys.exit(1)
    print(f'reconciled: {len(o)} sections, content images/svg/audio all match')


if __name__ == '__main__':
    main()