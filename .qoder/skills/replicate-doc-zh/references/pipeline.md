# Build pipeline & content rules

## Deliverables & layout

```
docs/<slug>/
├── build/
│   ├── source_zh.md          # translated Markdown (single source of truth)
│   ├── build.py              # reproducible pipeline (adapt assets/mathwrap.py)
│   ├── template.html         # copy assets/skeleton.html, fill placeholders
│   ├── fragments/<name>.html # extracted original interactive widgets (Plotly JSON+JS)
│   ├── calculator.html       # rebuilt vanilla-JS interactive (if original has one)
│   └── picotron/…            # cached source files for static code embeds
├── assets/images/…           # every referenced image, downloaded locally
├── <slug>-zh.html            # single-file deliverable
└── <slug>-zh.md              # Markdown deliverable (widgets -> notes / fenced code)
```

Rebuild with one command; never hand-edit the deliverables.

## Pipeline stages (build.py)

1. **Normalize image paths** to relative (`(/assets/…` → `(assets/…`).
2. **Widget placeholders**: replace the original interactive blocks with
   `<!--WIDGET:name-->` tokens; insert a token after each anchor paragraph
   (blank line before AND after). Keep an ANCHORS list of (anchor-text, name).
3. **Math wrap**: `text, store = mathwrap.wrap_math(text)` (see assets/mathwrap.py).
4. **Markdown → HTML**: python-markdown with `tables, fenced_code, sane_lists, toc`
   (`slugify_unicode` for CJK headings). Then `mathwrap.restore(html, store)`.
5. **Widgets**: substitute each token with the fragment wrapped in
   `<div class="widget-frame l-body-outset"><div class="widget-scroll">…</div></div>`;
   fail loudly if a token is missing. Interactive hover-SVGs and `<audio>` are widgets too:
   inline the SVG + a ported no-fetch hover IIFE (`build/svgjs/hover.js`, `__NAME__` per
   widget; starting point in `assets/hover-svg.js` — adapt the color→element-type mappings to
   the source diagram's palette), and emit real `<audio controls preload="none">` with remote
   resolve src + Chinese legend (see pitfalls.md Assets & embeds). Scope their CSS/selectors to
   `.svg-container[id^="svg-"]` so Plotly's internal `.svg-container` is untouched.
6. **Static code embeds**: replace remote embed `<script src=…embed-v2.js?target=…>` with
   cached source slices (snippet below).
7. **Postprocess**: standalone image `<p>` → `<figure class="l-body-outset">`; italic
   `图 N：…` caption → `<figcaption>` inside preceding figure; wrap tables in
   `.table-wrap` + inject colgroup; note-boxes; sidenotes; hero/byline; attribution.
8. **TOC + template inject** → write HTML; write Markdown deliverable.

## Translation rules

- Body prose, headings, UI chrome, captions → Simplified Chinese, paragraph-by-paragraph 1:1.
- Figure-internal text (plot titles/axes/legends/hover, text baked into images) stays English.
- Prose identifiers that the original sets as `<d-math>` → explicit inline math `$…$`;
  code identifiers → backtick spans. Identifiers the original leaves as PLAIN text stay
  plain — match the original's typeset set, don't "improve" bare TeX into math.
- Keep original section order, numbering, note-boxes, sidenotes, and reference list.
- Attribution block + footer: original title/authors/year/license, link to source, statement
  that this is a translation and figure-internal text remains English. Only translate when the
  source license permits (e.g. Apache-2.0); always credit.
- **Fluency is a required pass, not optional polish.** Follow `references/translation.md`:
  build a glossary first, hunt calques (大批大小→较大的批大小), keep terminology consistent
  across all sections, and do a native-reader read of every paragraph. A faithful-but-broken
  translation is a defect the user will flag.
- **Reconcile assets against the original** with `scripts/reconcile_assets.py` (per-section
  img/interactive-svg/audio counts, comments + widget-fallbacks + theme icons excluded). A
  rendering audit cannot detect a MISSING figure; reconciliation can.

## Math fidelity acceptance (ground truth)

- Sources that already delimit all math (Jekyll books with `$`/`$$`): wrap with
  `wrap_math(..., seed=False)` — bare TeX in prose/code stays plain exactly as the
  original renders it. Apply `demote_inline_display` (paragraph-context display rule)
  and `protect_escaped_dollars` before wrapping.
- Probe BOTH the deployed original and your build with `scripts/rendered_math.mjs`
  (extracts `MathJax.startup.document.math` as `{t, d}` = TeX + RAW display flag) and diff
  the multisets; drop orig items with `d === null` (untypeset artifacts, e.g. escaped
  currency). Acceptance: missing = 0, display/inline kind mismatches = 0; extras
  allowed only for a declared intentional-improvement set (e.g. author single-`$`
  inline math the original leaves literal because its MathJax only knows `\( \)`).
  Watch for raw-HTML islands (footnotes): orig keeps `$$` display there even mid-sentence.
- `audit.mjs --expect-math/--expect-display` count reconciliation stays as the fast
  gate; it cannot see over/under-typesetting or wrong kinds — the ground-truth diff can.

## Table colgroup injector (proven)

```python
TABLE_COLS = [('模型参数量', [16, 42, 42]), ('总位数', [24, 19, 19, 19, 19]), ...]
def add_colgroup(m):
    table = m.group(0); head = table.split('</thead>')[0]
    for sig, widths in TABLE_COLS:
        if sig in head:
            cols = ''.join(f'<col style="width:{w}%">' for w in widths)
            cls = ' class="cols-8"' if len(widths) == 8 else ''
            return table.replace('<table>', '<table' + cls + '>' + cols, 1)
    return table
body = re.sub(r'<table>.*?</table>', add_colgroup, body, flags=re.S)
```

Tune widths per table until no bold token wraps mid-word; verify desktop + mobile.

## Static code embed replacer (proven)

```python
import urllib.parse
def embed_repl(m):
    t = urllib.parse.unquote(m.group(1))
    mm = re.search(r'blob/([0-9a-f]{40})/([^#]+)#L(\d+)-L(\d+)', t)
    commit, p, a, b = mm.group(1), mm.group(2), int(mm.group(3)), int(mm.group(4))
    src = (BUILD / 'picotron' / Path(p).name).read_text().split('\n')
    b = min(b, len(src))
    code = html.escape('\n'.join(src[a-1:b]))
    gut = '\n'.join(str(i) for i in range(a, b+1))
    url = f'https://github.com/<org>/<repo>/blob/{commit}/{p}#L{a}-L{b}'
    return (f'<div class="code-embed-meta"><a href="{url}">{p} · L{a}–L{b}</a></div>'
            f'<div class="code-embed-body"><pre class="code-embed-gutter" aria-hidden="true">{gut}</pre>'
            f'<pre><code class="language-python">{code}</code></pre></div>')
body = re.sub(r'<script src="https://github\.com/embed-v2\.js\?target=([^"]+)"></script>', embed_repl, body)
```

Markdown deliverable: same slice as a fenced ```python block + source link; add
`markdown="1"` to the wrapping `<details>` so GitHub renders it.

## Markdown deliverable

Widget tokens become blockquote notes pointing to the HTML version (Markdown cannot embed
interactive widgets); code embeds become fenced code; image paths relativized.