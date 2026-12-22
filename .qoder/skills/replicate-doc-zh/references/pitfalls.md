# Pitfalls catalog (each earned by a real rendering bug)

Read the section matching the symptom before "fixing" blindly. Every guard in
`assets/mathwrap.py` and every CSS rule in `assets/skeleton.html` maps to an entry here.

## Math (MathJax 3.2.2)

- **`\text{num\_layers}` renders a literal backslash glyph.** MathJax 3.2.2 text-mode
  treats `\_` as an escaped char and emits `\`. Use a RAW underscore inside `\text{}`
  (`\text{num_layers}`) or `\text{num}\_\text{layers}`. Math-mode `\_` (outside `\text`)
  is fine. Verify by reading `mjx-c5F` (underscore) vs `mjx-c5C` (backslash) in the DOM.
- **Display-math double-wrap / widget swallow.** If a widget placeholder comment line
  merges into the following equation paragraph, the display path wraps
  `$$<!--WIDGET-->…formula$$`; after widget substitution the div lands inside the math
  delimiters, the browser splits the `<p>`, and the equation degrades to bare `$$` text
  nodes. Treat widget token lines as hard paragraph boundaries (flush before + blank after).
- **URL / HTML-attribute tokens mistaken for math.** Subscript/superscript seeding
  (`SUBSUP`) matches `data_parallel` inside `<script src="…%2Fdata_parallel…">` and inside
  markdown link URLs, injecting `$…$` into the URL and breaking it. Skip spans: existing
  math, `](…)`, `![…](…)`, `<…>` tags, and bare `https?://…`. Also never display-wrap a
  paragraph containing raw HTML (`<[a-zA-Z/]`).
- **Image paragraphs destroyed by seeding.** Filenames/alts contain `_`; if an image
  paragraph enters the display or inline path it becomes literal `![…` text or loses the
  `<img>`. Pass standalone image/link paragraphs through untouched (`MEDIA.fullmatch`),
  and keep `[` `]` OUT of `MATH_CHARS` so extension cannot cross `![`.
- **Bold + math collision.** `**S^2 …**` lets the span extension swallow the opening `**`
  (`*` is a math char), breaking bold and leaking `**`. Write explicit math inside the
  bold: `**$S^2$ …**`.
- **Prose identifiers leak as plain text.** `n_{heads}`, `10^{-4}`, `seq\_len^2` need
  `SUBSUP` seeding in addition to backslash-command seeding, else they render un-typeset.
- **Stash/restore ordering.** Stash `$$…$$` (re.S) FIRST, then `$…$`, as `MATHZnZ`
  placeholders before markdown; restore after conversion. Placeholders are alphanumeric so
  markdown never mangles them. `MATHZ1Z` is not a prefix of `MATHZ12Z` (trailing Z guards).
- **Count reconciliation is the acceptance test.** stashed spans must equal rendered
  `mjx-container` count. Diff the actual TeX via
  `Array.from(MathJax.startup.document.math).map(m=>m.math)` against the stash to find
  exactly which spans failed; a raw count alone hides which ones.
- **Single-line triple-backtick code spans poison fence state.** Source prose like
  ```` ```%fusion.1 = …``` ```` (one line, opens AND closes) is an inline code span, not a
  fence. A naive `line.startswith('```')` toggle flips `in_fence` forever after, silently
  skipping math wrapping / link rewriting / heading ids for the rest of the chapter —
  counts still reconcile because both sides skip the same region. Toggle only on
  `re.fullmatch(r'`{3,}[^`]*', line.strip())` (info string or bare close, no trailing backticks).
- **`$$` does not mean display.** Jekyll books convert `$$…$$` to display `\[...\]` ONLY
  when the block is its own paragraph and occupies whole lines; glued into a paragraph
  (even multi-line) or embedded in prose it becomes INLINE. Rendering every `$$` as
  display shatters sentences into centered equation islands. Use
  `mathwrap.demote_inline_display` (paragraph-context + whole-line test); demoted
  multi-line blocks collapse to one line so line-safe stash regexes keep working.
- **The original may not typeset single `$` at all.** Some books configure MathJax with
  only `\( \)` / `\[ \]`; author-written `$x$` then stays LITERAL on the deployed site.
  Decide the policy explicitly (typesetting it is an intentional improvement over the
  original's defect) and encode it in the fidelity acceptance, don't discover it by eye.
- **Escaped currency `\$` pairs into fake math spans.** `\$10/hour … \$4/hour` makes the
  stash regex swallow the prose between as one "equation". Run
  `mathwrap.protect_escaped_dollars` (`\$` → `&#36;`, fence-aware) before wrapping.
- **Count reconciliation is necessary but NOT sufficient.** stash==rendered still passes
  while you over-typeset bare TeX/code, under-typeset missed spans, or get display/inline
  kinds wrong. Ground truth = the deployed page's RENDERED TeX list
  (`scripts/rendered_math.mjs`, `MathJax.startup.document.math` → {math, display});
  diff multisets + display flags against your build. Raw delimiter counts on deployed
  HTML are polluted (jQuery `$` in attributes, `$` inside HTML comments, mispaired
  multi-line spans) — never accept against them.
- **Raw-HTML islands bypass the Jekyll conversion.** Inside `<d-footnote>` / raw HTML
  blocks the `$$…$$` → `\[...\]` rewrite never runs, so raw `$$` reaches MathJax whose
  DEFAULT displayMath includes `$$` — the equation is DISPLAY even mid-sentence. The
  demote rule therefore has exceptions: check the orig's rendered kind per span and keep
  such equations display (own-paragraph `$$` inside the footnote definition).
- **Untypeset orig artifacts pollute the ground truth.** MathJax can record math items
  with `display === null` (never typeset; e.g. escaped currency `\$` leaves a lone `$`
  span on the orig). They are not rendered equations: the probe must emit the RAW display
  flag and the diff must drop `null` items, else you chase phantom MISS entries.
- **Translation-introduced math.** A paraphrase that adds a `$…$` span the original never
  typesets (writing `$1/Y$` where the orig says "reduced by $Y$") shows up as unexplained
  EXTRA in the ground-truth diff. Match the original's typeset SET, not just its meaning.

## Tables

- **Raw pipe text instead of a table** = malformed Markdown: missing leading empty header
  cell (original often has one), or separator/body column-count mismatch. Rebuild to match
  the ORIGINAL deployed HTML cell counts, not a guessed shape.
- **Squeezed CJK cells / orphan lines / mid-token breaks** = auto table layout. Use
  `table-layout:fixed` + a per-table `<colgroup>` of percent widths keyed by a header-text
  signature; tune widths until no cell wraps a bold token mid-word. `td strong{white-space:nowrap}`.
- **Wide (8-col) tables overflow mobile.** Give them a larger `min-width` inside
  `.table-wrap{overflow-x:auto}` and an outset width via `.table-wrap:has(table.cols-8)`.
- **Wrapping:** `th,td{vertical-align:top;overflow-wrap:break-word;text-wrap:pretty}`.

## Layout / typography

- **Full-width text & off-center figures** = missing Distill tiers. Set
  `--body-w/--outset-w/--page-w` at 768/1000/1180 breakpoints; center outset figures with
  `left:50%;transform:translateX(-50%)`.
- **Figure-internal text must stay ORIGINAL English** (plot titles/axes/legends/hover,
  text baked into images). Only body prose and UI chrome are translated.
- **Plotly plots don't resize** because fragments pin `layout.width/height`, making
  `Plotly.Plots.resize` a no-op. Relayout to `parentElement.clientWidth` on resize/load.
- **TOC:** white fixed sidebar, collapsible ≥1360px with `localStorage` persistence +
  overlay below; dispatch a `resize` event after toggling so plots reflow.

## Assets & embeds

- **Missing local image** renders as broken `<img>` even though the original references it.
  Download every referenced asset from the source repo (`…/resolve/main/<path>`); verify
  `naturalWidth>0` at runtime, not just file existence.
- **Remote code-embed scripts (GitHub `embed-v2.js`) fail on `file://`** (CORS/network) →
  empty collapsible blocks. Replace with self-contained static highlighted code fetched at
  the pinned commit + line range, with a line-number gutter and a source link; use fenced
  code in the Markdown deliverable.
- **Dropped interactive hover-SVG.** Originals render some diagrams as an inline SVG plus a
  JS "hover-enhance" script that `fetch()`es the `.svg` at runtime. On `file://` that fetch
  fails (CORS) so the diagram never appears — and a naive translation drops the whole block,
  losing a figure the user WILL notice ("First Steps 少了一张图"). Fix: download the `.svg`,
  inline it in a `<div class="svg-container" id="svg-NAME">`, and port the enhance script as
  a self-contained IIFE (no fetch): insert the hover `<style>`, tag `path`s by their
  fill/stroke color, set `width/height=100%` + `preserveAspectRatio`, and wire
  `mouseover/mouseout` to an `#svg-NAME-info` caption. Keep figure-internal text English.
- **Audio shipped as prose fallback.** Originals embed `<audio>` podcasts with a text
  fallback; translating only the fallback loses the player. Emit a real
  `<audio controls preload="none"><source src="…resolve/main/assets/audio/<%20-encoded>.wav"
  type="audio/wav"></audio>` (remote HF resolve URL; `preload=none` so the file isn't fetched
  until play) + a Chinese legend + an 音频源 link. Don't commit heavy wavs; don't require ffmpeg.
- **Plotly also uses `class="svg-container"` internally.** Any custom CSS or audit selector
  keyed on bare `.svg-container` will hit Plotly's own wrappers (false "bad svg" reports and
  broken plot sizing). Scope to `.svg-container[id^="svg-"]` in BOTH the template CSS and the
  runtime audit.
- **Asset reconciliation false-positives.** Counting `<img>` naively against the original
  over-reports "missing" figures: originals comment out draft/placeholder figures, ship a
  static fallback `<img>` for every interactive widget (the replica renders the live widget
  instead), and include theme icons (sun/moon). Strip `<!--.*?-->` first, then exclude
  widget-fallback basenames + theme icons before comparing. See `scripts/reconcile_assets.py`.

## Verification probes (headless Chrome CDP)

- **`scroll-behavior:smooth` breaks `scrollIntoView` timing** in probes; use
  `{behavior:'instant'}`.
- **Screenshot clip is document-space**, but `getBoundingClientRect` is viewport-space:
  add `scrollX/scrollY` or shots come out blank.
- **Mobile emulation width quirk:** `innerWidth` may report override+23 (413 for 390).
  Judge overflow by `scrollWidth - innerWidth`, not absolute width.
- **Calculator false-negative:** capturing the "after" snapshot AFTER restoring the slider
  makes `changed` always false. Snapshot BEFORE restoring (mid), then restore and compare
  restored==before separately.

## Translation fluency (calques & terminology)

- **Word-for-word calques read as broken Chinese.** "a large batch size" → "大批大小" is
  unidiomatic. The fix is usually to KEEP the professional term in English and wrap Chinese
  grammar around it: "较大的 batch size" / "batch size 越小" (a Chinese ML reader says
  "batch size", not "批大小"). Same class: "小批大小" → "较小的 batch size". For terms that
  DO have a settled Chinese rendering, use a degree phrase (较大的/较小的) — never a bare
  adjective+noun coinage. See `references/translation.md` for which terms stay English vs Chinese.
- **Terminology must be consistent across the whole book.** Pick ONE rendering per term and
  apply it everywhere: batch size → **batch size** (English; not 批大小/批次大小/批量大小
  mixed), gradient → 梯度, activation → 激活值, checkpoint → 检查点, throughput → 吞吐量,
  memory → 显存 (GPU) vs 内存 (host/CPU hierarchy — legitimately different, don't "unify").
  Build a glossary up front (`references/translation.md`) and grep the finished md for each variant.
- **Do a native-reader fluency pass, not just a fidelity pass.** After the 1:1 translation,
  re-read every paragraph as Chinese prose: fix calques, awkward 的-chains, mistranslated
  colors/quantities (e.g. pink 粉色 rendered as 红色). Keep professional terms English per the
  policy; what must NOT remain is leftover English *sentences/clauses* in body prose.
  Figure-internal English and individual English terms stay. This pass is separate from the
  rendering audit — a page can render perfectly and still read badly.