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