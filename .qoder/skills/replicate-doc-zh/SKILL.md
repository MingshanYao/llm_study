---
name: replicate-doc-zh
description: 把英文网页长文/技术手册（如 HuggingFace ultrascale-playbook、Distill 式文章）1:1 复刻为中文副本，产出 Markdown + 单文件 HTML 并重建交互组件。当用户要求"1:1 复刻成中文""翻译复刻这个文档/网页/手册""Chinese replica of this article/playbook""把这篇博客做成中文版（保留公式/图/交互）"时使用。沉淀了公式包装、表格列宽、Distill 排版、交互重建与无头浏览器验证的完整防坑流程。
---

# 1:1 中文复刻英文网页长文

## Overview

将英文网页长文逐段复刻为中文副本：保留原文结构、公式、图片、表格与交互图表，产出可本地
打开的单文件 HTML 与配套 Markdown。核心难点不在翻译，而在**包装/排版/验证**：bare TeX 的
安全包装、CJK 表格列宽、Distill 三档栏宽、交互组件本地化、以及"渲染计数对账"式验收。

## 何时用 / 不用

- 用：整篇或整章网页长文的中文 1:1 复刻（含公式/图/交互）。
- 不用：单段翻译、纯摘要、或不需要保留原版式/交互的改写。

## 工作流

### 0. 范围与许可（默认值，仅在含糊时问一次）
默认：全文复刻；Markdown + 单文件 HTML 两者都要；重建主要交互组件。先确认原文许可允许
翻译（如 Apache-2.0），否则只做引用式讲解而非全文复刻。全程保留署名与出处。

### 1. 抓取源与参照
- 下载部署版 HTML（如 `…/resolve/main/index.html`）存为参照，用于核对表格真实单元格数、
  行内数学（`<d-math>`）用法、figcaption 有无、交互组件清单。
- 列出全部引用图片与交互 fragment（**含 inline hover-SVG 与 `<audio>` 播客**，它们最易被漏掉）；
  下载图片到 `assets/images/`、SVG 到 `build/svgjs/`；抽取交互 fragment 到 `build/fragments/`；
  如有远程代码嵌入（GitHub embed-v2.js），按钉死 commit 缓存源文件。

### 2. 翻译为 build/source_zh.md
遵守 `references/pipeline.md` 的翻译规则：正文/标题/UI/图注中文；**图内文字保留英文**；
原文行内数学标识符写成显式 `$…$`、代码标识符用反引号；保留章节顺序、note-box、sidenote、参考列表。
**先建术语表再翻译**，并按 `references/translation.md` 做通顺度审校：专业术语直接用英文
（如 batch size / micro-batch / global batch size，不要硬译成"批大小/大批大小"）、有自然中文译法的术语保持中文、统一全书术语、母语者视角逐段复读。

### 3. 搭建 build.py
以 `assets/mathwrap.py` 为数学包装核心、`assets/skeleton.html` 为模板，按
`references/pipeline.md` 的八阶段流水线组装。**不要手写交付物**，一切由 build.py 再生。
表格 colgroup、静态代码嵌入替换器直接用 pipeline.md 中已验证的代码片段。

### 4. 验证循环（修到全绿为止）
1. `python3 scripts/static_scan.py <out>.html` —— 资产存在、表格列数一致、prose 无残留artifact。
2. `python3 scripts/reconcile_assets.py <original>.html <out>.html` —— 逐节对账内容图/交互SVG/音频，
   揪出**被漏掉的图**（渲染审计查不出"缺失"，对账才能）。详见 `references/translation.md`。
3. 启动无头 Chrome（`--remote-debugging-port=9222`），跑
   `node scripts/audit.mjs <out>.html --expect-math <build打印的span数> --shots <dir>`。
4. **计数对账**：rendered `mjx-container` 必须等于 build 打印的 math spans；不等就用
   `MathJax.startup.document.math` 的 TeX 列表与 stash 逐条 diff，定位未排版的具体公式。
5. **通顺度审校**：按 `references/translation.md` 逐段母语复读，修硬译/术语漂移/残留英文。
6. 任何 PROBLEMS → 对照 `references/pitfalls.md` 找对应条目修 build.py/source → 重建 → 重跑。
7. 截图目视（公式区、表格、交互、移动端），最后 `open` 交付物请用户终审。

### 5. 交付
单文件 HTML + Markdown + build/ 源码；署名/许可/出处齐全；向用户汇报本轮修掉的问题类别。

## 验收清单（全绿才交付）

- math spans == mjx-container（含 display/inline 构成 `--expect-display`）；`mjx-merror` 0；prose 无字面 `$`/`$$`/`![`/`\_`/stray `**`/反引号。
- **数学 ground-truth 对账**：`scripts/rendered_math.mjs` 抓原站部署版与本站渲染后的 TeX+display 列表逐条 diff；missing=0、display/inline 种类错配=0；extra 仅允许已声明的有意改进（如原站 MathJax 不排版的作者单 `$`、原站排版失败的公式）。计数对账只防"包装了的没渲染"，防不了多排/漏排/排错种类。
- 图片全部 `naturalWidth>0`；Plotly 图均有 svg 且尺寸正常；移动端无横向溢出。
- **资产对账**：`reconcile_assets.py` 逐节内容图/交互SVG/音频与原版一致，无漏图（含 inline hover-SVG 与 `<audio>`）。
- 表格无 raw pipe、无 mid-token 断行、桌面+移动不溢出；宽表 outset。
- 交互组件（滑块/下拉/折叠目录/hover-SVG/音频）实时联动且可复位；控制台 0 报错。
- **通顺度**：无逐字硬译（如"大批大小"）、全书术语统一（批大小/微批大小/显存 vs 内存）、已做母语者逐段复读。
- 图内文字为英文、正文为中文；署名与许可齐全。

## Resources

- `assets/mathwrap.py` — 已单测的数学包装模块（wrap_math/restore），含全部防坑 guard。
- `assets/skeleton.html` — Distill 式单文件模板（三档栏宽、可折叠目录、表格/图/note CSS、SRI 钉死 CDN、Plotly resize workaround）。
- `assets/hover-svg.js` — inline hover-SVG 增强 IIFE 范例（`__NAME__` 占位；按源图调色板改 color→type 映射）。
- `scripts/static_scan.py` — 无浏览器静态扫描（资产/表格列数/prose artifact）。
- `scripts/reconcile_assets.py` — 与原版逐节对账内容图/交互SVG/音频，揪出被漏掉的图（渲染审计查不出"缺失"）。
- `scripts/audit.mjs` — 无头 Chrome CDP 运行时审计 + 截图 + 移动端_pass + 计数对账（`--expect-math`/`--expect-display`）。
- `scripts/rendered_math.mjs` — 抓任意 URL/本地页渲染后的 MathJax TeX+display 列表（ground-truth 数学对账探针）。
- `references/pipeline.md` — 八阶段流水线、翻译规则、colgroup 与静态嵌入代码片段。
- `references/translation.md` — 通顺度/术语表审校 + 资产对账方法（两类渲染审计抓不到的缺陷）。
- `references/pitfalls.md` — 症状→根因→修复 防坑目录（数学/表格/排版/资产/探针/翻译）。