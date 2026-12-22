// Runtime audit of a built single-file replica via headless-Chrome CDP.
// Usage: node audit.mjs <page.html> [--port 9222] [--shots DIR] [--expect-math N]
//        [--shot name=cssSelector ...]
// Requires a headless Chrome already listening, e.g.:
//   "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" \
//     --headless=new --remote-debugging-port=9222 --no-first-run about:blank &
// Exit 0 = clean, 1 = problems. Prints a JSON report + PROBLEMS lines.
import fs from 'fs';
import path from 'path';

const argv = process.argv.slice(2);
const fileArg = argv.find(a => !a.startsWith('--'));
if (!fileArg) { console.error('usage: node audit.mjs <page.html> [--port N] [--shots DIR] [--expect-math N] [--shot name=sel]'); process.exit(2); }
const opt = (k, d) => { const i = argv.indexOf('--' + k); return i >= 0 ? argv[i + 1] : d; };
const port = opt('port', '9222');
const shotsDir = opt('shots', '');
const expectMath = opt('expect-math', '');
const expectDisplay = opt('expect-display', '');
const url = 'file://' + path.resolve(fileArg);

let tabs;
try { tabs = await (await fetch(`http://127.0.0.1:${port}/json`)).json(); }
catch { console.error(`PROBLEM: no Chrome on port ${port}. Launch headless Chrome with --remote-debugging-port=${port} first.`); process.exit(2); }
const page = await (await fetch(`http://127.0.0.1:${port}/json/new?about:blank`, { method: 'PUT' })).json();
const ws = new WebSocket(page.webSocketDebuggerUrl);
await new Promise(r => ws.onopen = r);
let id = 0; const pending = new Map(); const consoleErrs = [];
ws.onmessage = e => {
  const m = JSON.parse(e.data);
  if (m.id && pending.has(m.id)) { pending.get(m.id)(m); pending.delete(m.id); }
  if (m.method === 'Runtime.exceptionThrown') consoleErrs.push('EXC ' + JSON.stringify(m.params.exceptionDetails).slice(0, 200));
  if (m.method === 'Runtime.consoleAPICalled' && m.params.type === 'error') consoleErrs.push('CON ' + m.params.args.map(a => a.value || a.description || '').join(' ').slice(0, 200));
};
const send = (method, params = {}) => new Promise(res => { const i = ++id; pending.set(i, res); ws.send(JSON.stringify({ id: i, method, params })); });
const evaljs = async (expr) => (await send('Runtime.evaluate', { expression: expr, returnByValue: true, awaitPromise: true })).result?.result?.value;
const load = async (w, h, mobile) => {
  await send('Emulation.setDeviceMetricsOverride', { width: w, height: h, deviceScaleFactor: mobile ? 2 : 1, mobile });
  await send('Page.navigate', { url });
  await new Promise(r => setTimeout(r, mobile ? 12000 : 14000));
  await evaljs(`window.MathJax && MathJax.startup && MathJax.startup.promise`);
};
const shot = async (name, sel) => {
  if (!shotsDir) return;
  const box = await evaljs(`(() => { const el = ${sel}; if (!el) return null; el.scrollIntoView({ block: 'center', behavior: 'instant' }); const b = el.getBoundingClientRect(); return { x: b.x + scrollX, y: b.y + scrollY, w: b.width, h: b.height }; })()`);
  if (!box) { console.log('shot skip (not found):', name); return; }
  await new Promise(r => setTimeout(r, 500));
  const r = await send('Page.captureScreenshot', { format: 'png', clip: { x: Math.max(0, box.x - 8), y: Math.max(0, box.y - 8), width: box.w + 16, height: Math.min(6000, box.h + 16), scale: 1 } });
  fs.mkdirSync(shotsDir, { recursive: true });
  fs.writeFileSync(path.join(shotsDir, name + '.png'), Buffer.from(r.result.data, 'base64'));
};

await send('Page.enable'); await send('Runtime.enable');
await load(1600, 1000, false);

const report = await evaljs(`(() => {
  const out = {};
  out.mathContainers = document.querySelectorAll('mjx-container').length;
  out.mathDisplay = document.querySelectorAll('mjx-container[display="true"]').length;
  out.mathErrors = Array.from(document.querySelectorAll('mjx-merror')).map(m => (m.getAttribute('title') || m.textContent).slice(0, 80));
  // literal math delimiters left un-typeset in prose
  const dollar = [];
  const w = document.createTreeWalker(document.querySelector('main') || document.body, NodeFilter.SHOW_TEXT);
  let n; while ((n = w.nextNode())) {
    if (n.nodeValue.includes('$') && !n.parentElement.closest('code,pre,script,style,mjx-container'))
      dollar.push(n.nodeValue.trim().slice(0, 60));
  }
  out.literalDollar = dollar;
  out.imgs = document.images.length;
  out.imgBad = Array.from(document.images).filter(im => !im.complete || !im.naturalWidth).map(im => im.src.split('/').pop());
  out.plots = Array.from(document.querySelectorAll('.plotly-graph-div')).map(d => ({ w: d.clientWidth, h: d.clientHeight, svg: !!d.querySelector('svg.main-svg') }));
  out.plotBad = out.plots.filter(p => !p.svg || p.w < 50 || p.h < 50);
  const txt = document.body.innerText;
  out.artifacts = {};
  for (const pat of ['![', '\\\\_', '\\\\times', '\\\\frac', '](', '[^']) {
    const i = txt.indexOf(pat);
    if (i >= 0) out.artifacts[pat] = txt.slice(Math.max(0, i - 50), i + 50).replace(/\\n/g, ' ');
  }
  out.overflow = document.documentElement.scrollWidth - window.innerWidth;
  out.noteBoxes = document.querySelectorAll('.note-box').length;
  out.figures = document.querySelectorAll('figure').length;
  out.figcaptions = document.querySelectorAll('figcaption').length;
  out.tables = document.querySelectorAll('table').length;
  out.svgs = Array.from(document.querySelectorAll('.svg-container[id^="svg-"]')).map(c => {
    const s = c.querySelector('svg');
    return { id: c.id, svg: !!s, tagged: s ? s.querySelectorAll('path[data-element-id]').length : 0, w: s ? Math.round(s.getBoundingClientRect().width) : 0 };
  });
  out.audio = Array.from(document.querySelectorAll('audio')).map(a => ({ controls: a.controls, src: !!a.querySelector('source') }));
  const calc = document.querySelector('.calc-frame');
  out.calc = null;
  if (calc) {
    const ranges = calc.querySelectorAll('input[type=range]');
    const snap = () => calc.innerText.length + ':' + (calc.querySelector('svg') ? calc.querySelector('svg').innerHTML.length : 0);
    const before = snap(); let mid = before, restored = before;
    if (ranges.length) {
      const r0 = ranges[0], old = r0.value;
      r0.value = r0.max; r0.dispatchEvent(new Event('input', { bubbles: true })); mid = snap();
      r0.value = old; r0.dispatchEvent(new Event('input', { bubbles: true })); restored = snap();
    }
    out.calc = { ranges: ranges.length, selects: calc.querySelectorAll('select').length, changed: before !== mid, restoredOk: restored === before, svg: !!calc.querySelector('svg') };
  }
  return out;
})()`);

const toc = await evaljs(`(() => { const b = document.getElementById('toc-toggle'); if (!b) return null; const before = document.body.classList.contains('toc-collapsed'); b.click(); const mid = document.body.classList.contains('toc-collapsed'); b.click(); return { before, mid, after: document.body.classList.contains('toc-collapsed') }; })()`);

for (let i = 0; i < argv.length; i++) if (argv[i] === '--shot') { const eq = argv[i + 1].indexOf('='); await shot(argv[i + 1].slice(0, eq), argv[i + 1].slice(eq + 1)); }
if (shotsDir) { await shot('math', `document.querySelector('mjx-container[display="true"]')`); await shot('calc', `document.querySelector('.calc-frame')`); }

await load(390, 844, true);
const mob = await evaljs(`(() => ({
  overflow: document.documentElement.scrollWidth - window.innerWidth,
  plotBad: Array.from(document.querySelectorAll('.plotly-graph-div')).map(d => d.clientWidth).filter(w => w > window.innerWidth || w < 50),
  imgBad: Array.from(document.images).filter(im => !im.complete || !im.naturalWidth).length,
  mathErrors: document.querySelectorAll('mjx-merror').length
}))()`);
if (shotsDir) await shot('calc_mobile', `document.querySelector('.calc-frame')`);

const problems = [];
if (report.mathErrors.length) problems.push('math errors: ' + JSON.stringify(report.mathErrors));
if (report.literalDollar.length) problems.push('un-typeset math ($ left in prose): ' + report.literalDollar.length);
if (expectMath && report.mathContainers !== +expectMath) problems.push(`mathContainers ${report.mathContainers} != expected ${expectMath}`);
if (expectDisplay && report.mathDisplay !== +expectDisplay) problems.push(`mathDisplay ${report.mathDisplay} != expected ${expectDisplay} (inline/display composition wrong)`);
if (report.imgBad.length) problems.push('broken images: ' + report.imgBad.join(','));
if (report.plotBad.length) problems.push('bad plots: ' + JSON.stringify(report.plotBad));
if (report.svgs.some(s => !s.svg || !s.tagged || s.w < 50)) problems.push('bad interactive svgs: ' + JSON.stringify(report.svgs));
if (report.audio.some(a => !a.controls || !a.src)) problems.push('bad audio elements: ' + JSON.stringify(report.audio));
if (Object.keys(report.artifacts).length) problems.push('prose artifacts: ' + JSON.stringify(report.artifacts));
if (report.overflow > 0) problems.push('desktop horizontal overflow ' + report.overflow);
if (report.calc && !report.calc.changed) problems.push('calculator slider did not change output');
if (report.calc && !report.calc.restoredOk) problems.push('calculator did not restore');
if (toc && !(toc.before !== toc.mid && toc.after === toc.before)) problems.push('toc toggle broken ' + JSON.stringify(toc));
if (consoleErrs.length) problems.push('console errors: ' + consoleErrs.slice(0, 5).join(' | '));
if (mob.overflow > 0) problems.push('mobile overflow ' + mob.overflow);
if (mob.plotBad.length) problems.push('mobile bad plots ' + mob.plotBad.length);
if (mob.imgBad) problems.push('mobile broken images ' + mob.imgBad);
if (mob.mathErrors) problems.push('mobile math errors ' + mob.mathErrors);

console.log(JSON.stringify({ ...report, tocToggle: toc, mobile: mob, consoleErrors: consoleErrs.slice(0, 5) }, null, 1));
if (problems.length) { console.log('PROBLEMS:'); problems.forEach(p => console.log(' -', p)); process.exit(1); }
console.log('runtime audit: clean');
ws.close();
await fetch(`http://127.0.0.1:${port}/json/close/${page.id}`);