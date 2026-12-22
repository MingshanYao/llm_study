// Widget interaction probe for the zh replica via CDP.
const port = 9222;
const url = 'file://' + process.argv[2];
const page = await (await fetch(`http://127.0.0.1:${port}/json/new?about:blank`, { method: 'PUT' })).json();
const ws = new WebSocket(page.webSocketDebuggerUrl);
await new Promise(r => ws.onopen = r);
let id = 0; const pending = new Map(); const errs = [];
ws.onmessage = e => {
  const m = JSON.parse(e.data);
  if (m.id && pending.has(m.id)) { pending.get(m.id)(m); pending.delete(m.id); }
  if (m.method === 'Runtime.exceptionThrown') errs.push(JSON.stringify(m.params.exceptionDetails).slice(0, 300));
};
const send = (method, params = {}) => new Promise(res => { const i = ++id; pending.set(i, res); ws.send(JSON.stringify({ id: i, method, params })); });
const ev = async (expr) => {
  const r = await send('Runtime.evaluate', { expression: expr, returnByValue: true, awaitPromise: true });
  if (r.result?.exceptionDetails) return 'EXC: ' + JSON.stringify(r.result.exceptionDetails).slice(0, 200);
  return r.result?.result?.value;
};
await send('Page.enable'); await send('Runtime.enable');
await send('Emulation.setDeviceMetricsOverride', { width: 1600, height: 1000, deviceScaleFactor: 1, mobile: false });
await send('Page.navigate', { url });
await new Promise(r => setTimeout(r, 8000));

const out = {};
out.svgs = await ev(`(() => { const s = [...document.querySelectorAll('svg')]; return { count: s.length, zeroSize: s.filter(x => { const b = x.getBoundingClientRect(); return b.width < 10 || b.height < 10; }).length }; })()`);
// ctx toggle
out.ctxBefore = await ev(`[...document.querySelectorAll('.ctx-fig')].map(f => f.dataset.ctx + ':' + (f.hidden || getComputedStyle(f).display === 'none' ? 'off' : 'on')).join(' ')`);
await ev(`document.querySelector('.ctx-toggle button[data-ctx="long"]').click()`);
await new Promise(r => setTimeout(r, 300));
out.ctxAfter = await ev(`[...document.querySelectorAll('.ctx-fig')].map(f => f.dataset.ctx + ':' + (f.hidden || getComputedStyle(f).display === 'none' ? 'off' : 'on')).join(' ')`);
await ev(`document.querySelector('.ctx-toggle button[data-ctx="8K"]').click()`);
// ranking: filter chip
out.rkVisibleBefore = await ev(`[...document.querySelectorAll('.rk-row[data-fam]')].filter(r => !r.hidden).length`);
await ev(`document.querySelector('.rk-chip[data-key="fam"][data-val="fsdp"]')?.click() || document.querySelectorAll('.rk-chip[data-key="fam"]')[1].click()`);
await new Promise(r => setTimeout(r, 200));
out.rkVisibleFiltered = await ev(`[...document.querySelectorAll('.rk-row[data-fam]')].filter(r => !r.hidden).length`);
out.rkChipUsed = await ev(`document.querySelector('.rk-chip[data-key="fam"].on')?.textContent`);
await ev(`document.querySelector('.rk-chip[data-key="fam"][data-val="*"]').click()`);
// sort
out.sortFirstBefore = await ev(`document.querySelector('.rk-rows .rk-row:not(.rk-head)')?.textContent.trim().slice(0, 40)`);
await ev(`[...document.querySelectorAll('.rk-sort')].find(b => b.dataset.sort !== 'step')?.click()`);
await new Promise(r => setTimeout(r, 200));
out.sortFirstAfter = await ev(`document.querySelector('.rk-rows .rk-row:not(.rk-head)')?.textContent.trim().slice(0, 40)`);
await ev(`[...document.querySelectorAll('.rk-sort')].find(b => b.dataset.sort === 'step')?.click()`);
// pin / unpin
await ev(`document.querySelector('.rk-row[data-tip]').click()`);
await new Promise(r => setTimeout(r, 200));
out.pin = await ev(`(() => { const t = document.getElementById('rk-tip'); return { hidden: t.hidden, unpin: t.querySelector('.rk-unpin')?.textContent, hasZh: /[\u4e00-\u9fff]/.test(t.textContent) }; })()`);
await ev(`document.getElementById('rk-tip').querySelector('.rk-unpin').click()`);
out.unpinned = await ev(`document.getElementById('rk-tip').hidden`);
// pr explorer
out.prBefore = await ev(`(() => { const b = document.querySelector('.pr-explorer'); return [...b.querySelectorAll('.pr-panel')].filter(p => !p.hidden).map(p => p.dataset.pp + '/' + p.dataset.v).join(','); })()`);
await ev(`document.querySelector('.pr-explorer .pr-btn[data-pp="4"]').click()`);
await new Promise(r => setTimeout(r, 200));
out.prAfter = await ev(`(() => { const b = document.querySelector('.pr-explorer'); return [...b.querySelectorAll('.pr-panel')].filter(p => !p.hidden).map(p => p.dataset.pp + '/' + p.dataset.v).join(','); })()`);
// overlays drawn by JS
out.overlays = await ev(`({ tpfix: document.querySelectorAll('.tpfix-lines path, .tpfix-lines line').length, ppa: document.querySelectorAll('.ppa-lines path').length })`);
// replay buttons + SMIL
out.anim = await ev(`({ replay: document.querySelectorAll('.replay').length, animSvg: document.querySelectorAll('svg.anim').length, animate: document.querySelectorAll('animate, animateMotion').length })`);
// details
out.details = await ev(`[...document.querySelectorAll('details')].map(d => d.className + ':' + d.open).join(' ')`);
// tooltip attrs translated?
out.tipSample = await ev(`document.querySelector('.rk-row[data-tip]').dataset.tip.slice(0, 120)`);
out.titleSample = await ev(`document.querySelector('.pr-row[title]')?.title.slice(0, 120)`);
// back to top link text
out.toTop = await ev(`document.getElementById('to-top').textContent`);
out.errs = errs;
console.log(JSON.stringify(out, null, 1));
await fetch(`http://127.0.0.1:${port}/json/close/${page.id}`);
ws.close();