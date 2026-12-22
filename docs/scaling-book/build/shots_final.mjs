const port = 9222;
async function shot(file, expr, out, width = 1280, height = 900) {
  const page = await (await fetch(`http://127.0.0.1:${port}/json/new?about:blank`, { method: 'PUT' })).json();
  const ws = new WebSocket(page.webSocketDebuggerUrl);
  await new Promise(r => ws.onopen = r);
  let id = 0; const pend = new Map();
  ws.onmessage = e => { const m = JSON.parse(e.data); if (m.id && pend.has(m.id)) { pend.get(m.id)(m); pend.delete(m.id); } };
  const send = (method, params = {}) => new Promise(res => { const i = ++id; pend.set(i, res); ws.send(JSON.stringify({ id: i, method, params })); });
  await send('Page.enable');
  await send('Emulation.setDeviceMetricsOverride', { width, height, deviceScaleFactor: 2, mobile: false });
  await send('Page.navigate', { url: 'file://' + file });
  await new Promise(r => setTimeout(r, 9000));
  await send('Runtime.evaluate', { expression: expr });
  await new Promise(r => setTimeout(r, 700));
  const r = await send('Page.captureScreenshot', { format: 'png' });
  require('fs').writeFileSync(out, Buffer.from(r.result.data, 'base64'));
  console.log('saved', out);
  ws.close(); await fetch(`http://127.0.0.1:${port}/json/close/${page.id}`);
}
import fs from 'fs';
const B = '/Users/mingshan.yao/llm_study/docs/scaling-book/';
await shot(B + 'transformers-zh.html',
  `(() => { const el = Array.from(document.querySelectorAll('p')).find(p => p.textContent.includes('先从以下形状的向量')); el.scrollIntoView({block:'start'}); window.scrollBy(0,-90); })()`,
  B + 'build/shots/final-transformers-prose.png');
await shot(B + 'gpus-zh.html',
  `(() => { const el = Array.from(document.querySelectorAll('li')).find(p => p.textContent.includes('真实成本其实是')); el.scrollIntoView({block:'center'}); })()`,
  B + 'build/shots/final-gpus-footnote.png');
