const port = 9222;
const page = await (await fetch(`http://127.0.0.1:${port}/json/new?about:blank`, { method: 'PUT' })).json();
const ws = new WebSocket(page.webSocketDebuggerUrl);
await new Promise(r => ws.onopen = r);
let id = 0; const pend = new Map();
ws.onmessage = e => { const m = JSON.parse(e.data); if (m.id && pend.has(m.id)) { pend.get(m.id)(m); pend.delete(m.id); } };
const send = (method, params = {}) => new Promise(res => { const i = ++id; pend.set(i, res); ws.send(JSON.stringify({ id: i, method, params })); });
await send('Page.enable');
await send('Page.navigate', { url: 'https://jax-ml.github.io/scaling-book/gpus/' });
await new Promise(r => setTimeout(r, 15000));
const r = await send('Runtime.evaluate', { expression: `(async () => { await MathJax.startup.promise;
  const out = [];
  for (const m of MathJax.startup.document.math) {
    if (m.math.trim() === '$' || m.math.includes('Z - 1')) {
      const el = m.typesetRoot; let p = el; for (let i=0;i<4 && p.parentElement;i++) p = p.parentElement;
      out.push({t: m.math, d: m.display, ctx: p.outerHTML.slice(0, 600)});
    }
  }
  return out; })()`, returnByValue: true, awaitPromise: true });
console.log(JSON.stringify(r.result.result.value, null, 1));
ws.close(); await fetch(`http://127.0.0.1:${port}/json/close/${page.id}`);
