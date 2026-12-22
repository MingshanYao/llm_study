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
    if (m.math.trim() === '$') {
      out.push({inDOM: document.contains(m.typesetRoot),
        parent: m.typesetRoot.parentElement ? m.typesetRoot.parentElement.tagName + '.' + m.typesetRoot.parentElement.className : null,
        startNode: m.start && m.start.node ? m.start.node.nodeName : null,
        startText: m.start && m.start.node ? String(m.start.node.textContent).slice(0, 120) : null,
        display: m.display});
    }
  }
  return out; })()`, returnByValue: true, awaitPromise: true });
console.log(JSON.stringify(r.result.result.value, null, 1));
ws.close(); await fetch(`http://127.0.0.1:${port}/json/close/${page.id}`);
