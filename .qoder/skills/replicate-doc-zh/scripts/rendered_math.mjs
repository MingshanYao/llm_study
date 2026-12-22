// Extract rendered MathJax TeX list (ground truth) from a page via CDP.
// Usage: node fidelity_probe.mjs <url-or-file> [--port 9222]
import path from 'path';
const argv = process.argv.slice(2);
const target = argv[0];
const port = (argv.indexOf('--port') >= 0 ? argv[argv.indexOf('--port') + 1] : '9222');
const url = target.startsWith('http') ? target : 'file://' + path.resolve(target);
const page = await (await fetch(`http://127.0.0.1:${port}/json/new?about:blank`, { method: 'PUT' })).json();
const ws = new WebSocket(page.webSocketDebuggerUrl);
await new Promise(r => ws.onopen = r);
let id = 0; const pend = new Map();
ws.onmessage = e => { const m = JSON.parse(e.data); if (m.id && pend.has(m.id)) { pend.get(m.id)(m); pend.delete(m.id); } };
const send = (method, params = {}) => new Promise(res => { const i = ++id; pend.set(i, res); ws.send(JSON.stringify({ id: i, method, params })); });
await send('Page.enable');
await send('Page.navigate', { url });
await new Promise(r => setTimeout(r, 15000));
const r = await send('Runtime.evaluate', { expression: `(async () => { if (window.MathJax && MathJax.startup) await MathJax.startup.promise; return Array.from(MathJax.startup.document.math).map(m => ({ t: m.math.replace(/\\s+/g, ' ').trim(), d: m.display })); })()`, returnByValue: true, awaitPromise: true });
console.log(JSON.stringify(r.result.result.value));
ws.close(); await fetch(`http://127.0.0.1:${port}/json/close/${page.id}`);
