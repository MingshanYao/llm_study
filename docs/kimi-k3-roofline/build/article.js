// back-to-contents button: shown once the contents have scrolled out of view
{
  const toc = document.getElementById("toc"), btn = document.getElementById("to-top");
  if (toc && btn) new IntersectionObserver(es => { btn.hidden = es[0].isIntersecting || es[0].boundingClientRect.top > 0; })
    .observe(toc);
}
// ZeRO stepper: change the pieces at the old scale, then zoom the axis to the new total
for (const box of document.querySelectorAll(".zstep")) {
  const D = JSON.parse(box.dataset.steps), bar = box.querySelector(".zs-bar"), axis = box.querySelector(".zs-axis");
  const gpuLine = box.querySelector(".zs-gpu"), gpus = box.querySelector(".zs-gpus");
  const segs = D.colors.map(c => { const d = document.createElement("div"); d.className = "zs-seg";
    d.style.background = c; bar.append(d); return d; });
  const fmt = gb => gb >= 1000 ? (gb / 1000).toFixed(gb >= 10000 ? 1 : 2) + " TB" : gb.toFixed(gb >= 100 ? 0 : 1) + " GB";
  const tick = v => v === 0 ? "0" : v >= 1000 ? +(v / 1000).toFixed(1) + " TB" : +v.toFixed(0) + " GB";
  let scale = 0, cur = 0, n = 512, timer = null;
  const partsOf = (i, n) => {  // at ZeRO-3, n GPUs share the persistent state (n = 0: infinitely many)
    const p = D.steps[i].parts.slice();
    if (i === 3) for (const k of [0, 1, 2]) p[k] = n ? p[k] * 512 / n : 0;
    return p;
  };
  const niceMax = t => { const m = Math.max(t, D.gpu) * 1.08, e = Math.pow(10, Math.floor(Math.log10(m)));
    return Math.ceil(m / e * 2) / 2 * e; };
  const drawAxis = () => {
    const e = Math.pow(10, Math.floor(Math.log10(scale))), step = scale / e > 5 ? e : e / 2;
    axis.innerHTML = "";
    for (let v = 0; v <= scale + 1e-9; v += step) {
      const s = document.createElement("span"); s.style.left = (100 * v / scale) + "%"; s.textContent = tick(v);
      axis.append(s);
    }
  };
  const paint = p => {
    p.forEach((v, k) => { segs[k].style.width = (100 * v / scale) + "%"; segs[k].title = D.names[k] + ": " + fmt(v);
      segs[k].classList.toggle("zero", v < 1e-6); });
    gpuLine.style.left = (100 * D.gpu / scale) + "%";
    box.querySelectorAll(".zs-val").forEach(b => b.textContent = " " + fmt(p[+b.dataset.k]));
    const t = p.reduce((a, b) => a + b, 0);
    box.querySelector(".zs-total").textContent = fmt(t) + " per GPU";
    return t;
  };
  const show = (i, nn) => {
    clearTimeout(timer); cur = i; n = nn;
    const p = partsOf(i, n), t = p.reduce((a, b) => a + b, 0);
    box.querySelector(".zs-caption").textContent = i === 3 && n !== 512
      ? (n ? n.toLocaleString() + " GPUs: " : "Infinitely many GPUs: ") + "the persistent state keeps shrinking, but the working set stays, above one GPU."
      : D.steps[i].caption;
    gpus.hidden = i !== 3;
    if (!scale) { scale = niceMax(t); drawAxis(); paint(p); return; }
    paint(p);                                   // phase 1: the pieces change at the old scale
    const target = i === 3 ? niceMax(partsOf(3, 512).reduce((a, b) => a + b, 0)) : niceMax(t);
    if (Math.abs(target - scale) / scale > 0.01)
      timer = setTimeout(() => { scale = target; drawAxis(); paint(p); }, 750);  // phase 2: zoom
  };
  for (const b of box.querySelectorAll(".zs-step")) b.addEventListener("click", () => {
    for (const x of box.querySelectorAll(".zs-step")) x.classList.toggle("on", x === b);
    for (const x of box.querySelectorAll(".zs-n")) x.classList.toggle("on", x.dataset.n === "512");
    show(+b.dataset.i, 512);
  });
  for (const b of box.querySelectorAll(".zs-n")) b.addEventListener("click", () => {
    for (const x of box.querySelectorAll(".zs-n")) x.classList.toggle("on", x === b);
    show(3, +b.dataset.n);
  });
  show(0, 512);
}
// PP rank explorers: one panel per PP degree (and schedule, when the figure has one)
for (const box of document.querySelectorAll(".pr-explorer")) {
  const sel = {};
  for (const b of box.querySelectorAll(".pr-btn.on")) for (const k in b.dataset) sel[k] = b.dataset[k];
  const update = () => {
    let any = false;
    for (const p of box.querySelectorAll(".pr-panel")) {
      p.hidden = !Object.keys(sel).every(k => p.dataset[k] === undefined || p.dataset[k] === sel[k]);
      any = any || !p.hidden;
    }
    for (const b of box.querySelectorAll(".pr-btn")) {
      const k = Object.keys(b.dataset)[0], trial = {...sel, [k]: b.dataset[k]};
      b.disabled = ![...box.querySelectorAll(".pr-panel")].some(p =>
        Object.keys(trial).every(kk => p.dataset[kk] === undefined || p.dataset[kk] === trial[kk]));
    }
  };
  for (const b of box.querySelectorAll(".pr-btn")) b.addEventListener("click", () => {
    const k = Object.keys(b.dataset)[0];
    sel[k] = b.dataset[k];
    for (const x of box.querySelectorAll(".pr-btn")) if (Object.keys(x.dataset)[0] === k) x.classList.toggle("on", x === b);
    update();
  });
  update();
}
// collapsed appendix: open it when a link (or the page URL) points inside it
const openFor = id => {
  const el = id && document.getElementById(id);
  const d = el && el.closest("details.appendix");
  if (d && !d.open) d.open = true;
  if (el) el.scrollIntoView();
};
for (const a of document.querySelectorAll('a[href^="#"]'))
  a.addEventListener("click", () => openFor(a.getAttribute("href").slice(1)));
window.addEventListener("hashchange", () => openFor(location.hash.slice(1)));
if (location.hash) openFor(location.hash.slice(1));
// animations: play a fixed number of times once scrolled into view; Replay restarts
for (const svg of document.querySelectorAll("svg.anim")) {
  svg.pauseAnimations();
  svg.setCurrentTime(0);
  const play = () => { svg.setCurrentTime(0); svg.unpauseAnimations(); };
  new IntersectionObserver((entries, obs) => {
    if (entries.some(e => e.isIntersecting)) { play(); obs.disconnect(); }
  }, {threshold: 0.5}).observe(svg);
  svg.parentElement.querySelector(".replay")?.addEventListener("click", play);
}
// context toggle: show each context-dependent chart at the selected context
for (const btn of document.querySelectorAll(".ctx-toggle button"))
  btn.addEventListener("click", () => {
    for (const b of document.querySelectorAll(".ctx-toggle button")) b.classList.toggle("on", b === btn);
    for (const f of document.querySelectorAll(".ctx-fig")) f.hidden = f.dataset.ctx !== btn.dataset.ctx;
  });
// fit tree: the step is the last marker above the middle of the screen; rows of
// later steps stay hidden, the current step's rows are highlighted
const treeBox = document.querySelector(".fit-tree");
if (treeBox) {
  const order = ["dp", "zero1", "zero2", "zero3", "ep", "tp", "pp", "acts"];
  // steps and ends in document order; the tree shows while the last one passed is a step
  const marks = [...document.querySelectorAll(".tree-step, .tree-end")];
  const markers = marks.filter(m => m.classList.contains("tree-step"));
  const update = () => {
    const mid = window.innerHeight * 0.5;
    const passedAll = marks.filter(m => m.getBoundingClientRect().top < mid);
    const last = passedAll[passedAll.length - 1];
    treeBox.classList.toggle("on", !!last && last.classList.contains("tree-step"));
    const passed = markers.filter(m => m.getBoundingClientRect().top < mid);
    if (!passed.length) return;
    const cur = order.indexOf(passed[passed.length - 1].dataset.step);
    for (const row of treeBox.querySelectorAll(".ft-row")) {
      const k = order.indexOf(row.dataset.step);
      row.classList.toggle("ft-future", k > cur);
      row.classList.toggle("ft-new", k === cur);
      row.classList.toggle("ft-past", k < cur);
    }
  };
  let queued = false;
  window.addEventListener("scroll", () => {
    if (!queued) { queued = true; requestAnimationFrame(() => { queued = false; update(); }); }
  });
  update();
}
// EP + TP table: a bracket from each boxed part down to its group's sum
const drawBrackets = () => {
  for (const wrap of document.querySelectorAll(".tpfix-wrap")) {
    const svg = wrap.querySelector(".tpfix-lines"), base = wrap.getBoundingClientRect();
    if (!base.width) continue;  // hidden (other context)
    let paths = "";
    for (const sum of wrap.querySelectorAll(".tpfix-sum")) {
      const s = sum.getBoundingClientRect(), y = s.top - base.top - 7, sx = s.left + s.width / 2 - base.left;
      const xs = [sx];
      for (const box of wrap.querySelectorAll(`.tpfix[data-g="${sum.dataset.g}"]`)) {
        const b = box.getBoundingClientRect(), x = b.left + b.width / 2 - base.left;
        xs.push(x);
        paths += `M${x} ${b.bottom - base.top + 1} V${y} `;
      }
      paths += `M${Math.min(...xs)} ${y} H${Math.max(...xs)} M${sx} ${y} V${s.top - base.top} `;
    }
    svg.innerHTML = `<path d="${paths}" fill="none" stroke="#c98500" stroke-width="1.5"/>`;
  }
};
drawBrackets();
window.addEventListener("resize", drawBrackets);
// PP weight table: an elbow arrow down each column's left margin, from the
// "from" box to the "to" box, labeled at its head
const drawArrows = () => {
  for (const wrap of document.querySelectorAll(".ppa-wrap")) {
    const svg = wrap.querySelector(".ppa-lines"), base = wrap.getBoundingClientRect();
    if (!base.width) continue;
    let out = '<defs><marker id="ppa-head" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto">'
            + '<path d="M0 0 L8 4 L0 8 z" fill="#2a78d6"/></marker></defs>';
    for (const from of wrap.querySelectorAll('.ppa[data-role="from"]')) {
      const to = wrap.querySelector(`.ppa[data-role="to"][data-g="${from.dataset.g}"]`);
      if (!to) continue;
      const a = from.getBoundingClientRect(), b = to.getBoundingClientRect();
      const x = from.closest("td").getBoundingClientRect().left - base.left + 5;  // the column's left edge
      const y0 = a.top + a.height / 2 - base.top, y1 = b.top + b.height / 2 - base.top;
      out += `<path d="M${a.left - base.left - 2} ${y0} H${x} V${y1} H${b.left - base.left - 3}" fill="none" `
           + 'stroke="#2a78d6" stroke-width="1.5" marker-end="url(#ppa-head)"/>';
      out += `<text x="${x - 4}" y="${(y0 + y1) / 2 + 4}" text-anchor="end" font-size="11" font-weight="600" `
           + `fill="#2a78d6" stroke="#f9f9f7" stroke-width="3" paint-order="stroke">${to.dataset.label}</text>`;
    }
    svg.innerHTML = out;
  }
};
drawArrows();
window.addEventListener("resize", drawArrows);
for (const btn of document.querySelectorAll(".ctx-toggle button")) btn.addEventListener("click", drawBrackets);
// ranking chart: hover tooltip and filters (FSDP rows follow the family filter only)
const tip = document.createElement("div");
tip.id = "rk-tip"; tip.hidden = true; document.body.append(tip);
// click a row to pin its breakdown (it stays, scrolls with the page, ignores hover); Unpin, Esc,
// or clicking the row again releases it
let pinned = null;
const place = (row, e) => {
  const r = row.getBoundingClientRect(), x = e && e.clientX ? e.clientX : r.left + r.width / 2;
  const left = Math.min(x + 16, window.innerWidth - tip.offsetWidth - 8);
  const top = r.bottom + 6 + tip.offsetHeight > window.innerHeight ? r.top - tip.offsetHeight - 6 : r.bottom + 6;
  const dx = pinned ? window.scrollX : 0, dy = pinned ? window.scrollY : 0;  // pinned: page coordinates
  tip.style.left = (left + dx) + "px"; tip.style.top = (top + dy) + "px";
};
const unpin = () => {
  if (!pinned) return;
  pinned.classList.remove("rk-pinned"); pinned = null;
  tip.classList.remove("pinned"); tip.hidden = true;
};
const pin = (row, e) => {
  if (pinned) pinned.classList.remove("rk-pinned");
  pinned = row; row.classList.add("rk-pinned");
  tip.innerHTML = '<button class="rk-unpin" type="button">&#10005; Unpin</button>' + row.dataset.tip;
  tip.classList.add("pinned"); tip.hidden = false;
  tip.querySelector(".rk-unpin").addEventListener("click", unpin);
  place(row, e);
};
document.addEventListener("keydown", e => { if (e.key === "Escape") unpin(); });
for (const row of document.querySelectorAll(".rk-row[data-tip]")) {
  const show = e => {
    if (pinned) return;
    tip.innerHTML = row.dataset.tip; tip.hidden = false;
    place(row, e);
  };
  const hide = () => { if (!pinned) tip.hidden = true; };
  row.addEventListener("mousemove", show); row.addEventListener("focus", () => show());
  row.addEventListener("mouseleave", hide); row.addEventListener("blur", hide);
  row.addEventListener("click", e => pinned === row ? unpin() : pin(row, e));
  row.addEventListener("keydown", e => {
    if (e.key === "Enter" || e.key === " ") { e.preventDefault(); pinned === row ? unpin() : pin(row); }
  });
}
// sort ascending, the biggest last; both contexts' charts follow the same choice
for (const btn of document.querySelectorAll(".rk-sort"))
  btn.addEventListener("click", () => {
    const key = btn.dataset.sort;
    for (const b of document.querySelectorAll(".rk-sort")) b.classList.toggle("on", b.dataset.sort === key);
    for (const box of document.querySelectorAll(".rk-rows")) {
      const rows = [...box.children];
      rows.sort((a, b) => (parseFloat(a.dataset[key]) - parseFloat(b.dataset[key]))
                          || parseFloat(a.dataset.step) - parseFloat(b.dataset.step));
      for (const r of rows) box.append(r);
    }
  });
const rkOn = (key, val) => document.querySelector(`.rk-chip[data-key="${key}"][data-val="${val}"]`).classList.contains("on");
const rkApply = () => {
  for (const row of document.querySelectorAll(".rk-row[data-fam]"))
    row.hidden = !rkOn("fam", row.dataset.fam) ||
      (row.dataset.v !== "0" && !rkOn("v", row.dataset.v));
};
const rkSet = (key, val, on) => {
  for (const c of document.querySelectorAll(`.rk-chip[data-key="${key}"][data-val="${val}"]`)) {
    c.classList.toggle("on", on); c.setAttribute("aria-pressed", on);
  }
};
const famVals = [...new Set([...document.querySelectorAll('.rk-chip[data-key="fam"]')]
  .map(c => c.dataset.val).filter(v => v !== "*"))];
for (const chip of document.querySelectorAll(".rk-chip"))
  chip.addEventListener("click", () => {
    const key = chip.dataset.key, val = chip.dataset.val;
    if (key === "fam") {
      // Family selects: a click shows only that family; clicking it again, or All, shows every family
      const solo = val !== "*" && !(rkOn("fam", val) && famVals.filter(v => rkOn("fam", v)).length === 1);
      for (const v of famVals) rkSet("fam", v, !solo || v === val);
      rkSet("fam", "*", !solo);
    } else {
      rkSet(key, val, !chip.classList.contains("on"));  // Schedule toggles
    }
    rkApply();
  });
