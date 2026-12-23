const $ = (id) => document.getElementById(id);
function el(tag, attrs = {}, ...kids) {
  const n = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "class") n.className = v; else if (k.startsWith("on")) n[k] = v; else n.setAttribute(k, v);
  }
  for (const c of kids.flat()) if (c != null) n.append(c.nodeType ? c : document.createTextNode(String(c)));
  return n;
}
async function getJSON(url) { const r = await fetch(url); if (!r.ok) throw new Error(`${url}: ${r.status}`); return r.json(); }
const pct = (v, d = 1) => (v == null ? "–" : (v * 100).toFixed(d) + "%");
const num = (v, d = 3) => (v == null ? "–" : Number(v).toFixed(d));
const secs = (s) => (s == null ? "–" : s < 90 ? s.toFixed(1) + " s" : (s / 60).toFixed(1) + " min");
const big = (n) => (n == null ? "–" : n >= 1e6 ? (n / 1e6).toFixed(2) + " M" : n >= 1e3 ? (n / 1e3).toFixed(1) + " k" : String(n));

function nav(active) {
  const pages = [["/", "Demo"], ["/model", "Architecture"], ["/features", "Voice features"], ["/results", "Experiments"]];
  document.body.prepend(el("nav", {}, el("span", { class: "brand" }, "SER Lab"),
    pages.map(([h, t]) => el("a", { href: h, class: h === active ? "on" : "" }, t))));
}
function hero(title, text) { return el("div", { class: "hero" }, el("h1", {}, title), el("p", {}, text)); }
function stat(value, label) { return el("div", { class: "stat" }, el("b", {}, value), el("span", {}, label)); }

const STOPS = [[68, 1, 84], [59, 82, 139], [33, 145, 140], [94, 201, 98], [253, 231, 37]];
function color(v) {
  const x = Math.min(0.9999, Math.max(0, v / 255)) * (STOPS.length - 1), i = Math.floor(x), f = x - i;
  return STOPS[i].map((c, k) => Math.round(c + (STOPS[i + 1][k] - c) * f));
}
function fit(canvas, h) {
  const r = devicePixelRatio || 1, w = canvas.clientWidth || 600;
  canvas.width = w * r; canvas.height = h * r; canvas.style.height = h + "px";
  const g = canvas.getContext("2d"); g.scale(r, r); return [g, w, h];
}
const ink = () => getComputedStyle(document.body).color;

function drawHeat(canvas, panel, seconds) {
  const [g, W, H] = fit(canvas, Math.min(360, Math.max(150, panel.dims * 6 + 40))), L = 78, B = 22;
  const img = g.createImageData(panel.frames, panel.dims), d = panel.data;
  for (let t = 0; t < panel.frames; t++) for (let k = 0; k < panel.dims; k++) {
    const [r, gg, b] = color(d[t * panel.dims + k]), o = ((panel.dims - 1 - k) * panel.frames + t) * 4;
    img.data.set([r, gg, b, 255], o);
  }
  const tmp = document.createElement("canvas"); tmp.width = panel.frames; tmp.height = panel.dims;
  tmp.getContext("2d").putImageData(img, 0, 0);
  g.imageSmoothingEnabled = false; g.drawImage(tmp, L, 0, W - L - 4, H - B);
  g.fillStyle = ink(); g.font = "11px system-ui"; g.textBaseline = "middle";
  const step = Math.max(1, Math.ceil(panel.dims / 10)), rh = (H - B) / panel.dims;
  for (let k = 0; k < panel.dims; k += step) g.fillText(panel.names[k] || k, 4, (panel.dims - 1 - k) * rh + rh / 2);
  g.textBaseline = "top";
  for (let i = 0; i <= 4; i++) g.fillText((seconds * i / 4).toFixed(1) + " s", L + (W - L - 4) * i / 4 - 8, H - B + 5);
}
function drawWave(canvas, lo, hi) {
  const [g, W, H] = fit(canvas, 90), n = lo.length;
  g.fillStyle = "#6d5efc"; const mid = H / 2;
  for (let i = 0; i < n; i++) { const x = i * W / n; g.fillRect(x, mid - hi[i] * mid, Math.max(1, W / n - 0.5), Math.max(1, (hi[i] - lo[i]) * mid)); }
}
function drawLines(canvas, series, opts = {}) {
  const [g, W, H] = fit(canvas, 240), L = 44, B = 26, T = 10, n = Math.max(...series.map((s) => s.values.length));
  const all = series.flatMap((s) => s.values), lo = Math.min(...all), hi = Math.max(...all), pad = (hi - lo) * 0.08 || 1;
  const X = (i) => L + (W - L - 10) * i / Math.max(1, n - 1), Y = (v) => T + (H - T - B) * (1 - (v - lo + pad) / (hi - lo + 2 * pad));
  g.strokeStyle = "#8884"; g.fillStyle = ink(); g.font = "11px system-ui";
  for (let i = 0; i <= 4; i++) { const v = lo + (hi - lo) * i / 4, y = Y(v); g.beginPath(); g.moveTo(L, y); g.lineTo(W - 10, y); g.stroke(); g.fillText(v.toFixed(2), 4, y + 4); }
  g.fillText("epoch", W / 2 - 14, H - 6);
  for (const s of series) { g.strokeStyle = s.color; g.lineWidth = 2.2; g.beginPath(); s.values.forEach((v, i) => (i ? g.lineTo(X(i), Y(v)) : g.moveTo(X(i), Y(v)))); g.stroke(); }
  if (opts.mark != null) { g.strokeStyle = "#10b981"; g.setLineDash([5, 4]); g.beginPath(); g.moveTo(X(opts.mark), T); g.lineTo(X(opts.mark), H - B); g.stroke(); g.setLineDash([]); g.fillStyle = "#10b981"; g.fillText("best epoch " + (opts.mark + 1), X(opts.mark) + 5, T + 12); }
}
