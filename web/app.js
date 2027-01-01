"use strict";
const $ = (id) => document.getElementById(id);
let socket, running = false, history = [], replay = null, lastLive = null;

// ---------- drawing helpers ----------
const viridis = [[68,1,84], [59,82,139], [33,145,140], [94,201,98], [253,231,37]];
function ramp(stops, t) {
  const x = Math.min(Math.max(t, 0), 1) * (stops.length - 1);
  const i = Math.min(Math.floor(x), stops.length - 2);
  return stops[i].map((c, k) => c + (stops[i + 1][k] - c) * (x - i));
}
const gray = (v) => [v * 255, v * 255, v * 255];
const diverging = (limit) => (v) => ramp([[33,102,172], [247,247,247], [178,24,43]], 0.5 + v / (2 * limit));

function heat(canvas, grid, color) {
  canvas.width = grid[0].length;
  canvas.height = grid.length;
  const ctx = canvas.getContext("2d");
  const img = ctx.createImageData(canvas.width, canvas.height);
  grid.flat().forEach((v, i) => img.data.set([...color(v ?? 0), 255], 4 * i));
  ctx.putImageData(img, 0, 0);
}

function tiles(box, grids, colorFor) {
  while (box.children.length < grids.length) box.appendChild(document.createElement("canvas"));
  grids.forEach((g, i) => heat(box.children[i], g, colorFor(g)));
}
const maxAbs = (g) => Math.max(1e-9, ...g.flat().map((v) => Math.abs(v ?? 0)));
const mapColor = (g) => { const m = maxAbs(g); return (v) => ramp(viridis, v / m); };

function bars(box, rows, max) {
  box.innerHTML = "";
  for (const [name, value, text] of rows) {
    const row = document.createElement("div");
    row.className = "bar";
    const label = document.createElement("span"), fill = document.createElement("i"),
          num = document.createElement("span"), track = document.createElement("span");
    label.textContent = name;
    fill.style.width = `${100 * Math.min(1, (value ?? 0) / (max || 1))}%`;
    num.textContent = text;
    track.appendChild(fill);
    row.append(label, track, num);
    box.appendChild(row);
  }
}
const probRows = (probs) => probs.map((p, i) => [String(i), p, p === null ? "-" : `${(100 * p).toFixed(1)}%`]);

function chart(canvas, points, log) {
  const ctx = canvas.getContext("2d"), w = canvas.width, h = canvas.height;
  const ink = getComputedStyle(document.body).getPropertyValue("--accent");
  const muted = getComputedStyle(document.body).getPropertyValue("--muted");
  ctx.clearRect(0, 0, w, h);
  const good = points.filter((p) => p[1] !== null && (!log || p[1] > 0));
  if (!good.length) return;
  const f = (v) => (log ? Math.log10(v) : v);
  const ys = good.map((p) => f(p[1]));
  const lo = Math.min(...ys), hi = Math.max(...ys, lo + 1e-6);
  const x0 = good[0][0], x1 = Math.max(good[good.length - 1][0], x0 + 1);
  const px = (x) => 46 + ((x - x0) / (x1 - x0)) * (w - 56);
  const py = (y) => h - 20 - ((y - lo) / (hi - lo)) * (h - 32);
  ctx.strokeStyle = ink;
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  good.forEach((p, i) => ctx[i ? "lineTo" : "moveTo"](px(p[0]), py(f(p[1]))));
  ctx.stroke();
  ctx.fillStyle = muted;
  ctx.font = "11px system-ui";
  const show = (v) => (log ? (10 ** v).toPrecision(2) : v.toFixed(3));
  ctx.fillText(show(hi), 4, 14);
  ctx.fillText(show(lo), 4, h - 20);
  ctx.fillText(`step ${x0}`, 46, h - 4);
  ctx.fillText(`step ${x1}`, w - 60, h - 4);
}

// ---------- training tab ----------
const fixed = (v, d) => (v === null || v === undefined ? "-" : v.toFixed(d));
const pct = (v) => (v === null || v === undefined ? "-" : `${(100 * v).toFixed(1)}%`);

function render(s, points) {
  if (!s) return;
  $("sStep").textContent = s.step;
  $("sEpoch").textContent = s.epoch;
  $("sLoss").textContent = s.step && s.loss === null ? "diverged" : fixed(s.loss, 3);
  $("sTrain").textContent = pct(s.train_acc);
  $("sVal").textContent = pct(s.val_acc);
  chart($("lossChart"), points.map((p) => [p[0], p[1]]), true);
  chart($("accChart"), points.map((p) => [p[0], p[2]]), false);
  const limit = Math.max(...s.filters.map(maxAbs));
  tiles($("filters"), s.filters, () => diverging(limit));
  tiles($("maps1"), s.maps[0], mapColor);
  tiles($("maps2"), s.maps[1], mapColor);
  heat($("probeImg"), s.image, gray);
  bars($("probs"), probRows(s.probs), 1);
  const gmax = Math.max(...s.grads.map((g) => g.size ?? 0));
  bars($("grads"), s.grads.map((g) => [g.layer, g.size, g.size === null ? "-" : g.size.toExponential(1)]), gmax);
  bars($("dead"), s.dead.map((d) => [d.layer, d.share, pct(d.share)]), 1);
}

const send = (msg) => { if (socket.readyState === 1) socket.send(JSON.stringify(msg)); };

function setStatus(st) {
  running = st.running;
  $("start").textContent = running ? "Pause" : "Start";
  if (document.activeElement !== $("lr")) $("lr").value = Math.log10(st.lr);
  $("lrOut").textContent = " " + st.lr.toPrecision(2);
  $("status").textContent = st.error ? `Training stopped: ${st.error}`
    : running ? "Training..." : "Paused. Press Start (the first start loads MNIST).";
}

function connect() {
  socket = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws`);
  socket.onmessage = (event) => {
    const m = JSON.parse(event.data);
    if (m.type === "hello") { history = m.history; lastLive = m.snapshot; setStatus(m.status); }
    if (m.type === "status") setStatus(m.status);
    if (m.type === "snapshot") {
      lastLive = m.snapshot;
      if (lastLive.step === 0) history = [];
      else if (!history.length || lastLive.step > history[history.length - 1][0])
        history.push([lastLive.step, lastLive.loss, lastLive.val_acc]);
    }
    if (!replay) render(lastLive, history);
  };
  socket.onclose = () => { $("status").textContent = "Server disconnected. Retrying..."; setTimeout(connect, 1500); };
}

$("start").onclick = () => send({ type: running ? "pause" : "start" });
$("step").onclick = () => send({ type: "step" });
$("reset").onclick = () => { history = []; send({ type: "reset" }); };
$("lr").oninput = (e) => send({ type: "lr", value: 10 ** Number(e.target.value) });
$("probe").onchange = (e) => send({ type: "probe", value: Number(e.target.value) });

// ---------- replay ----------
async function listRuns() {
  const names = await (await fetch("/api/runs")).json();
  const current = $("run").value;
  $("run").length = 1;
  names.forEach((n) => $("run").add(new Option(n, n)));
  $("run").value = current;
}
function showFrame() {
  const i = Number($("frame").value);
  render(replay[i], replay.slice(0, i + 1).map((s) => [s.step, s.loss, s.val_acc]));
}
$("run").onfocus = listRuns;
$("run").onchange = async (e) => {
  replay = null;
  $("frame").hidden = true;
  if (!e.target.value) { render(lastLive, history); return; }
  send({ type: "pause" });
  const frames = await (await fetch(`/api/runs/${encodeURIComponent(e.target.value)}`)).json();
  if (!frames.length) return;
  replay = frames;
  $("frame").max = frames.length - 1;
  $("frame").value = 0;
  $("frame").hidden = false;
  showFrame();
};
$("frame").oninput = showFrame;

// ---------- drawing tab ----------
const pad = $("pad"), ink = pad.getContext("2d", { willReadFrequently: true });
let drawing = false, request = 0;
function clearPad() {
  ink.fillStyle = "#000";
  ink.fillRect(0, 0, pad.width, pad.height);
  $("guess").textContent = "";
  $("drawProbs").innerHTML = "";
  $("drawMaps").innerHTML = "";
  $("seen").getContext("2d").clearRect(0, 0, $("seen").width, $("seen").height);
  request++;
}
function point(e) {
  const r = pad.getBoundingClientRect();
  return [(e.clientX - r.left) * pad.width / r.width, (e.clientY - r.top) * pad.height / r.height];
}
pad.onpointerdown = (e) => {
  drawing = true;
  pad.setPointerCapture(e.pointerId);
  Object.assign(ink, { strokeStyle: "#fff", lineWidth: 22, lineCap: "round", lineJoin: "round" });
  ink.beginPath();
  const [x, y] = point(e);
  ink.moveTo(x, y);
  ink.lineTo(x + 0.1, y);
  ink.stroke();
};
pad.onpointermove = (e) => { if (drawing) { ink.lineTo(...point(e)); ink.stroke(); } };
pad.onpointerup = pad.onpointercancel = () => { drawing = false; predict(); };

async function predict() {
  const id = ++request;
  const data = ink.getImageData(0, 0, pad.width, pad.height).data;
  const pixels = [];
  for (let i = 0; i < data.length; i += 4) pixels.push(data[i] / 255);
  const res = await fetch("/api/predict", {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ size: pad.width, pixels, source: $("source").value }),
  });
  const out = await res.json();
  if (id !== request) return;            // a newer drawing is on its way
  if (!res.ok) { $("guess").textContent = out.detail; return; }
  if (out.empty) return;
  const best = out.probs.indexOf(Math.max(...out.probs));
  $("guess").textContent = `: ${best}`;
  bars($("drawProbs"), probRows(out.probs), 1);
  heat($("seen"), out.image, gray);
  tiles($("drawMaps"), out.maps[0], mapColor);
}
$("clear").onclick = clearPad;
$("source").onchange = predict;

document.querySelectorAll("nav button").forEach((b) => {
  b.onclick = () => {
    document.querySelectorAll("nav button").forEach((o) => o.classList.toggle("active", o === b));
    for (const id of ["train", "draw", "learn", "explain"]) $(id).hidden = id !== b.dataset.tab;
  };
});

clearPad();
connect();
