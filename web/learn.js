"use strict";
// "How it works". Uses the helpers from ui.js.
(() => {
  let data = null, pos = 0, timer = null, loading = 0;

  const fmt = (v) => {
    if (v === 0) return "0";
    const a = Math.abs(v);
    return a >= 1000 || a < 0.01 ? v.toExponential(1) : v.toFixed(2);
  };
  const colour = (v, limit) => `rgb(${diverging(limit)(v).map(Math.round).join(",")})`;
  const limitOf = (grid) => Math.max(1e-12, ...grid.flat().map(Math.abs));
  const zeros = (h, w) => Array.from({ length: h }, () => Array(w).fill(0));

  function table(box, grid, { limit, mark } = {}) {
    const t = document.createElement("table");
    t.className = "num";
    const lim = limit || limitOf(grid);
    grid.forEach((row, i) => {
      const tr = t.insertRow();
      row.forEach((v, j) => {
        const td = tr.insertCell();
        td.textContent = fmt(v);
        td.style.background = colour(v, lim);
        if (mark && mark(i, j)) td.className = "mark";
      });
    });
    box.replaceChildren(t);
  }

  // Draw a grid on a 336x336 canvas. Returns the cell size.
  function picture(canvas, grid, limit, box, shown = () => true) {
    const ctx = canvas.getContext("2d"), n = grid.length, cell = canvas.width / n;
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    grid.forEach((row, i) => row.forEach((v, j) => {
      ctx.fillStyle = shown(i, j) ? colour(v, limit) : "#4a4464";
      ctx.fillRect(j * cell, i * cell, cell - 0.5, cell - 0.5);
    }));
    ctx.strokeStyle = "#5fe3c0";
    ctx.lineWidth = 3;
    ctx.strokeRect(box[1] * cell, box[0] * cell, box[2] * cell, box[2] * cell);
    return cell;
  }

  function padded(grid, p) {
    const n = grid.length + 2 * p, out = zeros(n, n);
    grid.forEach((row, i) => row.forEach((v, j) => { out[i + p][j + p] = v; }));
    return out;
  }
  const patchAt = (grid, i, j, k) => grid.slice(i, i + k).map((r) => r.slice(j, j + k));

  function draw() {
    if (!data) return;
    const { w, b, y, dy, stride: s, padding: p } = data;
    const k = w.length, out = y.length, x = padded(data.x, p), n = x.length;
    const i = Math.floor(pos / out), j = pos % out, top = i * s, left = j * s;
    const patch = patchAt(x, top, left, k);
    const back = $("lMode").value === "backward";
    const done = (r, c) => r * out + c <= pos;
    $("lPos").textContent = `Position ${pos + 1} of ${out * out} (row ${i + 1}, column ${j + 1})`;
    $("lSize").textContent = `Result size: (28 + 2x${p} - ${k}) / ${s}, rounded down, + 1 = ${out}`;
    $("lDwBox").hidden = !back;

    if (!back) {
      const products = patch.map((row, r) => row.map((v, c) => v * w[r][c]));
      const total = products.flat().reduce((a, v) => a + v, 0);
      $("lLeftTitle").textContent = "The image: the box is what the filter reads";
      $("lRightTitle").textContent = "The result so far (gray: not yet)";
      picture($("lLeft"), x, 1, [top, left, k]);
      picture($("lRight"), y, limitOf(y), [i, j, 1], done);
      table($("lA"), patch, { limit: 1 });
      $("lOp1").textContent = "x";
      table($("lB"), w);
      table($("lC"), products);
      $("lCapA").textContent = "pixels in the box";
      $("lCapC").textContent = "multiplied pairs";
      $("lText").textContent =
        `Add the 25 answers (${fmt(total)}), then add a constant called the bias (${fmt(b)}). ` +
        `The result, ${fmt(total + b)}, becomes one square on the right.`;
      $("lExplain").textContent =
        "A big result means the pixels match the filter's pattern. The same filter is reused at every position.";
      return;
    }

    // Backward: add up the contributions of all positions visited so far.
    const dx = zeros(n, n), dw = zeros(k, k);
    for (let q = 0; q <= pos; q++) {
      const oi = Math.floor(q / out), oj = q % out, g = dy[oi][oj];
      for (let r = 0; r < k; r++) for (let c = 0; c < k; c++) {
        dx[oi * s + r][oj * s + c] += g * w[r][c];
        dw[r][c] += g * x[oi * s + r][oj * s + c];
      }
    }
    const g = dy[i][j], sent = w.map((row) => row.map((v) => v * g));
    $("lLeftTitle").textContent = "Correction reaching each pixel, so far";
    $("lRightTitle").textContent = "Correction asked of each result square";
    picture($("lLeft"), dx, limitOf(data.dx), [top, left, k]);
    picture($("lRight"), dy, limitOf(dy), [i, j, 1]);
    const one = document.createElement("div");
    one.textContent = fmt(g);
    $("lA").replaceChildren(one);
    $("lOp1").textContent = "x";
    table($("lB"), w);
    table($("lC"), sent);
    table($("lDw"), dw, { limit: limitOf(data.dw) });
    $("lCapA").textContent = "this square";
    $("lCapC").textContent = "sent back";
    $("lText").textContent =
      "The square on the right passes its correction back to the 25 pixels it came from, in proportion to the filter.";
    const goal = data.stride === 1 && data.padding === 0
      ? `Goal here: raise the score of ${named(data.label)}.` : "Goal here: a simple practice score.";
    $("lExplain").textContent = `${goal} Where boxes overlap, corrections add up.` +
      (pos === out * out - 1 ? ` Done. The bias correction is ${fmt(dy.flat().reduce((a, v) => a + v, 0))}.` : "");
  }

  const count = () => data.y.length ** 2;
  function stop() { clearInterval(timer); timer = null; $("lPlay").textContent = "Play"; }
  function go(to) { pos = Math.min(Math.max(to, 0), count() - 1); draw(); }
  function play() {
    if (pos >= count() - 1) pos = 0;
    $("lPlay").textContent = "Pause";
    timer = setInterval(() => {
      if ($("learn").hidden || $("lPlay").offsetParent === null || pos >= count() - 1) { stop(); return; }
      go(pos + 1);
    }, 1000 / Number($("lSpeed").value));
  }

  async function load() {
    const id = ++loading;
    stop();
    const query = new URLSearchParams({
      image: images.current, filter: $("lFilter").value,
      stride: $("lStride").value, padding: $("lPadding").value,
    });
    $("lText").textContent = "Loading (the first time reads MNIST)...";
    const res = await fetch(api(`/api/learn/conv?${query}`));
    const body = await res.json();
    if (id !== loading) return;
    if (!res.ok) { $("lText").textContent = String(body.detail); return; }
    data = body;
    pos = 0;
    draw();
  }

  for (let f = 0; f < INFO.filters[0]; f++) $("lFilter").add(new Option(String(f + 1), String(f)));
  ["lFilter", "lStride", "lPadding"].forEach((id) => { $(id).onchange = load; });
  images.onChange(() => { data = null; if (!$("learn").hidden) load(); });
  $("lMode").onchange = () => { stop(); pos = 0; draw(); };
  $("lPlay").onclick = () => { if (!data) return; if (timer) stop(); else play(); };
  $("lNext").onclick = () => { if (data) { stop(); go(pos + 1); } };
  $("lBack").onclick = () => { if (data) { stop(); go(pos - 1); } };
  $("lEnd").onclick = () => { if (data) { stop(); go(count() - 1); } };
  $("lSpeed").onchange = () => { if (timer) { stop(); play(); } };

  // Click the picture to jump to that position.
  function jump(canvas, event, isOutput) {
    if (!data) return;
    const r = canvas.getBoundingClientRect(), out = data.y.length;
    const size = isOutput ? out : data.x.length + 2 * data.padding;
    let i = Math.floor(((event.clientY - r.top) / r.height) * size);
    let j = Math.floor(((event.clientX - r.left) / r.width) * size);
    if (!isOutput) {   // centre the kernel on the clicked input pixel
      i = Math.round((i - (data.w.length >> 1)) / data.stride);
      j = Math.round((j - (data.w.length >> 1)) / data.stride);
    }
    const clamp = (v) => Math.min(Math.max(v, 0), out - 1);
    stop();
    go(clamp(i) * out + clamp(j));
  }
  $("lRight").onclick = (e) => jump($("lRight"), e, true);
  $("lLeft").onclick = (e) => jump($("lLeft"), e, false);

  // ---------- pooling ----------
  const px = [[1, 3, 2, 0], [4, 8, 1, 5], [7, 2, 9, 6], [0, 5, 3, 4]];
  const pdy = [[1, 2], [3, 4]];
  let pool = null, hover = null, poolRequest = 0;

  const inWindow = (i, j) => hover && (i >> 1) === hover[0] && (j >> 1) === hover[1];
  const isHover = (i, j) => hover && i === hover[0] && j === hover[1];

  function editable(box, grid) {
    const t = document.createElement("table");
    t.className = "num";
    grid.forEach((row, i) => {
      const tr = t.insertRow();
      row.forEach((v, j) => {
        const input = document.createElement("input");
        input.type = "number";
        input.value = v;
        input.oninput = () => { grid[i][j] = Number(input.value) || 0; compute(); };
        const td = tr.insertCell();
        td.appendChild(input);
      });
    });
    box.replaceChildren(t);
  }

  function showPool() {
    if (!pool) return;
    for (const [name, key] of [["max", "pMax"], ["avg", "pAvg"]]) {
      table($(`${key}Y`), pool[name].y, { mark: isHover });
      table($(`${key}Dx`), pool[name].dx, { mark: inWindow });
      $(`${key}Y`).querySelectorAll("td").forEach((td, n) => {
        td.onpointerenter = td.onclick = () => {
          const next = [n >> 1, n % 2];
          if (hover && hover[0] === next[0] && hover[1] === next[1]) return;
          hover = next;
          showPool();
        };
      });
    }
    $("pX").querySelectorAll("td").forEach((td, n) =>
      td.classList.toggle("mark", !!inWindow(n >> 2, n % 4)));
    $("pDy").querySelectorAll("td").forEach((td, n) =>
      td.classList.toggle("mark", !!isHover(n >> 1, n % 2)));
  }

  async function compute() {
    const id = ++poolRequest;
    const res = await fetch("/api/learn/pool", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ x: px.flat(), dy: pdy.flat() }),
    });
    const body = await res.json();
    if (id === poolRequest && res.ok) { pool = body; showPool(); }
  }

  function resetGrids() { editable($("pX"), px); editable($("pDy"), pdy); compute(); }
  $("pRandom").onclick = () => {
    px.forEach((row) => row.forEach((_, j) => { row[j] = Math.floor(Math.random() * 10); }));
    resetGrids();
  };

  // Load only when the tab is first opened.
  addEventListener("viewchange", () => {
    if ($("learn").hidden) return;
    images.load();
    if (!data) load();
    if (!pool) resetGrids();
  });
})();
