"use strict";
// Shared helpers: formatting, drawing, explanations and the image picker.
const $ = (id) => document.getElementById(id);

// ---------- numbers ----------
const known = (v) => v !== null && v !== undefined;
const fixed = (v, d) => (known(v) ? v.toFixed(d) : "-");
const count = (v) => Number(v).toLocaleString("en-US");
const pct = (v) => (known(v) ? `${(100 * v).toFixed(1)}%` : "-");
// A softmax probability is never exactly 0 or 1, so never print it that way.
const sure = (p) => (!known(p) ? "-" : p >= 0.9995 ? ">99.9%" : p < 0.0005 ? "<0.1%" : pct(p));
const argmax = (list) => list.indexOf(Math.max(...list));

// ---------- colour ----------
function ramp(stops, t) {
  const x = Math.min(Math.max(t, 0), 1) * (stops.length - 1);
  const i = Math.min(Math.floor(x), stops.length - 2);
  return stops[i].map((c, k) => c + (stops[i + 1][k] - c) * (x - i));
}
const GLOW = [[21,17,31], [74,52,130], [176,80,140], [255,160,80], [255,240,200]];
const gray = (v) => [v * 255, v * 255, v * 255];
// Orange is positive, blue is negative, near black is zero.
const diverging = (limit) => (v) => ramp([[79,143,247], [34,28,54], [245,138,60]], 0.5 + v / (2 * limit));
const maxAbs = (g) => Math.max(1e-9, ...g.flat().map((v) => Math.abs(v ?? 0)));
const mapColor = (g) => { const m = maxAbs(g); return (v) => ramp(GLOW, v / m); };

// ---------- drawing ----------
function heat(canvas, grid, color) {
  canvas.width = grid[0].length;
  canvas.height = grid.length;
  const ctx = canvas.getContext("2d");
  const img = ctx.createImageData(canvas.width, canvas.height);
  grid.flat().forEach((v, i) => img.data.set([...color(v ?? 0), 255], 4 * i));
  ctx.putImageData(img, 0, 0);
}
function tiles(box, grids, colorFor, label) {
  while (box.children.length < grids.length) box.appendChild(document.createElement("canvas"));
  grids.forEach((g, i) => {
    heat(box.children[i], g, colorFor(g));
    if (label) box.children[i].title = label(i);
  });
}
function bars(box, rows, max) {
  const best = Math.max(...rows.map((r) => r[1] ?? 0));
  box.replaceChildren(...rows.map(([name, value, text]) => {
    const row = document.createElement("div");
    row.className = "bar" + (best > 0 && value === best ? " top" : "");
    row.innerHTML = "<span></span><span class='track'><i></i></span><span></span>";
    row.firstChild.textContent = name;
    row.querySelector("i").style.width = `${100 * Math.min(1, (value ?? 0) / (max || 1))}%`;
    row.lastChild.textContent = text;
    return row;
  }));
}
const probRows = (probs) => probs.map((p, i) => [String(i), p, sure(p)]);

// ---------- plain-language explanations ----------
const TERMS = {
  step: ["Step", "The network looks at 64 images, checks how wrong it was, and adjusts itself once.", "One step press shows a single adjustment. Charts move a little each time."],
  epoch: ["Epoch", "One full pass through all 55,000 training images, which takes 860 steps.", "More epochs take longer. Accuracy rises fast in the first and only a little after."],
  lr: ["Learning rate", "How big each adjustment is.", "Too small: the loss line falls very slowly. About 0.002: falls quickly and smoothly. Too large (0.1 or more): it jumps around and accuracy stays near 10%. If that happens, lower it and press Start over."],
  loss: ["Loss", "A score for how wrong the guesses are. 0 is perfect; about 2.3 means pure guessing.", "It should go down. A flat line near 2.3 means nothing is being learned."],
  val: ["Accuracy on new images", "The share of images answered correctly, measured on 500 images set aside and never trained on. This is also called validation accuracy.", "It should go up. It updates less often than the other numbers, so its line moves in steps."],
  replay: ["Replay", "Watch a saved training run again. Training pauses while you do.", "Drag the second slider to move through time."],
  filter: ["Filter", "A tiny 5 by 5 pattern that slides over the image looking for a match, such as an edge.", "Filters start as random noise and sharpen into useful patterns as the network learns."],
  fmap: ["Feature map", "A picture of where a filter found its pattern.", "Changes as you pick another image, or as the filters improve."],
  prob: ["Confidence", "How sure the network is about each digit. The ten values add up to 100%.", "A high value can still be wrong. Untrained, all ten sit near 10%."],
  grad: ["Correction (gradient)", "Which way, and how strongly, each number inside the network should change to be less wrong.", "Bigger corrections mean bigger changes at the next step."],
  dead: ["Silent detectors (dead ReLUs)", "Parts that gave zero for every image in the latest batch.", "A very high learning rate can silence many of them for good."],
  model: ["Which network", "The trained one is ready to use. The other is the one you are training in the first tab.", "Try the second before and after training to see the difference."],
  prep: ["Preparing your drawing", "It is shrunk and centred the same way the training images were made.", "Skipping this would make a good network look bad."],
  stride: ["Stride", "How many pixels the filter jumps each move.", "Stride 2 visits fewer places, so the result is about half as wide."],
  padding: ["Padding", "A border of blank pixels added around the image.", "More padding gives a larger result and lets the filter read the edges properly."],
  pass: ["Direction", "Forward turns an image into a guess. Backward sends the mistake back to work out what to change.", "Switching restarts the animation at the first position."],
  pool: ["Pooling", "Replaces each small block with one number.", "Max pooling keeps the strongest signal. Average pooling blends all four."],
  saliency: ["Sensitive pixels (saliency)", "How much the score of the digit would change if each pixel changed very slightly.", "Bright areas may be blank paper: adding ink there would matter."],
  occlusion: ["Cover-up test (occlusion)", "Hide a square of the image, ask again, and record how the confidence changes.", "A bigger cover hides more at once, so the picture gets smoother and stronger."],
  maximize: ["Favourite pictures (activation maximization)", "Start with gray static and keep nudging pixels so that one detector responds more.", "The result shows what that detector is tuned to."],
};

(() => {
  const pop = $("pop");
  let owner = null;
  const close = () => { pop.hidden = true; owner = null; };
  function open(q) {
    const [name, what, change] = TERMS[q.dataset.term];
    pop.innerHTML = "<b></b><p></p><p></p>";
    [...pop.children].forEach((el, i) => { el.textContent = [name, what, change][i]; });
    pop.hidden = false;
    owner = q;
    const r = q.getBoundingClientRect(), w = pop.offsetWidth, h = pop.offsetHeight;
    pop.style.left = `${Math.max(8, Math.min(r.left - 12, innerWidth - w - 8))}px`;
    pop.style.top = `${r.bottom + h + 8 > innerHeight ? Math.max(8, r.top - h - 8) : r.bottom + 8}px`;
  }
  document.querySelectorAll(".q").forEach((q) => {
    q.tabIndex = 0;
    q.setAttribute("role", "button");
    q.setAttribute("aria-label", `What is ${TERMS[q.dataset.term][0]}?`);
    q.onpointerenter = () => open(q);
    q.onpointerleave = close;
    q.onfocus = () => open(q);
    q.onblur = close;
    // Do not also press the button or select that the mark sits in.
    q.onclick = (e) => { e.preventDefault(); e.stopPropagation(); open(q); };
    q.onkeydown = (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); e.stopPropagation(); open(q); } };
  });
  addEventListener("keydown", (e) => { if (e.key === "Escape") close(); });
  addEventListener("pointerdown", (e) => { if (e.target !== owner) close(); });

  for (const [name, what, change] of Object.values(TERMS)) {
    const item = document.createElement("div");
    item.innerHTML = "<dt></dt><dd></dd>";
    item.firstChild.textContent = name;
    item.lastChild.textContent = `${what} ${change}`;
    $("terms").appendChild(item);
  }
  $("glossaryOpen").onclick = () => $("glossary").showModal();
  $("glossaryClose").onclick = () => $("glossary").close();

  // ---------- tabs ----------
  document.querySelectorAll("nav button").forEach((b) => {
    b.onclick = () => {
      document.querySelectorAll("nav button").forEach((o) => o.classList.toggle("active", o === b));
      document.querySelectorAll(".view").forEach((v) => { v.hidden = v.id !== b.dataset.view; });
      dispatchEvent(new Event("viewchange"));
    };
  });
  document.querySelectorAll(".subnav").forEach((nav) => {
    nav.querySelectorAll("button").forEach((b) => {
      b.onclick = () => {
        nav.querySelectorAll("button").forEach((o) => o.classList.toggle("active", o === b));
        document.querySelectorAll(`.sub[data-group="${nav.dataset.group}"]`).forEach((s) => {
          s.hidden = s.dataset.name !== b.dataset.sub;
        });
        dispatchEvent(new Event("viewchange"));
      };
    });
  });
})();

// ---------- one image choice, shared by every tab ----------
const images = (() => {
  let labels = null, loading = null, current = 0;
  const pickers = [], listeners = [];

  const load = () => {
    loading = loading || fetch("/api/labels").then((r) => r.json()).then((l) => { labels = l; show(); return l; });
    return loading;
  };
  function show() {
    for (const p of pickers) {
      p.number.value = current + 1;
      if (labels) { p.number.max = labels.length; p.text.textContent = `of ${count(labels.length)}, a handwritten ${labels[current]}`; }
    }
  }
  function choose(index) {
    const n = labels ? labels.length : 10000;
    const next = Math.min(Math.max(Math.trunc(index) || 0, 0), n - 1);
    const changed = next !== current;
    current = next;
    show();
    if (changed) listeners.forEach((f) => f(current));
  }
  function build(box) {
    box.innerHTML = "<button aria-label='Previous image'>&lsaquo;</button><label class='field'>Image <input type='number' min='1' value='1'></label>" +
      "<button aria-label='Next image'>&rsaquo;</button><select aria-label='Find a digit'><option value=''>Find a digit</option></select><span class='muted'></span>";
    const [prev, label, next, find, text] = box.children, number = label.querySelector("input");
    for (let d = 0; d < 10; d++) find.add(new Option(`Find a ${d}`, d));
    prev.onclick = () => choose(current - 1);
    next.onclick = () => choose(current + 1);
    number.onchange = () => choose(Number(number.value) - 1);
    find.onchange = async () => {
      const want = Number(find.value);
      find.value = "";
      const all = await load();
      // The next one after the current image, wrapping round at the end.
      for (let k = 1; k <= all.length; k++) {
        const i = (current + k) % all.length;
        if (all[i] === want) { choose(i); break; }
      }
    };
    pickers.push({ number, text, box });
    show();
  }
  ["trainPicker", "learnPicker", "explainPicker"].forEach((id) => build($(id)));
  return {
    load, choose,
    get current() { return current; },
    onChange: (f) => listeners.push(f),
    enable: (id, on) => $(id).querySelectorAll("button, input, select").forEach((el) => { el.disabled = !on; }),
  };
})();
