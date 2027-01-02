"use strict";
// "Draw a digit".
(() => {
  const pad = $("pad"), ink = pad.getContext("2d", { willReadFrequently: true });
  let drawing = false, request = 0;

  function say(guess, text, kind = "") {
    $("guess").textContent = guess;
    $("guessText").textContent = text;
    $("guessText").className = kind;
  }
  function clearPad() {
    request++;
    ink.fillStyle = "#000";
    ink.fillRect(0, 0, pad.width, pad.height);
    say("?", "Draw with your mouse or finger, then let go.");
    bars($("drawProbs"), INFO.chars.slice(0, 10).map((c) => [c, 0, "-"]), 1);
    $("drawMaps").replaceChildren();
    heat($("seen"), Array.from({ length: 28 }, () => Array(28).fill(0)), gray);
  }
  function point(e) {
    const r = pad.getBoundingClientRect();
    return [((e.clientX - r.left) * pad.width) / r.width, ((e.clientY - r.top) * pad.height) / r.height];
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
    let res, out;
    try {
      res = await fetch(api("/api/predict"), {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ size: pad.width, pixels, source: $("source").value }),
      });
      out = await res.json();
    } catch {
      return say("?", "Could not reach the server. Try again in a moment.", "bad");
    }
    if (id !== request) return;            // a newer drawing is on its way
    if (!res.ok) return say("?", String(out.detail), "bad");
    if (out.empty) return;
    const best = argmax(out.probs), p = out.probs[best];
    const what = SCRIPT === "digits" ? "It" : `That looks like ${INFO.names[best]}. It`;
    if (p >= 0.8) say(INFO.chars[best], `${what} is ${sure(p)} sure.`, "good");
    else say(INFO.chars[best], `Not sure: only ${sure(p)}. Try drawing larger and clearer.`, "warn");
    bars($("drawProbs"), probRows(out.probs), 1);
    heat($("seen"), out.image, gray);
    grid($("drawMaps"), out.maps[0].length, out.maps[0].length > 8 ? 8 : 4);
    tiles($("drawMaps"), out.maps[0], mapColor);
  }
  $("clear").onclick = clearPad;
  $("source").onchange = () => {
    const blank = !ink.getImageData(0, 0, pad.width, pad.height).data.some((v, i) => i % 4 === 0 && v > 12);
    if (!blank) predict();
  };
  clearPad();
})();
