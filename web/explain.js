"use strict";
// The Explain tab. Uses the drawing helpers from app.js.
(() => {
  let request = 0, wrong = null, next = 0, loaded = false;

  async function get(url) {
    const res = await fetch(url);
    const body = await res.json();
    if (!res.ok) throw new Error(String(body.detail));
    return body;
  }

  async function load() {
    const id = ++request;
    const query = new URLSearchParams({
      image: Math.max(0, Math.trunc(Number($("eImage").value)) || 0),
      target: $("eTarget").value, patch: $("ePatch").value,
    });
    try {
      const d = await get(`/api/explain?${query}`);
      if (id !== request) return;
      const guess = d.probs.indexOf(Math.max(...d.probs));
      $("eText").textContent =
        `Image ${d.index}: true digit ${d.label}, predicted ${guess}. Explaining the digit ${d.target} ` +
        `(probability ${(100 * d.base).toFixed(1)}%).`;
      heat($("eInput"), d.image, gray);
      const top = maxAbs(d.saliency);
      heat($("eSaliency"), d.saliency, (v) => ramp(viridis, v / top));
      heat($("eOcclusion"), d.occlusion, diverging(maxAbs(d.occlusion)));
      bars($("eProbs"), probRows(d.probs), 1);
    } catch (err) {
      $("eText").textContent = err.message;
    }
  }

  async function showMistake() {
    try {
      wrong = wrong || (await get("/api/mistakes"));
    } catch (err) {
      $("eText").textContent = err.message;
      return;
    }
    if (!wrong.length) return;
    $("eImage").value = wrong[next++ % wrong.length];
    $("eTarget").value = "-1";
    load();
  }

  async function computeMax() {
    $("eMax").disabled = true;
    $("eMax").textContent = "Computing...";
    try {
      const d = await get("/api/maximize");
      for (const [key, box] of [["conv1", "eConv1"], ["conv2", "eConv2"], ["class", "eClass"]])
        tiles($(box), d[key], () => gray);
      $("eMax").textContent = "Compute again";
    } catch (err) {
      $("eMax").textContent = err.message;
    }
    $("eMax").disabled = false;
  }

  for (let d = 0; d < 10; d++) $("eTarget").add(new Option(String(d), String(d)));
  ["eImage", "eTarget", "ePatch"].forEach((id) => { $(id).onchange = load; });
  $("eMistake").onclick = showMistake;
  $("eMax").onclick = computeMax;
  document.querySelector('nav button[data-tab="explain"]').addEventListener("click", () => {
    if (!loaded) { loaded = true; load(); }
  });
})();
