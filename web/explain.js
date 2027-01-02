"use strict";
// "Why that answer".
(() => {
  let request = 0, wrong = null, next = -1, stale = true;

  async function get(url) {
    const res = await fetch(url);
    const body = await res.json();
    if (!res.ok) throw new Error(String(body.detail));
    return body;
  }
  function say(text, kind = "") {
    $("eText").textContent = text;
    $("eText").className = `banner ${kind}`;
  }

  async function load() {
    const id = ++request;
    stale = false;
    const query = new URLSearchParams({ image: images.current, target: $("eTarget").value, patch: $("ePatch").value });
    say("Working it out...");
    try {
      const d = await get(`/api/explain?${query}`);
      if (id !== request) return;
      const guess = argmax(d.probs), right = guess === d.label;
      say((right ? `Correct: this is a ${d.label} and the network says ${guess}.`
                 : `Mistake: this is a ${d.label} but the network says ${guess}.`) +
          ` The pictures show what affects its confidence in "${d.target}", now ${sure(d.base)}.`, right ? "good" : "bad");
      heat($("eInput"), d.image, gray);
      const top = maxAbs(d.saliency);
      heat($("eSaliency"), d.saliency, (v) => ramp(GLOW, v / top));
      heat($("eOcclusion"), d.occlusion, diverging(maxAbs(d.occlusion)));
      bars($("eProbs"), probRows(d.probs), 1);
    } catch (err) {
      if (id === request) say(err.message, "bad");
    }
  }

  async function showMistake() {
    try {
      wrong = wrong || (await get("/api/mistakes"));
    } catch (err) {
      return say(err.message, "bad");
    }
    if (!wrong.length) return say("It gets every test image right.", "good");
    next = (next + 1) % wrong.length;
    $("eTarget").value = "-1";
    if (images.current === wrong[next]) load();
    else images.choose(wrong[next]);        // loads through onChange
  }

  async function computeMax() {
    $("eMax").disabled = true;
    $("eMax").textContent = "Creating, a few seconds...";
    try {
      const d = await get("/api/maximize");
      for (const [key, box] of [["conv1", "eConv1"], ["conv2", "eConv2"], ["class", "eClass"]])
        tiles($(box), d[key], () => gray, (i) => (key === "class" ? `Digit ${i}` : `Detector ${i + 1}`));
      $("eMax").textContent = "Create them again";
    } catch (err) {
      $("eMax").textContent = err.message;
    }
    $("eMax").disabled = false;
  }

  for (let d = 0; d < 10; d++) $("eTarget").add(new Option(String(d), String(d)));
  ["eTarget", "ePatch"].forEach((id) => { $(id).onchange = load; });
  images.onChange(() => { stale = true; if (!$("explain").hidden) load(); });
  $("eMistake").onclick = showMistake;
  $("eMax").onclick = computeMax;
  addEventListener("viewchange", () => { if (!$("explain").hidden && stale) { images.load(); load(); } });
})();
