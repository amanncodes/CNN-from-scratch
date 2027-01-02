"use strict";
// "Watch it learn": live training and replay.
(() => {
  let socket, status = { running: false, lr: 0.002, epochs: 10, finished: false, error: null };
  let history = [], replay = null, live = null, shown = null, points = [];
  let recorded = false, playing = null;       // only used on a hosted copy

  const send = (msg) => { if (socket.readyState === 1) socket.send(JSON.stringify(msg)); };
  const lrKind = (lr) => (lr >= 0.05 ? ["too high", "bad"] : lr > 0.01 ? ["high", "warn"] : lr < 0.0002 ? ["very slow", "warn"] : ["good", "good"]);

  function banner(text, kind = "") {
    $("status").textContent = text;
    $("status").className = `banner ${kind}`;
  }

  // One plain sentence about what is going on right now.
  function describe() {
    const s = shown;
    if (status.error) return banner(`Training stopped because of an error: ${status.error}`, "bad");
    if (recorded) return tell(s);
    if (replay) return banner(`Replaying a saved run. Drag the slider next to Replay to move through time, or choose Live to go back.`);
    if (!s || !s.step) {
      return banner(status.running ? "Loading the images. The first time, this can take a minute." : "This network has not learned anything yet, so its guesses are random. Press Start learning.");
    }
    const early = SCRIPT === "digits" ? 100 : 400;
    const stuck = s.step > early && (!known(s.loss) || (known(s.val_acc) && s.val_acc < 3 / INFO.count));
    if (stuck) {
      return banner(`It is not learning: accuracy is ${pct(s.val_acc)}, about the same as guessing. ` +
        "Lower the learning rate to about 0.002, then press Start over.", "bad");
    }
    if (status.lr >= 0.05) return banner("The learning rate is very high. Watch for the loss jumping and accuracy falling.", "warn");
    if (status.finished) return banner(`Finished. It now reads ${pct(s.val_acc)} of new images correctly. Press Start over to train again, or add more epochs.`, "good");
    const state = status.running ? "Learning" : "Paused";
    if (s.val_acc >= INFO.good) return banner(`${state}. It already reads ${pct(s.val_acc)} of new images correctly.`, "good");
    return banner(`${state}. It reads ${pct(s.val_acc)} of new images correctly so far.`);
  }

  // The sentence for a recording.
  function tell(s) {
    if (!s) return;
    if (!s.step) return banner("A recording of this network learning from nothing. Right now its guesses are random. Press Play.");
    if (s.step >= s.total_steps) return banner(`Finished. It reads ${pct(s.val_acc)} of new images correctly.`, "good");
    banner(`${playing ? "Learning" : "Paused"}. It reads ${pct(s.val_acc)} of new images correctly.`,
      s.val_acc >= INFO.good ? "good" : "");
  }

  function recordingControls() {
    const i = Number($("frame").value), end = replay && i >= replay.length - 1;
    $("start").textContent = playing ? "Pause" : end ? "Play again" : "Play";
    $("start").disabled = !replay;
    $("step").disabled = !replay || end;
    $("reset").disabled = !replay || i === 0;
    images.enable("trainPicker", false);
    describe();
  }

  function controls() {
    if (recorded) return recordingControls();
    $("start").textContent = status.running ? "Pause" : status.finished ? "Finished" : live && live.step ? "Resume" : "Start learning";
    $("start").disabled = !!replay || (status.finished && !status.running);
    $("step").disabled = !!replay || status.finished;
    ["reset", "lr", "epochs"].forEach((id) => { $(id).disabled = !!replay; });
    images.enable("trainPicker", !replay);
    if (document.activeElement !== $("lr")) $("lr").value = Math.log10(status.lr);
    $("lrOut").textContent = status.lr >= 0.01 ? status.lr.toFixed(2) : status.lr.toFixed(4);
    const [word, kind] = lrKind(status.lr);
    $("lrWord").textContent = word;
    $("lrWord").className = `chip ${kind}`;
    $("epochs").value = status.epochs;
    describe();
  }

  function counters(s) {
    // Runs saved before version 5 do not carry their totals.
    const per = s.steps_per_epoch || INFO.steps;
    const epochs = s.epochs || (replay ? Math.ceil(replay[replay.length - 1].step / per) : status.epochs);
    const total = s.total_steps || per * epochs;
    const done = Math.floor(s.step / per);
    const epoch = Math.min(epochs, done + 1);
    $("sEpoch").textContent = `${epoch} of ${epochs}`;
    $("sEpochLeft").textContent = s.step >= total ? "All done" : `${epochs - epoch} more after this one`;
    $("pEpoch").value = Math.min(1, s.step / total);
    $("sStep").textContent = `${count(s.step)} of ${count(total)}`;
    $("sStepLeft").textContent = `${count(Math.max(0, total - s.step))} steps remaining`;
    $("pStep").value = Math.min(1, s.step / total);
    return total;
  }

  function chart(canvas, data, total, top, label) {
    const w = canvas.clientWidth, h = canvas.clientHeight;
    if (!w || !h) return;
    const scale = devicePixelRatio || 1, ctx = canvas.getContext("2d");
    canvas.width = w * scale;
    canvas.height = h * scale;
    ctx.scale(scale, scale);
    const left = 46, bottom = h - 22;
    const px = (x) => left + (x / total) * (w - left - 12);
    const py = (y) => bottom - (Math.min(y, top) / top) * (bottom - 10);
    ctx.font = "11px Inter, sans-serif";
    ctx.fillStyle = "#aba3c9";
    ctx.strokeStyle = "#372f55";
    for (let i = 0; i <= 4; i++) {
      const v = (top * i) / 4;
      ctx.beginPath(); ctx.moveTo(left, py(v)); ctx.lineTo(w - 12, py(v)); ctx.stroke();
      ctx.fillText(label(v), 4, py(v) + 4);
    }
    ctx.fillText("step 0", left, h - 6);
    ctx.textAlign = "right";
    ctx.fillText(`step ${count(total)}`, w - 12, h - 6);
    const good = data.filter((p) => known(p[1]));
    ctx.strokeStyle = "#ffb454";
    ctx.lineWidth = 2;
    ctx.beginPath();
    good.forEach((p, i) => ctx[i ? "lineTo" : "moveTo"](px(p[0]), py(p[1])));
    ctx.stroke();
  }

  function charts() {
    if (!shown) return;
    const total = shown.total_steps || (shown.steps_per_epoch || INFO.steps) * (shown.epochs || status.epochs);
    const span = Math.max(total, points.length ? points[points.length - 1][0] : 0);
    chart($("lossChart"), points.map((p) => [p[0], p[1]]), span, INFO.lossTop, (v) => v.toFixed(1));
    chart($("accChart"), points.map((p) => [p[0], p[2]]), span, 1, (v) => `${Math.round(100 * v)}%`);
  }

  function render(s, pts) {
    shown = s;
    points = pts;
    if (!s) return controls();
    counters(s);
    $("sLoss").textContent = s.step ? (known(s.loss) ? fixed(s.loss, 3) : "Too large") : "-";
    $("sVal").textContent = pct(s.val_acc);
    $("sTrain").textContent = s.step ? `On the latest training batch: ${pct(s.train_acc)}` : "Before any training";
    charts();
    const limit = Math.max(...s.filters.map(maxAbs));
    grid($("filters"), s.filters.length, s.filters.length > 8 ? 4 : 2);
    grid($("maps1"), s.maps[0].length, s.maps[0].length > 8 ? 8 : 4);
    grid($("maps2"), s.maps[1].length, s.maps[1].length > 16 ? 8 : 4);
    tiles($("filters"), s.filters, () => diverging(limit), (i) => `Filter ${i + 1}`);
    tiles($("maps1"), s.maps[0], mapColor, (i) => `Where filter ${i + 1} matched`);
    tiles($("maps2"), s.maps[1], mapColor, (i) => `Second layer detector ${i + 1}`);
    heat($("probeImg"), s.image, gray);
    const guess = argmax(s.probs), right = guess === s.label;
    const which = known(s.index) ? `Image ${count(s.index + 1)}` : "The image";
    $("probeText").textContent = `${which} shows a handwritten ${named(s.label)}.` +
      (recorded ? " The recording follows this one image." : "");
    $("probeGuess").textContent = INFO.chars[guess];
    $("probeVerdict").textContent = !s.step ? "A random guess: it has not trained yet"
      : right ? `Correct, ${sure(s.probs[guess])} sure` : `Wrong: this is ${named(s.label)}`;
    $("probeVerdict").className = !s.step ? "warn" : right ? "good" : "bad";
    bars($("probs"), probRows(s.probs), 1);
    const names = (l) => (l.startsWith("linear") ? "Final decision" : { "conv 0": "First layer filters", "conv 3": "Second layer filters" }[l] || l);
    const gmax = Math.max(...s.grads.map((g) => g.size ?? 0));
    bars($("grads"), s.grads.map((g) => [names(g.layer), g.size, known(g.size) ? g.size.toExponential(1) : "-"]), gmax);
    const dead = { "relu 1": "First layer", "relu 4": "Second layer" };
    bars($("dead"), s.dead.map((d) => [dead[d.layer] || d.layer, d.share, pct(d.share)]), 1);
    controls();
  }

  function connect() {
    socket = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}${api("/ws")}`);
    socket.onmessage = (event) => {
      const m = JSON.parse(event.data);
      if (m.type === "hello") {
        history = m.history;
        live = m.snapshot;
        status = m.status;
        images.choose(status.probe);
        // Ask for a first picture, so the page is never empty.
        if (!live) send({ type: "probe", value: status.probe });
      }
      if (m.type === "status") status = m.status;
      if (m.type === "snapshot") {
        live = m.snapshot;
        if (live.step === 0) history = [];
        else if (!history.length || live.step > history[history.length - 1][0])
          history.push([live.step, live.loss, live.val_acc]);
      }
      if (!replay) render(live, history);
    };
    socket.onclose = () => {
      banner("Lost contact with the program. Start it again with: python -m server.app", "bad");
      setTimeout(connect, 1500);
    };
  }

  function stopPlaying() {
    clearInterval(playing);
    playing = null;
    controls();
  }
  function advance() {
    const i = Number($("frame").value);
    if (i >= replay.length - 1) return stopPlaying();
    $("frame").value = i + 1;
    showFrame();
    if (i + 1 >= replay.length - 1) stopPlaying();
  }
  async function useRecording() {
    recorded = true;
    $("step").firstChild.textContent = "Next moment ";
    $("reset").textContent = "Back to the start";
    $("start").textContent = "Play";
    $("start").disabled = true;
    $("start").onclick = () => {
      if (playing) return stopPlaying();
      if (Number($("frame").value) >= replay.length - 1) { $("frame").value = 0; showFrame(); }
      playing = setInterval(advance, 300);
      controls();
    };
    $("step").onclick = (e) => { if (!e.target.classList.contains("q")) { stopPlaying(); advance(); } };
    $("reset").onclick = () => { stopPlaying(); $("frame").value = 0; showFrame(); };
    $("frame").oninput = () => { stopPlaying(); showFrame(); };
    banner("Opening the recording...");
    const res = await fetch(api("/api/recording"));
    if (!res.ok) return banner("There is no recording on this server.", "bad");
    replay = await res.json();
    Object.assign($("frame"), { max: replay.length - 1, value: 0, hidden: false });
    showFrame();
  }

  $("start").onclick = () => send({ type: status.running ? "pause" : "start" });
  $("step").onclick = (e) => { if (!e.target.classList.contains("q")) send({ type: "step" }); };
  $("reset").onclick = () => { history = []; send({ type: "reset" }); };
  $("lr").oninput = (e) => send({ type: "lr", value: 10 ** Number(e.target.value) });
  $("epochs").onchange = (e) => send({ type: "epochs", value: Number(e.target.value) });
  images.onChange((i) => { if (socket) send({ type: "probe", value: i }); });

  // ---------- replay ----------
  const runName = (n) => {
    const m = n.match(/^dashboard-(\d{4})(\d\d)(\d\d)-(\d\d)(\d\d)/);
    return m ? `${m[3]}/${m[2]} at ${m[4]}:${m[5]}` : n === "latest" ? "Last train.py run" : n;
  };
  async function listRuns() {
    const names = await (await fetch(api("/api/runs"))).json();
    const current = $("run").value;
    $("run").length = 1;
    names.forEach((n) => $("run").add(new Option(runName(n), n)));
    $("run").value = current;
  }
  const showFrame = () => {
    const i = Number($("frame").value);
    render(replay[i], replay.slice(0, i + 1).map((s) => [s.step, s.loss, s.val_acc]));
  };
  let wanted = "";
  $("run").onfocus = listRuns;
  $("run").onchange = async (e) => {
    const name = (wanted = e.target.value);
    replay = null;
    $("frame").hidden = true;
    if (!name) return render(live, history);
    send({ type: "pause" });
    banner("Opening the saved run...");
    const frames = await (await fetch(api(`/api/runs/${encodeURIComponent(name)}`))).json();
    if (wanted !== name) return;
    if (!frames.length) return banner("That run has nothing saved in it yet.", "warn");
    replay = frames;
    Object.assign($("frame"), { max: frames.length - 1, value: 0, hidden: false });
    showFrame();
  };
  $("frame").oninput = showFrame;

  addEventListener("scriptchange", () => { if (socket) send({ type: "pause" }); });
  addEventListener("resize", charts);
  addEventListener("viewchange", charts);
  images.load();
  config.then((c) => (c.public ? useRecording() : connect()));
})();
