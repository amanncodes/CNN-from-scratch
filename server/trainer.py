"""The training loop, running in its own thread.

Web requests never touch the model's caches: they only set flags, and this
thread acts on them. The newest snapshot sits in a single slot, so a slow
browser simply misses frames and never slows training down.
"""
import json
import threading
import time
from pathlib import Path

import numpy as np

from nn import Adam, build_cnn
from viz import snapshot


class Trainer:
    def __init__(self, load_data, run_root="runs", batch_size=64, every=10, build=build_cnn):
        self.load_data, self.run_root, self.build = load_data, Path(run_root), build
        self.batch_size, self.every = batch_size, every
        self.lr, self.probe = 0.002, 0
        self.epochs, self.steps_per_epoch = 10, None    # known once data loads
        self.lock = threading.Lock()        # guards the model weights
        self.wake = threading.Event()
        self.running, self.pending_steps = False, 0
        self.want_reset, self.want_frame, self.stopping = False, False, False
        self.seq, self.latest, self.history, self.error = 0, None, [], None
        self.data, self.thread = None, None
        self._new_model(seed=0)

    def _new_model(self, seed):
        with self.lock:
            self.model = self.build(seed=seed)
            self.opt = Adam(self.model.layers, self.lr)
        self.rng = np.random.default_rng(seed)
        self.seed, self.step, self.epoch = seed, 0, 1
        self.order, self.cursor = None, 0
        self.val_acc, self.log_path = None, None
        self.last = (None, None)            # (loss, train accuracy)
        self.history = []

    # ---- called from web requests ----
    def command(self, msg):
        kind = msg.get("type")
        if kind == "start":
            self.running, self.error = not self.finished(), None
        elif kind == "pause":
            self.running = False
        elif kind == "step":
            self.running = False
            self.pending_steps += 1
        elif kind == "reset":
            self.running, self.want_reset = False, True
        elif kind == "lr":
            self.lr = float(np.clip(float(msg["value"]), 1e-6, 10.0))
        elif kind == "epochs":
            self.epochs = int(np.clip(int(msg["value"]), 1, 50))
            self.want_frame = True
        elif kind == "probe":
            self.probe = max(0, int(msg["value"]))
            self.want_frame = True
        else:
            return
        self._ensure_thread()
        self.wake.set()

    def total_steps(self):
        return self.steps_per_epoch and self.steps_per_epoch * self.epochs

    def finished(self):
        total = self.total_steps()
        return total is not None and not self.want_reset and self.step >= total

    def status(self):
        return {"running": self.running, "lr": self.lr, "probe": self.probe,
                "error": self.error, "epochs": self.epochs,
                # Only say so once the last step's picture is out.
                "finished": self.finished() and (self.latest is None
                                                 or self.latest["step"] >= self.step)}

    def model_copy(self):
        clone = self.build(seed=0)
        with self.lock:
            clone.load_state(self.model.state())
        return clone

    def stop(self):
        self.stopping = True
        self.wake.set()
        if self.thread:
            self.thread.join(timeout=10)

    # ---- the training thread ----
    def _ensure_thread(self):
        if self.thread is None or not self.thread.is_alive():
            self.thread = threading.Thread(target=self._loop, daemon=True)
            self.thread.start()

    def _loop(self):
        try:
            # A diverging run overflows on purpose; the dashboard reports it.
            with np.errstate(all="ignore"):
                while not self.stopping:
                    self._tick()
        except Exception as exc:    # show the problem in the browser
            self.running, self.error = False, f"{type(exc).__name__}: {exc}"

    def _tick(self):
        if self.want_reset:
            self.want_reset = False
            self._new_model(self.seed + 1)
            self.want_frame = True
        if self.data is None:
            self.data = self.load_data()
            self.steps_per_epoch = -(-len(self.data[0][0]) // self.batch_size)
        if self.finished() and (self.running or self.pending_steps):
            self.running, self.pending_steps, self.want_frame = False, 0, True
        if self.running or self.pending_steps:
            single = not self.running
            if single:
                self.pending_steps -= 1
            self._train_one()
            done = self.finished()
            if single or done or self.step == 1 or self.step % self.every == 0:
                self._publish()
            if done:
                self.running = False
        elif self.want_frame:
            self._publish()
        else:
            self.wake.wait(0.2)
            self.wake.clear()

    def _train_one(self):
        (x, y), _, _ = self.data
        if self.order is None or self.cursor >= len(x):
            if self.order is not None:
                self.epoch += 1
            self.order, self.cursor = self.rng.permutation(len(x)), 0
        idx = self.order[self.cursor:self.cursor + self.batch_size]
        self.cursor += self.batch_size
        with self.lock:
            self.opt.lr = self.lr
            loss, logits = self.model.loss_and_grads(x[idx], y[idx])
            self.opt.step()
        self.step += 1
        self.last = (loss, float((logits.argmax(1) == y[idx]).mean()))

    def _publish(self):
        self.want_frame = False
        _, (x_val, y_val), (x_test, y_test) = self.data
        # Validation is the slow part, so refresh it every fifth frame.
        if self.val_acc is None or self.step % (5 * self.every) == 0 or not self.running or self.finished():
            self.val_acc = self.model.accuracy(x_val[:500], y_val[:500])
        i = self.probe % len(x_test)
        snap = snapshot.take(self.model, self.step, self.epoch, self.last[0], self.last[1],
                             self.val_acc, x_test[i], y_test[i], with_health=self.step > 0)
        snap.update(index=i, epochs=self.epochs, steps_per_epoch=self.steps_per_epoch,
                    total_steps=self.total_steps())
        if self.step and (not self.history or self.history[-1][0] != self.step):
            self.history.append([self.step, snap["loss"], snap["val_acc"]])
            self._save(snap)
        self.latest, self.seq = snap, self.seq + 1

    def _save(self, snap):
        if self.log_path is None:
            folder = self.run_root / f"dashboard-{time.strftime('%Y%m%d-%H%M%S')}-{self.seed}"
            folder.mkdir(parents=True, exist_ok=True)
            self.log_path = folder / "snapshots.jsonl"
        with open(self.log_path, "a") as f:
            f.write(json.dumps(snap) + "\n")
