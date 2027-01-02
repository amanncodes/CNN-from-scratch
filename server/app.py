"""Dashboard and drawing canvas.  Run with:  python -m server.app

Add --public to host it for other people. In that mode nobody can train or
change the network: "Watch it learn" plays a recorded run instead.
"""
import argparse
import asyncio
import json
import os
from contextlib import asynccontextmanager
from pathlib import Path
from threading import Lock
from urllib.parse import urlparse

import numpy as np
from fastapi import Depends, FastAPI, HTTPException, Query, WebSocket, WebSocketDisconnect
from fastapi.responses import PlainTextResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

from data import mnist
from data.sets import SETS, build
from server.learn import conv_view, pool_view
from server.prepare import CACHE, favourite_pictures, wrong_answers
from server.record import FOLDER as RECORDINGS
from server.trainer import Trainer
from viz.explain import occlusion, saliency
from viz.snapshot import clean, probe

ROOT = Path(__file__).resolve().parent.parent
LOCAL = ["127.0.0.1", "localhost", "testserver"]


class Drawing(BaseModel):
    size: int
    pixels: list[float]
    source: str = "saved"


class Grids(BaseModel):
    x: list[float] = Field(min_length=16, max_length=16)
    dy: list[float] = Field(min_length=4, max_length=4)


class Once:
    """Call a loader on first use only, even if several requests ask at once."""

    def __init__(self, load):
        self.load, self.value, self.lock = load, None, Lock()

    def __call__(self):
        with self.lock:
            if self.value is None:
                self.value = self.load()
        return self.value


class Script:
    """Everything belonging to one script: data, trained model, live trainer."""

    def __init__(self, name, load_data, run_root, model_path, load_test=None):
        self.name, self.data = name, Once(load_data)
        self.test = Once(load_test or (lambda: self.data()[2]))
        self.runs = Path(run_root)
        self.trainer = Trainer(self.data, self.runs,
                               build=lambda seed=0: build(name, seed))
        self.saved = (build(name).load(model_path)
                      if Path(model_path).exists() else None)

    def test_set(self):
        return self.test()

    def saved_copy(self):
        if self.saved is None:
            raise HTTPException(404, "No saved model. Run: python train.py --data " + self.name)
        # A fresh copy: layers cache state, and requests can run side by side.
        model = build(self.name)
        model.load_state(self.saved.state())
        return model

    def run_names(self):
        return sorted((p.parent.name for p in self.runs.glob("*/snapshots.jsonl")),
                      reverse=True)


def create_app(load_data=mnist.load, run_root=ROOT / "runs", model_path=None,
               load_devanagari=None, public=False, hosts=(), load_test=None,
               cache_root=CACHE):
    run_root = Path(run_root)
    allowed = LOCAL + [h for h in hosts if h]
    scripts = {
        "digits": Script("digits", load_data, run_root,
                         model_path or SETS["digits"]["model"],
                         load_test or (mnist.load_test if public else None)),
        "devanagari": Script("devanagari", load_devanagari or SETS["devanagari"]["load"],
                             run_root / "devanagari", SETS["devanagari"]["model"],
                             SETS["devanagari"]["load_test"] if public else None),
    }

    def chosen(script: str = Query("digits", pattern="^(digits|devanagari)$")):
        return scripts[script]

    @asynccontextmanager
    async def lifespan(app):
        yield
        for s in scripts.values():
            s.trainer.stop()

    app = FastAPI(lifespan=lifespan)
    # Only answer to known names, so that other websites cannot reach the app.
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=allowed)

    @app.middleware("http")
    async def revalidate(request, call_next):
        # Without this a browser can keep showing an old page after an update.
        response = await call_next(request)
        response.headers["Cache-Control"] = "no-cache"
        return response

    app.state.trainers = {name: s.trainer for name, s in scripts.items()}

    @app.websocket("/ws")
    async def ws(socket: WebSocket, s: Script = Depends(chosen)):
        origin = socket.headers.get("origin")
        # A public site has no live training: visitors would share one network.
        if public or (origin and urlparse(origin).hostname not in allowed):
            await socket.close(code=1008)
            return
        await socket.accept()
        trainer = s.trainer
        await socket.send_json({"type": "hello", "history": trainer.history,
                                "snapshot": trainer.latest, "status": trainer.status()})

        async def send():
            seq, status = trainer.seq, trainer.status()
            while True:
                # Read the status first, send it second: a "finished" status
                # then never overtakes the final picture.
                now = trainer.status()
                if trainer.seq != seq:
                    seq = trainer.seq
                    await socket.send_json({"type": "snapshot", "snapshot": trainer.latest})
                if now != status:
                    status = now
                    await socket.send_json({"type": "status", "status": status})
                await asyncio.sleep(0.1)      # at most 10 frames a second

        sender = asyncio.create_task(send())
        try:
            while True:
                try:
                    trainer.command(await socket.receive_json())
                except (ValueError, KeyError, TypeError, AttributeError):
                    pass                      # ignore malformed messages
        except WebSocketDisconnect:
            pass
        finally:
            sender.cancel()

    @app.post("/api/predict")
    def predict(d: Drawing, s: Script = Depends(chosen)):
        if not 28 <= d.size <= 600 or len(d.pixels) != d.size ** 2:
            raise HTTPException(422, "pixels must be a size x size image")
        live = d.source == "live" and not public
        model = s.trainer.model_copy() if live else s.saved_copy()
        img = np.clip(np.array(d.pixels, dtype=np.float64), 0, 1).reshape(d.size, d.size)
        shape = SETS[s.name]["prepare"](img)
        if shape is None:
            return {"empty": True}
        maps, probs = probe(model, shape[None])
        return clean({"empty": False, "image": shape, "probs": probs, "maps": maps[:1]})

    @app.get("/api/learn/conv")
    def learn_conv(image: int = Query(0, ge=0), filter: int = Query(0, ge=0, le=31),
                   stride: int = Query(1, ge=1, le=3), padding: int = Query(0, ge=0, le=2),
                   s: Script = Depends(chosen)):
        model = s.saved_copy()
        if filter >= len(model.layers[0].params["W"]):
            raise HTTPException(422, "no such filter")
        x, y = s.test_set()
        i = image % len(x)
        return conv_view(model, x[i], y[i], filter, stride, padding)

    @app.post("/api/learn/pool")
    def learn_pool(grids: Grids):
        return pool_view(grids.x, grids.dy)

    @app.get("/api/explain")
    def explain(image: int = Query(0, ge=0), target: int = Query(-1, ge=-1, le=45),
                patch: int = Query(6, ge=2, le=14), s: Script = Depends(chosen)):
        model = s.saved_copy()
        x, y = s.test_set()
        i = image % len(x)
        probs = probe(model, x[i])[1]
        if target >= len(probs):
            raise HTTPException(422, "no such class")
        t = int(probs.argmax()) if target < 0 else target
        base, drops = occlusion(model, x[i], t, patch)
        return clean({"image": x[i][0], "label": int(y[i]), "probs": probs, "target": t,
                      "saliency": saliency(model, x[i], t), "occlusion": drops,
                      "base": base, "index": i}, digits=6)

    @app.get("/api/labels")
    def labels(s: Script = Depends(chosen)):
        """The true class of every test image, for the image pickers."""
        return s.test_set()[1].tolist()

    def prepared(s, key, work):
        """On a public site, use what `python -m server.prepare` worked out."""
        path = Path(cache_root) / f"{s.name}.json"
        if public and path.exists():
            return json.loads(path.read_text())[key]
        return work(s.saved_copy())

    @app.get("/api/mistakes")
    def mistakes(s: Script = Depends(chosen)):
        return prepared(s, "mistakes", lambda model: wrong_answers(model, *s.test_set()))

    @app.get("/api/maximize")
    def activation_maximization(s: Script = Depends(chosen)):
        return prepared(s, "maximize", favourite_pictures)

    @app.get("/api/config")
    def config():
        return {"public": public}

    @app.get("/api/recording")
    def recording(s: Script = Depends(chosen)):
        path = RECORDINGS / f"{s.name}.json.gz"
        if not path.exists():
            raise HTTPException(404, "No recording. Run: python -m server.record --data " + s.name)
        # The file is stored compressed and the browser unpacks it.
        return Response(path.read_bytes(), media_type="application/json",
                        headers={"Content-Encoding": "gzip"})

    @app.get("/api/runs")
    def runs(s: Script = Depends(chosen)):
        return s.run_names()

    @app.get("/api/runs/{name}")
    def run(name: str, s: Script = Depends(chosen)):
        if name not in s.run_names():      # also blocks paths such as ../..
            raise HTTPException(404, "unknown run")
        text = (s.runs / name / "snapshots.jsonl").read_text()
        frames = []
        for line in text.splitlines():
            try:
                frames.append(json.loads(line))
            except ValueError:
                pass                      # a line still being written
        return frames

    @app.get("/favicon.ico")
    def favicon():
        return PlainTextResponse("", status_code=204)

    app.mount("/", StaticFiles(directory=ROOT / "web", html=True))
    return app


def main():
    import uvicorn

    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--public", action="store_true", help="host it for other people")
    ap.add_argument("--port", type=int, default=int(os.environ.get("PORT", 8000)))
    args = ap.parse_args()
    # Render sets the first of these. Use the second for a domain of your own.
    hosts = [os.environ.get("RENDER_EXTERNAL_HOSTNAME"),
             *os.environ.get("ALLOWED_HOSTS", "").split(",")]
    mnist.download()
    address = "0.0.0.0" if args.public else "127.0.0.1"
    print(f"open http://127.0.0.1:{args.port}", flush=True)
    uvicorn.run(create_app(public=args.public, hosts=hosts), host=address,
                port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
