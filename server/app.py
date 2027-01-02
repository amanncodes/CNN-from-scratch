"""Dashboard and drawing canvas.  Run with:  python -m server.app"""
import argparse
import asyncio
import json
from contextlib import asynccontextmanager
from functools import lru_cache
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
from fastapi import FastAPI, HTTPException, Query, WebSocket, WebSocketDisconnect
from fastapi.responses import PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

from data import mnist
from data.preprocess import to_mnist
from nn import build_cnn
from server.learn import conv_view, pool_view
from server.trainer import Trainer
from viz.explain import maximize, occlusion, saliency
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



def create_app(load_data=mnist.load, run_root=ROOT / "runs",
               model_path=ROOT / "models" / "mnist_cnn.npz"):
    trainer = Trainer(load_data, run_root)
    test_set = lru_cache(maxsize=1)(lambda: load_data()[2])
    saved = build_cnn().load(model_path) if Path(model_path).exists() else None

    @asynccontextmanager
    async def lifespan(app):
        yield
        trainer.stop()

    app = FastAPI(lifespan=lifespan)
    # Only answer to local names, so that other websites cannot reach the app.
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=LOCAL)

    @app.middleware("http")
    async def revalidate(request, call_next):
        # Without this a browser can keep showing an old page after an update.
        response = await call_next(request)
        response.headers["Cache-Control"] = "no-cache"
        return response

    app.state.trainer = trainer

    @app.websocket("/ws")
    async def ws(socket: WebSocket):
        origin = socket.headers.get("origin")
        if origin and urlparse(origin).hostname not in LOCAL:
            await socket.close(code=1008)
            return
        await socket.accept()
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
    def predict(d: Drawing):
        if not 28 <= d.size <= 600 or len(d.pixels) != d.size ** 2:
            raise HTTPException(422, "pixels must be a size x size image")
        model = trainer.model_copy() if d.source == "live" else saved
        if model is None:
            raise HTTPException(404, "No saved model. Run: python train.py")
        img = np.clip(np.array(d.pixels, dtype=np.float64), 0, 1).reshape(d.size, d.size)
        digit = to_mnist(img)
        if digit is None:
            return {"empty": True}
        maps, probs = probe(model, digit[None])
        return clean({"empty": False, "image": digit, "probs": probs, "maps": maps[:1]})

    @app.get("/api/learn/conv")
    def learn_conv(image: int = Query(0, ge=0), filter: int = Query(0, ge=0, le=7),
                   stride: int = Query(1, ge=1, le=3), padding: int = Query(0, ge=0, le=2)):
        if saved is None:
            raise HTTPException(404, "No saved model. Run: python train.py")
        x, y = test_set()
        i = image % len(x)
        # A fresh copy: layers cache state, and requests can run side by side.
        model = build_cnn()
        model.load_state(saved.state())
        return conv_view(model, x[i], y[i], filter, stride, padding)

    @app.post("/api/learn/pool")
    def learn_pool(grids: Grids):
        return pool_view(grids.x, grids.dy)

    def saved_copy():
        if saved is None:
            raise HTTPException(404, "No saved model. Run: python train.py")
        model = build_cnn()
        model.load_state(saved.state())
        return model

    @app.get("/api/explain")
    def explain(image: int = Query(0, ge=0), target: int = Query(-1, ge=-1, le=9),
                patch: int = Query(6, ge=2, le=14)):
        model = saved_copy()
        x, y = test_set()
        i = image % len(x)
        probs = probe(model, x[i])[1]
        t = int(probs.argmax()) if target < 0 else target
        base, drops = occlusion(model, x[i], t, patch)
        return clean({"image": x[i][0], "label": int(y[i]), "probs": probs, "target": t,
                      "saliency": saliency(model, x[i], t), "occlusion": drops,
                      "base": base, "index": i}, digits=6)

    @app.get("/api/labels")
    def labels():
        """The true digit of every test image, for the image pickers."""
        return test_set()[1].tolist()

    @app.get("/api/mistakes")
    def mistakes():
        x, y = test_set()
        return np.flatnonzero(saved_copy().predict_proba(x).argmax(1) != y).tolist()

    @app.get("/api/maximize")
    def activation_maximization():
        model = saved_copy()
        counts = {"conv1": 8, "conv2": 16, "class": 10}
        return clean({name: [maximize(model, name, i) for i in range(n)]
                      for name, n in counts.items()}, digits=3)

    @app.get("/api/runs")
    def runs():
        return sorted((p.parent.name for p in Path(run_root).glob("*/snapshots.jsonl")),
                      reverse=True)

    @app.get("/api/runs/{name}")
    def run(name: str):
        if name not in runs():            # also blocks paths such as ../..
            raise HTTPException(404, "unknown run")
        text = (Path(run_root) / name / "snapshots.jsonl").read_text()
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

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()
    mnist.download()
    print(f"open http://127.0.0.1:{args.port}")
    uvicorn.run(create_app(), host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
