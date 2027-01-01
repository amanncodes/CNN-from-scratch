"""Dashboard and drawing canvas.  Run with:  python -m server.app"""
import argparse
import asyncio
import json
from contextlib import asynccontextmanager
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from starlette.middleware.trustedhost import TrustedHostMiddleware

from data import mnist
from data.preprocess import to_mnist
from nn import build_cnn
from server.trainer import Trainer
from viz.snapshot import clean, probe

ROOT = Path(__file__).resolve().parent.parent
LOCAL = ["127.0.0.1", "localhost", "testserver"]


class Drawing(BaseModel):
    size: int
    pixels: list[float]
    source: str = "saved"


def create_app(load_data=mnist.load, run_root=ROOT / "runs",
               model_path=ROOT / "models" / "mnist_cnn.npz"):
    trainer = Trainer(load_data, run_root)
    saved = build_cnn().load(model_path) if Path(model_path).exists() else None

    @asynccontextmanager
    async def lifespan(app):
        yield
        trainer.stop()

    app = FastAPI(lifespan=lifespan)
    # Only answer to local names, so that other websites cannot reach the app.
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=LOCAL)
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
                if trainer.seq != seq:
                    seq = trainer.seq
                    await socket.send_json({"type": "snapshot", "snapshot": trainer.latest})
                if trainer.status() != status:
                    status = trainer.status()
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
