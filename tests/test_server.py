import numpy as np
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient

from server.app import create_app


def fake_data():
    r = np.random.default_rng(0)
    x, y = r.random((200, 1, 28, 28)).astype(np.float32), r.integers(0, 10, 200)
    return (x, y), (x, y), (x, y)


def next_snapshot(ws):
    while True:
        msg = ws.receive_json()
        if msg["type"] == "snapshot":
            return msg["snapshot"]


def test_controls_and_replay(tmp_path):
    with TestClient(create_app(fake_data, tmp_path)) as client:
        with client.websocket_connect("/ws") as ws:
            assert ws.receive_json()["type"] == "hello"
            ws.send_json({"type": "step"})
            assert next_snapshot(ws)["step"] == 1
            ws.send_json({"type": "probe", "value": 3})
            assert next_snapshot(ws)["label"] == int(fake_data()[2][1][3])
        name = client.get("/api/runs").json()[0]
        assert client.get(f"/api/runs/{name}").json()[0]["step"] == 1
        assert client.get("/api/runs/nope").status_code == 404


def test_predict(tmp_path):
    with TestClient(create_app(fake_data, tmp_path)) as client:
        img = np.zeros((56, 56))
        blank = client.post("/api/predict", json={"size": 56, "pixels": img.ravel().tolist()})
        assert blank.json() == {"empty": True}
        img[8:48, 26:30] = 1          # a vertical stroke: a "1"
        out = client.post("/api/predict", json={"size": 56, "pixels": img.ravel().tolist()}).json()
        assert int(np.argmax(out["probs"])) == 1
        assert client.post("/api/predict", json={"size": 56, "pixels": [0]}).status_code == 422


def test_rejects_other_sites(tmp_path):
    with TestClient(create_app(fake_data, tmp_path)) as client:
        assert client.get("/", headers={"host": "evil.example"}).status_code == 400
        with pytest.raises(Exception):
            with client.websocket_connect("/ws", headers={"origin": "http://evil.example"}) as ws:
                ws.receive_json()


def test_training_stops_after_the_chosen_epochs(tmp_path):
    with TestClient(create_app(fake_data, tmp_path)) as client:
        with client.websocket_connect("/ws") as ws:
            ws.receive_json()
            ws.send_json({"type": "epochs", "value": 1})
            ws.send_json({"type": "start"})
            snap = next_snapshot(ws)
            while snap["step"] < snap["total_steps"]:
                snap = next_snapshot(ws)
            # 200 images in batches of 64 make 4 steps an epoch.
            assert (snap["step"], snap["total_steps"], snap["epoch"]) == (4, 4, 1)
            ws.send_json({"type": "step"})
            ws.send_json({"type": "probe", "value": 2})
            after = next_snapshot(ws)
            while after["index"] != 2:
                after = next_snapshot(ws)
            assert after["step"] == 4


def test_labels(tmp_path):
    with TestClient(create_app(fake_data, tmp_path)) as client:
        assert client.get("/api/labels").json() == fake_data()[2][1].tolist()
