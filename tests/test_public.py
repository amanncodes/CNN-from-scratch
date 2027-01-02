"""The hosted copy: nothing can be trained, and results come ready made."""
import json

import numpy as np
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient

from data import devanagari
from server.app import create_app
from server.record import record
from tests.test_server import fake_data


def public(tmp_path, **extra):
    return TestClient(create_app(fake_data, tmp_path, public=True, cache_root=tmp_path,
                                 load_test=lambda: fake_data()[2],
                                 hosts=["demo.onrender.com"], **extra))


def test_config_and_hosts(tmp_path):
    with public(tmp_path) as client:
        assert client.get("/api/config").json() == {"public": True}
        assert client.get("/", headers={"host": "demo.onrender.com"}).status_code == 200
        assert client.get("/", headers={"host": "evil.example"}).status_code == 400


def test_no_live_training(tmp_path):
    with public(tmp_path) as client:
        with pytest.raises(Exception):
            with client.websocket_connect("/ws") as ws:
                ws.receive_json()
        trainer = client.app.state.trainers["digits"]
        img = np.zeros((56, 56))
        img[8:48, 26:30] = 1
        out = client.post("/api/predict", json={
            "size": 56, "pixels": img.ravel().tolist(), "source": "live"}).json()
        # Asking for the live network still gets the trained one.
        assert int(np.argmax(out["probs"])) == 1
        assert trainer.thread is None


def test_uses_prepared_results(tmp_path):
    (tmp_path / "digits.json").write_text(json.dumps({"mistakes": [3, 5], "maximize": {}}))
    with public(tmp_path) as client:
        assert client.get("/api/mistakes").json() == [3, 5]


def test_record(tmp_path):
    frames = record(fake_data, __import__("nn").build_cnn, epochs=2, moments=5)
    steps = [f["step"] for f in frames]
    assert steps[0] == 0 and steps[-1] == frames[-1]["total_steps"] == 8
    assert steps == sorted(set(steps))


@pytest.mark.skipif(not (devanagari.RAW / "devanagari.npz").exists(),
                    reason="the Devanagari images are not downloaded")
def test_load_test_matches_load():
    for full, short in zip(devanagari.load()[2], devanagari.load_test()):
        np.testing.assert_array_equal(full, short)
