import numpy as np
import pytest

from data.preprocess import to_devanagari
from data.sets import SETS, build


def test_drawing_fills_the_square():
    img = np.zeros((280, 280))
    img[40:200, 60:180] = 1
    out = to_devanagari(img)
    assert out.shape == (28, 28) and out.min() > 0.99


def test_a_single_line_is_not_stretched_into_a_block():
    img = np.zeros((280, 280))
    img[20:260, 130:150] = 1
    out = to_devanagari(img)
    assert (out[:, :9] == 0).all() and out[:, 14].min() > 0.9
    assert to_devanagari(np.zeros((280, 280))) is None


def test_network_has_46_answers():
    model = build("devanagari")
    assert model.forward(np.zeros((2, 1, 28, 28), np.float32)).shape == (2, 46)
    assert model.num_params() == 36846


def test_saved_model_reads_the_test_images():
    from data import devanagari

    if not (devanagari.RAW / "devanagari.npz").exists():
        pytest.skip("run python -m data.devanagari to download the images")
    _, _, (x, y) = devanagari.load()
    assert x.shape == (13800, 1, 28, 28) and np.bincount(y).tolist() == [300] * 46
    model = build("devanagari").load(SETS["devanagari"]["model"])
    assert model.accuracy(x[:1000], y[:1000]) > 0.9


def test_the_two_scripts_are_kept_apart(tmp_path):
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    from server.app import create_app

    r = np.random.default_rng(0)

    def fake(classes):
        split = (r.random((70, 1, 28, 28)).astype(np.float32), r.integers(0, classes, 70))
        return lambda: (split, split, split)

    app = create_app(fake(10), tmp_path, load_devanagari=fake(46))
    with TestClient(app) as client:
        assert max(client.get("/api/labels?script=devanagari").json()) > 9
        assert max(client.get("/api/labels").json()) < 10
        assert client.get("/api/labels?script=latin").status_code == 422
        with client.websocket_connect("/ws?script=devanagari") as ws:
            ws.receive_json()
            ws.send_json({"type": "step"})
            msg = ws.receive_json()
            while msg["type"] != "snapshot":
                msg = ws.receive_json()
            assert len(msg["snapshot"]["probs"]) == 46
        assert client.get("/api/runs?script=devanagari").json()
        assert client.get("/api/runs").json() == []
