import numpy as np
import pytest

from nn import build_cnn
from server.learn import conv_view, pool_view


@pytest.mark.parametrize("stride,padding", [(1, 0), (2, 1), (3, 2)])
def test_conv_view_matches_the_by_hand_sums(stride, padding):
    r = np.random.default_rng(0)
    image = r.random((1, 28, 28)).astype(np.float32)
    v = conv_view(build_cnn(seed=1), image, 3, 2, stride, padding)
    x, w = np.pad(np.array(v["x"]), padding), np.array(v["w"])
    y, dy = np.array(v["y"]), np.array(v["dy"])
    assert len(y) == (28 + 2 * padding - 5) // stride + 1
    dx, dw = np.zeros_like(x), np.zeros_like(w)
    for i in range(len(y)):
        for j in range(len(y)):
            cut = (slice(i * stride, i * stride + 5), slice(j * stride, j * stride + 5))
            assert abs(np.sum(x[cut] * w) + v["b"] - y[i, j]) < 1e-5
            dx[cut] += dy[i, j] * w
            dw += dy[i, j] * x[cut]
    end = len(x) - padding
    np.testing.assert_allclose(dx[padding:end, padding:end], v["dx"], atol=1e-4)
    np.testing.assert_allclose(dw, v["dw"], atol=1e-3)


def test_pool_view():
    x = [1, 3, 2, 0, 4, 8, 1, 5, 7, 2, 9, 6, 0, 5, 3, 4]
    v = pool_view(x, [1, 2, 3, 4])
    assert v["max"]["y"] == [[8, 5], [7, 9]]
    assert v["max"]["dx"] == [[0, 0, 0, 0], [0, 1, 0, 2], [3, 0, 4, 0], [0, 0, 0, 0]]
    assert v["avg"]["y"] == [[4, 2], [3.5, 5.5]]
    assert v["avg"]["dx"][0] == [0.25, 0.25, 0.5, 0.5]


def test_endpoints(tmp_path):
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    from server.app import create_app

    r = np.random.default_rng(0)
    split = (r.random((5, 1, 28, 28)).astype(np.float32), r.integers(0, 10, 5))
    with TestClient(create_app(lambda: (split, split, split), tmp_path)) as client:
        assert len(client.get("/api/learn/conv?filter=7").json()["y"]) == 24
        assert client.get("/api/learn/conv?filter=8").status_code == 422
        assert client.post("/api/learn/pool", json={"x": [0] * 3, "dy": [0] * 4}).status_code == 422
