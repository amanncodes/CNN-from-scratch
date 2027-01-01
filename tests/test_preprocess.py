import numpy as np

from data.preprocess import resize, to_mnist


def test_blank_canvas():
    assert to_mnist(np.zeros((280, 280))) is None


def test_fits_20_box_and_is_centered():
    img = np.zeros((280, 280))
    img[10:210, 20:60] = 1          # tall stroke in a corner
    out = to_mnist(img)
    rows, cols = np.nonzero(out > 0.05)
    assert out.shape == (28, 28)
    assert rows.max() - rows.min() + 1 == 20
    assert cols.max() - cols.min() + 1 <= 5
    ys, xs = np.indices(out.shape)
    assert abs((ys * out).sum() / out.sum() - 13.5) <= 0.5
    assert abs((xs * out).sum() / out.sum() - 13.5) <= 0.5


def test_resize_keeps_average():
    img = np.random.default_rng(0).random((37, 53))
    assert abs(resize(img, 20, 14).mean() - img.mean()) < 1e-9
