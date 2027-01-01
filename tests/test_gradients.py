"""Finite-difference checks for every layer, in float64."""
import numpy as np
import pytest

from nn import (AvgPool2D, Conv2D, Conv2DLoop, Flatten, Linear, MaxPool2D, ReLU,
                build_cnn, output_size, softmax_cross_entropy)
from nn.gradcheck import numerical_gradient, relative_error

TOL = 1e-5


def rng():
    return np.random.default_rng(42)


def check(layer, x):
    out = layer.forward(x)
    weights = rng().standard_normal(out.shape)   # a random scalar loss

    def loss():
        return float(np.sum(layer.forward(x) * weights))

    layer.forward(x)
    dx = layer.backward(weights)
    grads = {k: v.copy() for k, v in layer.grads.items()}
    assert relative_error(dx, numerical_gradient(loss, x)) < TOL
    for name, param in layer.params.items():
        assert relative_error(grads[name], numerical_gradient(loss, param)) < TOL, name


@pytest.mark.parametrize("stride,padding", [(1, 0), (2, 0), (1, 2), (2, 1), (3, 1)])
@pytest.mark.parametrize("cls", [Conv2D, Conv2DLoop])
def test_conv(cls, stride, padding):
    check(cls(2, 3, 3, stride, padding, rng=rng(), dtype=np.float64),
          rng().standard_normal((2, 2, 7, 6)))


@pytest.mark.parametrize("cls", [MaxPool2D, AvgPool2D])
@pytest.mark.parametrize("kernel,stride,padding", [(2, 2, 0), (3, 2, 1), (3, 1, 0)])
def test_pool(cls, kernel, stride, padding):
    check(cls(kernel, stride, padding), rng().standard_normal((2, 3, 7, 7)))


def test_relu():
    check(ReLU(), rng().standard_normal((3, 4, 5, 5)))


def test_flatten():
    check(Flatten(), rng().standard_normal((3, 2, 4, 4)))


def test_linear():
    check(Linear(6, 4, rng=rng(), dtype=np.float64), rng().standard_normal((5, 6)))


def test_softmax_cross_entropy():
    logits, labels = rng().standard_normal((5, 4)), np.array([0, 3, 1, 1, 2])
    _, grad = softmax_cross_entropy(logits, labels)
    num = numerical_gradient(lambda: softmax_cross_entropy(logits, labels)[0], logits)
    assert relative_error(grad, num) < TOL


def test_softmax_is_stable_with_huge_logits():
    loss, grad = softmax_cross_entropy(np.array([[1e4, -1e4]]), np.array([1]))
    assert np.isfinite(loss) and np.isfinite(grad).all()


def test_whole_network():
    model = build_cnn(seed=1, dtype=np.float64)
    r = rng()
    x, y = r.random((2, 1, 28, 28)), np.array([3, 7])
    model.loss_and_grads(x, y)
    for layer in model.layers:
        for name, p in layer.params.items():
            analytic = layer.grads[name].copy().ravel()
            flat = p.reshape(-1)          # a view, so edits reach the model
            for i in r.choice(flat.size, min(10, flat.size), replace=False):
                one = flat[i:i + 1]
                num = numerical_gradient(
                    lambda: softmax_cross_entropy(model.forward(x), y)[0], one, 1e-6)
                assert abs(num[0] - analytic[i]) < 1e-6


def test_loop_matches_vectorized():
    x = rng().standard_normal((2, 2, 8, 8))
    a = Conv2D(2, 3, 3, 2, 1, rng=rng(), dtype=np.float64)
    b = Conv2DLoop(2, 3, 3, 2, 1, rng=rng(), dtype=np.float64)
    out = a.forward(x)
    np.testing.assert_allclose(out, b.forward(x))
    np.testing.assert_allclose(a.backward(out), b.backward(out))
    np.testing.assert_allclose(a.grads["W"], b.grads["W"])


def test_architecture_matches_plan():
    model = build_cnn()
    assert model.num_params() == 5994
    x, shapes = np.zeros((1, 1, 28, 28), np.float32), []
    for layer in model.layers:
        x = layer.forward(x)
        shapes.append(x.shape[1:])
    assert shapes[0] == (8, 24, 24) and shapes[2] == (8, 12, 12)
    assert shapes[3] == (16, 8, 8) and shapes[5] == (16, 4, 4) and shapes[-1] == (10,)
    assert output_size(28, 5, 0, 1) == 24


def test_plan_formulas():
    """dL/dW = X * dL/dY  and  dL/dX = pad_(K-1)(dL/dY) * rot180(W),
    where * is cross-correlation (one channel, stride 1, no padding)."""
    r = rng()
    x, dy = r.standard_normal((1, 1, 6, 6)), r.standard_normal((1, 1, 4, 4))
    layer = Conv2D(1, 1, 3, rng=r, dtype=np.float64)
    layer.forward(x)
    dx = layer.backward(dy)

    def xcorr(a, k):
        h, w = a.shape[0] - k.shape[0] + 1, a.shape[1] - k.shape[1] + 1
        return np.array([[np.sum(a[i:i + k.shape[0], j:j + k.shape[1]] * k)
                          for j in range(w)] for i in range(h)])

    W = layer.params["W"][0, 0]
    np.testing.assert_allclose(layer.grads["W"][0, 0], xcorr(x[0, 0], dy[0, 0]))
    np.testing.assert_allclose(dx[0, 0], xcorr(np.pad(dy[0, 0], 2), np.rot90(W, 2)))
