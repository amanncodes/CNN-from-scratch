"""Batch normalization and dropout."""
import numpy as np
import pytest

from nn import BatchNorm, Dropout, build_cnn
from nn.gradcheck import numerical_gradient, relative_error
from viz import snapshot


def rng():
    return np.random.default_rng(7)


def check(layer, x, before_forward=lambda: None):
    def forward():
        before_forward()
        return layer.forward(x)

    weights = rng().standard_normal(forward().shape)

    def loss():
        return float(np.sum(forward() * weights))

    forward()
    dx = layer.backward(weights)
    grads = {k: v.copy() for k, v in layer.grads.items()}
    assert relative_error(dx, numerical_gradient(loss, x)) < 1e-5
    for name, p in layer.params.items():
        assert relative_error(grads[name], numerical_gradient(loss, p)) < 1e-5, name


@pytest.mark.parametrize("training", [True, False])
@pytest.mark.parametrize("shape", [(4, 3, 5, 5), (6, 3)])
def test_batchnorm_gradients(training, shape):
    layer = BatchNorm(3, dtype=np.float64)
    layer.training = training
    r = rng()
    layer.params["gamma"][:] = r.random(3) + 0.5
    layer.params["beta"][:] = r.random(3)
    check(layer, r.standard_normal(shape) * 2 + 1)


def test_batchnorm_normalizes_the_batch():
    layer = BatchNorm(3, dtype=np.float64)
    layer.training = True
    out = layer.forward(rng().standard_normal((8, 3, 4, 4)) * 5 + 2)
    np.testing.assert_allclose(out.mean(axis=(0, 2, 3)), 0, atol=1e-9)
    np.testing.assert_allclose(out.std(axis=(0, 2, 3)), 1, atol=1e-3)


def test_dropout_gradient_with_a_fixed_mask():
    layer = Dropout(0.4)
    layer.training = True

    def same_mask():
        layer.rng = np.random.default_rng(1)

    check(layer, rng().standard_normal((5, 8)), same_mask)


def test_dropout_keeps_the_average_and_is_off_outside_training():
    x = np.ones((200, 500))
    layer = Dropout(0.25, rng=rng())
    assert (layer.forward(x) == x).all()
    layer.training = True
    out = layer.forward(x)
    assert abs((out == 0).mean() - 0.25) < 0.01
    assert abs(out.mean() - 1) < 0.01


def test_prediction_does_not_depend_on_the_rest_of_the_batch():
    model = build_cnn(batchnorm=True, dropout=0.5)
    x = rng().random((8, 1, 28, 28)).astype(np.float32)
    model.loss_and_grads(x, np.arange(8))
    assert not any(layer.training for layer in model.layers)
    np.testing.assert_allclose(model.forward(x)[:1], model.forward(x[:1]), rtol=1e-5)


def test_running_statistics_are_saved(tmp_path):
    a = build_cnn(seed=1, batchnorm=True)
    x = rng().random((8, 1, 28, 28)).astype(np.float32)
    a.loss_and_grads(x, np.arange(8))
    a.save(tmp_path / "m.npz")
    b = build_cnn(seed=2, batchnorm=True).load(tmp_path / "m.npz")
    np.testing.assert_allclose(a.forward(x), b.forward(x))
    assert a.num_params() == 6042


def test_dead_relus_come_from_the_training_batch():
    model = build_cnn(seed=1)
    x = rng().random((4, 1, 28, 28)).astype(np.float32)
    model.loss_and_grads(x, np.arange(4))
    before = snapshot.health(model)[1]
    model.forward(np.zeros_like(x))       # an evaluation pass in between
    assert snapshot.health(model)[1] == before


def test_batchnorm_matches_pytorch():
    torch = pytest.importorskip("torch")
    for shape, cls in (((4, 3, 5, 5), torch.nn.BatchNorm2d), ((6, 3), torch.nn.BatchNorm1d)):
        x = rng().standard_normal(shape)
        d = np.random.default_rng(1).standard_normal(shape)
        ours, theirs = BatchNorm(3, dtype=np.float64), cls(3).double()
        tx = torch.from_numpy(x.copy()).requires_grad_()
        ours.training = True
        out, tout = ours.forward(x), theirs(tx)
        dx = ours.backward(d)
        tout.backward(torch.from_numpy(d))
        np.testing.assert_allclose(out, tout.detach().numpy(), atol=1e-9)
        np.testing.assert_allclose(dx, tx.grad.numpy(), atol=1e-9)
        np.testing.assert_allclose(ours.grads["gamma"], theirs.weight.grad.numpy(), atol=1e-9)
        np.testing.assert_allclose(ours.grads["beta"], theirs.bias.grad.numpy(), atol=1e-9)
        np.testing.assert_allclose(ours.buffers["var"], theirs.running_var.numpy(), atol=1e-9)
        ours.training = False
        theirs.eval()
        np.testing.assert_allclose(ours.forward(x), theirs(tx).detach().numpy(), atol=1e-9)
