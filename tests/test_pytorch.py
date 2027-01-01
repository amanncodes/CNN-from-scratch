"""Cross-check outputs, gradients and optimizers against PyTorch (skipped if absent)."""
import numpy as np
import pytest

from nn import SGD, Adam, Momentum, build_cnn

torch = pytest.importorskip("torch")
nnt = torch.nn


def twin(model):
    net = nnt.Sequential(
        nnt.Conv2d(1, 8, 5), nnt.ReLU(), nnt.MaxPool2d(2),
        nnt.Conv2d(8, 16, 5), nnt.ReLU(), nnt.MaxPool2d(2),
        nnt.Flatten(), nnt.Linear(256, 10)).double()
    with torch.no_grad():
        for ours, theirs in zip(model.layers, net):
            if ours.params:
                W = ours.params["W"]
                theirs.weight.copy_(torch.from_numpy(W.T.copy() if W.ndim == 2 else W.copy()))
                theirs.bias.copy_(torch.from_numpy(ours.params["b"].copy()))
    return net


def batch():
    r = np.random.default_rng(0)
    return r.random((4, 1, 28, 28)), r.integers(0, 10, 4)


def compare(model, net, attr, tol=1e-9):
    for ours, theirs in zip(model.layers, net):
        if not ours.params:
            continue
        for name, t in (("W", theirs.weight), ("b", theirs.bias)):
            a = (ours.grads if attr == "grad" else ours.params)[name]
            b = (t.grad if attr == "grad" else t.detach()).numpy()
            np.testing.assert_allclose(a.T if a.ndim == 2 else a, b, atol=tol)


def test_outputs_and_gradients():
    x, y = batch()
    model = build_cnn(seed=3, dtype=np.float64)
    net = twin(model)
    loss, logits = model.loss_and_grads(x, y)
    out = net(torch.from_numpy(x))
    tloss = nnt.functional.cross_entropy(out, torch.from_numpy(y))
    tloss.backward()
    np.testing.assert_allclose(logits, out.detach().numpy(), atol=1e-9)
    assert abs(loss - tloss.item()) < 1e-9
    compare(model, net, "grad")


@pytest.mark.parametrize("ours,theirs", [
    (lambda l: SGD(l, 0.1), lambda p: torch.optim.SGD(p, lr=0.1)),
    (lambda l: Momentum(l, 0.05), lambda p: torch.optim.SGD(p, lr=0.05, momentum=0.9)),
    (lambda l: Adam(l, 0.01), lambda p: torch.optim.Adam(p, lr=0.01)),
])
def test_optimizers(ours, theirs):
    x, y = batch()
    model = build_cnn(seed=3, dtype=np.float64)
    net = twin(model)
    a, b = ours(model.layers), theirs(net.parameters())
    for _ in range(5):
        model.loss_and_grads(x, y)
        a.step()
        b.zero_grad()
        nnt.functional.cross_entropy(net(torch.from_numpy(x)), torch.from_numpy(y)).backward()
        b.step()
    compare(model, net, "param", 1e-7)
