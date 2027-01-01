"""The network must be able to memorize 50 real images."""
from data import mnist
from nn import Adam, build_cnn


def test_overfits_50_images():
    (x, y), _, _ = mnist.load()
    x, y = x[:50], y[:50]
    model = build_cnn(seed=0)
    opt = Adam(model.layers, 0.01)
    for _ in range(150):
        loss, _ = model.loss_and_grads(x, y)
        opt.step()
    assert loss < 0.05
    assert model.accuracy(x, y) == 1.0


def test_save_and_load(tmp_path):
    a, b = build_cnn(seed=1), build_cnn(seed=2)
    a.save(tmp_path / "m.npz")
    b.load(tmp_path / "m.npz")
    for key, value in a.state().items():
        assert (b.state()[key] == value).all()
