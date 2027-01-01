import numpy as np
import pytest

from nn import build_cnn, softmax
from nn.gradcheck import numerical_gradient, relative_error
from viz.explain import maximize, occlusion, saliency


def image():
    return np.random.default_rng(0).random((1, 28, 28))


def test_saliency_matches_finite_differences():
    model, x = build_cnn(seed=1, dtype=np.float64), image()
    got = saliency(model, x, 3)
    for i, j in [(0, 0), (9, 14), (14, 14), (20, 7), (27, 27)]:
        pixel = x[0, i:i + 1, j:j + 1]
        num = numerical_gradient(lambda: float(model.forward(x[None])[0, 3]), pixel)
        assert relative_error(np.abs(num[0]), np.array([got[i, j]])) < 1e-4


def test_occlusion():
    model, x = build_cnn(seed=1), image().astype(np.float32)
    base, drops = occlusion(model, x, 2, patch=6)
    assert drops.shape == (23, 23)
    covered = x.copy()
    covered[:, 4:10, 5:11] = 0
    assert abs(base - softmax(model.forward(covered[None]))[0, 2] - drops[4, 5]) < 1e-6


def test_best_input_for_a_conv1_filter_is_its_positive_weights():
    # A conv1 neuron is a weighted sum of pixels in [0, 1], so the best input
    # is white where the weight is positive and black where it is negative.
    model = build_cnn(seed=1)
    for f in range(8):
        got = maximize(model, "conv1", f, steps=2000, decay=0.0)
        weights = model.layers[0].params["W"][f, 0]
        clear = np.abs(weights) > 0.05 * np.abs(weights).max()
        np.testing.assert_allclose(got[clear], (weights > 0)[clear], atol=1e-6)


@pytest.mark.parametrize("layer,shape", [("conv1", (5, 5)), ("conv2", (14, 14)), ("class", (28, 28))])
def test_maximize_shapes(layer, shape):
    assert maximize(build_cnn(), layer, 0, steps=3).shape == shape


def test_conv2_patch_is_the_receptive_field():
    # Changing pixels inside the 14x14 patch can move the neuron; outside cannot.
    model = build_cnn(seed=1)
    base = image().astype(np.float32)[None]

    def neuron(x):
        for layer in model.layers[:4]:
            x = layer.forward(x)
        return x[0, :, 4, 4]

    outside = 1 - base
    outside[..., 8:22, 8:22] = base[..., 8:22, 8:22]
    np.testing.assert_allclose(neuron(outside), neuron(base), atol=1e-6)
