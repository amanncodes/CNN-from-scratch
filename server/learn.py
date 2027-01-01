"""Numbers behind the Learn tab, computed with the same layers used in training."""
import numpy as np

from nn import AvgPool2D, Conv2D, MaxPool2D
from viz.snapshot import clean


def conv_view(model, image, label, index, stride=1, padding=0):
    """One first-layer filter over one image, forward and backward.

    The upstream gradient dL/dY is taken with L = the score of the true digit,
    for the trained network at stride 1 and no padding. With any other stride
    or padding the output has a different shape, so we use L = sum(Y * Y) / 2,
    whose gradient is simply Y.
    """
    first = model.layers[0]
    W, b = first.params["W"][index:index + 1], first.params["b"][index:index + 1]
    layer = Conv2D(1, 1, W.shape[-1], stride, padding, dtype=np.float64)
    layer.params["W"][...] = W
    layer.params["b"][...] = b
    x = image[None].astype(np.float64)
    y = layer.forward(x)

    if stride == 1 and padding == 0:
        out = image[None]
        for l in model.layers:
            out = l.forward(out)
        grad = np.zeros_like(out)
        grad[0, label] = 1
        for l in reversed(model.layers[1:]):
            grad = l.backward(grad)
        dy = grad[:, index:index + 1].astype(np.float64)
        loss = f"score of the digit {label}"
    else:
        dy, loss = y, "sum(Y * Y) / 2"
    dx = layer.backward(dy)

    return clean({"x": x[0, 0], "w": layer.params["W"][0, 0], "b": float(b[0]),
                  "y": y[0, 0], "dy": dy[0, 0], "dx": dx[0, 0],
                  "dw": layer.grads["W"][0, 0], "loss": loss,
                  "label": int(label), "stride": stride, "padding": padding}, digits=8)


def pool_view(x, dy):
    """Max and average pooling (2x2, stride 2) of one 4x4 grid."""
    x = np.array(x, dtype=np.float64).reshape(1, 1, 4, 4)
    dy = np.array(dy, dtype=np.float64).reshape(1, 1, 2, 2)
    result = {}
    for name, layer in (("max", MaxPool2D(2)), ("avg", AvgPool2D(2))):
        y = layer.forward(x)
        result[name] = {"y": y[0, 0], "dx": layer.backward(dy)[0, 0]}
    return clean(result)
