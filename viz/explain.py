"""Which pixels drove a decision, and what each neuron looks for.

Training asks how the loss changes with the weights. Here the weights stay
fixed and we ask how one output changes with the input pixels.
"""
import numpy as np

from nn import softmax

# name: (index of the conv layer, receptive field in input pixels)
CONV = {"conv1": (0, 5), "conv2": (3, 14)}


def input_gradient(model, x, last, output_grad):
    """Forward x through layers[0..last], then send output_grad back to x."""
    out = x
    for layer in model.layers[:last + 1]:
        out = layer.forward(out)
    grad = output_grad(out)
    for layer in reversed(model.layers[:last + 1]):
        grad = layer.backward(grad)
    return grad


def saliency(model, image, target):
    """|d score(target) / d pixel| for one image (1, 28, 28)."""
    def one_hot(logits):
        g = np.zeros_like(logits)
        g[:, target] = 1
        return g

    return np.abs(input_gradient(model, image[None], len(model.layers) - 1, one_hot))[0, 0]


def occlusion(model, image, target, patch=6):
    """Cover one square at a time and record how far p(target) falls.

    Returns (probability uncovered, map of drops). drops[i, j] is for the
    square whose top left corner is pixel (i, j).
    """
    base = float(softmax(model.forward(image[None]))[0, target])
    n = image.shape[-1] - patch + 1
    batch = np.repeat(image[None], n * n, axis=0)
    for k in range(n * n):
        i, j = divmod(k, n)
        batch[k, :, i:i + patch, j:j + patch] = 0
    return base, (base - model.predict_proba(batch)[:, target]).reshape(n, n)


def maximize(model, layer, index, steps=60, step_size=0.1, decay=0.01, seed=0):
    """Gradient ascent on the pixels, kept between 0 and 1.

    For a conv filter we maximize its center neuron, before the ReLU so that
    the gradient is never blocked, and return only the pixels that neuron sees.
    For layer "class" we maximize the score of digit `index`.
    """
    last = len(model.layers) - 1 if layer == "class" else CONV[layer][0]

    def pick(out):
        g = np.zeros_like(out)
        if layer == "class":
            g[0, index] = 1
        else:
            g[0, index, out.shape[2] // 2, out.shape[3] // 2] = 1
        return g

    rng = np.random.default_rng(seed)
    x = (0.5 + 0.05 * rng.standard_normal((1, 1, 28, 28))).astype(np.float32)
    for _ in range(steps):
        g = input_gradient(model, x, last, pick)
        # Scale by the largest value so that the step size means the same
        # thing for every neuron. Decay pulls unimportant pixels towards black.
        x = np.clip((1 - decay) * x + step_size * g / (np.abs(g).max() + 1e-12), 0, 1)

    if layer == "class":
        return x[0, 0]
    # Find the pixels the neuron sees: exactly those with a gradient path.
    field = CONV[layer][1]
    side = model.layers[0].forward(x).shape[-1]
    if layer == "conv2":
        side = side // 2 - 4            # after pooling, then a 5x5 convolution
    stride = 1 if layer == "conv1" else 2
    start = (side // 2) * stride
    return x[0, 0, start:start + field, start:start + field]
