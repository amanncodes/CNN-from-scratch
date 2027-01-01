"""One picture of the network's state, as plain JSON-friendly data."""
import math

import numpy as np

from nn import Conv2D, ReLU, softmax


def clean(value, digits=4):
    """Round floats and turn NaN/inf into None, which JSON can carry."""
    if isinstance(value, np.ndarray):
        value = value.tolist()
    if isinstance(value, (list, tuple)):
        return [clean(v, digits) for v in value]
    if isinstance(value, dict):
        return {k: clean(v, digits) for k, v in value.items()}
    if isinstance(value, (float, np.floating)):
        return round(float(value), digits) if math.isfinite(value) else None
    return value


def health(model):
    """Gradient size and dead-ReLU share, layer by layer.

    Call after a training step. A ReLU channel/unit counts as dead when it did
    not fire anywhere in the last batch.
    """
    grads, dead = [], []
    for i, layer in enumerate(model.layers):
        if "W" in layer.grads:
            name = "conv" if isinstance(layer, Conv2D) else "linear"
            grads.append({"layer": f"{name} {i}",
                          "size": float(np.abs(layer.grads["W"]).mean())})
        if isinstance(layer, ReLU) and hasattr(layer, "out"):
            axes = (0, 2, 3) if layer.out.ndim == 4 else (0,)
            fired = (layer.out > 0).any(axis=axes)
            dead.append({"layer": f"relu {i}", "share": float(1 - fired.mean())})
    return grads, dead


def probe(model, image):
    """Forward one image (1, 28, 28); return feature maps and probabilities."""
    x, maps = image[None], []
    for layer in model.layers:
        x = layer.forward(x)
        if isinstance(layer, ReLU):
            maps.append(x[0].copy())
    return maps, softmax(x)[0]


def take(model, step, epoch, loss, train_acc, val_acc, image, label, with_health=True):
    grads, dead = health(model) if with_health else ([], [])
    maps, probs = probe(model, image)   # runs after health: it overwrites caches
    return clean({
        "step": step, "epoch": epoch, "loss": loss,
        "train_acc": train_acc, "val_acc": val_acc,
        "filters": model.layers[0].params["W"][:, 0],
        "maps": maps, "image": image[0], "label": int(label),
        "probs": probs, "grads": grads, "dead": dead,
    })
