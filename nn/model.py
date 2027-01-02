"""A sequential network and the starting architecture from the project plan."""
from pathlib import Path

import numpy as np

from .layers import BatchNorm, Conv2D, Dropout, Flatten, Linear, MaxPool2D, ReLU
from .losses import softmax, softmax_cross_entropy


class Sequential:
    def __init__(self, layers):
        self.layers = layers

    def forward(self, x):
        for layer in self.layers:
            x = layer.forward(x)
        return x

    def backward(self, grad):
        for layer in reversed(self.layers):
            grad = layer.backward(grad)
        return grad

    def loss_and_grads(self, x, y):
        self.train_mode(True)
        try:
            logits = self.forward(x)
            loss, grad = softmax_cross_entropy(logits, y)
            self.backward(grad)
        finally:
            self.train_mode(False)
        return loss, logits

    def train_mode(self, on):
        for layer in self.layers:
            layer.training = on

    def predict_proba(self, x, batch=500):
        return np.concatenate([softmax(self.forward(x[i:i + batch]))
                               for i in range(0, len(x), batch)])

    def accuracy(self, x, y):
        return float((self.predict_proba(x).argmax(axis=1) == y).mean())

    def num_params(self):
        return sum(p.size for l in self.layers for p in l.params.values())

    def state(self):
        return {f"{i}.{name}": p.copy()
                for i, l in enumerate(self.layers)
                for name, p in {**l.params, **l.buffers}.items()}

    def load_state(self, state):
        for i, layer in enumerate(self.layers):
            for name, param in {**layer.params, **layer.buffers}.items():
                value = state[f"{i}.{name}"]
                if value.shape != param.shape:
                    raise ValueError(f"shape mismatch for layer {i} {name}")
                param[...] = value

    def save(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **self.state())

    def load(self, path):
        with np.load(path) as data:
            self.load_state(data)
        return self


def build_cnn(seed=0, dtype=np.float32, batchnorm=False, dropout=0.0,
              filters=(8, 16), classes=10):
    """5,994 parameters, or 6,042 with batch normalization.

    1x28x28 -> conv 8@5x5 -> 8x24x24 -> pool -> 8x12x12
            -> conv 16@5x5 -> 16x8x8 -> pool -> 16x4x4 -> linear 10

    batchnorm adds a BatchNorm after each convolution, and dropout adds
    Dropout before the linear layer. Both are off by default.
    """
    rng = np.random.default_rng(seed)
    layers = []
    first, second = filters
    for inputs, outputs in ((1, first), (first, second)):
        layers.append(Conv2D(inputs, outputs, 5, rng=rng, dtype=dtype))
        if batchnorm:
            layers.append(BatchNorm(outputs, dtype=dtype))
        layers += [ReLU(), MaxPool2D(2)]
    layers.append(Flatten())
    if dropout:
        # Its own generator, so that the weights start the same either way.
        layers.append(Dropout(dropout, rng=np.random.default_rng(seed + 1)))
    layers.append(Linear(second * 4 * 4, classes, rng=rng, dtype=dtype))
    return Sequential(layers)
