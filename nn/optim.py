"""SGD, momentum and Adam. Parameters are updated in place."""
import numpy as np


class Optimizer:
    def __init__(self, layers, lr):
        self.layers, self.lr = layers, lr

    def _items(self):
        for i, layer in enumerate(self.layers):
            for name, param in layer.params.items():
                yield (i, name), param, layer.grads[name]


class SGD(Optimizer):
    def step(self):
        for _, p, g in self._items():
            p -= self.lr * g


class Momentum(Optimizer):
    def __init__(self, layers, lr, beta=0.9):
        super().__init__(layers, lr)
        self.beta, self.v = beta, {}

    def step(self):
        for key, p, g in self._items():
            v = self.v.setdefault(key, np.zeros_like(p))
            v *= self.beta
            v += g
            p -= self.lr * v


class Adam(Optimizer):
    def __init__(self, layers, lr, beta1=0.9, beta2=0.999, eps=1e-8):
        super().__init__(layers, lr)
        self.beta1, self.beta2, self.eps = beta1, beta2, eps
        self.m, self.v, self.t = {}, {}, 0

    def step(self):
        self.t += 1
        for key, p, g in self._items():
            m = self.m.setdefault(key, np.zeros_like(p))
            v = self.v.setdefault(key, np.zeros_like(p))
            m *= self.beta1
            m += (1 - self.beta1) * g
            v *= self.beta2
            v += (1 - self.beta2) * g * g
            m_hat = m / (1 - self.beta1 ** self.t)   # bias correction
            v_hat = v / (1 - self.beta2 ** self.t)
            p -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)


OPTIMIZERS = {"sgd": SGD, "momentum": Momentum, "adam": Adam}
DEFAULT_LR = {"sgd": 0.1, "momentum": 0.02, "adam": 0.002}
