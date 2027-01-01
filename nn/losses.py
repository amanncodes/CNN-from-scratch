"""Softmax and cross-entropy, combined for numerical stability."""
import numpy as np


def softmax(logits):
    z = logits - logits.max(axis=1, keepdims=True)   # avoids overflow in exp
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def softmax_cross_entropy(logits, labels):
    """Returns (mean loss, dL/dlogits).

    The gradient is (probabilities - one-hot label), divided by the batch size.
    """
    n = logits.shape[0]
    z = logits - logits.max(axis=1, keepdims=True)
    log_p = z - np.log(np.exp(z).sum(axis=1, keepdims=True))
    loss = -log_p[np.arange(n), labels].mean()
    grad = np.exp(log_p)
    grad[np.arange(n), labels] -= 1
    return float(loss), grad / n
