"""Layers with hand-written forward and backward passes.

Every layer follows the same contract:
    forward(x)     returns the output and caches what backward needs
    backward(dout) takes dL/d(output), stores parameter gradients in
                   self.grads and returns dL/d(input)

Images are shaped (N, C, H, W): batch, channels, height, width.
"""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def output_size(size, kernel, padding, stride):
    """floor((H + 2P - K) / S) + 1"""
    return (size + 2 * padding - kernel) // stride + 1


def _pad(x, p, value=0.0):
    if p == 0:
        return x
    return np.pad(x, ((0, 0), (0, 0), (p, p), (p, p)), constant_values=value)


def _windows(x, k, stride):
    """All k x k patches, shape (N, C, H_out, W_out, k, k). A view, no copy."""
    return sliding_window_view(x, (k, k), axis=(2, 3))[:, :, ::stride, ::stride]


class Layer:
    def __init__(self):
        self.params = {}
        self.grads = {}
        self.buffers = {}       # saved with the model, but not trained
        self.training = False   # Sequential.loss_and_grads switches this on

    def forward(self, x):
        raise NotImplementedError

    def backward(self, dout):
        raise NotImplementedError


class Conv2D(Layer):
    """Cross-correlation of every filter with the input, plus a bias.

    W has shape (filters, in_channels, K, K) and b has shape (filters,).
    """

    def __init__(self, in_channels, filters, kernel, stride=1, padding=0,
                 rng=None, dtype=np.float32):
        super().__init__()
        rng = rng or np.random.default_rng()
        self.k, self.stride, self.padding = kernel, stride, padding
        # He initialization: keeps the signal variance steady through ReLUs.
        std = np.sqrt(2.0 / (in_channels * kernel * kernel))
        shape = (filters, in_channels, kernel, kernel)
        self.params = {"W": (rng.standard_normal(shape) * std).astype(dtype),
                       "b": np.zeros(filters, dtype=dtype)}

    def forward(self, x):
        xp = _pad(x, self.padding)
        self.x_shape, self.xp_shape = x.shape, xp.shape
        self.windows = _windows(xp, self.k, self.stride)
        # Sum over input channels and both kernel axes.
        out = np.tensordot(self.windows, self.params["W"],
                           axes=([1, 4, 5], [1, 2, 3]))       # (N, H', W', F)
        return out.transpose(0, 3, 1, 2) + self.params["b"][None, :, None, None]

    def backward(self, dout):
        W, s = self.params["W"], self.stride
        # dL/dW: correlate the input patches with the output gradient.
        self.grads["W"] = np.tensordot(dout, self.windows,
                                       axes=([0, 2, 3], [0, 2, 3]))
        self.grads["b"] = dout.sum(axis=(0, 2, 3))

        # dL/dX: every output pixel sends its gradient back to the k x k
        # input pixels it read, weighted by the kernel. We loop over the
        # kernel positions only, which is small.
        h, w = dout.shape[2:]
        dxp = np.zeros(self.xp_shape, dtype=dout.dtype)
        for i in range(self.k):
            for j in range(self.k):
                g = np.tensordot(dout, W[:, :, i, j], axes=([1], [0]))
                dxp[:, :, i:i + s * h:s, j:j + s * w:s] += g.transpose(0, 3, 1, 2)
        p = self.padding
        return dxp[:, :, p:p + self.x_shape[2], p:p + self.x_shape[3]]


class Conv2DLoop(Conv2D):
    """The same operation written with plain loops.

    Far too slow for training, but easy to read. tests/ checks that it agrees
    with the vectorized Conv2D and benchmark.py times the two.
    """

    def forward(self, x):
        W, b, k, s = self.params["W"], self.params["b"], self.k, self.stride
        xp = _pad(x, self.padding)
        self.x_shape, self.xp = x.shape, xp
        n, _, H, Wd = x.shape
        h = output_size(H, k, self.padding, s)
        w = output_size(Wd, k, self.padding, s)
        out = np.zeros((n, W.shape[0], h, w), dtype=x.dtype)
        for m in range(n):
            for f in range(W.shape[0]):
                for i in range(h):
                    for j in range(w):
                        patch = xp[m, :, i * s:i * s + k, j * s:j * s + k]
                        out[m, f, i, j] = np.sum(patch * W[f]) + b[f]
        return out

    def backward(self, dout):
        W, k, s, p = self.params["W"], self.k, self.stride, self.padding
        dW = np.zeros_like(W)
        dxp = np.zeros_like(self.xp)
        n, F, h, w = dout.shape
        for m in range(n):
            for f in range(F):
                for i in range(h):
                    for j in range(w):
                        patch = self.xp[m, :, i * s:i * s + k, j * s:j * s + k]
                        dW[f] += dout[m, f, i, j] * patch
                        dxp[m, :, i * s:i * s + k, j * s:j * s + k] += dout[m, f, i, j] * W[f]
        self.grads = {"W": dW, "b": dout.sum(axis=(0, 2, 3))}
        return dxp[:, :, p:p + self.x_shape[2], p:p + self.x_shape[3]]


class MaxPool2D(Layer):
    """The gradient goes only to the input that won each window."""

    def __init__(self, kernel=2, stride=None, padding=0):
        super().__init__()
        self.k, self.stride, self.padding = kernel, stride or kernel, padding

    def forward(self, x):
        # Pad with -inf so that padding can never win.
        xp = _pad(x, self.padding, -np.inf)
        self.x_shape, self.xp_shape = x.shape, xp.shape
        win = _windows(xp, self.k, self.stride)
        flat = win.reshape(*win.shape[:4], -1)
        self.winner = flat.argmax(axis=-1)   # ties: the first position wins
        return np.take_along_axis(flat, self.winner[..., None], axis=-1)[..., 0]

    def backward(self, dout):
        k, s, p = self.k, self.stride, self.padding
        h, w = dout.shape[2:]
        dxp = np.zeros(self.xp_shape, dtype=dout.dtype)
        for i in range(k):
            for j in range(k):
                dxp[:, :, i:i + s * h:s, j:j + s * w:s] += dout * (self.winner == i * k + j)
        return dxp[:, :, p:p + self.x_shape[2], p:p + self.x_shape[3]]


class AvgPool2D(Layer):
    """The gradient is split equally across the window."""

    def __init__(self, kernel=2, stride=None, padding=0):
        super().__init__()
        self.k, self.stride, self.padding = kernel, stride or kernel, padding

    def forward(self, x):
        xp = _pad(x, self.padding)
        self.x_shape, self.xp_shape = x.shape, xp.shape
        return _windows(xp, self.k, self.stride).mean(axis=(-1, -2))

    def backward(self, dout):
        k, s, p = self.k, self.stride, self.padding
        h, w = dout.shape[2:]
        dxp = np.zeros(self.xp_shape, dtype=dout.dtype)
        share = dout / (k * k)
        for i in range(k):
            for j in range(k):
                dxp[:, :, i:i + s * h:s, j:j + s * w:s] += share
        return dxp[:, :, p:p + self.x_shape[2], p:p + self.x_shape[3]]


class ReLU(Layer):
    def forward(self, x):
        self.mask = x > 0
        out = x * self.mask
        if self.training:
            # Which channels or units fired anywhere in this training batch.
            self.fired = self.mask.any(axis=(0, 2, 3) if x.ndim == 4 else 0)
        return out

    def backward(self, dout):
        return dout * self.mask


class Flatten(Layer):
    def forward(self, x):
        self.shape = x.shape
        return x.reshape(x.shape[0], -1)

    def backward(self, dout):
        return dout.reshape(self.shape)


class Linear(Layer):
    def __init__(self, inputs, outputs, rng=None, dtype=np.float32):
        super().__init__()
        rng = rng or np.random.default_rng()
        std = np.sqrt(2.0 / inputs)
        self.params = {"W": (rng.standard_normal((inputs, outputs)) * std).astype(dtype),
                       "b": np.zeros(outputs, dtype=dtype)}

    def forward(self, x):
        self.x = x
        return x @ self.params["W"] + self.params["b"]

    def backward(self, dout):
        self.grads["W"] = self.x.T @ dout
        self.grads["b"] = dout.sum(axis=0)
        return dout @ self.params["W"].T


class BatchNorm(Layer):
    """Normalize each channel (4D input) or feature (2D input) over the batch,
    then scale by gamma and shift by beta, which are learned.

    Training uses the mean and variance of the batch and keeps a running
    average of them. Outside training the running average is used, so that
    the answer for one image does not depend on its neighbours.
    """

    def __init__(self, features, momentum=0.1, eps=1e-5, dtype=np.float32):
        super().__init__()
        self.momentum, self.eps = momentum, eps
        self.params = {"gamma": np.ones(features, dtype=dtype),
                       "beta": np.zeros(features, dtype=dtype)}
        self.buffers = {"mean": np.zeros(features, dtype=dtype),
                        "var": np.ones(features, dtype=dtype)}

    def forward(self, x):
        self.axes = (0, 2, 3) if x.ndim == 4 else (0,)
        shape = (1, -1, 1, 1) if x.ndim == 4 else (1, -1)
        gamma, beta = (self.params[k].reshape(shape) for k in ("gamma", "beta"))
        self.used_batch = self.training
        if self.training:
            mean, var = x.mean(axis=self.axes), x.var(axis=self.axes)
            n = x.size // x.shape[1]            # values per channel
            m = self.momentum
            self.buffers["mean"] *= 1 - m
            self.buffers["mean"] += m * mean
            self.buffers["var"] *= 1 - m
            self.buffers["var"] += m * var * n / max(n - 1, 1)   # unbiased
        else:
            mean, var = self.buffers["mean"], self.buffers["var"]
        self.std = np.sqrt(var + self.eps).reshape(shape)
        self.xhat = (x - mean.reshape(shape)) / self.std
        return gamma * self.xhat + beta

    def backward(self, dout):
        shape = self.std.shape
        self.grads["gamma"] = (dout * self.xhat).sum(axis=self.axes)
        self.grads["beta"] = dout.sum(axis=self.axes)
        d = dout * self.params["gamma"].reshape(shape)      # dL/dxhat
        if self.used_batch:
            # The mean and variance depend on x too.
            d = (d - d.mean(axis=self.axes, keepdims=True)
                 - self.xhat * (d * self.xhat).mean(axis=self.axes, keepdims=True))
        return d / self.std


class Dropout(Layer):
    """While training, zero each value with probability p and scale the rest
    by 1 / (1 - p). Outside training it does nothing."""

    def __init__(self, p=0.5, rng=None):
        super().__init__()
        if not 0 <= p < 1:
            raise ValueError("p must be in [0, 1)")
        self.p, self.rng = p, rng or np.random.default_rng()

    def forward(self, x):
        if not self.training or self.p == 0:
            self.mask = None
            return x
        keep = self.rng.random(x.shape) >= self.p
        self.mask = keep.astype(x.dtype) / (1 - self.p)
        return x * self.mask

    def backward(self, dout):
        return dout if self.mask is None else dout * self.mask
