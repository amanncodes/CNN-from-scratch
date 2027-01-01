"""Time the loop convolution against the vectorized one:  python benchmark.py"""
import time

import numpy as np

from nn import Conv2D, Conv2DLoop


def timed(fn, repeats):
    best = float("inf")
    for _ in range(repeats):
        t = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - t)
    return best * 1000


x = np.random.default_rng(0).random((16, 1, 28, 28), dtype=np.float32)
print("batch of 16 images, 8 filters of 5x5 (best time in ms)")
results = {}
for cls in (Conv2DLoop, Conv2D):
    layer = cls(1, 8, 5, rng=np.random.default_rng(1))
    out = layer.forward(x)
    d = np.ones_like(out)
    reps = 3 if cls is Conv2DLoop else 50
    results[cls] = (timed(lambda: layer.forward(x), reps), timed(lambda: layer.backward(d), reps))
    print(f"{cls.__name__:12s} forward {results[cls][0]:9.2f}   backward {results[cls][1]:9.2f}")
f, b = (results[Conv2DLoop][i] / results[Conv2D][i] for i in (0, 1))
print(f"speed-up     forward {f:8.0f}x   backward {b:8.0f}x")
