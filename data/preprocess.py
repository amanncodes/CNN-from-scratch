"""Prepare a hand drawing the way MNIST was prepared.

Crop to the ink, fit into a 20x20 box keeping the aspect ratio, then place it
in 28x28 so that its center of mass is in the middle.
"""
import numpy as np


def _area_matrix(old, new):
    """(new, old) weights: how much of each old pixel falls in each new pixel."""
    scale = old / new
    start = np.arange(new)[:, None] * scale
    left = np.arange(old)[None, :]
    overlap = np.minimum(start + scale, left + 1) - np.maximum(start, left)
    return np.clip(overlap, 0, None) / scale


def resize(img, h, w):
    return _area_matrix(img.shape[0], h) @ img @ _area_matrix(img.shape[1], w).T


def to_mnist(img, threshold=0.05):
    """img: 2D array in [0, 1], white ink (1) on black (0).

    Returns a 28x28 float32 image, or None if nothing was drawn.
    """
    rows = np.flatnonzero((img > threshold).any(axis=1))
    cols = np.flatnonzero((img > threshold).any(axis=0))
    if rows.size == 0:
        return None
    crop = img[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]
    scale = 20 / max(crop.shape)
    h = max(1, round(crop.shape[0] * scale))
    w = max(1, round(crop.shape[1] * scale))
    small = resize(crop, h, w)
    peak = small.max()
    if peak > 0:
        small = small / peak    # MNIST strokes reach full brightness

    ys, xs = np.indices(small.shape)
    mass = small.sum()
    cy, cx = (ys * small).sum() / mass, (xs * small).sum() / mass
    top = int(np.clip(round(float(13.5 - cy)), 0, 28 - h))
    left = int(np.clip(round(float(13.5 - cx)), 0, 28 - w))
    out = np.zeros((28, 28), dtype=np.float32)
    out[top:top + h, left:left + w] = small
    return out


def to_devanagari(img, threshold=0.05):
    """Prepare a drawing like DHCD: the ink fills the whole 28x28 square.

    img: 2D array in [0, 1]. Returns None if nothing was drawn.
    """
    rows = np.flatnonzero((img > threshold).any(axis=1))
    cols = np.flatnonzero((img > threshold).any(axis=0))
    if rows.size == 0:
        return None
    crop = img[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]
    h, w = crop.shape
    # A lone line or dot must not be stretched into a block.
    side = max(h, w)
    h2, w2 = max(h, side // 3), max(w, side // 3)
    canvas = np.zeros((h2, w2))
    canvas[(h2 - h) // 2:(h2 - h) // 2 + h, (w2 - w) // 2:(w2 - w) // 2 + w] = crop
    return resize(canvas, 28, 28).astype(np.float32)
