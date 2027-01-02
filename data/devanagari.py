"""Download and load the Devanagari Handwritten Character Dataset (DHCD).

92,000 images of 46 classes: 36 consonants, then the digits 0 to 9.
Acharya and Gyawali (2015), https://doi.org/10.24432/C5XS53, CC BY 4.0.
Fetched from the GitHub repository of one of its authors.

Run directly with:  python -m data.devanagari
"""
import hashlib
import urllib.request
from pathlib import Path

import numpy as np

RAW = Path(__file__).resolve().parent / "raw"
URL = ("https://raw.githubusercontent.com/Prasanna1991/DHCD_Dataset/"
       "619e83715cf07b7e1ce59742ea2ad324a745eafd/dataset/dataset.npz")
SHA256 = "80cabc06199be3e3fe5bc5970dc4a737a842acac60a6acc43356e3cffa4575ae"


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def download():
    path = RAW / "devanagari.npz"
    if path.exists() and _sha256(path) == SHA256:
        return path
    RAW.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(".part")
    print("downloading the Devanagari images (about 94 MB, first time only)")
    urllib.request.urlretrieve(URL, part)
    if _sha256(part) != SHA256:
        part.unlink()
        raise RuntimeError("The Devanagari download is damaged. Please try again.")
    part.replace(path)
    return path


def _prepare(images, labels, order):
    # The originals are 32x32 with an empty 2 pixel border.
    x = images[order, 2:30, 2:30].astype(np.float32)[:, None] / 255.0
    return x, labels[order].astype(np.int64) - 1


def load(val_size=3000):
    """Returns ((x_train, y_train), (x_val, y_val), (x_test, y_test)).

    Images are float32 in [0, 1], shaped (N, 1, 28, 28), with labels 0 to 45.
    The files are sorted by class, so both parts are shuffled with a fixed seed.
    """
    with np.load(download(), allow_pickle=False) as data:
        arrays = [data[f"arr_{i}"] for i in range(4)]
    rng = np.random.default_rng(0)
    (x, y), test = [_prepare(images, labels, rng.permutation(len(images)))
                    for images, labels in (arrays[:2], arrays[2:])]
    cut = len(x) - val_size
    return (x[:cut], y[:cut]), (x[cut:], y[cut:]), test


def load_test():
    """Only the test set, in the same order as load(), using far less memory."""
    with np.load(download(), allow_pickle=False) as data:
        train_size = len(data["arr_1"])
        images, labels = data["arr_2"], data["arr_3"]
    rng = np.random.default_rng(0)
    rng.permutation(train_size)          # load() shuffles the training set first
    return _prepare(images, labels, rng.permutation(len(images)))


if __name__ == "__main__":
    for split, (x, y) in zip(("train", "val", "test"), load()):
        print(split, x.shape, y.shape)
