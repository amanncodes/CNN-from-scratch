"""Download and load MNIST.  Run directly with:  python -m data.mnist"""
import gzip
import hashlib
import struct
import urllib.request
from pathlib import Path

import numpy as np

RAW = Path(__file__).resolve().parent / "raw"
MIRRORS = [
    "https://storage.googleapis.com/cvdf-datasets/mnist/",
    "https://raw.githubusercontent.com/fgnt/mnist/master/",
]
FILES = {   # name: MD5 of the official file
    "train-images-idx3-ubyte.gz": "f68b3c2dcbeaaa9fbdd348bbdeb94873",
    "train-labels-idx1-ubyte.gz": "d53e105ee54ea40749a09fcbcd1e9432",
    "t10k-images-idx3-ubyte.gz": "9fb629c4189551a2d022fa330f9573f3",
    "t10k-labels-idx1-ubyte.gz": "ec29112dd5afa0611ce80d1b7f02629c",
}


def _valid(path, md5):
    return path.exists() and hashlib.md5(path.read_bytes()).hexdigest() == md5


def download():
    RAW.mkdir(parents=True, exist_ok=True)
    for name, md5 in FILES.items():
        path = RAW / name
        if _valid(path, md5):
            continue
        errors = []
        for mirror in MIRRORS:
            try:
                print(f"downloading {name} from {mirror}")
                with urllib.request.urlopen(mirror + name, timeout=60) as r:
                    path.write_bytes(r.read())
                if _valid(path, md5):
                    break
                errors.append(f"{mirror}: checksum mismatch")
            except OSError as exc:
                errors.append(f"{mirror}: {exc}")
        else:
            raise RuntimeError(
                f"Could not download {name}:\n  " + "\n  ".join(errors)
                + f"\nDownload it by hand and put it in {RAW}")


def _read_idx(path):
    with gzip.open(path, "rb") as f:
        buf = f.read()
    ndim = buf[3]
    shape = struct.unpack(">" + "I" * ndim, buf[4:4 + 4 * ndim])
    return np.frombuffer(buf, np.uint8, offset=4 + 4 * ndim).reshape(shape)


def load_test():
    """Only the test images and labels, prepared as load() prepares them."""
    download()
    x, y = [_read_idx(RAW / name) for name in list(FILES)[2:]]
    return x.astype(np.float32)[:, None] / 255.0, y.astype(np.int64)


def load(val_size=5000):
    """Returns ((x_train, y_train), (x_val, y_val), (x_test, y_test)).

    Images are float32 in [0, 1], shaped (N, 1, 28, 28). The validation set is
    the last val_size training images, so the test set stays untouched.
    """
    download()
    arrays = [_read_idx(RAW / name) for name in FILES]
    x, y, x_test, y_test = arrays
    x = x.astype(np.float32)[:, None] / 255.0
    x_test = x_test.astype(np.float32)[:, None] / 255.0
    y, y_test = y.astype(np.int64), y_test.astype(np.int64)
    cut = len(x) - val_size
    return (x[:cut], y[:cut]), (x[cut:], y[cut:]), (x_test, y_test)


if __name__ == "__main__":
    for split, (x, y) in zip(("train", "val", "test"), load()):
        print(split, x.shape, y.shape)
