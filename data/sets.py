"""The two scripts the project can learn, and what differs between them."""
from pathlib import Path

from data import devanagari, mnist
from data.preprocess import to_devanagari, to_mnist
from nn import build_cnn

MODELS = Path(__file__).resolve().parent.parent / "models"

SETS = {
    "digits": {
        "load": mnist.load, "load_test": mnist.load_test,
        "download": mnist.download, "prepare": to_mnist, "model": MODELS / "mnist_cnn.npz",
        "network": {},
    },
    "devanagari": {
        "load": devanagari.load, "load_test": devanagari.load_test,
        "download": devanagari.download, "prepare": to_devanagari,
        "model": MODELS / "devanagari_cnn.npz",
        # 46 shapes need more filters than 10 do.
        "network": {"filters": (16, 32), "classes": 46, "dropout": 0.25},
    },
}


def build(name, seed=0):
    return build_cnn(seed=seed, **SETS[name]["network"])
