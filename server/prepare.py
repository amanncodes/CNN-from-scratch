"""Get a hosted copy ready.  Run once, while building:  python -m server.prepare

Downloads both datasets, then works out the two slow results ahead of time, so
that a small free server never has to.
"""
import json
from pathlib import Path

import numpy as np

from data.sets import SETS, build
from viz.explain import maximize
from viz.snapshot import clean

CACHE = Path(__file__).resolve().parent.parent / "cache"


def wrong_answers(model, x, y):
    """Which test images the model gets wrong."""
    return np.flatnonzero(model.predict_proba(x).argmax(1) != y).tolist()


def favourite_pictures(model):
    """The picture that most excites each filter and each class."""
    counts = {"conv1": len(model.layers[0].params["W"]),
              "conv2": len(model.layers[3].params["W"]),
              "class": len(model.layers[-1].params["b"])}
    return clean({name: [maximize(model, name, i) for i in range(n)]
                  for name, n in counts.items()}, digits=3)


def main():
    CACHE.mkdir(exist_ok=True)
    for name, info in SETS.items():
        info["download"]()
        model = build(name).load(info["model"])
        result = {"mistakes": wrong_answers(model, *info["load_test"]()),
                  "maximize": favourite_pictures(model)}
        (CACHE / f"{name}.json").write_text(json.dumps(result, separators=(",", ":")))
        print(f"{name}: ready, {len(result['mistakes'])} test mistakes")


if __name__ == "__main__":
    main()
