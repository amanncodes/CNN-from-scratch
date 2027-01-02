"""Train with and without batch norm and dropout:  python compare.py

Every variant gets the same seeds, data order and learning rate schedule.
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from data import mnist
from nn import Adam, build_cnn

VARIANTS = {
    "plain": {},
    "batch norm": {"batchnorm": True},
    "dropout 0.25": {"dropout": 0.25},
    "both": {"batchnorm": True, "dropout": 0.25},
}


def run(options, seed, epochs, data, batch=64):
    (x, y), _, (x_test, y_test) = data
    model = build_cnn(seed=seed, **options)
    opt = Adam(model.layers, 0.002)
    rng = np.random.default_rng(seed)
    curve = []          # (step, test accuracy)
    step = 0
    for _ in range(epochs):
        order = rng.permutation(len(x))
        for i in range(0, len(x), batch):
            idx = order[i:i + batch]
            model.loss_and_grads(x[idx], y[idx])
            opt.step()
            step += 1
            if step in (50, 100, 200, 400):
                curve.append((step, model.accuracy(x_test, y_test)))
        curve.append((step, model.accuracy(x_test, y_test)))
        opt.lr *= 0.75
    return curve


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--out", default="outputs")
    args = ap.parse_args()
    data = mnist.load()
    results = {}
    for name, options in VARIANTS.items():
        results[name] = []
        for seed in range(args.seeds):
            curve = run(options, seed, args.epochs, data)
            results[name].append(curve)
            print(f"{name:13s} seed {seed}: after 100 steps {dict(curve)[100]:.4f}, "
                  f"final {curve[-1][1]:.4f}", flush=True)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "comparison.json").write_text(json.dumps(results))
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    print(f"\n{'variant':13s} {'100 steps':>10s} {'final mean':>11s} {'final range':>17s}")
    for name, curves in results.items():
        steps = [s for s, _ in curves[0]]
        acc = np.array([[a for _, a in c] for c in curves])
        for ax in axes:
            ax.plot(steps, acc.mean(0), marker=".", label=name)
        final = acc[:, -1]
        print(f"{name:13s} {acc.mean(0)[steps.index(100)]:10.2%} {final.mean():11.2%} "
              f"{final.min():8.2%} - {final.max():.2%}")
    axes[0].set(title="All of training", xlabel="step", ylabel="test accuracy", xscale="log")
    axes[1].set(title="Close up of the end", xlabel="step", ylim=(0.975, 0.992))
    axes[0].legend()
    fig.savefig(out / "bn_dropout.png", dpi=130, bbox_inches="tight")
    print("wrote", out / "bn_dropout.png")


if __name__ == "__main__":
    main()
