"""Static plots of the trained model.  Example:  python -m viz.plots"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from data import mnist
from nn import build_cnn
from viz.snapshot import probe


def save(fig, out, name):
    fig.savefig(out / name, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print("wrote", out / name)


def show(ax, img, cmap="gray", **kw):
    ax.imshow(img, cmap=cmap, interpolation="nearest", **kw)
    ax.set_xticks([])
    ax.set_yticks([])


def filters(model, out):
    W = model.layers[0].params["W"][:, 0]
    limit = np.abs(W).max()
    fig, axes = plt.subplots(2, 4, figsize=(8, 4.4))
    for i, (ax, w) in enumerate(zip(axes.ravel(), W)):
        show(ax, w, "RdBu_r", vmin=-limit, vmax=limit)
        ax.set_title(f"filter {i}")
    fig.suptitle("First-layer filters (red positive, blue negative)")
    save(fig, out, "filters.png")


def feature_maps(model, image, out):
    maps, probs = probe(model, image)
    conv = [maps[0], maps[1]]
    fig, axes = plt.subplots(3, 8, figsize=(13, 5.4))
    for ax in axes.ravel():
        ax.axis("off")
    for row, (m, title) in enumerate(zip(conv, ("conv 1", "conv 2"))):
        for i in range(8):
            ax = axes[row, i]
            ax.axis("on")
            show(ax, m[i], "viridis")
            ax.set_title(f"{title} #{i}", fontsize=9)
    for i in range(8):
        ax = axes[2, i]
        ax.axis("on")
        show(ax, conv[1][8 + i], "viridis")
        ax.set_title(f"conv 2 #{8 + i}", fontsize=9)
    fig.suptitle(f"Feature maps, predicted {probs.argmax()} ({probs.max():.1%})")
    save(fig, out, "feature_maps.png")


def confusion(labels, pred, out):
    cm = np.zeros((10, 10), int)
    np.add.at(cm, (labels, pred), 1)
    off = cm.astype(float)
    np.fill_diagonal(off, 0)      # color only the mistakes, so they stand out
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    ax.imshow(off, cmap="Oranges")
    for i in range(10):
        for j in range(10):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=8)
    ax.set(xticks=range(10), yticks=range(10), xlabel="predicted", ylabel="true",
           title="Confusion matrix (test set)")
    save(fig, out, "confusion_matrix.png")


def mistakes(x, labels, probs, out):
    pred = probs.argmax(1)
    wrong = np.flatnonzero(pred != labels)
    # Worst = most confident and still wrong.
    worst = wrong[np.argsort(-probs[wrong, pred[wrong]])][:20]
    fig, axes = plt.subplots(4, 5, figsize=(9, 8))
    for ax in axes.ravel():
        ax.axis("off")
    for ax, i in zip(axes.ravel(), worst):
        ax.axis("on")
        show(ax, x[i, 0])
        ax.set_title(f"true {labels[i]}, said {pred[i]} ({probs[i, pred[i]]:.0%})", fontsize=9)
    fig.suptitle(f"Most confident mistakes ({len(wrong)} wrong of {len(labels)})")
    save(fig, out, "worst_mistakes.png")


def training(run, out):
    """Curves and filters over time, from the snapshots train.py saved."""
    path = run / "snapshots.jsonl"
    if not path.exists():
        print(f"no {path}; run train.py first to get the training plots")
        return
    snaps = [json.loads(line) for line in path.read_text().splitlines()]

    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.5))
    a.plot([s["step"] for s in snaps], [s["loss"] for s in snaps], lw=1)
    a.set(xlabel="step", ylabel="batch loss", yscale="log")
    b.plot([s["step"] for s in snaps], [s["val_acc"] for s in snaps], lw=1)
    b.set(xlabel="step", ylabel="validation accuracy (1,000 images)")
    save(fig, out, "training_curves.png")

    picks = [snaps[i] for i in np.unique(np.geomspace(1, len(snaps), 6).astype(int) - 1)]
    limit = max(np.abs(np.array(s["filters"])).max() for s in picks)
    fig, axes = plt.subplots(8, len(picks), figsize=(len(picks) * 1.2, 9.6), squeeze=False)
    for col, snap in enumerate(picks):
        for row, w in enumerate(np.array(snap["filters"])):
            show(axes[row, col], w, "RdBu_r", vmin=-limit, vmax=limit)
        axes[0, col].set_title(f"step {snap['step']}", fontsize=9)
    fig.suptitle("First-layer filters over time")
    save(fig, out, "filters_over_time.png")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="models/mnist_cnn.npz")
    ap.add_argument("--run-dir", default="runs/latest")
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--index", type=int, default=0, help="test image for feature maps")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    _, _, (x, y) = mnist.load()
    model = build_cnn().load(args.model)
    probs = model.predict_proba(x)
    print(f"test accuracy: {(probs.argmax(1) == y).mean():.4f}")
    filters(model, out)
    feature_maps(model, x[args.index], out)
    confusion(y, probs.argmax(1), out)
    mistakes(x, y, probs, out)
    training(Path(args.run_dir), out)


if __name__ == "__main__":
    main()
