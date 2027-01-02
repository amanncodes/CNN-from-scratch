"""Train on MNIST.  Example:  python train.py --epochs 8"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from data.sets import SETS
from nn import DEFAULT_LR, OPTIMIZERS, build_cnn
from viz import snapshot


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", choices=list(SETS), default="digits")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--optimizer", choices=list(OPTIMIZERS), default="adam")
    ap.add_argument("--lr", type=float, help="default depends on the optimizer")
    ap.add_argument("--lr-decay", type=float, default=0.75, help="multiply lr by this each epoch")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, help="use only this many training images")
    ap.add_argument("--batchnorm", action="store_true", help="add batch normalization")
    ap.add_argument("--dropout", type=float, default=0.0, help="dropout probability, e.g. 0.25")
    ap.add_argument("--out", help="default: models/mnist_cnn.npz")
    ap.add_argument("--run-dir", help="saved snapshots and metrics, default runs/latest")
    ap.add_argument("--snapshot-every", type=int, default=50)
    args = ap.parse_args()
    # A changed network gets its own files: the app expects the plain one.
    tag = ("_bn" if args.batchnorm else "") + ("_dropout" if args.dropout else "")
    stem = "mnist_cnn" if args.data == "digits" else "devanagari_cnn"
    folder = "runs" if args.data == "digits" else f"runs/{args.data}"
    args.out = args.out or f"models/{stem}{tag}.npz"
    args.run_dir = args.run_dir or f"{folder}/{tag[1:] or 'latest'}"

    (x, y), (x_val, y_val), (x_test, y_test) = SETS[args.data]["load"]()
    if args.limit:
        x, y = x[:args.limit], y[:args.limit]

    network = dict(SETS[args.data]["network"])
    if args.batchnorm:
        network["batchnorm"] = True
    if args.dropout:
        network["dropout"] = args.dropout
    model = build_cnn(seed=args.seed, **network)
    lr = args.lr or DEFAULT_LR[args.optimizer]
    opt = OPTIMIZERS[args.optimizer](model.layers, lr)
    rng = np.random.default_rng(args.seed)
    run = Path(args.run_dir)
    run.mkdir(parents=True, exist_ok=True)
    print(f"{model.num_params():,} parameters, {len(x):,} training images")

    history, step, start = [], 0, time.time()
    with open(run / "snapshots.jsonl", "w") as log:
        for epoch in range(1, args.epochs + 1):
            order = rng.permutation(len(x))
            losses = []
            for i in range(0, len(x), args.batch_size):
                idx = order[i:i + args.batch_size]
                loss, logits = model.loss_and_grads(x[idx], y[idx])
                opt.step()
                step += 1
                losses.append(loss)
                if step == 1 or step % args.snapshot_every == 0:
                    acc = float((logits.argmax(1) == y[idx]).mean())
                    snap = snapshot.take(model, step, epoch, loss, acc,
                                         model.accuracy(x_val[:1000], y_val[:1000]),
                                         x_test[0], y_test[0])
                    log.write(json.dumps(snap) + "\n")
            val = model.accuracy(x_val, y_val)
            history.append({"epoch": epoch, "loss": float(np.mean(losses)), "val_acc": val,
                            "lr": opt.lr, "seconds": time.time() - start})
            print(f"epoch {epoch}: loss {history[-1]['loss']:.4f}  val {val:.4f}  "
                  f"({history[-1]['seconds']:.0f}s)")
            opt.lr *= args.lr_decay

    test = model.accuracy(x_test, y_test)
    print(f"test accuracy: {test:.4f}")
    model.save(args.out)
    (run / "metrics.json").write_text(json.dumps({"history": history, "test_acc": test}, indent=2))
    print(f"saved {args.out} and {run}/")


if __name__ == "__main__":
    main()
