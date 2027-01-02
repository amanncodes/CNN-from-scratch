"""Record one training run, for the public website to play back.

    python -m server.record --data digits
    python -m server.record --data devanagari

A small free server is too slow to train while people watch, and visitors would
reset each other's network. So the hosted site plays this recording instead.
The frames are the same snapshots the live dashboard shows.
"""
import argparse
import gzip
import json
import tempfile
from pathlib import Path

import numpy as np

from data.sets import SETS, build
from server.trainer import Trainer
from viz.snapshot import clean

FOLDER = Path(__file__).resolve().parent.parent / "recordings"
EPOCHS = {"digits": 10, "devanagari": 16}


def record(load_data, make_model, epochs, moments=60):
    """Train, keeping a snapshot at steps that are close together early on,
    when the network changes fastest, and further apart later."""
    with tempfile.TemporaryDirectory() as scratch:
        trainer = Trainer(load_data, scratch, build=make_model)
        trainer.data, trainer.epochs = load_data(), epochs
        trainer.steps_per_epoch = -(-len(trainer.data[0][0]) // trainer.batch_size)
        total = trainer.total_steps()
        keep = {int(s) for s in np.round(np.geomspace(1, total, moments))}
        trainer._publish()                          # before any training
        frames = [trainer.latest]
        for step in range(1, total + 1):
            trainer._train_one()
            if step in keep:
                trainer._publish()
                frames.append(trainer.latest)
                print(f"step {step}/{total}  accuracy {trainer.val_acc:.1%}", flush=True)
    return clean(frames, digits=3)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", choices=list(SETS), default="digits")
    args = ap.parse_args()
    frames = record(SETS[args.data]["load"], lambda seed=0: build(args.data, seed),
                    EPOCHS[args.data])
    FOLDER.mkdir(exist_ok=True)
    path = FOLDER / f"{args.data}.json.gz"
    text = json.dumps(frames, separators=(",", ":"))
    path.write_bytes(gzip.compress(text.encode(), mtime=0))
    print(f"wrote {path} ({path.stat().st_size // 1024} KB, {len(frames)} moments)")


if __name__ == "__main__":
    main()
