# CNN from scratch

A convolutional neural network written in NumPy only, with every forward and
backward pass done by hand, a live training dashboard and a draw-a-digit demo.

**98.78% test accuracy on MNIST** with 5,994 parameters (10 epochs, seed 0,
about 3 minutes on a 2-core machine).

## Quick start

Needs Python 3.10 or newer.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m server.app             # then open http://127.0.0.1:8000
```

The first run downloads MNIST (about 11 MB). A trained model is included, so
the drawing canvas works straight away.

## Commands

| Command | What it does |
|---|---|
| `python -m server.app` | Live dashboard, drawing canvas, Learn and Explain tabs |
| `python train.py` | Train and save `models/mnist_cnn.npz` (replaces the included one) |
| `python -m viz.plots` | Static plots into `outputs/` (run `train.py` first for the time plots) |
| `python benchmark.py` | Loop convolution against vectorized |
| `pip install -r requirements-dev.txt` then `pytest` | All tests |

## Network

| Layer | Output shape | Parameters |
|---|---|---|
| Input | 1 x 28 x 28 | |
| Conv, 8 filters 5x5, ReLU | 8 x 24 x 24 | 208 |
| Max pool 2x2 | 8 x 12 x 12 | |
| Conv, 16 filters 5x5, ReLU | 16 x 8 x 8 | 3,216 |
| Max pool 2x2 | 16 x 4 x 4 | |
| Flatten, Linear | 10 | 2,570 |

## The gradients

Output size of a convolution or pooling layer: `floor((H + 2P - K) / S) + 1`.

- **Convolution.** `dL/dW` is the input cross-correlated with `dL/dY`. `dL/dX`
  sends each output pixel's gradient back to the K x K input pixels it read,
  weighted by the kernel. For one channel, stride 1 and no padding this equals
  `pad_(K-1)(dL/dY)` cross-correlated with `rot180(W)`.
- **Max pool.** Only the input that won the window gets the gradient.
- **Average pool.** Each input in the window gets an equal share.
- **ReLU.** The gradient passes where the input was positive.
- **Linear.** `dW = x^T dout`, `db = sum(dout)`, `dx = dout W^T`.
- **Softmax cross-entropy.** Probabilities minus the one-hot label, averaged
  over the batch.

## Correctness

- Every layer is compared with finite differences in float64.
- Outputs, gradients, SGD, momentum and Adam are compared with PyTorch.
- The network memorizes 50 images.
- The loop and vectorized convolutions give the same results. On a 2-core
  machine the vectorized one was about 500x faster forward and 200x backward.

## Dashboard

Start, pause, single step, reset, learning rate slider and probe image picker.
It shows loss, accuracy, first-layer filters, feature maps, predictions,
gradient sizes and dead ReLUs. Runs are saved to `runs/` and can be replayed
from the **Replay** menu. To watch training fail, drag the learning rate to 1
and press Start.

## Learn tab

- **Sliding kernel:** step a first-layer filter across a digit, forward or
  backward, with every number shown. Stride and padding are adjustable.
- **Pooling gradient:** edit a 4x4 grid and see max and average pooling send
  the gradient back.

The derivations are in [docs/maths.md](docs/maths.md).

## Explain tab

- **Saliency and occlusion:** which pixels drove a prediction, including for
  the test images the model gets wrong.
- **Activation maximization:** the input that excites each filter and digit.

## Drawing canvas

Drawings are prepared like MNIST: fitted into a 20x20 box, then centered by
mass in 28x28. On 2,000 test digits placed at random spots on a large canvas,
accuracy was 97.6% with this step and 19% with plain downscaling. These were
enlarged MNIST digits, so expect your own handwriting to do somewhat worse.

## Results

![Filters over time](docs/images/filters_over_time.png)
![Feature maps](docs/images/feature_maps.png)
![Confusion matrix](docs/images/confusion_matrix.png)
![Worst mistakes](docs/images/worst_mistakes.png)

## Layout

```
nn/       layers, losses, optimizers, gradient checking
data/     download and preprocessing
viz/      snapshots and static plots
server/   FastAPI, WebSocket and the training thread
web/      dashboard and drawing canvas
tests/    gradient checks, PyTorch comparison, server
models/   trained weights
```

## Not built yet

Embedding map, a second dataset, dropout, batch
normalization, robustness and comparison experiments, Pyodide demo, GIFs.

## Branches

`main` holds the latest finished version. Each version has its own branch
(`v1`, `v2`, ...).
