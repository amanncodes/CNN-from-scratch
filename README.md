# CNN from scratch

A convolutional neural network written in NumPy only, with every forward and
backward pass done by hand, a live training dashboard and a draw-a-digit demo.

**98.78% test accuracy on MNIST** with 5,994 parameters (10 epochs, seed 0,
about 3 minutes on a 2-core machine).

It also reads **handwritten Devanagari**: 46 classes (36 consonants and 10
numerals) with **97.91% test accuracy** and 36,846 parameters (16 epochs, about
13 minutes on a 2-core machine). Switch scripts in the header of the website.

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

## Devanagari

The [Devanagari Handwritten Character Dataset](https://doi.org/10.24432/C5XS53)
by S. Acharya and P. Gyawali (2015), licensed CC BY 4.0, has 92,000 images. It
downloads (about 94 MB) the first time you open Devanagari, from
[one of the authors' repositories](https://github.com/Prasanna1991/DHCD_Dataset).
Here the 32x32 images are cropped to 28x28, and 3,000 training images are set
aside for validation.

The network has the same layout as the digit one, with 16 and 32 filters, 46
outputs and dropout 0.25. Train it with
`python train.py --data devanagari --epochs 16 --lr-decay 0.85`.

Drawings are cropped and stretched to fill 28x28, like the training images. On
2,000 enlarged test images placed on a large canvas, accuracy was 97.5% with
this step and 29% with plain downscaling.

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

## The website

Four sections, written for people with no machine learning background. Each
technical term has a **?** that says what it means and what changing it does,
and **All terms explained** in the footer lists them together. On desktop
windows from about 1280 x 600 everything fits without scrolling; phones and
smaller windows scroll.

| Section | What you can do |
|---|---|
| Watch it learn | Train live, see epochs and steps remaining, follow one image through the network, check charts and health, replay saved runs |
| Draw a digit | Draw and get a guess, and see what the network receives |
| How it works | Step a filter across an image, forward and backward, and see where pooling sends the correction |
| Why that answer | See which pixels mattered, including on mistakes, and what each detector likes |

To watch training fail, drag the learning rate to the far right and press
**Start learning**. Runs are saved to `runs/`.

The derivations are in [docs/maths.md](docs/maths.md).

Drawings are prepared like MNIST: fitted into a 20x20 box, then centered by
mass in 28x28. On 2,000 test digits placed at random spots on a large canvas,
accuracy was 97.6% with this step and 19% with plain downscaling. These were
enlarged MNIST digits, so expect your own handwriting to do somewhat worse.

The fonts, Sora and Inter, are included under the SIL Open Font License (see
`web/fonts/`).

## Batch normalization and dropout

Both are off by default. Turn them on with `python train.py --batchnorm` or
`--dropout 0.25`, or compare all four with `python compare.py` (about 25 minutes
on a 2-core machine). The dashboard and app keep using the plain network.

Test accuracy after 5 epochs, 3 seeds each:

| Variant | After 100 steps | Final mean | Final range |
|---|---|---|---|
| plain | 90.9% | 98.81% | 98.71 to 98.89% |
| batch norm | 92.0% | 98.81% | 98.63 to 98.95% |
| dropout 0.25 | 91.6% | 98.93% | 98.80 to 99.01% |
| both | 91.3% | 98.91% | 98.83 to 98.98% |

The differences are small and the ranges overlap, so three seeds do not show a
clear winner. That is a fair result for a network this small.

![Comparison](docs/images/bn_dropout.png)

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

Embedding map, robustness experiments, pooling, filter size and
optimizer comparisons, Devanagari vowels (the dataset has none), Pyodide demo, GIFs.

## Branches

`main` holds the latest finished version. Each version has its own branch
(`v1`, `v2`, ...).
