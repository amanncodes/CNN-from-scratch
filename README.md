# CNN from scratch

A convolutional neural network written in **NumPy only**. Every forward and
backward pass is worked out and coded by hand: no PyTorch, no TensorFlow, no
autograd. A website shows it learning to read handwritten digits and
Devanagari, and explains what it is doing in plain language.

| | English digits (MNIST) | Devanagari (DHCD) |# CNN from scratch

A convolutional neural network written in **NumPy only**. Every forward and
backward pass is worked out and coded by hand: no PyTorch, no TensorFlow, no
autograd. A website shows it learning to read handwritten digits and
Devanagari, and explains what it is doing in plain language.

## [Try the live demo](https://cnn-from-scratch.onrender.com/)

It runs on Render's free plan, so the first visit after a quiet spell takes
about a minute to wake up. The hosted copy plays a recording of training; to
train the network yourself, [run it on your computer](#run-it-on-your-computer).

| | English digits (MNIST) | Devanagari (DHCD) |
|---|---|---|
| Classes | 10 | 46 (36 consonants, 10 numerals) |
| Parameters | 5,994 | 36,846 |
| **Test accuracy** | **98.78%** | **97.91%** |
| Training time on a 2-core machine | about 3 minutes | about 13 minutes |

![The network learning to read digits](docs/images/demo_learning.gif)

*Watch it learn: the filters, the feature maps and the guess, from pure noise onwards.*

## Contents

- [Where the CNN is](#where-the-cnn-is)
- [Demo](#demo)
- [How it works](#how-it-works)
- [The maths](#the-maths)
- [Results](#results)
- [Run it on your computer](#run-it-on-your-computer)
- [Deploy on Render](#deploy-on-render)
- [Project layout](#project-layout)

## Where the CNN is

The network itself is in the `nn/` folder. It imports nothing but NumPy.

| File | What is in it |
|---|---|
| [`nn/layers.py`](nn/layers.py) | **The heart of the project:** convolution (vectorized, and again as plain loops), max and average pooling, ReLU, flatten, linear, batch norm, dropout, each with `forward` and `backward` |
| [`nn/model.py`](nn/model.py) | `build_cnn` stacks the layers into the network; `Sequential` runs them forwards and backwards |
| [`nn/losses.py`](nn/losses.py) | Softmax and cross-entropy, with the gradient that starts the backward pass |
| [`nn/optim.py`](nn/optim.py) | SGD, momentum and Adam |
| [`nn/gradcheck.py`](nn/gradcheck.py) | Checks the hand-written gradients against finite differences |
| [`train.py`](train.py) | The training loop |

Start with `Conv2DLoop` in `nn/layers.py`. It is the same operation as the fast
`Conv2D`, written so that you can read it line by line.

## Demo

**Draw a digit.** The drawing is shrunk to 28x28 and read as you finish it.

![Drawing a digit](docs/images/demo_draw.gif)

**How it works.** A filter slides over the image, one multiplication at a time.

![A filter sliding over an image](docs/images/demo_kernel.gif)

**Why that answer.** Which pixels mattered, including on images it gets wrong.

![Explaining mistakes](docs/images/demo_explain.gif)

**Devanagari.** The same hand-written layers, with more filters.

![Drawing a Devanagari character](docs/images/demo_devanagari.gif)

## How it works

### From drawing to answer

```mermaid
flowchart TD
    A["Your drawing<br>280 x 280"] --> B["Crop, resize, centre<br>28 x 28"]
    B --> C["Conv 8 filters 5x5<br>ReLU<br>8 x 24 x 24"]
    C --> D["Max pool 2x2<br>8 x 12 x 12"]
    D --> E["Conv 16 filters 5x5<br>ReLU<br>16 x 8 x 8"]
    E --> F["Max pool 2x2<br>16 x 4 x 4"]
    F --> G["Flatten<br>256 numbers"]
    G --> H["Linear<br>10 scores"]
    H --> I["Softmax<br>10 probabilities"]
```

| Layer | Output shape | Parameters |
|---|---|---|
| Input | 1 x 28 x 28 | |
| Conv, 8 filters 5x5, ReLU | 8 x 24 x 24 | 208 |
| Max pool 2x2 | 8 x 12 x 12 | |
| Conv, 16 filters 5x5, ReLU | 16 x 8 x 8 | 3,216 |
| Max pool 2x2 | 16 x 4 x 4 | |
| Flatten, Linear | 10 | 2,570 |

The Devanagari network has the same layout with 16 and 32 filters, dropout 0.25
before the linear layer and 46 outputs.

### One training step

```mermaid
flowchart TD
    A["Take 64 training images"] --> B["Forward pass<br>layer by layer"]
    B --> C["Softmax cross-entropy<br>how wrong is it?"]
    C --> D["Backward pass<br>layers in reverse order"]
    D --> E["Adam<br>nudge every weight"]
    E --> A
```

Each layer keeps what it needs during `forward`, and turns the gradient of its
output into the gradient of its input during `backward`:

```mermaid
flowchart LR
    X["x"] -- forward --> L["Layer<br>weights W, b"] -- forward --> Y["y"]
    DY["dL/dy"] -- backward --> L -- backward --> DX["dL/dx"]
    L -. also stores .-> G["dL/dW, dL/db"]
```

### The website

```mermaid
flowchart LR
    subgraph Browser
        UI["HTML, CSS, JavaScript<br>no libraries"]
    end
    subgraph Server["FastAPI server"]
        API["/api: predict, explain, filters"]
        T["Training thread"]
        R["Recording"]
    end
    NN["nn/: the NumPy network"]
    UI <-- requests --> API
    UI <-- "WebSocket (on your computer)" --> T
    UI <-- "playback (hosted copy)" --> R
    API --> NN
    T --> NN
```

## The maths

Every layer receives the gradient of the loss with respect to its output and
must return the gradient with respect to its input, using the chain rule:

```math
\frac{\partial L}{\partial x_a} = \sum_{o} \frac{\partial L}{\partial y_o}\,\frac{\partial y_o}{\partial x_a}
```

### Convolution

As in most deep learning libraries, this is a cross-correlation. With kernel
size $`K`$ and stride $`S`$:

```math
y_{f,i,j} = \sum_{c}\sum_{r=0}^{K-1}\sum_{s=0}^{K-1} x_{c,\,iS+r,\,jS+s}\; W_{f,c,r,s} + b_f
```

The output size for input size $`H`$ and padding $`P`$ is

```math
H_{out} = \left\lfloor \frac{H + 2P - K}{S} \right\rfloor + 1
```

Backward pass, for the weights, the bias and the input:

```math
\frac{\partial L}{\partial W_{f,c,r,s}} = \sum_{i,j} \frac{\partial L}{\partial y_{f,i,j}}\; x_{c,\,iS+r,\,jS+s}
\qquad
\frac{\partial L}{\partial b_f} = \sum_{i,j} \frac{\partial L}{\partial y_{f,i,j}}
```

```math
\frac{\partial L}{\partial x_{c,\,iS+r,\,jS+s}} \mathrel{+}= \sum_{f} \frac{\partial L}{\partial y_{f,i,j}}\; W_{f,c,r,s}
\quad \text{for every output position } (i,j)
```

### Pooling

For a window $`\Omega`$ of $`K \times K`$ inputs:

```math
\text{max:}\quad y = \max_{a \in \Omega} x_a, \qquad
\frac{\partial L}{\partial x_a} = \begin{cases} \partial L / \partial y & a \text{ is the winner} \\ 0 & \text{otherwise} \end{cases}
```

```math
\text{average:}\quad y = \frac{1}{K^2}\sum_{a \in \Omega} x_a, \qquad
\frac{\partial L}{\partial x_a} = \frac{1}{K^2}\,\frac{\partial L}{\partial y}
```

### ReLU

```math
y = \max(0, x), \qquad \frac{\partial L}{\partial x} = \frac{\partial L}{\partial y}\cdot [\,x > 0\,]
```

### Linear

For a batch $`X`$, with $`Y = XW + b`$:

```math
\frac{\partial L}{\partial W} = X^{\top}\frac{\partial L}{\partial Y}, \qquad
\frac{\partial L}{\partial b} = \sum_{batch} \frac{\partial L}{\partial Y}, \qquad
\frac{\partial L}{\partial X} = \frac{\partial L}{\partial Y}\,W^{\top}
```

### Softmax and cross-entropy

For scores $`z`$, true class $`t`$ and batch size $`N`$:

```math
p_k = \frac{e^{z_k}}{\sum_m e^{z_m}}, \qquad
L = -\frac{1}{N}\sum_{n=1}^{N} \log p^{(n)}_{t_n}, \qquad
\frac{\partial L}{\partial z^{(n)}_k} = \frac{p^{(n)}_k - [\,k = t_n\,]}{N}
```

The largest score is subtracted from all of them first, so that the exponential
cannot overflow.

### Adam

With gradient $`g_t`$, $`\beta_1 = 0.9`$, $`\beta_2 = 0.999`$, $`\epsilon = 10^{-8}`$ and learning rate $`\eta = 0.002`$:

```math
m_t = \beta_1 m_{t-1} + (1-\beta_1)\,g_t, \qquad
v_t = \beta_2 v_{t-1} + (1-\beta_2)\,g_t^2
```

```math
w_t = w_{t-1} - \eta\,\frac{m_t / (1-\beta_1^t)}{\sqrt{v_t / (1-\beta_2^t)} + \epsilon}
```

### Starting weights (He initialization)

```math
W \sim \mathcal{N}\!\left(0,\; \frac{2}{\text{number of inputs to the neuron}}\right), \qquad b = 0
```

### Batch normalization and dropout

Batch norm normalizes each channel over the batch, then applies a learned scale
$`\gamma`$ and shift $`\beta`$. Outside training it uses running averages of $`\mu`$
and $`\sigma^2`$.

```math
\hat{x} = \frac{x - \mu}{\sqrt{\sigma^2 + \epsilon}}, \qquad y = \gamma\hat{x} + \beta
```

With $`d = \gamma \cdot \partial L/\partial y`$, and means taken over the same values as $`\mu`$:

```math
\frac{\partial L}{\partial x} = \frac{d - \text{mean}(d) - \hat{x}\,\text{mean}(d\,\hat{x})}{\sqrt{\sigma^2 + \epsilon}}
```

Dropout, during training only, zeroes each value with probability $`q`$:

```math
y = x \cdot \frac{\text{mask}}{1-q}, \qquad
\frac{\partial L}{\partial x} = \frac{\partial L}{\partial y}\cdot\frac{\text{mask}}{1-q}
```

### Checking the gradients

Each hand-written backward pass is compared with central differences in
float64, using $`h = 10^{-5}`$:

```math
\frac{\partial L}{\partial w} \approx \frac{L(w+h) - L(w-h)}{2h},
\qquad
\text{error} = \max\frac{|g_{yours} - g_{numeric}|}{|g_{yours}| + |g_{numeric}|}
```

### Explaining an answer

The same backward passes reach all the way down to the pixels.

| Method | What is computed |
|---|---|
| Saliency | $`\lvert \partial z_t / \partial x \rvert`$: how strongly each pixel would move the score of class $`t`$ |
| Occlusion | $`p_t(x) - p_t(x \text{ with a square hidden})`$, for every position of the square |
| Activation maximization | Repeat $`x \leftarrow \text{clip}\big((1-\lambda)x + \alpha\, g / \max\lvert g\rvert,\, 0,\, 1\big)`$, with $`g`$ the gradient of one neuron |

Longer derivations are in [docs/maths.md](docs/maths.md).

## Results

### How we know it is correct

- Every layer matches finite differences.
- Outputs, gradients, SGD, momentum and Adam match PyTorch.
- The network can memorize 50 images.
- The loop and vectorized convolutions agree. On a 2-core machine the
  vectorized one was about 500x faster forward and 200x faster backward.

### Digits

![Loss and accuracy](docs/images/training_curves.png)

| Learned filters | Confusion matrix |
|---|---|
| ![Filters](docs/images/filters.png) | ![Confusion matrix](docs/images/confusion_matrix.png) |

![The worst mistakes](docs/images/worst_mistakes.png)

### Batch normalization and dropout

Test accuracy after 5 epochs, 3 seeds each:

| Variant | After 100 steps | Final mean | Final range |
|---|---|---|---|
| plain | 90.9% | 98.81% | 98.71 to 98.89% |
| batch norm | 92.0% | 98.81% | 98.63 to 98.95% |
| dropout 0.25 | 91.6% | 98.93% | 98.80 to 99.01% |
| both | 91.3% | 98.91% | 98.83 to 98.98% |

The differences are small and the ranges overlap, so three seeds do not show a
clear winner.

![Comparison](docs/images/bn_dropout.png)

### Preparing a drawing matters

A network only reads images that look like its training images. On 2,000 test
images enlarged and placed on a large canvas:

| | With preparation | Plain downscaling |
|---|---|---|
| Digits (fit in 20x20, centre by mass) | 97.6% | 19% |
| Devanagari (crop and stretch to 28x28) | 97.5% | 29% |

These were enlarged dataset images, so expect your own handwriting to do
somewhat worse.

## Run it on your computer

Needs Python 3.10 or newer.

```bash
git clone https://github.com/amanncodes/cnn-from-scratch.git
cd cnn-from-scratch
python -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m server.app             # then open http://127.0.0.1:8000
```

The first run downloads MNIST (about 11 MB). Devanagari (about 94 MB) downloads
the first time you open it. Trained models are included, so drawing works
straight away.

| Command | What it does |
|---|---|
| `python -m server.app` | The website, with live training |
| `python -m server.app --public` | The website as it is hosted: no live training |
| `python train.py` | Train and save `models/mnist_cnn.npz` (replaces the included one) |
| `python train.py --data devanagari --epochs 16 --lr-decay 0.85` | Train the Devanagari model |
| `python compare.py` | Batch norm and dropout comparison (about 25 minutes) |
| `python benchmark.py` | Loop convolution against vectorized |
| `python -m viz.plots` | Static plots into `outputs/` |
| `python -m server.record --data digits` | Record a new training run for the hosted copy |
| `pip install -r requirements-dev.txt` then `pytest` | All tests |

To watch training fail, run it on your computer, drag the learning rate to the far right and press
**Start learning**.

## Deploy on Render

The live copy is at [cnn-from-scratch.onrender.com](https://cnn-from-scratch.onrender.com/).
To host your own, fork the repository. It includes [`render.yaml`](render.yaml), which tells
[Render](https://render.com) how to build and start the site.

1. Push this code to the `main` branch on GitHub.
2. Sign in at [dashboard.render.com](https://dashboard.render.com) with GitHub.
3. Choose **New**, then **Blueprint**, and pick your copy of the repository.
   If the name `cnn-from-scratch` is taken, Render gives you a different address.
4. Confirm. The first build installs the packages and downloads the datasets,
   so give it several minutes.
5. Open the `onrender.com` address that Render shows.

Without the Blueprint, create a **Web Service** on the Free instance with:

| Setting | Value |
|---|---|
| Build command | `pip install -r requirements.txt && python -m server.prepare` |
| Start command | `python -m server.app --public` |
| Environment | `PYTHON_VERSION=3.12.8`, `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1` |

### How the hosted copy differs

| | On your computer | Hosted |
|---|---|---|
| Watch it learn | Trains live | Plays a recording of a separate training run |
| Draw, How it works, Why that answer | Yes | Yes |
| Slow results (mistakes, favourite pictures) | Computed when asked | Computed during the build |

A free instance has little power and is shared by all visitors, who would
otherwise reset each other's training. It also
[sleeps after 15 minutes without traffic](https://render.com/docs/free), so the
first visit after a break takes about a minute.

A push to `main` should redeploy the site on its own.

For a domain of your own, set `ALLOWED_HOSTS` to it, for example `cnn.example.com`.

## Project layout

```
nn/          the network: layers, losses, optimizers, gradient checking
data/        download and preprocessing
viz/         snapshots, plots, saliency and occlusion
server/      FastAPI app, training thread, recording and build steps
web/         the website
models/      trained weights
recordings/  training runs played by the hosted copy
tests/       gradient checks, PyTorch comparison, server
docs/        derivations and pictures
```

## Data and fonts

- [MNIST](https://github.com/fgnt/mnist) by Y. LeCun, C. Cortes and C. Burges.
- [Devanagari Handwritten Character Dataset](https://doi.org/10.24432/C5XS53)
  by S. Acharya and P. Gyawali (2015), licensed CC BY 4.0, downloaded from
  [one of the authors' repositories](https://github.com/Prasanna1991/DHCD_Dataset).
  The images are cropped from 32x32 to 28x28.
- Sora, Inter and Noto Sans Devanagari, under the SIL Open Font License
  (see `web/fonts/`).

## Branches

`main` holds the latest finished version. Each version has its own branch
(`v1`, `v2`, ...).

Made by [amanncodes](https://github.com/amanncodes).
|---|---|---|
| Classes | 10 | 46 (36 consonants, 10 numerals) |
| Parameters | 5,994 | 36,846 |
| **Test accuracy** | **98.78%** | **97.91%** |
| Training time on a 2-core machine | about 3 minutes | about 13 minutes |

![The network learning to read digits](docs/images/demo_learning.gif)

*Watch it learn: the filters, the feature maps and the guess, from pure noise onwards.*

## Contents

- [Where the CNN is](#where-the-cnn-is)
- [Demo](#demo)
- [How it works](#how-it-works)
- [The maths](#the-maths)
- [Results](#results)
- [Run it on your computer](#run-it-on-your-computer)
- [Deploy on Render](#deploy-on-render)
- [Project layout](#project-layout)

## Where the CNN is

The network itself is in the `nn/` folder. It imports nothing but NumPy.

| File | What is in it |
|---|---|
| [`nn/layers.py`](nn/layers.py) | **The heart of the project:** convolution (vectorized, and again as plain loops), max and average pooling, ReLU, flatten, linear, batch norm, dropout, each with `forward` and `backward` |
| [`nn/model.py`](nn/model.py) | `build_cnn` stacks the layers into the network; `Sequential` runs them forwards and backwards |
| [`nn/losses.py`](nn/losses.py) | Softmax and cross-entropy, with the gradient that starts the backward pass |
| [`nn/optim.py`](nn/optim.py) | SGD, momentum and Adam |
| [`nn/gradcheck.py`](nn/gradcheck.py) | Checks the hand-written gradients against finite differences |
| [`train.py`](train.py) | The training loop |

Start with `Conv2DLoop` in `nn/layers.py`. It is the same operation as the fast
`Conv2D`, written so that you can read it line by line.

## Demo

**Draw a digit.** The drawing is shrunk to 28x28 and read as you finish it.

![Drawing a digit](docs/images/demo_draw.gif)

**How it works.** A filter slides over the image, one multiplication at a time.

![A filter sliding over an image](docs/images/demo_kernel.gif)

**Why that answer.** Which pixels mattered, including on images it gets wrong.

![Explaining mistakes](docs/images/demo_explain.gif)

**Devanagari.** The same hand-written layers, with more filters.

![Drawing a Devanagari character](docs/images/demo_devanagari.gif)

## How it works

### From drawing to answer

```mermaid
flowchart TD
    A["Your drawing<br>280 x 280"] --> B["Crop, resize, centre<br>28 x 28"]
    B --> C["Conv 8 filters 5x5<br>ReLU<br>8 x 24 x 24"]
    C --> D["Max pool 2x2<br>8 x 12 x 12"]
    D --> E["Conv 16 filters 5x5<br>ReLU<br>16 x 8 x 8"]
    E --> F["Max pool 2x2<br>16 x 4 x 4"]
    F --> G["Flatten<br>256 numbers"]
    G --> H["Linear<br>10 scores"]
    H --> I["Softmax<br>10 probabilities"]
```

| Layer | Output shape | Parameters |
|---|---|---|
| Input | 1 x 28 x 28 | |
| Conv, 8 filters 5x5, ReLU | 8 x 24 x 24 | 208 |
| Max pool 2x2 | 8 x 12 x 12 | |
| Conv, 16 filters 5x5, ReLU | 16 x 8 x 8 | 3,216 |
| Max pool 2x2 | 16 x 4 x 4 | |
| Flatten, Linear | 10 | 2,570 |

The Devanagari network has the same layout with 16 and 32 filters, dropout 0.25
before the linear layer and 46 outputs.

### One training step

```mermaid
flowchart TD
    A["Take 64 training images"] --> B["Forward pass<br>layer by layer"]
    B --> C["Softmax cross-entropy<br>how wrong is it?"]
    C --> D["Backward pass<br>layers in reverse order"]
    D --> E["Adam<br>nudge every weight"]
    E --> A
```

Each layer keeps what it needs during `forward`, and turns the gradient of its
output into the gradient of its input during `backward`:

```mermaid
flowchart LR
    X["x"] -- forward --> L["Layer<br>weights W, b"] -- forward --> Y["y"]
    DY["dL/dy"] -- backward --> L -- backward --> DX["dL/dx"]
    L -. also stores .-> G["dL/dW, dL/db"]
```

### The website

```mermaid
flowchart LR
    subgraph Browser
        UI["HTML, CSS, JavaScript<br>no libraries"]
    end
    subgraph Server["FastAPI server"]
        API["/api: predict, explain, filters"]
        T["Training thread"]
        R["Recording"]
    end
    NN["nn/: the NumPy network"]
    UI <-- requests --> API
    UI <-- "WebSocket (on your computer)" --> T
    UI <-- "playback (hosted copy)" --> R
    API --> NN
    T --> NN
```

## The maths

Every layer receives the gradient of the loss with respect to its output and
must return the gradient with respect to its input, using the chain rule:

```math
\frac{\partial L}{\partial x_a} = \sum_{o} \frac{\partial L}{\partial y_o}\,\frac{\partial y_o}{\partial x_a}
```

### Convolution

As in most deep learning libraries, this is a cross-correlation. With kernel
size $`K`$ and stride $`S`$:

```math
y_{f,i,j} = \sum_{c}\sum_{r=0}^{K-1}\sum_{s=0}^{K-1} x_{c,\,iS+r,\,jS+s}\; W_{f,c,r,s} + b_f
```

The output size for input size $`H`$ and padding $`P`$ is

```math
H_{out} = \left\lfloor \frac{H + 2P - K}{S} \right\rfloor + 1
```

Backward pass, for the weights, the bias and the input:

```math
\frac{\partial L}{\partial W_{f,c,r,s}} = \sum_{i,j} \frac{\partial L}{\partial y_{f,i,j}}\; x_{c,\,iS+r,\,jS+s}
\qquad
\frac{\partial L}{\partial b_f} = \sum_{i,j} \frac{\partial L}{\partial y_{f,i,j}}
```

```math
\frac{\partial L}{\partial x_{c,\,iS+r,\,jS+s}} \mathrel{+}= \sum_{f} \frac{\partial L}{\partial y_{f,i,j}}\; W_{f,c,r,s}
\quad \text{for every output position } (i,j)
```

### Pooling

For a window $`\Omega`$ of $`K \times K`$ inputs:

```math
\text{max:}\quad y = \max_{a \in \Omega} x_a, \qquad
\frac{\partial L}{\partial x_a} = \begin{cases} \partial L / \partial y & a \text{ is the winner} \\ 0 & \text{otherwise} \end{cases}
```

```math
\text{average:}\quad y = \frac{1}{K^2}\sum_{a \in \Omega} x_a, \qquad
\frac{\partial L}{\partial x_a} = \frac{1}{K^2}\,\frac{\partial L}{\partial y}
```

### ReLU

```math
y = \max(0, x), \qquad \frac{\partial L}{\partial x} = \frac{\partial L}{\partial y}\cdot [\,x > 0\,]
```

### Linear

For a batch $`X`$, with $`Y = XW + b`$:

```math
\frac{\partial L}{\partial W} = X^{\top}\frac{\partial L}{\partial Y}, \qquad
\frac{\partial L}{\partial b} = \sum_{batch} \frac{\partial L}{\partial Y}, \qquad
\frac{\partial L}{\partial X} = \frac{\partial L}{\partial Y}\,W^{\top}
```

### Softmax and cross-entropy

For scores $`z`$, true class $`t`$ and batch size $`N`$:

```math
p_k = \frac{e^{z_k}}{\sum_m e^{z_m}}, \qquad
L = -\frac{1}{N}\sum_{n=1}^{N} \log p^{(n)}_{t_n}, \qquad
\frac{\partial L}{\partial z^{(n)}_k} = \frac{p^{(n)}_k - [\,k = t_n\,]}{N}
```

The largest score is subtracted from all of them first, so that the exponential
cannot overflow.

### Adam

With gradient $`g_t`$, $`\beta_1 = 0.9`$, $`\beta_2 = 0.999`$, $`\epsilon = 10^{-8}`$ and learning rate $`\eta = 0.002`$:

```math
m_t = \beta_1 m_{t-1} + (1-\beta_1)\,g_t, \qquad
v_t = \beta_2 v_{t-1} + (1-\beta_2)\,g_t^2
```

```math
w_t = w_{t-1} - \eta\,\frac{m_t / (1-\beta_1^t)}{\sqrt{v_t / (1-\beta_2^t)} + \epsilon}
```

### Starting weights (He initialization)

```math
W \sim \mathcal{N}\!\left(0,\; \frac{2}{\text{number of inputs to the neuron}}\right), \qquad b = 0
```

### Batch normalization and dropout

Batch norm normalizes each channel over the batch, then applies a learned scale
$`\gamma`$ and shift $`\beta`$. Outside training it uses running averages of $`\mu`$
and $`\sigma^2`$.

```math
\hat{x} = \frac{x - \mu}{\sqrt{\sigma^2 + \epsilon}}, \qquad y = \gamma\hat{x} + \beta
```

With $`d = \gamma \cdot \partial L/\partial y`$, and means taken over the same values as $`\mu`$:

```math
\frac{\partial L}{\partial x} = \frac{d - \text{mean}(d) - \hat{x}\,\text{mean}(d\,\hat{x})}{\sqrt{\sigma^2 + \epsilon}}
```

Dropout, during training only, zeroes each value with probability $`q`$:

```math
y = x \cdot \frac{\text{mask}}{1-q}, \qquad
\frac{\partial L}{\partial x} = \frac{\partial L}{\partial y}\cdot\frac{\text{mask}}{1-q}
```

### Checking the gradients

Each hand-written backward pass is compared with central differences in
float64, using $`h = 10^{-5}`$:

```math
\frac{\partial L}{\partial w} \approx \frac{L(w+h) - L(w-h)}{2h},
\qquad
\text{error} = \max\frac{|g_{yours} - g_{numeric}|}{|g_{yours}| + |g_{numeric}|}
```

### Explaining an answer

The same backward passes reach all the way down to the pixels.

| Method | What is computed |
|---|---|
| Saliency | $`\lvert \partial z_t / \partial x \rvert`$: how strongly each pixel would move the score of class $`t`$ |
| Occlusion | $`p_t(x) - p_t(x \text{ with a square hidden})`$, for every position of the square |
| Activation maximization | Repeat $`x \leftarrow \text{clip}\big((1-\lambda)x + \alpha\, g / \max\lvert g\rvert,\, 0,\, 1\big)`$, with $`g`$ the gradient of one neuron |

Longer derivations are in [docs/maths.md](docs/maths.md).

## Results

### How we know it is correct

- Every layer matches finite differences.
- Outputs, gradients, SGD, momentum and Adam match PyTorch.
- The network can memorize 50 images.
- The loop and vectorized convolutions agree. On a 2-core machine the
  vectorized one was about 500x faster forward and 200x faster backward.

### Digits

![Loss and accuracy](docs/images/training_curves.png)

| Learned filters | Confusion matrix |
|---|---|
| ![Filters](docs/images/filters.png) | ![Confusion matrix](docs/images/confusion_matrix.png) |

![The worst mistakes](docs/images/worst_mistakes.png)

### Batch normalization and dropout

Test accuracy after 5 epochs, 3 seeds each:

| Variant | After 100 steps | Final mean | Final range |
|---|---|---|---|
| plain | 90.9% | 98.81% | 98.71 to 98.89% |
| batch norm | 92.0% | 98.81% | 98.63 to 98.95% |
| dropout 0.25 | 91.6% | 98.93% | 98.80 to 99.01% |
| both | 91.3% | 98.91% | 98.83 to 98.98% |

The differences are small and the ranges overlap, so three seeds do not show a
clear winner.

![Comparison](docs/images/bn_dropout.png)

### Preparing a drawing matters

A network only reads images that look like its training images. On 2,000 test
images enlarged and placed on a large canvas:

| | With preparation | Plain downscaling |
|---|---|---|
| Digits (fit in 20x20, centre by mass) | 97.6% | 19% |
| Devanagari (crop and stretch to 28x28) | 97.5% | 29% |

These were enlarged dataset images, so expect your own handwriting to do
somewhat worse.

## Run it on your computer

Needs Python 3.10 or newer.

```bash
git clone https://github.com/amanncodes/cnn-from-scratch.git
cd cnn-from-scratch
python -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m server.app             # then open http://127.0.0.1:8000
```

The first run downloads MNIST (about 11 MB). Devanagari (about 94 MB) downloads
the first time you open it. Trained models are included, so drawing works
straight away.

| Command | What it does |
|---|---|
| `python -m server.app` | The website, with live training |
| `python -m server.app --public` | The website as it is hosted: no live training |
| `python train.py` | Train and save `models/mnist_cnn.npz` (replaces the included one) |
| `python train.py --data devanagari --epochs 16 --lr-decay 0.85` | Train the Devanagari model |
| `python compare.py` | Batch norm and dropout comparison (about 25 minutes) |
| `python benchmark.py` | Loop convolution against vectorized |
| `python -m viz.plots` | Static plots into `outputs/` |
| `python -m server.record --data digits` | Record a new training run for the hosted copy |
| `pip install -r requirements-dev.txt` then `pytest` | All tests |

To watch training fail, drag the learning rate to the far right and press
**Start learning**.

## Deploy on Render

The repository includes [`render.yaml`](render.yaml), which tells
[Render](https://render.com) how to build and start the site.

1. Push this code to the `main` branch on GitHub.
2. Sign in at [dashboard.render.com](https://dashboard.render.com) with GitHub.
3. Choose **New**, then **Blueprint**, and pick `cnn-from-scratch`.
4. Confirm. The first build installs the packages and downloads the datasets,
   so give it several minutes.
5. Open the `onrender.com` address that Render shows.

Without the Blueprint, create a **Web Service** on the Free instance with:

| Setting | Value |
|---|---|
| Build command | `pip install -r requirements.txt && python -m server.prepare` |
| Start command | `python -m server.app --public` |
| Environment | `PYTHON_VERSION=3.12.8`, `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1` |

### How the hosted copy differs

| | On your computer | Hosted |
|---|---|---|
| Watch it learn | Trains live | Plays a recording of a separate training run |
| Draw, How it works, Why that answer | Yes | Yes |
| Slow results (mistakes, favourite pictures) | Computed when asked | Computed during the build |

A free instance has little power and is shared by all visitors, who would
otherwise reset each other's training. It also
[sleeps after 15 minutes without traffic](https://render.com/docs/free), so the
first visit after a break takes about a minute.

For a domain of your own, set `ALLOWED_HOSTS` to it, for example `cnn.example.com`.

## Project layout

```
nn/          the network: layers, losses, optimizers, gradient checking
data/        download and preprocessing
viz/         snapshots, plots, saliency and occlusion
server/      FastAPI app, training thread, recording and build steps
web/         the website
models/      trained weights
recordings/  training runs played by the hosted copy
tests/       gradient checks, PyTorch comparison, server
docs/        derivations and pictures
```

## Data and fonts

- [MNIST](https://github.com/fgnt/mnist) by Y. LeCun, C. Cortes and C. Burges.
- [Devanagari Handwritten Character Dataset](https://doi.org/10.24432/C5XS53)
  by S. Acharya and P. Gyawali (2015), licensed CC BY 4.0, downloaded from
  [one of the authors' repositories](https://github.com/Prasanna1991/DHCD_Dataset).
  The images are cropped from 32x32 to 28x28.
- Sora, Inter and Noto Sans Devanagari, under the SIL Open Font License
  (see `web/fonts/`).

## Branches

`main` holds the latest finished version. Each version has its own branch
(`v1`, `v2`, ...).

Made by [amanncodes](https://github.com/amanncodes).
