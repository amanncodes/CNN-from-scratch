# The maths behind each backward pass

Every layer receives `dL/dY`, the gradient of the loss with respect to its
output, and must return `dL/dX`. It is the chain rule:

    dL/dX[a] = sum over all outputs o of  dL/dY[o] * dY[o]/dX[a]

So for each layer, ask one question: **which outputs did this input affect, and
by how much?** The Learn tab shows the convolution and pooling cases.

## Convolution (one channel)

    Y[i, j] = sum over r, c of  X[iS + r, jS + c] * W[r, c]  + b

`S` is the stride and `X` already includes any padding.

- **Weights.** `W[r, c]` is used at every position, and at position `(i, j)` it
  is multiplied by `X[iS + r, jS + c]`. Therefore
  `dL/dW[r, c] = sum over i, j of dL/dY[i, j] * X[iS + r, jS + c]`.
- **Input.** Output `(i, j)` read the patch starting at `(iS, jS)`. So it adds
  `dL/dY[i, j] * W` onto that patch of `dL/dX`. Overlaps add up.
- **Bias.** `b` adds 1 to every output, so `dL/db = sum of dL/dY`.

With many channels, each filter sums over all input channels. Its gradients are
the same expressions, per channel, summed over filters on the way back to `X`.

Code: `Conv2D` (vectorized) and `Conv2DLoop` (plain loops) in `nn/layers.py`.

## Max pooling

`Y = max(window)`. A small change to a non-winner does not change the output,
so its derivative is 0. The winner's derivative is 1. The whole gradient goes
to the winner. On a tie, this code picks the first position.

## Average pooling

`Y = (sum of the K*K values) / (K*K)`, so each input's derivative is `1/(K*K)`
and the gradient is shared equally.

## ReLU

`Y = max(0, X)`. The derivative is 1 where `X > 0` and 0 elsewhere.

## Flatten

Only the shape changes, so the gradient is reshaped back.

## Linear

`Y = X W + b` for a batch `X`. This gives `dL/dW = X^T dL/dY`,
`dL/db = sum over the batch of dL/dY`, and `dL/dX = dL/dY W^T`.

## Softmax cross-entropy

    p[k] = exp(z[k]) / sum_m exp(z[m])
    L    = -log p[t] = -z[t] + log(sum_m exp(z[m]))        (t = true class)

Differentiate by `z[k]`. The first term gives -1 only when `k = t`. The second
gives `exp(z[k]) / sum_m exp(z[m]) = p[k]`. So

    dL/dz[k] = p[k] - (1 if k == t else 0)

Averaged over a batch of N, divide by N.

## How we know these are right

`nudge one number by +eps and -eps, then (L_plus - L_minus) / (2 * eps)` must
match the formula. `tests/test_gradients.py` does this for every layer.

## Gradients with respect to the input

Backward passes return `dL/dX` all the way down to the pixels. Keep the weights
fixed, choose a number to explain as `L`, and read the gradient at the input.

- **Saliency.** `L` is the score of one digit. `|dL/dpixel|` says how strongly
  a tiny change to that pixel would move the score. It is local: it does not
  say what would happen if the pixel were removed.
- **Occlusion.** No gradients. Cover a square, run forward again and record how
  far the probability falls. It measures a large change directly.
- **Activation maximization.** Repeat `x = clip(x + step * dL/dx, 0, 1)`, where
  `L` is one neuron or one digit score. For a conv 1 neuron the answer is known:
  white where the weight is positive, black where it is negative. The tests use
  this to check the method.

Code: `viz/explain.py`.

## Batch normalization

For each channel, over the batch and both image axes (N values):

    mu = mean(x)        var = mean((x - mu)^2)
    xhat = (x - mu) / sqrt(var + eps)
    y = gamma * xhat + beta

- `dL/dgamma = sum(dL/dy * xhat)` and `dL/dbeta = sum(dL/dy)`.
- For the input, let `d = gamma * dL/dy`, which is `dL/dxhat`. One `x` affects
  its own `xhat`, and **every** `xhat` through `mu` and `var`. Adding the three
  paths gives

      dL/dx = (d - mean(d) - xhat * mean(d * xhat)) / sqrt(var + eps)

  The `mean(d)` term is the path through `mu`, and the last term is the path
  through `var`.

Outside training, `mu` and `var` are fixed running averages, so each input
affects only its own output and `dL/dx = d / sqrt(var + eps)`.

## Dropout

While training, `y = x * mask / (1 - p)`, where each mask value is 0 with
probability `p` and 1 otherwise. The mask is a constant for that step, so
`dL/dx = dL/dy * mask / (1 - p)`. Dividing by `1 - p` keeps the average of `y`
equal to `x`, so nothing needs to change at prediction time.

Code: `BatchNorm` and `Dropout` in `nn/layers.py`.
