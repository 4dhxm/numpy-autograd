# NanoNet

> No PyTorch. No TensorFlow. Just NumPy and math.

<!-- After running `vhs demo.tape` (see demo.tape), uncomment the line below: -->
<!-- ![demo](demo.gif) -->

![training curve](training_curve.png)

```
$ python train.py --epochs 10
Loading MNIST from local CSV: mnist-main/
  train=54000  val=6000  test=10000
epoch   1  train_loss 0.2876  train_acc 0.9152  val_loss 0.1358  val_acc 0.9577  elapsed 1.0s
epoch   2  train_loss 0.1127  train_acc 0.9643  val_loss 0.0916  val_acc 0.9713  elapsed 2.0s
...
epoch  10  train_loss 0.0181  train_acc 0.9938  val_loss 0.0882  val_acc 0.9798  elapsed 9.7s

best val acc: 0.9798
test acc:     0.9807
```

98.07% MNIST test accuracy. 9.7 seconds on a CPU. No ML dependencies.

## Why I built this

By [Adham Yasser](https://adhamy.com/#nanonet)

I wanted to build something I actually understood end to end. Most ML courses hand you PyTorch and say "trust the framework" — which is fine until you hit a weird gradient bug and have no idea where to look. So I built the whole thing myself: the tensor ops, the backward pass, the optimizer. It took a weekend and it was worth it. 98% on MNIST from scratch feels a lot better than 99% with five imported abstractions.

## Results

Default architecture (`Linear(784, 256) → ReLU → Linear(256, 128) → ReLU → Linear(128, 10)`), Adam, `lr=1e-3`, batch 128, 10 epochs:

| metric                | value              |
| --------------------- | ------------------ |
| MNIST test accuracy   | **98.07%**         |
| Training time (CPU)   | **9.7 seconds**    |
| Gradient checks       | **26/26 PASS**     |
| Lines of code         | ~900               |
| External ML deps      | none               |

## Inference on your own image

Pass any PNG — no extra dependencies, the PNG decoder is stdlib:

```bash
python predict.py number.png --show
```

![prediction](number_prediction.png)

That's a photo of a hand-drawn 5. Got it right at 86.2%.

## Quick start

```bash
git clone <this-repo>
cd nanonet
pip install -r requirements.txt

# 1. verify the math (finite-difference gradient check, 26 ops)
python tests/test_gradients.py

# 2. simplest possible demo: solve XOR
python examples/xor.py

# 3. train on MNIST
python train.py --epochs 10 --lr 1e-3 --batch-size 128 --optimizer adam
```

If `mnist_train.csv` / `mnist_test.csv` are in `mnist-main/` or `data/`, they get picked up automatically. Otherwise the loader tries to download from GCS / S3 / LeCun's site (those mirrors are unreliable — local CSV is safer).

CLI flags: `--epochs`, `--lr`, `--batch-size`, `--hidden-size`, `--optimizer {sgd,adam}`, `--momentum`, `--seed`, `--no-visualize`.

## How the autograd works

Every `Tensor` has four fields:

```
Tensor
├── data        : np.ndarray   (the actual numbers)
├── grad        : np.ndarray   (∂loss/∂self, accumulated)
├── _backward   : closure      (knows how to push grad to parents)
└── _prev       : (Tensor,...) (parents in the computation graph)
```

When you write `c = a + b`, `+` returns a new `Tensor` whose `_backward` closure has captured `a` and `b`. When called, it pushes `out.grad` back onto `a.grad` and `b.grad`. No global tape. The graph is the closures.

```
   a ─┐
      ├──► c = a * b ─┐
   b ─┘               ├──► loss = c + d
                d ────┘
```

Inside `*`:

```python
def __mul__(self, other):
    out = Tensor(self.data * other.data, _children=(self, other))
    def _backward():
        self._accumulate(other.data * out.grad)   # ∂(a*b)/∂a = b
        other._accumulate(self.data * out.grad)   # ∂(a*b)/∂b = a
    out._backward = _backward
    return out
```

`loss.backward()` seeds `loss.grad = 1`, runs a DFS to topologically sort the graph (`[a, b, c, d, loss]`), then walks it in reverse calling each `_backward`. By the time it hits any node, all downstream gradients have already accumulated into it. That's the whole thing, maybe 40 lines.

One wrinkle worth knowing: NumPy broadcasts `(N, 4) + (4,)` silently, so the gradient for the `(4,)` tensor has to be summed back down. `_unbroadcast` does that. PyTorch has the same thing inside.

More detail on matmul edge cases, log-sum-exp, and Adam's bias correction in [`INTERNALS.md`](INTERNALS.md).

## Architecture

```
   input (N, 784)
        │
        ▼
   ┌──────────────┐
   │ Linear 784→H │  W1, b1
   └──────┬───────┘
          ▼
        ReLU
          ▼
   ┌──────────────┐
   │ Linear H→128 │  W2, b2
   └──────┬───────┘
          ▼
        ReLU
          ▼
   ┌──────────────┐
   │ Linear 128→10│  W3, b3
   └──────┬───────┘
          ▼
   logits (N, 10)
          ▼
   CrossEntropyLoss  ──►  scalar loss
                           │
                           │  loss.backward()
                           ▼
            ∂L/∂W1, ∂L/∂b1, ... accumulated on every Tensor
```

## Project structure

```
nanonet/
├── nanonet/
│   ├── __init__.py        # public re-exports
│   ├── tensor.py          # Tensor + reverse-mode autograd engine
│   ├── nn.py              # Module, Linear, activations, Sequential, losses, Dropout
│   ├── optim.py           # SGD (with momentum) and Adam (with bias correction)
│   └── data.py            # MNIST loader (CSV + IDX), normalize(), DataLoader
├── train.py               # MNIST training loop with argparse + checkpointing
├── visualize.py           # Live matplotlib dashboard (loss + accuracy)
├── examples/
│   ├── xor.py             # 8-unit MLP solves XOR in ~200 steps
│   └── mnist.py           # Thin shim around train.py
├── tests/
│   └── test_gradients.py  # Finite-difference gradient checker (26 ops)
├── INTERNALS.md           # Deep dive on autograd, broadcasting, optimizers
├── requirements.txt       # numpy, matplotlib, tqdm — that's it
└── README.md
```

## Gradient checking

Every op is verified against a centered finite-difference estimate (`ε = 1e-6`, tolerance `1e-5`). If a `_backward` closure has a bug, this catches it before the model ever sees data.

```
$ python tests/test_gradients.py
== tensor.py ops ==
  [PASS] add                          max|Δ|=1.40e-10
  [PASS] add (broadcast)              max|Δ|=7.48e-10
  [PASS] sub                          max|Δ|=3.04e-10
  [PASS] mul                          max|Δ|=3.89e-10
  [PASS] mul (broadcast)              max|Δ|=4.84e-10
  [PASS] div                          max|Δ|=3.45e-10
  [PASS] pow                          max|Δ|=3.27e-10
  [PASS] neg                          max|Δ|=3.04e-10
  [PASS] matmul                       max|Δ|=1.20e-09
  [PASS] sum                          max|Δ|=1.40e-10
  [PASS] sum axis                     max|Δ|=8.23e-11
  [PASS] mean                         max|Δ|=1.16e-11
  [PASS] reshape                      max|Δ|=3.04e-10
  [PASS] transpose                    max|Δ|=1.40e-10
  [PASS] relu                         max|Δ|=1.40e-10
  [PASS] leaky_relu                   max|Δ|=1.64e-10
  [PASS] sigmoid                      max|Δ|=6.01e-10
  [PASS] tanh                         max|Δ|=2.45e-10
  [PASS] exp                          max|Δ|=9.84e-10
  [PASS] log                          max|Δ|=2.04e-10

== nn.py modules ==
  [PASS] Linear (input grad)          max|Δ|=1.57e-10
  [PASS] Linear (W,b grads)           max|Δ|=5.07e-10
  [PASS] ReLU module                  max|Δ|=3.04e-10
  [PASS] MSELoss                      max|Δ|=2.71e-10
  [PASS] CrossEntropyLoss             max|Δ|=1.90e-10
  [PASS] Sequential MLP+CE            max|Δ|=1.62e-10

26/26 checks passed.
```

Every gradient is within `1.2e-9` of the numerical estimate.

## License

MIT.
