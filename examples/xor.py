"""Train a tiny MLP on XOR."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from nanonet import Tensor
from nanonet.nn import Linear, MSELoss, Sequential, Tanh
from nanonet.optim import SGD


def main() -> None:
    np.random.seed(0)
    x = Tensor(np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]]))
    y = Tensor(np.array([[0.0], [1.0], [1.0], [0.0]]))

    model = Sequential(Linear(2, 8), Tanh(), Linear(8, 1))
    opt = SGD(model.parameters(), lr=0.1, momentum=0.9)
    loss_fn = MSELoss()

    for step in range(2000):
        pred = model(x)
        loss = loss_fn(pred, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 200 == 0:
            print(f"step {step:4d}  loss {float(loss.data):.6f}")

    print("\nfinal predictions:")
    for xi, yi in zip(x.data, model(x).data):
        print(f"  {xi.tolist()} -> {yi[0]:+.4f}")


if __name__ == "__main__":
    main()
