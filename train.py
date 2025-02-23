"""Train an MLP on MNIST."""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
from tqdm import tqdm

from nanonet import Tensor
from nanonet.data import DataLoader, download_mnist, normalize
from nanonet.nn import CrossEntropyLoss, Linear, ReLU, Sequential
from nanonet.optim import SGD, Adam
from visualize import LiveDashboard

_IMAGE_PIXELS = 28 * 28
_NUM_CLASSES = 10
_DEFAULT_VAL_FRAC = 0.1


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train NanoNet on MNIST.")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--hidden-size", type=int, default=256)
    p.add_argument("--optimizer", choices=["sgd", "adam"], default="adam")
    p.add_argument("--momentum", type=float, default=0.9, help="Used for SGD.")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-visualize", action="store_true")
    p.add_argument("--save-path", type=str, default="best_model.npz")
    p.add_argument("--curve-path", type=str, default="training_curve.png")
    return p.parse_args()


def build_model(hidden: int) -> Sequential:
    return Sequential(
        Linear(_IMAGE_PIXELS, hidden),
        ReLU(),
        Linear(hidden, 128),
        ReLU(),
        Linear(128, _NUM_CLASSES),
    )


def prepare_data() -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    x_train_raw, y_train, x_test_raw, y_test = download_mnist()
    n_val = int(len(x_train_raw) * _DEFAULT_VAL_FRAC)
    x_val_raw, y_val = x_train_raw[:n_val], y_train[:n_val]
    x_train_raw, y_train = x_train_raw[n_val:], y_train[n_val:]

    mean = float(x_train_raw.mean())
    std = float(x_train_raw.std())
    x_train = normalize(x_train_raw, mean, std).reshape(-1, _IMAGE_PIXELS)
    x_val = normalize(x_val_raw, mean, std).reshape(-1, _IMAGE_PIXELS)
    x_test = normalize(x_test_raw, mean, std).reshape(-1, _IMAGE_PIXELS)
    return x_train, y_train, x_val, y_val, x_test, y_test


def evaluate(
    model: Sequential, x: np.ndarray, y: np.ndarray, batch_size: int, loss_fn: CrossEntropyLoss
) -> Tuple[float, float]:
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_n = 0
    for start in range(0, len(x), batch_size):
        xb = Tensor(x[start : start + batch_size])
        yb = y[start : start + batch_size]
        logits = model(xb)
        loss = loss_fn(logits, yb)
        bs = len(yb)
        total_loss += float(loss.data) * bs
        preds = logits.data.argmax(axis=1)
        total_correct += int((preds == yb).sum())
        total_n += bs
    model.train()
    return total_loss / total_n, total_correct / total_n


def main() -> None:
    args = parse_args()
    np.random.seed(args.seed)

    print("Loading MNIST...")
    x_train, y_train, x_val, y_val, x_test, y_test = prepare_data()
    print(f"  train={len(x_train)}  val={len(x_val)}  test={len(x_test)}")

    model = build_model(args.hidden_size)
    if args.optimizer == "sgd":
        opt = SGD(model.parameters(), lr=args.lr, momentum=args.momentum)
    else:
        opt = Adam(model.parameters(), lr=args.lr)
    loss_fn = CrossEntropyLoss()

    train_loader = DataLoader(x_train, y_train, batch_size=args.batch_size, shuffle=True)

    dash: Optional[LiveDashboard] = None if args.no_visualize else LiveDashboard()

    best_val_acc = -1.0
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        running_correct = 0
        running_n = 0
        pbar = tqdm(train_loader, desc=f"epoch {epoch}/{args.epochs}", leave=False)
        for xb, yb in pbar:
            logits = model(xb)
            loss = loss_fn(logits, yb)
            opt.zero_grad()
            loss.backward()
            opt.step()

            bs = len(yb)
            running_loss += float(loss.data) * bs
            running_correct += int((logits.data.argmax(axis=1) == yb).sum())
            running_n += bs
            pbar.set_postfix(loss=f"{running_loss / running_n:.4f}")

        train_loss = running_loss / running_n
        train_acc = running_correct / running_n
        val_loss, val_acc = evaluate(model, x_val, y_val, args.batch_size, loss_fn)
        elapsed = time.time() - t0
        print(
            f"epoch {epoch:3d}  "
            f"train_loss {train_loss:.4f}  train_acc {train_acc:.4f}  "
            f"val_loss {val_loss:.4f}  val_acc {val_acc:.4f}  "
            f"elapsed {elapsed:.1f}s"
        )
        if dash is not None:
            dash.update(epoch, train_loss, val_loss, train_acc, val_acc)

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            np.savez(args.save_path, **model.state_dict())

    test_loss, test_acc = evaluate(model, x_test, y_test, args.batch_size, loss_fn)
    print(f"\nbest val acc: {best_val_acc:.4f}")
    print(f"test loss:    {test_loss:.4f}")
    print(f"test acc:     {test_acc:.4f}")
    print(f"saved weights to {Path(args.save_path).resolve()}")

    if dash is not None:
        dash.save(args.curve_path)
        print(f"saved curve to   {Path(args.curve_path).resolve()}")
        dash.close()


if __name__ == "__main__":
    main()
