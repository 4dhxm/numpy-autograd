"""Numerical gradient check for operations in nanonet.tensor."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Callable, List, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from nanonet import Tensor

EPS = 1e-6
ATOL = 1e-5


def _numerical_grad(f: Callable[[], float], x: np.ndarray) -> np.ndarray:
    """Centered finite-difference gradient estimation."""
    grad = np.zeros_like(x)
    it = np.nditer(x, flags=["multi_index"], op_flags=[["readwrite"]])
    while not it.finished:
        idx = it.multi_index
        orig = x[idx]
        x[idx] = orig + EPS
        plus = f()
        x[idx] = orig - EPS
        minus = f()
        x[idx] = orig
        grad[idx] = (plus - minus) / (2 * EPS)
        it.iternext()
    return grad


def _check(name: str, build: Callable[[List[Tensor]], Tensor], inputs: List[np.ndarray]) -> bool:
    tensors = [Tensor(x.copy(), requires_grad=True) for x in inputs]
    out = build(tensors)
    if out.data.size != 1:
        out = out.sum()
    out.backward()
    analytic = [t.grad.copy() for t in tensors]

    numeric: List[np.ndarray] = []
    for i, x in enumerate(inputs):
        x_copy = x.copy()

        def f(i=i, x_copy=x_copy) -> float:
            ts = [Tensor(inputs[j].copy() if j != i else x_copy) for j in range(len(inputs))]
            o = build(ts)
            return float(o.sum().data) if o.data.size != 1 else float(o.data)

        numeric.append(_numerical_grad(f, x_copy))

    ok = True
    max_err = 0.0
    for a, n in zip(analytic, numeric):
        err = float(np.max(np.abs(a - n)))
        max_err = max(max_err, err)
        if err > ATOL:
            ok = False
    status = "PASS" if ok else "FAIL"
    print(f"  [{status}] {name:<28s} max|Δ|={max_err:.2e}")
    return ok


def run_all() -> int:
    np.random.seed(0)
    results: List[bool] = []

    print("== tensor.py ops ==")
    results.append(_check("add", lambda t: t[0] + t[1], [np.random.randn(3, 4), np.random.randn(3, 4)]))
    results.append(_check("add (broadcast)", lambda t: t[0] + t[1], [np.random.randn(3, 4), np.random.randn(4)]))
    results.append(_check("sub", lambda t: t[0] - t[1], [np.random.randn(3, 4), np.random.randn(3, 4)]))
    results.append(_check("mul", lambda t: t[0] * t[1], [np.random.randn(3, 4), np.random.randn(3, 4)]))
    results.append(_check("mul (broadcast)", lambda t: t[0] * t[1], [np.random.randn(3, 4), np.random.randn(1, 4)]))
    results.append(_check("div", lambda t: t[0] / (t[1] + 2.0), [np.random.randn(3, 4), np.random.randn(3, 4)]))
    results.append(_check("pow", lambda t: t[0] ** 3, [np.random.randn(3, 4)]))
    results.append(_check("neg", lambda t: -t[0], [np.random.randn(3, 4)]))
    results.append(_check("matmul", lambda t: t[0] @ t[1], [np.random.randn(3, 5), np.random.randn(5, 4)]))
    results.append(_check("sum", lambda t: t[0].sum(), [np.random.randn(3, 4)]))
    results.append(_check("sum axis", lambda t: t[0].sum(axis=1), [np.random.randn(3, 4)]))
    results.append(_check("mean", lambda t: t[0].mean(), [np.random.randn(3, 4)]))
    results.append(_check("reshape", lambda t: t[0].reshape(12), [np.random.randn(3, 4)]))
    results.append(_check("transpose", lambda t: t[0].T, [np.random.randn(3, 4)]))
    results.append(_check("relu", lambda t: t[0].relu(), [np.random.randn(3, 4)]))
    results.append(_check("leaky_relu", lambda t: t[0].leaky_relu(0.1), [np.random.randn(3, 4)]))
    results.append(_check("sigmoid", lambda t: t[0].sigmoid(), [np.random.randn(3, 4)]))
    results.append(_check("tanh", lambda t: t[0].tanh(), [np.random.randn(3, 4)]))
    results.append(_check("exp", lambda t: t[0].exp(), [np.random.randn(3, 4)]))
    results.append(_check("log", lambda t: t[0].log(), [np.random.rand(3, 4) + 0.5]))

    passed = sum(results)
    total = len(results)
    print(f"\n{passed}/{total} checks passed.")
    return 0 if passed == total else 1


if __name__ == "__main__":
    raise SystemExit(run_all())
