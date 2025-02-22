"""Numerical gradient check for operations in nanonet.tensor."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Callable, List, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from nanonet import Tensor
from nanonet.nn import CrossEntropyLoss, Linear, MSELoss, ReLU, Sequential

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

    print("\n== nn.py modules ==")
    np.random.seed(1)
    lin = Linear(5, 4)

    def linear_fwd(t: List[Tensor]) -> Tensor:
        return lin(t[0])

    results.append(_check("Linear (input grad)", linear_fwd, [np.random.randn(2, 5)]))

    def linear_param(t: List[Tensor]) -> Tensor:
        lin.weight = t[0]
        lin.bias = t[1]
        x = Tensor(np.random.RandomState(7).randn(2, 5))
        return lin(x).sum()

    results.append(_check(
        "Linear (W,b grads)",
        linear_param,
        [np.random.randn(4, 5), np.random.randn(4)],
    ))

    def relu_fwd(t: List[Tensor]) -> Tensor:
        return ReLU()(t[0])

    results.append(_check("ReLU module", relu_fwd, [np.random.randn(3, 4)]))

    def mse_fwd(t: List[Tensor]) -> Tensor:
        target = Tensor(np.random.RandomState(2).randn(3, 4))
        return MSELoss()(t[0], target)

    results.append(_check("MSELoss", mse_fwd, [np.random.randn(3, 4)]))

    def ce_fwd(t: List[Tensor]) -> Tensor:
        target = np.array([0, 2, 1, 3])
        return CrossEntropyLoss()(t[0], target)

    results.append(_check("CrossEntropyLoss", ce_fwd, [np.random.randn(4, 5)]))

    net = Sequential(Linear(5, 6), ReLU(), Linear(6, 3))
    deep_target = np.array([0, 2, 1])

    def deep_fwd(t: List[Tensor]) -> Tensor:
        return CrossEntropyLoss()(net(t[0]), deep_target)

    results.append(_check("Sequential MLP+CE", deep_fwd, [np.random.randn(3, 5)]))

    passed = sum(results)
    total = len(results)
    print(f"\n{passed}/{total} checks passed.")
    return 0 if passed == total else 1


if __name__ == "__main__":
    raise SystemExit(run_all())
