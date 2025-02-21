"""N-dimensional tensor with closure-based reverse-mode autograd."""

from __future__ import annotations

from typing import Callable, Iterable, Optional, Sequence, Tuple, Union

import numpy as np

ArrayLike = Union[np.ndarray, "Tensor", float, int, list, tuple]


def _unbroadcast(grad: np.ndarray, shape: Tuple[int, ...]) -> np.ndarray:
    """Sum grad so its shape matches parent shape after broadcasting."""
    while grad.ndim > len(shape):
        grad = grad.sum(axis=0)
    for axis, dim in enumerate(shape):
        if dim == 1 and grad.shape[axis] != 1:
            grad = grad.sum(axis=axis, keepdims=True)
    return grad.reshape(shape)


class Tensor:
    """A NumPy-backed tensor that records operations for autograd."""

    __slots__ = ("data", "grad", "requires_grad", "_backward", "_prev", "_op")

    def __init__(
        self,
        data: ArrayLike,
        requires_grad: bool = False,
        _children: Tuple["Tensor", ...] = (),
        _op: str = "",
    ) -> None:
        if isinstance(data, Tensor):
            arr = data.data
        else:
            arr = np.asarray(data, dtype=np.float64)
        self.data: np.ndarray = arr
        self.grad: Optional[np.ndarray] = None
        self.requires_grad: bool = requires_grad
        self._backward: Callable[[], None] = lambda: None
        self._prev: Tuple[Tensor, ...] = _children
        self._op: str = _op

    @property
    def shape(self) -> Tuple[int, ...]:
        return self.data.shape

    @property
    def ndim(self) -> int:
        return self.data.ndim

    @property
    def size(self) -> int:
        return self.data.size

    def __repr__(self) -> str:
        return f"Tensor(shape={self.shape}, requires_grad={self.requires_grad})"

    def _ensure_tensor(self, other: ArrayLike) -> "Tensor":
        return other if isinstance(other, Tensor) else Tensor(other)

    def _accumulate(self, g: np.ndarray) -> None:
        if self.grad is None:
            self.grad = np.zeros_like(self.data)
        self.grad += g

    def __add__(self, other: ArrayLike) -> "Tensor":
        other = self._ensure_tensor(other)
        out = Tensor(
            self.data + other.data,
            requires_grad=self.requires_grad or other.requires_grad,
            _children=(self, other),
            _op="add",
        )

        def _backward() -> None:
            if out.grad is None:
                return
            if self.requires_grad:
                self._accumulate(_unbroadcast(out.grad, self.shape))
            if other.requires_grad:
                other._accumulate(_unbroadcast(out.grad, other.shape))

        out._backward = _backward
        return out

    def __mul__(self, other: ArrayLike) -> "Tensor":
        other = self._ensure_tensor(other)
        out = Tensor(
            self.data * other.data,
            requires_grad=self.requires_grad or other.requires_grad,
            _children=(self, other),
            _op="mul",
        )

        def _backward() -> None:
            if out.grad is None:
                return
            if self.requires_grad:
                self._accumulate(_unbroadcast(other.data * out.grad, self.shape))
            if other.requires_grad:
                other._accumulate(_unbroadcast(self.data * out.grad, other.shape))

        out._backward = _backward
        return out

    def __pow__(self, power: Union[int, float]) -> "Tensor":
        if not isinstance(power, (int, float)):
            raise TypeError(
                f"Tensor ** expects an int or float exponent, got {type(power).__name__}."
            )
        out = Tensor(
            self.data ** power,
            requires_grad=self.requires_grad,
            _children=(self,),
            _op=f"pow{power}",
        )

        def _backward() -> None:
            if out.grad is None or not self.requires_grad:
                return
            self._accumulate(power * (self.data ** (power - 1)) * out.grad)

        out._backward = _backward
        return out

    def __neg__(self) -> "Tensor":
        return self * -1.0

    def __sub__(self, other: ArrayLike) -> "Tensor":
        return self + (-self._ensure_tensor(other))

    def __rsub__(self, other: ArrayLike) -> "Tensor":
        return self._ensure_tensor(other) + (-self)

    def __truediv__(self, other: ArrayLike) -> "Tensor":
        other = self._ensure_tensor(other)
        return self * (other ** -1)

    def __rtruediv__(self, other: ArrayLike) -> "Tensor":
        return self._ensure_tensor(other) * (self ** -1)

    __radd__ = __add__
    __rmul__ = __mul__

    def __matmul__(self, other: "Tensor") -> "Tensor":
        other = self._ensure_tensor(other)
        out = Tensor(
            self.data @ other.data,
            requires_grad=self.requires_grad or other.requires_grad,
            _children=(self, other),
            _op="matmul",
        )

        def _backward() -> None:
            if out.grad is None:
                return
            g = out.grad
            a, b = self.data, other.data
            if self.requires_grad:
                if a.ndim == 1 and b.ndim == 1:
                    self._accumulate(g * b)
                elif b.ndim == 1:
                    self._accumulate(np.outer(g, b) if a.ndim == 1 else g[..., None] * b)
                else:
                    self._accumulate(g @ np.swapaxes(b, -1, -2))
            if other.requires_grad:
                if a.ndim == 1 and b.ndim == 1:
                    other._accumulate(g * a)
                elif a.ndim == 1:
                    other._accumulate(np.outer(a, g) if b.ndim == 1 else a[..., None] * g)
                else:
                    grad_b = np.swapaxes(a, -1, -2) @ g
                    other._accumulate(_unbroadcast(grad_b, b.shape))

        out._backward = _backward
        return out

    def sum(
        self,
        axis: Optional[Union[int, Tuple[int, ...]]] = None,
        keepdims: bool = False,
    ) -> "Tensor":
        out = Tensor(
            self.data.sum(axis=axis, keepdims=keepdims),
            requires_grad=self.requires_grad,
            _children=(self,),
            _op="sum",
        )

        def _backward() -> None:
            if out.grad is None or not self.requires_grad:
                return
            g = out.grad
            if axis is not None and not keepdims:
                axes = (axis,) if isinstance(axis, int) else tuple(axis)
                shape = list(self.shape)
                for ax in axes:
                    shape[ax] = 1
                g = g.reshape(shape)
            self._accumulate(np.broadcast_to(g, self.shape).copy())

        out._backward = _backward
        return out

    def mean(
        self,
        axis: Optional[Union[int, Tuple[int, ...]]] = None,
        keepdims: bool = False,
    ) -> "Tensor":
        if axis is None:
            denom = self.data.size
        else:
            axes = (axis,) if isinstance(axis, int) else tuple(axis)
            denom = int(np.prod([self.shape[a] for a in axes]))
        return self.sum(axis=axis, keepdims=keepdims) * (1.0 / denom)

    def reshape(self, *shape: int) -> "Tensor":
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            shape = tuple(shape[0])
        new = self.data.reshape(*shape)
        out = Tensor(new, requires_grad=self.requires_grad, _children=(self,), _op="reshape")
        original_shape = self.shape

        def _backward() -> None:
            if out.grad is None or not self.requires_grad:
                return
            self._accumulate(out.grad.reshape(original_shape))

        out._backward = _backward
        return out

    def transpose(self, *axes: int) -> "Tensor":
        perm: Optional[Tuple[int, ...]] = tuple(axes) if axes else None
        out = Tensor(
            self.data.transpose(perm) if perm else self.data.T,
            requires_grad=self.requires_grad,
            _children=(self,),
            _op="transpose",
        )

        def _backward() -> None:
            if out.grad is None or not self.requires_grad:
                return
            if perm is None:
                self._accumulate(out.grad.T)
            else:
                inv = np.argsort(perm)
                self._accumulate(out.grad.transpose(inv))

        out._backward = _backward
        return out

    @property
    def T(self) -> "Tensor":
        return self.transpose()

    def relu(self) -> "Tensor":
        out = Tensor(
            np.maximum(self.data, 0.0),
            requires_grad=self.requires_grad,
            _children=(self,),
            _op="relu",
        )

        def _backward() -> None:
            if out.grad is None or not self.requires_grad:
                return
            self._accumulate((self.data > 0.0).astype(self.data.dtype) * out.grad)

        out._backward = _backward
        return out

    def leaky_relu(self, negative_slope: float = 0.01) -> "Tensor":
        d = self.data
        out_data = np.where(d > 0.0, d, negative_slope * d)
        out = Tensor(out_data, requires_grad=self.requires_grad, _children=(self,), _op="lrelu")

        def _backward() -> None:
            if out.grad is None or not self.requires_grad:
                return
            mask = np.where(d > 0.0, 1.0, negative_slope)
            self._accumulate(mask * out.grad)

        out._backward = _backward
        return out

    def sigmoid(self) -> "Tensor":
        d = self.data
        pos = d >= 0
        out_data = np.empty_like(d)
        out_data[pos] = 1.0 / (1.0 + np.exp(-d[pos]))
        e = np.exp(d[~pos])
        out_data[~pos] = e / (1.0 + e)
        out = Tensor(out_data, requires_grad=self.requires_grad, _children=(self,), _op="sigmoid")

        def _backward() -> None:
            if out.grad is None or not self.requires_grad:
                return
            self._accumulate(out_data * (1.0 - out_data) * out.grad)

        out._backward = _backward
        return out

    def tanh(self) -> "Tensor":
        out_data = np.tanh(self.data)
        out = Tensor(out_data, requires_grad=self.requires_grad, _children=(self,), _op="tanh")

        def _backward() -> None:
            if out.grad is None or not self.requires_grad:
                return
            self._accumulate((1.0 - out_data ** 2) * out.grad)

        out._backward = _backward
        return out

    def exp(self) -> "Tensor":
        out_data = np.exp(self.data)
        out = Tensor(out_data, requires_grad=self.requires_grad, _children=(self,), _op="exp")

        def _backward() -> None:
            if out.grad is None or not self.requires_grad:
                return
            self._accumulate(out_data * out.grad)

        out._backward = _backward
        return out

    def log(self) -> "Tensor":
        out = Tensor(np.log(self.data), requires_grad=self.requires_grad, _children=(self,), _op="log")

        def _backward() -> None:
            if out.grad is None or not self.requires_grad:
                return
            self._accumulate((1.0 / self.data) * out.grad)

        out._backward = _backward
        return out

    def backward(self, grad: Optional[np.ndarray] = None) -> None:
        """Run reverse-mode autodiff from this tensor."""
        if grad is None:
            if self.data.size != 1:
                raise RuntimeError(
                    "backward() called on a non-scalar Tensor without an explicit "
                    f"grad argument (output shape={self.shape})."
                )
            grad = np.ones_like(self.data)
        self.grad = grad if self.grad is None else self.grad + grad

        topo: list[Tensor] = []
        visited: set[int] = set()

        def build(v: Tensor) -> None:
            if id(v) in visited:
                return
            visited.add(id(v))
            for p in v._prev:
                build(p)
            topo.append(v)

        build(self)
        for node in reversed(topo):
            node._backward()

    def zero_grad(self) -> None:
        self.grad = None

    @staticmethod
    def zeros(*shape: int, requires_grad: bool = False) -> "Tensor":
        return Tensor(np.zeros(shape, dtype=np.float64), requires_grad=requires_grad)

    @staticmethod
    def ones(*shape: int, requires_grad: bool = False) -> "Tensor":
        return Tensor(np.ones(shape, dtype=np.float64), requires_grad=requires_grad)

    @staticmethod
    def randn(*shape: int, requires_grad: bool = False) -> "Tensor":
        return Tensor(np.random.randn(*shape), requires_grad=requires_grad)
