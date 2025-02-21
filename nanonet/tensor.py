"""N-dimensional tensor with closure-based reverse-mode autograd."""

from __future__ import annotations

from typing import Callable, Iterable, Optional, Tuple, Union

import numpy as np

ArrayLike = Union[np.ndarray, "Tensor", float, int, list, tuple]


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
                self._accumulate(out.grad)
            if other.requires_grad:
                other._accumulate(out.grad)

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
                self._accumulate(other.data * out.grad)
            if other.requires_grad:
                other._accumulate(self.data * out.grad)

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
