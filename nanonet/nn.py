"""Layers, activations, losses, and the Module base class."""

from __future__ import annotations

import math
from typing import Iterator, List, Optional, Tuple

import numpy as np

from .tensor import Tensor


class Module:
    """Base class for all neural network modules."""

    def __init__(self) -> None:
        self._training: bool = True

    def __call__(self, *args, **kwargs) -> Tensor:
        return self.forward(*args, **kwargs)

    def forward(self, *args, **kwargs) -> Tensor:
        raise NotImplementedError

    def parameters(self) -> Iterator[Tensor]:
        seen: set[int] = set()
        for value in self._iter_members():
            if isinstance(value, Tensor) and value.requires_grad and id(value) not in seen:
                seen.add(id(value))
                yield value
            elif isinstance(value, Module):
                for p in value.parameters():
                    if id(p) not in seen:
                        seen.add(id(p))
                        yield p
            elif isinstance(value, (list, tuple)):
                for item in value:
                    if isinstance(item, Module):
                        for p in item.parameters():
                            if id(p) not in seen:
                                seen.add(id(p))
                                yield p
                    elif isinstance(item, Tensor) and item.requires_grad and id(item) not in seen:
                        seen.add(id(item))
                        yield item

    def _iter_members(self) -> Iterator[object]:
        for v in self.__dict__.values():
            yield v

    def zero_grad(self) -> None:
        for p in self.parameters():
            p.zero_grad()

    def train(self, mode: bool = True) -> "Module":
        self._training = mode
        for v in self._iter_members():
            if isinstance(v, Module):
                v.train(mode)
            elif isinstance(v, (list, tuple)):
                for item in v:
                    if isinstance(item, Module):
                        item.train(mode)
        return self

    def eval(self) -> "Module":
        return self.train(False)

    @property
    def training(self) -> bool:
        return self._training

    def state_dict(self) -> dict:
        return {f"p{i}": p.data for i, p in enumerate(self.parameters())}

    def load_state_dict(self, state: dict) -> None:
        for i, p in enumerate(self.parameters()):
            key = f"p{i}"
            if key not in state:
                raise KeyError(f"Missing parameter '{key}' in state_dict.")
            arr = np.asarray(state[key])
            if arr.shape != p.data.shape:
                raise ValueError(
                    f"Shape mismatch for '{key}': expected {p.data.shape}, got {arr.shape}."
                )
            p.data[...] = arr


# --------------------------------------------------------------------------
# Layers
# --------------------------------------------------------------------------

class Linear(Module):
    """Fully-connected linear layer."""

    def __init__(self, in_features: int, out_features: int, bias: bool = True) -> None:
        super().__init__()
        if in_features <= 0 or out_features <= 0:
            raise ValueError(
                f"Linear requires positive in/out features, got "
                f"in={in_features}, out={out_features}."
            )
        self.in_features = in_features
        self.out_features = out_features

        bound_w = math.sqrt(6.0 / ((1 + 5) * in_features))
        w = np.random.uniform(-bound_w, bound_w, size=(out_features, in_features))
        self.weight: Tensor = Tensor(w, requires_grad=True)

        if bias:
            bound_b = 1.0 / math.sqrt(in_features)
            b = np.random.uniform(-bound_b, bound_b, size=(out_features,))
            self.bias: Optional[Tensor] = Tensor(b, requires_grad=True)
        else:
            self.bias = None

    def forward(self, x: Tensor) -> Tensor:
        # Strict input check (requires ndim == 2)
        if x.ndim != 2 or x.shape[1] != self.in_features:
            raise ValueError(
                f"Linear expected input of shape (N, {self.in_features}), got shape {x.shape}."
            )
        out = x @ self.weight.T
        if self.bias is not None:
            out = out + self.bias
        return out


class ReLU(Module):
    """Rectified linear unit: max(0, x)."""

    def forward(self, x: Tensor) -> Tensor:
        return x.relu()


class Sigmoid(Module):
    """Logistic sigmoid: 1 / (1 + exp(-x))."""

    def forward(self, x: Tensor) -> Tensor:
        return x.sigmoid()


class Tanh(Module):
    """Hyperbolic tangent activation."""

    def forward(self, x: Tensor) -> Tensor:
        return x.tanh()


class Sequential(Module):
    """Chains multiple modules sequentially."""

    def __init__(self, *layers: Module) -> None:
        super().__init__()
        self.layers: List[Module] = list(layers)

    def forward(self, x: Tensor) -> Tensor:
        for layer in self.layers:
            x = layer(x)
        return x

    def __getitem__(self, idx: int) -> Module:
        return self.layers[idx]

    def __len__(self) -> int:
        return len(self.layers)


# --------------------------------------------------------------------------
# Losses
# --------------------------------------------------------------------------

class MSELoss(Module):
    """Mean squared error loss."""

    def forward(self, pred: Tensor, target: Tensor) -> Tensor:
        if not isinstance(target, Tensor):
            target = Tensor(target)
        if pred.shape != target.shape:
            raise ValueError(
                f"MSELoss shape mismatch: pred {pred.shape} vs target {target.shape}."
            )
        diff = pred - target
        return (diff * diff).mean()
