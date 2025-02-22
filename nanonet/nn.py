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
        """Yield all trainable Tensor parameters in this subtree."""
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

        # Kaiming uniform init.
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
        if x.ndim < 2 or x.shape[-1] != self.in_features:
            raise ValueError(
                f"Linear expected input with last dim {self.in_features}, "
                f"got shape {x.shape}. Did you forget to flatten?"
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


class LeakyReLU(Module):
    """LeakyReLU activation with negative slope."""

    def __init__(self, negative_slope: float = 0.01) -> None:
        super().__init__()
        self.negative_slope = negative_slope

    def forward(self, x: Tensor) -> Tensor:
        return x.leaky_relu(self.negative_slope)


class Dropout(Module):
    """Inverted dropout layer (active only during training)."""

    def __init__(self, p: float = 0.5) -> None:
        super().__init__()
        if not 0.0 <= p < 1.0:
            raise ValueError(f"Dropout p must be in [0, 1), got {p}.")
        self.p = p

    def forward(self, x: Tensor) -> Tensor:
        if not self.training or self.p == 0.0:
            return x
        keep = 1.0 - self.p
        mask = (np.random.rand(*x.shape) < keep).astype(np.float64) / keep
        return x * Tensor(mask)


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


class CrossEntropyLoss(Module):
    """Cross-entropy loss fused with softmax for numerical stability."""

    def forward(self, logits: Tensor, target) -> Tensor:
        if logits.ndim != 2:
            raise ValueError(
                f"CrossEntropyLoss expects logits of shape (N, C), got {logits.shape}."
            )
        if isinstance(target, Tensor):
            target_arr = target.data.astype(np.int64)
        else:
            target_arr = np.asarray(target, dtype=np.int64)
        n, c = logits.shape
        if target_arr.shape != (n,):
            raise ValueError(
                f"target shape must be ({n},) to match logits {logits.shape}, got {target_arr.shape}."
            )
        if target_arr.min() < 0 or target_arr.max() >= c:
            raise ValueError(
                f"target contains class index out of range [0, {c})."
            )

        # Log-sum-exp trick for numerical stability.
        max_logit = Tensor(logits.data.max(axis=1, keepdims=True))
        shifted = logits - max_logit
        exp = shifted.exp()
        sum_exp = exp.sum(axis=1, keepdims=True)
        log_sum_exp = sum_exp.log()
        log_probs = shifted - log_sum_exp

        # Gather true class log-probs.
        onehot = np.zeros((n, c), dtype=np.float64)
        onehot[np.arange(n), target_arr] = 1.0
        nll = -(log_probs * Tensor(onehot)).sum(axis=1)
        return nll.mean()
