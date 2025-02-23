"""NanoNet: neural networks from scratch, NumPy only."""

from . import data, nn, optim
from .tensor import Tensor

__all__ = ["Tensor", "nn", "optim", "data"]
__version__ = "0.1.0"
