"""Dataset utilities: MNIST loader, batching, and normalization."""

from __future__ import annotations

import gzip
import hashlib
import os
import struct
import urllib.request
from pathlib import Path
from typing import Iterator, Tuple

import numpy as np

from .tensor import Tensor

_MNIST_MIRRORS = [
    "https://storage.googleapis.com/cvdf-datasets/mnist/",
    "https://ossci-datasets.s3.amazonaws.com/mnist/",
    "http://yann.lecun.com/exdb/mnist/",
]
_MNIST_FILES = {
    "train_images": "train-images-idx3-ubyte.gz",
    "train_labels": "train-labels-idx1-ubyte.gz",
    "test_images": "t10k-images-idx3-ubyte.gz",
    "test_labels": "t10k-labels-idx1-ubyte.gz",
}
_MNIST_IMAGE_SIZE = 28
_MNIST_NUM_CLASSES = 10
_MNIST_PIXELS = _MNIST_IMAGE_SIZE * _MNIST_IMAGE_SIZE

_LOCAL_CSV_DIRS = ("mnist-main", "data", ".")
_LOCAL_CSV_FILES = ("mnist_train.csv", "mnist_test.csv")


def _download(url: str, dst: Path) -> None:
    if dst.exists():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "nanonet/0.1"})
    with urllib.request.urlopen(req, timeout=30) as r, open(dst, "wb") as f:
        f.write(r.read())


def _read_idx(path: Path) -> np.ndarray:
    with gzip.open(path, "rb") as f:
        magic, = struct.unpack(">I", f.read(4))
        if magic == 2051:  # images
            n, rows, cols = struct.unpack(">III", f.read(12))
            buf = f.read(n * rows * cols)
            return np.frombuffer(buf, dtype=np.uint8).reshape(n, rows, cols)
        if magic == 2049:  # labels
            n, = struct.unpack(">I", f.read(4))
            buf = f.read(n)
            return np.frombuffer(buf, dtype=np.uint8)
        raise ValueError(f"Unknown IDX magic number {magic} in {path}.")


def load_mnist_csv(
    train_csv: str | os.PathLike,
    test_csv: str | os.PathLike,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load MNIST from local CSV files."""

    def _parse(path: Path) -> Tuple[np.ndarray, np.ndarray]:
        if not path.exists():
            raise FileNotFoundError(f"MNIST CSV not found: {path}")
        arr = np.loadtxt(path, delimiter=",", dtype=np.int64)
        if arr.ndim != 2 or arr.shape[1] != _MNIST_PIXELS + 1:
            raise ValueError(
                f"Expected CSV with {_MNIST_PIXELS + 1} columns, got shape {arr.shape}."
            )
        labels = arr[:, 0].astype(np.int64)
        images = arr[:, 1:].astype(np.uint8).reshape(-1, _MNIST_IMAGE_SIZE, _MNIST_IMAGE_SIZE)
        return images, labels

    x_train, y_train = _parse(Path(train_csv))
    x_test, y_test = _parse(Path(test_csv))
    return x_train, y_train, x_test, y_test


def _find_local_csvs() -> Tuple[Path, Path] | None:
    project_root = Path(__file__).resolve().parent.parent
    search_roots = [Path.cwd(), project_root]
    for root in search_roots:
        for sub in _LOCAL_CSV_DIRS:
            d = root / sub
            train = d / "mnist_train.csv"
            test = d / "mnist_test.csv"
            if train.exists() and test.exists():
                return train, test
    return None


def download_mnist(
    cache_dir: str | os.PathLike = "~/.nanonet/mnist",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load MNIST, trying local CSVs first and falling back to mirrors."""
    local = _find_local_csvs()
    if local is not None:
        train_csv, test_csv = local
        print(f"Loading MNIST from local CSV: {train_csv.parent}")
        return load_mnist_csv(train_csv, test_csv)

    cache = Path(os.path.expanduser(str(cache_dir)))
    paths: dict[str, Path] = {}
    errors: list[str] = []
    for key, fname in _MNIST_FILES.items():
        dst = cache / fname
        if not dst.exists():
            last_err: Exception | None = None
            for mirror in _MNIST_MIRRORS:
                try:
                    _download(mirror + fname, dst)
                    last_err = None
                    break
                except Exception as e:
                    last_err = e
            if last_err is not None and not dst.exists():
                errors.append(f"  - {fname}: {last_err}")
        paths[key] = dst

    if errors:
        raise RuntimeError(
            "Failed to download MNIST from any mirror.\n"
            + "\n".join(errors)
            + "\nFix: place mnist_train.csv and mnist_test.csv in mnist-main/."
        )

    x_train = _read_idx(paths["train_images"])
    y_train = _read_idx(paths["train_labels"]).astype(np.int64)
    x_test = _read_idx(paths["test_images"])
    y_test = _read_idx(paths["test_labels"]).astype(np.int64)
    return x_train, y_train, x_test, y_test


def normalize(x: np.ndarray, mean: float | None = None, std: float | None = None) -> np.ndarray:
    """Normalize input data to zero-mean and unit-variance."""
    x = x.astype(np.float64)
    m = float(x.mean()) if mean is None else mean
    s = float(x.std()) if std is None else std
    if s == 0:
        raise ValueError("normalize() received data with zero variance.")
    return (x - m) / s


class DataLoader:
    """Minibatch loader for wrapping input features and targets."""

    def __init__(
        self,
        x: np.ndarray,
        y: np.ndarray,
        batch_size: int = 64,
        shuffle: bool = True,
        drop_last: bool = False,
    ) -> None:
        if len(x) != len(y):
            raise ValueError(f"x and y must have same length, got {len(x)} vs {len(y)}.")
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}.")
        self.x = x
        self.y = y
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.drop_last = drop_last

    def __len__(self) -> int:
        n = len(self.x)
        if self.drop_last:
            return n // self.batch_size
        return (n + self.batch_size - 1) // self.batch_size

    def __iter__(self) -> Iterator[Tuple[Tensor, np.ndarray]]:
        n = len(self.x)
        idx = np.random.permutation(n) if self.shuffle else np.arange(n)
        for start in range(0, n, self.batch_size):
            end = start + self.batch_size
            if end > n and self.drop_last:
                break
            sl = idx[start:end]
            yield Tensor(self.x[sl]), self.y[sl]
