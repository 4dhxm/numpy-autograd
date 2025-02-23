"""Predict the digit in an image file using the saved NanoNet weights."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from nanonet import Tensor
from nanonet.nn import Linear, ReLU, Sequential

_IMAGE_PIXELS = 784
_NUM_CLASSES = 10

_TRAIN_MEAN = 33.318421449829934
_TRAIN_STD = 78.56748998339798


def _png_to_numpy(path: Path) -> np.ndarray:
    """Decode a PNG file to a float64 (H, W) grayscale array using stdlib only."""
    import struct
    import zlib

    with open(path, "rb") as f:
        raw = f.read()

    if raw[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError(f"{path} is not a valid PNG file.")

    pos = 8
    idat_chunks: list[bytes] = []
    width = height = bit_depth = color_type = 0

    while pos < len(raw):
        length = struct.unpack(">I", raw[pos:pos+4])[0]
        chunk_type = raw[pos+4:pos+8]
        data = raw[pos+8:pos+8+length]
        pos += 12 + length

        if chunk_type == b"IHDR":
            width, height = struct.unpack(">II", data[:8])
            bit_depth, color_type = data[8], data[9]
        elif chunk_type == b"IDAT":
            idat_chunks.append(data)
        elif chunk_type == b"IEND":
            break

    if bit_depth != 8:
        raise ValueError(f"Only 8-bit PNGs supported, got bit_depth={bit_depth}.")

    if color_type == 3:
        raise ValueError("Indexed-color (palette) PNGs are not supported.")

    channels = {0: 1, 2: 3, 4: 2, 6: 4}[color_type]

    compressed = b"".join(idat_chunks)
    scanlines_raw = zlib.decompress(compressed)

    stride = width * channels
    rows: list[np.ndarray] = []
    offset = 0
    prev = np.zeros(stride, dtype=np.uint8)

    for _ in range(height):
        ftype = scanlines_raw[offset]
        offset += 1
        row = np.frombuffer(scanlines_raw[offset:offset+stride], dtype=np.uint8).copy()
        offset += stride

        if ftype == 0:
            pass
        elif ftype == 1:
            for i in range(channels, stride):
                row[i] = (row[i] + row[i - channels]) & 0xFF
        elif ftype == 2:
            row = ((row.astype(np.int16) + prev.astype(np.int16)) & 0xFF).astype(np.uint8)
        elif ftype == 3:
            for i in range(stride):
                a = row[i - channels] if i >= channels else 0
                b = int(prev[i])
                row[i] = (row[i] + (a + b) // 2) & 0xFF
        elif ftype == 4:
            def paeth(a: int, b: int, c: int) -> int:
                p = a + b - c
                pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
                return a if pa <= pb and pa <= pc else (b if pb <= pc else c)
            for i in range(stride):
                a = int(row[i - channels]) if i >= channels else 0
                b = int(prev[i])
                c = int(prev[i - channels]) if i >= channels else 0
                row[i] = (row[i] + paeth(a, b, c)) & 0xFF
        else:
            raise ValueError(f"Unknown PNG filter type {ftype}.")

        rows.append(row.copy())
        prev = row

    pixels = np.stack(rows, axis=0).astype(np.float64)
    pixels = pixels.reshape(height, width, channels)

    if color_type == 0:
        gray = pixels[:, :, 0]
    elif color_type == 4:
        gray = pixels[:, :, 0]
    elif color_type == 2:
        gray = 0.299 * pixels[:, :, 0] + 0.587 * pixels[:, :, 1] + 0.114 * pixels[:, :, 2]
    else:
        gray = 0.299 * pixels[:, :, 0] + 0.587 * pixels[:, :, 1] + 0.114 * pixels[:, :, 2]

    return gray


def _resize_28x28(gray: np.ndarray) -> np.ndarray:
    """Downsample (H, W) to (28, 28) by area averaging."""
    h, w = gray.shape
    th, tw = 28, 28
    out = np.zeros((th, tw), dtype=np.float64)
    for r in range(th):
        r0 = int(r * h / th)
        r1 = int((r + 1) * h / th)
        r1 = max(r1, r0 + 1)
        for c in range(tw):
            c0 = int(c * w / tw)
            c1 = int((c + 1) * w / tw)
            c1 = max(c1, c0 + 1)
            out[r, c] = gray[r0:r1, c0:c1].mean()
    return out


def load_image(path: str | Path) -> np.ndarray:
    """Load a PNG and return a (28, 28) array ready for the model."""
    path = Path(path)
    gray = _png_to_numpy(path)
    arr = _resize_28x28(gray)

    if arr.mean() > 127:
        arr = 255.0 - arr

    return arr


def load_model(weights_path: str | Path, hidden: int = 256) -> Sequential:
    """Rebuild MLP and load weights from a .npz file."""
    model = Sequential(
        Linear(_IMAGE_PIXELS, hidden),
        ReLU(),
        Linear(hidden, 128),
        ReLU(),
        Linear(128, _NUM_CLASSES),
    )
    state = dict(np.load(weights_path))
    model.load_state_dict(state)
    model.eval()
    return model


def predict(image_arr: np.ndarray, model: Sequential) -> tuple[int, np.ndarray]:
    """Run a single (28, 28) image through the model."""
    flat = image_arr.flatten()
    normalized = (flat - _TRAIN_MEAN) / _TRAIN_STD
    x = Tensor(normalized.reshape(1, _IMAGE_PIXELS))
    logits = model(x)

    lg = logits.data[0]
    lg -= lg.max()
    probs = np.exp(lg) / np.exp(lg).sum()
    return int(probs.argmax()), probs


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict a digit from an image.")
    parser.add_argument("image", help="Path to any image file (PNG).")
    parser.add_argument("--weights", default="best_model.npz", help="Saved .npz weights.")
    parser.add_argument("--hidden", type=int, default=256, help="Hidden size used during training.")
    parser.add_argument("--show", action="store_true", help="Display the preprocessed 28x28 image.")
    args = parser.parse_args()

    img_path = Path(args.image)
    if not img_path.exists():
        raise FileNotFoundError(f"Image not found: {img_path}")

    weights_path = Path(args.weights)
    if not weights_path.exists():
        raise FileNotFoundError(
            f"Weights not found: {weights_path}\nRun train.py first."
        )

    arr = load_image(img_path)
    model = load_model(weights_path, hidden=args.hidden)
    digit, probs = predict(arr, model)

    print(f"\nImage : {img_path}")
    print(f"Prediction : {digit}  (confidence {probs[digit]*100:.1f}%)\n")
    print("All class probabilities:")
    for i, p in enumerate(probs):
        bar = "█" * int(p * 40)
        marker = " ← predicted" if i == digit else ""
        print(f"  {i}: {bar:<40s} {p*100:5.1f}%{marker}")

    if args.show:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8, 3))
        ax1.imshow(arr, cmap="gray", vmin=0, vmax=255)
        ax1.set_title("Input (28×28, MNIST-style)")
        ax1.axis("off")
        ax2.bar(range(10), probs, color=["crimson" if i == digit else "steelblue" for i in range(10)])
        ax2.set_xticks(range(10))
        ax2.set_xlabel("digit")
        ax2.set_ylabel("probability")
        ax2.set_title(f"Prediction: {digit}  ({probs[digit]*100:.1f}%)")
        plt.tight_layout()
        out_png = Path(args.image).stem + "_prediction.png"
        plt.savefig(out_png, dpi=120, bbox_inches="tight")
        print(f"\nSaved visualisation to {out_png}")


if __name__ == "__main__":
    main()
