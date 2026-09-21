#!/usr/bin/env python3
"""
data.py -- MNIST loader (no framework dependency).

Project : FPGA Systolic-Array AI Accelerator
Phase   : 1, Track B (support module)

MNIST ships as the IDX format: a tiny big-endian header followed by raw bytes.
Parsing it directly is ~20 lines and removes a torch/torchvision dependency from
the critical path -- which matters because later phases run this same code on
the PYNQ board's ARM core, where installing PyTorch is painful and pointless.

The files are cached under python/data/mnist/ after the first download.
"""

from __future__ import annotations

import gzip
import pathlib
import urllib.request

import numpy as np

DATA_DIR = pathlib.Path(__file__).resolve().parent / "data" / "mnist"

FILES = {
    "train_x": "train-images-idx3-ubyte.gz",
    "train_y": "train-labels-idx1-ubyte.gz",
    "test_x":  "t10k-images-idx3-ubyte.gz",
    "test_y":  "t10k-labels-idx1-ubyte.gz",
}

# Tried in order. yann.lecun.com (the original home) has been unreliable since
# 2024, so a GitHub mirror is listed first.
MIRRORS = [
    "https://raw.githubusercontent.com/fgnt/mnist/master/",
    "https://ossci-datasets.s3.amazonaws.com/mnist/",
    "https://storage.googleapis.com/cvdf-datasets/mnist/",
]


def _download(fname: str, dest: pathlib.Path) -> None:
    last = None
    for base in MIRRORS:
        try:
            print(f"  downloading {fname} from {base} ...")
            urllib.request.urlretrieve(base + fname, dest)
            if dest.stat().st_size > 1000:
                return
        except Exception as exc:                     # noqa: BLE001
            last = exc
    raise RuntimeError(
        f"could not download {fname} from any mirror (last error: {last}). "
        f"Download it manually into {DATA_DIR}."
    )


def _read_idx(path: pathlib.Path) -> np.ndarray:
    """Parse one IDX file. Header is big-endian: magic, then one dim per axis."""
    with gzip.open(path, "rb") as f:
        magic = int.from_bytes(f.read(4), "big")
        ndim = magic & 0xFF                          # low byte = number of dims
        dtype_code = (magic >> 8) & 0xFF             # 0x08 = unsigned byte
        if dtype_code != 0x08:
            raise ValueError(f"{path.name}: unexpected IDX dtype {dtype_code:#x}")
        dims = [int.from_bytes(f.read(4), "big") for _ in range(ndim)]
        buf = f.read()
    arr = np.frombuffer(buf, dtype=np.uint8)
    expected = int(np.prod(dims))
    if arr.size != expected:
        raise ValueError(f"{path.name}: expected {expected} bytes, got {arr.size}")
    return arr.reshape(dims)


def load_mnist(flatten: bool = True, normalise: bool = True):
    """Return (train_x, train_y, test_x, test_y).

    Images are float32 in [0, 1] when `normalise`, else raw uint8 in [0, 255].
    """
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    out = {}
    for key, fname in FILES.items():
        path = DATA_DIR / fname
        if not path.exists():
            _download(fname, path)
        out[key] = _read_idx(path)

    tx, ty = out["train_x"], out["train_y"]
    ex, ey = out["test_x"], out["test_y"]

    if flatten:
        tx = tx.reshape(tx.shape[0], -1)
        ex = ex.reshape(ex.shape[0], -1)
    if normalise:
        # /255 keeps everything in [0,1]. The exact scale barely matters for
        # float training, but it IS the number quantize.py calibrates against,
        # so it must be applied identically in both places.
        tx = tx.astype(np.float32) / 255.0
        ex = ex.astype(np.float32) / 255.0

    return tx, ty.astype(np.int64), ex, ey.astype(np.int64)


if __name__ == "__main__":
    tx, ty, ex, ey = load_mnist()
    print(f"train {tx.shape} {tx.dtype}  labels {ty.shape}")
    print(f"test  {ex.shape} {ex.dtype}  labels {ey.shape}")
    print(f"pixel range [{tx.min():.3f}, {tx.max():.3f}]")
    print(f"label histogram (train): {np.bincount(ty)}")
