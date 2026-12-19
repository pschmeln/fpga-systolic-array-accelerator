#!/usr/bin/env python3
"""
e4_export.py -- PC side of E4: the int8 MLP, all 10,000 MNIST test images and
the golden intermediate tensors for every one of them, in one file for the board.

Project : FPGA Systolic-Array AI Accelerator
Item    : E4 (all 10,000 test images on the board, bit-exact, 98.01%)

Same content and layout as e3d_export.py (it reuses that file's functions), but
x_test / y_test / ref_test_* hold all 10,000 images instead of the first 1,000,
and there are no edge cases (E3d covered them; every real edge image is in the
10,000 anyway). Written compressed (most pixels are 0).

The QuantMLP is rebuilt from python/artifacts/mlp_int8.npz (no calibration) and
must reproduce the stored integer accuracy (98.01%) on all 10,000 images before
anything is written.

USAGE (in WSL, from the repo root)
    .venv/bin/python python/e4_export.py
"""

from __future__ import annotations

import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from data import load_mnist                      # noqa: E402
from e3d_export import ART, golden, model_from_npz  # noqa: E402

OUT = HERE.parents[0] / "sw" / "e4_data.npz"


def main() -> None:
    q, d = model_from_npz(ART / "mlp_int8.npz")
    _, _, ex, ey = load_mnist()

    g = golden(q, ex)
    correct = int((g["pred"] == ey).sum())
    stored = float(d["int_acc_integer"])
    print(f"golden on PC: {correct}/{len(ey)} correct = {correct / len(ey) * 100:.2f}% "
          f"(stored in mlp_int8.npz: {stored * 100:.2f}%)")
    assert correct / len(ey) == stored, "model does not reproduce the stored accuracy"

    out = {k: d[k] for k in ("W1q", "W2q", "b1q", "b2q", "s_x", "s_a1",
                             "s_w1", "s_w2", "m1_mult", "m1_shift",
                             "m2_mult", "m2_shift", "bits",
                             "int_acc_integer")}
    out.update(x_test=ex.astype(np.float32), y_test=ey)
    for k, v in g.items():
        out[f"ref_test_{k}"] = v
    np.savez_compressed(OUT, **out)
    print(f"images {ex.shape}, dtype {ex.dtype}; acc1 range "
          f"[{g['acc1'].min()}, {g['acc1'].max()}], acc2 range "
          f"[{g['acc2'].min()}, {g['acc2'].max()}]")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
