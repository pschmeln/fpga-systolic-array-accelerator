#!/usr/bin/env python3
"""
e3d_export.py -- PC side of E3d: pack the int8 MLP, test images and the
golden intermediate tensors into one file for the board.

Project : FPGA Systolic-Array AI Accelerator
Item    : E3d (both MNIST layers on the board; the ARM does tiling,
          requantize, ReLU and argmax, the fabric does every matmul)

WHAT IT WRITES
--------------
sw/e3d_data.npz (the board script sw/e3d_mlp.py reads it):
  * the quantized model exactly as python/artifacts/mlp_int8.npz stores it
    (W1q, W2q, b1q, b2q, the requantize multipliers/shifts, the scales);
  * x_test   : the first N_FIRST MNIST test images, float32 in [0, 1], exactly
               the array data.load_mnist() returns (so the board quantizes the
               same floats the golden model quantized);
  * x_edge   : edge-case images (see pick_edge_cases), with names and their
               source index in the test set (-1 = synthetic);
  * ref_*    : the golden model's intermediate tensors for both sets, computed
               HERE on the PC with quantize.QuantMLP.forward_int (which calls
               golden_model.matmul_int8): xq, acc1 (matmul + bias, before
               ReLU), a1q, acc2, the integer class scores and the prediction.

The board recomputes the same golden tensors on its own ARM and compares
three ways: fabric driver == golden on the board == golden on the PC.

The QuantMLP is rebuilt from mlp_int8.npz (not re-calibrated), and this script
first checks that it reproduces the stored integer accuracy on all 10,000 test
images, so the file describes the same model Phase 1 reported (98.01%).

USAGE (in WSL, from the repo root)
    .venv/bin/python python/e3d_export.py
"""

from __future__ import annotations

import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from data import load_mnist                      # noqa: E402
from golden_model import matmul_int8             # noqa: E402
from quantize import QuantMLP, float_forward     # noqa: E402

ART = HERE / "artifacts"
OUT = HERE.parents[0] / "sw" / "e3d_data.npz"
N_FIRST = 1000            # first 100 = the checked sample; up to 1000 = smoke


def model_from_npz(path: pathlib.Path) -> tuple[QuantMLP, dict]:
    """Rebuild the exact QuantMLP from its saved integers (no calibration)."""
    d = dict(np.load(path))
    q = QuantMLP.__new__(QuantMLP)
    q.bits = int(d["bits"])
    q.calib_mode = "percentile"
    q.s_x, q.s_a1 = float(d["s_x"]), float(d["s_a1"])
    q.s_w1, q.s_w2 = d["s_w1"], d["s_w2"]
    q.W1q, q.W2q = d["W1q"], d["W2q"]
    q.b1q, q.b2q = d["b1q"], d["b2q"]
    q.m1_fx = [(int(m), int(n)) for m, n in zip(d["m1_mult"], d["m1_shift"])]
    q.m2_fx = [(int(m), int(n)) for m, n in zip(d["m2_mult"], d["m2_shift"])]
    return q, d


def golden(q: QuantMLP, x: np.ndarray) -> dict:
    """All intermediate tensors of the golden integer forward pass."""
    _, scores, acc1_relu, acc2, xq, a1q = q.forward_int(x, fixed_point=True)
    acc1 = matmul_int8(xq, q.W1q).astype(np.int64) + q.b1q   # before ReLU
    assert np.array_equal(np.maximum(acc1, 0), acc1_relu)
    return dict(xq=xq.astype(np.int8), acc1=acc1.astype(np.int32),
                a1q=a1q.astype(np.int8), acc2=acc2.astype(np.int32),
                scores=scores.astype(np.int64),
                pred=scores.argmax(axis=1).astype(np.int64))


def pick_edge_cases(q, ex, ey, g_all, float_pred):
    """Images most likely to expose a host-side or tiling bug.

    From the real test set: the smallest top-1/top-2 integer score margins
    (argmax ties and near-ties), images whose prediction quantization changed
    vs float32, misclassified images, and the images with the most extreme
    accumulators (largest acc1, most negative acc2, which exercise the int32
    headroom and the negative-rounding path of the layer-2 rescale).
    Synthetic: blank, saturated, checkerboard and uniform noise.
    """
    picks: list[tuple[str, int]] = []

    def add(name, idx):
        if all(i != idx for _, i in picks):
            picks.append((name, int(idx)))

    s = np.sort(g_all["scores"], axis=1)
    margin = s[:, -1] - s[:, -2]
    for i in np.argsort(margin, kind="stable")[:3]:
        add(f"min_margin_{int(margin[i])}", i)
    for i in np.flatnonzero(g_all["pred"] != float_pred)[:3]:
        add("quant_flip", i)
    for i in np.flatnonzero(g_all["pred"] != ey)[:2]:
        add("misclassified", i)
    add("max_acc1", int(np.argmax(g_all["acc1"].max(axis=1))))
    add("min_acc2", int(np.argmin(g_all["acc2"].min(axis=1))))
    add("max_scores", int(np.argmax(g_all["scores"].max(axis=1))))

    real = np.stack([ex[i] for _, i in picks])
    rng = np.random.default_rng(20261218)
    synth = {
        "blank": np.zeros(784, np.float32),
        "saturated": np.ones(784, np.float32),
        "checkerboard": (np.indices((28, 28)).sum(axis=0) % 2)
        .astype(np.float32).ravel(),
        "noise": rng.random(784, dtype=np.float32),
    }
    x_edge = np.concatenate([real, np.stack(list(synth.values()))])
    names = [n for n, _ in picks] + list(synth)
    src = [i for _, i in picks] + [-1] * len(synth)
    return x_edge.astype(np.float32), names, np.array(src, np.int64)


def main() -> None:
    q, d = model_from_npz(ART / "mlp_int8.npz")
    _, _, ex, ey = load_mnist()

    g_all = golden(q, ex)
    acc = float((g_all["pred"] == ey).mean())
    stored = float(d["int_acc_integer"])
    print(f"model from mlp_int8.npz: integer accuracy on {len(ey)} test images "
          f"{acc * 100:.2f}% (stored {stored * 100:.2f}%)")
    assert acc == stored, "npz model does not reproduce the stored accuracy"

    f = np.load(ART / "mlp_float32.npz")
    float_logits, _ = float_forward(f["W1"], f["b1"], f["W2"], f["b2"], ex)
    float_pred = float_logits.argmax(axis=1)

    x_edge, names, src = pick_edge_cases(q, ex, ey, g_all, float_pred)
    g_edge = golden(q, x_edge)
    y_edge = np.where(src >= 0, ey[np.maximum(src, 0)], -1)

    out = {k: d[k] for k in ("W1q", "W2q", "b1q", "b2q", "s_x", "s_a1",
                             "s_w1", "s_w2", "m1_mult", "m1_shift",
                             "m2_mult", "m2_shift", "bits",
                             "int_acc_integer")}
    out.update(x_test=ex[:N_FIRST], y_test=ey[:N_FIRST],
               x_edge=x_edge, y_edge=y_edge, edge_src=src,
               edge_names=np.array(names))
    for k, v in g_all.items():
        out[f"ref_test_{k}"] = v[:N_FIRST]
    for k, v in g_edge.items():
        out[f"ref_edge_{k}"] = v
    np.savez(OUT, **out)

    print(f"first {N_FIRST}: golden accuracy "
          f"{(g_all['pred'][:N_FIRST] == ey[:N_FIRST]).mean() * 100:.2f}%, "
          f"first 100: {(g_all['pred'][:100] == ey[:100]).mean() * 100:.2f}%")
    print("edge cases:")
    for n, i, p, y in zip(names, src, g_edge["pred"], y_edge):
        print(f"  {n:<16} test index {i:>5}  label {y:>2}  golden pred {p}")
    print(f"acc1 range [{g_edge['acc1'].min()}, {g_edge['acc1'].max()}], "
          f"acc2 range [{g_edge['acc2'].min()}, {g_edge['acc2'].max()}] (edge set)")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
