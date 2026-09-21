#!/usr/bin/env python3
"""
export_vectors.py -- dump the quantized network in a form the RTL can read.

Project : FPGA Systolic-Array AI Accelerator
Phase   : 1, Track B, step 6  (the Phase 1 -> Phase 3 handoff)

WHAT AND WHY
------------
Phase 3 streams this network through the array in simulation; Phase 4 streams it
through the real FPGA. Both need the weights as raw integers in the exact order
the hardware consumes them, plus golden intermediate values to check against.
This file produces all of that.

Everything is written as `.hex`: one value per line, plain hex, no prefix. That
is the format Verilog's `$readmemh` reads natively, so a pure-Verilog testbench
can load a file in one line, and a C++/Python harness can parse it trivially.
Two's complement is written out explicitly (an int8 of -1 is "ff", an int32 of
-1 is "ffffffff") so no reader has to guess a sign convention.

THE TILE ORDER -- the part that matters
---------------------------------------
The array is 8x8 but W1 is 784x64, so the matmul is chopped into 8x8 tiles:

    W1 : K=784 -> 98 k-tiles,  N=64 -> 8 n-tiles   =  784 tiles
    W2 : K=64  ->  8 k-tiles,  N=16 -> 2 n-tiles   =   16 tiles
         (W2's 10 real outputs are zero-padded to 16 so every tile is full;
          the 6 dead columns are discarded by the host.)

`*_tiles.hex` stores the weights pre-arranged in load order, so the hardware
never has to address-compute -- it just streams the file:

    for n_tile:                  # hold an output tile ...
      for k_tile:                # ... and sweep the whole depth into it
        for t in 0..7:           # 8 weight-load cycles
          emit tile[7 - t, 0..7] # BOTTOM ROW FIRST -- weights shift downward,
                                 # so the first value fed travels furthest

n_tile outer / k_tile inner is deliberate: it finishes one column of output
before moving on. Be precise about what that buys, though -- the array hardwires
the top of each partial-sum column to zero, so every 8x8 tile starts from zero
and the 98 k-tile partial sums MUST still be added up outside the array. The
ordering does not remove that accumulator; it shrinks the live set from 64
int32 registers to 8. (The cost is re-streaming the activations once per
n_tile, 8 times in total -- cheap at this size, and a real consideration later.)

`*_rowmajor.hex` is the same data in ordinary row-major order, kept purely so a
human can diff it against NumPy when something looks wrong.

USAGE
    python export_vectors.py                 # 16 test images
    python export_vectors.py --images 64
"""

from __future__ import annotations

import argparse
import json
import pathlib

import numpy as np

from data import load_mnist
from quantize import QuantMLP, qmax_for

ART = pathlib.Path(__file__).resolve().parent / "artifacts"
OUT = pathlib.Path(__file__).resolve().parents[1] / "tb" / "vectors" / "mnist"

TILE = 8   # array dimension


# =============================================================================
# hex writers
# =============================================================================
def _to_hex(vals: np.ndarray, nbits: int) -> list[str]:
    """Two's-complement hex, fixed width, one value per line."""
    digits = nbits // 4
    mask = (1 << nbits) - 1
    v = np.asarray(vals).astype(np.int64).ravel()
    lo, hi = -(1 << (nbits - 1)), (1 << (nbits - 1)) - 1
    if v.size and (v.min() < lo or v.max() > hi):
        raise ValueError(f"value out of int{nbits} range: "
                         f"[{v.min()}, {v.max()}]")
    return [f"{int(x) & mask:0{digits}x}" for x in v]


def write_hex(path: pathlib.Path, vals: np.ndarray, nbits: int,
              header: str = "") -> int:
    lines = _to_hex(vals, nbits)
    path.parent.mkdir(parents=True, exist_ok=True)
    # $readmemh tolerates // comments; they are stripped by our own readers too.
    text = ""
    if header:
        text += f"// {header}\n"
    text += "\n".join(lines) + "\n"
    path.write_text(text)
    return len(lines)


def read_hex(path: pathlib.Path, nbits: int) -> np.ndarray:
    """Read back a .hex file as signed integers (used to self-check the export)."""
    out = []
    sign_bit = 1 << (nbits - 1)
    full = 1 << nbits
    for line in path.read_text().splitlines():
        line = line.split("//")[0].strip()
        if not line:
            continue
        x = int(line, 16)
        out.append(x - full if x & sign_bit else x)
    return np.array(out, dtype=np.int64)


# =============================================================================
# tiling
# =============================================================================
def pad_to_tile(W: np.ndarray, tile: int = TILE) -> np.ndarray:
    """Zero-pad a weight matrix so both dimensions are multiples of `tile`.

    Zero is the right pad value: a zero weight contributes nothing to any dot
    product, so padded columns produce padded (ignored) outputs and padded rows
    contribute exactly 0. No masking logic is needed anywhere in the hardware.
    """
    k, n = W.shape
    kp = (-k) % tile
    np_ = (-n) % tile
    if kp or np_:
        W = np.pad(W, ((0, kp), (0, np_)), mode="constant")
    return W


def tile_stream(Wq: np.ndarray, tile: int = TILE) -> np.ndarray:
    """Flatten a padded weight matrix into hardware load order (see module doc)."""
    K, N = Wq.shape
    assert K % tile == 0 and N % tile == 0
    out = []
    for tn in range(N // tile):                       # output tile (outer)
        for tk in range(K // tile):                   # depth tile (inner)
            blk = Wq[tk * tile:(tk + 1) * tile, tn * tile:(tn + 1) * tile]
            for t in range(tile):                     # 8 load cycles
                out.append(blk[tile - 1 - t, :])      # bottom row first
    return np.concatenate(out).astype(np.int64)


def resident_weights_after_load(tile_rows: np.ndarray, tile: int = TILE):
    """Emulate the RTL weight shift chain and report what each PE ends up holding.

    This is transcribed directly from the hardware, NOT from tile_stream:

        rtl/systolic_array.v :  w_bus[0][j]   = w_top[j]
                                w_bus[i+1][j] = PE(i,j).w_out
        rtl/mac_cell.v       :  w_reg <= w_in  when w_en;  w_out = w_reg

    i.e. on every w_en cycle each row takes the row above, and row 0 takes the
    external input. Checking the exported stream against THIS is what makes the
    tile-order check non-circular: verifying tile_stream with untile_stream
    would pass just as happily for a top-row-first convention, which would leave
    every 8x8 block row-reversed inside the array.
    """
    w = np.zeros((tile, tile), dtype=np.int64)
    for t in range(tile):
        w[1:, :] = w[:-1, :]                      # everything shifts down
        w[0, :] = tile_rows[t * tile:(t + 1) * tile]
    return w


def untile_stream(stream: np.ndarray, K: int, N: int, tile: int = TILE):
    """Inverse of tile_stream -- used only to prove the export round-trips."""
    W = np.zeros((K, N), dtype=np.int64)
    p = 0
    for tn in range(N // tile):
        for tk in range(K // tile):
            for t in range(tile):
                row = tile - 1 - t
                W[tk * tile + row, tn * tile:(tn + 1) * tile] = \
                    stream[p:p + tile]
                p += tile
    assert p == stream.size
    return W


# =============================================================================
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--images", type=int, default=16,
                    help="how many test images to export")
    ap.add_argument("--bits", type=int, default=8)
    args = ap.parse_args()

    ckpt = ART / f"mlp_int{args.bits}.npz"
    if not ckpt.exists():
        raise SystemExit(f"missing {ckpt} -- run `python quantize.py` first")
    d = np.load(ckpt)

    print(f"=== export_vectors: int{args.bits} MNIST MLP -> {OUT} ===")

    # Rebuild the quantized model so the golden intermediates come from exactly
    # the same code path that produced the accuracy number.
    fp = np.load(ART / "mlp_float32.npz")
    q = QuantMLP(fp["W1"], fp["b1"], fp["W2"], fp["b2"],
                 float(d["s_x"]), float(d["s_a1"]), bits=args.bits)
    assert np.array_equal(q.W1q, d["W1q"]) and np.array_equal(q.W2q, d["W2q"])

    _, _, ex, ey = load_mnist()
    n_img = args.images
    x = ex[:n_img]
    y = ey[:n_img]

    logits, scores_int, acc1, acc2, xq, a1q = q.forward_int(x, fixed_point=True)
    # The prediction recorded in labels.txt is the FULLY INTEGER one, so the
    # hardware has something it can actually reproduce bit-for-bit.
    pred = scores_int.argmax(axis=1)

    # ---- pad to tile boundaries ----
    W1p = pad_to_tile(q.W1q.astype(np.int64))         # 784 x 64 (already exact)
    W2p = pad_to_tile(q.W2q.astype(np.int64))         # 64 x 16 (10 -> 16)
    b1p = np.pad(q.b1q.astype(np.int64), (0, W1p.shape[1] - q.b1q.size))
    b2p = np.pad(q.b2q.astype(np.int64), (0, W2p.shape[1] - q.b2q.size))
    m1p = np.pad(np.array([m for m, _ in q.m1_fx], dtype=np.int64),
                 (0, W1p.shape[1] - len(q.m1_fx)))
    s1p = np.pad(np.array([n for _, n in q.m1_fx], dtype=np.int64),
                 (0, W1p.shape[1] - len(q.m1_fx)))
    acc2p = np.pad(acc2.astype(np.int64), ((0, 0), (0, W2p.shape[1] - acc2.shape[1])))
    n_pad2 = W2p.shape[1] - len(q.m2_fx)
    m2p = np.pad(np.array([m for m, _ in q.m2_fx], dtype=np.int64), (0, n_pad2))
    s2p = np.pad(np.array([n for _, n in q.m2_fx], dtype=np.int64), (0, n_pad2))
    scores_p = np.pad(scores_int.astype(np.int64),
                      ((0, 0), (0, W2p.shape[1] - scores_int.shape[1])))

    OUT.mkdir(parents=True, exist_ok=True)
    written = {}

    def emit(name, vals, nbits, note):
        written[name] = write_hex(OUT / name, vals, nbits, note)

    # ---- weights ----
    emit("w1_tiles.hex", tile_stream(W1p), 8,
         f"W1 {W1p.shape} int8, array load order, {TILE}x{TILE} tiles, "
         "n_tile outer / k_tile inner, bottom row first")
    emit("w1_rowmajor.hex", W1p, 8, f"W1 {W1p.shape} int8 row-major (reference)")
    emit("w2_tiles.hex", tile_stream(W2p), 8,
         f"W2 {W2p.shape} int8 (10 outputs zero-padded to 16), array load order")
    emit("w2_rowmajor.hex", W2p, 8, f"W2 {W2p.shape} int8 row-major (reference)")

    # ---- biases and requantization constants ----
    emit("b1.hex", b1p, 32, "layer-1 bias, int32, accumulator domain")
    emit("b2.hex", b2p, 32, "layer-2 bias, int32, accumulator domain")
    # The formula in this header is the CONTRACT the RTL must implement. Get it
    # wrong and 14% of the hidden activations come out 1 LSB off, which looks
    # exactly like a random RTL bug and costs days. Both shifts round; both are
    # arithmetic shifts.
    emit("requant_mult.hex", m1p, 32,
         "layer-1 requant multiplier M0 per hidden channel. Exact formula: "
         "v = (acc*M0 + 2^30) >>> 31; out = (v + 2^(s-1)) >>> s  [s = shift, "
         "arithmetic shifts, round half toward +inf]. Omitting the second "
         "rounding term changes ~14% of activations by 1 LSB.")
    emit("requant_shift.hex", s1p, 32,
         "layer-1 requant right shift s per channel (>= 0)")

    # Layer 2: without these the hardware CANNOT pick a class. The 10 outputs
    # come out with 10 different scales; these rescale them to a common basis so
    # a plain integer argmax is correct. Shifts here may be NEGATIVE (scale >= 1),
    # which means shift the accumulator LEFT before the multiply, not after.
    emit("requant2_mult.hex", m2p, 32,
         "layer-2 output rescale multiplier M0 per class (10 real + 6 pad). "
         "Same formula as layer 1, but NOTE shift may be negative: for s < 0 "
         "compute v = ((acc <<< -s) * M0 + 2^30) >>> 31. Apply to all 16 lanes, "
         "then argmax over lanes 0..9.")
    emit("requant2_shift.hex", s2p, 32,
         "layer-2 rescale shift s per class; MAY BE NEGATIVE (two's complement)")

    # ---- test images and golden intermediates ----
    emit("images_int8.hex", xq, 8, f"{n_img} MNIST test images, int8, 784 each")
    emit("acc1_golden.hex", acc1, 32,
         f"golden layer-1 int32 accumulator AFTER bias and ReLU, {n_img}x64")
    emit("a1q_golden.hex", a1q, 8,
         f"golden layer-1 int8 activations after requantization, {n_img}x64")
    emit("acc2_golden.hex", acc2p, 32,
         f"golden layer-2 int32 accumulator after bias, {n_img}x16 (padded)")
    emit("scores_golden.hex", scores_p, 32,
         f"golden rescaled integer class scores, {n_img}x16; argmax over lanes "
         "0..9 gives the prediction in labels.txt")

    (OUT / "labels.txt").write_text(
        "# index  true_label  int8_prediction\n" +
        "\n".join(f"{i:4d} {int(t):2d} {int(p):2d}"
                  for i, (t, p) in enumerate(zip(y, pred))) + "\n")

    # ---- manifest ----
    manifest = {
        "generated_by": "python/export_vectors.py",
        "bits": args.bits,
        "array": {"N": TILE, "data_w": 8, "acc_w": 32},
        "arch": {"in": 784, "hidden": 64, "out": 10, "out_padded": int(W2p.shape[1])},
        "layers": {
            "l1": {"K": int(W1p.shape[0]), "N": int(W1p.shape[1]),
                   "k_tiles": int(W1p.shape[0] // TILE),
                   "n_tiles": int(W1p.shape[1] // TILE),
                   "tiles": int(W1p.size // (TILE * TILE))},
            "l2": {"K": int(W2p.shape[0]), "N": int(W2p.shape[1]),
                   "k_tiles": int(W2p.shape[0] // TILE),
                   "n_tiles": int(W2p.shape[1] // TILE),
                   "tiles": int(W2p.size // (TILE * TILE))},
        },
        "requant": {
            "layer1_formula": "v=(acc*M0+2^30)>>>31; out=(v+2^(s-1))>>>s",
            "layer2_formula": "s>=0 as layer1; s<0: v=((acc<<<-s)*M0+2^30)>>>31",
            "rounding": "arithmetic shifts, round half toward +infinity",
        },
        "scales": {"s_x": float(q.s_x), "s_a1": float(q.s_a1),
                   "s_w1": [float(v) for v in q.s_w1],
                   "s_w2": [float(v) for v in q.s_w2]},
        "images": n_img,
        "accuracy": {k: float(d[k]) for k in
                     ("float_acc", "int_acc_fixed", "int_acc_float", "agreement")
                     if k in d},
        "files": written,
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    # =========================================================================
    # Self-check: read every file back and prove it reconstructs the source.
    # An exporter that silently corrupts data is the worst kind of bug, because
    # the failure surfaces days later in the RTL, where you will blame the RTL.
    # =========================================================================
    print("\n  round-trip check (re-read every file and compare):")
    ok = True

    def verify(label, got, want):
        nonlocal ok
        good = np.array_equal(np.asarray(got).ravel(), np.asarray(want).ravel())
        ok &= good
        print(f"    {'ok  ' if good else 'FAIL'} {label}")

    verify("w1_tiles.hex -> W1",
           untile_stream(read_hex(OUT / "w1_tiles.hex", 8), *W1p.shape), W1p)
    verify("w2_tiles.hex -> W2",
           untile_stream(read_hex(OUT / "w2_tiles.hex", 8), *W2p.shape), W2p)
    verify("w1_rowmajor.hex", read_hex(OUT / "w1_rowmajor.hex", 8), W1p)
    verify("w2_rowmajor.hex", read_hex(OUT / "w2_rowmajor.hex", 8), W2p)
    verify("b1.hex", read_hex(OUT / "b1.hex", 32), b1p)
    verify("b2.hex", read_hex(OUT / "b2.hex", 32), b2p)
    verify("requant_mult.hex", read_hex(OUT / "requant_mult.hex", 32), m1p)
    verify("images_int8.hex", read_hex(OUT / "images_int8.hex", 8), xq)
    verify("acc1_golden.hex", read_hex(OUT / "acc1_golden.hex", 32), acc1)
    verify("a1q_golden.hex", read_hex(OUT / "a1q_golden.hex", 8), a1q)
    verify("acc2_golden.hex", read_hex(OUT / "acc2_golden.hex", 32), acc2p)

    verify("requant_shift.hex", read_hex(OUT / "requant_shift.hex", 32), s1p)
    verify("requant2_mult.hex", read_hex(OUT / "requant2_mult.hex", 32), m2p)
    verify("requant2_shift.hex", read_hex(OUT / "requant2_shift.hex", 32), s2p)
    verify("scores_golden.hex", read_hex(OUT / "scores_golden.hex", 32), scores_p)

    # --- NON-CIRCULAR tile-order check -------------------------------------
    # Drive the exported stream through an emulation of the RTL's shift chain
    # and demand that every PE ends up holding the right weight. This would
    # FAIL for a top-row-first stream, which the untile_stream round-trip above
    # cannot distinguish.
    stream1 = read_hex(OUT / "w1_tiles.hex", 8)
    K1, N1 = W1p.shape
    ok_order = True
    pos = 0
    for tn in range(N1 // TILE):
        for tk in range(K1 // TILE):
            resident = resident_weights_after_load(stream1[pos:pos + TILE * TILE])
            expect = W1p[tk * TILE:(tk + 1) * TILE, tn * TILE:(tn + 1) * TILE]
            if not np.array_equal(resident, expect):
                ok_order = False
            pos += TILE * TILE
    verify(f"w1_tiles.hex drives the RTL shift chain correctly "
           f"({K1//TILE * (N1//TILE)} tiles, emulated from the Verilog)",
           [1] if ok_order else [0], [1])

    # Recompute layer 1 from the weights RECOVERED BY THE SHIFT EMULATOR (not by
    # untile_stream), so the whole chain is checked against the hardware model.
    W1_hw = np.zeros_like(W1p)
    pos = 0
    for tn in range(N1 // TILE):
        for tk in range(K1 // TILE):
            W1_hw[tk * TILE:(tk + 1) * TILE, tn * TILE:(tn + 1) * TILE] = \
                resident_weights_after_load(stream1[pos:pos + TILE * TILE])
            pos += TILE * TILE
    acc1_rebuilt = (read_hex(OUT / "images_int8.hex", 8).reshape(n_img, 784)
                    @ W1_hw) + read_hex(OUT / "b1.hex", 32)
    acc1_rebuilt = np.maximum(acc1_rebuilt, 0)
    verify("layer 1 recomputed from hardware-recovered weights",
           acc1_rebuilt, acc1)

    print(f"\n  wrote {len(written)+2} files to {OUT}")
    for k, v in written.items():
        print(f"    {k:22s} {v:7d} values")
    print(f"  exported {n_img} images; int8 predictions match labels on "
          f"{int((pred == y).sum())}/{n_img}")
    print(f"\n  layer-1 accumulator range on real data: "
          f"[{acc1.min()}, {acc1.max()}]  "
          f"(needs {int(np.ceil(np.log2(max(abs(int(acc1.min())), int(acc1.max())) + 1)))+1}"
          f" bits; ACC_W=32)")

    if not ok:
        raise SystemExit("EXPORT SELF-CHECK FAILED")
    print("\nPASS: export self-check clean")


if __name__ == "__main__":
    main()
