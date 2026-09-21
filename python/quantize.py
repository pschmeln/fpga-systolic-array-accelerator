#!/usr/bin/env python3
"""
quantize.py -- post-training int8 quantization + integer-only inference.

Project : FPGA Systolic-Array AI Accelerator
Phase   : 1, Track B, step 5

THE IDEA IN ONE LINE
--------------------
Every real number r is represented as  r ~= s * q,  where q is a small integer
(int8) and s is a float "scale" stored once per tensor (or per channel). The
hardware only ever sees q. Every scale is folded OFFLINE into an integer
multiplier and a shift, so the FPGA itself performs no floating-point
arithmetic at inference time -- including the final class comparison, which has
its own exported multiplier set (see `m2` below). The float scales exist only
here, in the offline tooling.

WHY THIS IS THE WHOLE POINT OF THE PROJECT
------------------------------------------
An int8 multiplier is roughly an order of magnitude smaller and lower-energy
than an fp32 one, and int8 data is 4x smaller to move and store. On an FPGA that
is the difference between fitting 8 multipliers and fitting hundreds. But the
saving is only honest if accuracy survives -- which is exactly what this file
measures.

THE SCHEME (and why each choice was made)
-----------------------------------------
  SYMMETRIC (zero-point = 0).
      r = s*q, not r = s*(q - z). An asymmetric scheme needs cross-terms
      (sum of weights times the zero-point) computed and subtracted per output,
      which is extra hardware. Symmetric costs a little accuracy and saves real
      silicon. Comparing the two is a Phase 5 deliverable.

  PER-CHANNEL WEIGHT SCALES, PER-TENSOR ACTIVATION SCALES.
      One scale per OUTPUT COLUMN of each weight matrix; one scale for a whole
      activation tensor. Justification is measured, not assumed: train_mlp.py
      reports that W1's per-column max|w| spans 25x. A single per-tensor scale
      would be set by the largest column and would crush the smallest one into
      about 5 of its 255 available levels. Activations cannot be per-channel in
      the same way -- the array accumulates ALONG the input axis, so every input
      to a dot product must share one scale or the sum is meaningless.

  CLIP TO +/-127, NOT -128.
      int8 runs -128..127, but symmetric quantization uses s = max|w|/127, so
      valid codes are -127..127. Allowing -128 would represent a magnitude
      slightly larger than max|w| and break the symmetry the scheme assumes.

  REQUANTIZATION BY INTEGER MULTIPLY + SHIFT.
      Between layers the int32 accumulator has to become an int8 activation,
      which mathematically means multiplying by (s_x * s_w / s_out) -- a float
      less than 1. Hardware cannot do that. Instead the float is pre-computed
      offline into a 32-bit integer M0 and a shift n, and the chip evaluates
          out = (acc * M0 + rounding) >> (31 + n)
      This file implements BOTH the float version and the exact fixed-point
      version and reports both accuracies, so you know what the FPGA will
      actually score -- not what a float simulation says it might.

USAGE
    python quantize.py                      # int8, percentile calibration
    python quantize.py --bits 4             # the Phase 5 int4 sweep, already wired
    python quantize.py --calib-mode max
"""

from __future__ import annotations

import argparse
import pathlib

import numpy as np

from data import load_mnist
from golden_model import matmul_int8

ART = pathlib.Path(__file__).resolve().parent / "artifacts"


# =============================================================================
# scale computation
# =============================================================================
def qmax_for(bits: int) -> int:
    """Largest magnitude code in a symmetric `bits`-bit scheme (127 for int8)."""
    return (1 << (bits - 1)) - 1


def weight_scales_per_channel(W: np.ndarray, bits: int) -> np.ndarray:
    """One scale per output column j: s[j] = max|W[:, j]| / qmax."""
    amax = np.abs(W).max(axis=0)
    amax = np.maximum(amax, 1e-12)          # a dead all-zero channel would /0
    return (amax / qmax_for(bits)).astype(np.float64)


def quantize_weights(W: np.ndarray, scales: np.ndarray, bits: int) -> np.ndarray:
    q = np.rint(W / scales[None, :])
    lim = qmax_for(bits)
    return np.clip(q, -lim, lim).astype(np.int8)


def activation_scale(x: np.ndarray, bits: int, mode: str = "percentile",
                     pct: float = 99.9) -> float:
    """Per-tensor activation scale from calibration data.

    mode="max"        : s = max|x| / qmax. Never clips, but ONE outlier sets the
                        step size for every value in the tensor.
    mode="percentile" : s = pct-th percentile of |x| / qmax. Deliberately clips
                        the extreme tail so the bulk of the distribution gets
                        finer resolution. Almost always the better trade, and
                        this is the knob most real quantizers expose.
    """
    a = np.abs(x)
    amax = a.max() if mode == "max" else np.percentile(a, pct)
    # float64 explicitly: np.percentile on a float32 array returns float32, and
    # every hardware constant burned into the bitstream is derived from this
    # number. It must not depend on a NumPy dtype-promotion accident.
    return float(np.float64(max(float(amax), 1e-12)) / qmax_for(bits))


def quantize_activations(x: np.ndarray, scale: float, bits: int) -> np.ndarray:
    lim = qmax_for(bits)
    return np.clip(np.rint(x / scale), -lim, lim).astype(np.int8)


# =============================================================================
# fixed-point requantization -- what the hardware actually does
# =============================================================================
def quantize_multiplier(m: float) -> tuple[int, int]:
    """Express a positive float m as (M0, n) with m ~= M0 * 2**-(31 + n).

    M0 is normalised into [2**30, 2**31) so all 31 bits of precision are used --
    this is the same construction gemmlowp and TFLite use. n >= 0 for m < 1,
    which is the only case that occurs here (requantization always shrinks).
    """
    if not np.isfinite(m):
        raise ValueError(f"non-finite requant multiplier: {m}")
    if m <= 0:
        return 0, 0
    n = 0
    while m < 0.5:
        m *= 2.0
        n += 1
    while m >= 1.0:
        m /= 2.0
        n -= 1
    m0 = int(round(m * (1 << 31)))
    if m0 == (1 << 31):                      # rounded up out of range
        m0 //= 2
        n -= 1
    return m0, n


def apply_multiplier(acc: np.ndarray, m0: int, n: int) -> np.ndarray:
    """Integer-only evaluation of acc * (m0 * 2**-(31+n)), with rounding.

    int64 intermediate: acc is int32 and m0 < 2**31, so the product needs up to
    62 bits. On the FPGA this is a 32x32 multiplier feeding a shifter -- one DSP
    per output column, evaluated once per result, not once per MAC.

    ROUNDING CONVENTION -- THE RTL MUST MATCH *THIS*, NOT THE TEXTBOOK
    -----------------------------------------------------------------
      stage 1 (>>31):  add 2**30, then arithmetic-shift right 31. This is
                       exactly gemmlowp's SaturatingRoundingDoublingHighMul,
                       including for negative products.
      stage 2 (>>n) :  add 2**(n-1), then arithmetic-shift right n. That rounds
                       halves toward +infinity. gemmlowp rounds halves AWAY
                       FROM ZERO, so the two differ on exact negative ties.
                       It makes no difference in layer 1 (ReLU runs first, so
                       acc >= 0), but layer 2 outputs ARE negative, so the
                       hardware must implement the convention written here.

    The n < 0 case (a scale >= 1) shifts the INPUT, not the output. Shifting the
    output applies the >>31 rounding first and then coarsens the result in steps
    of 2**-n -- with m = 1.0 and acc = 1 that returns 2 instead of 1.
    """
    acc64 = np.asarray(acc).astype(np.int64)
    if not (-8 <= n <= 40):
        raise ValueError(
            f"requant shift n={n} outside the supported range [-8, 40]; "
            "the scale is degenerate (a dead channel, or a bad calibration)"
        )
    if n < 0:
        limit = np.iinfo(np.int64).max >> (31 - n)
        if acc64.size and int(np.abs(acc64).max()) > limit:
            raise OverflowError(
                f"int64 overflow requantizing with n={n}: "
                f"|acc| up to {int(np.abs(acc64).max())} exceeds {limit}"
            )
        prod = (acc64 << (-n)) * np.int64(m0)
        return (prod + (1 << 30)) >> 31

    prod = acc64 * np.int64(m0)
    v = (prod + (1 << 30)) >> 31             # round-to-nearest on the >>31
    if n > 0:
        v = (v + (1 << (n - 1))) >> n
    return v


# =============================================================================
# integer-only inference
# =============================================================================
class QuantMLP:
    """The exact arithmetic the FPGA will perform.

    In `fixed_point` mode every scale is replaced by an integer
    multiplier/shift pair, and `forward_int` returns BOTH a float reference
    score and a fully integer score. The float path is kept only so the two can
    be compared; `predict(integer_scores=True)` is what the hardware does.
    """

    def __init__(self, W1, b1, W2, b2, s_x, s_a1, bits=8,
                 calib_mode="percentile"):
        self.bits = bits
        self.calib_mode = calib_mode
        self.s_x = s_x                                     # input scale
        self.s_a1 = s_a1                                   # hidden-act scale
        self.s_w1 = weight_scales_per_channel(W1, bits)    # (64,)
        self.s_w2 = weight_scales_per_channel(W2, bits)    # (10,)
        self.W1q = quantize_weights(W1, self.s_w1, bits)
        self.W2q = quantize_weights(W2, self.s_w2, bits)

        # Biases live in the ACCUMULATOR domain, scale s_x * s_w[j], as int32.
        # That is free in hardware: the array already produces int32, so the
        # bias is one add on the way out. Quantizing biases to int8 would be a
        # serious accuracy loss for no saving.
        self.b1q = np.rint(b1 / (self.s_x * self.s_w1)).astype(np.int64)
        self.b2q = np.rint(b2 / (self.s_a1 * self.s_w2)).astype(np.int64)
        self._check_int32(self.b1q, "b1"); self._check_int32(self.b2q, "b2")
        self.b1q = self.b1q.astype(np.int32)
        self.b2q = self.b2q.astype(np.int32)

        # Requantization multipliers for layer 1 -> layer 2, one per hidden
        # channel j: acc1[.,j] * (s_x * s_w1[j] / s_a1) -> int8.
        self.m1 = (self.s_x * self.s_w1) / self.s_a1
        self.m1_fx = [quantize_multiplier(float(m)) for m in self.m1]

        # Layer-2 output rescale, also as integers.
        #
        # The 10 class scores come out of the array with 10 DIFFERENT scales
        # (s_a1 * s_w2[k]), so comparing the raw accumulators picks the wrong
        # class. argmax is invariant under multiplying every class by the same
        # positive constant, so normalise by the largest scale: the biggest
        # class becomes exactly 1.0 and the rest shrink proportionally. Now the
        # ten rescaled values are directly comparable as integers, and the FPGA
        # needs no float at all to produce a prediction.
        #
        # Normalising to a maximum of exactly 1.0 means that channel needs a
        # multiplier >= 1, i.e. a NEGATIVE shift -- which is precisely the
        # apply_multiplier branch that used to be wrong. It is exercised on
        # every single inference, which is the right place for it to be.
        s2 = self.s_a1 * self.s_w2
        self.m2 = s2 / float(s2.max())
        self.m2_fx = [quantize_multiplier(float(m)) for m in self.m2]

    @staticmethod
    def _check_int32(v, name):
        lim = np.iinfo(np.int32)
        if v.min() < lim.min or v.max() > lim.max:
            raise OverflowError(f"{name} does not fit in int32: "
                                f"[{v.min()}, {v.max()}]")

    # -- the two layers ----------------------------------------------------
    def forward_int(self, x_float: np.ndarray, fixed_point: bool = True):
        lim = qmax_for(self.bits)

        # ---- quantize the input ----
        xq = quantize_activations(x_float, self.s_x, self.bits)

        # ---- layer 1: the systolic array's job ----
        # matmul_int8 is the SAME function that generates the RTL test vectors,
        # so this line is literally the operation the Verilog was verified
        # against, and it re-checks int32 headroom on real data every run.
        acc1 = matmul_int8(xq, self.W1q).astype(np.int64) + self.b1q
        # matmul_int8 checks its own output, but the value the hardware
        # actually requantizes is matmul + bias, so check THAT against int32.
        self._check_int32(acc1, "acc1 (matmul + bias)")

        # ---- ReLU, in the integer domain ----
        # Valid because every per-channel scale is positive, so the sign of the
        # accumulator is the sign of the real value. ReLU costs one comparator.
        acc1 = np.maximum(acc1, 0)

        # ---- requantize int32 -> int8 for the next layer ----
        if fixed_point:
            a1q = np.empty(acc1.shape, dtype=np.int64)
            for j, (m0, n) in enumerate(self.m1_fx):
                a1q[:, j] = apply_multiplier(acc1[:, j].astype(np.int32), m0, n)
        else:
            a1q = np.rint(acc1 * self.m1[None, :]).astype(np.int64)
        a1q = np.clip(a1q, 0, lim).astype(np.int8)   # 0, not -lim: post-ReLU

        # ---- layer 2 ----
        acc2 = matmul_int8(a1q, self.W2q).astype(np.int64) + self.b2q
        self._check_int32(acc2, "acc2 (matmul + bias)")

        # ---- final class scores ----
        # The per-class weight scales s_w2[k] DIFFER, so argmax on the raw
        # accumulator would compare numbers in different units and silently pick
        # the wrong class. Scaling before argmax is mandatory here. (With
        # per-tensor weight scales it would be a common, valid shortcut.)
        logits = acc2.astype(np.float64) * (self.s_a1 * self.s_w2)[None, :]

        # ...and the same comparison done with integers only, which is what the
        # FPGA will run. Note acc2 CAN be negative here (no ReLU on the output
        # layer), so the rounding convention documented in apply_multiplier is
        # load-bearing and the RTL must match it.
        scores_int = np.empty(acc2.shape, dtype=np.int64)
        for k, (m0, n) in enumerate(self.m2_fx):
            scores_int[:, k] = apply_multiplier(acc2[:, k].astype(np.int32), m0, n)

        return logits, scores_int, acc1, acc2, xq, a1q

    def predict(self, x, fixed_point=True, batch=2000, integer_scores=True):
        """integer_scores=True is the hardware path: no float anywhere."""
        out = np.empty(x.shape[0], dtype=np.int64)
        for i in range(0, x.shape[0], batch):
            logits, scores_int, *_ = self.forward_int(x[i:i + batch], fixed_point)
            chosen = scores_int if integer_scores else logits
            out[i:i + batch] = chosen.argmax(axis=1)
        return out


# =============================================================================
def float_forward(W1, b1, W2, b2, x):
    a1 = np.maximum(x @ W1 + b1, 0.0)
    return a1 @ W2 + b2, a1


def build(bits=8, calib_mode="percentile", pct=99.9, calib_n=1024, seed=0,
          verbose=True):
    ckpt = ART / "mlp_float32.npz"
    if not ckpt.exists():
        raise SystemExit(f"missing {ckpt} -- run `python train_mlp.py` first")
    d = np.load(ckpt)
    W1, b1, W2, b2 = d["W1"], d["b1"], d["W2"], d["b2"]

    tx, ty, ex, ey = load_mnist()

    # ---- calibration ----
    # A small sample of TRAINING data -- never the test set. Using the test set
    # to pick quantization ranges is a subtle form of test-set leakage and
    # inflates the reported accuracy.
    # (It is in-sample data the model already fit, not a held-out split. That is
    # standard for PTQ calibration and does not touch the test set, but it is
    # worth stating precisely.)
    rng = np.random.default_rng(seed)
    cal = tx[rng.choice(tx.shape[0], size=calib_n, replace=False)]
    _, cal_a1 = float_forward(W1, b1, W2, b2, cal)

    s_x = activation_scale(cal, bits, calib_mode, pct)
    s_a1 = activation_scale(cal_a1, bits, calib_mode, pct)

    q = QuantMLP(W1, b1, W2, b2, s_x, s_a1, bits, calib_mode)
    if verbose:
        print(f"  calibration: {calib_n} training images, mode={calib_mode}"
              + (f" p{pct}" if calib_mode == "percentile" else ""))
        print(f"  input scale     s_x  = {s_x:.6e}  "
              f"(pixel 1.0 -> code {round(1.0/s_x)})")
        print(f"  hidden scale    s_a1 = {s_a1:.6e}  "
              f"(clips {100*(cal_a1 > s_a1*qmax_for(bits)).mean():.2f}% "
              f"of hidden activations)")
        print(f"  W1 codes used: {np.unique(q.W1q).size}/{2*qmax_for(bits)+1}, "
              f"W2 codes used: {np.unique(q.W2q).size}/{2*qmax_for(bits)+1}")
    return q, (W1, b1, W2, b2), (tx, ty, ex, ey)


def evaluate(bits=8, calib_mode="percentile", pct=99.9, verbose=True):
    q, (W1, b1, W2, b2), (tx, ty, ex, ey) = build(bits, calib_mode, pct,
                                                  verbose=verbose)

    float_logits, _ = float_forward(W1, b1, W2, b2, ex)
    float_pred = float_logits.argmax(axis=1)
    float_acc = float((float_pred == ey).mean())

    # Three int paths, increasingly close to what the silicon does.
    pred_fl  = q.predict(ex, fixed_point=False, integer_scores=False)
    pred_fx  = q.predict(ex, fixed_point=True,  integer_scores=False)
    pred_int = q.predict(ex, fixed_point=True,  integer_scores=True)
    acc_fl   = float((pred_fl == ey).mean())
    acc_fx   = float((pred_fx == ey).mean())
    acc_int  = float((pred_int == ey).mean())
    agree    = float((pred_int == float_pred).mean())

    # Honest accounting of the delta: a headline "+0.00 pp" can hide equal
    # numbers of gains and losses. Report the flips, not just the net.
    changed   = pred_int != float_pred
    won       = int(((float_pred != ey) & (pred_int == ey)).sum())
    lost      = int(((float_pred == ey) & (pred_int != ey)).sum())

    if verbose:
        print(f"\n  float32 test accuracy                 {float_acc*100:6.2f}%")
        print(f"  int{bits} float scales, float argmax     "
              f"{acc_fl*100:6.2f}%   delta {100*(acc_fl-float_acc):+.2f} pp")
        print(f"  int{bits} fixed-point requant            "
              f"{acc_fx*100:6.2f}%   delta {100*(acc_fx-float_acc):+.2f} pp")
        print(f"  int{bits} FULLY INTEGER (incl. argmax)   "
              f"{acc_int*100:6.2f}%   delta {100*(acc_int-float_acc):+.2f} pp"
              "   <-- what the FPGA will score")
        print(f"  predictions identical to float32      {agree*100:6.2f}%")
        print(f"  predictions changed by quantization:  {int(changed.sum())}"
              f" of {len(ey)}  ({won} newly right, {lost} newly wrong)")
        if abs(acc_int - float_acc) < 0.0005 and changed.sum() > 0:
            print(f"  NOTE: the net delta is ~0 because {won} gains cancel "
                  f"{lost} losses -- int{bits} is not literally lossless, the "
                  f"difference is just inside noise.")
    return q, dict(float_acc=float_acc, int_acc_fixed=acc_fx,
                   int_acc_float=acc_fl, int_acc_integer=acc_int,
                   agreement=agree, flips=int(changed.sum()),
                   flips_won=won, flips_lost=lost, bits=bits,
                   calib_mode=calib_mode, pct=pct)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bits", type=int, default=8)
    ap.add_argument("--calib-mode", choices=["max", "percentile"],
                    default="percentile")
    ap.add_argument("--pct", type=float, default=99.9)
    ap.add_argument("--sweep", action="store_true",
                    help="compare calibration strategies (previews Phase 5)")
    args = ap.parse_args()

    print(f"=== quantize: post-training int{args.bits}, symmetric, "
          f"per-channel weights ===")
    q, res = evaluate(args.bits, args.calib_mode, args.pct)

    ART.mkdir(parents=True, exist_ok=True)
    out = ART / f"mlp_int{args.bits}.npz"
    np.savez(
        out,
        W1q=q.W1q, W2q=q.W2q, b1q=q.b1q, b2q=q.b2q,
        s_x=q.s_x, s_a1=q.s_a1, s_w1=q.s_w1, s_w2=q.s_w2,
        m1_mult=np.array([m for m, _ in q.m1_fx], dtype=np.int64),
        m1_shift=np.array([n for _, n in q.m1_fx], dtype=np.int32),
        m2_mult=np.array([m for m, _ in q.m2_fx], dtype=np.int64),
        m2_shift=np.array([n for _, n in q.m2_fx], dtype=np.int32),
        **{k: v for k, v in res.items() if isinstance(v, (int, float))},
    )
    print(f"\nsaved -> {out}")

    if args.sweep:
        print("\n=== calibration-strategy comparison "
              "(a preview of the Phase 5 sweep) ===")
        print(f"  {'setting':<28} {'accuracy':>9} {'delta vs fp32':>15}")
        base = None
        for mode, pct in [("max", None), ("percentile", 99.99),
                          ("percentile", 99.9), ("percentile", 99.0)]:
            _, r = evaluate(args.bits, mode, pct or 99.9, verbose=False)
            if base is None:
                base = r["float_acc"]
            label = mode if pct is None else f"{mode} p{pct}"
            print(f"  {label:<28} {r['int_acc_integer']*100:8.2f}% "
                  f"{100*(r['int_acc_integer']-base):+14.2f} pp")


if __name__ == "__main__":
    main()
