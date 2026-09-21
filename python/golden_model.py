#!/usr/bin/env python3
"""
golden_model.py -- the NumPy reference the Verilog is verified against.

Project : FPGA Systolic-Array AI Accelerator
Phase   : 1, Track B, step 3

WHY THIS FILE EXISTS
--------------------
"Bit-exact verification" means: an independent implementation of the same
mathematics, written in a completely different language, must produce the
*identical* integers -- not "close", not "within tolerance", identical. If the
Verilog and this file agree on thousands of random matrices including every
sign/overflow corner, the arithmetic is right.

This file provides THREE things, deliberately layered so that when something
breaks you can tell *which* thing broke:

  1. matmul_int8()  -- the pure mathematical answer (NumPy). "What is correct?"
  2. SystolicModel  -- a cycle-by-cycle Python model of the actual hardware,
                       including the pipeline registers and the input skew.
                       "Is my SCHEDULE right?"
  3. emit_vectors() -- writes test cases to tb/vectors/ for the Verilog
                       testbench. "Is my RTL right?"

That layering is the whole debugging strategy. If (2) disagrees with (1) the bug
is in your understanding of the dataflow. If (3) disagrees with (2) the bug is in
the Verilog. Without the middle layer you cannot tell those two apart, and that
is where days get lost.

USAGE
    python golden_model.py --emit        # write tb/vectors/array_tests.txt
    python golden_model.py --selftest    # check model (2) against math (1)
"""

from __future__ import annotations

import argparse
import pathlib

import numpy as np

# int8 range. Note the asymmetry: -128 has no positive counterpart. That single
# fact is the reason "symmetric" quantization in quantize.py clamps to -127.
INT8_MIN, INT8_MAX = -128, 127


# =============================================================================
# 1. The mathematical reference
# =============================================================================
def matmul_int8(A: np.ndarray, W: np.ndarray) -> np.ndarray:
    """Exact integer matrix multiply: (M,K) int8 @ (K,N) int8 -> (M,N) int32.

    The promotion to int64 before multiplying is not cosmetic. NumPy's int8
    arithmetic WRAPS on overflow, so `np.int8(100) * np.int8(100)` is 16, not
    10000. Promoting first is exactly what the hardware does by widening the
    product to 16 bits and the accumulator to 32.
    """
    A = np.asarray(A)
    W = np.asarray(W)
    _check_int8(A, "A")
    _check_int8(W, "W")
    if A.shape[1] != W.shape[0]:
        raise ValueError(f"shape mismatch: {A.shape} @ {W.shape}")

    out = A.astype(np.int64) @ W.astype(np.int64)

    # Prove the 32-bit accumulator in the RTL is wide enough for this problem
    # rather than assuming it. If this ever fires, the hardware would silently
    # wrap and every downstream number would be wrong.
    if out.min() < np.iinfo(np.int32).min or out.max() > np.iinfo(np.int32).max:
        raise OverflowError(
            f"accumulator overflow: result range [{out.min()}, {out.max()}] "
            f"exceeds int32; widen ACC_W in the RTL"
        )
    return out.astype(np.int32)


def _check_int8(x: np.ndarray, name: str) -> None:
    if x.size and (x.min() < INT8_MIN or x.max() > INT8_MAX):
        raise ValueError(
            f"{name} is not int8-representable: range "
            f"[{x.min()}, {x.max()}], allowed [{INT8_MIN}, {INT8_MAX}]"
        )


def accumulator_bits_needed(K: int, data_w: int = 8) -> int:
    """Minimum accumulator width for a K-deep int8 dot product.

    Worst case magnitude is K * 2^(2*data_w-2) (i.e. K * 128*128 for int8),
    plus one bit for the sign. This is the calculation that justifies ACC_W=32.
    """
    worst = K * (2 ** (data_w - 1)) ** 2
    return int(np.ceil(np.log2(worst))) + 1


# =============================================================================
# 2. The cycle-accurate model of the hardware
# =============================================================================
class SystolicModel:
    """A Python twin of rtl/systolic_array.v, register for register.

    It models exactly what the Verilog does:
      * every PE registers its activation output and its partial-sum output,
      * activations move one column per cycle, partial sums one row per cycle,
      * therefore row i must be fed one cycle later than row i-1 (the "skew"),
      * and column j's result appears N + j cycles after its vector was fed.

    Everything is int64 here so Python never wraps; the RTL's widths are checked
    separately by matmul_int8().
    """

    def __init__(self, n: int = 8):
        self.n = n
        self.reset()

    def reset(self) -> None:
        n = self.n
        self.w_reg = np.zeros((n, n), dtype=np.int64)  # resident weights
        self.a_reg = np.zeros((n, n), dtype=np.int64)  # each PE's a_out
        self.p_reg = np.zeros((n, n), dtype=np.int64)  # each PE's psum_out
        self.cycle = 0

    # ---- weight load ---------------------------------------------------
    def weight_load_sequence(self, W: np.ndarray) -> list[np.ndarray]:
        """The exact N-cycle stream to drive into w_top, bottom row first.

        Weights shift DOWN the column, so the value fed first travels furthest
        and ends up in the bottom PE. Feed W[N-1], then W[N-2], ... then W[0].
        """
        n = self.n
        if W.shape != (n, n):
            raise ValueError(f"W must be {n}x{n}, got {W.shape}")
        return [W[n - 1 - t, :].astype(np.int64).copy() for t in range(n)]

    def load_weights(self, W: np.ndarray) -> None:
        """Apply the shift sequence and assert the array ends up holding W."""
        n = self.n
        for row in self.weight_load_sequence(W):
            # one shift step: every row takes the row above; row 0 takes w_top
            self.w_reg[1:, :] = self.w_reg[:-1, :]
            self.w_reg[0, :] = row
        assert np.array_equal(self.w_reg, W), "weight load order is wrong"

    # ---- compute -------------------------------------------------------
    @staticmethod
    def feed(A: np.ndarray, cycle: int, n: int) -> np.ndarray:
        """What to drive on a_left during `cycle`. Row i carries A[cycle-i][i]."""
        M = A.shape[0]
        out = np.zeros(n, dtype=np.int64)
        for i in range(n):
            m = cycle - i
            if 0 <= m < M:
                out[i] = A[m, i]
        return out

    def step(self, a_left: np.ndarray) -> np.ndarray:
        """Advance one clock. Returns y_bottom as seen DURING this cycle.

        Read-then-update: the outputs visible during a cycle are the register
        values latched at the end of the previous cycle, which is exactly what a
        testbench sees when it samples before the clock edge.
        """
        n = self.n
        y_now = self.p_reg[n - 1, :].copy()          # visible during this cycle

        a_in = np.zeros((n, n), dtype=np.int64)
        a_in[:, 0] = a_left
        a_in[:, 1:] = self.a_reg[:, :-1]             # from the PE on the left

        p_in = np.zeros((n, n), dtype=np.int64)
        p_in[1:, :] = self.p_reg[:-1, :]             # from the PE above
        # p_in[0, :] stays 0 -- the top of every column starts from zero

        self.a_reg = a_in                             # posedge
        self.p_reg = p_in + a_in * self.w_reg         # posedge: the MAC
        self.cycle += 1
        return y_now

    def matmul(self, A: np.ndarray, W: np.ndarray) -> tuple[np.ndarray, int]:
        """Run A @ W through the modelled array. Returns (Y, cycles_used)."""
        n = self.n
        M = A.shape[0]
        self.reset()
        self.load_weights(W)

        Y = np.zeros((M, n), dtype=np.int64)
        total = M + 2 * n - 1          # fill (N+N-1) + M cycles of real work
        for c in range(total):
            y_now = self.step(self.feed(A, c, n))
            for j in range(n):
                m = c - n - j          # column j is j cycles behind column 0
                if 0 <= m < M:
                    Y[m, j] = y_now[j]
        return Y, total


def compute_cycles(M: int, n: int, include_weight_load: bool = True) -> int:
    """Cycles to push M vectors through an n x n array.

    M + 2n - 1 compute cycles: M cycles of useful work plus 2n-1 cycles of
    pipeline fill and drain. Add n more if the weights must be loaded first.
    Utilisation = M / (M + 2n - 1): tiny batches waste the array, which is the
    quantitative version of "keep the pipe full".
    """
    return M + 2 * n - 1 + (n if include_weight_load else 0)


# =============================================================================
# 3. Test-vector generation for the Verilog testbench
# =============================================================================
def _rand_int8(rng, shape) -> np.ndarray:
    # randint's high bound is exclusive, so INT8_MAX+1 is needed to ever
    # generate +127. Off-by-one here would silently skip the corner case.
    return rng.integers(INT8_MIN, INT8_MAX + 1, size=shape, dtype=np.int8)


def build_test_cases(n: int = 8, num_random: int = 24, seed: int = 20260920):
    """Directed corner cases first, then randoms.

    Directed tests catch the bugs you can predict (sign handling, the -128
    corner, zero behaviour, routing). Random tests catch the ones you cannot.
    A real verification plan needs both -- randoms alone will essentially never
    hit -128 * -128 across a whole matrix.
    """
    rng = np.random.default_rng(seed)
    z = np.zeros((n, n), dtype=np.int8)
    eye = np.eye(n, dtype=np.int8)
    cases: list[tuple[str, np.ndarray, np.ndarray]] = []

    # -- routing/identity: proves each row lands in the right column ---------
    cases.append(("zeros", z.copy(), z.copy()))
    cases.append(("identity_weights", _rand_int8(rng, (n, n)), eye.copy()))
    cases.append(("identity_acts", eye.copy(), _rand_int8(rng, (n, n))))

    # single hot element: if the array is transposed or mis-wired, exactly one
    # output moves and it moves to the wrong place -- the clearest routing test
    for (r, c) in [(0, 0), (0, n - 1), (n - 1, 0), (n - 1, n - 1), (3, 5)]:
        A = z.copy(); A[r, :] = 0; A[r, c] = 1
        W = z.copy(); W[c, :] = _rand_int8(rng, (n,))
        cases.append((f"one_hot_r{r}_c{c}", A, W))

    # -- sign and magnitude corners -----------------------------------------
    pos = np.full((n, n), INT8_MAX, dtype=np.int8)
    neg = np.full((n, n), INT8_MIN, dtype=np.int8)
    cases.append(("max_pos_x_max_pos", pos.copy(), pos.copy()))
    # the classic: -128 * -128 = +16384 overflows int8 AND is the one product
    # an 8-bit signed multiplier cannot represent in 8 bits
    cases.append(("min_neg_x_min_neg", neg.copy(), neg.copy()))
    cases.append(("min_neg_x_max_pos", neg.copy(), pos.copy()))
    cases.append(("max_pos_x_min_neg", pos.copy(), neg.copy()))

    # checkerboard: forces the accumulator to cross zero repeatedly, which
    # catches sign-extension bugs in the ADD that constant-sign tests miss
    board = np.indices((n, n)).sum(axis=0) % 2
    cases.append((
        "checkerboard",
        np.where(board, INT8_MAX, INT8_MIN).astype(np.int8),
        np.where(board, INT8_MIN, INT8_MAX).astype(np.int8),
    ))
    # cancels exactly to zero: catches an accumulator that never clears
    cases.append(("sums_to_zero",
                  np.tile(np.array([1, -1] * (n // 2), dtype=np.int8), (n, 1)),
                  np.ones((n, n), dtype=np.int8)))

    # -- varying batch size M ------------------------------------------------
    # K and N are fixed by the array geometry, but M (how many input vectors are
    # streamed) is free. M=1 is the worst case for utilisation and the most
    # likely to expose an off-by-one in the pipeline fill/drain; M > N proves
    # vectors can follow each other back-to-back with no bubble between them.
    for m in [1, 2, 3, 7, 9, 16, 17]:
        cases.append((f"batch_M{m}", _rand_int8(rng, (m, n)),
                      _rand_int8(rng, (n, n))))

    # -- random -------------------------------------------------------------
    for k in range(num_random):
        cases.append((f"random_{k:02d}", _rand_int8(rng, (n, n)),
                      _rand_int8(rng, (n, n))))

    return cases


def emit_vectors(path: pathlib.Path, n: int = 8, num_random: int = 24,
                 seed: int = 20260920) -> int:
    """Write every test case, with its NumPy answer, in a flat text format.

    Plain signed decimal (not hex) on purpose: hex forces the C++ reader to
    re-implement sign extension, which is the exact bug class the testbench is
    supposed to be catching. Never let your checker share a bug with your DUT.
    """
    cases = build_test_cases(n, num_random, seed)
    path.parent.mkdir(parents=True, exist_ok=True)

    lines = [
        "# Test vectors for tb_systolic_array.cpp",
        "# Generated by python/golden_model.py -- DO NOT EDIT BY HAND",
        f"# array N={n}, cases={len(cases)}, seed={seed}",
        "# format:  CASE <name> / M K N / A <M*K ints> / W <K*N ints> / "
        "Y <M*N ints>",
        f"NCASES {len(cases)}",
    ]
    for name, A, W in cases:
        Y = matmul_int8(A, W)
        model_Y, _ = SystolicModel(n).matmul(A, W)
        # Three-way agreement enforced at generation time: if the cycle-accurate
        # model disagrees with plain NumPy, the vectors are not shipped at all.
        assert np.array_equal(Y, model_Y), f"model mismatch on case {name}"
        lines += [
            f"CASE {name}",
            f"M {A.shape[0]} K {A.shape[1]} N {W.shape[1]}",
            "A " + " ".join(map(str, A.astype(np.int64).ravel())),
            "W " + " ".join(map(str, W.astype(np.int64).ravel())),
            "Y " + " ".join(map(str, Y.astype(np.int64).ravel())),
        ]
    path.write_text("\n".join(lines) + "\n")
    return len(cases)


# =============================================================================
# self-test: does the cycle-accurate model agree with plain NumPy?
# =============================================================================
def selftest(n: int = 8, trials: int = 300, seed: int = 7) -> None:
    rng = np.random.default_rng(seed)
    print(f"SystolicModel self-test: {trials} random {n}x{n} matmuls ...")
    for t in range(trials):
        M = int(rng.integers(1, 3 * n))          # vary batch: 1 .. 3N-1
        A = _rand_int8(rng, (M, n))
        W = _rand_int8(rng, (n, n))
        ref = matmul_int8(A, W)
        got, cycles = SystolicModel(n).matmul(A, W)
        if not np.array_equal(ref, got):
            bad = np.argwhere(ref != got)[0]
            raise AssertionError(
                f"trial {t} M={M}: mismatch at {tuple(bad)} "
                f"expected {ref[tuple(bad)]} got {got[tuple(bad)]}"
            )
        assert cycles == compute_cycles(M, n, include_weight_load=False)
    print(f"  PASS -- {trials}/{trials} matmuls bit-exact")

    for name, A, W in build_test_cases(n, num_random=4):
        ref = matmul_int8(A, W)
        got, _ = SystolicModel(n).matmul(A, W)
        assert np.array_equal(ref, got), f"directed case failed: {name}"
    print("  PASS -- all directed corner cases bit-exact")

    k = 784
    print(f"  accumulator check: K={k} int8 dot product needs "
          f"{accumulator_bits_needed(k)} bits; RTL provides 32")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--emit", action="store_true",
                    help="write test vectors for the Verilog testbench")
    ap.add_argument("--selftest", action="store_true",
                    help="check the cycle-accurate model against NumPy")
    ap.add_argument("-n", type=int, default=8, help="array size (default 8)")
    ap.add_argument("--random", type=int, default=24,
                    help="number of random cases to emit")
    ap.add_argument("--out", type=pathlib.Path,
                    default=pathlib.Path(__file__).resolve().parents[1]
                    / "tb" / "vectors" / "array_tests.txt")
    args = ap.parse_args()

    if not (args.emit or args.selftest):
        args.emit = args.selftest = True

    if args.selftest:
        selftest(args.n)
    if args.emit:
        count = emit_vectors(args.out, args.n, args.random)
        print(f"wrote {count} test cases -> {args.out}")


if __name__ == "__main__":
    main()
