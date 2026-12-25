"""N2: inputs, golden references and the ctypes binding of the zero-skipping NEON
library (sw/n2_skip/n2_skip.c). Used on the board by n2_dev.py (choice of the kernel,
training images, array never used) and n2_run.py (the measurement), and on the PC by
python/n2_refs.py, so both sides build the same inputs. No PYNQ import here.
"""
import ctypes
import hashlib

import numpy as np

from golden_model import matmul_int8
from quantize import QuantMLP

TENSORS = ("xq", "acc1", "a1q", "acc2", "scores", "pred")
DTYPE = dict(xq=np.int8, acc1=np.int32, a1q=np.int8, acc2=np.int32, scores=np.int32, pred=np.int32)
DENSITIES = (5, 10, 15, 20, 25, 30, 40, 50, 60, 80, 100)      # % non-zero inputs
N_DENS, N_EDGE = 1000, 200
P8, P32 = -128, -0x12345678                                   # poison, as x4_chost.py
SK_STAGES = ("quantize", "list", "l1", "l1_post", "l2", "l2_post")


# ------------------------------------------------------------------ inputs
def to_float(v, s_x):
    """Pixels that quantize to the integers v (inside the clip range)."""
    return (v.astype(np.float32) * np.float32(s_x)).astype(np.float32)


def density_ints(pct, n=N_DENS):
    """n images with exactly round(pct % of 784) non-zero inputs, positions and values
    (1..127) uniform at random; fixed seed per density."""
    rs = np.random.RandomState(20261225 + pct)
    k = int(round(pct * 784 / 100.0))
    order = np.argsort(rs.rand(n, 784), axis=1, kind="stable")
    val = rs.randint(1, 128, size=(n, 784)).astype(np.int8)
    keep = np.zeros((n, 784), bool)
    np.put_along_axis(keep, order[:, :k], True, axis=1)
    return np.where(keep, val, 0).astype(np.int8), k


def edge_ints():
    """200 edge images: (values to multiply with s_x, what they must quantize to)."""
    rs = np.random.RandomState(31)
    v = np.zeros((N_EDGE, 784), np.int32)
    v[1], v[2] = 127, -127                        # no zero, both clip ends
    v[3] = np.where(np.arange(784) % 2, 127, -127)
    v[4], v[5] = 300, -300                        # beyond the clip
    for i, (k, x) in enumerate(((0, 127), (783, 127), (400, -127), (15, 1), (16, -1), (399, 300))):
        v[6 + i, k] = x                           # one non-zero input
    for i in range(12, 52):                       # 1..40 non-zeros, signed: odd and even
        p = rs.permutation(784)[:i - 11]
        v[i, p] = rs.randint(1, 128, len(p)) * rs.choice([-1, 1], len(p))
    for i in range(52, 180):                      # signed, any density, some without a zero
        keep = rs.rand(784) < (i - 51) / 120.0
        v[i] = np.where(keep, rs.randint(1, 128, 784) * rs.choice([-1, 1], 784), 0)
    v[180:190] = -rs.randint(0, 128, (10, 784))   # no positive input
    # 190..199 stay all zero, next to full images
    v[191], v[195] = 127, -1
    return v, np.clip(v, -127, 127).astype(np.int8)


# ------------------------------------------------------------------ golden
def golden_fn(d):
    """The golden integer model from the exported integers, as e3d_mlp.golden_on_board."""
    q = QuantMLP.__new__(QuantMLP)
    q.bits = int(d["bits"])
    q.s_x, q.s_a1 = float(d["s_x"]), float(d["s_a1"])
    q.s_w1, q.s_w2 = d["s_w1"], d["s_w2"]
    q.W1q, q.W2q, q.b1q, q.b2q = d["W1q"], d["W2q"], d["b1q"], d["b2q"]
    q.m1_fx = [(int(m), int(n)) for m, n in zip(d["m1_mult"], d["m1_shift"])]
    q.m2_fx = [(int(m), int(n)) for m, n in zip(d["m2_mult"], d["m2_shift"])]

    def one(x):
        _, scores, _, acc2, xq, a1q = q.forward_int(x, fixed_point=True)
        acc1 = matmul_int8(xq, q.W1q).astype(np.int64) + q.b1q
        r = dict(xq=xq, acc1=acc1, a1q=a1q, acc2=acc2, scores=scores, pred=scores.argmax(axis=1))
        return cast(r)

    def run(x):
        parts = [one(x[i:i + 500]) for i in range(0, len(x), 500)]
        return {t: np.concatenate([p[t] for p in parts]) for t in TENSORS}
    return run


def cast(r):
    out = {}
    for t in TENSORS:
        a = np.asarray(r[t])
        out[t] = np.ascontiguousarray(a, DTYPE[t])
        assert np.array_equal(out[t], a), "golden value outside its C type: " + t
    return out


def sha(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def shas(g):
    return {t: sha(g[t]) for t in TENSORS}


# ----------------------------------------------------------------- library
def outs(n):
    return dict(xq=np.full((n, 784), P8, np.int8), acc1=np.full((n, 64), P32, np.int32),
                a1q=np.full((n, 64), P8, np.int8), acc2=np.full((n, 10), P32, np.int32),
                scores=np.full((n, 10), P32, np.int32), pred=np.full(n, -1, np.int32))


def check(o, g):
    """-> (images equal to golden in all six tensors, poison values left)"""
    ok = np.ones(len(g["pred"]), bool)
    for t in TENSORS:
        ok &= (o[t] == g[t]).reshape(len(ok), -1).all(axis=1)
    left = sum(int((o[t] == (P8 if t in ("xq", "a1q") else P32)).sum())
               for t in TENSORS[:-1]) + int((o["pred"] == -1).sum())
    return int(ok.sum()), left


class SkipLib:
    def __init__(self, path, d):
        self.lib = lib = ctypes.CDLL(path)
        P, I = ctypes.c_void_p, ctypes.c_int
        lib.n2_run.restype = ctypes.c_int64
        lib.n2_run.argtypes = [I, I, P, I, I] + [P] * 7
        lib.n2_init.argtypes = [P] * 8 + [ctypes.c_double]
        lib.n2_info.restype = ctypes.c_char_p
        a = [np.ascontiguousarray(d[k], np.int8) for k in ("W1q", "W2q")]
        a += [np.ascontiguousarray(d[k], np.int32)
              for k in ("b1q", "b2q", "m1_mult", "m1_shift", "m2_mult", "m2_shift")]
        rc = lib.n2_init(*[v.ctypes.data for v in a], float(d["s_x"]))
        if rc:
            raise RuntimeError(f"n2_init {rc}")
        self.info = lib.n2_info().decode()

    def run(self, x, M, threads=1, timed=0):
        """-> (outputs, ns, stage ns)"""
        n = len(x)
        o, stg = outs(n), np.zeros(len(SK_STAGES), np.int64)
        P = lambda v: v.ctypes.data  # noqa: E731
        ns = self.lib.n2_run(threads, timed, P(x), n, M, *[P(o[t]) for t in TENSORS], P(stg))
        if ns < 0:
            raise RuntimeError(f"n2_run rc {ns}")
        return o, ns, stg


def edge_gate(lib, xe, ge):
    """C2 on one library -> list of (M, threads, images, bit-exact, poison)"""
    rows = []
    for M, n in ((1, 200), (7, 196), (33, 198), (100, 200), (200, 200)):
        for th in (1, 2):
            if th == 2 and M == 1:
                continue
            o, _, _ = lib.run(xe[:n], M, th)
            rows.append((M, th, n) + check(o, {t: ge[t][:n] for t in TENSORS}))
    return rows
