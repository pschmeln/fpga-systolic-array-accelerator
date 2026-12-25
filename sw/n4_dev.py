"""N4 development timing, training images only (results/n4/prediction_2026-12-25.txt,
section 1). Array and NEON programs are never timed in the same run.

    python3 n4_dev.py shared <visits> dev_sh1.so dev_sh2.so      no array, no products
    python3 n4_dev.py host <visits> <lib chunk 112> <lib chunk 784>    P and O only

Run as root in the PYNQ venv, in the N4 folder on the board, after n4_overlap/build.sh dev.
"""
import ctypes
import os
import sys

import numpy as np

import n2_common as c
from n4_common import N4, STAGES, make_sets, same

HERE = os.path.dirname(os.path.abspath(__file__))
what, visits, names = sys.argv[1], int(sys.argv[2]), sys.argv[3:]
d = dict(np.load(os.path.join(HERE, "e4_data.npz")))
x = np.ascontiguousarray(np.load(os.path.join(HERE, "n2_train.npz"))["x_train"], np.float32)
g = c.golden_fn(d)(x)
path = lambda n: os.path.join(HERE, "n4_overlap", n)  # noqa: E731
T = {}

if what == "shared":
    P = ctypes.c_void_p
    keep = [np.ascontiguousarray(d[k], np.int8) for k in ("W1q", "W2q")] + [
        np.ascontiguousarray(d[k], np.int32) for k in ("b1q", "b2q", "m1_mult", "m1_shift", "m2_mult", "m2_shift")]
    libs = {}
    for n in names:
        L = libs[n] = ctypes.CDLL(path(n))
        L.x4_init.argtypes = [P] * 10 + [ctypes.c_double]
        L.n4_time_shared.argtypes = [P, ctypes.c_int, P, P, ctypes.c_int] + [P] * 5
        L.n4_time_shared.restype = None
        assert L.x4_init(None, None, *[a.ctypes.data for a in keep], float(d["s_x"])) == 0
    for v in range(visits + 1):
        for core in ((0, 1) if v % 2 else (1, 0)):
            os.sched_setaffinity(0, {core})
            for n in names if v % 2 else names[::-1]:
                o, res = c.outs(1000), np.zeros(3, np.int64)
                libs[n].n4_time_shared(x.ctypes.data, 1000, g["acc1"].ctypes.data, g["acc2"].ctypes.data, 1,
                                       *[o[t].ctypes.data for t in ("xq", "a1q", "scores", "pred")], res.ctypes.data)
                if not all(np.array_equal(o[t], g[t]) for t in ("xq", "a1q", "scores", "pred")):
                    sys.exit(f"RESULT: FAIL {n} not bit-exact")
                if v:
                    T.setdefault((n, core), []).append(res / 1e9)
    print(f"ms per image (1,000 training images), median of {visits} visits: quantize, relu+requant, rescale, sum")
    for n in names:
        s = []
        for core in (0, 1):
            m = np.median(T[(n, core)], axis=0)
            s.append(np.median(np.sum(T[(n, core)], axis=1)))
            print(f"  {n:16s} core {core}  " + "  ".join(f"{q:.5f}" for q in m) + f"   {s[-1]:.5f}")
        print(f"  {n:16s} SCORE {np.mean(s):.5f}")
    print("RESULT: PASS")
    sys.exit(0)

from e3d_mlp import Fabric  # noqa: E402
from x1b_kacc import KFabric  # noqa: E402
from x4_chost import X4, alloc_uc  # noqa: E402

fab = Fabric(os.path.join(HERE, "accel.bit"))
fab.check_tiles = False
kf = KFabric(fab)
libs = {n: N4(X4(path(n), kf, fab, d).lib, d) for n in names}
sets = {M: make_sets(d, M, alloc_uc) for M in (1, 100, 500, 1000)}
xx = np.concatenate([x, x, x])                    # 3,000 images: 3 batches at M = 1000
gg = {t: np.concatenate([g[t]] * 3) for t in c.TENSORS}
modes = [("P", names[0])] + [("O", n) for n in names]
for v in range(visits + 1):
    for core in ((0, 1) if v % 2 else (1, 0)):
        os.sched_setaffinity(0, {core})
        for M in (1, 100, 1000):
            r0 = v % len(modes)
            for p, n in modes[r0:] + modes[:r0]:
                r = libs[n].run(p, sets[M], xx, M)
                ok, left = same(r, gg)
                if ok != 3000 or left:
                    sys.exit(f"RESULT: FAIL {p} {n} M={M}: {ok}/3000 poison {left}")
                if v:
                    T.setdefault((p, n, core, M), []).append(r["ns"] / 3e9)
print(f"ms per image, median of {visits} visits, 3,000 training images per call")
for p, n in modes:
    m = {(k, M): np.median(T[(p, n, k, M)]) for k in (0, 1) for M in (1, 100, 1000)}
    s = np.mean([m[(k, M)] for k in (0, 1) for M in (100, 1000)])
    print(f"{p} {n:18s} {libs[n].info:18s}" + "".join(
        f"  c{k} M={M}: {m[(k, M)]:.5f}" for M in (1, 100, 1000) for k in (0, 1)) + f"   SCORE {s:.5f}")
os.sched_setaffinity(0, {0})
for p, n in modes:
    for M in (100, 1000):
        st = np.median([libs[n].run(p, sets[M], xx, M, timed=1)["stg"] for _ in range(3)], axis=0) / 3e9
        print(f"{p} {n} stages core 0 M={M}: " + "  ".join(f"{a} {b:.5f}" for a, b in zip(STAGES, st) if b))
print("RESULT: PASS")
