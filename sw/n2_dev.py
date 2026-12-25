"""N2 development timing: choose the zero-skipping kernel. NEON kernels only, on the
first 1,000 MNIST TRAINING images; the array is never opened or timed here
(results/n2/prediction_2026-12-25.txt, section 1).

    python3 n2_dev.py <visits> lib_a.so lib_b.so ...      (board, folder n2dev)

Every library first passes the edge inputs (C2) and the training images against the
golden model. Then, pinned to core 0 and core 1, one call per kernel per visit in
rotating order at M = 1, 100, 1000 plus E7's dense kernel (from the unchanged libx4.so,
its register pointers left at NULL). Score = mean of the four medians
{core 0, 1} x {M = 100, 1000}; M = 1 is printed only.
"""
import csv
import ctypes
import os
import sys

import numpy as np

import n2_common as c

HERE = os.path.dirname(os.path.abspath(__file__))
visits, names = int(sys.argv[1]), sys.argv[2:]
d = dict(np.load("e4_data.npz"))
x = np.ascontiguousarray(np.load("n2_train.npz")["x_train"], np.float32)
refs = {r["set"]: r for r in csv.DictReader(open("n2_refs.csv"))}
gold = c.golden_fn(d)
g = gold(x)
v, want = c.edge_ints()
xe = c.to_float(v, float(d["s_x"]))
ge = gold(xe)
for name, gg in (("train1000", g), ("edge200", ge)):
    assert all(c.sha(gg[t]) == refs[name]["sha256_" + t] for t in c.TENSORS), name
print("golden(board) = golden(PC) on train1000 and edge200")

libs = {n: c.SkipLib(os.path.join(HERE, "n2_skip", n), d) for n in names}
bad = 0
for n, L in libs.items():
    rows = c.edge_gate(L, xe, ge)
    for M in (1, 100, 1000):
        o, _, _ = L.run(x, M)
        rows.append((M, 1, 1000) + c.check(o, g))
    fail = [r for r in rows if r[3] != r[2]]
    bad += len(fail)
    print(f"{n:16s} {L.info:32s} checks {len(rows)}  FAIL {len(fail)} {fail[:3]}")
if bad:
    sys.exit("RESULT: FAIL (not bit-exact; nothing timed)")

x4 = ctypes.CDLL(os.path.join(HERE, "libx4.so"))
P, I = ctypes.c_void_p, ctypes.c_int
x4.x4_init.argtypes = [P] * 10 + [ctypes.c_double]
x4.e7_run.restype = ctypes.c_int64
x4.e7_run.argtypes = [I, I, P, I, I] + [P] * 7
keep = [np.ascontiguousarray(d[k], np.int8) for k in ("W1q", "W2q")] + [
    np.ascontiguousarray(d[k], np.int32) for k in ("b1q", "b2q", "m1_mult", "m1_shift", "m2_mult",
                                                   "m2_shift")]
assert x4.x4_init(None, None, *[a.ctypes.data for a in keep], float(d["s_x"])) == 0


def dense(M):
    o, stg = c.outs(1000), np.zeros(5, np.int64)
    ns = x4.e7_run(1, 0, x.ctypes.data, 1000, M, *[o[t].ctypes.data for t in c.TENSORS],
                   stg.ctypes.data)
    return o, ns


T = {}
modes = ["dense"] + names
for vno in range(visits + 1):                     # visit 0 = warm-up
    for core in ((0, 1) if vno % 2 else (1, 0)):
        os.sched_setaffinity(0, {core})
        for M in (1, 100, 1000):
            r = vno % len(modes)
            for n in modes[r:] + modes[:r]:
                o, ns = dense(M) if n == "dense" else libs[n].run(x, M)[:2]
                ok, left = c.check(o, g)
                if ok != 1000 or left:
                    sys.exit(f"RESULT: FAIL {n} M={M}: {ok}/1000 poison {left}")
                if vno:
                    T.setdefault((n, core, M), []).append(ns / 1e9)
print(f"ms per image, median of {visits} visits")
print(f"{'kernel':16s}" + "".join(f"  c{k} M={M:<5d}" for M in (1, 100, 1000) for k in (0, 1)) + "   SCORE")
for n in modes:
    m = {(k, M): np.median(T[(n, k, M)]) for k in (0, 1) for M in (1, 100, 1000)}
    s = np.mean([m[(k, M)] for k in (0, 1) for M in (100, 1000)])
    print(f"{n:16s}" + "".join(f"  {m[(k, M)]:9.5f}" for M in (1, 100, 1000) for k in (0, 1)) + f"   {s:.5f}")
for n in names:                                   # where the time goes, core 0, M = 1000
    os.sched_setaffinity(0, {0})
    st = np.median([libs[n].run(x, 1000, 1, 1)[2] for _ in range(3)], axis=0) / 1e9
    print(f"{n:16s} stages c0 M=1000: " + "  ".join(f"{a} {b:.5f}" for a, b in zip(c.SK_STAGES, st)))
print("RESULT: PASS")
