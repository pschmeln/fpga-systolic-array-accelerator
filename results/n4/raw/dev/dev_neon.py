# D against D0 and S against S0 (NEON programs only, training images)
import ctypes, os, sys, numpy as np
sys.path.insert(0, os.getcwd())
import n2_common as c
from n4_common import N4, same
d = dict(np.load("e4_data.npz")); x = np.ascontiguousarray(np.load("n2_train.npz")["x_train"], np.float32); g = c.golden_fn(d)(x)
P = ctypes.c_void_p; I = ctypes.c_int
keep = [np.ascontiguousarray(d[k], np.int8) for k in ("W1q", "W2q")] + [np.ascontiguousarray(d[k], np.int32) for k in ("b1q", "b2q", "m1_mult", "m1_shift", "m2_mult", "m2_shift")]
def init(p):
    L = ctypes.CDLL(p); L.x4_init.argtypes = [P]*10 + [ctypes.c_double]
    assert L.x4_init(None, None, *[a.ctypes.data for a in keep], float(d["s_x"])) == 0
    return L
n4 = N4(init("./n4_overlap/" + sys.argv[1]), d); x4 = init("./libx4.so"); s0 = c.SkipLib("./n2_skip/lib_n2.so", d)
x4.e7_run.restype = ctypes.c_int64; x4.e7_run.argtypes = [I, I, P, I, I] + [P]*7
def d0(M):
    o, st = c.outs(1000), np.zeros(5, np.int64)
    return o, x4.e7_run(1, 0, x.ctypes.data, 1000, M, *[o[t].ctypes.data for t in c.TENSORS], st.ctypes.data)
T = {}
for v in range(11):
    for core in (0, 1):
        os.sched_setaffinity(0, {core})
        for M in (1, 100, 1000):
            for m in ("D", "D0", "S", "S0")[::1 if v % 2 else -1]:
                if m == "D0": o, ns = d0(M)
                elif m == "S0": o, ns = s0.run(x, M)[:2]
                else:
                    r = n4.run(m, None, x, M); o, ns = r["o"], r["ns"]
                assert c.check(o, g) == (1000, 0), (m, M)
                if v: T.setdefault((m, core, M), []).append(ns/1e9)
print("NEON programs only, 1,000 training images, ms per image, median of 10,", sys.argv[1])
for m in ("D", "D0", "S", "S0"):
    print(f"{m:3s}" + "".join(f"  c{k} M={M} {np.median(T[(m,k,M)]):.5f}" for M in (1,100,1000) for k in (0,1)))
