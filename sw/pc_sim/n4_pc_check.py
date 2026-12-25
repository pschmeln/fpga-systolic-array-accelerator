"""N4 host check on the PC (not board evidence): sw/n4_overlap/n4_host.c built with -DX4_SIM
against the software model of the wrapper + DMA (x4_fabric_sim.c), before it touches the
board. Programs P and O only (D and S need NEON). Also checks that the negative controls
m1-m5 and m7 are caught (m6, the cache, needs the real chip).

Run (WSL, repo root):  PYTHONPATH=sw:python .venv/bin/python sw/pc_sim/n4_pc_check.py
"""
import ctypes
import os
import subprocess
import sys
import tempfile

import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
for p in ("sw", "python", os.path.join("sw", "pc_sim")):
    sys.path.insert(0, os.path.join(REPO, p))
import n2_common as c  # noqa: E402
import x4_layout  # noqa: E402
from n4_common import N4, bad_jobs, make_sets, same  # noqa: E402
from x4_pc_check import Sim  # noqa: E402

d = dict(np.load(os.path.join(REPO, "sw", "e4_data.npz")))
tmp = tempfile.mkdtemp(prefix="n4sim_")
xt = np.ascontiguousarray(d["x_test"][:1000], np.float32)
gt = {t: d["ref_test_" + t][:1000] for t in c.TENSORS}
xe = c.to_float(c.edge_ints()[0], float(d["s_x"]))
ge = c.golden_fn(d)(xe)
i32 = lambda a: np.ascontiguousarray(a, np.int32)  # noqa: E731


def build(mut, chunk):
    lib = os.path.join(tmp, f"n4_{mut}_{chunk}.so")
    r = subprocess.run(["gcc", "-O2", "-std=gnu11", "-Wall", "-Wextra", "-fPIC", "-shared", "-DX4_SIM",
                        f"-DN4_MUT={mut}", f"-DN4_CHUNK={chunk}", "-I" + os.path.join(REPO, "sw", "e7_cpu"),
                        os.path.join(REPO, "sw", "n4_overlap", "n4_host.c"),
                        os.path.join(REPO, "sw", "n4_overlap", "n4_shared.c"),
                        os.path.join(REPO, "sw", "pc_sim", "x4_fabric_sim.c"), "-o", lib],
                       capture_output=True, text=True)
    if r.returncode or r.stderr:
        print(r.stderr)
    if r.returncode:
        sys.exit("BUILD FAIL")
    sim = Sim(ctypes.CDLL(lib), x4_layout)
    keep = [np.ascontiguousarray(d[k], np.int8) for k in ("W1q", "W2q")] + [
        i32(d[k]) for k in ("b1q", "b2q", "m1_mult", "m1_shift", "m2_mult", "m2_shift")]
    assert sim.lib.x4_init(None, None, *[a.ctypes.data for a in keep], float(d["s_x"])) == 0
    return sim, N4(sim.lib, d, neon=False)


bad = 0
for chunk in (112, 784):
    sim, n4 = build(0, chunk)
    for M, n in ((1, 1), (1, 2), (1, 25), (7, 196), (100, 100), (100, 1000), (1000, 1000)):
        sets = make_sets(d, M, sim.alloc)
        for prog in "PO":
            for x, g, name in ((xt, gt, "test"), (xe, ge, "edge")):
                k = n if name == "test" else n if n <= 196 else 200
                if k % M:
                    continue
                e0 = sim.errors()
                r = n4.run(prog, sets, x[:k], M, timed=1, counted=1)
                ok, left = same(r, {t: g[t][:k] for t in c.TENSORS})
                fails = bad_jobs(n4.jobs(), M, k // M)
                order = bool((np.diff(r["lat"][:, 1]) > 0).all() and (r["lat"][:, 1] > r["lat"][:, 0]).all())
                good = ok == k and left == 0 and not fails and sim.errors() == e0 and order
                bad += not good
                print(f"chunk {chunk} {prog} {name} M={M:<4d} n={k:<4d} bit-exact {ok}/{k} poison {left} "
                      f"jobs {fails or 'ok'} model errors {sim.errors() - e0}  {'PASS' if good else 'FAIL'}")
for mut in (1, 2, 3, 4, 5, 7):
    sim, n4 = build(mut, 784)
    res = {}
    for M, n in ((1, 200), (100, 1000)):
        r = n4.run("O", make_sets(d, M, sim.alloc), xt[:n], M)
        res[M] = n - same(r, {t: gt[t][:n] for t in c.TENSORS})[0]
    caught = sum(res.values()) > 0
    bad += not caught
    print(f"mutant m{mut}: wrong images M=1 {res[1]}/200, M=100 {res[100]}/1000  "
          f"{'CAUGHT' if caught else 'NOT CAUGHT: FAIL'}")
print("RESULT: " + ("PASS" if not bad else f"FAIL ({bad})"))
sys.exit(bad != 0)
