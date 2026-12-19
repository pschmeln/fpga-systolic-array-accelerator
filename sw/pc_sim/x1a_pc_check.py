"""X1a host-side check on the PC (not board evidence).

Runs the lean driver's host logic (sw/x1a_lean.py: LayerBufs layout, the
activation broadcast, job addresses, k-tile sum, precomputed Requant) with a
NumPy stand-in for the fabric: run_jobs is replaced by code that decodes each
job's DMA addresses back to its slot in the input buffer and computes
flipud(weights)^T-style A @ W exactly as the wrapper does. The output must be
bit-exact with the PC golden tensors in e4_data.npz. Mutations of the lean
logic must be caught (see x1a_mutation_check.sh).

Run (WSL, repo root):  PYTHONPATH=sw/pc_sim:sw:python .venv/bin/python sw/pc_sim/x1a_pc_check.py [file]
"""
import importlib.util
import os
import sys

import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(REPO, "sw", "x1a_lean.py")
spec = importlib.util.spec_from_file_location("x1a_under_test", path)
x1a = importlib.util.module_from_spec(spec)
spec.loader.exec_module(x1a)
from e3d_mlp import TENSORS, compare, requant  # noqa: E402

N = 8


class FakeLean(x1a.LeanFabric):
    def __init__(self):
        self.bufs, self.jobs, self.polls = {}, [], 0
        self.counted = self.check_tiles = False

    def run_jobs(self, L, M):
        inb = np.asarray(L.inb).reshape(-1)
        outb = np.asarray(L.outb).reshape(-1)
        pin, pout = L.inb.physical_address, L.outb.physical_address
        for da, sa in L.addrs:
            o, i = (sa - pin), (da - pout)
            job = inb[o:o + L.in_len].reshape(N + M, N)
            W = np.flipud(job[:N]).astype(np.int64)      # the wrapper un-flips
            A = job[N:].astype(np.int64)
            outb[i // 4:i // 4 + M * N] = (A @ W).astype(np.int32).reshape(-1)


def main():
    d = dict(np.load(os.path.join(REPO, "sw", "e4_data.npz")))
    lean = FakeLean()
    mlp = x1a.LeanMLP(lean, d)
    # Requant vs the e3d requant, on random accumulators incl. negative values
    rng = np.random.default_rng(1)
    acc = rng.integers(-2**24, 2**24, size=(500, 64))
    ok_rq = (np.array_equal(mlp.rq1(acc), requant(acc, d["m1_mult"], d["m1_shift"]))
             and np.array_equal(mlp.rq2(acc[:, :10]),
                                requant(acc[:, :10], d["m2_mult"], d["m2_shift"])))
    print(f"Requant == e3d requant: {ok_rq}")
    bad = int(not ok_rq)
    for M, n in ((1, 5), (7, 21), (100, 200)):
        idx = np.arange(n)
        hw = {t: [] for t in TENSORS}
        for s in range(0, n, M):
            out = mlp.forward(d["x_test"][idx[s:s + M]], {k: 0 for k in x1a.STAGES})
            for t in TENSORS:
                hw[t].append(out[t])
        hw = {t: np.concatenate(v) for t, v in hw.items()}
        pc = {t: d[f"ref_test_{t}"][idx] for t in TENSORS}
        fails, ok = compare(hw, pc, pc)
        print(f"M={M}: bit-exact {int(ok.sum())}/{n} {fails if fails else ''}")
        bad += not ok.all()
    print(f"RESULT: {'PASS' if bad == 0 else 'FAIL'}")
    return bad


if __name__ == "__main__":
    sys.exit(main())
