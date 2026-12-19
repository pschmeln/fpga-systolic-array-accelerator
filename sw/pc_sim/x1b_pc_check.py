"""X1b host-side check on the PC (not board evidence).

Runs the X1b driver's host logic (sw/x1b_kacc.py: KBufs layout, the
activation broadcast, one job per column block, job addresses and lengths,
the re-order of the finished sums) with a NumPy stand-in for the X1b fabric:
run_jobs decodes each job's DMA input slice as KT passes (N flipped weight
rows, then M activation rows), adds the KT tile products in int32 exactly as
the wrapper's acc_mem does, and writes the M x 8 result at the job's output
address. The network output must be bit-exact with the PC golden tensors in
e4_data.npz, and each job must equal matmul_int8 over the full K
(check_tiles). Mutations of the X1b host logic must be caught
(x1b_mutation_check.sh). The RTL side of the same stream format is checked by
tb/tb_systolic_axi.cpp (job_beats) against the same golden model.

Run (WSL, repo root):  PYTHONPATH=sw/pc_sim:sw:python .venv/bin/python sw/pc_sim/x1b_pc_check.py [file]
"""
import importlib.util
import os
import sys

import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(REPO, "sw", "x1b_kacc.py")
spec = importlib.util.spec_from_file_location("x1b_under_test", path)
x1b = importlib.util.module_from_spec(spec)
spec.loader.exec_module(x1b)
from e3d_mlp import TENSORS, compare  # noqa: E402

N = 8


class FakeK(x1b.KFabric):
    def __init__(self):
        self.bufs, self.jobs, self.polls = {}, [], 0
        self.counted, self.check_tiles = False, True
        self.n_jobs = 0

    def run_jobs(self, L, M):
        inb = np.asarray(L.inb).reshape(-1)
        outb = np.asarray(L.outb).reshape(-1)
        pin, pout = L.inb.physical_address, L.outb.physical_address
        kt = L.Kt
        assert L.in_len == kt * (N + M) * N and L.out_len == M * N * 4
        for da, sa in L.addrs:
            o, i = (sa - pin), (da - pout)
            assert 0 <= o and o + L.in_len <= inb.size and 0 <= i and i + L.out_len <= outb.nbytes
            stream = inb[o:o + L.in_len].reshape(kt, N + M, N)
            acc = np.zeros((M, N), np.int64)
            for k in range(kt):                      # one pass per k-tile
                W = np.flipud(stream[k, :N]).astype(np.int64)
                A = stream[k, N:].astype(np.int64)
                acc = (acc + A @ W + 2**31) % 2**32 - 2**31   # int32 wrap, like the RTL
            outb[i // 4:i // 4 + M * N] = acc.astype(np.int32).reshape(-1)
            self.n_jobs += 1


def main():
    d = dict(np.load(os.path.join(REPO, "sw", "e4_data.npz")))
    kf = FakeK()
    mlp = x1b.LeanMLP(kf, d)
    bad = 0
    for M, n in ((1, 5), (7, 21), (100, 200)):
        idx = np.arange(n)
        hw = {t: [] for t in TENSORS}
        kf.n_jobs = 0
        for s in range(0, n, M):
            out = mlp.forward(d["x_test"][idx[s:s + M]], {k: 0 for k in x1b.STAGES})
            for t in TENSORS:
                hw[t].append(out[t])
        hw = {t: np.concatenate(v) for t, v in hw.items()}
        pc = {t: d[f"ref_test_{t}"][idx] for t in TENSORS}
        fails, ok = compare(hw, pc, pc)
        nb = -(-n // M)
        jobs_ok = kf.n_jobs == 10 * nb
        print(f"M={M}: bit-exact {int(ok.sum())}/{n} jobs {kf.n_jobs} (want {10 * nb}) "
              f"{fails if fails else ''}")
        bad += (not ok.all()) + (not jobs_ok)
    print(f"RESULT: {'PASS' if bad == 0 else 'FAIL'}")
    return bad


if __name__ == "__main__":
    sys.exit(main())
