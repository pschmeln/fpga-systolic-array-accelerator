"""N4: ctypes binding and checks for libn4.so (sw/n4_overlap/), shared by the board runner
(n4_run.py), the development timing (n4_dev.py) and the PC check (pc_sim/n4_pc_check.py).
No PYNQ import here.
"""
import ctypes
import time

import numpy as np

from n2_common import TENSORS, check, outs
from x4_layout import Layer, LayerBufs

POUT = 0x7FFFFFFF                                  # poison in the DMA output buffers
# n4_host.c: enum N_QUANT ..
STAGES = ("quantize", "l1_fill", "prep_rest", "l1_jobs", "l1_read", "l1_post", "l2_fill", "l2_jobs",
          "l2_read", "l2_post", "work_in_jobs", "l1", "l2")
(J_LAYER, J_M, J_KT, J_STATUS, J_CYC, J_ADV, J_INW, J_OUTW, J_S2MM_LEN, J_MM2S_SR,
 J_S2MM_SR, J_XFERS, J_POLLS, J_MM2S_BUSY, J_ADDR_BAD, J_NF) = range(16)


class N4:
    """lib: a CDLL whose x4_init has been called (register pointers, model)."""

    def __init__(self, lib, d, neon=True):
        P, I = ctypes.c_void_p, ctypes.c_int
        self.lib = lib
        lib.n4_run.restype = ctypes.c_int64
        lib.n4_run.argtypes = [I, I, P, P, I, I] + [P] * 8
        lib.n4_info.restype = ctypes.c_char_p
        lib.x4_error.restype = ctypes.c_char_p
        assert lib.n4_stages() == len(STAGES)
        if neon:
            a = [np.ascontiguousarray(d[k], np.int8) for k in ("W1q", "W2q")]
            a += [np.ascontiguousarray(d[k], np.int32)
                  for k in ("b1q", "b2q", "m1_mult", "m1_shift", "m2_mult", "m2_shift")]
            lib.n4_skip_init.argtypes = [P] * 8 + [ctypes.c_double]
            rc = lib.n4_skip_init(*[v.ctypes.data for v in a], float(d["s_x"]))
            if rc:
                raise RuntimeError(f"n4_skip_init {rc}")
        self.info = lib.n4_info().decode()

    def run(self, prog, sets, x, M, timed=0, counted=0):
        """prog 'P', 'O', 'D', 'S'; sets = ((L1, L2), (L1, L2)) LayerBufs, None for D / S.
        -> dict(o, ns, py_ns, stg, lat (batches, 2), dma_left)"""
        n = len(x)
        o, stg = outs(n), np.zeros(len(STAGES), np.int64)
        lat = np.zeros((n // M, 2), np.int64)
        arr = (Layer * 4)()
        used = []
        if prog in "PO":
            flat = [B for s in sets for B in s]
            for i, B in enumerate(flat):
                arr[i] = B.struct()
            used = flat[:2] if prog == "P" or n == M else flat
            for B in used:
                B.outb[...] = POUT
        ad = lambda a: a.ctypes.data  # noqa: E731
        t0 = time.perf_counter_ns()
        ns = self.lib.n4_run(ord(prog), counted, ctypes.byref(arr), ad(x), n, M,
                             *[ad(o[t]) for t in TENSORS], ad(stg) if timed else None, ad(lat))
        py_ns = time.perf_counter_ns() - t0
        if ns < 0:
            raise RuntimeError(f"n4_run {prog} M={M}: rc {ns}: {self.lib.x4_error().decode()}")
        left = sum(int((B.outb == POUT).sum()) for B in used)
        return dict(o=o, ns=int(ns), py_ns=py_ns, stg=stg, lat=lat, dma_left=left)

    def jobs(self):
        n = self.lib.x4_njobs()
        self.lib.x4_jobs.restype = ctypes.POINTER(ctypes.c_int32)
        return np.ctypeslib.as_array(self.lib.x4_jobs(), shape=(n * J_NF,)).reshape(n, J_NF).copy()


def make_sets(d, M, alloc):
    """Two complete sets of DMA buffers (rep8 layout) for batch size M."""
    return tuple((LayerBufs(d["W1q"], M, 0, alloc), LayerBufs(d["W2q"], M, 0, alloc)) for _ in (0, 1))


def bad_jobs(J, M, nb):
    """G6 on the records of one counted call -> list of failed checks"""
    kt, m = J[:, J_KT].astype(np.int64), J[:, J_M].astype(np.int64)
    c = {
        "jobs": len(J) == 10 * nb,
        "layer order": J[:, J_LAYER].tolist() == ([1] * 8 + [2] * 2) * nb,
        "M": (m == M).all(),
        "STATUS": (J[:, J_STATUS] == 1).all(),
        "DMA error bits": ((J[:, J_MM2S_SR] | J[:, J_S2MM_SR]) & 0x70 == 0).all(),
        "MM2S idle after": (J[:, J_MM2S_SR] & 2 != 0).all(),
        "S2MM length": (J[:, J_S2MM_LEN] == 32 * m).all(),
        "CYC_ADV": (J[:, J_ADV] == kt * (m + 14)).all(),
        "cycle identity": (J[:, J_CYC] == 8 * kt + J[:, J_ADV] + J[:, J_INW] + J[:, J_OUTW]
                           + 3 * m + kt).all(),
        "MM2S idle before": (J[:, J_MM2S_BUSY] == 0).all(),
        "address read-back": (J[:, J_ADDR_BAD] == 0).all(),
    }
    return [k for k, v in c.items() if not v]


def same(r, g):
    """-> (images equal in all six tensors, poison values left anywhere)"""
    ok, left = check(r["o"], g)
    return ok, left + r["dma_left"]
