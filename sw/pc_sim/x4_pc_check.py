"""X4 host-driver check on the PC (not board evidence).

Builds the X4 C host driver (sw/x4_chost/x4_host.c) with -DX4_SIM, so every
register access goes to a software model of the X1b wrapper + AXI DMA
(sw/pc_sim/x4_fabric_sim.c), and runs it with the real buffer-layout code
(sw/x4_layout.py) against the golden model. Checks (results/x4/
prediction_addendum_2026-12-22.txt):

  V1  the fabric model reproduces every vector of tb/vectors/axi_tests.txt (the RTL
      testbench's expected outputs, KT = 1 and KT > 1) bit for bit, fed with the
      testbench's own stream format (tb/tb_systolic_axi.cpp job_beats)
  run rep8 and share, plain / timed / counted, M = 1, 7, 100, 1024: bit-exact with
      the PC golden tensors (e4_data.npz ref_test_*) on all six tensors; result
      arrays poisoned before every call, no poison left after it (P1); no model
      errors, no bytes left in the stream; 10 jobs per batch; counted records:
      STATUS, CYC_ADV, the counter identity, S2MM length, transfers per job, N15
      counters, K1 probe after every counted share batch
  G1  1,000 + 64 synthetic signed inputs (both clips, half-way points) at M = 100:
      bit-exact with quantize.QuantMLP.forward_int on the PC (scalar quantize here;
      the board runs the NEON one)
  G2  M = 1025 returns -5 and touches no register
  P3  S2MM pointed at a scratch buffer: every image must mismatch
  B1  int32 overflow bound of both layers from the model of record
V2 (driver mutants that this check must catch) is run by --mutants.

Run (WSL, repo root):
  PYTHONPATH=sw:python .venv/bin/python sw/pc_sim/x4_pc_check.py
  PYTHONPATH=sw:python .venv/bin/python sw/pc_sim/x4_pc_check.py --mutants
"""
import ctypes
import hashlib
import importlib.util
import os
import subprocess
import sys
import tempfile

import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(REPO, "sw"))
sys.path.insert(0, os.path.join(REPO, "python"))
from e3d_mlp import TENSORS, compare, golden_on_board  # noqa: E402

N = 8
IN_K, HID, NCLS = 784, 64, 10
# x4_host.c register offsets / job record fields
W_M, W_KT, W_CTRL, W_CYC = 0x08, 0x20, 0x00, 0x0C
D_MM2S_SA, D_MM2S_LEN, D_S2MM_SR, D_S2MM_DA, D_S2MM_LEN = 0x18, 0x28, 0x34, 0x48, 0x58
(J_LAYER, J_M, J_KT, J_STATUS, J_CYC, J_ADV, J_INW, J_OUTW, J_S2MM_LEN, J_MM2S_SR,
 J_S2MM_SR, J_XFERS, J_POLLS, J_MM2S_BUSY, J_ADDR_BAD, J_NF) = range(16)
POISON8, POISON32, POISON_OUT = -128, -0x12345678, 0x7FFFFFFF


def build(host_c, out_dir):
    lib = os.path.join(out_dir, "libx4sim.so")
    cmd = ["gcc", "-O2", "-std=gnu11", "-Wall", "-Wextra", "-fPIC", "-shared", "-DX4_SIM",
           "-I" + os.path.join(REPO, "sw", "e7_cpu"), host_c,
           os.path.join(REPO, "sw", "pc_sim", "x4_fabric_sim.c"), "-o", lib]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError("build failed:\n" + r.stderr)
    return ctypes.CDLL(lib)


def load_layout(path):
    spec = importlib.util.spec_from_file_location("x4_layout_under_test", path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


class Sim:
    def __init__(self, lib, layout):
        self.lib, self.lay = lib, layout
        P = ctypes.c_void_p
        lib.x4_run.restype = ctypes.c_int64
        lib.x4_run.argtypes = [ctypes.c_int, ctypes.POINTER(layout.Layer),
                               ctypes.POINTER(layout.Layer)] + [P] + [ctypes.c_int] * 2 + [P] * 7
        lib.x4sim_rd.restype = ctypes.c_uint32
        lib.x4sim_rd.argtypes = [ctypes.c_int, ctypes.c_uint32]
        lib.x4sim_wr.argtypes = [ctypes.c_int, ctypes.c_uint32, ctypes.c_uint32]
        lib.x4sim_map.argtypes = [ctypes.c_uint32, P, ctypes.c_uint32]
        lib.x4_error.restype = ctypes.c_char_p
        lib.x4_jobs.restype = ctypes.POINTER(ctypes.c_int32)
        lib.x4_polls.restype = ctypes.c_int64
        lib.x4_set_probe.argtypes = [P, ctypes.c_uint32, P, ctypes.c_uint32, P]
        lib.x4_init.argtypes = [P] * 10 + [ctypes.c_double]
        lib.x4sim_reset()
        assert lib.x4_layer_size() == ctypes.sizeof(layout.Layer), "Layer struct mismatch"
        assert lib.x4_job_fields() == J_NF
        self.keep, self.next_pa = [], 0x10000000

    def alloc(self, shape, dtype):
        a = np.zeros(shape, dtype)
        pa = self.next_pa
        self.lib.x4sim_map(pa, a.ctypes.data, a.nbytes)
        self.next_pa += (a.nbytes + 4095) // 4096 * 4096 + 4096
        self.keep.append(a)
        return a, pa

    def errors(self):
        return ctypes.c_int.in_dll(self.lib, "x4sim_errors").value

    def jobs_done(self):
        return ctypes.c_int.in_dll(self.lib, "x4sim_jobs").value


def outs(n):
    return dict(xq=np.full((n, IN_K), POISON8, np.int8), acc1=np.full((n, HID), POISON32, np.int32),
                a1q=np.full((n, HID), POISON8, np.int8), acc2=np.full((n, NCLS), POISON32, np.int32),
                scores=np.full((n, NCLS), POISON32, np.int32), pred=np.full(n, -1, np.int32))


def poison_left(o):
    return int(sum((o[t] == (POISON8 if t in ("xq", "a1q") else POISON32)).sum()
                   for t in ("xq", "acc1", "a1q", "acc2", "scores")) + (o["pred"] == -1).sum())


def run(sim, mode, L1, L2, x, M, o, l1_out_pa=None):
    stg = np.zeros(9, np.int64)
    P = lambda a: a.ctypes.data  # noqa: E731
    for B in (L1, L2):
        B.outb[...] = POISON_OUT
    s1, s2 = L1.struct(l1_out_pa), L2.struct()
    rc = sim.lib.x4_run(mode, ctypes.byref(s1), ctypes.byref(s2), P(x), len(x), M,
                        P(o["xq"]), P(o["acc1"]), P(o["a1q"]), P(o["acc2"]), P(o["scores"]),
                        P(o["pred"]), P(stg))
    return rc, stg


def v1_vectors(sim):
    """Feed every tb/vectors/axi_tests.txt case to the fabric model in the testbench's
    stream format and compare with its expected Y."""
    txt = open(os.path.join(REPO, "tb", "vectors", "axi_tests.txt")).read().split("\n")
    cases, cur = [], None
    for ln in txt:
        p = ln.split()
        if not p:
            continue
        if p[0] == "CASE":
            cur = {"name": p[1]}
            cases.append(cur)
        elif p[0] == "M" and cur is not None:
            cur["M"], cur["K"], cur["N"] = map(int, p[1::2])
        elif p[0] in ("A", "W", "Y") and cur is not None:
            cur[p[0]] = np.array(p[1:], np.int64)
    lib, bad = sim.lib, 0
    for c in cases:
        M, K = c["M"], c["K"]
        KT = K // N
        A, W, Y = c["A"].reshape(M, K), c["W"].reshape(K, N), c["Y"].reshape(M, N)
        beats = []                                   # tb_systolic_axi.cpp job_beats
        for k in range(KT):
            for t in range(N):
                beats.append(W[k * N + N - 1 - t])
            for m in range(M):
                beats.append(A[m, k * N:(k + 1) * N])
        sbuf, spa = sim.alloc((len(beats), N), np.int8)
        sbuf[...] = np.array(beats, np.int8)
        obuf, opa = sim.alloc((M, N), np.int32)
        obuf[...] = POISON_OUT
        lib.x4sim_wr(0, W_KT, KT)
        lib.x4sim_wr(0, W_M, M)
        lib.x4sim_wr(1, D_S2MM_SR, 0x1000)
        lib.x4sim_wr(1, D_S2MM_DA, opa)
        lib.x4sim_wr(1, D_S2MM_LEN, 32 * M)
        lib.x4sim_wr(1, D_MM2S_SA, spa)
        lib.x4sim_wr(1, D_MM2S_LEN, sbuf.nbytes)
        lib.x4sim_wr(0, W_CTRL, 1)
        for _ in range(100):
            if lib.x4sim_rd(1, D_S2MM_SR) & 0x1000:
                break
        ok = np.array_equal(obuf.astype(np.int64), Y)
        bad += not ok
        print(f"  V1 {c['name']:<26} M={M:<5} KT={KT:<3} {'ok' if ok else 'MISMATCH'}")
    lib.x4sim_wr(0, W_KT, 1)
    return bad, len(cases)


def find_ties(d, g):
    """Inputs whose integer class scores have a tied maximum (none of the 10,000 test
    images has one). Blends of two test images walk the decision boundary between two
    classes; a fixed seed makes the set reproducible. The golden's argmax (NumPy) takes
    the FIRST maximum, so these inputs test the driver's argmax on ties."""
    rng = np.random.default_rng(11)
    X = d["x_test"][:2000].astype(np.float32)
    found = []
    for _ in range(60):
        a, b = rng.integers(0, 2000, 4000), rng.integers(0, 2000, 4000)
        w = rng.uniform(0, 1, (4000, 1)).astype(np.float32)
        x = (w * X[a] + (1 - w) * X[b]).astype(np.float32)
        s = g(x)["scores"]
        t = np.nonzero((s == s.max(axis=1, keepdims=True)).sum(axis=1) > 1)[0]
        found += [x[i] for i in t]
        if len(found) >= 4:
            break
    return np.ascontiguousarray(np.array(found[:4], np.float32))


def b1_bound(d):
    rows = []
    for name, W, b in (("L1", d["W1q"], d["b1q"]), ("L2", d["W2q"], d["b2q"])):
        bound = np.abs(W.astype(np.int64)).sum(axis=0) * 127 + np.abs(b.astype(np.int64))
        rows.append((name, int(bound.max()), int(bound.argmax())))
    return rows


def main(host_c, layout_py):
    d = dict(np.load(os.path.join(REPO, "sw", "e4_data.npz")))
    tmp = tempfile.mkdtemp(prefix="x4sim_")
    lay = load_layout(layout_py)
    sim = Sim(build(host_c, tmp), lay)
    lib = sim.lib
    i32 = lambda a: np.ascontiguousarray(a, np.int32)  # noqa: E731
    W1q, W2q = np.ascontiguousarray(d["W1q"], np.int8), np.ascontiguousarray(d["W2q"], np.int8)
    rc = lib.x4_init(None, None, W1q.ctypes.data, W2q.ctypes.data, i32(d["b1q"]).ctypes.data,
                     i32(d["b2q"]).ctypes.data, i32(d["m1_mult"]).ctypes.data,
                     i32(d["m1_shift"]).ctypes.data, i32(d["m2_mult"]).ctypes.data,
                     i32(d["m2_shift"]).ctypes.data, ctypes.c_double(float(d["s_x"])))
    assert rc == 0, lib.x4_error()
    # K1 probe: 8 weight rows (flipped) + 1 activation row, answer computed here
    pw = np.arange(64, dtype=np.int64).reshape(8, 8) % 23 - 11
    pa_ = np.array([5, -7, 3, 127, -127, 0, 1, -2], np.int64)
    pin, pin_pa = sim.alloc((9, N), np.int8)
    pin[:8] = pw[::-1]
    pin[8] = pa_
    pout, pout_pa = sim.alloc((N,), np.int32)
    want = i32(pa_ @ pw)
    lib.x4_set_probe(pin.ctypes.data, pin_pa, pout.ctypes.data, pout_pa, want.ctypes.data)
    bad = 0

    print("== V1: fabric model vs the RTL testbench vectors")
    vb, vn = v1_vectors(sim)
    print(f"V1 {'PASS' if vb == 0 else 'FAIL'}: {vn - vb}/{vn} vectors reproduced")
    bad += vb

    print("== B1: int32 overflow bound (max over output columns of sum|W| * 127 + |b|)")
    for name, bnd, col in b1_bound(d):
        ok = bnd < 2**31 - 1
        bad += not ok
        print(f"B1 {name}: bound {bnd:,} (column {col}) vs 2^31-1 = {2**31 - 1:,}: "
              f"{'PASS' if ok else 'FAIL'}  margin {(2**31 - 1) / bnd:.0f}x")

    print("== driver runs vs the PC golden")
    for share in (0, 1):
        for M, n in ((1, 5), (7, 21), (100, 200), (1024, 1024)):
            L1 = lay.LayerBufs(d["W1q"], M, share, sim.alloc)
            L2 = lay.LayerBufs(d["W2q"], M, share, sim.alloc)
            x = np.ascontiguousarray(d["x_test"][:n], np.float32)
            pc = {t: d[f"ref_test_{t}"][:n] for t in TENSORS}
            for mode_name, bits in (("plain", 0), ("timed", 2), ("counted", 4)):
                mode = share | bits
                o = outs(n)
                e0, j0 = sim.errors(), sim.jobs_done()
                rc, stg = run(sim, mode, L1, L2, x, M, o)
                nb = n // M
                errs, jobs = sim.errors() - e0, sim.jobs_done() - j0
                msg = []
                if rc < 0:
                    msg.append(f"rc {rc}: {lib.x4_error().decode()}")
                    fails, ok = {"rc": 1}, np.zeros(n, bool)
                else:
                    fails, ok = compare(o, pc, pc)
                pl = poison_left(o)
                left = lib.x4sim_leftover()
                want_jobs = 10 * nb + (nb if (share and bits == 4) else 0)
                if pl:
                    msg.append(f"poison left {pl}")
                if (L1.outb == POISON_OUT).any() or (L2.outb == POISON_OUT).any():
                    msg.append("DMA output not fully written")
                if errs or left:
                    msg.append(f"model errors {errs}, bytes left {left}")
                if jobs != want_jobs:
                    msg.append(f"jobs {jobs} want {want_jobs}")
                if bits == 2 and rc >= 0 and not (0 <= rc - stg.sum() < 0.5 * rc + 1e6):
                    msg.append(f"stage sum {stg.sum()} vs total {rc}")
                if bits == 4 and rc >= 0:
                    nj = lib.x4_njobs()
                    J = np.ctypeslib.as_array(lib.x4_jobs(), shape=(nj * J_NF,)).reshape(nj, J_NF)
                    kt = J[:, J_KT].astype(np.int64)
                    m_ = J[:, J_M].astype(np.int64)
                    chk = {
                        "njobs": nj == 10 * nb,
                        "status": (J[:, J_STATUS] == (0x5 if share else 0x1)).all(),
                        "adv": (J[:, J_ADV] == kt * (m_ + 14)).all(),
                        "identity": (J[:, J_CYC] == 8 * kt + J[:, J_ADV] + J[:, J_INW]
                                     + J[:, J_OUTW] + 3 * m_ + kt).all(),
                        "s2mm_len": (J[:, J_S2MM_LEN] == 32 * m_).all(),
                        "xfers": (J[:, J_XFERS] == (2 * kt if share else 1)).all(),
                        "n15": (J[:, J_MM2S_BUSY] == 0).all() and (J[:, J_ADDR_BAD] == 0).all(),
                        "probe": (not share) or (lib.x4_probe_runs() == nb and lib.x4_probe_bad() == 0),
                    }
                    msg += [f"counted {k} FAIL" for k, v in chk.items() if not v]
                good = not fails and ok.all() and not msg
                bad += not good
                print(f"  {'share' if share else 'rep8 '} M={M:<5} {mode_name:<8} bit-exact "
                      f"{int(ok.sum())}/{n} jobs {jobs} {'ok' if good else 'FAIL ' + str(fails) + ' ' + '; '.join(msg)}")
            if M == 100:
                # P3 on the PC: S2MM writes to a scratch buffer, the driver reads L1.outb
                scr, scr_pa = sim.alloc((L1.Ct, M, N), np.int32)
                o = outs(n)
                rc, _ = run(sim, share, L1, L2, x, M, o, l1_out_pa=scr_pa)
                fails, ok = compare(o, pc, pc)
                # the poison stays in L1.outb and is read as acc1: every image must mismatch
                p3 = rc >= 0 and not ok.any() and bool((L1.outb == POISON_OUT).all())
                bad += not p3
                print(f"  P3 {'share' if share else 'rep8 '} S2MM -> scratch: bit-exact {int(ok.sum())}/{n} "
                      f"(want 0) {'PASS' if p3 else 'FAIL'}")
                # G1 on the PC: synthetic signed inputs vs QuantMLP.forward_int
                rng = np.random.default_rng(20261222)
                sx = float(d["s_x"])
                xs = rng.uniform(-1.5, 1.5, (1000, IN_K)) * 127 * sx
                half = (rng.integers(-127, 127, (64, IN_K)) + 0.5) * sx
                xs = np.concatenate([xs, half]).astype(np.float32)
                xs = np.ascontiguousarray(np.concatenate([xs, xs[:36]]))
                g = golden_on_board(d)(xs)
                o = outs(len(xs))
                rc, _ = run(sim, share, L1, L2, xs, M, o)
                fails, ok = compare(o, g, g)
                g1 = rc >= 0 and not fails and ok.all()
                bad += not g1
                print(f"  G1 {'share' if share else 'rep8 '} synthetic signed inputs: bit-exact "
                      f"{int(ok.sum())}/{len(xs)}, xq min {int(o['xq'].min())} max {int(o['xq'].max())}, "
                      f"negative xq per image {float((o['xq'] < 0).sum(axis=1).mean()):.0f} "
                      f"{'PASS' if g1 else 'FAIL ' + str(fails)}")
    print("== ties: tied top class scores (argmax must take the first maximum, as NumPy)")
    g = golden_on_board(d)
    xt = find_ties(d, g)
    gt = g(xt)
    for share in (0, 1):
        L1 = lay.LayerBufs(d["W1q"], 1, share, sim.alloc)
        L2 = lay.LayerBufs(d["W2q"], 1, share, sim.alloc)
        o = outs(len(xt))
        rc, _ = run(sim, share, L1, L2, xt, 1, o)
        fails, ok = compare(o, gt, gt)
        tie_ok = rc >= 0 and len(xt) >= 1 and not fails and ok.all()
        bad += not tie_ok
        print(f"  ties {'share' if share else 'rep8 '}: {len(xt)} tied inputs, bit-exact {int(ok.sum())}/{len(xt)} "
              f"(golden classes {gt['pred'].tolist()}) {'PASS' if tie_ok else 'FAIL ' + str(fails)}")
    print("== K1 negative control: a wrong probe answer must be flagged on every batch")
    L1 = lay.LayerBufs(d["W1q"], 7, 1, sim.alloc)
    L2 = lay.LayerBufs(d["W2q"], 7, 1, sim.alloc)
    wrong = want.copy()
    wrong[3] += 1
    lib.x4_set_probe(pin.ctypes.data, pin_pa, pout.ctypes.data, pout_pa, wrong.ctypes.data)
    x = np.ascontiguousarray(d["x_test"][:21], np.float32)
    rc, _ = run(sim, 5, L1, L2, x, 7, outs(21))
    k1 = rc >= 0 and lib.x4_probe_runs() == 3 and lib.x4_probe_bad() == 3
    lib.x4_set_probe(pin.ctypes.data, pin_pa, pout.ctypes.data, pout_pa, want.ctypes.data)
    bad += not k1
    print(f"K1neg: probe runs {lib.x4_probe_runs()}, flagged {lib.x4_probe_bad()} (want 3 and 3): "
          f"{'PASS' if k1 else 'FAIL'}")
    print("== G2: M = 1025 is refused before any register access")
    L1 = lay.LayerBufs(d["W1q"], 1, 0, sim.alloc)
    s1 = L1.struct()
    s1.M = 1025
    s2 = lay.LayerBufs(d["W2q"], 1, 0, sim.alloc).struct()
    s2.M = 1025
    regs = [lib.x4sim_rd(0, r) for r in (W_M, W_KT, W_CYC)] + [lib.x4sim_rd(1, r) for r in (D_MM2S_SA, D_S2MM_DA)]
    o = outs(1025)
    x = np.zeros((1025, IN_K), np.float32)
    stg = np.zeros(9, np.int64)
    rc = lib.x4_run(0, ctypes.byref(s1), ctypes.byref(s2), x.ctypes.data, 1025, 1025,
                    *[o[t].ctypes.data for t in TENSORS], stg.ctypes.data)
    regs2 = [lib.x4sim_rd(0, r) for r in (W_M, W_KT, W_CYC)] + [lib.x4sim_rd(1, r) for r in (D_MM2S_SA, D_S2MM_DA)]
    g2 = rc == -5 and regs == regs2
    bad += not g2
    print(f"G2 M=1025: rc {rc} (want -5), registers unchanged {regs == regs2}: {'PASS' if g2 else 'FAIL'}")
    print(f"RESULT: {'PASS' if bad == 0 else 'FAIL'}")
    return 1 if bad else 0


# ---------------------------------------------------------------- V2: mutants
HOST = os.path.join(REPO, "sw", "x4_chost", "x4_host.c")
LAYOUT = os.path.join(REPO, "sw", "x4_layout.py")
MUTANTS = [  # (name, file, old, new); old must occur exactly once
    ("no clear_ioc before arming S2MM", HOST,
     "        G.mm2s_busy = G.addr_bad = 0;\n        if ((rc = clear_ioc(D_S2MM_SR)) < 0) return rc;\n",
     "        G.mm2s_busy = G.addr_bad = 0;\n"),
    ("poll IDLE instead of IOC", HOST,
     "        if (s & SR_IOC)\n            return p;", "        if (s & SR_IDLE)\n            return p;"),
    ("read-out before the S2MM wait", HOST,
     "        if ((rc = wait_ioc(D_S2MM_SR)) < 0) return rc;\n        polls += rc;\n", ""),
    ("wrong ilen stride (one pass)", HOST,
     "            WRD(D_MM2S_SA, L->in_pa + c * ilen);\n",
     "            WRD(D_MM2S_SA, L->in_pa + c * (ilen / Kt));\n"),
    ("wrong c*olen offset", HOST,
     "        WRD(D_S2MM_DA, L->out_pa + c * olen);      /* arm S2MM (finished sums) */",
     "        WRD(D_S2MM_DA, L->out_pa);"),
    ("share without the weight transfer", HOST,
     "                WRD(D_MM2S_LEN, TN * TN);\n                if ((rc = wait_ioc(D_MM2S_SR)) < 0) return rc;\n",
     "                if (0) return rc;\n"),
    ("bias added twice", HOST, "                d[j] = s[j] + b[j];", "                d[j] = s[j] + 2 * b[j];"),
    ("rep8 fill: activations over the weight rows", HOST,
     "memcpy(L->in + ((size_t)(c * Kt + k) * (TN + M) + TN) * TN, G.gat, blk);",
     "memcpy(L->in + ((size_t)(c * Kt + k) * (TN + M)) * TN, G.gat, blk);"),
    ("rep8 fill: only column block 0", HOST,
     "            for (int c = 0; c < L->Ct; c++)\n                memcpy(L->in",
     "            for (int c = 0; c < 1; c++)\n                memcpy(L->in"),
    ("share: activation block of pass 0 every pass", HOST,
     "WRD(D_MM2S_SA, L->in_pa + k * M * TN);", "WRD(D_MM2S_SA, L->in_pa);"),
    ("read-out: last column block not clipped to C", HOST,
     "const int nc = C - c * TN < TN ? C - c * TN : TN;", "const int nc = TN;"),
    ("argmax takes the last maximum", HOST, "if (s[j] > s[best]) best = j;", "if (s[j] >= s[best]) best = j;"),
    ("M register not written", HOST, "    WRW(W_M, M);                                   /* once per layer per batch */\n", ""),
    ("weight tiles not flipped", LAYOUT, "return np.ascontiguousarray(tiles[:, :, ::-1, :])",
     "return np.ascontiguousarray(tiles)"),
    ("weight tiles transposed", LAYOUT, "tiles = Wp.reshape(Kt, N, Ct, N).transpose(2, 0, 1, 3)",
     "tiles = Wp.reshape(Kt, N, Ct, N).transpose(2, 0, 3, 1)"),
    ("probe answer ignored (K1 has no teeth)", HOST,
     "        bad |= G.pr_out[j] != G.pr_want[j];", "        bad |= 0;"),
]
# Equivalent mutants (same output for every input; listed, not counted):
#   "ReLU missing" (remove `if (a < 0) a = 0;` before the requant): for acc < 0,
#   acc*m0 + 2^30 <= 0 because m0 >= 2^30, so requant() returns <= 0 and the next
#   line clips a1q to 0 anyway. The ReLU is kept because it states the network.
EQUIVALENT = [("ReLU missing (equivalent: requant of a negative is <= 0, then clipped to 0)", HOST,
               "            if (a < 0) a = 0;\n", "")]
NOT_DETECTABLE = [
    ("DSB st removed before the first register write (barrier)", HOST,
     "    DSB_W();                                       /* the fill has reached DDR */\n", ""),
    ("DSB sy removed after the last poll (barrier)", HOST,
     "    DSB_R();                                       /* output reads after completion */\n", ""),
]


def mutants():
    tmp = tempfile.mkdtemp(prefix="x4mut_")
    env = dict(os.environ)
    py = sys.executable

    def one(name, f, old, new):
        src = open(f).read()
        assert src.count(old) == 1, f"mutation '{name}' does not apply ({src.count(old)} matches)"
        path = os.path.join(tmp, os.path.basename(f))
        open(path, "w").write(src.replace(old, new))
        args = [py, __file__, "--host", path if f == HOST else HOST,
                "--layout", path if f == LAYOUT else LAYOUT]
        r = subprocess.run(args, capture_output=True, text=True, env=env, timeout=1200)
        out = r.stdout + r.stderr
        res = "PASS" if "RESULT: PASS" in out and r.returncode == 0 else "FAIL/crash"
        return res, hashlib.md5(open(path, "rb").read()).hexdigest()[:8]

    print("== unmodified (expect PASS)")
    r = subprocess.run([py, __file__], capture_output=True, text=True, timeout=1200)
    base = "RESULT: PASS" in r.stdout and r.returncode == 0
    print(f"  unmodified: {'PASS' if base else 'FAIL'}")
    killed = 0
    print("== V2 mutants (each must FAIL)")
    for m in MUTANTS:
        res, h = one(*m)
        k = res != "PASS"
        killed += k
        print(f"  {'killed' if k else 'SURVIVED'}  {m[0]}  ({os.path.basename(m[1])}, md5 {h})")
    print("== equivalent mutants (listed, not counted)")
    for m in EQUIVALENT:
        res, h = one(*m)
        print(f"  equivalent: {m[0]} -> check says {res}")
    print("== barrier mutants (the PC model cannot see memory ordering; listed, not counted)")
    for m in NOT_DETECTABLE:
        res, h = one(*m)
        print(f"  not detectable on the PC: {m[0]} -> check says {res}")
    ok = base and killed == len(MUTANTS)
    print(f"V2 {'PASS' if ok else 'FAIL'}: {killed}/{len(MUTANTS)} mutants killed; "
          f"{len(NOT_DETECTABLE)} barrier mutants not detectable on the PC")
    print(f"RESULT: {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    a = sys.argv[1:]
    if "--mutants" in a:
        sys.exit(mutants())
    host = a[a.index("--host") + 1] if "--host" in a else HOST
    layout = a[a.index("--layout") + 1] if "--layout" in a else LAYOUT
    sys.exit(main(host, layout))
