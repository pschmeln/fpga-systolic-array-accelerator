"""X4, board side: the C host driver (sw/x4_chost/x4_host.c) around the X1b overlay,
measured with the E5 method in the same session as E7 NEON C (1 and 2 cores) and
the X1b Python driver.

What runs (results/x4/prediction_2026-12-19.txt and the checks it gained in
results/x4/prediction_addendum_2026-12-22.txt):
  1. provenance gates D1-D3 (sources, libx4.so, overlay, data, golden SHA)
  2. pre-run gates: F2/O1 (build log), V1/V2/B1 (PC logs), E1 pre-run (the
     standalone E7 binary, bit-exact), P2 (distinct buffers), T1 (one job, wall
     vs counter), P3 (stale-output negative control), F1 (fault injection, both
     layouts, both layers), G1 (signed synthetic inputs), G2 (M = 7, 333, 1024,
     1025), O3 (10,000 images at M = 1 with a memory hog on core 1); O2 (no-barrier
     build under the hog) is recorded, not a gate. ANY GATE FAIL STOPS THE RUN.
  3. the timing run of record: M = 1, 100, 1000 with n = 100, 100, 1000 images per
     repeat (S4), 1 warm-up + 7 timed repeats, the mode order rotated per repeat
     (S1); every call: result arrays and DMA output buffers poisoned (P1), checked
     bit-exact vs the board golden and the PC golden, outer clock (W1), counters
     after plain calls (F3), every job's counters in counted mode (C3, N15, K1)
  4. all 10,000 images: rep8 and share at M = 1, 100, 1000, plain and counted (C2)
  5. E1 post-run: the standalone E7 binary again
Analysis (medians, pairwise verdicts, E1/E2/T2/W2, the prediction's ranges):
python/x4_analyze.py on the PC.

Modes (one ctypes call per repeat; the time is CLOCK_MONOTONIC around each batch,
inside C, as E7):
  x4_rep8          C host, X1b layout (8x activation copy): END TO END OF RECORD
  x4_rep8_timed    + per-stage timestamps
  x4_rep8_counted  + every job's counters read and kept
  x4_share         C host, activations written once (2 KT transfers per job)
  x4_share_timed, x4_share_counted
  e7_neon          E7's forward_neon in libx4.so, 1 core     (in-library control)
  e7_neon2t        the same on 2 cores (M >= 100, as E7)
  e7_neon_timed    the same with E7's stage timestamps
  x1b              the X1b Python driver (sw/x1b_kacc.py, unmodified), no timers

Needs, in this folder on the board: accel.bit, accel.hwh (overlays/x1b),
e4_data.npz, e3d_mlp.py, e5_timing.py, x1a_lean.py, x1b_kacc.py, x4_layout.py,
x4_chost.py, golden_model.py, quantize.py, data.py, x4_manifest.txt (PC md5s),
pc_check.txt, pc_mutation_check.txt (PC logs), x4_chost/ (built by build.sh),
e7_cpu/ (mlp_neon.c, mlp.h), and the E7 folder ../e7 (e7_cpu/e7_mlp, e7_data/).
Run:   sudo python3 x4_chost.py [reverse] [quick]     (via x4_chost/run_x4.sh)
"""
import ctypes
import hashlib
import os
import subprocess
import sys
import time

import numpy as np
from pynq import allocate
from pynq.ps import Clocks

HERE = os.path.dirname(os.path.abspath(globals().get("__file__", "./x")))
sys.path.insert(0, HERE)
from e3d_mlp import (CYC_ADV, CYC_TOTAL, IN_WAIT, INFO, INFO_EXPECTED, MREG,  # noqa: E402
                     OUT_WAIT, STATUS, TENSORS, Fabric, compare, golden_on_board)
from e5_timing import environment  # noqa: E402
from x1a_lean import LeanMLP, md5  # noqa: E402
from x1b_kacc import KT_REG, MMAX_REG, KFabric  # noqa: E402
from x4_layout import N, Layer, LayerBufs  # noqa: E402

BIT_MD5 = "20d93ac98d352da65bd3ee6f1414b4ca"
HWH_MD5 = "ff77ea8c1c62defb075803fea6b5e993"
NPZ_MD5 = "a257f2262d5fa19b6528a272e272e4b5"
E7_BIN_MD5 = "4cbd9e9fdd66614abd5ca8504c9917e0"
SHA_REF = "14c48cfdac2a5d3f"          # scores SHA-256 (16), X1a/X1b/E4
EXPECTED_CORRECT = 9801
CONFIGS = [(1, 100), (100, 100), (1000, 1000)]   # S4: M = 1 uses 100 images
REPS, WARMUP = 7, 1
ALL_M = (1, 100, 1000, 7, 333, 1024)
D_MM2S_SR, D_MM2S_SA, D_S2MM_SR, D_S2MM_DA = 0x04, 0x18, 0x34, 0x48
P8, P32, POUT = -128, -0x12345678, 0x7FFFFFFF
(J_LAYER, J_M, J_KT, J_STATUS, J_CYC, J_ADV, J_INW, J_OUTW, J_S2MM_LEN, J_MM2S_SR,
 J_S2MM_SR, J_XFERS, J_POLLS, J_MM2S_BUSY, J_ADDR_BAD, J_NF) = range(16)
STAGES = ("quantize", "l1_fill", "l1_jobs", "l1_read", "l1_post", "l2_fill", "l2_jobs",
          "l2_read", "l2_post")
E7_STAGES = ("quantize", "l1", "l1_post", "l2", "l2_post")
X4_MODES = {"x4_rep8": 0, "x4_rep8_timed": 2, "x4_rep8_counted": 4,
            "x4_share": 1, "x4_share_timed": 3, "x4_share_counted": 5}
MODES = list(X4_MODES) + ["e7_neon", "e7_neon2t", "e7_neon_timed", "x1b"]
clk = time.perf_counter_ns
E7_DIR = os.path.join(HERE, "..", "e7")


def cyc_formula(kt, M):
    return (kt - 1) * (M + 23) + 23 + 4 * M


def sha16(scores):
    return hashlib.sha256(np.ascontiguousarray(scores, np.int64).tobytes()).hexdigest()[:16]


def md5_nocr(path):
    with open(path, "rb") as f:
        return hashlib.md5(f.read().replace(b"\r", b"")).hexdigest()


def outs(n):
    return dict(xq=np.full((n, 784), P8, np.int8), acc1=np.full((n, 64), P32, np.int32),
                a1q=np.full((n, 64), P8, np.int8), acc2=np.full((n, 10), P32, np.int32),
                scores=np.full((n, 10), P32, np.int32), pred=np.full(n, -1, np.int32))


def poison_left(o):
    return int(sum(int((o[t] == (P8 if t in ("xq", "a1q") else P32)).sum())
                   for t in ("xq", "acc1", "a1q", "acc2", "scores")) + int((o["pred"] == -1).sum()))


class Gates:
    def __init__(self):
        self.rows = []

    def add(self, gid, ok, detail, kind="GATE"):
        self.rows.append((gid, kind, "PASS" if ok else "FAIL", detail))
        print(f"{kind} {gid}: {'PASS' if ok else 'FAIL'}  {detail}", flush=True)
        return ok

    def failed(self):
        return [r for r in self.rows if r[1] == "GATE" and r[2] == "FAIL"]


# ---------------------------------------------------------------------------
class X4:
    """libx4.so (or libx4_nobar.so) bound with ctypes."""

    def __init__(self, path, kf, fab, d):
        self.path = path
        self.lib = lib = ctypes.CDLL(path)
        P, I, L = ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(Layer)
        lib.x4_run.restype = ctypes.c_int64
        lib.x4_run.argtypes = [I, L, L, P, I, I] + [P] * 7
        lib.e7_run.restype = ctypes.c_int64
        lib.e7_run.argtypes = [I, I, P, I, I] + [P] * 7
        lib.x4_init.argtypes = [P] * 10 + [ctypes.c_double]
        lib.x4_error.restype = ctypes.c_char_p
        lib.x4_jobs.restype = ctypes.POINTER(ctypes.c_int32)
        lib.x4_polls.restype = ctypes.c_int64
        lib.x4_set_probe.argtypes = [P, ctypes.c_uint32, P, ctypes.c_uint32, P]
        lib.x4_calib.argtypes = [L, P]
        lib.x4_time_job.argtypes = [L, I, I, P, P]
        assert lib.x4_layer_size() == ctypes.sizeof(Layer), "Layer struct size differs"
        assert lib.x4_job_fields() == J_NF, "job record size differs"
        i32 = lambda a: np.ascontiguousarray(a, np.int32)  # noqa: E731
        for k in ("m1_mult", "m2_mult"):
            assert d[k].max() < 2**31 and d[k].min() >= 0
        self.keep = [np.ascontiguousarray(d["W1q"], np.int8), np.ascontiguousarray(d["W2q"], np.int8)]
        self.keep += [i32(d[k]) for k in ("b1q", "b2q", "m1_mult", "m1_shift", "m2_mult", "m2_shift")]
        t0 = clk()
        rc = lib.x4_init(kf.mmio.array.ctypes.data, fab.dregs.array.ctypes.data,
                         *[a.ctypes.data for a in self.keep], ctypes.c_double(float(d["s_x"])))
        self.init_ms = (clk() - t0) / 1e6
        if rc:
            raise RuntimeError("x4_init: " + lib.x4_error().decode())

    def err(self):
        return self.lib.x4_error().decode()

    def jobs(self):
        n = self.lib.x4_njobs()
        if n == 0:
            return np.zeros((0, J_NF), np.int32)
        return np.ctypeslib.as_array(self.lib.x4_jobs(), shape=(n * J_NF,)).reshape(n, J_NF).copy()


def alloc_uc(shape, dtype):
    b = allocate(shape=shape, dtype=dtype, cacheable=False)
    return b, b.physical_address


class Runner:
    """One place that runs a mode on images and checks it."""

    def __init__(self, x4, lays, kf, mlp_b, d):
        self.x4, self.lays, self.kf, self.mlp_b, self.d = x4, lays, kf, mlp_b, d

    def x4_call(self, lib, mode, L1, L2, x, M, o, out_pa=None):
        for B in (L1, L2):
            B.outb[...] = POUT                         # P1: DMA output poisoned
        s1, s2 = L1.struct(out_pa), L2.struct()
        stg = np.zeros(9, np.int64)                    # W2: zeroed before every call
        P = lambda a: a.ctypes.data  # noqa: E731
        t0 = clk()
        tot = lib.x4_run(mode, ctypes.byref(s1), ctypes.byref(s2), P(x), len(x), M,
                         P(o["xq"]), P(o["acc1"]), P(o["a1q"]), P(o["acc2"]), P(o["scores"]),
                         P(o["pred"]), P(stg))
        wall = clk() - t0
        dma_left = int((L1.outb == POUT).sum() + (L2.outb == POUT).sum())
        return tot, wall, stg, dma_left

    def run(self, mode, x, M, share=None):
        """-> dict(o, c_ns, py_ns, stg, dma_left, jobs, polls, probe)"""
        n = len(x)
        o = outs(n)
        r = dict(o=o, stg=None, dma_left=0, jobs=None, polls=0, probe=(0, 0))
        lib = self.x4.lib
        if mode in X4_MODES:
            bits = X4_MODES[mode]
            L1, L2 = self.lays[(bits & 1, M)]
            tot, wall, stg, left = self.x4_call(lib, bits, L1, L2, x, M, o)
            if tot < 0:
                raise RuntimeError(f"{mode} M={M}: rc {tot}: {self.x4.err()}")
            r.update(c_ns=tot, py_ns=wall, stg=stg if bits & 2 else None, dma_left=left,
                     polls=lib.x4_polls(), probe=(lib.x4_probe_runs(), lib.x4_probe_bad()))
            if bits & 4:
                r["jobs"] = self.x4.jobs()
        elif mode.startswith("e7_"):
            th = 2 if mode == "e7_neon2t" else 1
            timed = int(mode == "e7_neon_timed")
            stg = np.zeros(5, np.int64)
            P = lambda a: a.ctypes.data  # noqa: E731
            t0 = clk()
            tot = lib.e7_run(th, timed, P(x), n, M, P(o["xq"]), P(o["acc1"]), P(o["a1q"]),
                             P(o["acc2"]), P(o["scores"]), P(o["pred"]), P(stg))
            wall = clk() - t0
            if tot < 0:
                raise RuntimeError(f"{mode}: rc {tot}: {self.x4.err()}")
            r.update(c_ns=tot, py_ns=wall, stg=stg if timed else None)
        else:                                          # x1b Python driver, X1b's timing
            mine = [L for (nm, m_), L in self.kf.bufs.items() if m_ == M]   # this M only
            for L in mine:
                L.out3[...] = POUT
                L.outb.flush()
            hw = {t: [] for t in TENSORS}
            tot = 0
            t0 = clk()
            for s in range(0, n, M):
                ta = clk()
                out = self.mlp_b.forward(x[s:s + M])
                tot += clk() - ta
                for t in TENSORS:
                    hw[t].append(out[t])
            wall = clk() - t0
            r["o"] = {t: np.concatenate(v) for t, v in hw.items()}
            mine = [L for (nm, m_), L in self.kf.bufs.items() if m_ == M]
            r.update(c_ns=tot, py_ns=wall, dma_left=sum(int((L.out3 == POUT).sum()) for L in mine))
        return r


def counted_checks(J, share, M, nb):
    """C3 + N15 on every job of one counted call. -> (ok, detail)"""
    kt = J[:, J_KT].astype(np.int64)
    m_ = J[:, J_M].astype(np.int64)
    c = {
        "jobs=10*batches": len(J) == 10 * nb,
        "M": bool((m_ == M).all()),
        "STATUS": bool((J[:, J_STATUS] == (0x5 if share else 0x1)).all()),
        "DMA err bits": bool(((J[:, J_MM2S_SR] | J[:, J_S2MM_SR]) & 0x70 == 0).all()),
        "MM2S idle after job": bool((J[:, J_MM2S_SR] & 0x2 != 0).all()),
        "S2MM len": bool((J[:, J_S2MM_LEN] == 32 * m_).all()),
        "CYC_ADV": bool((J[:, J_ADV] == kt * (m_ + 14)).all()),
        "identity": bool((J[:, J_CYC] == 8 * kt + J[:, J_ADV] + J[:, J_INW] + J[:, J_OUTW]
                          + 3 * m_ + kt).all()),
        "xfers": bool((J[:, J_XFERS] == (2 * kt if share else 1)).all()),
        "N15 MM2S idle before program": bool((J[:, J_MM2S_BUSY] == 0).all()),
        "N15 address read-back": bool((J[:, J_ADDR_BAD] == 0).all()),
        "polls>0": bool((J[:, J_POLLS] > 0).all()),
    }
    bad = [k for k, v in c.items() if not v]
    return not bad, ("ok" if not bad else "FAIL " + ",".join(bad))


# ---------------------------------------------------------------------------
def e7_standalone(tag):
    """E1: the E7 record binary, run now, in this boot. -> (ok, md5, {(mode, M): [ms]})"""
    exe = os.path.join(E7_DIR, "e7_cpu", "e7_mlp")
    h = md5(exe)
    outd = os.path.join(HERE, f"e1_out_{tag}")
    os.makedirs(outd, exist_ok=True)
    t0 = time.time()
    p = subprocess.run([exe, os.path.join(E7_DIR, "e7_data"), outd], capture_output=True, text=True)
    with open(os.path.join(HERE, f"x4_e7_standalone_{tag}.txt"), "w") as f:
        f.write(p.stdout + p.stderr + f"\nEXIT {p.returncode}\n")
    reps, bad = {}, 0
    for ln in p.stdout.splitlines():
        if ln.startswith("CHECK10K"):
            _, v, M, nbad, corr = ln.split()[:5]
            bad += int(nbad) != 0 or int(corr) != EXPECTED_CORRECT
        if ln.startswith("REP "):
            f_ = ln[4:].split(",")
            M, mode, warm, mism = int(f_[0]), f_[1], int(f_[3]), int(f_[7])
            bad += mism != 0
            if not warm:
                reps.setdefault((mode, M), []).append(float(f_[6]))
    ok = p.returncode == 0 and bad == 0 and h == E7_BIN_MD5 and "DONE" in p.stdout
    print(f"E1 standalone ({tag}): exit {p.returncode}, md5 {h}, mismatches {bad}, "
          f"{time.time() - t0:.0f} s; " + ", ".join(
              f"{k[0]} M={k[1]} {np.median(v):.4f}" for k, v in sorted(reps.items())
              if k[0] in ("neon", "neon2t", "neon_timed")), flush=True)
    return ok, h, reps


def hog_start():
    p = subprocess.Popen([os.path.join(HERE, "x4_chost", "hog")], stderr=subprocess.PIPE, text=True)
    time.sleep(0.5)
    return p


def hog_stop(p):
    p.terminate()
    _, err = p.communicate(timeout=10)
    return err.strip()


# ---------------------------------------------------------------------------
def main(argv=()):
    quick = "quick" in argv
    reverse = "reverse" in argv
    tag = ("r1" if reverse else "record") + ("_quick" if quick else "")
    reps = 2 if quick else REPS
    G = Gates()
    print(f"X4 start {time.strftime('%Y-%m-%d %H:%M:%S %Z')}  tag {tag}  reps {reps}  "
          f"warmup {WARMUP}  order {'REVERSED (R1)' if reverse else 'base'}", flush=True)

    # ---- D1: sources and the library ---------------------------------------
    files = ["accel.bit", "accel.hwh", "e4_data.npz", "e3d_mlp.py", "e5_timing.py", "x1a_lean.py",
             "x1b_kacc.py", "x4_layout.py", "x4_chost.py", "golden_model.py", "quantize.py",
             "data.py", "x4_chost/x4_host.c", "x4_chost/build.sh", "x4_chost/hog.c",
             "x4_chost/run_x4.sh", "e7_cpu/mlp_neon.c", "e7_cpu/mlp.h"]
    man = {}
    for ln in open(os.path.join(HERE, "x4_manifest.txt")):
        if ln.strip() and not ln.startswith("#"):
            h, f_ = ln.split()
            man[f_] = h
    d1 = []
    for f_ in files:
        h = md5_nocr(os.path.join(HERE, f_)) if not f_.endswith((".bit", ".hwh", ".npz")) \
            else md5(os.path.join(HERE, f_))
        print(f"md5 {h}  {f_}  (PC {man.get(f_, 'n/a')})")
        if f_ in man and man[f_] != h:
            d1.append(f_)
    lib_path = os.path.join(HERE, "x4_chost", "libx4.so")
    lib_md5 = md5(lib_path)
    blog = open(os.path.join(HERE, "x4_chost", "build_log.txt")).read()
    built = [ln.split("md5")[1].strip() for ln in blog.splitlines() if ln.startswith("== built libx4.so")]
    G.add("D1", not d1 and built == [lib_md5] and all(f_ in man for f_ in files if not f_.endswith(
        (".bit", ".hwh", ".npz"))), f"sources = PC manifest (CR stripped){'' if not d1 else ' EXCEPT ' + str(d1)}; "
          f"libx4.so loaded by path {lib_path} md5 {lib_md5}, build log {built}")

    # ---- D2: overlay -------------------------------------------------------
    d = dict(np.load(os.path.join(HERE, "e4_data.npz")))
    fab = Fabric(os.path.join(HERE, "accel.bit"))
    fab.check_tiles = False
    kf = KFabric(fab)
    fclk, info, mmax = Clocks.fclk0_mhz, fab.acc.read(INFO), int(kf.wr[MMAX_REG >> 2])
    env = environment()
    for ln in env:
        print("ENV " + ln)
    G.add("D2", md5(os.path.join(HERE, "accel.bit")) == BIT_MD5 and md5(os.path.join(HERE, "accel.hwh"))
          == HWH_MD5 and info == INFO_EXPECTED and mmax == 1024 and abs(fclk - 100.0) < 1e-3,
          f"bit/hwh md5 ok, INFO {info:#010x}, MMAX {mmax}, FCLK0 {fclk} MHz")
    with open(os.path.join(HERE, f"x4_env_{tag}.txt"), "w") as f:
        f.write("\n".join(env) + f"\nwrapper INFO {info:#010x} MMAX {mmax}\nlibx4.so md5 {lib_md5}\n")

    # ---- D3: data and golden -------------------------------------------------
    t0 = time.perf_counter()
    gold = golden_on_board(d)
    n_img = len(d["y_test"])
    gb_all = {t: [] for t in TENSORS}
    for s in range(0, n_img, 1000):
        out = gold(d["x_test"][s:s + 1000])
        for t in TENSORS:
            gb_all[t].append(out[t])
    gb_all = {t: np.concatenate(v) for t, v in gb_all.items()}
    gsha = sha16(gb_all["scores"])
    pc_all = {t: d[f"ref_test_{t}"] for t in TENSORS}
    G.add("D3", md5(os.path.join(HERE, "e4_data.npz")) == NPZ_MD5 and gsha == SHA_REF,
          f"e4_data.npz md5 ok; golden recomputed in-run ({time.perf_counter() - t0:.0f} s), "
          f"golden scores SHA {gsha}")
    if G.failed():
        return finish(G, tag, "provenance")

    # ---- library, buffers ----------------------------------------------------
    t0 = clk()
    x4 = X4(lib_path, kf, fab, d)
    lays = {}
    for share in (0, 1):
        for M in ALL_M:
            lays[(share, M)] = (LayerBufs(d["W1q"], M, share, alloc_uc),
                                LayerBufs(d["W2q"], M, share, alloc_uc))
    pin, pin_pa = alloc_uc((9, N), np.int8)
    pout, pout_pa = alloc_uc((N,), np.int32)
    pw = np.arange(64, dtype=np.int64).reshape(8, 8) % 23 - 11
    pa_ = np.array([5, -7, 3, 127, -127, 0, 1, -2], np.int64)
    pin[:8] = pw[::-1]
    pin[8] = pa_
    want = np.ascontiguousarray(pa_ @ pw, np.int32)
    x4.lib.x4_set_probe(pin.ctypes.data, pin_pa, pout.ctypes.data, pout_pa, want.ctypes.data)
    setup_x4_ms = (clk() - t0) / 1e6
    mlp_b = LeanMLP(kf, d)
    R = Runner(x4, lays, kf, mlp_b, d)
    print(f"SETUP x4: x4_init {x4.init_ms:.3f} ms (incl. E7 weight packing), allocate + weight "
          f"write of {len(lays) * 2} layers {setup_x4_ms:.1f} ms total", flush=True)

    # ---- P2 ----------------------------------------------------------------
    pas = []
    for (share, M), (L1, L2) in sorted(lays.items()):
        print(f"BUF {'share' if share else 'rep8 '} M={M:<5} L1 in {L1.in_pa:#010x} out {L1.out_pa:#010x}"
              f"  L2 in {L2.in_pa:#010x} out {L2.out_pa:#010x}"
              + (f"  w {L1.w_pa:#010x}/{L2.w_pa:#010x}" if share else ""))
        pas += [L1.out_pa, L2.out_pa]
    G.add("P2", len(set(pas)) == len(pas), f"{len(pas)} output buffers, {len(set(pas))} distinct addresses")

    # ---- build-log and PC gates ---------------------------------------------
    G.add("F2", "F2 PASS" in blog, "build log: no forward_neon/e7_* call, no vmull.s8/vmlal.s8 in X4 functions")
    G.add("O1", "O1 PASS" in blog, "build log: run_layer dsb st 1, dsb sy 1; none in the no-barrier build")
    pcl = open(os.path.join(HERE, "pc_check.txt")).read()
    pcm = open(os.path.join(HERE, "pc_mutation_check.txt")).read()
    G.add("V1", "V1 PASS" in pcl and "RESULT: PASS" in pcl, "PC log: fabric model = every RTL testbench vector; driver bit-exact on the PC")
    G.add("V2", "V2 PASS" in pcm and "RESULT: PASS" in pcm,
          [ln for ln in pcm.splitlines() if ln.startswith("V2 ")][-1] if "V2 " in pcm else "no V2 line")
    G.add("B1", pcl.count("B1 L") == 2 and "B1 L1" in pcl and pcl.count(": PASS  margin") == 2,
          "; ".join(ln for ln in pcl.splitlines() if ln.startswith("B1 L")))
    G.add("S4", CONFIGS[0] == (1, 100), "M = 1 uses 100 images per repeat")
    G.add("PR2", "e7_neon" in MODES and "e7_neon2t" in MODES and "x1b" in MODES,
          "E7 NEON 1 and 2 cores and the X1b Python driver are modes of the run of record")

    # ---- calibration and T1 ----------------------------------------------------
    res = np.zeros(7, np.int64)
    x4.lib.x4_calib(ctypes.byref(lays[(1, 1000)][0].struct()), res.ctypes.data)
    calib = dict(timer_ns=res[0], dma_sr_read_ns=res[1], wrapper_write_ns=res[2],
                 c2u_ps_per_B=res[3], u2c_ps_per_B=res[4], c2c_ps_per_B=res[5])
    print("CAL " + "  ".join(f"{k} {v}" for k, v in calib.items()), flush=True)
    xw = np.ascontiguousarray(d["x_test"][:1000], np.float32)
    R.run("x4_rep8", xw, 1000)                        # fills L1 rep8 M=1000 with real data
    L1 = lays[(0, 1000)][0]
    wall = np.zeros(20, np.int64)
    cyc = np.zeros(20, np.int32)
    rc = x4.lib.x4_time_job(ctypes.byref(L1.struct()), 0, 20, wall.ctypes.data, cyc.ctypes.data)
    ct_ns = int(cyc[0]) * 10.0
    mw = float(np.median(wall))
    allow = ct_ns + 2 * float(res[1]) + 2000.0
    gap = mw - ct_ns
    t1ok = rc == 0 and len(set(cyc.tolist())) == 1 and int(cyc[0]) == cyc_formula(98, 1000) \
        and mw >= ct_ns and mw <= allow and gap <= 0.10 * ct_ns
    G.add("T1", t1ok, f"L1 job KT=98 M=1000 x20: CYC_TOTAL {int(cyc[0])} (formula {cyc_formula(98, 1000)}) = "
          f"{ct_ns / 1e3:.3f} us; wall median {mw / 1e3:.3f} us (min {wall.min() / 1e3:.3f}, max "
          f"{wall.max() / 1e3:.3f}); job overhead outside the counter {gap:.0f} ns "
          f"({100 * gap / ct_ns:.2f} %); allowance {allow - ct_ns:.0f} ns")
    with open(os.path.join(HERE, f"x4_calib_{tag}.csv"), "w") as f:
        f.write("item,value\n" + "".join(f"{k},{v}\n" for k, v in calib.items()))
        f.write("".join(f"t1_wall_ns_{i},{w}\n" for i, w in enumerate(wall)))
        f.write(f"t1_cyc_total,{int(cyc[0])}\n")

    # ---- E1 pre-run half ---------------------------------------------------------
    e1_pre_ok, e1_md5, e1_pre = e7_standalone(f"{tag}_pre")
    G.add("E1pre", e1_pre_ok, f"standalone e7_mlp md5 {e1_md5} (record {E7_BIN_MD5}), all CHECK10K and REP "
          "lines bit-exact, 9801 correct")

    # ---- warm-up, P3, F1 ---------------------------------------------------------
    x100 = np.ascontiguousarray(d["x_test"][:100], np.float32)
    gb100 = {t: gb_all[t][:100] for t in TENSORS}
    pc100 = {t: pc_all[t][:100] for t in TENSORS}
    for m in ("x4_rep8", "x4_share"):
        r = R.run(m, x100, 100)
        fails, ok = compare(r["o"], gb100, pc100)
        print(f"warm-up {m} M=100: bit-exact {int(ok.sum())}/100 {fails or ''}", flush=True)
    for share in (0, 1):
        L1, L2 = lays[(share, 100)]
        scr, scr_pa = alloc_uc((L1.Ct, 100, N), np.int32)
        scr[...] = 0
        o = outs(100)
        tot, _, _, _ = R.x4_call(x4.lib, share, L1, L2, x100, 100, o, out_pa=scr_pa)
        fails, ok = compare(o, gb100, pc100)
        G.add(f"P3_{'share' if share else 'rep8'}", tot >= 0 and not ok.any() and bool((L1.outb == POUT).all()),
              f"S2MM -> scratch {scr_pa:#010x}: bit-exact {int(ok.sum())}/100 (want 0), "
              f"poison values read {poison_left(o)}, L1 DMA buffer still all poison {bool((L1.outb == POUT).all())}")
        scr.freebuffer()
    for share in (0, 1):
        for layer in (1, 2):
            L1, L2 = lays[(share, 100)]
            B = L1 if layer == 1 else L2
            W = d["W1q"] if layer == 1 else d["W2q"]
            act = gb100["xq"] if layer == 1 else gb100["a1q"]
            k = int((act != 0).sum(axis=0).argmax())
            base = 24 if layer == 1 else 0
            cols = range(base, base + 8)
            col = next(c for c in cols if c < W.shape[1])
            arr, ix = B.weight_byte(k, col)
            old = int(arr[ix])
            assert old == int(W[k, col]), "weight_byte does not point at W[k, col]"
            delta = 1 if old < 127 else -1
            arr[ix] = old + delta
            r = R.run(f"x4_{'share' if share else 'rep8'}", x100, 100)
            arr[ix] = old
            o = r["o"]
            acc = "acc1" if layer == 1 else "acc2"
            diff = o[acc].astype(np.int64) - gb100[acc].astype(np.int64)
            want_diff = np.zeros_like(diff)
            want_diff[:, col] = delta * act[:, k].astype(np.int64)
            n_exp = int((act[:, k] != 0).sum())
            changed = np.nonzero((diff != 0).any(axis=1))[0]
            up = ("xq",) if layer == 1 else ("xq", "acc1", "a1q")
            ups_ok = all(np.array_equal(o[t].astype(np.int64), gb100[t].astype(np.int64)) for t in up)
            ok_inj = n_exp >= 1 and np.array_equal(diff, want_diff) and ups_ok and len(changed) == n_exp
            r2 = R.run(f"x4_{'share' if share else 'rep8'}", x100, 100)
            fails2, ok2 = compare(r2["o"], gb100, pc100)
            G.add(f"F1_{'share' if share else 'rep8'}_L{layer}", ok_inj and ok2.all() and not fails2,
                  f"W{layer}[k={k}, col={col}] {old} -> {old + delta} in the DMA buffer only: {len(changed)} images "
                  f"changed (expected {n_exp}, those with input[k] != 0), {acc} differs only in column {col} by "
                  f"exactly {delta:+d} x input[k]: {np.array_equal(diff, want_diff)}; upstream tensors equal: {ups_ok}; "
                  f"after restore {int(ok2.sum())}/100 bit-exact")

    # ---- G1 ----------------------------------------------------------------------
    rng = np.random.default_rng(20261222)
    sx = float(d["s_x"])
    xs = rng.uniform(-1.5, 1.5, (1000, 784)) * 127 * sx
    half = (rng.integers(-127, 127, (64, 784)) + 0.5) * sx
    xs = np.concatenate([xs, half]).astype(np.float32)
    xs = np.ascontiguousarray(np.concatenate([xs, xs[:36]]))
    gs = gold(xs)
    hx = np.rint(xs[1000:1064].astype(np.float32) / np.float32(sx))
    print(f"G1 golden on half-way inputs: x/s_x - floor = 0.5 for "
          f"{int((np.abs((xs[1000:1064] / np.float32(sx)) % 1 - 0.5) < 1e-6).sum())} of {64 * 784} pixels; "
          f"golden xq == np.rint(clip): {bool(np.array_equal(gs['xq'][1000:1064], np.clip(hx, -127, 127).astype(np.int8)))}")
    for m in ("x4_rep8", "x4_share"):
        r = R.run(m, xs, 100)
        fails, ok = compare(r["o"], gs, gs)
        xq = r["o"]["xq"]
        G.add(f"G1_{m[3:]}", not fails and ok.all() and (xq == -127).any() and (xq == 127).any()
              and (xq < 0).sum(axis=1).mean() >= 1 and poison_left(r["o"]) == 0,
              f"{len(xs)} synthetic inputs at M=100: bit-exact {int(ok.sum())}/{len(xs)} vs the board golden; "
              f"xq min {int(xq.min())} max {int(xq.max())}, negative xq per image {(xq < 0).sum(axis=1).mean():.0f}")

    # ---- G2 ----------------------------------------------------------------------
    for M, n in ((7, 14), (333, 666), (1024, 2048)):
        x = np.ascontiguousarray(d["x_test"][:n], np.float32)
        gbn = {t: gb_all[t][:n] for t in TENSORS}
        pcn = {t: pc_all[t][:n] for t in TENSORS}
        for m in ("x4_rep8", "x4_share"):
            r = R.run(m, x, M)
            fails, ok = compare(r["o"], gbn, pcn)
            G.add(f"G2_{m[3:]}_M{M}", not fails and ok.all() and poison_left(r["o"]) == 0 and r["dma_left"] == 0,
                  f"{n} images: bit-exact {int(ok.sum())}/{n}")
    wr, dr = kf.wr, kf.dr
    snap = lambda: (int(wr[CYC_TOTAL >> 2]), int(wr[MREG >> 2]), int(wr[KT_REG >> 2]),  # noqa: E731
                    int(dr[D_MM2S_SA >> 2]), int(dr[D_S2MM_DA >> 2]))
    s0 = snap()
    L1, L2 = lays[(0, 1024)]
    s1, s2 = L1.struct(), L2.struct()
    s1.M = s2.M = 1025
    o = outs(1025)
    x = np.zeros((1025, 784), np.float32)
    stg = np.zeros(9, np.int64)
    rc = x4.lib.x4_run(0, ctypes.byref(s1), ctypes.byref(s2), x.ctypes.data, 1025, 1025,
                       *[o[t].ctypes.data for t in TENSORS], stg.ctypes.data)
    G.add("G2_M1025", rc == -5 and snap() == s0, f"rc {rc} ({x4.err()}); CYC_TOTAL, M, KT, MM2S_SA, "
          f"S2MM_DA before {s0} after {snap()}")

    # ---- O3 (gate) and O2 (record), with the memory hog on core 1 ----------------------
    x10 = np.ascontiguousarray(d["x_test"], np.float32)
    if not quick:
        hog = hog_start()
        for m in ("x4_rep8", "x4_share"):
            r = R.run(m, x10, 1)
            fails, ok = compare(r["o"], gb_all, pc_all)
            G.add(f"O3_{m[3:]}", not fails and ok.all() and poison_left(r["o"]) == 0,
                  f"10,000 images at M=1 with the hog on core 1: bit-exact {int(ok.sum())}/10000")
        print("O3 hog: " + hog_stop(hog), flush=True)
        xnb = X4(os.path.join(HERE, "x4_chost", "libx4_nobar.so"), kf, fab, d)
        xnb.lib.x4_set_probe(pin.ctypes.data, pin_pa, pout.ctypes.data, pout_pa, want.ctypes.data)
        hog = hog_start()
        for share in (0, 1):
            L1, L2 = lays[(share, 1)]
            o = outs(n_img)
            tot, _, _, _ = R.x4_call(xnb.lib, share, L1, L2, x10, 1, o)
            fails, ok = compare(o, gb_all, pc_all)
            G.add(f"O2_{'share' if share else 'rep8'}", tot >= 0 and not fails and ok.all(),
                  f"NO-BARRIER build, 10,000 images at M=1 with the hog: bit-exact {int(ok.sum())}/10000 "
                  "(record only: a PASS means bit-exactness does not test the barriers)", kind="RECORD")
        print("O2 hog: " + hog_stop(hog), flush=True)
        del xnb

    if G.failed():
        return finish(G, tag, "pre-run gates")

    # ---- the timing run of record ---------------------------------------------------
    rep_hdr = ("M,mode,rep,warmup,pos,k_modes,images,batches,c_total_ns,py_wall_ns,ms_per_image,"
               "bit_exact,poison_left,dma_poison_left,polls,f3_cyc,f3_adv,f3_inw,f3_outw,f3_m,f3_kt,f3_ok,"
               "jobs,counted_ok,cyc_sum,inw_sum,outw_sum,probe_runs,probe_bad,"
               + ",".join(f"st_{s}_ns" for s in STAGES) + "," + ",".join(f"e7st_{s}_ns" for s in E7_STAGES))
    rows, bad, last_jobs = [], [], {}
    for M, n in CONFIGS:
        if quick and M == 1000:
            n = 1000
        modes = [m for m in MODES if not (m == "e7_neon2t" and M < 100)]
        if reverse:
            modes = modes[::-1]
        k = len(modes)
        for r in range(WARMUP + reps):
            idx = np.arange(r * n, (r + 1) * n) % n_img
            x = np.ascontiguousarray(d["x_test"][idx], np.float32)
            gb = {t: gb_all[t][idx] for t in TENSORS}
            pc = {t: pc_all[t][idx] for t in TENSORS}
            order = modes[r % k:] + modes[:r % k]       # S1: repeat r starts at mode r mod k
            print(f"  M={M} rep {r} order: {' '.join(order)}", flush=True)
            for pos, mode in enumerate(order):
                try:
                    res_ = R.run(mode, x, M)
                except RuntimeError as e:
                    print(f"STOP M={M} {mode} rep {r}: {e}")
                    return finish(G, tag, "timing run", stopped=str(e))
                o = res_["o"]
                fails, ok = compare(o, gb, pc)
                nb = n // M
                pl = poison_left(o) if mode != "x1b" else 0
                good = not fails and bool(ok.all()) and pl == 0 and res_["dma_left"] == 0
                f3 = [""] * 7
                if mode in ("x4_rep8", "x4_share"):
                    cy, adv, iw, ow = (int(wr[a >> 2]) for a in (CYC_TOTAL, CYC_ADV, IN_WAIT, OUT_WAIT))
                    mm, kk = int(wr[MREG >> 2]), int(wr[KT_REG >> 2])
                    if mode == "x4_rep8":
                        f3ok = cy == cyc_formula(8, M)
                    else:
                        f3ok = adv == 8 * (M + 14) and cy == 8 * 8 + adv + iw + ow + 3 * M + 8 and mm == M and kk == 8
                    f3ok = f3ok and res_["polls"] >= 10 * nb
                    f3 = [cy, adv, iw, ow, mm, kk, int(f3ok)]
                cnt = [""] * 7
                if res_["jobs"] is not None:
                    J = res_["jobs"]
                    share = int("share" in mode)
                    cok, cdet = counted_checks(J, share, M, nb)
                    pr = res_["probe"]
                    if share:
                        cok = cok and pr == (nb, 0)
                    good &= cok
                    if not cok:
                        print(f"  COUNTED FAIL {mode} M={M} rep {r}: {cdet} probe {pr}")
                    cnt = [len(J), int(cok), int(J[:, J_CYC].astype(np.int64).sum()),
                           int(J[:, J_INW].astype(np.int64).sum()), int(J[:, J_OUTW].astype(np.int64).sum()),
                           pr[0], pr[1]]
                    if r >= WARMUP:
                        last_jobs[(mode, M)] = J
                st = list(res_["stg"]) if (res_["stg"] is not None and len(res_["stg"]) == 9) else [""] * 9
                e7 = list(res_["stg"]) if (res_["stg"] is not None and len(res_["stg"]) == 5) else [""] * 5
                row = [M, mode, r, int(r < WARMUP), pos, k, n, nb, res_["c_ns"], res_["py_ns"],
                       res_["c_ns"] / 1e6 / n, int(ok.sum()), pl, res_["dma_left"], res_["polls"]] + f3 + cnt + st + e7
                rows.append(row)
                if not good:
                    bad.append(f"M={M} {mode} rep {r}: {fails} poison {pl} dma {res_['dma_left']}")
                    print("  CHECK FAIL " + bad[-1], flush=True)
            line = "  ".join(f"{rw[1]} {rw[10]:.4f}" for rw in rows[-k:])
            print(f"  M={M} rep {r}{' (warm-up)' if r < WARMUP else ''}: {line}", flush=True)
    with open(os.path.join(HERE, f"x4_reps_{tag}.csv"), "w") as f:
        f.write(rep_hdr + "\n")
        for row in rows:
            f.write(",".join(f"{v:.6f}" if isinstance(v, float) else str(v) for v in row) + "\n")
    for (mode, M), J in last_jobs.items():
        with open(os.path.join(HERE, f"x4_jobs_{tag}_{mode}_M{M}.csv"), "w") as f:
            f.write("layer,M,kt,status,cyc_total,cyc_adv,in_wait,out_wait,s2mm_len,mm2s_sr,s2mm_sr,"
                    "xfers,polls,mm2s_busy,addr_bad,predicted_no_wait\n")
            for j in J:
                f.write(",".join(str(int(v)) for v in j) + f",{cyc_formula(int(j[J_KT]), int(j[J_M]))}\n")

    # ---- all 10,000 images ----------------------------------------------------------
    rows10 = []
    if not quick:
        for share in (0, 1):
            for M in (1, 100, 1000):
                for counted in (0, 1):
                    mode = f"x4_{'share' if share else 'rep8'}{'_counted' if counted else ''}"
                    try:
                        r = R.run(mode, x10, M)
                    except RuntimeError as e:
                        return finish(G, tag, "10k runs", stopped=str(e))
                    fails, ok = compare(r["o"], gb_all, pc_all)
                    correct = int((r["o"]["pred"] == d["y_test"]).sum())
                    sha = sha16(r["o"]["scores"])
                    nb = n_img // M
                    cdet, cok = "", True
                    if counted:
                        cok, cdet = counted_checks(r["jobs"], share, M, nb)
                        if share:
                            cok = cok and r["probe"] == (nb, 0)
                            cdet += f" probe {r['probe'][0]}/{nb} bad {r['probe'][1]}"
                    good = (not fails and ok.all() and correct == EXPECTED_CORRECT and sha == SHA_REF
                            and poison_left(r["o"]) == 0 and cok)
                    if not good:
                        bad.append(f"10k {mode} M={M}: {fails} correct {correct} sha {sha} {cdet}")
                    J = r["jobs"]
                    row = (f"{mode},{M},{n_img},{int(ok.sum())},{correct},{100 * correct / n_img:.2f},{sha},"
                           f"{len(J) if J is not None else ''},"
                           f"{int((J[:, J_INW] + J[:, J_OUTW] == 0).sum()) if J is not None else ''},"
                           f"{cdet.replace(',', ';')},{r['c_ns'] / 1e9:.3f},{'PASS' if good else 'FAIL'}")
                    rows10.append(row)
                    print("CSV10 " + row, flush=True)
        with open(os.path.join(HERE, f"x4_10k_runs_{tag}.csv"), "w") as f:
            f.write("mode,M,images,bit_exact,correct,accuracy_pct,scores_sha256_16,jobs_counted,"
                    "jobs_no_wait,counted_checks,c_total_s,result\n" + "\n".join(rows10) + "\n")

    # ---- E1 post-run half --------------------------------------------------------------
    e1_post_ok, _, e1_post = e7_standalone(f"{tag}_post")
    G.add("E1post", e1_post_ok, "standalone e7_mlp after the run: bit-exact", kind="AFTER")
    with open(os.path.join(HERE, f"x4_e7_standalone_{tag}.csv"), "w") as f:
        f.write("half,mode,M,rep,ms_per_image\n")
        for half, reps_ in (("pre", e1_pre), ("post", e1_post)):
            for (mode, M), v in sorted(reps_.items()):
                for i, ms in enumerate(v):
                    f.write(f"{half},{mode},{M},{i},{ms:.6f}\n")
    kf.set_kt(1)
    return finish(G, tag, None, bad=bad, quick=quick)


def finish(G, tag, phase, stopped=None, bad=(), quick=False):
    with open(os.path.join(HERE, f"x4_gates_{tag}.csv"), "w") as f:
        f.write("check,kind,result,detail\n")
        for r in G.rows:
            f.write(f"{r[0]},{r[1]},{r[2]},\"{r[3]}\"\n")
    print("GATES: " + " ".join(f"{r[0]}={r[2]}" for r in G.rows))
    if phase:
        print(f"STOPPED in {phase}: {stopped or [r[0] for r in G.failed()]}  (no reset/reboot)")
        print("RESULT: FAIL")
        return 3
    print(f"correctness failures: {len(bad)}")
    for b in bad:
        print("  " + b)
    print(f"end {time.strftime('%Y-%m-%d %H:%M:%S %Z')}")
    ok = not bad and not G.failed()
    print(f"RESULT: {'PASS' if ok else 'FAIL'}{' (quick)' if quick else ''}")
    return 0 if ok else 1


def in_notebook():
    """True under Jupyter's %run (get_ipython is a builtin there), False for python3.
    (Not `"ipykernel" in sys.modules`: on this image that is true in a plain python3
    run too, so the script never set its exit status; seen in a dev run.)"""
    try:
        get_ipython  # noqa: F821
        return True
    except NameError:
        return False


if __name__ == "__main__":
    rc = main(sys.argv[1:])
    if not in_notebook():
        sys.exit(rc)
