"""N4, board side: polling and overlapped C host against dense and zero-skipping NEON C,
all with one shared object for quantize / requantize / rescale. Implements
results/n4/prediction_2026-12-25.txt, sections 2 and 3; read that first.

    python3 n4_run.py gates                              G1, G2, G4, G6, G7 (no times printed)
    python3 n4_run.py session <tag> <deadline>           one session
    python3 n4_run.py session <tag> <deadline> smoke     2 rounds with DENSE NEON in the place
        of A, P and O: tests this script and the analyzer without seeing an array time

Root, PYNQ venv; normally started by n4_overlap/run_n4.sh.
Modes: P, O, D, S from libn4.so; A = X4's host and D0 = E7's dense NEON from the record's
libx4.so; S0 = N2's frozen lib_n2.so. Writes n4_calls_<tag>.csv, one row per call.
"""
import csv
import ctypes
import os
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import n2_common as c  # noqa: E402
from n2_run import LIBX4_MD5, Stop, busy, golden_checked, load_refs  # noqa: E402
from n4_common import N4, STAGES, bad_jobs, make_sets, same  # noqa: E402

LIBN2_MD5 = "0ca4453fe679ed10569af2bc5623b999"
ROUNDS, NIMG = 8, 10000
EVEN, ODD = ["A", "P", "O", "S", "D", "S0", "D0"], ["S", "O", "P", "A", "D0", "D", "S0"]
COLS = ["session", "round", "warmup", "core", "M", "pos", "mode", "n", "ns", "ms_per_image", "py_ns",
        "bit_exact", "poison", "correct", "cpu_before", "cpu_after", "other_busy_jiffies", "lat_first_ns",
        "lat_median_ns", "lat_max_ns", "t_s"] + ["st_" + s for s in STAGES]
path = lambda *p: os.path.join(HERE, *p)  # noqa: E731


class Board:
    """G4, the overlay, the libraries, buffers and golden tensors."""

    def __init__(self):
        from pynq.ps import Clocks
        from e3d_mlp import INFO, INFO_EXPECTED, Fabric
        from e5_timing import environment
        from x1a_lean import md5
        from x1b_kacc import MMAX_REG, KFabric
        from x4_chost import BIT_MD5, HWH_MD5, NPZ_MD5, X4, alloc_uc, md5_nocr
        self.X4, self.alloc = X4, alloc_uc
        bad = []
        for ln in open(path("n4_manifest.txt")):
            if ln.strip() and not ln.startswith("#"):
                h, p = ln.split()
                if md5_nocr(path(p)) != h:
                    bad.append(p)
        ok = (not bad and md5(path("libx4.so")) == LIBX4_MD5 and md5(path("n2_skip", "lib_n2.so")) == LIBN2_MD5
              and md5(path("accel.bit")) == BIT_MD5 and md5(path("accel.hwh")) == HWH_MD5
              and md5(path("e4_data.npz")) == NPZ_MD5)
        print(f"G4 sources bad: {bad}; libx4.so {md5(path('libx4.so'))}; lib_n2.so "
              f"{md5(path('n2_skip', 'lib_n2.so'))}; libn4.so {md5(path('n4_overlap', 'libn4.so'))}", flush=True)
        self.d = d = dict(np.load(path("e4_data.npz")))
        self.fab = fab = Fabric(path("accel.bit"))
        fab.check_tiles = False
        self.kf = kf = KFabric(fab)
        fclk, info, mmax = Clocks.fclk0_mhz, fab.acc.read(INFO), int(kf.wr[MMAX_REG >> 2])
        ok &= info == INFO_EXPECTED and mmax == 1024 and abs(fclk - 100.0) < 1e-3
        print(f"G4 overlay INFO {info:#010x} MMAX {mmax} FCLK0 {fclk}", flush=True)
        for ln in environment():
            print("ENV " + ln)
        if not ok:
            raise Stop("G4 FAIL")
        self.refs, self.gold = load_refs(), c.golden_fn(d)
        self.x = np.ascontiguousarray(d["x_test"], np.float32)
        self.g = golden_checked(self.gold, self.x, "test10000", self.refs)
        if not all(np.array_equal(self.g[t], d["ref_test_" + t]) for t in c.TENSORS):
            raise Stop("G4 FAIL golden(board) != golden(PC tensors)")
        print("G4 golden(board) = golden(PC), all 10,000 images", flush=True)
        self.n4 = self.load("libn4.so")

    def load(self, name):
        return N4(self.X4(path("n4_overlap", name), self.kf, self.fab, self.d).lib, self.d)


def gates():
    b = Board()
    print("library", b.n4.info)
    d, allok = b.d, True

    def say(ok, text):
        nonlocal allok
        allok &= ok
        print(f"{text}  {'PASS' if ok else 'FAIL'}", flush=True)

    sets = {M: make_sets(d, M, b.alloc) for M in (1, 7, 33, 100, 200, 1000)}
    for M in (1, 100, 1000):
        for p in "PODS":
            r = b.n4.run(p, sets[M], b.x, M)
            ok, left = same(r, b.g)
            corr = int((r["o"]["pred"] == d["y_test"]).sum())
            say(ok == NIMG and left == 0 and corr == 9801,
                f"G1 {p} M={M:<5d} bit-exact {ok}/{NIMG}  poison {left}  correct {corr}")
    xe = c.to_float(c.edge_ints()[0], float(d["s_x"]))
    ge = golden_checked(b.gold, xe, "edge200", b.refs)
    for M, n in ((1, 200), (7, 196), (33, 165), (33, 198), (100, 100), (100, 200), (200, 200)):
        for p in "PODS":
            ok, left = same(b.n4.run(p, sets[M], xe[:n], M), {t: ge[t][:n] for t in c.TENSORS})
            say(ok == n and left == 0, f"G2 {p} M={M:<4d} batches {n // M:<3d} edge images bit-exact {ok}/{n}")
    for M in (1, 100, 1000):
        r = b.n4.run("O", sets[M], b.x, M, counted=1)
        J = b.n4.jobs()
        f, (ok, left) = bad_jobs(J, M, NIMG // M), same(r, b.g)
        say(not f and ok == NIMG and left == 0,
            f"G6 O M={M:<5d} {len(J)} jobs, failed checks {f}, bit-exact {ok}/{NIMG}; "
            f"IN_WAIT jobs {int((J[:, 6] > 0).sum())}, OUT_WAIT jobs {int((J[:, 7] > 0).sum())} (recorded)")

    def wrong(lib, s, M):
        ok, left = same(lib.run("O", s, b.x[:3000], M), {t: b.g[t][:3000] for t in c.TENSORS})
        return 3000 - ok, left

    for m in (1, 2, 3, 4, 5, 7):
        L = b.load(f"n4_mut{m}.so")
        w = {M: wrong(L, sets[M], M) for M in (1, 100, 1000)}
        good = sum(v[0] for v in w.values()) > 0 and (m != 2 or w[1][0] > 0)
        say(good, f"G7 m{m} ({L.info}): wrong images of 3000 at M=1, 100, 1000: "
                  f"{[v[0] for v in w.values()]}  {'CAUGHT' if good else 'NOT CAUGHT'}")
    from pynq import allocate

    def cached(shape, dtype):                      # inputs cacheable, outputs as always
        if dtype is not np.int8:
            return b.alloc(shape, dtype)
        a = allocate(shape=shape, dtype=dtype, cacheable=True)
        return a, a.physical_address

    keep, w = [], {}
    for M in (1, 100, 1000):
        s = make_sets(d, M, cached)
        for pair in s:
            for B in pair:
                B.inb.flush()                      # weights are written properly; activations are not
        w[M] = wrong(b.n4, s, M)[0]
        for pair in s:                             # leave nothing dirty behind
            for B in pair:
                B.inb.flush()
        keep.append(s)
    say(sum(w.values()) > 0, f"G7 m6 (cacheable inputs, never flushed): wrong images of 3000 at M=1, 100, 1000: "
                             f"{list(w.values())}")
    L = b.load("n4_nobar.so")
    print(f"recorded only, no barriers: wrong images of 3000 at M=1, 100, 1000: "
          f"{[wrong(L, sets[M], M)[0] for M in (1, 100, 1000)]}")
    say(all(same(b.n4.run('O', sets[M], b.x, M), b.g) == (NIMG, 0) for M in (100, 1000)),
        "G1 O again after the controls")
    print("RESULT: " + ("PASS" if allok else "FAIL"))
    return 0 if allok else 3


class Session:
    def __init__(self, tag, deadline, smoke):
        self.libc = ctypes.CDLL("libc.so.6")
        self.tag, self.deadline, self.smoke, self.calls = tag, deadline, smoke, 0
        self.f = open(path(f"n4_calls_{tag}.csv"), "w", newline="")
        self.w = csv.DictWriter(self.f, COLS, restval="", lineterminator="\n")
        self.w.writeheader()

    def setup(self):
        from x4_chost import Runner
        self.b = b = Board()
        self.sets = {M: make_sets(b.d, M, b.alloc) for M in (1, 100, 1000)}
        self.R = Runner(b.X4(path("libx4.so"), b.kf, b.fab, b.d), {(0, M): s[0] for M, s in self.sets.items()},
                        b.kf, None, b.d)
        self.S0 = c.SkipLib(path("n2_skip", "lib_n2.so"), b.d)

    def call(self, ctx, mode, M, pos, timed=0):
        b, core = self.b, ctx["core"]
        run = {"A": "D0", "P": "D", "O": "D"}.get(mode, mode) if self.smoke else mode
        b0, c0 = busy(1 - core), self.libc.sched_getcpu()
        extra = {}
        if run in ("P", "O", "D", "S"):
            r = b.n4.run(run, self.sets[M], b.x, M, timed=timed)
            o, ns, dma = r["o"], r["ns"], r["dma_left"]
            lat = r["lat"][:, 1] - r["lat"][:, 0]
            extra = dict(py_ns=r["py_ns"], lat_first_ns=int(lat[0]), lat_median_ns=int(np.median(lat)),
                         lat_max_ns=int(lat.max()))
            if timed:
                extra.update({"st_" + s: int(v) for s, v in zip(STAGES, r["stg"])})
        elif run == "S0":
            (o, ns, _), dma = self.S0.run(b.x, M), 0
        else:
            r = self.R.run("x4_rep8" if run == "A" else "e7_neon", b.x, M)
            o, ns, dma = r["o"], r["c_ns"], int(r.get("dma_left", 0))
            extra = dict(py_ns=r["py_ns"])
        c1, b1 = self.libc.sched_getcpu(), busy(1 - core)
        ok, left = c.check(o, b.g)
        corr = int((o["pred"] == b.d["y_test"]).sum())
        self.w.writerow(dict(ctx, M=M, pos=pos, mode=mode + ("_timed" if timed else ""), n=NIMG, ns=int(ns),
                             ms_per_image=f"{ns / 1e6 / NIMG:.7f}", bit_exact=ok, poison=left + dma, correct=corr,
                             cpu_before=c0, cpu_after=c1, other_busy_jiffies=b1 - b0,
                             t_s=f"{time.monotonic():.3f}", **extra))
        self.calls += 1
        if ok != NIMG or left or dma or corr != 9801:
            self.f.flush()
            raise Stop(f"G3 FAIL {mode} M={M}: {ok}/{NIMG} poison {left} dma {dma} correct {corr}")
        if c0 != core or c1 != core:
            raise Stop(f"pinning lost: core {core}, ran on {c0}/{c1}")

    def run(self):
        for rnd in range(2 if self.smoke else ROUNDS + 1):
            t0 = time.time()
            for core in ((0, 1) if (rnd // 2) % 2 == 0 else (1, 0)):
                os.sched_setaffinity(0, {core})
                ctx = dict(session=self.tag, round=rnd, warmup=int(rnd == 0), core=core)
                half = ODD if rnd % 2 else EVEN
                for M in (100, 1000):
                    for pos, m in enumerate(half + half[::-1]):
                        self.call(ctx, m, M, pos)
                for pos, m in enumerate(EVEN[::-1] if rnd % 2 else EVEN):
                    self.call(ctx, m, 1, pos)
                for m in "PODS":
                    self.call(ctx, m, 1000, 0, timed=1)
            self.f.flush()
            print(f"{self.tag} round {rnd}{' (warm-up)' if rnd == 0 else ''} {time.time() - t0:.0f} s "
                  f"calls {self.calls} all bit-exact", flush=True)
            if time.time() > self.deadline:
                raise RuntimeError("hard limit reached")


def session(tag, deadline, smoke):
    print(f"N4 session {tag} start {time.strftime('%Y-%m-%d %H:%M:%S %Z')} pid {os.getpid()}"
          f"{'  SMOKE: dense NEON in the place of the array' if smoke else ''}", flush=True)
    s = Session(tag, deadline, smoke)
    rc = 0
    try:
        s.setup()
        s.run()
    except Stop as e:
        print(f"STOPPED: {e}")
        rc = 3
    except Exception as e:  # noqa: BLE001  a crash is not a correctness failure
        import traceback
        traceback.print_exc()
        print(f"CRASH: {e!r}")
        rc = 4
    s.f.close()
    print(subprocess.run(["ps", "-eo", "pcpu,psr,comm", "--sort=-pcpu"], capture_output=True,
                         text=True).stdout.split("\n", 6)[:6])
    print(f"calls {s.calls}  end {time.strftime('%Y-%m-%d %H:%M:%S %Z')}")
    print("RESULT: " + ("PASS" if rc == 0 else "FAIL"), flush=True)
    return rc


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "gates":
        try:
            sys.exit(gates())
        except Stop as e:
            print(f"STOPPED: {e}\nRESULT: FAIL")
            sys.exit(3)
    sys.exit(session(a[1], float(a[2]), "smoke" in a))
