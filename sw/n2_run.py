"""N2, board side: C host + array (X4) against dense and zero-skipping NEON C.
Implements results/n2/prediction_2026-12-25.txt, sections 2 and 3; read that first.

    python3 n2_run.py gates                       C1, C2, C5 (NEON only, no array)
    python3 n2_run.py session <tag> <deadline>    one session (root, PYNQ venv)
    python3 n2_run.py session <tag> <deadline> smoke
        2 rounds with the DENSE NEON kernel in place of the array ("A"): tests this
        script and python/n2_analyze.py without seeing an array time

Normally started by n2_skip/run_n2.sh. Modes: A = x4_rep8, D = e7_neon, D2 = e7_neon2t (all
from the unchanged libx4.so), S = skipping NEON, S2 = the same on two cores.
Writes n2_calls_<tag>.csv, one row per call.
"""
import csv
import os
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import n2_common as c  # noqa: E402

LIBX4_MD5 = "eddd32fd24a1b5daf4fc7efd78a78448"
ROUNDS = 8
N = 1000
X4_ST = ("quantize", "l1_fill", "l1_jobs", "l1_read", "l1_post", "l2_fill", "l2_jobs",
         "l2_read", "l2_post")
E7_ST = ("quantize", "l1", "l1_post", "l2", "l2_post")
ST_COLS = ("quantize", "list", "l1_fill", "l1_jobs", "l1_read", "l1", "l1_post", "l2_fill", "l2_jobs",
           "l2_read", "l2", "l2_post")
COLS = ["session", "round", "warmup", "kind", "core", "density", "M", "pos", "mode", "n", "ns",
        "ms_per_image", "bit_exact", "poison", "dma_poison", "cpu_before", "cpu_after",
        "other_busy_jiffies", "t_s"] + ["st_" + s for s in ST_COLS]


class Stop(Exception):
    pass


def load_refs():
    return {r["set"]: r for r in csv.DictReader(open(os.path.join(HERE, "n2_refs.csv")))}


def golden_checked(gold, x, name, refs):
    g = gold(x)
    bad = [t for t in c.TENSORS if c.sha(g[t]) != refs[name]["sha256_" + t]]
    if bad:
        raise Stop(f"C4 FAIL golden(board) != golden(PC) on {name}: {bad}")
    return g


def gates():
    d = dict(np.load(os.path.join(HERE, "e4_data.npz")))
    refs, gold = load_refs(), c.golden_fn(d)
    x = np.ascontiguousarray(d["x_test"], np.float32)
    g = golden_checked(gold, x, "test10000", refs)
    v, _ = c.edge_ints()
    xe = c.to_float(v, float(d["s_x"]))
    ge = golden_checked(gold, xe, "edge200", refs)
    print("golden(board) = golden(PC): test10000, edge200", flush=True)
    L = c.SkipLib(os.path.join(HERE, "n2_skip", "lib_n2.so"), d)
    print("library", L.info)
    allok = True
    for M, th in ((1, 1), (100, 1), (1000, 1), (100, 2), (1000, 2)):
        ok, left, ns = 0, 0, 0
        for s in range(0, 10000, 1000):
            o, t, _ = L.run(x[s:s + 1000], M, th)
            a, b = c.check(o, {k: g[k][s:s + 1000] for k in c.TENSORS})
            ok, left, ns = ok + a, left + b, ns + t
            if s == 0:
                pred = []
            pred.append(o["pred"])
        corr = int((np.concatenate(pred) == d["y_test"]).sum())
        good = ok == 10000 and left == 0 and corr == 9801
        allok &= good
        print(f"C1 M={M:<5d} threads={th}  bit-exact {ok}/10000  poison {left}  correct {corr}  "
              f"{ns / 1e10:.5f} ms/image  {'PASS' if good else 'FAIL'}", flush=True)
    for M, th, n, ok, left in c.edge_gate(L, xe, ge):
        good = ok == n and left == 0
        allok &= good
        print(f"C2 M={M:<4d} threads={th}  edge images bit-exact {ok}/{n}  {'PASS' if good else 'FAIL'}")
    for m in (1, 2, 3, 4):
        B = c.SkipLib(os.path.join(HERE, "n2_skip", f"lib_mut{m}.so"), d)
        miss_e = sum(n - ok for _, _, n, ok, _ in c.edge_gate(B, xe, ge))
        o, _, _ = B.run(x[:1000], 100)
        miss_t = 1000 - c.check(o, {k: g[k][:1000] for k in c.TENSORS})[0]
        good = miss_e + miss_t > 0
        allok &= good
        print(f"C5 mutant {m} ({B.info}): wrong on {miss_e} edge results, {miss_t}/1000 test images  "
              f"{'CAUGHT' if good else 'NOT CAUGHT: FAIL'}")
    print("RESULT: " + ("PASS" if allok else "FAIL"))
    return 0 if allok else 3


def busy(cpu):
    with open("/proc/stat") as f:
        for ln in f:
            if ln.startswith(f"cpu{cpu} "):
                v = [int(k) for k in ln.split()[1:8]]
                return sum(v) - v[3] - v[4]
    return 0


class Session:
    def __init__(self, tag, deadline, smoke):
        import ctypes
        self.libc = ctypes.CDLL("libc.so.6")
        self.tag, self.deadline, self.smoke = tag, deadline, smoke
        self.f = open(os.path.join(HERE, f"n2_calls_{tag}.csv"), "w", newline="")
        self.w = csv.DictWriter(self.f, COLS, restval="", lineterminator="\n")
        self.w.writeheader()
        self.calls = 0

    def setup(self):
        from pynq.ps import Clocks
        from e3d_mlp import INFO, INFO_EXPECTED, Fabric
        from e5_timing import environment
        from x1a_lean import md5
        from x1b_kacc import MMAX_REG, KFabric
        from x4_chost import BIT_MD5, HWH_MD5, NPZ_MD5, X4, Runner, alloc_uc, md5_nocr
        from x4_layout import LayerBufs
        bad = []
        for ln in open(os.path.join(HERE, "n2_manifest.txt")):
            if ln.strip() and not ln.startswith("#"):
                h, p = ln.split()
                if md5_nocr(os.path.join(HERE, p)) != h:
                    bad.append(p)
        lib = os.path.join(HERE, "libx4.so")
        ok = (not bad and md5(lib) == LIBX4_MD5 and md5(os.path.join(HERE, "accel.bit")) == BIT_MD5
              and md5(os.path.join(HERE, "accel.hwh")) == HWH_MD5
              and md5(os.path.join(HERE, "e4_data.npz")) == NPZ_MD5)
        print(f"C4 sources bad: {bad}; libx4.so {md5(lib)}; lib_n2.so "
              f"{md5(os.path.join(HERE, 'n2_skip', 'lib_n2.so'))}", flush=True)
        self.d = d = dict(np.load(os.path.join(HERE, "e4_data.npz")))
        fab = Fabric(os.path.join(HERE, "accel.bit"))
        fab.check_tiles = False
        kf = KFabric(fab)
        fclk, info, mmax = Clocks.fclk0_mhz, fab.acc.read(INFO), int(kf.wr[MMAX_REG >> 2])
        ok &= info == INFO_EXPECTED and mmax == 1024 and abs(fclk - 100.0) < 1e-3
        print(f"C4 overlay INFO {info:#010x} MMAX {mmax} FCLK0 {fclk}", flush=True)
        for ln in environment():
            print("ENV " + ln)
        if not ok:
            raise Stop("C4 FAIL")
        refs, gold, sx = load_refs(), c.golden_fn(d), float(d["s_x"])
        # test images 0..999: golden(board) against the PC tensors themselves
        x = np.ascontiguousarray(d["x_test"][:N], np.float32)
        g = gold(x)
        if not all(np.array_equal(g[t], d["ref_test_" + t][:N]) for t in c.TENSORS):
            raise Stop("C4 FAIL golden(board) != golden(PC), images 0..999")
        self.sets = {"mnist": (x, g)}
        for p in c.DENSITIES:
            q, k = c.density_ints(p)
            xs = c.to_float(q, sx)
            gs = golden_checked(gold, xs, f"density{p}", refs)
            if not (np.array_equal(gs["xq"], q) and ((q != 0).sum(1) == k).all()):
                raise Stop(f"C6 FAIL density {p}")
            self.sets[p] = (xs, gs)
        print("C4 golden(board) = golden(PC): images 0..999 and all density sets; C6 PASS", flush=True)
        self.x4 = X4(lib, kf, fab, d)
        lays = {(0, M): (LayerBufs(d["W1q"], M, 0, alloc_uc), LayerBufs(d["W2q"], M, 0, alloc_uc))
                for M in (1, 100, 1000)}
        self.R = Runner(self.x4, lays, kf, None, d)
        self.S = c.SkipLib(os.path.join(HERE, "n2_skip", "lib_n2.so"), d)

    def call(self, ctx, mode, M, pos, key, timed=0):
        x, g = self.sets[key]
        core = ctx["core"]
        if mode in ("D2", "S2"):
            os.sched_setaffinity(0, {0, 1})
        b0, c0 = busy(1 - core), self.libc.sched_getcpu()
        dma = 0
        if mode in ("S", "S2"):
            o, ns, stg = self.S.run(x, M, 2 if mode == "S2" else 1, timed)
            names = c.SK_STAGES
        else:
            name = {"A": "x4_rep8", "D": "e7_neon", "D2": "e7_neon2t"}[mode]
            if self.smoke and mode == "A":
                name = "e7_neon"
            r = self.R.run(name + ("_timed" if timed else ""), x, M)
            o, ns, stg, dma = r["o"], r["c_ns"], r["stg"], int(r.get("dma_left", 0))
            names = X4_ST if name.startswith("x4") else E7_ST
        c1, b1 = self.libc.sched_getcpu(), busy(1 - core)
        if mode in ("D2", "S2"):
            os.sched_setaffinity(0, {core})
        ok, left = c.check(o, g)
        row = dict(ctx, density=key, M=M, pos=pos, mode=mode + ("_timed" if timed else ""), n=len(x),
                   ns=int(ns), ms_per_image=f"{ns / 1e6 / len(x):.7f}", bit_exact=ok, poison=left,
                   dma_poison=dma, cpu_before=c0, cpu_after=c1, other_busy_jiffies=b1 - b0,
                   t_s=f"{time.monotonic():.3f}")
        if timed:
            row.update({"st_" + s: int(v) for s, v in zip(names, stg)})
        self.w.writerow(row)
        self.calls += 1
        if ok != len(x) or left or dma or ns < 0:
            self.f.flush()
            raise Stop(f"C3 FAIL {mode} M={M} set {key}: {ok}/{len(x)} poison {left} dma {dma}")
        if mode not in ("D2", "S2") and (c0 != core or c1 != core):
            raise Stop(f"pinning lost: core {core}, ran on {c0}/{c1}")

    def run(self):
        for rnd in range(ROUNDS + 1 if not self.smoke else 2):
            flip = rnd % 2 == 1
            cores = (0, 1) if (rnd // 2) % 2 == 0 else (1, 0)
            t0 = time.time()
            for core in cores:
                os.sched_setaffinity(0, {core})
                ctx = dict(session=self.tag, round=rnd, warmup=int(rnd == 0), core=core, kind="main")
                for M in (1, 100, 1000):
                    seq = ["A", "D", "S", "D2", "S2", "S2", "D2", "S", "D", "A"]
                    if flip:
                        seq = ["S", "D", "A", "S2", "D2", "D2", "S2", "A", "D", "S"]
                    if M == 1:
                        seq = [s for s in seq if s not in ("D2", "S2")]
                    for pos, m in enumerate(seq):
                        self.call(ctx, m, M, pos, "mnist")
                for m in ("A", "D", "S"):
                    self.call(ctx, m, 1000, 0, "mnist", timed=1)
                ctx = dict(ctx, kind="density")
                k = rnd % len(c.DENSITIES)
                for p in c.DENSITIES[k:] + c.DENSITIES[:k]:
                    for M in (100, 1000):
                        for pos, m in enumerate("SDAADS" if flip else "ADSSDA"):
                            self.call(ctx, m, M, pos, p)
            self.f.flush()
            print(f"{self.tag} round {rnd}{' (warm-up)' if rnd == 0 else ''} {time.time() - t0:.0f} s "
                  f"calls {self.calls} all bit-exact", flush=True)
            if time.time() > self.deadline:
                raise RuntimeError("hard limit reached")


def session(tag, deadline, smoke):
    print(f"N2 session {tag} start {time.strftime('%Y-%m-%d %H:%M:%S %Z')} pid {os.getpid()}"
          f"{'  SMOKE: A = dense NEON, not the array' if smoke else ''}", flush=True)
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
    sys.exit(gates() if a[0] == "gates" else session(a[1], float(a[2]), "smoke" in a))
