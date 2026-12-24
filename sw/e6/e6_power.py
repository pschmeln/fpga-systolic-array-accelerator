"""E6 main session, board side (results/e6/prediction_2026-12-23.txt; read that first,
this file only implements it).

  python3 e6_power.py dry     shortened slots, no meter: correctness, placement and glue
                              cost only. Its times and slots are NOT measurements.
  python3 e6_power.py main    the session: needs e6_params.json (settling and window lengths
                              from the committed method addendum; written by e6_plan.py)
                              and the PC display. If one of the image's own timed jobs is
                              due before the session would end, it waits for that job first.
  python3 e6_power.py main nowait     the same without that wait

What it does: idle, active, idle, active, ... over 4 rounds of 8 conditions (plus the
core-1 pair after round 2, one spare slot per round, a full correctness pass before the
session and after every round, and the slow-clock idle as the very last step).
Power is not read here: the meter is filmed, and python/e6_analyze.py joins the readings
with the windows this script logs.

Data path: X4's library (libx4.so, md5 checked) and the X1a / X1b Python drivers, all
unchanged. New around them, identical for every path and inside the measured time:
poison the score array before every pass, one checksum over it after every pass.

A slot is void, and the first void slot of a round is repeated in the round's spare slot, if
  - the pinned core was not busy enough (C4), or
  - a core that should be idle was more than 3 % busy in the active window or in the idle
    window before or after it (addendum A5), or
  - the operator pressed V (badly filmed). Never because of a power value.

Writes out_<mode>/: slots.csv, idles.csv, passes.csv, checks.csv, events.csv, env.txt, and
loads.csv: what the board was doing from the first second to the last, without holes (each
row ends where the next one starts), also in the gaps between rounds. The tail guard (A10)
replays the session from it.
Exit status: 0 = finished, all correct; 1 = stopped (correctness or other failure).
"""
import ctypes
import glob
import json
import os
import random
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from e3d_mlp import INFO, INFO_EXPECTED, TENSORS, Fabric, golden_on_board  # noqa: E402
from e5_timing import environment  # noqa: E402
from x1a_lean import LeanFabric, LeanMLP, md5  # noqa: E402
from x1b_kacc import MMAX_REG, KFabric  # noqa: E402
from x4_chost import (BIT_MD5, HWH_MD5, NPZ_MD5, POUT, P32, SHA_REF, X4, alloc_uc,  # noqa: E402
                      outs, poison_left, sha16)
from x4_layout import LayerBufs  # noqa: E402
from e6_plan import (PROMPT_S, ROUNDS, SLOW_S, check_params, longest, plan,  # noqa: E402
                     too_busy)
from e6_status import Status, mono, system_jobs  # noqa: E402
from pynq.ps import Clocks  # noqa: E402

LIB_MD5 = "eddd32fd24a1b5daf4fc7efd78a78448"      # libx4.so of X4 R1 and X4v
EXPECTED_CORRECT = 9801
N_IMG = 10000
# code: (driver, M, cores, threads)
CONDS = {"X1000": ("x4", 1000, (0,), 1), "N1000": ("neon", 1000, (0,), 1),
         "T1000": ("neon", 1000, (0, 1), 2), "X1": ("x4", 1, (0,), 1), "N1": ("neon", 1, (0,), 1),
         "K1000": ("x1b", 1000, (0,), 1), "L1000": ("x1a", 1000, (0,), 1),
         "SHAM": ("sham", 0, (0,), 0),
         "X1000c1": ("x4", 1000, (1,), 1), "N1000c1": ("neon", 1000, (1,), 1)}
DRY = dict(settle_s=1.0, act_win_s=12.0, idle_win_s=2.0, warmup_s=2.0, gap_min_s=0.0)
BUSY_ONE, BUSY_TWO = 0.95, 0.85                   # C4


class Stop(Exception):
    """A failure that ends the session."""


def checksum_np(s):
    """Reference for e6_glue.c e6_checksum."""
    v = np.ascontiguousarray(s, np.int64).ravel() & 0xFFFFFFFF
    w = 2 * np.arange(len(v), dtype=np.int64) + 1
    a = int(v.sum()) & 0xFFFFFFFF
    b = int(((v * w) & 0xFFFFFFFF).sum()) & 0xFFFFFFFF
    return (b << 32) | a


def rd(p):
    with open(p) as f:
        return f.read()


def temp_c():
    d = "/sys/bus/iio/devices/iio:device0/in_temp0_"
    try:
        return round((int(rd(d + "raw")) + int(rd(d + "offset"))) * float(rd(d + "scale")) / 1000, 2)
    except (OSError, ValueError):
        return "not readable"


def snap():
    """Window edge: per-core jiffies, load, last CPU of the runner's own threads."""
    s = {"t": mono()}
    for ln in rd("/proc/stat").splitlines()[1:3]:
        f = ln.split()
        v = [int(x) for x in f[1:9]]
        s[f[0]] = (sum(v), sum(v) - v[3] - v[4])           # total, busy (not idle, not iowait)
    s["load"] = rd("/proc/loadavg").split()[0]
    s["cpus"] = "".join(rd(p).rsplit(")", 1)[1].split()[36] for p in sorted(
        glob.glob("/proc/self/task/*/stat")))
    return s


def busy(a, b):
    r = []
    for c in ("cpu0", "cpu1"):
        dt = b[c][0] - a[c][0]
        r.append((b[c][1] - a[c][1]) / dt if dt else 0.0)
    return r


def sleep_until(t):
    while True:
        d = t - mono()
        if d <= 0:
            return
        time.sleep(d)


# ------------------------------------------------------------------ the paths
class Paths:
    """Everything allocated and loaded once, before the first idle window."""

    def __init__(self, out):
        ok = {f: md5(os.path.join(HERE, f)) == h for f, h in
              (("accel.bit", BIT_MD5), ("accel.hwh", HWH_MD5), ("e4_data.npz", NPZ_MD5),
               ("x4_chost/libx4.so", LIB_MD5))}
        print("md5 gates:", ok, flush=True)
        if not all(ok.values()):
            raise Stop("md5 gate failed")
        d = dict(np.load(os.path.join(HERE, "e4_data.npz")))
        self.fab = Fabric(os.path.join(HERE, "accel.bit"))
        self.fab.check_tiles = False
        self.kf, self.lean = KFabric(self.fab), LeanFabric(self.fab)
        self.overlay_check()
        # golden: recomputed on the board, compared with the PC's, kept once in small types
        gold = golden_on_board(d)
        ty = dict(xq=np.int8, acc1=np.int32, a1q=np.int8, acc2=np.int32, scores=np.int32, pred=np.int32)
        self.gb = {t: np.concatenate(v) for t, v in self._golden(gold, d["x_test"], ty).items()}
        same = all(np.array_equal(self.gb[t], d[f"ref_test_{t}"]) for t in TENSORS)
        self.sum_ref = checksum_np(self.gb["scores"])
        sha = sha16(self.gb["scores"])
        print(f"golden: board = PC {same}, scores SHA {sha}, checksum {self.sum_ref:#018x}", flush=True)
        if not same or sha != SHA_REF:
            raise Stop("golden mismatch")
        self.y = d["y_test"]
        self.x = np.ascontiguousarray(d["x_test"], np.float32)
        self.glue = ctypes.CDLL(os.path.join(HERE, "libe6.so"))
        self.glue.e6_poison.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32]
        self.glue.e6_checksum.argtypes = [ctypes.c_void_p, ctypes.c_int32]
        self.glue.e6_checksum.restype = ctypes.c_uint64
        self.x4 = X4(os.path.join(HERE, "x4_chost", "libx4.so"), self.kf, self.fab, d)
        self.lays = {M: (LayerBufs(d["W1q"], M, 0, alloc_uc), LayerBufs(d["W2q"], M, 0, alloc_uc))
                     for M in (1, 1000)}
        self.mlp = {"x1b": LeanMLP(self.kf, d), "x1a": LeanMLP(self.lean, d)}
        for m, f in (("x1b", self.kf), ("x1a", self.lean)):       # allocate their buffers now
            for nm, W in (("l1", d["W1q"]), ("l2", d["W2q"])):
                f.layer(nm, W, 1000)
        self.o, self.fn = {}, {}
        for c, (drv, M, _, th) in CONDS.items():
            if drv == "sham":
                continue
            self.o[c] = outs(N_IMG) if drv in ("x4", "neon") else \
                dict(scores=np.full((N_IMG, 10), P32, np.int32))
            self.fn[c] = self._bind(c, drv, M, th)
        del d
        self._neg_control()

    @staticmethod
    def _golden(gold, x, ty):
        r = {t: [] for t in TENSORS}
        for s in range(0, N_IMG, 1000):
            g = gold(x[s:s + 1000])
            for t in TENSORS:
                a = np.asarray(g[t]).astype(ty[t])
                if not np.array_equal(a, g[t]):
                    raise Stop(f"golden {t} does not fit {ty[t]}")
                r[t].append(a)
        return r

    def overlay_check(self):
        fclk, info = Clocks.fclk0_mhz, self.fab.acc.read(INFO)
        mmax = int(self.kf.wr[MMAX_REG >> 2])
        print(f"overlay: INFO {info:#010x} MMAX {mmax} FCLK0 {fclk}", flush=True)
        if info != INFO_EXPECTED or mmax != 1024 or abs(fclk - 100.0) > 1e-3:
            raise Stop("C3: wrong overlay or clock")

    def _bind(self, c, drv, M, th):
        """-> pass function () -> (rc, polls); polls = None where there is no array"""
        o, x, lib = self.o[c], self.x, self.x4.lib
        if drv in ("x4", "neon"):
            stg = np.zeros(9, np.int64)
            ptr = [o[t].ctypes.data for t in TENSORS] + [stg.ctypes.data]
            xp = x.ctypes.data
        if drv == "x4":
            L1, L2 = self.lays[M]
            s1, s2 = L1.struct(), L2.struct()

            def f(_k=(stg, s1, s2)):
                rc = lib.x4_run(0, ctypes.byref(s1), ctypes.byref(s2), xp, N_IMG, M, *ptr)
                return rc, lib.x4_polls()
        elif drv == "neon":
            def f(_k=stg):
                return lib.e7_run(th, 0, xp, N_IMG, M, *ptr), None
        else:
            mlp, drvr, sc = self.mlp[drv], (self.kf if drv == "x1b" else self.lean), o["scores"]

            def f():
                p0 = drvr.polls
                for s in range(0, N_IMG, M):
                    if drv == "x1a":
                        self.kf.set_kt(1)                 # X1a jobs are single-pass
                    sc[s:s + M] = mlp.forward(x[s:s + M])["scores"]
                return 0, drvr.polls - p0
        return f

    def dma_blocks(self, c):
        """last job's output block of each layer: [(array view, sync function)]"""
        drv, M = CONDS[c][:2]
        if drv == "neon":
            return []
        if drv == "x4":                                   # uncached: no sync needed
            return [(np.asarray(L.outb)[-1], None) for L in self.lays[M]]
        import pyxrt
        to_dev = pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE
        r = []
        for nm in ("l1", "l2"):
            b = (self.kf if drv == "x1b" else self.lean).bufs[(nm, M)].outb
            n = b[-1].nbytes
            r.append((np.asarray(b)[-1],
                      lambda b=b, n=n: b.bo.sync(to_dev, n, b.nbytes - n)))
        return r

    def prepare(self, c):
        """bind the per-pass glue of one condition"""
        s = self.o[c]["scores"]
        p, n, blocks = s.ctypes.data, s.size, self.dma_blocks(c)
        glue, fn, want = self.glue, self.fn[c], self.sum_ref

        def one_pass():
            t0 = mono()
            glue.e6_poison(p, n, P32)
            for blk, sync in blocks:
                blk[...] = POUT
                if sync:
                    sync()
            t1 = mono()
            rc, polls = fn()
            t2 = mono()
            good = rc >= 0 and glue.e6_checksum(p, n) == want and polls != 0
            for blk, _ in blocks:
                good = good and blk[0, 0] != POUT and blk[-1, -1] != POUT
            return t0, t1, t2, mono(), rc, polls, good
        return one_pass

    def _neg_control(self):
        """The per-pass check must reject what it is there for."""
        s = self.o["N1000"]["scores"]
        ck = lambda: self.glue.e6_checksum(s.ctypes.data, s.size)  # noqa: E731
        res = {}
        s[:] = self.gb["scores"]
        res["golden accepted"] = ck() == self.sum_ref
        self.glue.e6_poison(s.ctypes.data, s.size, P32)
        res["poison written"] = bool((s == P32).all())
        res["poison rejected"] = ck() != self.sum_ref
        s[:] = self.gb["scores"]
        s[-1, -1] += 1
        res["one wrong score rejected"] = ck() != self.sum_ref
        s[:] = self.gb["scores"]
        s[:1000] = self.gb["scores"][9000:]
        res["stale batch rejected"] = ck() != self.sum_ref
        s[:] = self.gb["scores"]
        i = next(k for k in range(1, N_IMG) if not np.array_equal(s[0], s[k]))
        s[[0, i]] = s[[i, 0]]
        res["two swapped images rejected"] = ck() != self.sum_ref
        print("checksum control:", res, flush=True)
        if not all(res.values()):
            raise Stop("checksum control failed")

    def full_check(self, c):
        """C1: one pass, every tensor, every image. -> (ok, detail, seconds)"""
        drv, M, cores, _ = CONDS[c]
        os.sched_setaffinity(0, cores)
        o = self.o[c]
        t0 = mono()
        if drv in ("x4", "neon"):
            for t, a in o.items():
                a[...] = P32 if a.dtype == np.int32 and t != "pred" else (-1 if t == "pred" else -128)
            for blk, _ in self.dma_blocks(c):
                blk[...] = POUT
            rc, _ = self.fn[c]()
            left = poison_left(o)
        else:
            hw = {t: [] for t in TENSORS}
            for s in range(0, N_IMG, M):
                if drv == "x1a":
                    self.kf.set_kt(1)
                r = self.mlp[drv].forward(self.x[s:s + M])
                for t in TENSORS:
                    hw[t].append(r[t].astype(self.gb[t].dtype) if np.array_equal(
                        r[t].astype(self.gb[t].dtype), r[t]) else r[t])
            o = {t: np.concatenate(v) for t, v in hw.items()}
            rc, left = 0, 0
        ok = np.ones(N_IMG, bool)
        for t in TENSORS:
            ok &= (o[t] == self.gb[t]).reshape(N_IMG, -1).all(axis=1)
        correct = int((o["pred"] == self.y).sum())
        good = rc >= 0 and bool(ok.all()) and correct == EXPECTED_CORRECT and left == 0
        os.sched_setaffinity(0, {0})
        return good, f"bit-exact {int(ok.sum())}/{N_IMG} correct {correct} poison left {left} rc>=0 {rc >= 0}", \
            mono() - t0


# ---------------------------------------------------------------- the session
class Session:
    def __init__(self, mode, par, nowait=False):
        self.mode, self.par, self.dry, self.nowait = mode, par, mode == "dry", nowait
        self.out = os.path.join(HERE, f"out_{mode}")
        os.makedirs(self.out)                             # never overwrites an earlier run
        self.st = Status(os.path.join(self.out, "events.csv"))
        self.slots, self.idles, self.passes, self.checks, self.loads = [], [], [], [], []
        self.job_min = int(longest(par) / 60) + 10        # 10 min to start display and recording
        self.block, self.voids = 0, set()
        self.seed = int(time.time())
        self.rng = random.Random(self.seed)
        self.env = open(os.path.join(self.out, "env.txt"), "w", buffering=1)

    # ---- logs
    def log_env(self, where):
        w = self.env.write
        w(f"=== {where}  mono {mono():.3f}  {rd('/proc/uptime').split()[0]} s up  "
          f"die {temp_c()} C  MemAvailable {rd('/proc/meminfo').split('MemAvailable:')[1].split()[0]} kB\n")
        w("\n".join(environment()) + "\n")
        due = system_jobs(self.job_min)
        w(f"timed jobs of the image due within {self.job_min} min: {due}\n")
        print(f"timed jobs of the image due within {self.job_min} min: {due}", flush=True)
        w(subprocess.run(["ps", "-eLo", "pid,tid,psr,ni,pcpu,stat,comm", "--sort=-pcpu"],
                         capture_output=True, text=True).stdout + "\n")

    def load(self, kind, cond="", slot="", t=None):
        """the board starts to do something else now (or at t). Kept in memory, written by save().
        kind: setup (program start), check (C1 pass of cond), log, wait, idle, slow (idle with the
        array clock slowed), run"""
        t = mono() if t is None else t
        if self.loads:
            self.loads[-1]["t1_s"] = t
        cores = CONDS[cond][2] if cond and CONDS[cond][0] != "sham" else ()
        self.loads.append(dict(t0_s=t, t1_s=t, kind=kind, cond=cond, cores="+".join(map(str, cores)),
                               block=self.block, slot=slot))

    def save(self):
        if self.loads:
            self.loads[-1]["t1_s"] = mono()
        for name in ("slots", "idles", "passes", "checks", "loads"):
            rows = getattr(self, name)
            if rows:
                with open(os.path.join(self.out, name + ".csv"), "w") as f:
                    f.write(",".join(rows[0]) + "\n")
                    for r in rows:
                        f.write(",".join(f"{v:.6f}" if isinstance(v, float) else str(v)
                                         for v in r.values()) + "\n")

    # ---- correctness of every condition
    def check_all(self, where):
        for c in CONDS:
            if CONDS[c][0] == "sham":
                continue
            self.load("check", c)
            good, det, sec = self.P.full_check(c)
            self.checks.append(dict(where=where, cond=c, result="PASS" if good else "FAIL",
                                    detail=det, seconds=sec))
            print(f"  C1 {where} {c:8s} {'PASS' if good else 'FAIL'}  {det}  {sec:.1f} s", flush=True)
            if not good:
                raise Stop(f"C1 {c} {where}: {det}")
        self.load("log")
        self.P.overlay_check()                            # C3

    # ---- one idle window; the previous load ends (or a gap ends) when this is called
    def idle(self, slot, after=None, text="idle", t0=None, kind="idle"):
        p = self.par
        t0 = mono() if t0 is None else t0
        self.load(kind, slot=slot, t=t0)
        w0 = t0 + p["settle_s"]
        w1 = w0 + p["idle_win_s"]
        self.st.emit("IDLE", text, slot, until=w1 + 1)
        extra = after() if after else None                # checks of the last run: settling time
        late = mono() > w0
        sleep_until(w0)
        a = snap()
        sleep_until(w1)
        b = snap()
        bz = busy(a, b)
        self.idles.append(dict(idle=len(self.idles), block=self.block, w0_s=w0, w1_s=w1,
                               busy0=bz[0], busy1=bz[1], die_c=temp_c(), settle_overrun=int(late)))
        return extra

    # ---- one slot: random delay, active run, idle after it
    def slot(self, rnd, cond, spare=0):
        p, n = self.par, len(self.slots)
        sid = f"{n + 1:02d}-{cond}{'s' if spare else ''}"
        drv, M, cores, _ = CONDS[cond]
        delay = self.rng.random()
        time.sleep(delay)
        os.sched_setaffinity(0, cores)
        rows, a, b = [], None, None
        one = None if drv == "sham" else self.P.prepare(cond)
        est = max([c["seconds"] for c in self.checks if c["cond"] == cond] or [0])
        t0 = mono()
        w0 = t0 + p["settle_s"]
        w1 = w0 + p["act_win_s"]
        self.load("run", cond, sid, t0)
        self.st.emit("RUN", f"round {rnd}, slot {sid}", sid, until=w1 + est)
        if drv == "sham":
            sleep_until(w0)
            a = snap()
            sleep_until(w1)
            b = snap()
        else:
            last = 0.0
            while True:
                r = one()
                rows.append(r)
                if not r[6]:
                    raise Stop(f"C2 {sid} pass {len(rows)}: rc {r[4]} polls {r[5]} "
                               f"{self.P.x4.err()} (wrong checksum, stale DMA block or no polls)")
                last = max(last, r[3] - r[0])
                if a is None and r[3] >= w0:
                    a = snap()
                elif a is not None and b is None and mono() + 1.05 * last >= w1:
                    b = snap()
                if r[3] >= w1:
                    break
            if b is None:
                b = snap()
        t_end = mono()

        def after():
            """in the discarded settling time of the next idle"""
            thr = ";".join(ln.split()[1] for q in glob.glob("/proc/self/task/*/status")
                           for ln in rd(q).splitlines() if ln.startswith("Cpus_allowed_list"))
            os.sched_setaffinity(0, {0})
            sha = "" if drv == "sham" else sha16(self.P.o[cond]["scores"])
            return thr, sha
        ib = len(self.idles) - 1
        thr, sha = self.idle(sid, after, t0=t_end)
        bz = busy(a, b)
        cnt = [r for r in rows if r[0] >= w0 and r[3] <= w1]
        el = cnt[-1][3] - cnt[0][0] if cnt else 0.0
        glue = 1 - sum(r[2] - r[1] for r in cnt) / el if cnt else 0.0
        if drv == "sham":
            c4 = True
        elif len(cores) == 2:
            c4 = min(bz) > BUSY_TWO
        else:
            c4 = bz[cores[0]] > BUSY_ONE
        why = [] if c4 else ["C4 placement"]
        why += too_busy(() if drv == "sham" else cores, *bz, "active")                       # A5
        for nm, i in (("idle before", ib), ("idle after", ib + 1)):
            why += too_busy((), self.idles[i]["busy0"], self.idles[i]["busy1"], nm)
        if drv != "sham" and (not cnt or sha != SHA_REF):
            raise Stop(f"C2 {sid}: {len(cnt)} whole passes in the window, last-pass SHA {sha}")
        self.passes += [dict(slot=sid, n=i, t0_s=r[0], run0_s=r[1], run1_s=r[2], t1_s=r[3], rc=r[4],
                             polls="" if r[5] is None else r[5], ok=int(r[6]),
                             counted=int(r in cnt)) for i, r in enumerate(rows)]
        self.slots.append(dict(
            slot=sid, round=rnd, block=self.block, cond=cond, M=M, cores="+".join(map(str, cores)),
            spare=spare, delay_s=delay, t0_s=t0, w0_s=w0, w1_s=w1, t_end_s=t_end,
            idle_before=ib, idle_after=ib + 1, passes=len(rows), counted=len(cnt),
            images=len(cnt) * N_IMG, elapsed_s=el,
            t_img_us=1e6 * el / (len(cnt) * N_IMG) if cnt else 0.0, glue_pct=100 * glue,
            busy0=bz[0], busy1=bz[1], load0=a["load"], load1=b["load"], thread_cpus=b["cpus"],
            affinity=thr, sha=sha, c4=int(c4), void=int(bool(why)), void_why="; ".join(why)))
        self.commands(sid)
        s = self.slots[-1]
        print(f"      {sid}: {len(cnt)} passes in the window, busy {100 * bz[0]:.1f}/{100 * bz[1]:.1f} %, "
              f"glue {100 * glue:.3f} %{'  VOID: ' + s['void_why'] if s['void'] else ''}", flush=True)
        return s

    def commands(self, now):
        """V key: void the slot on screen; during an idle also the slot that follows it"""
        for m in self.st.poll():
            if m.get("cmd") == "VOID":
                self.voids.add(m.get("slot"))
                if m.get("kind") == "IDLE":
                    self.voids.add(("after", m.get("slot")))
        for i, s in enumerate(self.slots):
            prev = self.slots[i - 1]["slot"] if i and self.slots[i - 1]["block"] == s["block"] \
                else f"round {s['round']}"
            if not s["void"] and (s["slot"] in self.voids or ("after", prev) in self.voids):
                s["void"], s["void_why"] = 1, "marked as badly filmed"

    def gap(self, rnd):
        """after a round: full correctness, new video, new first idle window"""
        self.save()
        t0 = mono()
        est = sum(c["seconds"] for c in self.checks[:len(CONDS) - 1])
        self.st.emit("GAP", "Stop the recording and start a new one now.",
                     until=t0 + max(self.par["gap_min_s"], est + 15))
        self.check_all(f"after round {rnd}")
        self.log_env(f"after round {rnd}")
        self.load("wait")
        sleep_until(t0 + self.par["gap_min_s"])
        self.block += 1

    def slow_clock(self):
        """Last step. FCLK0 is slowed, never gated, and nothing here touches the fabric
        between the two divider writes: only the clock registers of the processor side."""
        self.st.emit("PROMPT", "Press P if you are at the board (slow-clock step).", until=mono() + PROMPT_S)
        end, yes = mono() + PROMPT_S, False
        while mono() < end and not yes:
            time.sleep(0.5)
            yes = any(m.get("cmd") == "PRESENT" for m in self.st.poll())
        if not yes:
            print("slow-clock step skipped: nobody confirmed being at the board", flush=True)
            return
        clk = Clocks._instance
        reg = clk.PL_CLK_CTRLS[0]
        d0, d1 = int(reg.DIVISOR0), int(reg.DIVISOR1)
        self.block += 1
        self.idle("C-normal", text="idle, clock normal")
        try:
            clk.set_pl_clk(0, 63, 63)                     # each write only lowers the clock
            print(f"FCLK0 dividers {d0},{d1} -> 63,63: {Clocks.fclk0_mhz} MHz", flush=True)
            p = dict(self.par)
            self.par = dict(p, idle_win_s=SLOW_S)
            self.idle("C-slow", text="idle, array clock slowed", kind="slow")
            self.par = p
        finally:
            clk.set_pl_clk(0, d0, d1)                     # d0 first: never above the original
            print(f"FCLK0 restored: dividers {int(reg.DIVISOR0)},{int(reg.DIVISOR1)} = "
                  f"{Clocks.fclk0_mhz} MHz", flush=True)
        if abs(Clocks.fclk0_mhz - 100.0) > 1e-3:
            raise Stop("FCLK0 not restored; the fabric was not touched")
        time.sleep(0.1)
        self.idle("C-normal2", text="idle, clock normal")
        self.check_all("after the slow-clock step")

    def wait_jobs(self):
        """as in the pilot: not while a timed job of the image is due before the end"""
        while not self.nowait:
            due = system_jobs(self.job_min)
            if not due:
                return
            job, sec = max(due, key=lambda x: x[1])
            self.st.emit("WAIT", f"The board has its own job to do first: {job} in {sec // 60} min. Wait.")
            time.sleep(60)

    def run(self):
        p = self.par
        print(f"mode {self.mode}{'  *** DRY RUN: no meter, shortened slots, NOT a measurement ***' if self.dry else ''}")
        print(f"parameters {json.dumps(p)}  seed of the start delays {self.seed}", flush=True)
        if not self.dry:
            print("plan, minutes from the start of the recording without spare slots: " + ", ".join(
                f"{n} {s / 60:.1f}" for n, s in plan(p)), flush=True)
        self.load("setup")
        self.st.emit("WAIT", "loading")
        self.P = Paths(self.out)
        self.log_env("start")
        self.check_all("before the session")
        self.load("wait")
        if not self.dry:
            self.wait_jobs()
            self.st.emit("WAIT", "Start the display on the PC now")
            if not self.st.wait_display(1800):
                raise Stop("no display connected within 30 min")
        self.st.emit("WAIT", "Warm-up. Start the recording.", until=mono() + p["warmup_s"])
        time.sleep(p["warmup_s"])
        for rnd, order in enumerate(ROUNDS, 1):
            self.idle(f"round {rnd}")
            first = len(self.slots)
            for c in order:
                self.slot(rnd, c)
            bad = [s for s in self.slots[first:] if s["void"]]
            if bad:
                print(f"round {rnd}: void {[s['slot'] for s in bad]}; spare slot repeats {bad[0]['cond']}")
                self.slot(rnd, bad[0]["cond"], spare=1)
            self.gap(rnd)
        if not self.dry:
            self.slow_clock()
        self.log_env("end")

    def close(self):
        self.P.kf.set_kt(1) if hasattr(self, "P") else None
        self.save()
        self.st.close()
        self.env.close()


def main(argv):
    if argv not in (["dry"], ["main"], ["main", "nowait"]):
        print(__doc__)
        return 2
    if argv[0] == "dry":
        par = DRY
    else:
        with open(os.path.join(HERE, "e6_params.json")) as f:
            par = json.load(f)
        bad = check_params(par)
        if bad:
            print("e6_params.json: " + "; ".join(bad))
            return 1
    S = Session(argv[0], par, nowait=len(argv) == 2)
    rc = 1
    try:
        S.run()
        rc = 0
        S.st.emit("END", "Session finished. Stop the recording.")
    except Stop as e:
        S.st.emit("FAIL", str(e))
        time.sleep(1)
    except BaseException as e:  # noqa: BLE001
        import traceback
        traceback.print_exc()
        S.st.emit("FAIL", f"{type(e).__name__}: {e}")
        time.sleep(1)
    S.close()
    n = [s for s in S.slots if not s["void"]]
    print(f"slots {len(S.slots)}, void {len(S.slots) - len(n)}, passes {len(S.passes)}, "
          f"passes not correct {sum(1 - q['ok'] for q in S.passes)}")
    for c in CONDS:
        g = [s["glue_pct"] for s in S.slots if s["cond"] == c and s["counted"]]
        if g:
            print(f"glue {c:8s} max {max(g):.3f} % of the time ({'PASS' if max(g) < 0.5 else 'FAIL'} < 0.5 %)")
    print(f"RESULT: {'PASS' if rc == 0 else 'FAIL'}{' (DRY RUN, no power data)' if S.dry else ''}", flush=True)
    return rc


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
