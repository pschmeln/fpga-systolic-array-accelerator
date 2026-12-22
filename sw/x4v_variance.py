"""X4v, board side: same-boot variance study of the single-core X4 / E7 timing.

Pre-registered in results/x4v/prediction_2026-12-22.txt (read that first; this file
only implements it). One run of this script = one SESSION: a new process, a new
library load, new DMA buffers. run_x4v.sh runs 4 sessions back to back.

What a session does:
  gates (C4): source md5s = the PC manifest, libx4.so md5 = the X4 record's,
     overlay / data md5s, FCLK0, board golden of images 0..999 = PC golden
  1 warm-up round (discarded), then rounds until 12.0 min have elapsed
  ROUND = one VISIT of each of 7 cells, order rotated by one place per round:
     U-idle, P0-idle, P1-idle, P0-hog, P1-hog, P0-spin, P1-spin
     (P<c> = the Python main thread pinned to core c; hog/spin on the other core)
  VISIT = probe (x4_rep8_timed M=1, e7_neon M=1), M=100 and M=1000 in an ABBA
     order (A = x4_rep8, B = e7_neon, C = e7_neon2t in U-idle only), the timed
     stage profile at M=1000, probe again.
Every call: poisoned outputs, checked bit-exact against the board golden and the PC
golden (C1-C3). Any correctness failure stops the session with exit 3.
Logged per call (outside the C timer): monotonic time, sched_getcpu before/after,
/proc/thread-self/sched, /proc/stat, /proc/interrupts, /proc/vmstat, cpuidle.

Uses x4_chost.py's classes and libx4.so unchanged (no data-path change).
Run (root, from ~/jupyter_notebooks/x4v):  python3 x4v_variance.py S1 <deadline_epoch>
(an optional 3rd argument, minutes per session, is for smoke tests only; run_x4v.sh never passes it)
"""
import ctypes
import glob
import os
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(globals().get("__file__", "./x")))
sys.path.insert(0, HERE)
from e3d_mlp import INFO, INFO_EXPECTED, TENSORS, Fabric, compare, golden_on_board  # noqa: E402
from e5_timing import environment  # noqa: E402
from x1a_lean import md5  # noqa: E402
from x1b_kacc import MMAX_REG, KFabric  # noqa: E402
from x4_chost import (BIT_MD5, HWH_MD5, NPZ_MD5, X4, Runner, alloc_uc, md5_nocr,  # noqa: E402
                      poison_left)
from x4_layout import LayerBufs  # noqa: E402
from pynq.ps import Clocks  # noqa: E402

LIB_MD5 = "eddd32fd24a1b5daf4fc7efd78a78448"      # libx4.so of the X4 run of record and R1
SOURCES = ["x4v_variance.py", "x4_chost.py", "x4_layout.py", "e3d_mlp.py", "e5_timing.py",
           "x1a_lean.py", "x1b_kacc.py", "golden_model.py", "quantize.py", "data.py",
           "x4_chost/x4_host.c", "x4_chost/build.sh", "x4_chost/x4v_load.c",
           "x4_chost/run_x4v.sh", "e7_cpu/mlp_neon.c", "e7_cpu/mlp.h"]
CELLS = [("U-idle", None, None), ("P0-idle", 0, None), ("P1-idle", 1, None),
         ("P0-hog", 0, "hog"), ("P1-hog", 1, "hog"), ("P0-spin", 0, "spin"), ("P1-spin", 1, "spin")]
SESSION_MIN = 12.0
# state thresholds (prediction section 3)
FILL_FAST, FILL_SLOW = 3.60e6, 3.70e6           # x4_rep8_timed l1_fill ns per 100 images, M=1
E7_FAST, E7_SLOW = 0.1015, 0.1030               # e7_neon M=1 ms/image
X4_ST = ("quantize", "l1_fill", "l1_jobs", "l1_read", "l1_post", "l2_fill", "l2_jobs",
         "l2_read", "l2_post")
E7_ST = ("quantize", "l1", "l1_post", "l2", "l2_post")
IRQ_KEYS = ("twd", "eth0", "mmc0", "IPI2", "IPI3")
VM_KEYS = ("pgmigrate_success", "pgmigrate_fail", "thp_migration_success")
libc = ctypes.CDLL("libc.so.6", use_errno=True)


class StopStudy(Exception):
    pass


# ----------------------------------------------------------------- /proc snapshots
def rd(p):
    with open(p) as f:
        return f.read()


def snap():
    """Everything per call, as one flat dict of counters (deltas are taken later)."""
    s = {}
    for ln in rd("/proc/stat").splitlines():
        if ln.startswith(("cpu0 ", "cpu1 ")):
            f = ln.split()
            for k, v in zip(("user", "nice", "sys", "idle", "iowait", "irq", "softirq"), f[1:8]):
                s[f"{f[0]}_{k}"] = int(v)
    tot = [0, 0]
    for ln in rd("/proc/interrupts").splitlines()[1:]:
        f = ln.split()
        if len(f) < 3:
            continue
        try:
            c0, c1 = int(f[1]), int(f[2])
        except ValueError:
            continue
        tot[0] += c0
        tot[1] += c1
        name = f[0].rstrip(":")
        tag = name if name.startswith("IPI") else (f[-1] if len(f) > 3 else name)
        if tag in IRQ_KEYS:
            s[f"irq_{tag}_0"], s[f"irq_{tag}_1"] = c0, c1
    s["irq_all_0"], s["irq_all_1"] = tot
    for ln in rd("/proc/vmstat").splitlines():
        k, v = ln.split()
        if k in VM_KEYS:
            s[k] = int(v)
    for c in (0, 1):
        for st in (0, 1):
            b = f"/sys/devices/system/cpu/cpu{c}/cpuidle/state{st}/"
            s[f"idle_c{c}s{st}_usage"] = int(rd(b + "usage"))
            s[f"idle_c{c}s{st}_us"] = int(rd(b + "time"))
    for ln in rd("/proc/thread-self/sched").splitlines():
        if ln.startswith("se.nr_migrations"):
            s["thr_migrations"] = int(ln.split(":")[1])
        elif ln.startswith("nr_switches"):
            s["thr_switches"] = int(ln.split(":")[1])
    return s


def delta(a, b):
    return {k: b[k] - a[k] for k in a if k in b}


def threads():
    """{tid: (pid, comm, utime+stime jiffies, last cpu)} for every thread on the board."""
    out = {}
    for p in glob.glob("/proc/[0-9]*/task/[0-9]*/stat"):
        try:
            t = rd(p)
        except OSError:
            continue
        i, j = t.index("("), t.rindex(")")
        f = t[j + 2:].split()
        out[int(p.split("/")[4])] = (int(p.split("/")[2]), t[i + 1:j].replace(",", "_"),
                                     int(f[11]) + int(f[12]), int(f[36]))
    return out


def top_threads(a, b, skip_pids, k=8):
    rows = []
    for tid, (pid, comm, cpu_t, last) in b.items():
        d = cpu_t - (a[tid][2] if tid in a else 0)
        if d > 0:
            rows.append((d, tid, pid, comm, last, pid in skip_pids))
    rows.sort(reverse=True)
    return rows[:k]


# ----------------------------------------------------------------------- session
class Session:
    def __init__(self, tag, deadline, minutes=SESSION_MIN):
        self.tag, self.deadline, self.minutes = tag, deadline, minutes
        self.calls, self.visits = [], []
        self.ps = open(os.path.join(HERE, f"x4v_ps_{tag}.txt"), "w")
        self.load_bin = os.path.join(HERE, "x4_chost", "x4v_load")
        self.mypid = os.getpid()

    # ---- gates
    def gates(self):
        man = {}
        for ln in open(os.path.join(HERE, "x4v_manifest.txt")):
            if ln.strip() and not ln.startswith("#"):
                h, f_ = ln.split()
                man[f_] = h
        bad = [f_ for f_ in SOURCES if man.get(f_) != md5_nocr(os.path.join(HERE, f_))]
        lib = os.path.join(HERE, "x4_chost", "libx4.so")
        lib_md5 = md5(lib)
        ok = not bad and lib_md5 == LIB_MD5
        ok &= md5(os.path.join(HERE, "accel.bit")) == BIT_MD5
        ok &= md5(os.path.join(HERE, "accel.hwh")) == HWH_MD5
        ok &= md5(os.path.join(HERE, "e4_data.npz")) == NPZ_MD5
        print(f"GATE C4 sources: {'PASS' if not bad else 'FAIL ' + str(bad)}; libx4.so md5 {lib_md5} "
              f"(want {LIB_MD5})", flush=True)
        self.d = d = dict(np.load(os.path.join(HERE, "e4_data.npz")))
        fab = Fabric(os.path.join(HERE, "accel.bit"))
        fab.check_tiles = False
        kf = KFabric(fab)
        fclk, info, mmax = Clocks.fclk0_mhz, fab.acc.read(INFO), int(kf.wr[MMAX_REG >> 2])
        ok &= info == INFO_EXPECTED and mmax == 1024 and abs(fclk - 100.0) < 1e-3
        print(f"GATE C4 overlay: INFO {info:#010x} MMAX {mmax} FCLK0 {fclk}", flush=True)
        for ln in environment():
            print("ENV " + ln)
        gold = golden_on_board(d)
        self.x = np.ascontiguousarray(d["x_test"][:1000], np.float32)
        g = gold(self.x)
        self.gb = {t: g[t] for t in TENSORS}
        self.pc = {t: d[f"ref_test_{t}"][:1000] for t in TENSORS}
        geq = all(np.array_equal(np.asarray(self.gb[t]), np.asarray(self.pc[t])) for t in TENSORS)
        ok &= geq
        print(f"GATE C4 golden(board) = golden(PC) on images 0..999: {geq}", flush=True)
        if not ok:
            raise StopStudy("C4 gate failed")
        self.x4 = X4(lib, kf, fab, d)
        lays = {(0, M): (LayerBufs(d["W1q"], M, 0, alloc_uc), LayerBufs(d["W2q"], M, 0, alloc_uc))
                for M in (1, 100, 1000)}
        self.R = Runner(self.x4, lays, kf, None, d)

    # ---- one call, checked and logged
    def call(self, ctx, role, mode, M, n):
        x = self.x[:n]
        a = snap()
        cpu0 = libc.sched_getcpu()
        t0 = time.monotonic_ns()
        r = self.R.run(mode, x, M)
        t1 = time.monotonic_ns()
        cpu1 = libc.sched_getcpu()
        b = snap()
        gb = {t: self.gb[t][:n] for t in TENSORS}
        pc = {t: self.pc[t][:n] for t in TENSORS}
        fails, ok = compare(r["o"], gb, pc)
        pl, dl = poison_left(r["o"]), int(r.get("dma_left", 0))
        row = dict(ctx, role=role, mode=mode, M=M, n=n, t0_ns=t0, t1_ns=t1, cpu_before=cpu0,
                   cpu_after=cpu1, c_ns=int(r["c_ns"]), py_ns=int(r["py_ns"]),
                   ms_per_image=r["c_ns"] / 1e6 / n, bit_exact=int(ok.sum()), poison_left=pl,
                   dma_poison_left=dl)
        stg = r.get("stg")
        names = X4_ST if mode.startswith("x4") else E7_ST
        for i, s_ in enumerate(names):
            row[f"st_{s_}_ns"] = int(stg[i]) if stg is not None else ""
        row.update({f"d_{k}": v for k, v in delta(a, b).items()})
        self.calls.append(row)
        if not ok.all() or pl or dl or r["c_ns"] < 0:
            raise StopStudy(f"CORRECTNESS FAIL {mode} M={M} n={n}: bit-exact {int(ok.sum())}/{n} "
                            f"{fails} poison {pl} dma {dl}")
        return row

    def probe(self, ctx, which):
        a = self.call(ctx, f"probe_{which}_x4", "x4_rep8_timed", 1, 100)
        b = self.call(ctx, f"probe_{which}_e7", "e7_neon", 1, 100)
        fill = a["st_l1_fill_ns"] * 100 / 100
        e7 = b["ms_per_image"]
        if fill < FILL_FAST and e7 < E7_FAST:
            return "FAST", fill, e7
        if fill > FILL_SLOW and e7 > E7_SLOW:
            return "SLOW", fill, e7
        return "MIXED", fill, e7

    # ---- one visit of a cell
    def visit(self, rnd, vno, cell, warm):
        name, pin, load = cell
        os.sched_setaffinity(0, {0, 1} if pin is None else {pin})
        lp, lout = None, ""
        if load:
            lp = subprocess.Popen([self.load_bin, load, str(1 - pin)], stderr=subprocess.PIPE, text=True)
            time.sleep(0.5)
        ctx = dict(session=self.tag, round=rnd, visit=vno, cell=name, warmup=int(warm))
        th_a, s_a, t_a = threads(), snap(), time.monotonic_ns()
        st0 = self.probe(ctx, "start")
        flip = vno % 2 == 1
        for M, n in ((100, 100), (1000, 1000)):
            seq = ["B", "A"] if flip else ["A", "B"]
            seq = seq + (["C", "C"] if name == "U-idle" else []) + seq[::-1]
            k = {"A": 0, "B": 0, "C": 0}
            for s_ in seq:
                k[s_] += 1
                mode = {"A": "x4_rep8", "B": "e7_neon", "C": "e7_neon2t"}[s_]
                self.call(ctx, f"{s_}{k[s_]}", mode, M, n)
        self.call(ctx, "timed_x4", "x4_rep8_timed", 1000, 1000)
        self.call(ctx, "timed_e7", "e7_neon_timed", 1000, 1000)
        st1 = self.probe(ctx, "end")
        t_b, s_b, th_b = time.monotonic_ns(), snap(), threads()
        killed = 0
        if lp:
            lp.terminate()
            try:
                _, lout = lp.communicate(timeout=10)
            except subprocess.TimeoutExpired:
                lp.kill()
                _, lout = lp.communicate()
                killed = 1
            if lp.poll() is None:
                raise StopStudy("C5: load process still alive")
        os.sched_setaffinity(0, {0, 1})
        state = st0[0] if st0[0] == st1[0] and st0[0] in ("FAST", "SLOW") else "UNCLASSIFIED"
        skip = {self.mypid} | ({lp.pid} if lp else set())
        top = top_threads(th_a, th_b, skip)
        v = dict(ctx, pin="" if pin is None else pin, load=load or "", t0_ns=t_a, t1_ns=t_b,
                 state=state, probe_start=st0[0], fill_start=st0[1], e7m1_start=st0[2],
                 probe_end=st1[0], fill_end=st1[1], e7m1_end=st1[2], load_killed=killed,
                 load_msg=(lout or "").strip().replace(",", ";"),
                 top=" | ".join(f"{d_}j tid{tid} pid{pid} {comm} cpu{last}{' (study)' if own else ''}"
                                for d_, tid, pid, comm, last, own in top))
        v.update({f"d_{k}": x for k, x in delta(s_a, s_b).items()})
        self.visits.append(v)
        print(f"{self.tag} r{rnd:02d} v{vno:03d} {name:8s} {state:12s} fill {st0[1] / 1e6:.3f}/"
              f"{st1[1] / 1e6:.3f} M  e7m1 {st0[2]:.4f}/{st1[2]:.4f}"
              f"{'  ' + v['load_msg'] if v['load_msg'] else ''}", flush=True)

    def run(self):
        t_start = time.monotonic()
        vno = 0
        rnd = 0
        while True:
            warm = rnd == 0
            order = CELLS[rnd % 7:] + CELLS[:rnd % 7]
            ps = subprocess.run(["ps", "-eLo", "tid,psr,ni,pcpu,stat,comm"], capture_output=True, text=True)
            self.ps.write(f"=== round {rnd} {time.strftime('%H:%M:%S')}\n{ps.stdout}")
            for cell in order:
                self.visit(rnd, vno, cell, warm)
                vno += 1
            if warm:
                t_start = time.monotonic()
            rnd += 1
            if time.monotonic() - t_start >= self.minutes * 60:
                break
            if time.time() > self.deadline:
                print("STOP: study hard limit reached", flush=True)
                break

    def save(self):
        for name, rows in (("calls", self.calls), ("visits", self.visits)):
            if not rows:
                continue
            keys = []
            for r in rows:
                keys += [k for k in r if k not in keys]
            with open(os.path.join(HERE, f"x4v_{name}_{self.tag}.csv"), "w") as f:
                f.write(",".join(keys) + "\n")
                for r in rows:
                    f.write(",".join(str(r.get(k, "")) for k in keys) + "\n")
        self.ps.close()


def main(argv):
    tag = argv[0]
    deadline = float(argv[1]) if len(argv) > 1 else time.time() + 3600
    minutes = float(argv[2]) if len(argv) > 2 else SESSION_MIN   # 3rd argument: smoke tests only
    print(f"X4v session {tag} start {time.strftime('%Y-%m-%d %H:%M:%S %Z')} pid {os.getpid()} "
          f"minutes {minutes}", flush=True)
    S = Session(tag, deadline, minutes)
    rc = 0
    try:
        S.gates()
        S.run()
    except StopStudy as e:
        print(f"STOPPED: {e}", flush=True)
        rc = 3
    except Exception as e:  # noqa: BLE001  (a crash is not a correctness failure)
        import traceback
        traceback.print_exc()
        print(f"CRASH: {e!r}", flush=True)
        rc = 4
    finally:
        S.save()
    print(f"calls {len(S.calls)} visits {len(S.visits)}  end {time.strftime('%Y-%m-%d %H:%M:%S %Z')}")
    print(f"RESULT: {'PASS' if rc == 0 else 'FAIL'}", flush=True)
    return rc


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
