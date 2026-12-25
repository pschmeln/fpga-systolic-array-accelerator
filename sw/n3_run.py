"""N3, board side: both cores on both sides, with frozen programs only. Implements
results/n3/prediction_2026-12-25.txt; read that first.

    python3 n3_run.py gates                              G1, G2, G4, G5, G6 (no times printed)
    python3 n3_run.py session <tag> <deadline>           one session
    python3 n3_run.py session <tag> <deadline> smoke     2 rounds with DENSE NEON in the place
        of the array: tests this script and the analyzer without seeing an N3 array time

Root, PYNQ venv; normally started by n3_split/run_n3.sh.
    H*     overlapped host + array on one core, zero-skipping NEON on the other, at once
    NE NP  zero-skipping NEON on both cores (even / proportional split); N2T = N2's own
           two-thread version; O100 O1000 SS = one core alone, the other idle
Every program comes from N4's libn4.so or N2's lib_n2.so, the binaries of those records.
Writes n3_calls_<tag>.csv, one row per call.
"""
import csv
import ctypes
import os
import subprocess
import sys
import threading
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import n2_common as c  # noqa: E402
from n2_run import Stop, busy  # noqa: E402
from n4_common import POUT, make_sets  # noqa: E402
from n4_run import LIBN2_MD5, Board  # noqa: E402

LIBN4_MD5 = "6457ad4d771e0c35ec4e132ff7edd39a"
ROUNDS, NTEST, N, CORRECT = 8, 10000, 30000, 3 * 9801
SHIFT = 3337                                       # pass p starts at test image p * SHIFT
# Array share, fixed in the prediction (section 1): mode -> (batch, {array core: images})
SPLIT_H = {"H100": (100, {0: 17000, 1: 16000}), "H1000": (1000, {0: 16000, 1: 16000}),
           "H100p": (100, {0: 16700, 1: 16100})}
SPLIT_N = {"NE": 15000, "NP": 15300}               # images of core 0
ORDER, ALONE = ["H100", "NE", "H1000", "NP", "H100p", "N2T"], ["O100", "O1000", "SS"]
W = ("core", "prog", "M", "lo", "n", "start_ns", "end_ns", "c_ns", "cpu_ns")
COLS = (["session", "round", "warmup", "array_core", "pos", "mode", "n", "ns", "ms_per_image", "bit_exact",
         "poison", "correct", "split_ok", "foreign_jiffies", "t_s"] + [f"{k}_{w}" for w in "ab" for k in W])
path = lambda *p: os.path.join(HERE, *p)  # noqa: E731
clk = time.monotonic_ns
ROW = {"x": 784 * 4, "xq": 784, "acc1": 256, "a1q": 64, "acc2": 40, "scores": 40, "pred": 4}  # bytes per image


def plan(mode, a):
    """-> list of workers (core, program, batch, first image, images); a = array core"""
    if mode in SPLIT_H:
        M, share = SPLIT_H[mode][0], SPLIT_H[mode][1][a]
        return [(a, "O", M, 0, share), (1 - a, "S", 100, share, N - share)]
    if mode in SPLIT_N:
        k = SPLIT_N[mode]
        return [(0, "S", 100, 0, k), (1, "S", 100, k, N - k)]
    return {"O100": [(a, "O", 100, 0, N)], "O1000": [(a, "O", 1000, 0, N)], "SS": [(1 - a, "S", 100, 0, N)],
            "N2T": [(-1, "T", 1000, 0, N)]}[mode]


def covers(ranges, want):
    """G2: the ranges computed back from the pointers. Each entry: {buffer: first image}, images.
    True if they are the wanted ones, agree in every buffer and cover 0..N-1 once."""
    got = []
    for lo, n in ranges:
        if len(set(lo.values())) != 1:
            return False
        got.append((next(iter(lo.values())), n))
    pos = 0
    for lo, n in sorted(got):
        if lo != pos or n <= 0:
            return False
        pos += n
    return pos == N and got == [(p[3], p[4]) for p in want]


class Bench:
    def __init__(self, smoke=False):
        self.libc = ctypes.CDLL("libc.so.6")
        self.smoke = smoke
        self.b = b = Board()                       # G4 of N4: sources, overlay, data, golden, libn4.so
        from x1a_lean import md5
        from x4_chost import md5_nocr
        bad = [p for h, p in (ln.split() for ln in open(path("n3_manifest.txt")) if ln.strip() and ln[0] != "#")
               if md5_nocr(path(p)) != h]
        m4, m2 = md5(path("n4_overlap", "libn4.so")), md5(path("n2_skip", "lib_n2.so"))
        print(f"G4 N3 sources bad: {bad}; libn4.so {'=' if m4 == LIBN4_MD5 else 'NOT'} record; "
              f"lib_n2.so {'=' if m2 == LIBN2_MD5 else 'NOT'} record", flush=True)
        if bad or m4 != LIBN4_MD5 or m2 != LIBN2_MD5:
            raise Stop("G4 FAIL")
        self.lib = b.n4.lib
        self.T = c.SkipLib(path("n2_skip", "lib_n2.so"), b.d).lib
        idx = np.concatenate([np.roll(np.arange(NTEST), -SHIFT * p) for p in range(3)])
        self.x = np.empty((N, 784), np.float32)
        for i in range(0, N, 1000):
            self.x[i:i + 1000] = b.x[idx[i:i + 1000]]
        self.g = {t: np.ascontiguousarray(b.g[t][idx]) for t in c.TENSORS}
        self.y = b.d["y_test"][idx]
        self.sets = {M: make_sets(b.d, M, b.alloc) for M in (100, 1000)}
        b.x = b.g = None
        for k in [k for k in b.d if k == "x_test" or k.startswith("ref_")]:
            del b.d[k]
        self.o = c.outs(N)
        self.lat = [np.zeros((N // 100, 2), np.int64) for _ in range(2)]

    def dma(self, M):
        return [B for s in self.sets[M] for B in s]

    def poison(self, o):
        for t in c.TENSORS:
            o[t].fill(-1 if t == "pred" else c.P8 if t in ("xq", "a1q") else c.P32)

    def verify(self, o):
        """-> (images equal in all six tensors, poison left, correct classes)"""
        ok = left = 0
        for i in range(0, N, 5000):
            s = slice(i, i + 5000)
            a, p = c.check({t: o[t][s] for t in c.TENSORS}, {t: self.g[t][s] for t in c.TENSORS})
            ok, left = ok + a, left + p
        return ok, left, int((o["pred"] == self.y).sum())

    def run(self, workers, want=None, own=None, x_lo=None):
        """One whole call. want: the plan the split is checked against (default: workers).
        own: separate output arrays per worker (gates). x_lo: other input positions (controls)."""
        outs = own or [self.o] * len(workers)
        for o in {id(o): o for o in outs}.values():
            self.poison(o)
        jobs, ranges, used = [], [], []
        for i, (core, prog, M, lo, n) in enumerate(workers):
            run = "D" if self.smoke and prog == "O" else prog
            xl = lo if x_lo is None else x_lo[i]
            ptr = {"x": self.x.ctypes.data + xl * ROW["x"]}
            ptr.update({t: outs[i][t].ctypes.data + lo * ROW[t] for t in c.TENSORS})
            # computed back from what C gets
            ranges.append(({k: (p - (self.x if k == "x" else outs[i][k]).ctypes.data) / ROW[k]
                            for k, p in ptr.items()}, n))
            if xl < 0 or lo < 0 or xl + n > N or lo + n > N:
                raise RuntimeError("range outside the arrays")
            o6 = [ptr[t] for t in c.TENSORS]
            if run == "T":
                stg = np.zeros(6, np.int64)
                jobs.append((core, self.T.n2_run, (2, 0, ptr["x"], n, M, *o6, stg.ctypes.data)))
                continue
            arr = None
            if run == "O":
                used = self.dma(M)
                a4 = (type(used[0].struct()) * 4)(*[B.struct() for B in used])
                arr = ctypes.addressof(a4)
                for B in used:
                    B.outb[...] = POUT
            jobs.append((core, self.lib.n4_run, (ord(run), 0, arr, ptr["x"], n, M, *o6, None,
                                                 self.lat[i].ctypes.data)))
        res = [None] * len(jobs)

        def work(i):
            core, f, a = jobs[i]
            if core >= 0:
                os.sched_setaffinity(0, {core})    # this thread only
            c0, t0, p0 = self.libc.sched_getcpu(), clk(), time.thread_time_ns()
            ns = f(*a)
            p1, t1 = time.thread_time_ns(), clk()
            res[i] = (t0, t1, ns, p1 - p0, c0, self.libc.sched_getcpu())

        os.sched_setaffinity(0, {0, 1})
        j0, cpu0 = busy(0) + busy(1), time.process_time()
        if len(jobs) == 1 and jobs[0][0] < 0:      # N2's version starts its own threads
            t0 = clk()
            work(0)
            t1 = clk()
        else:
            th = [threading.Thread(target=work, args=(i,)) for i in range(len(jobs))]
            t0 = clk()                             # ---- whole call: start of the interval
            for t in th:
                t.start()
            for t in th:
                t.join()
            t1 = clk()                             # ---- end
        foreign = busy(0) + busy(1) - j0 - round((time.process_time() - cpu0) * 100)
        for i, r in enumerate(res):
            if r is None:
                raise RuntimeError("a worker thread failed")
            if r[2] < 0:
                raise RuntimeError(f"worker {i}: rc {r[2]}: {self.lib.x4_error().decode()}")
            if jobs[i][0] >= 0 and (r[4] != jobs[i][0] or r[5] != jobs[i][0]):
                raise Stop(f"G5 FAIL worker {i}: core {jobs[i][0]}, ran on {r[4]}/{r[5]}")
        dma = sum(int((B.outb == POUT).sum()) for B in used)
        info = [dict(core=w[0], prog=w[1], M=w[2], lo=w[3], n=w[4], start_ns=r[0] - t0, end_ns=r[1] - t0,
                     c_ns=int(r[2]), cpu_ns=r[3]) for w, r in zip(workers, res)]
        return dict(ns=t1 - t0, split=covers(ranges, want or workers), dma=dma, foreign=foreign, w=info)


def gates():
    B = Bench()
    allok = True

    def say(ok, text):
        nonlocal allok
        allok &= bool(ok)
        print(f"{text}  {'PASS' if ok else 'FAIL'}", flush=True)

    def full(r):
        ok, left, corr = B.verify(B.o)
        return ok == N and left + r["dma"] == 0 and corr == CORRECT and r["split"], ok, left + r["dma"], corr

    for a in (0, 1):
        for m in ORDER + ALONE:
            r = B.run(plan(m, a))
            good, ok, left, corr = full(r)
            say(good, f"G1 {m:5s} array core {a}: " + " + ".join(
                f"{w['prog']} core {w['core']} M={w['M']} [{w['lo']}, {w['lo'] + w['n']})" for w in r["w"])
                + f"  bit-exact {ok}/{N}  poison {left}  correct {corr}")
    own = [c.outs(N), c.outs(N)]

    def written(ws, **k):
        """each worker into its own arrays -> images written 0 times, more than once"""
        B.run(ws, own=own[:len(ws)], **k)
        cnt = sum((o["pred"] != -1).astype(int) for o in own[:len(ws)])
        cx = sum((o["xq"] != c.P8).all(axis=1).astype(int) for o in own[:len(ws)])
        assert np.array_equal(cnt, cx)
        return int((cnt == 0).sum()), int((cnt > 1).sum())

    for a in (0, 1):
        for m in list(SPLIT_H) + list(SPLIT_N):
            z, d = written(plan(m, a))
            say(z == 0 and d == 0, f"G2 {m:5s} array core {a}: images never written {z}, written twice {d}")

    want = plan("H100", 0)
    A, S = want
    ctl = [("c1 missing: second range 100 late", [A, S[:3] + (S[3] + 100, S[4] - 100)], None),
           ("c2 doubled: second range starts 100 early", [A, S[:3] + (S[3] - 100, S[4] + 100)], None),
           ("c3 shifted: whole second range 100 early", [A, S[:3] + (S[3] - 100, S[4])], None),
           ("c4 swapped inputs", want, [S[4], 0]),
           ("c5 second input one pass away", want, [0, S[3] - NTEST]),
           ("c6 second worker never runs", [A], None)]
    for name, ws, xl in ctl:
        r = B.run(ws, want=want, x_lo=xl)
        ok, left, corr = B.verify(B.o)
        z, d = written(ws, want=want, x_lo=xl)
        by = [t for t, v in (("golden", ok != N), ("poison", left > 0), ("pointer check", not r["split"]),
                             ("write count", z + d > 0)) if v]
        need = {"c1": "poison", "c2": "pointer check", "c3": "poison", "c4": "golden", "c5": "golden",
                "c6": "poison"}[name[:2]]
        say(need in by, f"G6 {name}: wrong images {N - ok}, never written {z}, twice {d}; "
                        f"{'CAUGHT by ' + ', '.join(by) if by else 'NOT CAUGHT'}")
    say(full(B.run(want))[0], "G1 H100 again after the controls")
    print("RESULT: " + ("PASS" if allok else "FAIL"))
    return 0 if allok else 3


class Session:
    def __init__(self, tag, deadline, smoke):
        self.tag, self.deadline, self.smoke, self.calls = tag, deadline, smoke, 0
        self.f = open(path(f"n3_calls_{tag}.csv"), "w", newline="")
        self.w = csv.DictWriter(self.f, COLS, restval="", lineterminator="\n")
        self.w.writeheader()

    def call(self, ctx, mode, pos):
        r = self.B.run(plan(mode, ctx["array_core"]))
        ok, left, corr = self.B.verify(self.B.o)
        row = dict(ctx, pos=pos, mode=mode, n=N, ns=r["ns"], ms_per_image=f"{r['ns'] / 1e6 / N:.7f}", bit_exact=ok,
                   poison=left + r["dma"], correct=corr, split_ok=int(r["split"]), foreign_jiffies=r["foreign"],
                   t_s=f"{time.monotonic():.3f}")
        for k, w in zip("ab", r["w"]):
            row.update({f"{n}_{k}": w[n] for n in W})
        self.w.writerow(row)
        self.calls += 1
        if ok != N or left or r["dma"] or corr != CORRECT or not r["split"]:
            self.f.flush()
            raise Stop(f"G3 FAIL {mode}: {ok}/{N} poison {left} dma {r['dma']} correct {corr} split {r['split']}")

    def run(self):
        self.B = Bench(self.smoke)
        for rnd in range(2 if self.smoke else ROUNDS + 1):
            t0 = time.time()
            for a in ((0, 1) if (rnd // 2) % 2 == 0 else (1, 0)):
                ctx = dict(session=self.tag, round=rnd, warmup=int(rnd == 0), array_core=a)
                half = ORDER[::-1] if rnd % 2 else ORDER
                for pos, m in enumerate(half + half[::-1] + (ALONE[::-1] if rnd % 2 else ALONE)):
                    self.call(ctx, m, pos)
            self.f.flush()
            print(f"{self.tag} round {rnd}{' (warm-up)' if rnd == 0 else ''} {time.time() - t0:.0f} s "
                  f"calls {self.calls} all bit-exact", flush=True)
            if time.time() > self.deadline:
                raise RuntimeError("hard limit reached")


def session(tag, deadline, smoke):
    print(f"N3 session {tag} start {time.strftime('%Y-%m-%d %H:%M:%S %Z')} pid {os.getpid()}"
          f"{'  SMOKE: dense NEON in the place of the array' if smoke else ''}", flush=True)
    s = Session(tag, deadline, smoke)
    rc = 0
    try:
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
    print(subprocess.run(["free", "-m"], capture_output=True, text=True).stdout)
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
