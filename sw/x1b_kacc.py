"""X1b, board side: k-tile accumulation in the fabric, measured against X1a.

Same board, same Python/PYNQ on the A9, same network, same lean driver style
as X1a (sw/x1a_lean.py). What changes is the overlay (overlays/x1b: the
wrapper has a KT register and an on-chip accumulator) and, as a consequence,
how many jobs the driver runs:

  X1a (the "before", run unmodified on THIS overlay with KT = 1)
      800 jobs per batch: one per 8x8 weight tile (L1 98 x 8, L2 8 x 2)
      output buffer holds every tile's int32 result; the A9 sums the k-tiles
  X1b (this file)
      10 jobs per batch: one per 8-column output block (L1 8, L2 2); each job
      streams all KT tiles of its column block (KT = 98 for L1, 8 for L2)
      and the fabric adds them; the output buffer holds only the final sums,
      so the A9 just re-orders (Ct, M, 8) -> (M, C)

The input buffer is byte-for-byte the X1a layout ((Ct, Kt, N+M, N) int8), so
the activation fill and the flush do the same work. Job c is the contiguous
slice [c] of it: Kt*(N+M)*N bytes in one DMA transfer.

Modes, interleaved repeat by repeat on the same images (E5/X1a method):
  x1a          X1a lean driver (x1a_lean.LeanMLP, unmodified), no timers
  x1a_timed    the same with X1a's batch-level timestamps
  x1b          the X1b driver, no timers: the X1b end-to-end of record
  x1b_timed    the same code with the same timestamps (stage names as X1a;
               "*_ksum" is now only the re-order, no sum)
  x1b_counted  + per-job reads and checks of STATUS, MM2S DMASR, S2MM length,
               CYC_ADV = KT*(M+14) and the counter identity
               CYC_TOTAL = KT*N + ADV + IN_WAIT + OUT_WAIT + 3M + KT
Every image of every repeat, every mode, is checked bit-exact (xq, acc1, a1q,
acc2, scores, class) against the golden model on the board and the PC golden
tensors. Then all 10,000 test images under X1b:
  all10k_M100   x1b_counted + every job's (M, 8) result vs
                golden_model.matmul_int8 over the full K
  all10k_M1000  x1b (no counters)
both must be 10,000/10,000 bit-exact, 98.01 %, scores SHA-256 = X1a's.

Checks are split as worker guideline v3 asks (results/x1b/prediction_*.txt):
  CORRECTNESS   bit-exact everywhere, accuracy, counter identity, CYC_ADV,
                STATUS/DMA/length. Any failure: RESULT FAIL, exit 1.
  EXPECTATIONS  waits (IN_WAIT + OUT_WAIT) < 15 % of the array cycles;
                X1a on this overlay within 10 % of the X1a record. Reported
                one by one; they do not change RESULT.

Needs, in the same folder on the board:
  accel.bit, accel.hwh (overlays/x1b), e4_data.npz (python/e4_export.py),
  e3d_mlp.py, e5_timing.py, x1a_lean.py (sw/), golden_model.py, quantize.py,
  data.py
Run:   sudo python3 x1b_kacc.py          (or %run x1b_kacc.py in Jupyter)
       sudo python3 x1b_kacc.py quick    (2 timed repeats, first 1,000 images)
Writes x1b_env.txt, x1b_calib.csv, x1b_reps.csv, x1b_summary.csv,
       x1b_jobs_M<M>.csv, x1b_10k_runs.csv, x1b_10k_images.csv.
"""
import hashlib
import os
import sys
import time

import numpy as np
import pynq
from pynq import allocate
from pynq.ps import Clocks

HERE = os.path.dirname(os.path.abspath(globals().get("__file__", "./x")))
sys.path.insert(0, HERE)
from e3d_mlp import (B, CTRL, CYC_ADV, CYC_TOTAL, IN_WAIT, INFO,  # noqa: E402
                     INFO_EXPECTED, MM2S_DMASR, MREG, N, OUT_WAIT, S2MM_DMASR,
                     S2MM_LENGTH, STATUS, TENSORS, Fabric, compare,
                     golden_on_board)
from e5_timing import environment, stats  # noqa: E402
from golden_model import matmul_int8      # noqa: E402
from x1a_lean import (CACHEABLE, GROUP, MM2S_LEN, MM2S_SA, POLL_LIMIT,  # noqa: E402
                      S2MM_DA, SR_ERR, SR_IDLE, STAGES, LeanFabric, LeanMLP,
                      md5)

KT_REG, MMAX_REG = 0x20, 0x24          # X1b wrapper registers
M_MAX_EXPECTED = 1024
CONFIGS = [(1, 10), (100, 100), (1000, 1000)]   # same as E5 / X1a
REPS, WARMUP = 7, 1
MODES = ("x1a", "x1a_timed", "x1b", "x1b_timed", "x1b_counted")
EXPECTED_CORRECT = 9801
SHA_X1A = "14c48cfdac2a5d3f"          # scores SHA-256 (16) of X1a's 10k runs
X1A_RECORD = {1: 11.449, 100: 0.5626, 1000: 0.4896}   # ms/image, results/x1a
WAIT_LIMIT = 0.15                      # expectation: waits < 15 % of cycles
clk = time.perf_counter_ns


def job_cycles(M, kt):
    """Predicted CYC_TOTAL of one job without waits."""
    return (kt - 1) * (M + 3 * N - 1) + 3 * N - 1 + B * M


# ---------------------------------------------------------------------------
class KBufs:
    """Buffers for one layer at one batch size. Input: (Ct, Kt, N+M, N) int8,
    the X1a layout; job c = inb[c], all Kt passes of column block c. Output:
    (Ct, M, N) int32, the finished sums (Kt times smaller than X1a's)."""

    def __init__(self, W, M):
        K, C = W.shape
        self.K, self.C, self.M = K, C, M
        self.Kt, self.Ct = -(-K // N), -(-C // N)
        if self.Kt > 1 and M > M_MAX_EXPECTED:
            raise ValueError(f"M={M} > M_MAX={M_MAX_EXPECTED} with KT={self.Kt}")
        Wp = np.zeros((self.Kt * N, self.Ct * N), np.int8)
        Wp[:K, :C] = W
        self.Wp = Wp
        self.inb = allocate(shape=(self.Ct, self.Kt, N + M, N), dtype=np.int8,
                            cacheable=CACHEABLE)
        self.outb = allocate(shape=(self.Ct, M, N), dtype=np.int32, cacheable=CACHEABLE)
        in4 = np.asarray(self.inb)
        tiles = Wp.reshape(self.Kt, N, self.Ct, N).transpose(2, 0, 1, 3)  # (Ct,Kt,k,c)
        in4[:, :, :N, :] = tiles[:, :, ::-1, :]          # np.flipud of every tile
        in4[:, :, N:, :] = 0
        np.asarray(self.outb)[:] = 0
        self.inb.flush()
        self.outb.flush()
        self.act = in4[:, :, N:, :]                      # (Ct, Kt, M, 8) view
        self.out3 = np.asarray(self.outb)                # (Ct, M, 8)
        pin, pout = self.inb.physical_address, self.outb.physical_address
        self.in_len = self.Kt * (N + M) * N
        self.out_len = M * N * 4
        self.addrs = [(pout + c * self.out_len, pin + c * self.in_len)
                      for c in range(self.Ct)]

    def free(self):
        self.inb.freebuffer()
        self.outb.freebuffer()


class KFabric:
    """The X1b driver: same register access as X1a's LeanFabric (memoryviews
    of PYNQ's mmap'd arrays), plus the KT register."""

    def __init__(self, fab):
        self.fab = fab
        # e3d's Fabric maps only 0x20 bytes of wrapper registers; KT/MMAX sit
        # at 0x20/0x24, so map 0x40.
        self.mmio = pynq.MMIO(fab.ol.ip_dict["systolic"]["phys_addr"], 0x40)
        self.wr = memoryview(self.mmio.array).cast("B").cast("I")
        self.dr = memoryview(fab.dregs.array).cast("B").cast("I")
        self.bufs = {}
        self.jobs = []        # counted: (M, kt, cyc, adv, in_w, out_w)
        self.polls = 0
        self.counted = False
        self.check_tiles = False

    def set_kt(self, kt):
        self.wr[KT_REG >> 2] = kt

    def layer(self, name, W, M):
        key = (name, M)
        if key not in self.bufs:
            self.bufs[key] = KBufs(W, M)
        return self.bufs[key]

    def free(self):
        for L in self.bufs.values():
            L.free()
        self.bufs = {}

    def run_jobs(self, L, M):
        wr, dr = self.wr, self.dr
        i_sa, i_ml, i_da, i_sl = MM2S_SA >> 2, MM2S_LEN >> 2, S2MM_DA >> 2, S2MM_LENGTH >> 2
        i_ssr, i_msr, i_ctrl = S2MM_DMASR >> 2, MM2S_DMASR >> 2, CTRL >> 2
        olen, ilen, kt = L.out_len, L.in_len, L.Kt
        counted = self.counted
        wr[MREG >> 2] = M                    # once per layer per batch
        wr[KT_REG >> 2] = kt
        polls = 0
        for da, sa in L.addrs:
            dr[i_da] = da                    # arm S2MM (finished sums)
            dr[i_sl] = olen
            dr[i_sa] = sa                    # start MM2S (all Kt passes)
            dr[i_ml] = ilen
            wr[i_ctrl] = 1                   # START
            p = 0
            while True:
                p += 1
                s = int(dr[i_ssr])
                if s & SR_IDLE:
                    break
                if s & SR_ERR or p > POLL_LIMIT:
                    raise RuntimeError(f"S2MM_DMASR {s:#x} after {p} polls (M={M}, KT={kt})")
            polls += p
            if counted:
                st, cyc, adv = int(wr[STATUS >> 2]), int(wr[CYC_TOTAL >> 2]), int(wr[CYC_ADV >> 2])
                iw, ow = int(wr[IN_WAIT >> 2]), int(wr[OUT_WAIT >> 2])
                msr, ln = int(dr[i_msr]), int(dr[i_sl])
                bad = []
                if st != 0x1:
                    bad.append(f"STATUS {st:#x}")
                if (msr & (SR_IDLE | SR_ERR)) != SR_IDLE:
                    bad.append(f"MM2S_DMASR {msr:#x}")
                if ln != olen:
                    bad.append(f"S2MM_LENGTH {ln} want {olen}")
                if adv != kt * (M + 2 * N - 2):
                    bad.append(f"CYC_ADV {adv} want {kt * (M + 2 * N - 2)}")
                if cyc != kt * N + adv + iw + ow + (B - 1) * M + kt:
                    bad.append(f"identity: CYC_TOTAL {cyc} adv {adv} in_w {iw} out_w {ow}")
                if bad:
                    raise RuntimeError("job check failed: " + "; ".join(bad))
                self.jobs.append((M, kt, cyc, adv, iw, ow))
        err = (int(dr[i_msr]) | int(dr[i_ssr])) & SR_ERR
        if err:
            raise RuntimeError(f"DMA error bits {err:#x} after the batch")
        self.polls += polls

    def matmul(self, name, A, W, rec=None):
        """(M, K) int8 @ (K, C) int8 -> (M, C) int64, Ct jobs of Kt passes."""
        M = A.shape[0]
        L = self.layer(name, W, M)
        t0 = clk() if rec is not None else 0
        if A.shape[1] != L.Kt * N:
            Ap = np.zeros((M, L.Kt * N), np.int8)
            Ap[:, :A.shape[1]] = A
            A = Ap
        L.act[...] = A.reshape(M, L.Kt, N).transpose(1, 0, 2)   # same as X1a
        if rec is not None:
            t1 = clk()
        L.inb.flush()
        if rec is not None:
            t2 = clk()
        self.run_jobs(L, M)
        if rec is not None:
            t3 = clk()
        L.outb.invalidate()
        if rec is not None:
            t4 = clk()
        if self.check_tiles:
            for c in range(L.Ct):
                want = matmul_int8(A, L.Wp[:, c * N:(c + 1) * N])   # full K
                if not np.array_equal(L.out3[c], want):
                    raise RuntimeError(f"job c={c} != matmul_int8 over K={A.shape[1]}")
        # No k-tile sum any more: only the re-order (Ct, M, 8) -> (M, C).
        out = L.out3.transpose(1, 0, 2).reshape(M, L.Ct * N)[:, :L.C].astype(np.int64)
        if rec is not None:
            t5 = clk()
            rec[name + "_fill"] += t1 - t0
            rec[name + "_flush"] += t2 - t1
            rec[name + "_jobs"] += t3 - t2
            rec[name + "_invalidate"] += t4 - t3
            rec[name + "_ksum"] += t5 - t4
        return out


# ---------------------------------------------------------------------------
def calibrate(kf, d):
    rows = []

    def bench(name, fn, n):
        ts = np.empty(n, np.int64)
        for i in range(n):
            a = clk()
            fn()
            ts[i] = clk() - a
        rows.append((name, n, np.median(ts) / 1e3, np.percentile(ts, 5) / 1e3,
                     np.percentile(ts, 95) / 1e3))

    ts = np.empty(100000, np.int64)
    for i in range(100000):
        ts[i] = clk()
    dd = np.diff(ts)
    rows.append(("timer_back_to_back", len(dd), np.median(dd) / 1e3,
                 np.percentile(dd, 5) / 1e3, np.percentile(dd, 95) / 1e3))
    for M in (1, 100, 1000):
        for name, W in (("l1", d["W1q"]), ("l2", d["W2q"])):
            L = kf.layer(name, W, M)
            kb_in, kb_out = L.inb.nbytes // 1024, L.outb.nbytes // 1024
            reps = 200 if M < 1000 else 50
            bench(f"flush_{name}_in_M{M}_{kb_in}KB", L.inb.flush, reps)
            bench(f"invalidate_{name}_out_M{M}_{kb_out}KB", L.outb.invalidate, reps)
    return rows


def run_batches(mode, x, M, mlp_a, mlp_b, kf, rec):
    hw = {t: [] for t in TENSORS}
    wall = 0
    for s in range(0, len(x), M):
        xb = x[s:s + M]
        if mode.startswith("x1a"):
            kf.set_kt(1)                     # X1a jobs are single-pass (untimed)
        ta = clk()
        if mode == "x1a":
            out = mlp_a.forward(xb)
        elif mode == "x1a_timed":
            out = mlp_a.forward(xb, rec)
        elif mode == "x1b_timed":
            out = mlp_b.forward(xb, rec)
        else:
            out = mlp_b.forward(xb)
        wall += clk() - ta
        for t in TENSORS:
            hw[t].append(out[t])
    return {t: np.concatenate(v) for t, v in hw.items()}, wall


def main(argv=()):
    quick = "quick" in argv
    reps = 2 if quick else REPS
    print(f"X1b start {time.strftime('%Y-%m-%d %H:%M:%S %Z')}  reps {reps}  warmup {WARMUP}")
    for fn in ("accel.bit", "accel.hwh", "e4_data.npz", "e3d_mlp.py", "e5_timing.py",
               "x1a_lean.py", "x1b_kacc.py", "golden_model.py", "quantize.py", "data.py"):
        print(f"md5 {md5(os.path.join(HERE, fn))}  {fn}")
    d = dict(np.load(os.path.join(HERE, "e4_data.npz")))
    fab = Fabric(os.path.join(HERE, "accel.bit"))
    fab.check_tiles = False
    kf = KFabric(fab)
    lean = LeanFabric(fab)                   # X1a driver, unmodified
    fclk, info = Clocks.fclk0_mhz, fab.acc.read(INFO)
    mmax = int(kf.wr[MMAX_REG >> 2])
    env = environment()
    for ln in env:
        print("ENV " + ln)
    print(f"ENV wrapper INFO {info:#010x}  MMAX {mmax}  KT after load {int(kf.wr[KT_REG >> 2])}")
    with open(os.path.join(HERE, "x1b_env.txt"), "w") as f:
        f.write("\n".join(env) + f"\nwrapper INFO {info:#010x} MMAX {mmax}\n")
    if abs(fclk - 100.0) > 1e-3 or info != INFO_EXPECTED or mmax != M_MAX_EXPECTED:
        print("RESULT: FAIL  wrong clock or wrong design loaded (need the X1b overlay); nothing run")
        return 1
    mlp_a = LeanMLP(lean, d)
    mlp_b = LeanMLP(kf, d)                   # same network code, X1b matmul
    gold = golden_on_board(d)
    globals().update(fab=fab, kf=kf, lean=lean, mlp_a=mlp_a, mlp_b=mlp_b, data=d)

    cal = calibrate(kf, d)
    with open(os.path.join(HERE, "x1b_calib.csv"), "w") as f:
        f.write("item,n,median_us,p5_us,p95_us\n")
        for r in cal:
            f.write(f"{r[0]},{r[1]},{r[2]:.3f},{r[3]:.3f},{r[4]:.3f}\n")
            print(f"CAL {r[0]:<34} n={r[1]:<6} median {r[2]:10.3f} us  "
                  f"p5 {r[3]:10.3f}  p95 {r[4]:10.3f}", flush=True)

    n_img = 1000 if quick else len(d["y_test"])
    t0 = time.perf_counter()
    gb_all = {t: [] for t in TENSORS}
    for s in range(0, n_img, 1000):
        out = gold(d["x_test"][s:s + 1000])
        for t in TENSORS:
            gb_all[t].append(out[t])
    gb_all = {t: np.concatenate(v) for t, v in gb_all.items()}
    print(f"golden on the board, images 0-{n_img - 1}: {time.perf_counter() - t0:.1f} s "
          f"(not timed)", flush=True)

    rep_hdr = ("M,mode,rep,warmup,images,batches,wall_s,ms_per_image,bit_exact_images,"
               "jobs_counted,fabric_cycles,predicted_cycles,in_wait_sum,out_wait_sum,"
               + ",".join(f"{s}_ms" for s in STAGES)
               + ",timer_calls,stage_sum_ms,residual_ms,polls_per_job")
    cols = rep_hdr.split(",")
    rep_rows, summary_rows = [], []
    n_bad = 0                                # correctness failures
    expect = []                              # (name, ok, detail)
    for M, n in CONFIGS:
        if quick and M == 1000:
            n = 1000
        per_mode = {m: [] for m in MODES}
        last_counted = None
        for r in range(WARMUP + reps):
            idx = np.arange(r * n, (r + 1) * n) % n_img
            x = d["x_test"][idx]
            pc = {t: d[f"ref_test_{t}"][idx] for t in TENSORS}
            gb = {t: gb_all[t][idx] for t in TENSORS}
            for mode in MODES:
                kf.counted = mode == "x1b_counted"
                kf.jobs, kf.polls, lean.polls = [], 0, 0
                rec = {s: 0 for s in STAGES}
                try:
                    hw, wall = run_batches(mode, x, M, mlp_a, mlp_b, kf, rec)
                except (TimeoutError, RuntimeError, OverflowError) as e:
                    print(f"STOP M={M} {mode} rep {r}: {e}")
                    print("RESULT: FAIL (stopped; no reset/reboot)")
                    return 2
                fails, ok = compare(hw, gb, pc)
                nb = -(-n // M)
                good = not fails and bool(ok.all())
                row = [M, mode, r, int(r < WARMUP), n, nb, wall / 1e9, wall / 1e6 / n,
                       int(ok.sum())]
                if mode == "x1b_counted":
                    jobs = kf.jobs
                    cyc = sum(j[2] for j in jobs)
                    pcyc = sum(job_cycles(j[0], j[1]) for j in jobs)
                    iw, ow = sum(j[4] for j in jobs), sum(j[5] for j in jobs)
                    good &= len(jobs) == 10 * nb and cyc == pcyc + iw + ow
                    row += [len(jobs), cyc, pcyc, iw, ow]
                    if r >= WARMUP:
                        last_counted = jobs
                else:
                    row += ["", "", "", "", ""]
                if mode.endswith("_timed"):
                    st = [rec[s] / 1e6 for s in STAGES]
                    calls = nb * (2 + 6 + 2 * 6)
                    ssum = sum(st)
                    row += st + [calls, ssum, wall / 1e6 - ssum]
                else:
                    row += [""] * (len(STAGES) + 3)
                njobs = (800 if mode.startswith("x1a") else 10) * nb
                row.append((lean.polls if mode.startswith("x1a") else kf.polls) / njobs)
                n_bad += not good
                if not good:
                    print(f"  CHECK FAIL M={M} {mode} rep {r}: {fails}")
                rep_rows.append(row)
                if r >= WARMUP:
                    per_mode[mode].append(row)
                print(f"  M={M:<5} {mode:<12} rep {r}{' (warm-up)' if r < WARMUP else ''}: "
                      f"{wall / 1e6 / n:10.4f} ms/image  bit-exact {int(ok.sum())}/{n}  "
                      f"{'ok' if good else 'FAIL'}", flush=True)

        med = {m: np.median([row[cols.index("ms_per_image")] for row in per_mode[m]])
               for m in MODES}

        def add(item, group, vals_ms_total, ref):
            v = np.asarray(vals_ms_total, float) / n
            m_, lo, hi, q1, q3 = stats(v)
            summary_rows.append((M, item, group, m_, lo, hi, q1, q3,
                                 100 * m_ / med[ref], len(v)))

        for m in MODES:
            add(f"end_to_end_{m}", "total",
                [row[cols.index("wall_s")] * 1e3 for row in per_mode[m]],
                "x1a_timed" if m.startswith("x1a") else "x1b_timed")
        for drv in ("x1a", "x1b"):
            T = per_mode[f"{drv}_timed"]
            for s in STAGES:
                add(f"{drv}:{s}", GROUP.get(s, "job_loop"),
                    [row[cols.index(f"{s}_ms")] for row in T], f"{drv}_timed")
            add(f"{drv}:residual", "python_glue",
                [row[cols.index("residual_ms")] for row in T], f"{drv}_timed")
        # X1b array time from its counters (same images, same buffers)
        C_ = per_mode["x1b_counted"]
        T = per_mode["x1b_timed"]
        fab_ms = [row[cols.index("fabric_cycles")] / (fclk * 1e3) for row in C_]
        jobs_ms = [row[cols.index("l1_jobs_ms")] + row[cols.index("l2_jobs_ms")] for row in T]
        add("x1b:fabric", "array_hw", fab_ms, "x1b_timed")
        add("x1b:jobs_minus_fabric", "control_sw",
            [j - f for j, f in zip(jobs_ms, fab_ms)], "x1b_timed")
        add("x1b:wait_cycles_ms", "info",
            [(row[cols.index("in_wait_sum")] + row[cols.index("out_wait_sum")]) / (fclk * 1e3)
             for row in C_], "x1b_timed")
        gain = 100 * (1 - med["x1b"] / med["x1a"])
        print(f"M={M}: x1a {med['x1a']:.4f}  x1b {med['x1b']:.4f} ms/image  "
              f"speed-up {med['x1a'] / med['x1b']:.2f}x  gain {gain:.1f} %  "
              f"(x1b_timed {med['x1b_timed']:.4f}, x1b_counted {med['x1b_counted']:.4f})",
              flush=True)
        # expectations
        cyc_all = sum(row[cols.index("fabric_cycles")] for row in C_)
        w_all = sum(row[cols.index("in_wait_sum")] + row[cols.index("out_wait_sum")] for row in C_)
        expect.append((f"M={M} waits < {100 * WAIT_LIMIT:.0f} % of array cycles",
                       w_all < WAIT_LIMIT * cyc_all,
                       f"{w_all} of {cyc_all} cycles = {100 * w_all / cyc_all:.3f} %"))
        dev = med["x1a"] / X1A_RECORD[M] - 1
        expect.append((f"M={M} X1a on this overlay within 10 % of the X1a record",
                       abs(dev) <= 0.10, f"{med['x1a']:.4f} vs {X1A_RECORD[M]} ms ({100 * dev:+.1f} %)"))
        with open(os.path.join(HERE, f"x1b_jobs_M{M}.csv"), "w") as f:
            f.write("job,M,kt,cyc_total,cyc_adv,in_wait,out_wait,predicted_no_wait\n")
            for k, j in enumerate(last_counted):
                f.write(f"{k}," + ",".join(str(int(v)) for v in j)
                        + f",{job_cycles(j[0], j[1])}\n")

    with open(os.path.join(HERE, "x1b_reps.csv"), "w") as f:
        f.write(rep_hdr + "\n")
        for row in rep_rows:
            f.write(",".join(f"{v:.6f}" if isinstance(v, (float, np.floating)) else str(v)
                             for v in row) + "\n")
    with open(os.path.join(HERE, "x1b_summary.csv"), "w") as f:
        f.write("M,item,group,median_ms_per_image,min,max,q1,q3,"
                "pct_of_own_timed_end_to_end,n_reps\n")
        for s in summary_rows:
            f.write(f"{s[0]},{s[1]},{s[2]}," + ",".join(f"{v:.6f}" for v in s[3:9])
                    + f",{s[9]}\n")
    for s in summary_rows:
        print(f"SUMMARY {s[0]},{s[1]},{s[2]},{s[3]:.5f},{s[8]:.2f}")

    # --- all test images under X1b -------------------------------------------
    idx = np.arange(n_img)
    x_all, y_all = d["x_test"][idx], d["y_test"][idx]
    pc = {t: d[f"ref_test_{t}"][idx] for t in TENSORS}
    hdr10 = ("run,images,M,mode,tile_check,jobs_counted,jobs_no_wait,in_wait_sum,out_wait_sum,"
             "img_bit_exact,top1_agree,correct,accuracy_pct,scores_sha256_16,wall_s,"
             "ms_per_image,result")
    rows10, img_ok = [], {}
    for name, M, counted, tchk in (("all10k_M100", 100, True, True),
                                   ("all10k_M1000", 1000, False, False)):
        kf.counted, kf.check_tiles = counted, tchk
        kf.jobs = []
        try:
            hw, wall = run_batches("x1b", x_all, M, mlp_a, mlp_b, kf, None)
        except (TimeoutError, RuntimeError, OverflowError) as e:
            print(f"STOP {name}: {e}")
            print("RESULT: FAIL (stopped; no reset/reboot)")
            return 2
        fails, ok = compare(hw, gb_all, pc)
        agree = int((hw["pred"] == gb_all["pred"]).sum())
        correct = int((hw["pred"] == y_all).sum())
        jobs = kf.jobs
        nowait = sum(1 for j in jobs if j[2] == job_cycles(j[0], j[1]))
        iw, ow = sum(j[4] for j in jobs), sum(j[5] for j in jobs)
        nb = -(-n_img // M)
        sha = hashlib.sha256(np.ascontiguousarray(hw["scores"], np.int64)
                             .tobytes()).hexdigest()[:16]
        want = EXPECTED_CORRECT if not quick else correct
        good = (not fails and ok.all() and agree == n_img and correct == want
                and (quick or sha == SHA_X1A)
                and (not counted or len(jobs) == 10 * nb))
        n_bad += not good
        if counted:
            cyc_all = sum(j[2] for j in jobs)
            expect.append((f"{name} waits < {100 * WAIT_LIMIT:.0f} % of array cycles",
                           iw + ow < WAIT_LIMIT * cyc_all,
                           f"{iw + ow} of {cyc_all} = {100 * (iw + ow) / cyc_all:.3f} %; "
                           f"jobs without waits {nowait}/{len(jobs)}"))
        row = (f"{name},{n_img},{M},{'x1b_counted' if counted else 'x1b'},{int(tchk)},"
               f"{len(jobs)},{nowait},{iw},{ow},{int(ok.sum())}/{n_img},{agree}/{n_img},"
               f"{correct},{100 * correct / n_img:.2f},{sha},{wall / 1e9:.3f},"
               f"{wall / 1e6 / n_img:.4f},{'PASS' if good else 'FAIL ' + str(fails).replace(',', ';')}")
        rows10.append(row)
        img_ok[name] = (ok, hw["pred"])
        print("CSV10 " + row, flush=True)
    kf.counted = kf.check_tiles = False
    kf.set_kt(1)                             # leave the overlay in its reset state
    with open(os.path.join(HERE, "x1b_10k_runs.csv"), "w") as f:
        f.write(hdr10 + "\n" + "\n".join(rows10) + "\n")
    with open(os.path.join(HERE, "x1b_10k_images.csv"), "w") as f:
        f.write("index,label,golden_pred,pred_M100,bit_exact_M100,pred_M1000,bit_exact_M1000\n")
        a, b = img_ok["all10k_M100"], img_ok["all10k_M1000"]
        for i in range(n_img):
            f.write(f"{i},{int(y_all[i])},{int(gb_all['pred'][i])},{int(a[1][i])},"
                    f"{int(a[0][i])},{int(b[1][i])},{int(b[0][i])}\n")
    print("EXPECTATIONS (do not change RESULT; see the prediction file):")
    for nm, okk, det in expect:
        print(f"  {'PASS' if okk else 'FAIL'}  {nm}: {det}")
    print(f"expectations failed: {sum(1 for e in expect if not e[1])} of {len(expect)}")
    print(f"correctness checks failed: {n_bad}   end {time.strftime('%Y-%m-%d %H:%M:%S %Z')}")
    print(f"RESULT: {'PASS' if n_bad == 0 else 'FAIL'}")
    lean.free()
    kf.free()
    fab.free()
    return 0 if n_bad == 0 else 1


if __name__ == "__main__":
    rc = main(sys.argv[1:])
    if "ipykernel" not in sys.modules:
        sys.exit(rc)
