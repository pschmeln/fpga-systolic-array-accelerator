"""E5, board side: where the time goes, per stage, for the MNIST MLP on the board.

Runs the E4 workload (the E3d driver, the E3b overlay, MNIST test images) and
splits the wall time per image into stages:

  per DMA job (800 jobs per batch, whatever the batch size M):
    copy_in        weights + activations into the DMA input buffer (NumPy)
    flush_in       cache flush of the input buffer (XRT bo.sync)
    sentinel_out   fill the output buffer with a sentinel + flush it
    mreg_write     write M into the wrapper
    s2mm_program   recvchannel.transfer(): program the S2MM (DMA out) channel
    mm2s_program   sendchannel.transfer(): program the MM2S (DMA in) channel;
                   PYNQ flushes the input buffer again inside this call
    start_write    write START into the wrapper
    poll_wait      poll STATUS and both DMA idle bits until all done; the
                   fabric runs inside start_write + poll_wait (reported as
                   fabric + start_poll_minus_fabric)
    invalidate     cache invalidate of the output buffer
    copy_out       copy the result rows out of the DMA buffer (NumPy)
    readback       read STATUS, 4 counters, 2 DMA status + S2MM length; checks
  per job, in matmul (ARM):
    slice          contiguous copy of one 8-column activation slice
    ksum           add the returned 8x8-tile result into the int64 sums
  per batch (ARM):
    quantize       float image -> int8
    pad            zero-pad K and C to multiples of 8 (both layers)
    l1_post        L1 bias add, int32 check, ReLU, requantize, clip
    l2_post        L2 bias add, int32 check, requantize, argmax
  from the hardware counters (not a timer):
    fabric         sum of CYC_TOTAL / FCLK0 over the batch's jobs
                   (split by the counter identity CYC_TOTAL = N + CYC_ADV +
                   waits + (B-1)M + 1 into weight-in beats, array steps,
                   extra output beats, waits)
  residual         instrumented end-to-end minus the sum of the timed stages:
                   Python glue (loops, calls, the timers themselves)

Same code path: the timed functions below perform the same operations as
e3d_mlp.Fabric.tile / Fabric.matmul / BoardMLP.forward, in the same order, on
the same Fabric object and DMA buffers, with timestamps in between. Two proofs
are run, not assumed: (1) every image of every timed repeat is checked
bit-exact on xq, acc1, a1q, acc2, scores and class against the golden model run
on this board and against the PC golden tensors; (2) the unmodified E3d driver
(BoardMLP.forward) is timed in the same session, interleaved repeat by repeat,
so the instrumentation cost is measured (instrumented minus plain).

Needs, in the same folder on the board:
  accel.bit, accel.hwh  (overlays/e3b), e4_data.npz (python/e4_export.py),
  e3d_mlp.py (sw/), golden_model.py, quantize.py, data.py (python/)
Run:   sudo python3 e5_timing.py          (or %run e5_timing.py in Jupyter)
       sudo python3 e5_timing.py quick    (2 timed repeats per config)
Writes e5_env.txt, e5_calib.csv, e5_reps.csv, e5_summary.csv, e5_jobs_M<M>.csv.
"""
import hashlib
import os
import platform
import sys
import time

import numpy as np
import pynq
from pynq.ps import Clocks

HERE = os.path.dirname(os.path.abspath(globals().get("__file__", "./x")))
sys.path.insert(0, HERE)
from e3d_mlp import (B, CTRL, CYC_ADV, CYC_TOTAL, DMA_ERR_BITS, IN_WAIT,  # noqa: E402
                     INFO, INFO_EXPECTED, MM2S_DMASR, MREG, N, OUT_WAIT, QMAX,
                     S2MM_DMASR, S2MM_LENGTH, SENTINEL, STATUS, TENSORS,
                     TIMEOUT_S, BoardMLP, Fabric, check_int32, compare,
                     golden_on_board, requant)

CONFIGS = [  # batch size M, images per repeat (= one or more batches)
    (1, 10),
    (100, 100),
    (1000, 1000),
]
REPS = 7          # timed repeats per config and mode, after WARMUP
WARMUP = 1        # repeats run and checked but excluded from the statistics
JOB_STAGES = ("copy_in", "flush_in", "sentinel_out", "mreg_write", "s2mm_program",
              "mm2s_program", "start_write", "poll_wait", "invalidate", "copy_out",
              "readback")
MM_STAGES = ("slice", "ksum")
BATCH_STAGES = ("quantize", "pad", "l1_post", "l2_post")
STAGES = JOB_STAGES + MM_STAGES + BATCH_STAGES
# grouping into the paper's categories (Fig. 2)
GROUP = {
    "copy_in": "dma_in_sw", "flush_in": "dma_in_sw", "mm2s_program": "dma_in_sw",
    "sentinel_out": "dma_out_sw", "s2mm_program": "dma_out_sw",
    "invalidate": "dma_out_sw", "copy_out": "dma_out_sw",
    "mreg_write": "control_sw",
    "start_poll_minus_fabric": "control_sw", "readback": "control_sw",
    "fabric": "array_hw",
    "slice": "a9_network", "ksum": "a9_network", "quantize": "a9_network",
    "pad": "a9_network", "l1_post": "a9_network", "l2_post": "a9_network",
    "residual": "python_glue",
}
clk = time.perf_counter_ns


# ---------------------------------------------------------------------------
# Timed copies of the E3d driver functions (same operations, same order)
# ---------------------------------------------------------------------------
def timed_tile(fab, A, W, rec):
    """= Fabric.tile with check_tiles False, plus timestamps."""
    M = A.shape[0]
    inb, outb = fab.buffers(M)
    t0 = clk()
    inb[:N] = np.flipud(W)
    inb[N:] = A
    t1 = clk()
    inb.flush()
    t2 = clk()
    outb[:] = SENTINEL
    outb.flush()
    t3 = clk()
    fab.acc.write(MREG, M)
    t4 = clk()
    fab.dma.recvchannel.transfer(outb)
    t5 = clk()
    fab.dma.sendchannel.transfer(inb)
    t6 = clk()
    tp = time.perf_counter()
    fab.acc.write(CTRL, 1)
    t7 = clk()
    polls = 0
    while True:
        polls += 1
        if (fab.acc.read(STATUS) & 1 and fab.dma.recvchannel.idle
                and fab.dma.sendchannel.idle):
            break
        if time.perf_counter() - tp > TIMEOUT_S:
            raise TimeoutError(f"job M={M} did not finish in {TIMEOUT_S} s")
    t8 = clk()
    outb.invalidate()
    t9 = clk()
    Y = np.array(outb)
    t10 = clk()
    st = fab.acc.read(STATUS)
    cyc = fab.acc.read(CYC_TOTAL)
    adv = fab.acc.read(CYC_ADV)
    iw, ow = fab.acc.read(IN_WAIT), fab.acc.read(OUT_WAIT)
    err = (fab.dregs.read(MM2S_DMASR) | fab.dregs.read(S2MM_DMASR)) & DMA_ERR_BITS
    ln = fab.dregs.read(S2MM_LENGTH)
    bad = []
    if st != 0x1:
        bad.append(f"STATUS {st:#x}")
    if err:
        bad.append(f"DMA error bits {err:#x}")
    if ln != 32 * M:
        bad.append(f"S2MM_LENGTH {ln} want {32 * M}")
    if adv != M + 2 * N - 2:
        bad.append(f"CYC_ADV {adv} want {M + 2 * N - 2}")
    if bad:
        raise RuntimeError("job check failed: " + "; ".join(bad))
    fab.jobs.append((M, cyc, adv, iw, ow))
    t11 = clk()
    rec["job"].append((t1 - t0, t2 - t1, t3 - t2, t4 - t3, t5 - t4, t6 - t5,
                       t7 - t6, t8 - t7, t9 - t8, t10 - t9, t11 - t10,
                       polls, cyc, adv, iw, ow))
    return Y


def timed_matmul(fab, A, W, rec):
    """= Fabric.matmul, plus timestamps (pad, slice, tile, ksum)."""
    t0 = clk()
    M, K = A.shape
    C = W.shape[1]
    Kp, Cp = -(-K // N) * N, -(-C // N) * N
    Ap = np.zeros((M, Kp), np.int8)
    Ap[:, :K] = A
    Wp = np.zeros((Kp, Cp), np.int8)
    Wp[:K, :C] = W
    out = np.zeros((M, Cp), np.int64)
    rec["pad"] += clk() - t0
    for c0 in range(0, Cp, N):
        for k0 in range(0, Kp, N):
            ta = clk()
            a = np.ascontiguousarray(Ap[:, k0:k0 + N])
            w = Wp[k0:k0 + N, c0:c0 + N]
            tb = clk()
            y = timed_tile(fab, a, w, rec)
            tc = clk()
            out[:, c0:c0 + N] += y
            td = clk()
            rec["slice"] += tb - ta
            rec["ksum"] += td - tc
            rec["tile_call"] += tc - tb
    return out[:, :C]


def timed_forward(mlp, x, rec):
    """= BoardMLP.forward, plus timestamps."""
    t0 = clk()
    xq = np.clip(np.rint(x / mlp.s_x), -QMAX, QMAX).astype(np.int8)
    t1 = clk()
    acc1 = timed_matmul(mlp.f, xq, mlp.W1q, rec)
    t2 = clk()
    acc1 = acc1 + mlp.b1q
    check_int32(acc1, "acc1")
    relu = np.maximum(acc1, 0)
    a1q = np.clip(requant(relu, *mlp.m1), 0, QMAX).astype(np.int8)
    t3 = clk()
    acc2 = timed_matmul(mlp.f, a1q, mlp.W2q, rec)
    t4 = clk()
    acc2 = acc2 + mlp.b2q
    check_int32(acc2, "acc2")
    scores = requant(acc2, *mlp.m2)
    pred = scores.argmax(axis=1)
    t5 = clk()
    rec["quantize"] += t1 - t0
    rec["l1_post"] += t3 - t2
    rec["l2_post"] += t5 - t4
    return dict(xq=xq, acc1=acc1, a1q=a1q, acc2=acc2, scores=scores, pred=pred)


def new_rec():
    r = {s: 0 for s in MM_STAGES + BATCH_STAGES}
    r["tile_call"] = 0
    r["job"] = []
    return r


# ---------------------------------------------------------------------------
# Environment and calibration
# ---------------------------------------------------------------------------
def read(path):
    try:
        with open(path) as f:
            return f.read().strip()
    except OSError as e:
        return f"<{e.strerror}>"


def environment():
    lines = [
        f"date_utc {time.strftime('%Y-%m-%d %H:%M:%S', time.gmtime())}",
        f"pynq {pynq.__version__}  numpy {np.__version__}  python {sys.version.split()[0]}",
        f"kernel {platform.release()}  machine {platform.machine()}",
        f"cpu_mhz (pynq Clocks.cpu_mhz) {getattr(Clocks, 'cpu_mhz', 'n/a')}",
        f"fclk0_mhz {Clocks.fclk0_mhz}",
        f"nproc {os.cpu_count()}  affinity {sorted(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else 'n/a'}",
        f"loadavg {read('/proc/loadavg')}",
        f"cpufreq dir cpu0 exists {os.path.isdir('/sys/devices/system/cpu/cpu0/cpufreq')}",
    ]
    for c in (0, 1):
        base = f"/sys/devices/system/cpu/cpu{c}"
        lines.append(f"cpu{c} online {read(base + '/online') if c else '1 (boot cpu)'}  "
                     f"governor {read(base + '/cpufreq/scaling_governor')}  "
                     f"cur_freq_khz {read(base + '/cpufreq/scaling_cur_freq')}")
    info = read("/proc/cpuinfo").splitlines()
    lines += ["cpuinfo " + ln for ln in info if ln.split(":")[0].strip()
              in ("model name", "BogoMIPS", "processor", "CPU part")]
    ck = time.get_clock_info("perf_counter")
    lines.append(f"timer perf_counter_ns: implementation {ck.implementation}, "
                 f"monotonic {ck.monotonic}, resolution {ck.resolution} s")
    return lines


def calibrate(fab):
    """Cost of the timer itself and of a few driver primitives (us)."""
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
    d = np.diff(ts)
    rows.append(("timer_back_to_back", len(d), np.median(d) / 1e3,
                 np.percentile(d, 5) / 1e3, np.percentile(d, 95) / 1e3))
    rows.append(("timer_smallest_nonzero_step", len(d), d[d > 0].min() / 1e3, 0, 0))
    bench("mmio_read_wrapper_status", lambda: fab.acc.read(STATUS), 20000)
    bench("mmio_read_dma_sr", lambda: fab.dregs.read(S2MM_DMASR), 20000)
    bench("dma_idle_property", lambda: fab.dma.recvchannel.idle, 20000)
    for M in (1, 1000):
        inb, outb = fab.buffers(M)
        bench(f"flush_inbuf_M{M}", inb.flush, 2000)
        bench(f"flush_outbuf_M{M}", outb.flush, 2000)
        bench(f"invalidate_outbuf_M{M}", outb.invalidate, 2000)
    return rows


# ---------------------------------------------------------------------------
def stats(v):
    v = np.asarray(v, float)
    return (np.median(v), v.min(), v.max(), np.percentile(v, 25), np.percentile(v, 75))


def main(argv=()):
    quick = "quick" in argv
    reps = 2 if quick else REPS
    print(f"E5 start {time.strftime('%Y-%m-%d %H:%M:%S %Z')}  reps {reps}  warmup {WARMUP}")
    for fn in ("accel.bit", "accel.hwh", "e4_data.npz", "e3d_mlp.py", "e5_timing.py",
               "golden_model.py", "quantize.py", "data.py"):
        with open(os.path.join(HERE, fn), "rb") as f:
            print(f"md5 {hashlib.md5(f.read()).hexdigest()}  {fn}")
    d = dict(np.load(os.path.join(HERE, "e4_data.npz")))
    fab = Fabric(os.path.join(HERE, "accel.bit"))
    fab.check_tiles = False          # per-tile golden check off in all timed runs
    fclk, info = Clocks.fclk0_mhz, fab.acc.read(INFO)
    env = environment()
    for ln in env:
        print("ENV " + ln)
    with open(os.path.join(HERE, "e5_env.txt"), "w") as f:
        f.write("\n".join(env) + "\n")
    if abs(fclk - 100.0) > 1e-3 or info != INFO_EXPECTED:
        print("RESULT: FAIL  wrong clock or wrong design loaded; nothing run")
        return 1
    mlp = BoardMLP(fab, d)
    gold = golden_on_board(d)
    globals().update(fab=fab, mlp=mlp, data=d)

    cal = calibrate(fab)
    with open(os.path.join(HERE, "e5_calib.csv"), "w") as f:
        f.write("item,n,median_us,p5_us,p95_us\n")
        for r in cal:
            f.write(f"{r[0]},{r[1]},{r[2]:.3f},{r[3]:.3f},{r[4]:.3f}\n")
            print(f"CAL {r[0]:<30} n={r[1]:<6} median {r[2]:9.3f} us  "
                  f"p5 {r[3]:9.3f}  p95 {r[4]:9.3f}")
    timer_us = cal[0][2]

    # images: repeat r of config M uses images [r*n, (r+1)*n)
    n_used = max(n * (WARMUP + reps) for _, n in CONFIGS)
    t0 = time.perf_counter()
    gb_all = {t: [] for t in TENSORS}
    for s in range(0, n_used, 1000):
        out = gold(d["x_test"][s:min(s + 1000, n_used)])
        for t in TENSORS:
            gb_all[t].append(out[t])
    gb_all = {t: np.concatenate(v) for t, v in gb_all.items()}
    print(f"golden on the board for images 0-{n_used - 1}: "
          f"{time.perf_counter() - t0:.1f} s (not timed)")

    rep_rows, summary_rows, n_bad = [], [], 0
    rep_hdr = ("M,mode,rep,warmup,images,batches,jobs,wall_s,ms_per_image,"
               "bit_exact_images,fabric_cycles,predicted_cycles,in_wait_sum,out_wait_sum,"
               + ",".join(f"{s}_ms" for s in STAGES)
               + ",fabric_ms,start_poll_minus_fabric_ms,tile_call_overhead_ms,"
               "timer_calls,stage_sum_ms,residual_ms,mean_polls_per_job")
    for M, n in CONFIGS:
        per_mode = {"plain": [], "timed": []}
        last_jobs = None
        for r in range(WARMUP + reps):
            idx = np.arange(r * n, (r + 1) * n)
            x = d["x_test"][idx]
            pc = {t: d[f"ref_test_{t}"][idx] for t in TENSORS}
            gb = {t: gb_all[t][idx] for t in TENSORS}
            for mode in ("plain", "timed"):     # interleaved, same images
                fab.jobs = []
                rec = new_rec()
                hw = {t: [] for t in TENSORS}
                wall = 0
                try:
                    for s in range(0, n, M):
                        xb = x[s:s + M]
                        ta = clk()
                        out = (mlp.forward(xb) if mode == "plain"
                               else timed_forward(mlp, xb, rec))
                        wall += clk() - ta
                        for t in TENSORS:
                            hw[t].append(out[t])
                except (TimeoutError, RuntimeError, OverflowError) as e:
                    print(f"STOP M={M} {mode} rep {r}: {e}")
                    print("RESULT: FAIL (stopped; no reset/reboot)")
                    return 2
                hw = {t: np.concatenate(v) for t, v in hw.items()}
                fails, ok = compare(hw, gb, pc)
                jobs = fab.jobs
                nb = -(-n // M)
                cyc = sum(j[1] for j in jobs)
                pcyc = sum(3 * N - 1 + B * j[0] for j in jobs)
                iw = sum(j[3] for j in jobs)
                ow = sum(j[4] for j in jobs)
                good = (not fails and ok.all() and len(jobs) == 800 * nb
                        and cyc == pcyc and iw == 0 and ow == 0)
                n_bad += not good
                if not good:
                    print(f"  CHECK FAIL M={M} {mode} rep {r}: {fails} "
                          f"jobs {len(jobs)} cyc {cyc}/{pcyc} waits {iw}/{ow}")
                wall_ms = wall / 1e6
                fab_ms = cyc / (fclk * 1e3)
                row = [M, mode, r, int(r < WARMUP), n, nb, len(jobs), wall_ms / 1e3,
                       wall_ms / n, int(ok.sum()), cyc, pcyc, iw, ow]
                if mode == "timed":
                    J = np.array(rec["job"], np.int64)
                    st = {s: J[:, i].sum() / 1e6 for i, s in enumerate(JOB_STAGES)}
                    for s in MM_STAGES + BATCH_STAGES:
                        st[s] = rec[s] / 1e6
                    tile_over = rec["tile_call"] / 1e6 - sum(st[s] for s in JOB_STAGES)
                    # clk() calls: 12 in tile + 4 in matmul per job; 2 per
                    # matmul, 6 per forward, 2 in this loop per batch
                    calls = len(J) * 16 + nb * (2 * 2 + 6 + 2)
                    ssum = sum(st.values())
                    row += [st[s] for s in STAGES]
                    row += [fab_ms, st["start_write"] + st["poll_wait"] - fab_ms, tile_over, calls, ssum,
                            wall_ms - ssum, J[:, 11].mean()]
                    if r >= WARMUP:
                        last_jobs = J
                else:
                    row += [""] * (len(STAGES) + 7)
                rep_rows.append(row)
                if r >= WARMUP:
                    per_mode[mode].append(row)
                print(f"  M={M:<5} {mode:<5} rep {r}{' (warm-up)' if r < WARMUP else ''}: "
                      f"{wall_ms / n:10.3f} ms/image  bit-exact {int(ok.sum())}/{n}  "
                      f"{'ok' if good else 'FAIL'}", flush=True)

        # summary for this M: per-image ms, median over the timed repeats
        cols = rep_hdr.split(",")
        P = per_mode["plain"]
        T = per_mode["timed"]
        e2e_plain = [row[cols.index("ms_per_image")] for row in P]
        e2e_timed = [row[cols.index("ms_per_image")] for row in T]
        med_timed = np.median(e2e_timed)
        med_plain = np.median(e2e_plain)

        def add(item, group, vals_ms_total):
            v = np.asarray(vals_ms_total, float) / n          # ms per image
            m, lo, hi, q1, q3 = stats(v)
            summary_rows.append((M, item, group, m, lo, hi, q1, q3,
                                 100 * m / med_timed, len(v)))

        add("end_to_end_plain", "total", [r_[cols.index("wall_s")] * 1e3 for r_ in P])
        add("end_to_end_timed", "total", [r_[cols.index("wall_s")] * 1e3 for r_ in T])
        for s in STAGES:
            if s in ("start_write", "poll_wait"):
                continue
            add(s, GROUP[s], [r_[cols.index(f"{s}_ms")] for r_ in T])
        add("start_poll_minus_fabric", GROUP["start_poll_minus_fabric"],
            [r_[cols.index("start_poll_minus_fabric_ms")] for r_ in T])
        add("fabric", "array_hw", [r_[cols.index("fabric_ms")] for r_ in T])
        add("residual", "python_glue", [r_[cols.index("residual_ms")] for r_ in T])
        # fabric split by the counter identity (cycles, exact, same every repeat)
        Jt = last_jobs
        nb = -(-n // M)
        jobs_n = len(Jt)
        w_beats = N * jobs_n
        adv = Jt[:, 13].sum()
        extra_out = sum((B - 1) * M + 1 for _ in range(jobs_n))
        waits = Jt[:, 14].sum() + Jt[:, 15].sum()
        assert w_beats + adv + extra_out + waits == Jt[:, 12].sum(), "counter identity"
        for item, cy in (("fabric_weight_in_beats", w_beats), ("fabric_array_steps", adv),
                         ("fabric_extra_output_beats", extra_out),
                         ("fabric_stream_waits", waits)):
            ms = cy / (fclk * 1e3) / n
            summary_rows.append((M, item, "array_hw_detail", ms, ms, ms, ms, ms,
                                 100 * ms / med_timed, 1))
        print(f"M={M}: plain {med_plain:.3f} ms/image, timed {med_timed:.3f} "
              f"(instrumentation {100 * (med_timed / med_plain - 1):+.1f} %)")
        # per-job distribution of the last timed repeat
        with open(os.path.join(HERE, f"e5_jobs_M{M}.csv"), "w") as f:
            f.write("job," + ",".join(f"{s}_us" for s in JOB_STAGES)
                    + ",polls,cyc_total,cyc_adv,in_wait,out_wait\n")
            for k, j in enumerate(Jt):
                f.write(f"{k}," + ",".join(f"{v / 1e3:.2f}" for v in j[:11])
                        + "," + ",".join(str(int(v)) for v in j[11:]) + "\n")

    with open(os.path.join(HERE, "e5_reps.csv"), "w") as f:
        f.write(rep_hdr + "\n")
        for row in rep_rows:
            f.write(",".join(f"{v:.6f}" if isinstance(v, (float, np.floating)) else str(v)
                             for v in row) + "\n")
    with open(os.path.join(HERE, "e5_summary.csv"), "w") as f:
        f.write("M,item,group,median_ms_per_image,min,max,q1,q3,"
                "pct_of_timed_end_to_end,n_reps\n")
        for s in summary_rows:
            f.write(f"{s[0]},{s[1]},{s[2]}," + ",".join(f"{v:.6f}" for v in s[3:9])
                    + f",{s[9]}\n")
    print("SUMMARY M,item,group,median_ms_per_image,pct")
    for s in summary_rows:
        print(f"SUMMARY {s[0]},{s[1]},{s[2]},{s[3]:.5f},{s[8]:.2f}")
    print(f"timer cost {timer_us:.2f} us per call")
    print(f"checks failed: {n_bad}   end {time.strftime('%Y-%m-%d %H:%M:%S %Z')}")
    print(f"RESULT: {'PASS' if n_bad == 0 else 'FAIL'}")
    fab.free()
    return 0 if n_bad == 0 else 1


if __name__ == "__main__":
    rc = main(sys.argv[1:])
    if "ipykernel" not in sys.modules:
        sys.exit(rc)
