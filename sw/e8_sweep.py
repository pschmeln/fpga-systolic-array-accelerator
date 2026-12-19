"""E8 (+ X3 sweep), board side: measured cycles and utilization vs Eq. (1).

Eq. (1) at the built design (N = 8, int32 results on a 64-bit stream, B = 4):
    CYC_TOTAL_pred = 3N - 1 + B*M = 23 + 4M      per job (one 8x8 weight tile,
                                                  M activation rows)
    utilization    U = M / CYC_TOTAL               (max 1/B = 25 %)
The wrapper's counters obey, on every job (rtl/systolic_axi.v header):
    CYC_TOTAL = N + CYC_ADV + IN_WAIT + OUT_WAIT + (B-1)*M + 1
so  CYC_TOTAL - CYC_TOTAL_pred = IN_WAIT + OUT_WAIT  whenever CYC_ADV = M + 14.
E8 measures, per job, CYC_TOTAL, CYC_ADV, IN_WAIT and OUT_WAIT and checks:
    1. the result is bit-exact (golden_model.matmul_int8),
    2. CYC_ADV = M + 14,
    3. residual (CYC_TOTAL - pred) == IN_WAIT + OUT_WAIT,
and reports how often and how large the waits are. Waits are NOT failures:
they are the real DMA's back-pressure, the thing E8 is measuring.

Two workloads, both through the unchanged E3d driver (e3d_mlp.Fabric):
  tile   one 8x8x8 job per call, M in MS (14 batch sizes, 1..4096), REPS
         repeats, M interleaved inside each repeat; random int8 data
  shape  whole GEMMs (M x K) @ (K x C) tiled by Fabric.matmul, for SHAPES
         (MNIST L1/L2, square, wide, ragged with padding) at SHAPE_MS;
         the whole result is checked against matmul_int8, and every tile too

Each workload runs under several conditions, to explain the E5 notebook run's
OUT_WAIT = 26 (back-pressure from DDR / HP0 contention or not):
  quiet     nothing else started (the idle Jupyter server keeps running)
  cpuload   a pure-Python busy loop pinned to the other core (no DDR traffic)
  memload   NumPy copying a 16 MB array in a loop on the other core
            (streams through DDR; its bandwidth is measured and logged)
  quiet2    quiet again, to check nothing drifted
This process pins itself to core 0, the load to core 1.

Needs, in the same folder on the board: accel.bit, accel.hwh (overlays/e3b),
e3d_mlp.py (sw/), golden_model.py, quantize.py, data.py (python/).
Run:   sudo python3 e8_sweep.py                  (all conditions)
       sudo python3 e8_sweep.py quick            (fewer repeats)
       sudo python3 e8_sweep.py full quiet       (one condition; also: tag=<name>)
       (or %run e8_sweep.py ... in Jupyter)
Writes e8_env<tag>.txt, e8_jobs<tag>.csv (every job), e8_load<tag>.csv,
and prints a summary ending in RESULT: PASS / FAIL.
"""
import csv
import hashlib
import os
import platform
import signal
import subprocess
import sys
import time

import numpy as np
from pynq.ps import Clocks

HERE = os.path.dirname(os.path.abspath(globals().get("__file__", "./x")))
sys.path.insert(0, HERE)
from e3d_mlp import (B, INFO, INFO_EXPECTED, N, Fabric)  # noqa: E402
from golden_model import matmul_int8                     # noqa: E402

MS = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1000, 1024, 2048, 4096]
REPS = {"full": 300, "quick": 20}
SHAPES = [  # name, K, C
    ("mnist_l1", 784, 64),    # 98 x 8 = 784 jobs
    ("mnist_l2", 64, 10),     # 8 x 2 = 16 jobs, C padded 10 -> 16
    ("square64", 64, 64),     # 8 x 8 = 64 jobs
    ("wide128", 128, 128),    # 16 x 16 = 256 jobs
    ("ragged", 100, 30),      # 13 x 4 = 52 jobs, K and C padded
]
SHAPE_MS = [1, 16, 256, 1024]
SHAPE_REPS = {"full": 2, "quick": 1}
CONDITIONS = ["quiet", "cpuload", "memload", "quiet2"]
LOAD_SETTLE_S = 2.0

LOAD_CODE = r"""
import signal, sys, time
import numpy as np
mode = sys.argv[1]
stop = [False]
signal.signal(signal.SIGTERM, lambda *a: stop.__setitem__(0, True))
t0 = time.perf_counter(); n = 0
if mode == "mem":
    src = np.ones(16 << 20, np.uint8); dst = np.empty_like(src)
    while not stop[0]:
        np.copyto(dst, src); n += 1
    dt = time.perf_counter() - t0
    print(f"mem iters={n} seconds={dt:.3f} copy_MBps={n * 16 * 1.048576 / dt:.1f} "
          f"ddr_MBps_read_plus_write={2 * n * 16 * 1.048576 / dt:.1f}", flush=True)
else:
    while not stop[0]:
        for _ in range(10000):
            n += 1
    dt = time.perf_counter() - t0
    print(f"cpu loop_iters={n} seconds={dt:.3f}", flush=True)
"""


def pred_cycles(M):
    return 3 * N - 1 + B * M


def md5(path):
    with open(path, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()


def sh(cmd):
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True,
                              timeout=10).stdout.strip()
    except Exception as e:  # noqa: BLE001  (environment log only)
        return f"<{e}>"


def environment(fab, tag, argv):
    env = [
        f"date_utc: {time.strftime('%Y-%m-%d %H:%M:%S', time.gmtime())}",
        f"argv: {' '.join(argv)}  tag: {tag or '(none)'}",
        f"host python: {platform.python_version()}  numpy: {np.__version__}",
        f"kernel: {platform.release()}",
        f"cpu_mhz (pynq Clocks): {Clocks.cpu_mhz}  fclk0_mhz: {Clocks.fclk0_mhz}",
        f"nproc: {os.cpu_count()}  this process affinity: {sorted(os.sched_getaffinity(0))}",
        f"INFO register: {fab.acc.read(INFO):#010x} (expected {INFO_EXPECTED:#010x})",
        f"loadavg: {sh('cat /proc/loadavg')}",
        "meminfo: " + sh("grep -E 'MemFree|MemAvailable|SwapFree|SwapTotal|CmaFree' "
                         "/proc/meminfo | tr -s ' ' | tr '\\n' ';'"),
    ]
    for f in ("accel.bit", "accel.hwh", "e3d_mlp.py", "e8_sweep.py", "golden_model.py"):
        env.append(f"md5 {f}: {md5(os.path.join(HERE, f))}")
    env.append("top processes by CPU:")
    env += ["  " + ln for ln in sh("ps -eo pid,psr,pcpu,rss,comm --sort=-pcpu | head -8").splitlines()]
    return env


def start_load(cond):
    if cond not in ("cpuload", "memload"):
        return None
    mode = "mem" if cond == "memload" else "cpu"
    p = subprocess.Popen(["taskset", "-c", "1", sys.executable, "-c", LOAD_CODE, mode],
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    time.sleep(LOAD_SETTLE_S)
    if p.poll() is not None:
        raise RuntimeError(f"load process exited early: {p.stdout.read()}")
    return p


def stop_load(p):
    if p is None:
        return ""
    p.send_signal(signal.SIGTERM)
    try:
        out, _ = p.communicate(timeout=30)
    except subprocess.TimeoutExpired:
        p.kill()
        out, _ = p.communicate()
    return out.strip()


def run_condition(fab, cond, mode, rng, rows, fails):
    """Run the tile sweep and the shape sweep once; append one row per job."""
    t_cond = time.perf_counter()
    reps = REPS[mode]
    # ---- tile sweep: one 8x8 job per call, M interleaved in each repeat ----
    fab.check_tiles = False          # golden check done below, outside the timer
    for rep in range(reps):
        for M in MS:
            A = rng.integers(-128, 128, size=(M, N), dtype=np.int8)
            W = rng.integers(-128, 128, size=(N, N), dtype=np.int8)
            n0 = len(fab.jobs)
            t0 = time.perf_counter_ns()
            try:
                Y = fab.tile(A, W)
            except Exception as e:  # noqa: BLE001
                fails.append(f"{cond} tile M={M} rep={rep}: {e}")
                continue
            t1 = time.perf_counter_ns()
            ok = bool(np.array_equal(Y, matmul_int8(A, W)))
            if not ok:
                fails.append(f"{cond} tile M={M} rep={rep}: result != matmul_int8")
            (m, cyc, adv, iw, ow), = fab.jobs[n0:]
            rows.append([cond, "tile", "tile8", M, N, N, rep, 0, cyc, pred_cycles(M),
                         adv, iw, ow, round((t1 - t0) / 1000, 1), int(ok)])
    # ---- shape sweep: whole GEMMs through Fabric.matmul ----
    fab.check_tiles = True           # every tile checked inside, whole result below
    for rep in range(SHAPE_REPS[mode]):
        for name, K, C in SHAPES:
            for M in SHAPE_MS:
                A = rng.integers(-128, 128, size=(M, K), dtype=np.int8)
                W = rng.integers(-128, 128, size=(K, C), dtype=np.int8)
                n0 = len(fab.jobs)
                try:
                    Y = fab.matmul(A, W)
                except Exception as e:  # noqa: BLE001
                    fails.append(f"{cond} {name} M={M} rep={rep}: {e}")
                    continue
                ok = bool(np.array_equal(Y, matmul_int8(A, W).astype(np.int64)))
                if not ok:
                    fails.append(f"{cond} {name} M={M} rep={rep}: GEMM != matmul_int8")
                for j, (m, cyc, adv, iw, ow) in enumerate(fab.jobs[n0:]):
                    rows.append([cond, "shape", name, M, K, C, rep, j, cyc, pred_cycles(M),
                                 adv, iw, ow, "", int(ok)])
    return time.perf_counter() - t_cond


COLS = ["condition", "kind", "shape", "M", "K", "C", "rep", "job", "cyc_total",
        "cyc_pred", "cyc_adv", "in_wait", "out_wait", "tile_call_us", "bit_exact"]


def summarize(rows, fails):
    """Per condition and M (tile) / shape: counts, waits, residual identity."""
    print("\nPer condition, tile sweep (one 8x8 job per row of jobs):")
    print(f"{'cond':8s} {'M':>5s} {'jobs':>5s} {'exact':>6s} {'U_pred%':>8s} {'U_meas%':>8s} "
          f"{'jobs_w':>6s} {'in_w max':>8s} {'out_w max':>9s} {'out_w sum':>9s} {'id_ok':>6s}")
    bad_identity = 0
    bad_adv = 0
    for r in rows:
        M, cyc, pred, adv, iw, ow = r[3], r[8], r[9], r[10], r[11], r[12]
        if adv != M + 2 * N - 2:
            bad_adv += 1
        if cyc - pred != iw + ow:
            bad_identity += 1
    conds = list(dict.fromkeys(r[0] for r in rows))
    for c in conds:
        for M in MS:
            rs = [r for r in rows if r[0] == c and r[1] == "tile" and r[3] == M]
            if not rs:
                continue
            cyc = np.array([r[8] for r in rs])
            iw = np.array([r[11] for r in rs])
            ow = np.array([r[12] for r in rs])
            idok = sum(1 for r in rs if r[8] - r[9] == r[11] + r[12])
            print(f"{c:8s} {M:5d} {len(rs):5d} {sum(r[14] for r in rs):6d} "
                  f"{100 * M / pred_cycles(M):8.3f} {100 * np.mean(M / cyc):8.3f} "
                  f"{int(np.sum((iw + ow) > 0)):6d} {int(iw.max()):8d} {int(ow.max()):9d} "
                  f"{int(ow.sum()):9d} {idok:6d}")
    print("\nPer condition, shape sweep:")
    for c in conds:
        for name, K, C in SHAPES:
            for M in SHAPE_MS:
                rs = [r for r in rows if r[0] == c and r[2] == name and r[3] == M]
                if not rs:
                    continue
                cyc = sum(r[8] for r in rs)
                pred = sum(r[9] for r in rs)
                waits = sum(r[11] + r[12] for r in rs)
                reps = len({r[6] for r in rs})
                u_meas = reps * M * K * C / (64 * cyc)
                u_pred = reps * M * K * C / (64 * pred)
                print(f"  {c:8s} {name:9s} M={M:5d} jobs={len(rs):5d} cycles={cyc} pred={pred} "
                      f"waits={waits} U_pred={100 * u_pred:.3f}% U_meas={100 * u_meas:.3f}% "
                      f"exact={min(r[14] for r in rs)}")
    nw = sum(1 for r in rows if r[11] + r[12] > 0)
    print(f"\njobs: {len(rows)}  with any wait: {nw}  CYC_ADV != M+14: {bad_adv}  "
          f"residual != waits: {bad_identity}  not bit-exact: "
          f"{sum(1 for r in rows if not r[14])}  failures: {len(fails)}")
    for f in fails[:20]:
        print("  FAIL:", f)
    passed = not fails and bad_adv == 0 and bad_identity == 0 and all(r[14] for r in rows)
    print("RESULT:", "PASS" if passed else "FAIL",
          "(waits are reported, not failures; PASS = bit-exact + counter identity)")
    return passed


def main(argv=()):
    argv = list(argv)
    mode = "quick" if "quick" in argv else "full"
    tag = next((a.split("=", 1)[1] for a in argv if a.startswith("tag=")), "")
    conds = [a for a in argv if a in CONDITIONS] or CONDITIONS
    sfx = f"_{tag}" if tag else ""
    os.sched_setaffinity(0, {0})
    fab = Fabric(os.path.join(HERE, "accel.bit"))
    if fab.acc.read(INFO) != INFO_EXPECTED:
        raise RuntimeError("wrong overlay loaded (INFO register)")
    env = environment(fab, tag, ["e8_sweep.py"] + argv)
    print("\n".join(env))
    rng = np.random.default_rng(20261219)
    # warm-up: one job per M (allocates every buffer); counted nowhere
    fab.check_tiles = True
    for M in sorted(set(MS + SHAPE_MS)):
        fab.tile(rng.integers(-128, 128, size=(M, N), dtype=np.int8),
                 rng.integers(-128, 128, size=(N, N), dtype=np.int8))
    fab.jobs.clear()
    rows, fails, loads = [], [], []
    for c in conds:
        print(f"\n=== condition {c} ({mode}) ===", flush=True)
        p = start_load(c)
        la0 = sh("cat /proc/loadavg")
        try:
            dt = run_condition(fab, c, mode, rng, rows, fails)
        finally:
            out = stop_load(p)
        print(f"  {dt:.1f} s, loadavg at start {la0}; load: {out or '(none)'}", flush=True)
        loads.append([c, mode, round(dt, 2), la0, out])
    fab.free()
    with open(os.path.join(HERE, f"e8_jobs{sfx}.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(COLS)
        w.writerows(rows)
    with open(os.path.join(HERE, f"e8_load{sfx}.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["condition", "mode", "seconds", "loadavg_at_start", "load_process_report"])
        w.writerows(loads)
    with open(os.path.join(HERE, f"e8_env{sfx}.txt"), "w") as f:
        f.write("\n".join(env) + "\n")
    return summarize(rows, fails)


if __name__ == "__main__":
    main(sys.argv[1:])
