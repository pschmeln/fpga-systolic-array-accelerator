"""E7, board side: the CPU baseline. The same int8 MLP compiled for the A9, bit-exact.

Runs, on the PYNQ-Z2's Cortex-A9 only (the fabric is not used):
  C, one binary (sw/e7_cpu/, built ON THE BOARD by build.sh with the image's gcc):
    scalar     plain C, -O3, auto-vectorization off
    autovec    the same C source, -O3 -mfpu=neon, auto-vectorized by gcc
    neon       hand-written NEON intrinsics for both matmuls
    neon2t     neon with each batch split over both A9 cores (M >= 100)
    *_timed    the single-thread variants with per-stage timestamps
  NumPy float32 forward of the float model (reference only; not bit-exact by design)

Checks (results/e7/prediction_2026-12-19.txt has the correctness/expectation split):
  correctness  every C variant: all 10,000 test images at M = 100 and M = 1000
               bit-exact on xq, acc1, a1q, acc2, scores, class vs the golden model
               run on this board AND the PC golden tensors (e4_data.npz), 98.01 %;
               every timed repeat bit-exact; golden on board == PC golden
  expectations vectorization proof, speed order, M-independence, 2-thread gain,
               IQR, C vs X1b; printed as EXPECT lines, never loosened

Timing method = X1a/X1b (sw/x1a_lean.py): M = 1, 100, 1000 with 10, 100, 1000
images per repeat, repeat r = images r*n..(r+1)*n-1, 1 warm-up + 7 timed repeats,
modes interleaved repeat by repeat, monotonic clock around each forward call
(float pixels in, class out), ms/image = repeat total / n, median of 7 + IQR.

Needs, in the same folder on the board:
  e4_data.npz (python/e4_export.py), mlp_float32.npz + mlp_int8.npz (python/artifacts),
  e3d_mlp.py, e5_timing.py (sw/), golden_model.py, quantize.py, data.py (python/),
  e7_cpu/ (sw/e7_cpu: build.sh, e7_main.c, mlp.h, mlp_plain.c, mlp_neon.c)
Run:   cd e7_cpu && ./build.sh > build_log.txt 2>&1; cd ..
       sudo python3 e7_cpu.py          (or %run e7_cpu.py in Jupyter)
       sudo python3 e7_cpu.py quick    (2 timed repeats)
Writes e7_env.txt, e7_c_stdout.txt, e7_reps.csv, e7_summary.csv, e7_10k.csv,
       e7_numpy_reps.csv.
"""
import hashlib
import os
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(globals().get("__file__", "./x")))
sys.path.insert(0, HERE)
from e3d_mlp import TENSORS, compare, golden_on_board  # noqa: E402
from e5_timing import environment, stats               # noqa: E402

CDIR = os.path.join(HERE, "e7_cpu")
DATA = os.path.join(HERE, "e7_data")
OUT = os.path.join(HERE, "e7_out")
CONFIGS = [(1, 10), (100, 100), (1000, 1000)]    # same as E5/X1a/X1b
REPS, WARMUP = 7, 1
EXPECTED_CORRECT = 9801
C_VARIANTS = ("scalar", "autovec", "neon", "neon2t")
# X1b end to end of record, ms/image, median of 7 (results/x1b/x1b_before_after.csv)
X1B = {1: 3.976, 100: 0.3171, 1000: 0.3097}
X1A = {1: 11.449, 100: 0.5626, 1000: 0.4896}   # results/x1a record
clk = time.perf_counter_ns


def md5(path):
    with open(path, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()


def write_data(d):
    """Raw little-endian files for the C program (layouts as in sw/e7_cpu/mlp.h)."""
    os.makedirs(DATA, exist_ok=True)

    def w(name, a, dt):
        a = np.asarray(a)
        b = a.astype(dt)
        if b.dtype.kind in "iu":
            assert np.array_equal(b.astype(np.int64), a.astype(np.int64)), name
        else:
            assert np.array_equal(b, a), name
        b.tofile(os.path.join(DATA, name))

    w("W1q.i8", d["W1q"], np.int8)
    w("W2q.i8", d["W2q"], np.int8)
    for k in ("b1q", "b2q", "m1_mult", "m1_shift", "m2_mult", "m2_shift"):
        w(k + ".i32", d[k], np.int32)
    np.asarray(d["s_x"], np.float64).reshape(1).tofile(os.path.join(DATA, "s_x.f64"))
    w("x_test.f32", d["x_test"], np.float32)
    w("y_test.i32", d["y_test"], np.int32)
    for t, dt in (("xq", np.int8), ("acc1", np.int32), ("a1q", np.int8), ("acc2", np.int32),
                  ("scores", np.int32), ("pred", np.int32)):
        w(f"ref_{t}.{'i8' if dt == np.int8 else 'i32'}", d[f"ref_test_{t}"], dt)


def read_out(variant, M):
    n = 10000
    sh = dict(xq=(n, 784), acc1=(n, 64), a1q=(n, 64), acc2=(n, 10), scores=(n, 10), pred=(n,))
    dt = dict(xq=np.int8, acc1=np.int32, a1q=np.int8, acc2=np.int32, scores=np.int32, pred=np.int32)
    return {t: np.fromfile(os.path.join(OUT, f"{variant}_M{M}_{t}.bin"), dt[t]).reshape(sh[t])
            for t in TENSORS}


def numpy_f32(f, x, M, reps):
    """NumPy float32 forward (x@W1+b1, ReLU, @W2+b2, argmax), X1a timing method."""
    W1, b1, W2, b2 = (np.asarray(f[k], np.float32) for k in ("W1", "b1", "W2", "b2"))

    def fwd(xb):
        a = np.maximum(xb @ W1 + b1, np.float32(0))
        return (a @ W2 + b2).argmax(axis=1)

    rows = []
    for M_, n in CONFIGS:
        if M_ != M:
            continue
        for r in range(WARMUP + reps):
            xs = x[r * n:(r + 1) * n]
            tot = 0
            for s in range(0, n, M):
                xb = xs[s:s + M]
                t0 = clk()
                fwd(xb)
                tot += clk() - t0
            rows.append((M, "numpy_f32", r, int(r < WARMUP), n, tot, tot / 1e6 / n))
    pred = np.concatenate([fwd(x[s:s + 1000]) for s in range(0, len(x), 1000)])
    return rows, pred


def main(argv=()):
    quick = "quick" in argv
    reps = 2 if quick else REPS
    print(f"E7 start {time.strftime('%Y-%m-%d %H:%M:%S %Z')}  reps {reps}  warmup {WARMUP}")
    files = ["e4_data.npz", "mlp_float32.npz", "mlp_int8.npz", "e3d_mlp.py", "e5_timing.py",
             "e7_cpu.py", "golden_model.py", "quantize.py", "data.py"]
    files += [os.path.join("e7_cpu", f) for f in
              ("build.sh", "e7_main.c", "mlp.h", "mlp_plain.c", "mlp_neon.c", "e7_mlp")]
    for fn in files:
        print(f"md5 {md5(os.path.join(HERE, fn))}  {fn}")
    env = environment()
    try:
        import pynq
        env.append(f"PL bitfile loaded (pynq PL.bitfile_name) {pynq.PL.bitfile_name}")
    except Exception as e:                      # informational only
        env.append(f"PL bitfile loaded: n/a ({e})")
    env.append("numpy blas: " + os.path.realpath("/usr/lib/arm-linux-gnueabihf/libblas.so.3"))
    env.append("gcc: " + subprocess.run(["gcc", "--version"], capture_output=True,
                                        text=True).stdout.splitlines()[0])
    env.append("cpu affinity: not pinned (as X1a/X1b); neon2t = 2 pthreads, one per batch half")
    with open(os.path.join(HERE, "e7_env.txt"), "w") as f:
        f.write("\n".join(env) + "\n")
    for ln in env:
        print("ENV " + ln)

    d = dict(np.load(os.path.join(HERE, "e4_data.npz")))
    x = d["x_test"]
    y = d["y_test"]
    pc = {t: d[f"ref_test_{t}"] for t in TENSORS}
    bad_checks = []

    # C4: golden on the board == PC golden (as in E4)
    t0 = time.perf_counter()
    gb = golden_on_board(d)(x)
    print(f"golden on the board, all 10,000 images: {time.perf_counter() - t0:.1f} s")
    fails, ok = compare(gb, gb, pc)
    print(f"CHECK golden(board) vs golden(PC): {int((~ok).sum())} mismatched images {fails}")
    if not ok.all():
        bad_checks.append("C4 golden board != PC")

    write_data(d)
    os.makedirs(OUT, exist_ok=True)
    cmd = [os.path.join(CDIR, "e7_mlp"), DATA, OUT] + (["quick"] if quick else [])
    print("run " + " ".join(cmd), flush=True)
    t0 = time.perf_counter()
    p = subprocess.run(cmd, capture_output=True, text=True)
    print(f"C program exit {p.returncode}, {time.perf_counter() - t0:.1f} s")
    with open(os.path.join(HERE, "e7_c_stdout.txt"), "w") as f:
        f.write(p.stdout + ("\nSTDERR\n" + p.stderr if p.stderr else ""))
    lines = p.stdout.splitlines()
    for ln in lines:
        if not ln.startswith("REP "):
            print("C " + ln)
    if p.returncode != 0 or "DONE" not in lines:
        print("STDERR " + p.stderr)
        print("RESULT: FAIL (C program did not finish)")
        return 1

    # C1, C2: all 10,000 images per variant and M, three ways
    rows10k = []
    for v in C_VARIANTS:
        for M in (100, 1000):
            hw = read_out(v, M)
            fails, ok = compare(hw, gb, pc)
            correct = int((hw["pred"] == y).sum())
            nbad = int((~ok).sum())
            rows10k.append((v, M, nbad, correct, ";".join(f"{k}={n}" for k, n in fails.items())))
            print(f"CHECK10K {v:<8} M={M:<5} mismatched images {nbad}  correct {correct}/10000 "
                  f"= {correct / 100:.2f} %  {fails if fails else ''}")
            if nbad or correct != EXPECTED_CORRECT:
                bad_checks.append(f"C1/C2 {v} M={M}")
    with open(os.path.join(HERE, "e7_10k.csv"), "w") as f:
        f.write("variant,M,mismatched_images,correct,accuracy_pct,fails\n")
        for r in rows10k:
            f.write(f"{r[0]},{r[1]},{r[2]},{r[3]},{r[3] / 100:.2f},{r[4]}\n")

    # timing rows (C3: every timed repeat bit-exact, counted in C against the PC golden)
    reps_rows = []
    for ln in lines:
        if ln.startswith("REP "):
            c = ln[4:].split(",")
            reps_rows.append([int(c[0]), c[1], int(c[2]), int(c[3]), int(c[4]), int(c[5]),
                              float(c[6]), int(c[7])] + [int(v) for v in c[8:13]])
    nrep_bad = sum(1 for r in reps_rows if r[7])
    print(f"CHECK timed repeats with mismatched images: {nrep_bad} of {len(reps_rows)}")
    if nrep_bad or not reps_rows:
        bad_checks.append("C3 timed repeat not bit-exact")

    # NumPy float32 reference
    fl = dict(np.load(os.path.join(HERE, "mlp_float32.npz")))
    np_rows = []
    for M, _ in CONFIGS:
        rr, fpred = numpy_f32(fl, x, M, reps)
        np_rows += rr
    facc = float((fpred == y).mean())
    stored = float(np.load(os.path.join(HERE, "mlp_int8.npz"))["float_acc"])
    print(f"NUMPY float32: accuracy {facc * 100:.2f} % (PC float32 {stored * 100:.2f} %), "
          f"class agreement with int8 golden {(fpred == pc['pred']).mean() * 100:.2f} %")
    with open(os.path.join(HERE, "e7_numpy_reps.csv"), "w") as f:
        f.write("M,mode,rep,warmup,n_images,total_ns,ms_per_image\n")
        for r in np_rows:
            f.write(",".join(str(v) for v in r[:6]) + f",{r[6]:.6f}\n")

    with open(os.path.join(HERE, "e7_reps.csv"), "w") as f:
        f.write("M,mode,rep,warmup,n_images,total_ns,ms_per_image,mismatched_images,"
                "quantize_ns,l1_ns,l1_post_ns,l2_ns,l2_post_ns\n")
        for r in reps_rows:
            f.write(",".join(str(v) for v in r) + "\n")

    # summary: median and IQR of the timed repeats
    allrows = [r[:7] for r in reps_rows] + np_rows
    modes = list(dict.fromkeys(r[1] for r in allrows))
    summ = {}
    with open(os.path.join(HERE, "e7_summary.csv"), "w") as f:
        f.write("M,mode,median_ms_per_image,min,max,q25,q75,iqr_pct,n_reps,"
                "quantize_pct,l1_pct,l1_post_pct,l2_pct,l2_post_pct,images_per_s\n")
        for M, _ in CONFIGS:
            for mo in modes:
                v = [r[6] for r in allrows if r[0] == M and r[1] == mo and not r[3]]
                if not v:
                    continue
                med, lo, hi, q25, q75 = stats(v)
                summ[(M, mo)] = med
                st = [r for r in reps_rows if r[0] == M and r[1] == mo and not r[3]]
                tot = sum(r[5] for r in st)
                pct = [sum(r[8 + k] for r in st) / tot * 100 if tot and mo.endswith("_timed") else
                       float("nan") for k in range(5)]
                f.write(f"{M},{mo},{med:.5f},{lo:.5f},{hi:.5f},{q25:.5f},{q75:.5f},"
                        f"{(q75 - q25) / med * 100:.2f},{len(v)},"
                        + ",".join(f"{p:.1f}" for p in pct) + f",{1e3 / med:.0f}\n")
                print(f"SUMMARY M={M:<5} {mo:<14} median {med:.4f} ms/image  IQR "
                      f"{(q75 - q25) / med * 100:.2f} %  range {lo:.4f}-{hi:.4f}"
                      + ("  stages q/l1/l1p/l2/l2p % " + " ".join(f"{p:.1f}" for p in pct)
                         if mo.endswith("_timed") else ""))

    # expectations (prediction X2-X6; X1 is read from build_log.txt)
    exp = []
    bl = open(os.path.join(CDIR, "build_log.txt")).read()
    import re
    mac = {f: int(re.search(rf"{f}: \d+ instructions, \d+ NEON integer instructions, (\d+)", bl).group(1))
           for f in ("forward_scalar", "forward_autovec", "forward_neon")}
    vec_l1 = "mlp_plain.c" in bl and "loop vectorized" in bl
    exp.append(("X1 vectorization proof", vec_l1 and mac["forward_autovec"] > 0
                and mac["forward_neon"] > 0 and mac["forward_scalar"] == 0, str(mac)))
    exp.append(("X2 neon < autovec < scalar at M=1000",
                summ[(1000, "neon")] < summ[(1000, "autovec")] < summ[(1000, "scalar")],
                f"{summ[(1000, 'neon')]:.4f} {summ[(1000, 'autovec')]:.4f} {summ[(1000, 'scalar')]:.4f}"))
    x3 = {v: summ[(1, v)] / summ[(1000, v)] for v in ("scalar", "autovec", "neon")}
    exp.append(("X3 M=1 within +30 % of M=1000", all(r <= 1.3 for r in x3.values()),
                " ".join(f"{k} {r:.3f}" for k, r in x3.items())))
    sp = summ[(1000, "neon")] / summ[(1000, "neon2t")]
    exp.append(("X4 neon2t speed-up 1.5-2.0x at M=1000", 1.5 <= sp <= 2.0, f"{sp:.2f}x"))
    iq = []
    for M, _ in CONFIGS:
        for v in C_VARIANTS:
            vv = [r[6] for r in allrows if r[0] == M and r[1] == v and not r[3]]
            if vv:
                q25, q75 = np.percentile(vv, 25), np.percentile(vv, 75)
                iq.append((q75 - q25) / np.median(vv) * 100)
    exp.append(("X5 IQR <= 5 %", max(iq) <= 5.0, f"max {max(iq):.2f} %"))
    x6 = [(M, v, X1B[M] / summ[(M, v)]) for M, _ in CONFIGS for v in C_VARIANTS if (M, v) in summ]
    exp.append(("X6 every C variant faster than X1b", all(r > 1 for *_, r in x6),
                " ".join(f"M{M}:{v}:{r:.2f}x" for M, v, r in x6)))
    for name, okk, det in exp:
        print(f"EXPECT {'PASS' if okk else 'FAIL'}  {name}: {det}")

    print("COMPARE ms/image (median): M, C scalar, C autovec, C neon, C neon2t, NumPy f32, X1a, X1b")
    for M, _ in CONFIGS:
        g = lambda mo: f"{summ[(M, mo)]:.4f}" if (M, mo) in summ else "n/a"  # noqa: E731
        print(f"COMPARE {M}, {g('scalar')}, {g('autovec')}, {g('neon')}, {g('neon2t')}, "
              f"{g('numpy_f32')}, {X1A[M]}, {X1B[M]}")
    print(f"checks failed: {len(bad_checks)} {bad_checks}   end {time.strftime('%Y-%m-%d %H:%M:%S %Z')}")
    print(f"RESULT: {'PASS' if not bad_checks else 'FAIL'}")
    return 0 if not bad_checks else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
