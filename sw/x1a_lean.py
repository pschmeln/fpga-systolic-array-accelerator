"""X1a, board side: the lean software driver, measured with E5's method.

Same overlay (E3b), same Python/PYNQ on the A9, same network, same 800 8x8
jobs per batch as E3d/E4/E5. Only the driver software changes:

  E3d driver (the E5 "before")             lean driver (this file)
  ---------------------------------------  ---------------------------------------
  one small DMA buffer pair, reused by     one input and one output buffer PER
  every job                                LAYER holding ALL jobs of the batch
  weights + activations copied per job     weight tiles written once at allocation;
                                           per batch one vectorized write of the
                                           activation rows (broadcast over n-tiles)
  4 cache syncs per job (flush in,         4 per batch: flush L1 in, invalidate
  sentinel flush, PYNQ's 2nd flush in      L1 out, flush L2 in, invalidate L2 out
  transfer(), invalidate) = 3,200/batch
  sentinel fill of the output per job      none
  PYNQ transfer() + MMIO.read/write        DMA registers written directly through
  (~21 us per register access)             the MMIO's NumPy view; M written once
                                           per layer per batch
  poll wrapper STATUS + 2 DMA idle props   poll ONE register (S2MM_DMASR: idle and
                                           error bits in one read)
  8 register reads + checks per job        none in "lean"; all of them, checked
                                           per job, in the "lean_counted" mode
  k-tile sum: 800 int64 adds per batch     one NumPy reduction over the output
                                           buffer (int32; |sum| < 2^31, see ksum)
  requant masks rebuilt every call         precomputed once (same arithmetic)

Modes, interleaved repeat by repeat on the same images (as in E5):
  e5plain       the unmodified E3d driver (BoardMLP.forward): the same-session
                "before"
  lean          the lean driver, no timers: the X1a end-to-end of record
  lean_timed    the same code with batch-level timestamps (~16 per batch)
  lean_counted  the same code + per-job reads and checks of STATUS, MM2S
                DMASR, S2MM length and the four counters (CYC_TOTAL must be
                23+4M, waits 0): gives the array time from the counters
Every image of every repeat, every mode, is checked bit-exact (xq, acc1, a1q,
acc2, scores, class) against the golden model on the board and the PC golden
tensors. Then all 10,000 test images run under the lean driver:
  all10k_M100   lean_counted + per-tile check vs golden_model.matmul_int8
  all10k_M1000  lean (no counters)
both must be 10,000/10,000 bit-exact and 98.01 %.

Needs, in the same folder on the board:
  accel.bit, accel.hwh (overlays/e3b), e4_data.npz (python/e4_export.py),
  e3d_mlp.py, e5_timing.py (sw/), golden_model.py, quantize.py, data.py
Run:   sudo python3 x1a_lean.py          (or %run x1a_lean.py in Jupyter)
       sudo python3 x1a_lean.py quick    (2 timed repeats, first 1,000 images)
Writes x1a_env.txt, x1a_calib.csv, x1a_reps.csv, x1a_summary.csv,
       x1a_jobs_M<M>.csv, x1a_10k_runs.csv, x1a_10k_images.csv.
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
                     INFO_EXPECTED, MM2S_DMASR, MREG, N, OUT_WAIT, QMAX,
                     S2MM_DMASR, S2MM_LENGTH, STATUS, TENSORS, BoardMLP,
                     Fabric, check_int32, compare, golden_on_board)
from e5_timing import environment, stats  # noqa: E402  (same env logging)
from golden_model import matmul_int8      # noqa: E402

# AXI DMA simple-mode registers (32-bit addressing: no MSB registers)
MM2S_SA, MM2S_LEN, S2MM_DA = 0x18, 0x28, 0x48
SR_IDLE, SR_ERR = 0x02, 0x70
CACHEABLE = True                 # lean buffers are cacheable (see LayerBufs)
POLL_LIMIT = 200000             # polls per job before giving up (~1 s)
CONFIGS = [(1, 10), (100, 100), (1000, 1000)]   # same as E5
REPS, WARMUP = 7, 1                             # same as E5
MODES = ("e5plain", "lean", "lean_timed", "lean_counted")
EXPECTED_CORRECT = 9801
STAGES = ("quantize", "l1_fill", "l1_flush", "l1_jobs", "l1_invalidate", "l1_ksum",
          "l1_post", "l2_fill", "l2_flush", "l2_jobs", "l2_invalidate", "l2_ksum",
          "l2_post")
GROUP = {"quantize": "a9_network", "l1_post": "a9_network", "l2_post": "a9_network",
         "l1_ksum": "a9_network", "l2_ksum": "a9_network",
         "l1_fill": "dma_in_sw", "l2_fill": "dma_in_sw",
         "l1_flush": "dma_in_sw", "l2_flush": "dma_in_sw",
         "l1_invalidate": "dma_out_sw", "l2_invalidate": "dma_out_sw",
         "jobs_minus_fabric": "control_sw", "fabric": "array_hw",
         "residual": "python_glue"}
clk = time.perf_counter_ns


# ---------------------------------------------------------------------------
# Buffers for one layer at one batch size: every job of the batch side by side
# ---------------------------------------------------------------------------
class LayerBufs:
    """Job j = c*Kt + k uses weight tile Wp[8k:8k+8, 8c:8c+8] and activation
    columns 8k:8k+8. Input bytes of job j: inb[j] = 8 flipped weight rows, then
    M activation rows (one contiguous DMA transfer, as in E3d). Output: outb[j]
    = the M x 8 int32 tile."""

    def __init__(self, W, M):
        K, C = W.shape
        self.K, self.C, self.M = K, C, M
        self.Kt, self.Ct = -(-K // N), -(-C // N)
        J = self.Ct * self.Kt
        Wp = np.zeros((self.Kt * N, self.Ct * N), np.int8)
        Wp[:K, :C] = W
        self.Wp = Wp
        # cacheable=True: PYNQ's default allocate() maps the buffer
        # NON-cacheable (pynq 3.1.1: cacheable=0 -> XRT 'normal' BO; the
        # buffer's .cacheable property still says True). NumPy reads from such
        # memory are ~4x slower; with a cacheable buffer the flush/invalidate
        # below do real cache maintenance and are required for correctness.
        self.inb = allocate(shape=(J, N + M, N), dtype=np.int8, cacheable=CACHEABLE)
        self.outb = allocate(shape=(J, M, N), dtype=np.int32, cacheable=CACHEABLE)
        in4 = np.asarray(self.inb).reshape(self.Ct, self.Kt, N + M, N)
        tiles = Wp.reshape(self.Kt, N, self.Ct, N).transpose(2, 0, 1, 3)  # (Ct,Kt,k,c)
        in4[:, :, :N, :] = tiles[:, :, ::-1, :]          # np.flipud of every tile
        in4[:, :, N:, :] = 0
        np.asarray(self.outb)[:] = 0
        self.inb.flush()                                 # weights reach DDR once
        self.outb.flush()                                # no dirty lines ever after
        self.act = in4[:, :, N:, :]                      # (Ct, Kt, M, 8) view
        self.out4 = np.asarray(self.outb).reshape(self.Ct, self.Kt, M, N)
        pin, pout = self.inb.physical_address, self.outb.physical_address
        self.in_len, self.out_len = (N + M) * N, M * N * 4
        self.addrs = [(pout + j * self.out_len, pin + j * self.in_len) for j in range(J)]

    def free(self):
        self.inb.freebuffer()
        self.outb.freebuffer()


class LeanFabric:
    def __init__(self, fab):
        self.fab = fab                       # the loaded overlay (E3d Fabric)
        # Register access through a memoryview of PYNQ's own mmap'd uint32
        # array: one aligned 32-bit load/store per access, like PYNQ's
        # MMIO.read/write (which index the same array), minus its Python checks.
        self.wr = memoryview(fab.acc.array).cast("B").cast("I")
        self.dr = memoryview(fab.dregs.array).cast("B").cast("I")
        self.bufs = {}
        self.jobs = []                       # counted mode: (M, cyc, adv, in_w, out_w)
        self.polls = 0
        self.counted = False
        self.check_tiles = False

    def layer(self, name, W, M):
        key = (name, M)
        if key not in self.bufs:
            self.bufs[key] = LayerBufs(W, M)
        return self.bufs[key]

    def free(self):
        for L in self.bufs.values():
            L.free()
        self.bufs = {}

    def run_jobs(self, L, M):
        wr, dr = self.wr, self.dr
        i_sa, i_ml, i_da, i_sl = MM2S_SA >> 2, MM2S_LEN >> 2, S2MM_DA >> 2, S2MM_LENGTH >> 2
        i_ssr, i_msr, i_ctrl = S2MM_DMASR >> 2, MM2S_DMASR >> 2, CTRL >> 2
        olen, ilen = L.out_len, L.in_len
        counted = self.counted
        wr[MREG >> 2] = M                    # once per layer per batch
        polls = 0
        for da, sa in L.addrs:
            dr[i_da] = da                    # arm S2MM (results)
            dr[i_sl] = olen
            dr[i_sa] = sa                    # start MM2S (weights + activations)
            dr[i_ml] = ilen
            wr[i_ctrl] = 1                   # START
            p = 0
            while True:                      # one register: idle + error bits
                p += 1
                s = int(dr[i_ssr])
                if s & SR_IDLE:
                    break
                if s & SR_ERR or p > POLL_LIMIT:
                    raise RuntimeError(f"S2MM_DMASR {s:#x} after {p} polls (M={M})")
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
                if adv != M + 2 * N - 2:
                    bad.append(f"CYC_ADV {adv} want {M + 2 * N - 2}")
                if bad:
                    raise RuntimeError("job check failed: " + "; ".join(bad))
                self.jobs.append((M, cyc, adv, iw, ow))
        err = (int(dr[i_msr]) | int(dr[i_ssr])) & SR_ERR   # once per batch
        if err:
            raise RuntimeError(f"DMA error bits {err:#x} after the batch")
        self.polls += polls

    def matmul(self, name, A, W, rec=None):
        """(M, K) int8 @ (K, C) int8 -> (M, C) int64, all jobs of the layer."""
        M = A.shape[0]
        L = self.layer(name, W, M)
        t0 = clk() if rec is not None else 0
        if A.shape[1] != L.Kt * N:                       # pad K (not hit by MNIST)
            Ap = np.zeros((M, L.Kt * N), np.int8)
            Ap[:, :A.shape[1]] = A
            A = Ap
        L.act[...] = A.reshape(M, L.Kt, N).transpose(1, 0, 2)   # broadcast over Ct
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
                for k in range(L.Kt):
                    want = matmul_int8(A[:, k * N:(k + 1) * N],
                                       L.Wp[k * N:(k + 1) * N, c * N:(c + 1) * N])
                    if not np.array_equal(L.out4[c, k], want):
                        raise RuntimeError(f"tile c={c} k={k} != matmul_int8")
        # k-tile sum. int32 is exact here: one tile entry is at most
        # 8*127*128 in magnitude, a layer has at most 98 k-tiles, so
        # |sum| <= 98*8*127*128 = 12.7M < 2^31 (and an overflow would show
        # in the bit-exact check of acc1/acc2).
        s = L.out4.sum(axis=1, dtype=np.int32)            # (Ct, M, 8)
        out = s.transpose(1, 0, 2).reshape(M, L.Ct * N)[:, :L.C].astype(np.int64)
        if rec is not None:
            t5 = clk()
            rec[name + "_fill"] += t1 - t0
            rec[name + "_flush"] += t2 - t1
            rec[name + "_jobs"] += t3 - t2
            rec[name + "_invalidate"] += t4 - t3
            rec[name + "_ksum"] += t5 - t4
        return out


class Requant:
    """e3d_mlp.requant with the per-column masks and constants precomputed.
    Same arithmetic: n >= 0: ((acc*m0 + 2^30) >> 31 + rnd) >> n;
    n < 0: ((acc << -n) * m0 + 2^30) >> 31."""

    def __init__(self, m0, n):
        m0 = np.asarray(m0, np.int64)
        n = np.asarray(n, np.int64)
        self.C = len(n)
        self.pos, self.neg = np.flatnonzero(n >= 0), np.flatnonzero(n < 0)
        self.all_pos = len(self.neg) == 0
        np_ = n[self.pos][None, :]
        self.m0p, self.np_ = m0[self.pos][None, :], np_
        self.rnd = np.where(np_ > 0, np.left_shift(1, np.maximum(np_ - 1, 0)), 0)
        nn = -n[self.neg][None, :]
        self.m0n, self.nn = m0[self.neg][None, :], nn
        self.limit = np.iinfo(np.int64).max >> (31 + nn)

    def __call__(self, acc):
        if self.all_pos:
            return (((acc * self.m0p + (1 << 30)) >> 31) + self.rnd) >> self.np_
        out = np.empty_like(acc)
        if len(self.pos):
            out[:, self.pos] = (((acc[:, self.pos] * self.m0p + (1 << 30)) >> 31)
                                + self.rnd) >> self.np_
        a = acc[:, self.neg]
        if np.any(np.abs(a) > self.limit):
            raise OverflowError("int64 overflow in requant with n < 0")
        out[:, self.neg] = (((a << self.nn) * self.m0n) + (1 << 30)) >> 31
        return out


class LeanMLP:
    def __init__(self, lean, d):
        self.f = lean
        self.W1q, self.W2q = d["W1q"], d["W2q"]
        self.b1q = d["b1q"].astype(np.int64)
        self.b2q = d["b2q"].astype(np.int64)
        self.s_x = float(d["s_x"])
        self.rq1 = Requant(d["m1_mult"], d["m1_shift"])
        self.rq2 = Requant(d["m2_mult"], d["m2_shift"])

    def forward(self, x, rec=None):
        t0 = clk() if rec is not None else 0
        xq = np.clip(np.rint(x / self.s_x), -QMAX, QMAX).astype(np.int8)
        if rec is not None:
            t1 = clk()
        acc1 = self.f.matmul("l1", xq, self.W1q, rec) + self.b1q
        if rec is not None:
            t2 = clk()
        check_int32(acc1, "acc1")
        a1q = np.clip(self.rq1(np.maximum(acc1, 0)), 0, QMAX).astype(np.int8)
        if rec is not None:
            t3 = clk()
        acc2 = self.f.matmul("l2", a1q, self.W2q, rec) + self.b2q
        if rec is not None:
            t4 = clk()
        check_int32(acc2, "acc2")
        scores = self.rq2(acc2)
        pred = scores.argmax(axis=1)
        if rec is not None:
            t5 = clk()
            rec["quantize"] += t1 - t0
            rec["l1_post"] += t3 - t2
            rec["l2_post"] += t5 - t4
        return dict(xq=xq, acc1=acc1, a1q=a1q, acc2=acc2, scores=scores, pred=pred)


# ---------------------------------------------------------------------------
def calibrate(fab, lean, d):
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
    dr, wr = lean.dr, lean.wr
    i_ssr = S2MM_DMASR >> 2
    bench("pynq_mmio_read_dma_sr", lambda: fab.dregs.read(S2MM_DMASR), 20000)
    bench("memview_read_dma_sr", lambda: int(dr[i_ssr]), 20000)
    bench("memview_read_wrapper_status", lambda: int(wr[STATUS >> 2]), 20000)
    m = int(wr[MREG >> 2])
    bench("memview_write_wrapper_mreg", lambda: wr.__setitem__(MREG >> 2, m), 20000)
    for M in (1, 100, 1000):
        for name, W in (("l1", d["W1q"]), ("l2", d["W2q"])):
            L = lean.layer(name, W, M)
            kb_in, kb_out = L.inb.nbytes // 1024, L.outb.nbytes // 1024
            reps = 200 if M < 1000 else 50
            bench(f"flush_{name}_in_M{M}_{kb_in}KB", L.inb.flush, reps)
            bench(f"invalidate_{name}_out_M{M}_{kb_out}KB", L.outb.invalidate, reps)
    # for comparison: the same 24.5 MB buffer allocated the PYNQ default way
    # (non-cacheable, as in the E3d/E5 driver): sync cost and NumPy sum cost
    u = allocate(shape=(784, 1000, N), dtype=np.int32)
    bench("invalidate_uncached_default_24500KB", u.invalidate, 50)
    ua = np.asarray(u)
    bench("numpy_ksum_uncached_24500KB", lambda: ua.reshape(8, 98, 1000, N).sum(axis=1, dtype=np.int32), 5)
    ca = lean.layer("l1", d["W1q"], 1000).out4
    bench("numpy_ksum_cacheable_24500KB", lambda: ca.sum(axis=1, dtype=np.int32), 5)
    u.freebuffer()
    return rows


def run_batches(mode, x, M, plain, lean_mlp, lean, rec):
    hw = {t: [] for t in TENSORS}
    wall = 0
    for s in range(0, len(x), M):
        xb = x[s:s + M]
        ta = clk()
        if mode == "e5plain":
            out = plain.forward(xb)
        elif mode == "lean_timed":
            out = lean_mlp.forward(xb, rec)
        else:
            out = lean_mlp.forward(xb)
        wall += clk() - ta
        for t in TENSORS:
            hw[t].append(out[t])
    return {t: np.concatenate(v) for t, v in hw.items()}, wall


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def main(argv=()):
    quick = "quick" in argv
    reps = 2 if quick else REPS
    print(f"X1a start {time.strftime('%Y-%m-%d %H:%M:%S %Z')}  reps {reps}  warmup {WARMUP}")
    for fn in ("accel.bit", "accel.hwh", "e4_data.npz", "e3d_mlp.py", "e5_timing.py",
               "x1a_lean.py", "golden_model.py", "quantize.py", "data.py"):
        print(f"md5 {md5(os.path.join(HERE, fn))}  {fn}")
    d = dict(np.load(os.path.join(HERE, "e4_data.npz")))
    fab = Fabric(os.path.join(HERE, "accel.bit"))
    fab.check_tiles = False
    lean = LeanFabric(fab)
    fclk, info = Clocks.fclk0_mhz, fab.acc.read(INFO)
    env = environment()
    for ln in env:
        print("ENV " + ln)
    with open(os.path.join(HERE, "x1a_env.txt"), "w") as f:
        f.write("\n".join(env) + "\n")
    if abs(fclk - 100.0) > 1e-3 or info != INFO_EXPECTED:
        print("RESULT: FAIL  wrong clock or wrong design loaded; nothing run")
        return 1
    plain = BoardMLP(fab, d)
    lmlp = LeanMLP(lean, d)
    gold = golden_on_board(d)
    globals().update(fab=fab, lean=lean, plain=plain, lmlp=lmlp, data=d)

    cal = calibrate(fab, lean, d)
    with open(os.path.join(HERE, "x1a_calib.csv"), "w") as f:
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
    rep_rows, summary_rows, n_bad = [], [], 0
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
                lean.counted = mode == "lean_counted"
                lean.jobs, fab.jobs, lean.polls = [], [], 0
                rec = {s: 0 for s in STAGES}
                try:
                    hw, wall = run_batches(mode, x, M, plain, lmlp, lean, rec)
                except (TimeoutError, RuntimeError, OverflowError) as e:
                    print(f"STOP M={M} {mode} rep {r}: {e}")
                    print("RESULT: FAIL (stopped; no reset/reboot)")
                    return 2
                fails, ok = compare(hw, gb, pc)
                nb = -(-n // M)
                good = not fails and bool(ok.all())
                row = [M, mode, r, int(r < WARMUP), n, nb, wall / 1e9, wall / 1e6 / n,
                       int(ok.sum())]
                jobs = lean.jobs if mode == "lean_counted" else []
                if mode == "lean_counted":
                    cyc = sum(j[1] for j in jobs)
                    pcyc = sum(3 * N - 1 + B * j[0] for j in jobs)
                    iw, ow = sum(j[3] for j in jobs), sum(j[4] for j in jobs)
                    good &= len(jobs) == 800 * nb and cyc == pcyc and iw == 0 and ow == 0
                    row += [len(jobs), cyc, pcyc, iw, ow]
                    if r >= WARMUP:
                        last_counted = jobs
                else:
                    row += ["", "", "", "", ""]
                if mode == "lean_timed":
                    st = [rec[s] / 1e6 for s in STAGES]
                    calls = nb * (2 + 6 + 2 * 6)
                    ssum = sum(st)
                    row += st + [calls, ssum, wall / 1e6 - ssum]
                else:
                    row += [""] * (len(STAGES) + 3)
                row.append(lean.polls / (800 * nb) if mode.startswith("lean") else "")
                n_bad += not good
                if not good:
                    print(f"  CHECK FAIL M={M} {mode} rep {r}: {fails} jobs {len(jobs)}")
                rep_rows.append(row)
                if r >= WARMUP:
                    per_mode[mode].append(row)
                print(f"  M={M:<5} {mode:<12} rep {r}{' (warm-up)' if r < WARMUP else ''}: "
                      f"{wall / 1e6 / n:10.4f} ms/image  bit-exact {int(ok.sum())}/{n}  "
                      f"{'ok' if good else 'FAIL'}", flush=True)

        med = {m: np.median([row[cols.index("ms_per_image")] for row in per_mode[m]])
               for m in MODES}
        med_timed = med["lean_timed"]

        def add(item, group, vals_ms_total):
            v = np.asarray(vals_ms_total, float) / n
            m_, lo, hi, q1, q3 = stats(v)
            summary_rows.append((M, item, group, m_, lo, hi, q1, q3,
                                 100 * m_ / med_timed, len(v)))

        for m in MODES:
            add(f"end_to_end_{m}", "total", [row[cols.index("wall_s")] * 1e3 for row in per_mode[m]])
        T = per_mode["lean_timed"]
        C_ = per_mode["lean_counted"]
        for s in STAGES:
            add(s, GROUP.get(s, "job_loop"), [row[cols.index(f"{s}_ms")] for row in T])
        # array time from the counters of the counted mode (same images, same
        # buffers; every job 23+4M with zero waits is checked above)
        fab_ms = [row[cols.index("fabric_cycles")] / (fclk * 1e3) for row in C_]
        jobs_ms = [row[cols.index("l1_jobs_ms")] + row[cols.index("l2_jobs_ms")] for row in T]
        add("fabric", "array_hw", fab_ms)
        add("jobs_minus_fabric", "control_sw", [j - f for j, f in zip(jobs_ms, fab_ms)])
        add("residual", "python_glue", [row[cols.index("residual_ms")] for row in T])
        add("counted_minus_lean", "info",
            [c[cols.index("wall_s")] * 1e3 - l_[cols.index("wall_s")] * 1e3
             for c, l_ in zip(C_, per_mode["lean"])])
        print(f"M={M}: e5plain {med['e5plain']:.3f}  lean {med['lean']:.4f}  "
              f"lean_timed {med_timed:.4f}  lean_counted {med['lean_counted']:.4f} ms/image  "
              f"speed-up {med['e5plain'] / med['lean']:.1f}x", flush=True)
        with open(os.path.join(HERE, f"x1a_jobs_M{M}.csv"), "w") as f:
            f.write("job,M,cyc_total,cyc_adv,in_wait,out_wait\n")
            for k, j in enumerate(last_counted):
                f.write(f"{k}," + ",".join(str(int(v)) for v in j) + "\n")

    with open(os.path.join(HERE, "x1a_reps.csv"), "w") as f:
        f.write(rep_hdr + "\n")
        for row in rep_rows:
            f.write(",".join(f"{v:.6f}" if isinstance(v, (float, np.floating)) else str(v)
                             for v in row) + "\n")
    with open(os.path.join(HERE, "x1a_summary.csv"), "w") as f:
        f.write("M,item,group,median_ms_per_image,min,max,q1,q3,"
                "pct_of_lean_timed_end_to_end,n_reps\n")
        for s in summary_rows:
            f.write(f"{s[0]},{s[1]},{s[2]}," + ",".join(f"{v:.6f}" for v in s[3:9])
                    + f",{s[9]}\n")
    for s in summary_rows:
        print(f"SUMMARY {s[0]},{s[1]},{s[2]},{s[3]:.5f},{s[8]:.2f}")

    # --- all test images under the lean driver --------------------------------
    idx = np.arange(n_img)
    x_all, y_all = d["x_test"][idx], d["y_test"][idx]
    pc = {t: d[f"ref_test_{t}"][idx] for t in TENSORS}
    hdr10 = ("run,images,M,mode,tile_check,jobs_counted,jobs_clean,in_wait_sum,out_wait_sum,"
             "img_bit_exact,top1_agree,correct,accuracy_pct,scores_sha256_16,wall_s,"
             "ms_per_image,result")
    rows10, img_ok = [], {}
    for name, M, counted, tchk in (("all10k_M100", 100, True, True),
                                   ("all10k_M1000", 1000, False, False)):
        lean.counted, lean.check_tiles = counted, tchk
        lean.jobs = []
        try:
            hw, wall = run_batches("lean", x_all, M, plain, lmlp, lean, None)
        except (TimeoutError, RuntimeError, OverflowError) as e:
            print(f"STOP {name}: {e}")
            print("RESULT: FAIL (stopped; no reset/reboot)")
            return 2
        fails, ok = compare(hw, gb_all, pc)
        agree = int((hw["pred"] == gb_all["pred"]).sum())
        correct = int((hw["pred"] == y_all).sum())
        jobs = lean.jobs
        clean = sum(1 for m, c, *_ in jobs if c == 3 * N - 1 + B * m)
        iw, ow = sum(j[3] for j in jobs), sum(j[4] for j in jobs)
        nb = -(-n_img // M)
        want = EXPECTED_CORRECT if not quick else correct
        good = (not fails and ok.all() and agree == n_img and correct == want
                and (not counted or (len(jobs) == 800 * nb and clean == len(jobs)
                                     and iw == 0 and ow == 0)))
        n_bad += not good
        sha = hashlib.sha256(np.ascontiguousarray(hw["scores"], np.int64)
                             .tobytes()).hexdigest()[:16]
        row = (f"{name},{n_img},{M},{'lean_counted' if counted else 'lean'},{int(tchk)},"
               f"{len(jobs)},{clean},{iw},{ow},{int(ok.sum())}/{n_img},{agree}/{n_img},"
               f"{correct},{100 * correct / n_img:.2f},{sha},{wall / 1e9:.3f},"
               f"{wall / 1e6 / n_img:.4f},{'PASS' if good else 'FAIL ' + str(fails).replace(',', ';')}")
        rows10.append(row)
        img_ok[name] = (ok, hw["pred"])
        print("CSV10 " + row, flush=True)
    lean.counted = lean.check_tiles = False
    with open(os.path.join(HERE, "x1a_10k_runs.csv"), "w") as f:
        f.write(hdr10 + "\n" + "\n".join(rows10) + "\n")
    with open(os.path.join(HERE, "x1a_10k_images.csv"), "w") as f:
        f.write("index,label,golden_pred,pred_M100,bit_exact_M100,pred_M1000,bit_exact_M1000\n")
        a, b = img_ok["all10k_M100"], img_ok["all10k_M1000"]
        for i in range(n_img):
            f.write(f"{i},{int(y_all[i])},{int(gb_all['pred'][i])},{int(a[1][i])},"
                    f"{int(a[0][i])},{int(b[1][i])},{int(b[0][i])}\n")
    print(f"checks failed: {n_bad}   end {time.strftime('%Y-%m-%d %H:%M:%S %Z')}")
    print(f"RESULT: {'PASS' if n_bad == 0 else 'FAIL'}")
    lean.free()
    fab.free()
    return 0 if n_bad == 0 else 1


if __name__ == "__main__":
    rc = main(sys.argv[1:])
    if "ipykernel" not in sys.modules:
        sys.exit(rc)
