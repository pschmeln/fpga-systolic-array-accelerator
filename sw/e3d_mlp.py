"""E3d, board side: the whole 784-64-10 int8 MLP on the board, bit-exact.

The fabric (E3b overlay, 8x8 systolic array behind an AXI DMA) does every
matrix multiply. The ARM does everything else:
  quantize the input  ->  tile layer 1 into 8x8 weight jobs, sum the k-tiles,
  add the bias  ->  ReLU  ->  requantize int32 -> int8  ->  tile layer 2,
  sum, add the bias  ->  rescale the 10 class scores  ->  argmax.

Needs, in the same folder on the board:
  accel.bit, accel.hwh             (overlays/e3b, unchanged)
  e3d_data.npz                     (python/e3d_export.py: model, images, PC golden)
  golden_model.py, quantize.py, data.py   (python/, the reference)
Run:   sudo python3 e3d_mlp.py         (or %run e3d_mlp.py in Jupyter)

What is compared, for every image of every run (all must hold for PASS):
  driver (fabric + ARM)  ==  golden on this ARM  ==  golden on the PC
on xq, acc1 (matmul + bias, before ReLU), a1q, acc2, the integer class scores
and the predicted class. "Golden" is quantize.QuantMLP.forward_int, which calls
golden_model.matmul_int8; it is the code that scored 98.01% in Phase 1.
Per job, also: the tile that came back equals matmul_int8 of that tile, the
wrapper STATUS is DONE only, no DMA error bits, S2MM length 32*M, and
CYC_TOTAL == 3N-1+4M (reported; the clean count holds only with no DMA waits).

The driver's requantize is its own vectorized code (requant() below), not
quantize.apply_multiplier, so the check tests it too.

Runs (all on the same loaded overlay):
  first100_M100   test images 0-99 as one batch of 100
  first100_M16    the same 100 images in batches of 16 (last batch 4)
  first8_M1       test images 0-7, one image per batch
  edge_M15        15 edge cases (near-ties, quantization flips, misclassified,
                  extreme accumulators, blank/saturated/checkerboard/noise)
  smoke_M1000     test images 0-999 as one batch of 1000 (smoke check of a
                  large batch; the full 10,000 is E4)
  *_nocheck       first100_M100 and first8_M1 again without the per-tile
                  golden check inside the timed loop (end-to-end checks stay)
Wall times are printed as a hint only (Python + MMIO polling dominate); they
are not a measurement for the paper. Per-stage timing is E5.
"""
import os
import sys
import time

import numpy as np
import pynq
from pynq import Overlay, allocate
from pynq.ps import Clocks

HERE = os.path.dirname(os.path.abspath(globals().get("__file__", "./x")))
sys.path.insert(0, HERE)
from golden_model import matmul_int8  # noqa: E402  (the reference)
from quantize import QuantMLP         # noqa: E402  (the reference MLP)

N, B = 8, 4                            # array size; output beats per int32 row
INFO_EXPECTED = 0x08200808
CTRL, STATUS, MREG, CYC_TOTAL, CYC_ADV, IN_WAIT, OUT_WAIT, INFO = range(0, 0x20, 4)
MM2S_DMASR, S2MM_DMASR, S2MM_LENGTH = 0x04, 0x34, 0x58
DMA_ERR_BITS = 0x70
TIMEOUT_S = 2.0
SENTINEL = np.int32(0x5A5A5A5A)
QMAX = 127


# ---------------------------------------------------------------------------
# The fabric: one job = one 8x8 weight tile + M activation rows (as in E3c)
# ---------------------------------------------------------------------------
class Fabric:
    """Holds the overlay and one pair of DMA buffers per batch size M."""

    def __init__(self, bit):
        self.ol = Overlay(bit, download=True)
        self.dma = self.ol.axi_dma
        self.acc = pynq.MMIO(self.ol.ip_dict["systolic"]["phys_addr"], 0x20)
        self.dregs = self.dma.mmio
        self.bufs = {}
        self.jobs = []          # one tuple per job: (M, cyc_total, adv, in_w, out_w)
        self.check_tiles = True

    def buffers(self, M):
        if M not in self.bufs:
            self.bufs[M] = (allocate(shape=(N + M, N), dtype=np.int8),
                            allocate(shape=(M, N), dtype=np.int32))
        return self.bufs[M]

    def free(self):
        for inb, outb in self.bufs.values():
            inb.freebuffer()
            outb.freebuffer()
        self.bufs = {}

    def tile(self, A, W):
        """Y = A @ W on the array. A: (M, 8) int8, W: (8, 8) int8."""
        M = A.shape[0]
        inb, outb = self.buffers(M)
        inb[:N] = np.flipud(W)          # weights, bottom row first
        inb[N:] = A
        inb.flush()
        outb[:] = SENTINEL
        outb.flush()
        self.acc.write(MREG, M)
        self.dma.recvchannel.transfer(outb)
        self.dma.sendchannel.transfer(inb)
        t0 = time.perf_counter()
        self.acc.write(CTRL, 1)
        while True:
            if (self.acc.read(STATUS) & 1 and self.dma.recvchannel.idle
                    and self.dma.sendchannel.idle):
                break
            if time.perf_counter() - t0 > TIMEOUT_S:
                raise TimeoutError(f"job M={M} did not finish in {TIMEOUT_S} s")
        outb.invalidate()
        Y = np.array(outb)
        st = self.acc.read(STATUS)
        cyc = self.acc.read(CYC_TOTAL)
        adv = self.acc.read(CYC_ADV)
        iw, ow = self.acc.read(IN_WAIT), self.acc.read(OUT_WAIT)
        err = (self.dregs.read(MM2S_DMASR) | self.dregs.read(S2MM_DMASR)) & DMA_ERR_BITS
        ln = self.dregs.read(S2MM_LENGTH)
        bad = []
        if st != 0x1:
            bad.append(f"STATUS {st:#x}")
        if err:
            bad.append(f"DMA error bits {err:#x}")
        if ln != 32 * M:
            bad.append(f"S2MM_LENGTH {ln} want {32 * M}")
        if adv != M + 2 * N - 2:
            bad.append(f"CYC_ADV {adv} want {M + 2 * N - 2}")
        if self.check_tiles and not np.array_equal(Y, matmul_int8(A, W)):
            bad.append("tile != matmul_int8")
        if bad:
            raise RuntimeError("job check failed: " + "; ".join(bad))
        self.jobs.append((M, cyc, adv, iw, ow))
        return Y

    def matmul(self, A, W):
        """(M, K) int8 @ (K, C) int8 -> (M, C) int64, tiled 8x8 on the array.

        K and C are zero-padded up to multiples of 8 (layer 2: C = 10 -> 16;
        the padded columns are dropped). n-tile outer, k-tile inner; the array
        starts every tile from zero, so the k-tile partial sums are added
        here, on the ARM, in int64.
        """
        M, K = A.shape
        C = W.shape[1]
        Kp, Cp = -(-K // N) * N, -(-C // N) * N
        Ap = np.zeros((M, Kp), np.int8)
        Ap[:, :K] = A
        Wp = np.zeros((Kp, Cp), np.int8)
        Wp[:K, :C] = W
        out = np.zeros((M, Cp), np.int64)
        for c0 in range(0, Cp, N):
            for k0 in range(0, Kp, N):
                out[:, c0:c0 + N] += self.tile(
                    np.ascontiguousarray(Ap[:, k0:k0 + N]), Wp[k0:k0 + N, c0:c0 + N])
        return out[:, :C]


# ---------------------------------------------------------------------------
# The ARM side of the network (the driver's own code, checked vs the golden)
# ---------------------------------------------------------------------------
def requant(acc, m0, n):
    """acc * m0 * 2**-(31+n) with the golden model's rounding, per column.

    n >= 0: round-to-nearest >>31 (add 2**30), then add 2**(n-1) and >>n
            (halves toward +inf); n < 0: shift the input left by -n first,
            then the rounded >>31. Same convention as quantize.apply_multiplier.
    """
    acc = np.asarray(acc, np.int64)
    m0 = np.asarray(m0, np.int64)[None, :]
    n = np.asarray(n, np.int64)
    out = np.empty_like(acc)
    pos = n >= 0
    if pos.any():
        np_ = n[pos][None, :]
        v = (acc[:, pos] * m0[:, pos] + (1 << 30)) >> 31
        rnd = np.where(np_ > 0, np.left_shift(1, np.maximum(np_ - 1, 0)), 0)
        out[:, pos] = (v + rnd) >> np_
    if (~pos).any():
        nn = -n[~pos][None, :]
        a = acc[:, ~pos]
        limit = np.iinfo(np.int64).max >> (31 + nn)
        if np.any(np.abs(a) > limit):
            raise OverflowError("int64 overflow in requant with n < 0")
        out[:, ~pos] = (((a << nn) * m0[:, ~pos]) + (1 << 30)) >> 31
    return out


def check_int32(v, name):
    if v.min() < np.iinfo(np.int32).min or v.max() > np.iinfo(np.int32).max:
        raise OverflowError(f"{name} outside int32")


class BoardMLP:
    def __init__(self, fabric, d):
        self.f = fabric
        self.W1q, self.W2q = d["W1q"], d["W2q"]
        self.b1q = d["b1q"].astype(np.int64)
        self.b2q = d["b2q"].astype(np.int64)
        self.s_x = float(d["s_x"])
        self.m1 = (d["m1_mult"], d["m1_shift"])
        self.m2 = (d["m2_mult"], d["m2_shift"])

    def forward(self, x):
        """x: (M, 784) float32 in [0, 1]. Returns every intermediate tensor."""
        xq = np.clip(np.rint(x / self.s_x), -QMAX, QMAX).astype(np.int8)
        acc1 = self.f.matmul(xq, self.W1q) + self.b1q      # fabric + ARM sum
        check_int32(acc1, "acc1")
        relu = np.maximum(acc1, 0)                          # ReLU on the ARM
        a1q = np.clip(requant(relu, *self.m1), 0, QMAX).astype(np.int8)
        acc2 = self.f.matmul(a1q, self.W2q) + self.b2q
        check_int32(acc2, "acc2")
        scores = requant(acc2, *self.m2)                    # no clip, as golden
        return dict(xq=xq, acc1=acc1, a1q=a1q, acc2=acc2, scores=scores,
                    pred=scores.argmax(axis=1))


def golden_on_board(d):
    """quantize.QuantMLP rebuilt from the exported integers (no calibration)."""
    q = QuantMLP.__new__(QuantMLP)
    q.bits = int(d["bits"])
    q.s_x, q.s_a1 = float(d["s_x"]), float(d["s_a1"])
    q.s_w1, q.s_w2 = d["s_w1"], d["s_w2"]
    q.W1q, q.W2q, q.b1q, q.b2q = d["W1q"], d["W2q"], d["b1q"], d["b2q"]
    q.m1_fx = [(int(m), int(n)) for m, n in zip(d["m1_mult"], d["m1_shift"])]
    q.m2_fx = [(int(m), int(n)) for m, n in zip(d["m2_mult"], d["m2_shift"])]

    def run(x):
        _, scores, _, acc2, xq, a1q = q.forward_int(x, fixed_point=True)
        acc1 = matmul_int8(xq, q.W1q).astype(np.int64) + q.b1q
        return dict(xq=xq, acc1=acc1, a1q=a1q, acc2=acc2, scores=scores,
                    pred=scores.argmax(axis=1))
    return run


TENSORS = ("xq", "acc1", "a1q", "acc2", "scores", "pred")


def compare(hw, gb, pc):
    """Per-tensor, per-image agreement. Returns (dict of fails, per-image ok)."""
    fails = {}
    ok = np.ones(hw["pred"].shape[0], bool)
    for t in TENSORS:
        a = np.asarray(hw[t]).astype(np.int64)
        g = np.asarray(gb[t]).astype(np.int64)
        p = np.asarray(pc[t]).astype(np.int64)
        row_hw = (a == g).reshape(a.shape[0], -1).all(axis=1)
        row_pc = (g == p).reshape(g.shape[0], -1).all(axis=1)
        ok &= row_hw & row_pc
        if not row_hw.all():
            fails[f"{t} driver!=golden"] = int((~row_hw).sum())
        if not row_pc.all():
            fails[f"{t} golden(board)!=golden(PC)"] = int((~row_pc).sum())
    return fails, ok


def main():
    print(f"pynq {pynq.__version__}   numpy {np.__version__}   "
          f"start {time.strftime('%Y-%m-%d %H:%M:%S %Z')}")
    d = dict(np.load(os.path.join(HERE, "e3d_data.npz")))
    fab = Fabric(os.path.join(HERE, "accel.bit"))
    globals()["fab"] = fab
    fclk, info = Clocks.fclk0_mhz, fab.acc.read(INFO)
    print(f"FCLK0 = {fclk:.3f} MHz   INFO = {info:#010x}")
    if abs(fclk - 100.0) > 1e-3 or info != INFO_EXPECTED:
        print("RESULT: FAIL  wrong clock or wrong design loaded; nothing run")
        return 1
    mlp = BoardMLP(fab, d)
    gold = golden_on_board(d)
    globals().update(mlp=mlp, gold=gold, data=d)

    def ref(prefix, idx):
        return {t: d[f"ref_{prefix}_{t}"][idx] for t in TENSORS}

    first100 = np.arange(100)
    runs = [  # name, image set, indices, batch size, per-tile check
        ("first100_M100", "test", first100, 100, True),
        ("first100_M16", "test", first100, 16, True),
        ("first8_M1", "test", np.arange(8), 1, True),
        ("edge_M15", "edge", np.arange(len(d["x_edge"])), len(d["x_edge"]), True),
        ("smoke_M1000", "test", np.arange(1000), 1000, True),
        # same images and checks on the outputs, without the per-tile golden
        # check inside the timed loop: the cleaner wall-time hint
        ("first100_M100_nocheck", "test", first100, 100, False),
        ("first8_M1_nocheck", "test", np.arange(8), 1, False),
    ]
    img_rows, run_rows, n_fail = [], [], 0
    print("CSV run,batches,images,M,jobs,jobs_clean,in_wait_sum,out_wait_sum,"
          "fabric_cycles,predicted_cycles,wall_s,wall_ms_per_image,"
          "img_bit_exact,top1_agree,result")
    for name, src, idx, M, tile_check in runs:
        fab.check_tiles = tile_check
        x_all = d[f"x_{src}"][idx]
        y_all = d[f"y_{src}"][idx]
        pc = ref(src, idx)
        fab.jobs = []
        hw = {t: [] for t in TENSORS}
        wall = 0.0
        try:
            for s in range(0, len(idx), M):
                xb = x_all[s:s + M]
                t0 = time.perf_counter()
                out = mlp.forward(xb)
                wall += time.perf_counter() - t0
                for t in TENSORS:
                    hw[t].append(out[t])
        except (TimeoutError, RuntimeError) as e:
            print(f"STOP  run {name}: {e}")
            print("RESULT: FAIL (stopped; no reset/reboot)")
            return 2
        hw = {t: np.concatenate(v) for t, v in hw.items()}
        gb = gold(x_all)
        fails, ok = compare(hw, gb, pc)
        agree = int((hw["pred"] == gb["pred"]).sum())
        jobs = fab.jobs
        clean = sum(1 for m, c, _, _, _ in jobs if c == 3 * N - 1 + B * m)
        cyc = sum(c for _, c, _, _, _ in jobs)
        pred_cyc = sum(3 * N - 1 + B * m for m, *_ in jobs)
        iw = sum(j[3] for j in jobs)
        ow = sum(j[4] for j in jobs)
        nb = -(-len(idx) // M)
        good = (not fails and ok.all() and agree == len(idx)
                and len(jobs) == 800 * nb)
        n_fail += not good
        res = "PASS" if good else "FAIL " + str(fails)
        row = (f"{name},{nb},{len(idx)},{M},{len(jobs)},{clean},{iw},{ow},"
               f"{cyc},{pred_cyc},{wall:.3f},{wall / len(idx) * 1e3:.2f},"
               f"{int(ok.sum())}/{len(idx)},{agree}/{len(idx)},{res}")
        run_rows.append(row)
        print("CSV " + row)
        for k, i in enumerate(idx):
            label = int(y_all[k])
            tag = (str(d["edge_names"][i]) if src == "edge" else "")
            img_rows.append(f"{name},{src},{int(i)},{tag},{label},"
                            f"{int(gb['pred'][k])},{int(hw['pred'][k])},"
                            f"{int(ok[k])}")
        globals()[name] = dict(hw=hw, golden=gb, labels=y_all, idx=idx)
        if name in ("first100_M100", "smoke_M1000"):
            lab = y_all >= 0
            print(f"  {name}: hw top-1 vs labels {int((hw['pred'] == y_all)[lab].sum())}"
                  f"/{int(lab.sum())} (informational; accuracy is E4)")
        if name == "edge_M15":
            for k, i in enumerate(idx):
                print(f"  edge {str(d['edge_names'][i]):<16} src {int(d['edge_src'][i]):>5} "
                      f"label {int(y_all[k]):>2} golden {int(gb['pred'][k])} "
                      f"hw {int(hw['pred'][k])} scores_hw {hw['scores'][k].tolist()} "
                      f"bit-exact {bool(ok[k])}")

    with open(os.path.join(HERE, "e3d_runs.csv"), "w") as f:
        f.write("run,batches,images,M,jobs,jobs_clean,in_wait_sum,out_wait_sum,"
                "fabric_cycles,predicted_cycles,wall_s,wall_ms_per_image,"
                "img_bit_exact,top1_agree,result\n" + "\n".join(run_rows) + "\n")
    with open(os.path.join(HERE, "e3d_images.csv"), "w") as f:
        f.write("run,set,index,edge_name,label,golden_pred,hw_pred,bit_exact_all\n"
                + "\n".join(img_rows) + "\n")
    print(f"runs {len(runs)}, failed {n_fail}")
    print(f"RESULT: {'PASS' if n_fail == 0 else 'FAIL'}")
    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    rc = main()
    if "ipykernel" not in sys.modules:
        sys.exit(rc)
