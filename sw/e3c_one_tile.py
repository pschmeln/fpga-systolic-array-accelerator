"""E3c, board side: send tiles through the AXI DMA and check them bit-exact.

Needs, in the same folder on the board:
  accel.bit, accel.hwh          (overlays/e3b)
  golden_model.py               (python/golden_model.py, the reference)
  array_tests.txt, axi_tests.txt (tb/vectors/, the E3a job list)
Run:   sudo python3 e3c_one_tile.py        (or %run e3c_one_tile.py in Jupyter)

One job = one weight tile W (8x8 int8) and M activation rows A (M x 8 int8).
Input buffer, exactly the E3a testbench's stream: np.flipud(W) rows, then A
rows, one 64-bit beat per row. Output buffer: Y = A @ W as M x 8 int32,
row-major (4 beats per row). Per job:
  1. write M to the wrapper (0x08)
  2. arm S2MM (receive) with the output buffer, then MM2S (send) with the
     input buffer. The wrapper holds s_axis_tready low while idle, so MM2S
     prefetches and waits.
  3. write START (0x00 = 1)
  4. poll the wrapper's DONE and both DMA channels' idle bits, with a
     timeout. On a timeout: dump registers, stop. No reset, no reboot.
  5. invalidate the output buffer's cache lines, compare with
     golden_model.matmul_int8 (computed here, on the board) and with the Y
     stored in the vector file, then check the cycle counters.

Cache handling is explicit: the input buffer is flushed before MM2S, and the
output buffer is filled with a sentinel, flushed (so no dirty line can later
overwrite the DMA's data), then invalidated after the DMA finishes.

Checks per job (all must hold for PASS):
  data    Y_hw == matmul_int8(A, W) (and == the file's Y, where there is one)
  status  wrapper STATUS == DONE only (no TLAST_ERR); no DMA error bits;
          S2MM_LENGTH reads back 32*M bytes
  adv     CYC_ADV == M + 2N - 2
  ident   CYC_TOTAL == N + ADV + IN_WAIT + OUT_WAIT + (B-1)*M + 1
Reported, not a pass/fail check: CYC_TOTAL vs the clean prediction
3N - 1 + B*M (it differs only by the wait cycles, which depend on the DMA).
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

N, B = 8, 4                            # array size; output beats per int32 row
INFO_EXPECTED = 0x08200808
CTRL, STATUS, MREG, CYC_TOTAL, CYC_ADV, IN_WAIT, OUT_WAIT, INFO = range(0, 0x20, 4)
MM2S_DMASR, S2MM_DMASR, S2MM_LENGTH = 0x04, 0x34, 0x58
DMA_ERR_BITS = 0x70                    # DMAIntErr | DMASlvErr | DMADecErr
TIMEOUT_S = 2.0
SENTINEL = np.int32(0x5A5A5A5A)
RANDOM_SEED = 20261218
RANDOM_M = (1, 2, 8, 16, 64, 256, 1024)


def load_cases(path):
    """Parse the E3a vector format: CASE / M K N / A / W / Y."""
    cases, cur = [], None
    for line in open(path):
        tok = line.split()
        if not tok or tok[0].startswith("#") or tok[0] == "NCASES":
            continue
        if tok[0] == "CASE":
            cur = {"name": tok[1]}
            cases.append(cur)
        elif tok[0] == "M":
            cur["M"], cur["K"], cur["N"] = int(tok[1]), int(tok[3]), int(tok[5])
        else:
            cur[tok[0]] = np.array(tok[1:], dtype=np.int64)
    out = []
    for c in cases:
        A = c["A"].reshape(c["M"], c["K"]).astype(np.int8)
        W = c["W"].reshape(c["K"], c["N"]).astype(np.int8)
        Y = c["Y"].reshape(c["M"], c["N"]).astype(np.int32)
        out.append((c["name"], A, W, Y))
    return out


def build_jobs():
    jobs = []
    for f in ("array_tests.txt", "axi_tests.txt"):
        jobs += [(f"{f.split('_')[0]}:{n}", A, W, Y)
                 for n, A, W, Y in load_cases(os.path.join(HERE, f))]
    rng = np.random.default_rng(RANDOM_SEED)
    for m in RANDOM_M:
        A = rng.integers(-128, 128, (m, N)).astype(np.int8)
        W = rng.integers(-128, 128, (N, N)).astype(np.int8)
        jobs.append((f"random:M{m}", A, W, None))
    return jobs


class Accel:
    def __init__(self, bit):
        self.ol = Overlay(bit, download=True)
        self.dma = self.ol.axi_dma
        self.acc = pynq.MMIO(self.ol.ip_dict["systolic"]["phys_addr"], 0x20)
        self.dregs = self.dma.mmio

    def regs(self):
        return {name: self.acc.read(off) for name, off in
                (("STATUS", STATUS), ("M", MREG), ("CYC_TOTAL", CYC_TOTAL),
                 ("CYC_ADV", CYC_ADV), ("IN_WAIT", IN_WAIT),
                 ("OUT_WAIT", OUT_WAIT))}

    def dma_regs(self):
        return {"MM2S_DMASR": self.dregs.read(MM2S_DMASR),
                "S2MM_DMASR": self.dregs.read(S2MM_DMASR),
                "S2MM_LENGTH": self.dregs.read(S2MM_LENGTH)}

    def run(self, A, W):
        """One job. Returns (Y, wrapper regs, dma regs, seconds)."""
        M = A.shape[0]
        inb = allocate(shape=(N + M, N), dtype=np.int8)
        outb = allocate(shape=(M, N), dtype=np.int32)
        try:
            inb[:N] = np.flipud(W)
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
                done = self.acc.read(STATUS) & 1
                if (done and self.dma.recvchannel.idle
                        and self.dma.sendchannel.idle):
                    break
                if time.perf_counter() - t0 > TIMEOUT_S:
                    raise TimeoutError(f"job did not finish in {TIMEOUT_S} s: "
                                       f"wrapper {self.regs()} dma {self.dma_regs()}")
            dt = time.perf_counter() - t0
            outb.invalidate()
            return np.array(outb), self.regs(), self.dma_regs(), dt
        finally:
            inb.freebuffer()
            outb.freebuffer()


def check_job(name, A, W, Y_file, Y_hw, r, d):
    M = A.shape[0]
    Y_gold = matmul_int8(A, W)
    fails = []
    if not np.array_equal(Y_hw, Y_gold):
        bad = np.argwhere(Y_hw != Y_gold)
        fails.append(f"data: {len(bad)} of {Y_gold.size} differ, first at "
                     f"{tuple(bad[0])} hw={Y_hw[tuple(bad[0])]} "
                     f"gold={Y_gold[tuple(bad[0])]}")
    if Y_file is not None and not np.array_equal(Y_file, Y_gold):
        fails.append("vector file Y != golden_model on the board")
    if r["STATUS"] != 0x1:
        fails.append(f"STATUS {r['STATUS']:#x} (want 0x1 = DONE only)")
    if (d["MM2S_DMASR"] | d["S2MM_DMASR"]) & DMA_ERR_BITS:
        fails.append(f"DMA error bits {d}")
    if d["S2MM_LENGTH"] != 32 * M:
        fails.append(f"S2MM_LENGTH {d['S2MM_LENGTH']} want {32 * M}")
    if r["M"] != M:
        fails.append(f"M register {r['M']} want {M}")
    if r["CYC_ADV"] != M + 2 * N - 2:
        fails.append(f"CYC_ADV {r['CYC_ADV']} want {M + 2 * N - 2}")
    ident = N + r["CYC_ADV"] + r["IN_WAIT"] + r["OUT_WAIT"] + (B - 1) * M + 1
    if r["CYC_TOTAL"] != ident:
        fails.append(f"identity: CYC_TOTAL {r['CYC_TOTAL']} != {ident}")
    return fails


def main():
    print(f"pynq {pynq.__version__}   start {time.strftime('%Y-%m-%d %H:%M:%S %Z')}")
    accel = Accel(os.path.join(HERE, "accel.bit"))
    globals()["accel"] = accel          # for the notebook: accel.run(A, W)
    fclk = Clocks.fclk0_mhz
    info = accel.acc.read(INFO)
    print(f"FCLK0 = {fclk:.3f} MHz   INFO = {info:#010x}   "
          f"systolic @ {accel.ol.ip_dict['systolic']['phys_addr']:#x}   "
          f"axi_dma @ {accel.ol.ip_dict['axi_dma']['phys_addr']:#x}")
    probe = allocate(shape=(8,), dtype=np.int8)
    print(f"allocate(): cacheable={getattr(probe, 'cacheable', '?')} "
          f"(flush/invalidate are called either way)")
    probe.freebuffer()
    if abs(fclk - 100.0) > 1e-3 or info != INFO_EXPECTED:
        print("RESULT: FAIL  wrong clock or wrong design loaded; no jobs run")
        return 1

    jobs = build_jobs()
    rows, n_fail = [], 0
    hdr = ("pass,job,M,cyc_total,predicted_clean,cyc_adv,in_wait,out_wait,"
           "s2mm_bytes,wall_us,result")
    print("CSV " + hdr)
    # Pass 1 in order, pass 2 in reverse (state must not leak between jobs).
    for pss, order in ((1, jobs), (2, jobs[::-1])):
        for name, A, W, Y_file in order:
            M = A.shape[0]
            try:
                Y_hw, r, d, dt = accel.run(A, W)
            except TimeoutError as e:
                print(f"STALL  pass {pss} {name} M={M}: {e}")
                print("RESULT: FAIL (stalled DMA; stopped, no reset/reboot)")
                return 2
            fails = check_job(name, A, W, Y_file, Y_hw, r, d)
            n_fail += bool(fails)
            res = "PASS" if not fails else "FAIL: " + "; ".join(fails)
            row = (f"{pss},{name},{M},{r['CYC_TOTAL']},{3 * N - 1 + B * M},"
                   f"{r['CYC_ADV']},{r['IN_WAIT']},{r['OUT_WAIT']},"
                   f"{d['S2MM_LENGTH']},{dt * 1e6:.0f},{res}")
            rows.append(row)
            print("CSV " + row)
            globals()["last"] = dict(name=name, A=A, W=W, Y_hw=Y_hw,
                                     Y_gold=matmul_int8(A, W), regs=r)
            if name == "axi:mnist_l1_k50_n0" and pss == 1:
                globals()["mnist_tile"] = dict(globals()["last"])

    with open(os.path.join(HERE, "e3c_jobs.csv"), "w") as f:
        f.write(hdr + "\n" + "\n".join(rows) + "\n")
    total = len(rows)
    clean = sum(1 for x in rows if x.split(",")[3] == x.split(",")[4])
    maxm = max(A.shape[0] for _, A, _, _ in jobs)
    print(f"jobs {total} ({len(jobs)} distinct x 2 passes), max M {maxm}, "
          f"bit-exact and all checks passed: {total - n_fail}/{total}; "
          f"CYC_TOTAL == clean prediction 3N-1+4M: {clean}/{total}")
    print(f"RESULT: {'PASS' if n_fail == 0 else 'FAIL'}")
    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    rc = main()
    if "ipykernel" not in sys.modules:
        sys.exit(rc)
