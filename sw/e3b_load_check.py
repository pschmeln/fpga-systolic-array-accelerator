"""E3b, board side: does the first accelerator overlay load? (No data moved.)

Put accel.bit and accel.hwh in the same folder as this file on the board
(same base name, the .hwh is required), then either paste this file into a
Jupyter cell or run:   sudo python3 e3b_load_check.py

It only loads the overlay and reads registers. It does NOT start the DMA or
the accelerator; sending a tile through is E3c. Checks, in order:
  1. the overlay loads (bitstream download + .hwh parse) without an exception
  2. ip_dict has the AXI DMA and the wrapper at the addresses Vivado assigned
  3. the PL clock was set from the .hwh (FCLK0 = 100 MHz)
  4. the wrapper answers on AXI-Lite: INFO = {OUT_W/8, ACC_W, DATA_W, N}
     = 0x08200808 for the 64-bit build, STATUS = 0 (idle, no job yet)
  5. the DMA answers on AXI-Lite: both channels' status registers readable,
     with the "halted" bit set (nothing started)
and prints one PASS/FAIL line per check.
"""
import os

import pynq
from pynq import Overlay
from pynq.ps import Clocks

HERE = os.path.dirname(os.path.abspath(globals().get("__file__", "./x")))
BIT = os.path.join(HERE, "accel.bit")
# Expected from results/e3b/address_map.txt (Vivado's assignment).
EXPECTED = {"axi_dma": 0x40400000, "systolic": 0x40000000}
INFO_EXPECTED = 0x08200808      # OUT_W/8 = 8, ACC_W = 32, DATA_W = 8, N = 8
REG_STATUS, REG_INFO = 0x04, 0x1C
MM2S_DMASR, S2MM_DMASR = 0x04, 0x34   # AXI DMA status registers (PG021)

results = []


def check(name, ok, detail=""):
    results.append(ok)
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}")


print(f"pynq {pynq.__version__}")
ol = Overlay(BIT, download=True)                    # 1: raises if it can't load
check("overlay loaded", ol.is_loaded(), BIT)

for name, want in EXPECTED.items():                 # 2
    ip = ol.ip_dict.get(name)
    got = ip["phys_addr"] if ip else None
    check(f"{name} at expected address", got == want,
          f"phys_addr={hex(got) if got is not None else None} want={hex(want)}")
print(f"      ip_dict keys = {sorted(ol.ip_dict)}")

fclk0 = Clocks.fclk0_mhz                            # 3
check("FCLK0 set from .hwh", abs(fclk0 - 100.0) < 1e-3, f"fclk0 = {fclk0:.3f} MHz")

acc = pynq.MMIO(EXPECTED["systolic"], 0x20)        # 4: reads only
info, status = acc.read(REG_INFO), acc.read(REG_STATUS)
check("wrapper INFO register", info == INFO_EXPECTED,
      f"INFO = {info:#010x} want {INFO_EXPECTED:#010x}")
check("wrapper STATUS idle", status == 0, f"STATUS = {status:#x}")

dma = pynq.MMIO(EXPECTED["axi_dma"], 0x60)          # 5: reads only
mm2s, s2mm = dma.read(MM2S_DMASR), dma.read(S2MM_DMASR)
check("DMA status registers readable, both halted", (mm2s & 1) and (s2mm & 1),
      f"MM2S_DMASR = {mm2s:#010x}  S2MM_DMASR = {s2mm:#010x}")

print(f"RESULT: {'PASS' if all(results) else 'FAIL'}  "
      f"({sum(results)}/{len(results)} checks)")
