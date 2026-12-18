"""B2 tool-version check, board side: load the Vivado 2025.1 overlay on PYNQ 3.1.

Put gpio_test.bit and gpio_test.hwh in the same folder as this file on the
board (same base name, the .hwh is required), then either paste this file into
a Jupyter cell or run:   sudo python3 b2_gpio_test.py

It checks, in order:
  1. the overlay loads (bitstream download + .hwh parse) without an exception
  2. PYNQ found the AXI GPIO at the address Vivado assigned (0x41200000)
  3. the PL clock was set from the .hwh (FCLK0 = 100 MHz)
  4. all 16 LED patterns can be written over AXI and read back
  5. a visible walk across LD0..LD3, so you can see the pins are right
and prints one PASS/FAIL line per check.
"""
import os
import time

import pynq
from pynq import Overlay
from pynq.ps import Clocks

HERE = os.path.dirname(os.path.abspath(globals().get("__file__", "./x")))
BIT = os.path.join(HERE, "gpio_test.bit")
EXPECTED_BASE = 0x41200000
DATA = 0x0  # AXI GPIO channel 1 data register

results = []


def check(name, ok, detail=""):
    results.append(ok)
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}")


print(f"pynq {pynq.__version__}")
ol = Overlay(BIT)                                   # 1: raises if it can't load
check("overlay loaded", ol.is_loaded(), BIT)

ip = ol.ip_dict.get("leds_gpio")
base = ip["phys_addr"] if ip else None
check("AXI GPIO found at expected address", base == EXPECTED_BASE,
      f"ip_dict keys={list(ol.ip_dict)} phys_addr={hex(base) if base else None}")

fclk0 = Clocks.fclk0_mhz
check("FCLK0 set from .hwh", abs(fclk0 - 100.0) < 1.0, f"fclk0 = {fclk0:.3f} MHz")

gpio = ol.leds_gpio
bad = []
for v in range(16):
    gpio.write(DATA, v)
    r = gpio.read(DATA) & 0xF
    if r != v:
        bad.append((v, r))
check("write/read-back of all 16 patterns", not bad, f"mismatches={bad}")

print("watch the LEDs: LD0, LD1, LD2, LD3 one at a time, 3 times, then all on")
for _ in range(3):
    for i in range(4):
        gpio.write(DATA, 1 << i)
        time.sleep(0.4)
gpio.write(DATA, 0xF)

print(f"RESULT: {'PASS' if all(results) else 'FAIL'}  "
      f"({sum(results)}/{len(results)} checks)")
