# B1: board bring-up and idle power (PYNQ-Z2, PYNQ v3.1.1)

Date: 2026-12-16. Repository commit at the time: `e2ab992` (no RTL or
software from this repo runs in B1; it checks the board and its stock image).

B1 answers two questions before any custom hardware goes on the board:

1. Does the board boot the official PYNQ v3.1.1 image, and does the stock
   `base` overlay load and respond to LEDs and buttons?
2. How much power does the whole board draw at idle, measured at its 12 V
   input? This was meant as the baseline for later power numbers (E6);
   E6 was dropped on 2026-12-25 without an energy result (`results/e6/README.md`).

## Files

| File | What it is |
| --- | --- |
| `raw/pynq_check_2026-12-16.txt` | Terminal and notebook output pasted from the board, plus the SD-card fingerprint taken on the PC |
| `raw/b1_check.py` | The two notebook cells that were run (Jupyter export, code only) |
| `raw/idle_power_2026-12-16.txt` | Idle power: highest and lowest meter readings over a 30 s window |
| `raw/idle_power_meter_photo_2026-12-16.jpg` | Photo of the meter display at idle (taken after the 30 s window) |

## 1. Board and image check

How: the SD card was read on the PC first (Part A), then the board was booted
from it and reached over the router LAN through Jupyter. The serial console
was not used (see "Known gaps").

| Check | Result | Source |
| --- | --- | --- |
| Boot files match the official `pynq_z2_v3.1.1.zip` | BOOT.BIN, image.ub, boot.scr MD5 equal the reference values taken from AMD's download | `raw/pynq_check_2026-12-16.txt`, "Windows-side SD check" |
| Image release | `Release 3.1 (Carlisle) 2025_09_24 1d2ac96` (REVISION line 1, on card and on the running board) | same file |
| `pynq.__version__` | 3.1.1 | same file, notebook cell 1 |
| `BOARD` | Pynq-Z2 | same file |
| Python / kernel | 3.10.4 / Linux 6.6.10-xilinx-v2024.1 (armv7l) | same file |
| `base` overlay | loaded (`is_loaded()` True), 4 LEDs, 4 buttons | same file, notebook cell 1 |
| LEDs | LD0–LD3 blinked 3 times (observed) | same file, "Observed" |
| Button | BTN0 held: `buttons: [1, 0, 0, 0]` | same file, notebook cell 2 |

Reference MD5s come from the official zip as downloaded on 2026-12-16
(length 1,926,017,023 B, MD5 `25ca8928658d2ea43c0a24f236add0db`, equal to the
download server's ETag). AMD publishes no signed checksum, so this shows the
card matches what AMD serves; it cannot show AMD's file is untampered.

The kernel string says `xilinx-v2024.1`: PYNQ 3.1 is built against the
Vivado/PetaLinux 2024.1 tools. Whether overlays built in Vivado 2025.1 load on
it is the B2 check, not yet done.

## 2. Idle power

How: an inline DC power meter sits between the 12 V adapter and the board's
barrel jack, so it measures the **whole board** (Zynq, DDR, Ethernet PHY,
regulators, LEDs), not the FPGA alone.

Conditions: PYNQ v3.1.1 booted, `base` overlay loaded, notebook tab closed,
Ethernet connected, board untouched for 60 s, then the display watched for
30 s and the highest and lowest values written down. Meter's own temperature
reading: 25 C.

| | Voltage (V) | Current (A) | Power (W) |
| --- | --- | --- | --- |
| highest over 30 s | 12.0619 | 0.26666 | 3.206 |
| lowest over 30 s | 12.0555 | 0.26475 | 3.186 |

**Idle board power: 3.186–3.206 W at about 12.06 V** (`raw/idle_power_2026-12-16.txt`).

The photo was taken at a different moment and shows 12.1034 V, 0.26762 A,
3.23914 W, about 1% above the 30 s range. Its "max" panel (12.2 V, 0.33 A,
4.03 W) covers everything since the meter's timer started, including boot and
overlay load, so it is **not** an idle number.

## The meter caveat (read before quoting these numbers)

Meter: RANSANX inline DC power meter, 5.5×2.5/2.1 mm barrel, Amazon ASIN
B0FSWW7684. Listing: 4.5–50 V, 0–6 A, 0–600 W, 0.001 Ω shunt. **No accuracy
specification and no model number are published.**

What that means:

- The displayed digits (5 significant figures) are resolution, not accuracy.
  The spread above (about 0.6% within 30 s, about 1.7% between the window
  and the photo) is the board's real variation plus meter noise; it says
  nothing about the meter's absolute error.
- A 0.001 Ω shunt at 0.27 A drops only about 0.27 mV, so an offset error of
  a few milliamps is plausible and would shift every reading by a similar
  amount.
- Until it is cross-checked, these numbers are good for comparisons on the
  same meter (idle vs active, accelerator vs CPU) and should not be quoted as
  an absolute board power with an accuracy claim.

**Update 2026-12-25:** E6 was dropped, so none of the following was used for a result and
the meter stays uncalibrated. The plan at the time of B1, kept as history: (1) cross-check the meter's current reading
against a multimeter with a published accuracy spec at idle and under load;
(2) report energy as active minus idle measured on the same meter in the
same session, which cancels a constant offset; (3) state the remaining
uncertainty in the paper.

## Known gaps

- Serial console (micro-USB "PROG UART", COM4) failed with Windows error 121
  and is not yet solved. Not needed for B1: the board was reached over
  Ethernet. It may matter later if the board fails to boot a custom overlay.
- One idle window of 30 s on one day. E6, which was to repeat idle in each
  session, was dropped on 2026-12-25.

## Reproduce

1. Flash `pynq_z2_v3.1.1.zip` from pynq.io, check the three boot-file MD5s
   against those in `raw/pynq_check_2026-12-16.txt`.
2. Boot (SD jumper, 12 V through the meter), open Jupyter at the board's
   address, run the two cells of `raw/b1_check.py`; hold BTN0 during the
   3 s pause in the second cell.
3. Close the notebook tab, leave the board alone 60 s, record the meter's
   highest and lowest V, A and W over 30 s.
