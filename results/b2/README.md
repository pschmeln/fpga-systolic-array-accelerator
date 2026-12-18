# B2: tool-version check (Vivado 2025.1 overlay on PYNQ 3.1)

Date: 2026-12-17. Tools: Vivado 2025.1 (Windows), part xc7z020clg400-1.
Commit: the one that adds this folder (see `git log -- results/b2`).

PYNQ 3.1 is built and tested with Vivado 2024.1. This is the smallest real
overlay built in 2025.1: Zynq PS (FCLK0 = 100 MHz, M_AXI_GP0) → AXI
interconnect → one AXI GPIO (4 outputs) → LEDs LD0–LD3. No custom RTL. If PYNQ
3.1 loads it and drives it over AXI, 2025.1 is kept for all board builds.

## How these files were produced

```
vivado -mode batch -source vivado/b2_gpio_overlay.tcl     # project in C:/fpga/b2
```

GUI: open `C:/fpga/b2/b2_gpio.xpr`, then Open Block Design to see the PS →
interconnect → GPIO → `led` port; Address Editor shows the GPIO at 0x41200000;
Open Implemented Design → Device shows the 4 LED pins in bank 34.

| File | What it holds |
| --- | --- |
| `versions.txt` | Vivado version, part, IP versions, post-route WNS |
| `address_map.txt` | The GPIO address as assigned in Vivado (PYNQ must find the same one) |
| `utilization.rpt`, `timing_summary.rpt` | Post-route reports |
| `../../overlays/b2_gpio/gpio_test.{bit,hwh}` | The overlay that goes on the board |
| `../../sw/b2_gpio_test.py` | The board-side check (load, address, FCLK0, 16-pattern read-back, LED walk) |

## Results so far (build only)

- Built with 0 errors, 0 critical warnings; post-route WNS +3.16 ns at 100 MHz.
- 426 LUTs, 551 FFs, 4 I/O pins (almost all of it is the AXI interconnect and
  protocol converter, not the GPIO).
- GPIO at 0x41200000, range 64 KB.
- First build attempt failed inside Vivado while generating the `proc_sys_reset`
  IP (`Error initializing slave interpreter ... couldn't read file builtin.tcl:
  invalid argument`); the identical rerun passed. An intermittent problem in the tool
  on this PC, not in the design.

- LED pins (R14, P14, N16, M14, LVCMOS33) come from three community sources
  that agree (a PYNQ-Z2 pinout wiki, the Xilinx XUP lab 5 constraints, an MIT
  course base.xdc); TUL's official master XDC was not opened directly. The LED
  walk order in the board check confirms or refutes them.

## Board run, 2026-12-18 (PYNQ 3.1.1): RESULT FAIL (3/4)

Raw: `raw/board_prep_2026-12-18.txt` (upload, md5 match), `raw/b2_run_2026-12-18.txt` (run).

| Check | Result |
| --- | --- |
| Overlay loads (2025.1 .bit + .hwh) | PASS |
| AXI GPIO found at 0x41200000 | PASS |
| FCLK0 = 100 MHz | **FAIL: 62.500 MHz** |
| 16/16 LED patterns write/read back over AXI | PASS |
| Visual LED walk (observer on the board, 2026-12-18) | PASS: "they walked in order, then all stayed on" (LD0 to LD3, so the pin map R14, P14, N16, M14 is right) |

## FCLK0 diagnosis, 2026-12-18

Raw: `raw/fclk_diagnosis_2026-12-18.txt`, produced by `sw/b2_clock_regs.py`
(reads the Zynq SLCR clock registers read-only through `/dev/mem`).

**Root cause: the overlay's PS7 was configured for the wrong PS input crystal,
not a Vivado 2025.1 / PYNQ 3.1 incompatibility.** `vivado/b2_gpio_overlay.tcl`
uses `apply_board_preset "0"` and sets only `PCW_FPGA0_PERIPHERAL_FREQMHZ`, so
Vivado assumed its generic 33.333 MHz PS_CLK and planned IO PLL = 33.333 x 48 =
1600 MHz, FCLK0 = 1600 / (4 x 4) = 100 MHz. The PYNQ-Z2 has a 50 MHz PS_CLK and
the boot loader set IO PLL = 50 x 20 = 1000 MHz. PYNQ copies only the two FCLK0
divisors from the .hwh (`overlay.py:428`) and never touches the PLLs, so the
real clock is 1000 / 16 = **62.5 MHz**. The base overlay's .hwh has crystal 50,
IO PLL FBDIV 20, divisors 5 and 2, giving 100 MHz.

Candidates checked:
- (a) PYNQ can't parse 2025.1 clock parameters: **ruled out.** The register
  holds DIVISOR0 = 4, DIVISOR1 = 4, exactly what the .hwh asks for; the
  parameter names are the same as in base.hwh.
- (b) the script reads the clock wrongly: **ruled out.** `Clocks.fclk0_mhz`
  (62.5) equals the value computed by hand from the raw registers.
- (c) IO PLL differs from what Vivado assumed: **the mechanism.** 1000 MHz on
  the board vs 1600 MHz in the .hwh. PS_CLK = 50 MHz is confirmed by the CPU:
  50 x 26 / 2 = 650 MHz = `Clocks.cpu_mhz`.
- (d) cause of (c): the missing PYNQ-Z2 PS preset in the build script.

The clock value is derived from registers plus the 50 MHz crystal; it was not
measured with a counter in the PL.

**Status:** the 2025.1 question itself (does PYNQ 3.1 load and drive a 2025.1
overlay?) looks answered yes, but B2 is not built until the overlay is rebuilt
with the right PS clock settings and the check passes 4/4.

## Rebuild with the PS clock fix, 2026-12-18: BLOCKED (no new overlay)

The overlay in `overlays/b2_gpio/` and the reports in this folder are still the
2026-12-17 build (FCLK0 = 62.5 MHz on the board). Nothing was replaced.

- New: `vivado/pynq_z2_ps7.tcl` sets the PS7 clock inputs from the board's
  `base.hwh` (crystal 50, APU 650, DDR 525, FCLK0 100) and provides
  `pynq_z2_check_hwh`, which fails the build unless the .hwh gives crystal 50,
  IO PLL FBDIV 20, ARM 26, DDR 21 and FCLK0 = 100 MHz on the board.
  Self-test: `raw/hwh_check_selftest_2026-12-18.txt` (old gpio_test.hwh FAILs,
  board base.hwh PASSes).
- Two rebuilds failed inside Vivado while generating the `ps7` IP files
  (`Common 17-232`, `IP_Flow 19-1747`, a different file each time); neither
  reached synthesis. Raw: `raw/rebuild_attempts_2026-12-18.txt`.
- Finding from the .hwh exported before that failure: setting the crystal to
  50 is **not enough**. With no PS peripherals enabled Vivado picks IO PLL
  50 x 32 = 1600 MHz and divisors 4 x 4, which is again 62.5 MHz on the board.
  The check caught it. base.hwh reaches FBDIV 20 because it enables Ethernet
  (125 MHz), UART, SD, QSPI, USB and I2C.

## Rebuild with the board's full PS7 configuration, 2026-12-18: RESULT PASS (4/4)

Decision (Dec 18): match the board's PS7 configuration from `base.hwh` in
full (peripherals, MIO, PLLs, clock sources, DDR), not hand-set dividers.
PYNQ never reprograms the PLLs, so the only safe overlay is one whose PS view
matches what the board booted with; PYNQ's own overlays do the same.

**Why the 50 MHz-crystal-only fix was insufficient.** Setting crystal 50,
APU 650, DDR 525 and FCLK0 100 left every PS peripheral disabled. With nothing
else constraining it, Vivado chose IO PLL = 50 x 32 = 1600 MHz and FCLK0
divisors 4 x 4. The board's IO PLL is 1000 MHz (FBDIV 20), so that .hwh would
again have given 1000 / 16 = 62.5 MHz. base.hwh lands on FBDIV 20 because its
enabled peripherals (Ethernet at 125 MHz, UART, SD, QSPI, USB, I2C) must all
divide evenly from the IO PLL. `pynq_z2_check_hwh` caught this before any
file was copied (`raw/rebuild_attempts_2026-12-18.txt`).

What changed:
- `scripts/hwh_ps7_to_tcl.py base.hwh vivado/pynq_z2_ps7_base.tcl` copies all
  876 PCW_* parameters of the base PS7 except 43 PS-to-PL interface ones
  (which AXI ports, PL interrupts, extra resets, and the read-only
  `*_AXI_*_FREQMHZ`) into a Tcl dict: 833 parameters.
- `pynq_z2_ps7_config` applies that dict and errors if any of the 833 did not
  take. Log: "833 PS7 parameters match base.hwh (md5 098a519f...)".
- `pynq_z2_check_hwh` stays as the gate (PASS, `hwh_clock_check.txt`).
- New .hwh vs base.hwh: all PS-internal parameters equal; the 11 differences
  are PL-interface only (`raw/rebuild_full_ps7_2026-12-18.txt`).
- FCLK1-3 are now enabled at the base values (142.857 / 200 / 100 MHz), so
  loading this overlay leaves them as the base overlay sets them; they are
  unconnected in this design.

Build: 0 errors, 0 critical warnings. PL unchanged: 426 LUTs, 551 FFs,
WNS +3.16 ns (same as Dec 17). Overlay MD5: bit d8514dcc..., hwh 5eedbe9f...

**The Common 17-232 IP-generation error did not recur.** Diagnosis before
the run (read-only): longest generated path 134 characters (limit 260, ruled
out); no Vivado processes running; the template files named in the errors
exist and are readable; Windows Defender real-time is off and McAfee is the
registered active antivirus (exclusions not readable without admin; nothing
changed). The run meant to use a short path (`C:/vb/b2`) actually built in
`C:/fpga/b2` because vivado.bat splits `out=...` at `=` (the script now also
accepts `out <dir>`), so this run tested the same path as the failures and
passed. Like the Dec 17 `proc_sys_reset` error, it looks intermittent and
environmental (on-access scanning is the main suspect, unproven). If it comes
back: rerun once; if it repeats, ask Peter to add `C:\fpga` and
`C:\Xilinx` exclusions in McAfee.

Board run (`raw/board_prep_rebuild_2026-12-18.txt`,
`raw/b2_run_rebuild_2026-12-18.txt`): MD5s match the repo; old folder renamed
`b2_superseded_62p5mhz` on the board.

| Check | Result |
| --- | --- |
| Overlay loads | PASS |
| AXI GPIO at 0x41200000 | PASS |
| FCLK0 = 100 MHz (`Clocks.fclk0_mhz`) | PASS: 100.000 MHz |
| 16/16 LED patterns write/read back | PASS |
| FPGA0_CLK_CTRL register | 0x00200500: IO PLL, divisors 5 x 2; IO PLL FBDIV 20 -> 1000 / 10 = 100 MHz |
| LED walk | not re-observed; Peter's Dec 18 observation applies (LED logic, pins and XDC unchanged; only the PS7 configuration changed) |

**Verdict: B2 built.** Vivado 2025.1 overlays load and run on PYNQ 3.1.1 with
FCLK0 = 100 MHz, provided the PS7 is the board's base configuration. FCLK0 is
derived from the registers plus the 50 MHz crystal, not counted in the PL.
