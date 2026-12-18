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

**Board result: pending** (Peter, `agents/YOUR_TASKS.md` B2). Until then this
shows only that 2025.1 can build the overlay, not that PYNQ 3.1 accepts it.
