# E3b: block design and first accelerator bitstream

**What:** the first full overlay. It has the Zynq PS, an AXI DMA and the
E3a wrapper (`rtl/systolic_axi.v`, 8x8 int8 array), all on FCLK0 = 100 MHz.
This build was checked in Vivado only. No data has gone through the DMA on
the board yet; that is E3c.

| | |
| --- | --- |
| Script | `vivado/e3b_overlay.tcl` |
| Command | `vivado -mode batch -source vivado/e3b_overlay.tcl -tclargs out C:/fpga/e3b` (Vivado 2025.1 Tcl shell, repo root) |
| Tool / part | Vivado 2025.1, xc7z020clg400-1 (`versions.txt`) |
| IP | processing_system7 5.5, axi_dma 7.1, axi_interconnect, proc_sys_reset; wrapper as a module reference |
| Commit | the commit that adds this folder (RTL unchanged since E3a, 352fcf5) |
| Date | 2026-12-18 |
| Overlay | `overlays/e3b/accel.bit` (MD5 7e2e11575b09222c4e2f5d33dcd53d17), `accel.hwh` (MD5 9ac63b7ca19845916f097455d29acf89) |

## Design

```
ps7 M_AXI_GP0 -> ps7_axi_periph -> axi_dma/S_AXI_LITE  (0x40400000, 64K)
                                -> systolic/s_axi      (0x40000000, 4K)
axi_dma M_AXI_MM2S + M_AXI_S2MM -> axi_mem_intercon (2:1) -> ps7 S_AXI_HP0 (64-bit) -> DDR
axi_dma M_AXIS_MM2S (64b) -> systolic s_axis ; systolic m_axis (64b) -> axi_dma S_AXIS_S2MM
```

DMA: simple mode (no scatter-gather), 26-bit length register, all data widths
64, burst 16, no interrupts (PYNQ's `wait()` polls). Wrapper: N=8, DATA_W=8,
ACC_W=32, OUT_W=64, so 4 output beats per int32 result row. The PS7 is the
board's full base.hwh configuration (`vivado/pynq_z2_ps7.tcl`, from B2).

**Why OUT_W = 64.** An HP port is at most 64 bits wide. At 100 MHz that is
8 bytes per cycle, which is 2 int32 results. A 256-bit output stream would
be narrowed back to 64 bits before it reached DDR, so a wider stream buys
nothing here. The 4-beats-per-row limit that E3a measured in simulation
comes from int32 results on this link. The fix is fewer result bytes
(requantize to int8 in the fabric, an X1 candidate). A wider stream won't
fix it.

## Results and where each number comes from

| Number | Value | Source line |
| --- | --- | --- |
| Gate: FCLK0 on board | 100.000 MHz, PASS | `hwh_clock_check.txt`, "FCLK0 on board (MHz)" and "RESULT: PASS" |
| Gate: DMA reaches DDR | MM2S and S2MM both via HP0, PASS | `address_map.txt` last two lines; `raw/build_2026-12-18.txt` "E3b gate: address paths OK" |
| WNS (setup) | +0.602 ns | `timing_summary.rpt`, Design Timing Summary, WNS(ns) |
| WHS (hold) | +0.022 ns | same row, WHS(ns) |
| Failing endpoints | 0 of 20,670 | same row; "All user specified timing constraints are met." |
| Critical path | `systolic/m_rows_reg[2]` -> `u_array/g_row[6].g_col[0].u_pe/psum_out_reg/CEP`, 8.579 ns, 13 levels (9 CARRY4), 64% route | `timing_summary.rpt`, Max Delay Paths, path 1 |
| LUTs (total) | 3,097 (5.82%) | `utilization.rpt`, "Slice LUTs" |
| FFs (total) | 5,141 (4.83%) | `utilization.rpt`, "Slice Registers" |
| DSP48E1 | 64 (29.09%) | `utilization.rpt`, "DSPs" |
| Block RAM tiles | 3 (2 x RAMB36 + 2 x RAMB18; a RAMB18 is half a tile) | `utilization.rpt`, "Block RAM Tile" |
| Wrapper + array | 426 LUT, 1,386 FF, 64 DSP, 0 BRAM | `utilization_hier.rpt`, row `systolic` |
| of which array | 83 LUT, 704 FF, 64 DSP | `utilization_hier.rpt`, row `u_array` |
| AXI DMA | 1,649 LUT, 2,421 FF, 2 RAMB36 + 2 RAMB18 | `utilization_hier.rpt`, row `axi_dma` |
| HP0 interconnect | 487 LUT, 622 FF | `utilization_hier.rpt`, row `axi_mem_intercon` |
| GP0 interconnect | 519 LUT, 675 FF | `utilization_hier.rpt`, row `ps7_axi_periph` |
| Addresses | systolic 0x40000000 (4K), axi_dma 0x40400000 (64K) | `address_map.txt` |
| Errors / critical warnings | 0 / 0 | `raw/build_2026-12-18.txt` |

FCLK0 on the board is derived from the .hwh divisors (5 x 2) and the board's
IO PLL (50 MHz x 20). It hasn't been read on the board for this overlay yet
(planned as the first step of E3c with `sw/e3b_load_check.py`).

## Prediction vs result

The prediction was written before the first build
(`raw/prediction_2026-12-18.txt`).

| | Predicted | Measured | Verdict |
| --- | --- | --- | --- |
| DSP | 64 | 64 | held |
| BRAM tiles | 0-4 | 3 | held |
| LUT | 3,500-4,500 | 3,097 | over-estimated (DMA and interconnects smaller) |
| FF | 5,000-7,000 | 5,141 | held |
| Wrapper+array FF | ~2,100 | 1,386 | over-estimated (92 SRLs absorbed skew chains) |
| Critical path location | wrapper: cnt < M+2N-2 -> adv -> enable fanout | m_rows -> 32-bit add/compare -> adv -> DSP CE | held |
| WNS | +2 to +4 ns | +0.602 ns | **missed**: the 32-bit add + compare (9 CARRY4) plus routing of the enable to 64 DSPs took 8.6 ns |
| Wrapper address | 0x43C00000 | 0x40000000 | missed (Vivado 2025.1 put the module reference at the bottom of GP0) |

The WNS miss matters, but it doesn't block anything. 100 MHz is met on
every path, with about 6% margin (estimated Fmax ~106 MHz from
1000 / (10 - 0.602)). It also means the wrapper's control logic sets this
design's clock, not the array. E1 measured the array alone at ~257 MHz. The
obvious fix is to precompute `M + 2N - 2` into a register when START is
written, which takes the adder off the path. That is an RTL change with its
own re-verification, so it is parked, not done in E3b.

## Build history

- Attempt 1 (`raw/attempt1_dangling_s2mm_2026-12-18.txt`): running Vivado's
  AXI automation once per DMA master made a second HP interconnect whose
  output went nowhere. S2MM had no path to DDR (warning BD 41-2670). This
  was caught in the log and stopped before implementation finished. No
  bitstream was kept.
- Attempt 2 (`raw/build_2026-12-18.txt`): the HP0 interconnect is wired by
  hand, and a new gate in the script fails the build unless both DMA channels
  and both register blocks are mapped. PASS.
- Vivado's Common 17-232 IP-generation error didn't occur in either run.
- After attempt 2, one line was added to the script (`cd $out` after
  `create_project`), because Vivado had written `NA/ps7_summary.html` and
  `dfx_runtime.txt` into the repo root. It changes no design input; the
  bitstream above is from the script without that line.

## Regression (same day)

`make -C tb test`: all RTL tests pass, mutation audit 42/42 real mutants
killed. `./scripts/run_phase1.sh`: EXIT 0, reproducibility gate PASS. It was
run from a WSL shell with no venv active; the script now activates `.venv`
itself (it printed `python3: .../.venv/bin/python3`). Logs:
`raw/regression_summary_2026-12-18.txt`, `raw/run_phase1_2026-12-18.txt`.

## Files

`versions.txt`, `hwh_clock_check.txt`, `address_map.txt`, `utilization.rpt`,
`utilization_hier.rpt`, `timing_summary.rpt` (top 10 paths), `clocks.rpt`,
`raw/` (prediction, both build logs).
