# E1 results — the 8x8 array alone, post-route on the Zynq-7020

Produced by `vivado/e1_synth.tcl` with Vivado 2025.1 (build 6140274), part
xc7z020clg400-1, N = 8, out-of-context. One folder per clock target, each with
the clock constraint used (`clock.xdc`) and Vivado's own reports:

| File | What it holds |
| --- | --- |
| `utilization.rpt` | LUTs, FFs, DSPs, BRAMs used (the official counts) |
| `timing_summary.rpt` | WNS, WHS, WPWS and the pulse-width (Min Period) checks |
| `timing_worst10.rpt` | The 10 slowest paths, cell by cell |
| `power.rpt` | Vectorless power estimate (an estimate, not a measurement) |
| `drc.rpt` | Design rule checks |

Headline: 64 DSP48E1, 704 FF, 21 LUT, 0 BRAM; Fmax about 257 MHz, limited by
the DSP48E1 minimum clock period (3.884 ns), not by routing.

The Dec 15 runs were made before the script copied its CSV into this folder,
and that CSV had a LUT-counting bug, so it is not included. The next run of
the script writes a corrected `e1_results.csv` here.
