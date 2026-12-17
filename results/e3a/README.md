# E3a: AXI wrapper around the array, verified in Verilator

Date: 2026-12-16. Tools: Verilator 5.032 (WSL2 Ubuntu), Python 3 with the
pinned `python/requirements.txt`. Commit: the one that adds this folder
(see `git log -- results/e3a`).

`rtl/systolic_axi.v` puts the unchanged 8x8 array behind an AXI-Stream input
(weights, then activations), an AXI-Stream output (int32 result rows) and
AXI-Lite control registers (M, START, DONE, cycle counters). It is the piece
that the Zynq's AXI DMA will drive on the board (E3b, E3c).

## How these files were produced

```
make -C tb axi                        # -> axi_tb_output.txt, axi_cycles_w*.csv
python3 scripts/mutation_test.py      # -> mutation_test.txt
```

| File | What it holds |
| --- | --- |
| `axi_tb_output.txt` | Console output of both testbench builds (OUT_W = 64 and 256) |
| `axi_cycles_w64.csv` | Per job: case, stall mode, M, beats per row B, the four hardware counters, and the predicted values |
| `axi_cycles_w256.csv` | Same, for the 256-bit output build |
| `mutation_test.txt` | Mutation run: every injected bug and which testbench caught it |

## Results

- Bit-exact: 107 jobs per build, 0 failures (94,456 checks at OUT_W = 64,
  57,634 at OUT_W = 256). Inputs: 45 cases from `tb/vectors/array_tests.txt`
  and 6 from `tb/vectors/axi_tests.txt` (two real MNIST int8 tiles, M = 64,
  255, 1024, and M = 100 at the -128 x -128 worst case). Each case is run
  clean and with random stream stalls, plus 5 control corner-case jobs.
  Every result equals both the NumPy answer and an independent C++ matmul.
- Cycle counts, predicted before the RTL was written and matched exactly on
  every clean job (columns `cyc_total` vs `predicted_total_clean`, `cyc_adv`
  vs `predicted_adv`):
  - array steps `CYC_ADV = M + 2N - 2`
  - job time `CYC_TOTAL = 3N - 1 + B*M`; B = 4 at 64-bit output, 1 at 256-bit
  - examples: MNIST tile, M = 16: 87 cycles (B = 4), 39 (B = 1);
    M = 1024: 4119 (B = 4), 1047 (B = 1)
- Mutation testing: 42/42 real mutants killed (17 Phase 1 + 25 new wrapper
  bugs), 1 known-equivalent mutant survived as expected, 0 did not build
  (`mutation_test.txt`).

What the 64-bit numbers mean: with int32 results, one result row needs 4
beats of a 64-bit stream, so the output link and not the array sets the job
time. These are simulation cycle counts at an ideal DMA; board timing is E5.
