# E3c: tiles through the AXI DMA on the board, bit-exact

**What:** the first data through the accelerator on the PYNQ-Z2. The E3b
overlay (Zynq PS + AXI DMA + `systolic_axi`, 8x8 int8, FCLK0 100 MHz) is
loaded with PYNQ, and the ARM sends jobs (one 8x8 weight tile + M activation
rows) through the DMA, reads the int32 results back and compares them with
`python/golden_model.py`'s `matmul_int8`, run on the board's ARM.

| | |
| --- | --- |
| Scripts | `sw/e3b_load_check.py` (step 1, registers only), `sw/e3c_one_tile.py` (step 2), `sw/e3c_one_tile.ipynb` (the same in Jupyter) |
| Command | on the board, in a folder holding `accel.bit`, `accel.hwh`, `golden_model.py`, `array_tests.txt`, `axi_tests.txt`: `sudo -S bash -c 'source /etc/profile.d/pynq_venv.sh; source /etc/profile.d/xrt_setup.sh; python3 e3c_one_tile.py'` (exact lines at the top of each raw log) |
| Overlay | `overlays/e3b/accel.bit` MD5 7e2e11575b09222c4e2f5d33dcd53d17, `accel.hwh` MD5 9ac63b7ca19845916f097455d29acf89 (same as `results/e3b/README.md`) |
| Board | PYNQ-Z2, PYNQ 3.1.1, Linux 6.6.10-xilinx-v2024.1 (`results/b2/raw/board_prep_2026-12-18.txt`) |
| Commit | the commit that adds this folder (RTL unchanged since E3a, 352fcf5) |
| Date | 2026-12-18 (board clock UTC) |

Every file sent to the board was MD5-checked against the repo before it ran
(`raw/board_prep_2026-12-18.txt`, and again at the top of each run log).

## The job list (58 distinct jobs, each run twice)

- all 45 Phase 1 cases from `tb/vectors/array_tests.txt` (corners, randoms, M = 1 to 17)
- all 6 E3a cases from `tb/vectors/axi_tests.txt`: two real MNIST tiles
  (layer 1: 16 test images x pixels 400-407 x hidden units 0-7; layer 2),
  random M = 64, 255, 1024, and M = 100 at the -128 x -128 worst case
- 7 random tiles generated on the board (seed 20261218), M = 1, 2, 8, 16, 64, 256, 1024

Pass 1 runs them in order and pass 2 in reverse, so a job can't pass on
leftovers from the previous one. The output buffer is filled with a
sentinel (0x5A5A5A5A) and flushed before every job, and invalidated after.
Batch sizes covered: M = 1, 2, 3, 7, 8, 9, 16, 17, 64, 100, 255, 256, 1024
(1024 is the largest E3a covered).

## Results and where each number comes from

| Number | Value | Source |
| --- | --- | --- |
| Load check | 7/7 PASS: overlay loads, axi_dma at 0x40400000, systolic at 0x40000000, FCLK0 100.000 MHz, INFO 0x08200808, STATUS idle, both DMA channels halted | `raw/e3b_load_check_2026-12-18.txt`, lines "PASS ..." and "RESULT: PASS (7/7 checks)" |
| Jobs bit-exact, all checks | 116/116 (58 x 2 passes) | `raw/e3c_run2_2026-12-18.txt`, line "jobs 116 ... 116/116"; per job: `e3c_jobs.csv`, column `result` |
| CYC_TOTAL = clean prediction 3N-1+4M | 116/116 | same line, "CYC_TOTAL == clean prediction ...: 116/116"; columns `cyc_total`, `predicted_clean` |
| CYC_ADV = M + 2N - 2 | every job | `e3c_jobs.csv`, column `cyc_adv` (also a pass/fail check in `result`) |
| CYC_IN_WAIT, CYC_OUT_WAIT | 0 on every job, up to M = 1024 | `e3c_jobs.csv`, columns `in_wait`, `out_wait` |
| MNIST layer-1 tile, M = 16 | bit-exact, CYC_TOTAL 87 (predicted 87) | `e3c_jobs.csv`, rows `axi:mnist_l1_k50_n0`; the full A, W, Y_hw in `raw/notebook_check_2026-12-18.txt`, code cell 2 |
| M = 1024 | bit-exact, CYC_TOTAL 4119 (predicted 4119), 32,768 B received | `e3c_jobs.csv`, rows `axi:long_M1024` and `random:M1024` |
| S2MM bytes received | 32 x M on every job | `e3c_jobs.csv`, column `s2mm_bytes` |
| Repeatability | run 1 and run 2: every cycle counter identical | `raw/e3c_run_2026-12-18.txt` vs `raw/e3c_run2_2026-12-18.txt` (diff of CSV columns 1-9 is empty) |
| Notebook path | `e3c_one_tile.ipynb` executes on the board, 116/116, plus a fresh M = 32 job bit-exact at 151 cycles (predicted 151) | `raw/notebook_check_2026-12-18.txt` |

`wall_us` in the CSV is the Python time from the START write until the
polling loop sees DONE and both DMA channels idle (103-234 us in run 2;
115 of 116 jobs are under 150 us, the outlier is one M = 8 job). It's
informational only, not a measurement of anything in the paper: most of it
is Python and MMIO polling on the ARM. Per-stage timing is E5.

Run 2 is the result of record. Run 1 (`raw/e3c_run_2026-12-18.txt`) used the
same script minus one line (it didn't keep the overlay object for the
notebook), and its cycle counters match run 2's exactly.

## Prediction vs result

The prediction was written before the first job (`raw/prediction_2026-12-18.txt`).

| | Predicted | Measured | Verdict |
| --- | --- | --- | --- |
| Data | bit-exact | 116/116 | held |
| CYC_ADV | M + 14 | M + 14 | held |
| Accounting identity | holds | holds, every job | held |
| IN_WAIT | 0 (unsure about the 23-beat burst right after START) | 0 | held |
| OUT_WAIT, M <= 64 | 0 | 0 | held |
| OUT_WAIT, M = 1024 | 0 to 10% of CYC_TOTAL | 0 | better than predicted: S2MM + HP0 + DDR absorbed 4,096 beats at one per cycle with no back-pressure |
| CYC_TOTAL | 4M + 23 (M <= 64); within +10% at 1024 | 4M + 23 for every M | held exactly |

So on the board, as in simulation, the 64-bit output link (4 beats per int32
row) sets the fabric time, and the DMA adds no wait cycles inside a job.
The fabric cycle count doesn't include the time the ARM spends setting up
the DMA and polling, which is far larger at these sizes (see `wall_us`); E5
measures that properly.

## Regression (same day)

`make -C tb test` and `./scripts/run_phase1.sh` (WSL):
`raw/regression_make_test_2026-12-18.txt`, `raw/run_phase1_2026-12-18.txt`
(last line of each is the exit code): `make -C tb test` EXIT 0, mutation
42/42 real mutants killed; `run_phase1.sh` EXIT 0. The first `run_phase1.sh`
attempt was cut off by a 900 s outer timeout set too short for the mutation
audit (not a test failure); the saved log is the full rerun. No RTL or
golden-model file changed in E3c.

## Files

`e3c_jobs.csv` (run 2, one row per job), `raw/` (prediction, board prep with
MD5s, load check, run 1, run 2, notebook check, regression logs).
