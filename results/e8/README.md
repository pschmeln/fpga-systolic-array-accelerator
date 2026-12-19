# E8 (+ X3 sweep): measured array cycles and utilization vs Eq. (1) on the board

**What:** every DMA job's four wrapper counters (CYC_TOTAL, CYC_ADV,
CYC_IN_WAIT, CYC_OUT_WAIT), read on the PYNQ-Z2 across 14 batch sizes
(M = 1 .. 4096) and 5 matrix shapes, compared with the cycle model at the
built design, and repeated under controlled background load to find out
what makes the DMA back-pressure the array (the E5 notebook run's
OUT_WAIT = 26).

**Model (Eq. 1 at the built B = 4; `rtl/systolic_axi.v` header).** One job =
one 8x8 weight tile + M activation rows:
CYC_TOTAL_pred = 3N - 1 + B*M = **23 + 4M**; utilization U = M / CYC_TOTAL
(= useful MAC slots / (64 x busy cycles), ceiling 1/B = 25 %). A shape
(M x K) @ (K x C) is ceil(K/8) x ceil(C/8) jobs, U = M*K*C / (64 x sum of
CYC_TOTAL), so zero padding of K and C counts as lost utilization. The
textbook M/(M + 3N - 1) is the B = 1 case and is **not** what is compared.
The counters satisfy CYC_TOTAL - pred = IN_WAIT + OUT_WAIT whenever
CYC_ADV = M + 14 (checked on every job).

| | |
| --- | --- |
| Scripts | `sw/e8_sweep.py` (board; uses the unchanged E3d driver `sw/e3d_mlp.py`, class `Fabric`), `sw/e8_sweep.ipynb` (the same in Jupyter, plus plots), `python/e8_analyze.py` (PC, NumPy only: summaries), `python/e8_plot.py` (PC, needs matplotlib: figures; reads only this folder) |
| Commands | Board, folder holding `accel.bit`, `accel.hwh`, `e3d_mlp.py`, `e8_sweep.py`, `golden_model.py`, `quantize.py`, `data.py`: `sudo -S bash -c 'source /etc/profile.d/pynq_venv.sh; source /etc/profile.d/xrt_setup.sh; python3 e8_sweep.py full'`. Notebook repeat: `jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=3600 e8_sweep.ipynb --output e8_sweep_executed.ipynb` (same environment). PC (WSL, repo root): `.venv/bin/python python/e8_analyze.py`; then (Windows Python with matplotlib 3.10.3) `python python/e8_plot.py` |
| Overlay | `overlays/e3b/accel.bit` MD5 7e2e11575b09222c4e2f5d33dcd53d17, `accel.hwh` 9ac63b7ca19845916f097455d29acf89 (unchanged since E3b) |
| Files used | `e8_sweep.py` 226fbc11525bcbf1633e6a87d351d415, `e3d_mlp.py` 43a7ee11972c5456696ba0f7a92c247e (same as E3d-E5), `golden_model.py` 9b824e84e5148e2bd74aaade7d6c7caf, `quantize.py` 32216f98e15b349e1c395a4220357cd0, `data.py` e1755fe8e05a31b73e53f0d5081c7105; MD5 on the board in `e8_env.txt` and `raw/board_prep_2026-12-19.txt` |
| Board | PYNQ-Z2, PYNQ 3.1.1, kernel 6.6.10-xilinx-v2024.1, Python 3.10.4, NumPy 1.21.5, A9 650 MHz x 2 cores, FCLK0 100 MHz (`e8_env.txt`). Sweep process pinned to core 0, load process to core 1 (`taskset`) |
| Commit | the commit that adds this folder (RTL unchanged since 352fcf5, driver since 645b765) |
| Date | 2026-12-19 UTC |

## Method

- **Workloads.** `tile`: one 8x8x8 job per call, M in {1, 2, 4, 8, 16, 32,
  64, 128, 256, 512, 1000, 1024, 2048, 4096}, 300 repeats, all 14 M values
  interleaved inside each repeat, fresh random int8 data per job (seed
  20261219). `shape` (the X3 requirement): whole GEMMs through
  `Fabric.matmul` for mnist_l1 (K 784, C 64), mnist_l2 (64, 10 -> padded 16),
  square64 (64, 64), wide128 (128, 128), ragged (100, 30 -> padded 104, 32), at
  M in {1, 16, 256, 1024}, 2 repeats. 13,576 jobs per condition.
- **Bit-exact.** Every tile result vs `golden_model.matmul_int8` (on the
  board); every shape: every tile inside `Fabric.matmul` and the whole
  result vs `matmul_int8` of the full matrices. Plus per job (in `Fabric`):
  STATUS DONE only, no DMA error bits, S2MM length 32M, CYC_ADV = M + 14.
- **Conditions** (run in this order, same process, same overlay):
  `quiet` (nothing started; the idle Jupyter server runs as always),
  `cpuload` (pure-Python busy loop on core 1: CPU busy, almost no DDR
  traffic), `memload` (NumPy copying a 16 MB array in a loop on core 1:
  measured 227 MB/s copied = 454 MB/s of DDR read + write, `e8_load.csv`),
  `quiet2` (quiet again, drift check). 2 s settle after starting a load.
- **PASS** = bit-exact everywhere and residual = IN_WAIT + OUT_WAIT and
  CYC_ADV = M + 14 on every job. Waits are what is measured, not failures.
- **Wall clock** (`tile_call_us`, `perf_counter_ns` around `Fabric.tile`,
  golden check outside the timer) is recorded only to keep "array cycles
  match Eq. (1)" separate from end-to-end time. E5 is the wall-clock study.

## Results (run of record: `raw/e8_run_2026-12-19.txt`, `RESULT: PASS`, EXIT 0)

54,304 jobs, **all bit-exact**; CYC_ADV = M + 14 on all; residual = IN_WAIT +
OUT_WAIT on **54,304 / 54,304** (`raw/e8_analyze_2026-12-19.txt`, last line).

### Eq. (1) error by condition (`e8_model_error.csv`)

| Condition | jobs | jobs exactly on Eq. (1) | max error | mean error | jobs with OUT_WAIT | OUT_WAIT max / sum (cycles) | jobs with IN_WAIT |
| --- | --- | --- | --- | --- | --- | --- | --- |
| quiet | 13,576 | 13,576 | 0 cyc (0 %) | 0 | 0 | 0 / 0 | 0 |
| cpuload | 13,576 | 13,576 | 0 cyc (0 %) | 0 | 0 | 0 / 0 | 0 |
| memload | 13,576 | 13,187 | 435 cyc; 6.34 % (261 cyc on one M = 1024 job) | 2.08 cyc; 0.030 % | 389 (2.9 %) | 435 / 28,204 | 0 |
| quiet2 | 13,576 | 13,576 | 0 cyc (0 %) | 0 | 0 | 0 / 0 | 0 |

Without memory contention, **40,728 / 40,728 jobs land exactly on
23 + 4M** at every one of the 14 batch sizes and 5 shapes: measured
utilization equals Eq. (1) to every digit (e.g. M = 1: 3.704 %, M = 16:
18.391 %, M = 1024: 24.860 %, M = 4096: 24.965 %; `e8_tile_summary.csv`).

### Waits under memory load, 8x8x8 jobs (`e8_tile_summary.csv`, rows `memload`)

| M | jobs with OUT_WAIT (of 300) | OUT_WAIT max | mean when nonzero | U predicted | U measured mean | U worst job |
| --- | --- | --- | --- | --- | --- | --- |
| 1 .. 256 | 0 | 0 | - | as Eq. (1) | = predicted | = predicted |
| 512 | 2 (0.7 %) | 83 | 42 | 24.722 % | 24.719 % | 23.770 % |
| 1000 | 20 (6.7 %) | 216 | 60 | 24.857 % | 24.833 % | 23.591 % |
| 1024 | 16 (5.3 %) | 113 | 40 | 24.860 % | 24.848 % | 24.197 % |
| 2048 | 62 (20.7 %) | 280 | 69 | 24.930 % | 24.888 % | 24.108 % |
| 4096 | 124 (41.3 %) | 435 | 100 | 24.965 % | 24.903 % | 24.320 % |

Shapes under memload (`e8_shape_summary.csv`): waits only at M >= 256
(one mnist_l1 job, 10 cycles, at M = 256); at M = 1024 every shape had some
(cycle excess 0.08-0.16 %). Every waited job is listed in `e8_waits.csv`.

### Shapes (quiet; `e8_shape_summary.csv`)

U measured = U predicted (with padding) for all 20 shape x M points, e.g.
mnist_l1 (100 % padding efficiency) 3.704 / 18.391 / 24.451 / 24.860 % at
M = 1 / 16 / 256 / 1024; mnist_l2 (C 10 -> 16: 62.5 % padding efficiency)
2.315 / 11.494 / 15.282 / 15.538 %; ragged (90.1 %) 3.339 / 16.578 /
22.041 / 22.410 %.

### Wall clock, for contrast (quiet, median `Fabric.tile` call)

1.84 ms at M = 1 (fabric 0.015 % of it) to 2.68 ms at M = 4096 (fabric
6.1 %). Eq. (1) predicts the fabric, not the call; the per-job software is
E5's subject and X1's target.

## What caused E5's OUT_WAIT = 26

**Supported by these data:** back-pressure from DDR contention. OUT_WAIT
appears only when another core streams through DDR (memload), never with
the same core merely busy (cpuload, 0 of 13,576 jobs) or quiet (0 of
27,152), and only for long output bursts (M >= 256: >= 1,024 beats of
64 bits at one beat per cycle = 800 MB/s into DDR via HP0 for >= 10 us).
IN_WAIT never appeared (input is prefetched by MM2S and needed at only one
beat per 4 cycles after the first 2N - 1 steps). The E5 notebook run had
the Jupyter server, nbconvert and the kernel's I/O threads alive on a
512 MB board using swap, and its wait came at M = 1000, the size where
memload here gives waits on 5-7 % of jobs. **Not proven** for that one
event (it was not instrumented), and **not reproduced by the notebook
environment alone**: the notebook repeat below ran the same sweep under
nbconvert and its quiet conditions had 0 waits in 27,152 jobs. So E5's
event was rare background DDR traffic, not something the notebook always
causes; the controlled experiment shows the mechanism and its size. Cache maintenance by the driver itself is excluded
by construction (flush before START, invalidate after DONE, only AXI-Lite
polling between).

**For the paper:** Eq. (1) is exact (0 cycles error, 40,728 jobs) when
nothing else contends for DDR; with a 454 MB/s DDR stream on the other core
it is exact on 97.1 % (run 2: 98.0 %) of jobs, every deviation is an
OUT_WAIT counted by the hardware, the mean error is 0.03 % (run 2: 0.02 %)
and the worst job 6.3 % (run 2: 4.9 %). E4's "zero
waits over 88,000 jobs" (`results/e4/`) stays true for those runs; it must
not be stated as "the DMA never stalls".

## Repeat: notebook run (run 2, `run2_notebook/`)

`sw/e8_sweep.ipynb` executed headless on the board with `jupyter nbconvert`
right after the script run (`run2_notebook/nb.log`: EXIT 0; executed
notebook `e8_sweep_executed.ipynb`; every job in `e8_jobs_nb.csv`). Same
sweep, same seed, all four conditions. **RESULT: PASS**: 54,304 jobs, all
bit-exact, residual = waits on all (`raw/e8_analyze_2026-12-19.txt`, rows
`run2_notebook`).

| Condition | jobs exactly on Eq. (1) | jobs with OUT_WAIT | OUT_WAIT max | worst / mean error |
| --- | --- | --- | --- | --- |
| quiet, cpuload, quiet2 | 40,728 / 40,728 | 0 | 0 | 0 / 0 |
| memload (454.7 MB/s DDR) | 13,303 / 13,576 | 273 (2.0 %) | 557 | 4.90 % / 0.019 % |

Tile jobs under memload, run 2 vs run 1 (% of 300 with OUT_WAIT): M = 512
0.7 vs 0.7; 1000 6.0 vs 6.7; 1024 5.7 vs 5.3; 2048 14.3 vs 20.7; 4096 31.3
vs 41.3; none at M <= 256 (`e8_tile_summary.csv`). Same pattern, rates
within about a factor 1.5: the wait rate is a property of the contention,
not a fixed number. Over both runs: **81,456 / 81,456 jobs without DDR load
exactly on Eq. (1)**; 662 of 27,152 memload jobs waited.

## Prediction vs result (prediction: `raw/prediction_2026-12-19.txt`, written before measuring; erratum appended before the full run)

| | Predicted | Measured | Verdict |
| --- | --- | --- | --- |
| Quiet: every job 23 + 4M, waits 0, M 1-4096, all shapes | yes (rare small waits possible) | 27,152 / 27,152 (quiet + quiet2) | held |
| CPU load: same as quiet | zero waits | 0 / 13,576 | held |
| Memload: sign (OUT_WAIT appears) | yes | yes, 389 jobs | held |
| Memload: size | > 50 % of jobs at M >= 256, 10-30 % cycle excess | 0-41 % of jobs (0 % at M = 256 for tiles, 41 % at 4096), mean excess <= 0.26 % per M, worst job 6.3 % | **missed**: much smaller; the FIFOs absorb most contention at this load |
| Memload: small M (<= 8) unaffected | yes | no waits below M = 256 | held, and the threshold is higher than predicted |
| IN_WAIT ~0 | yes | 0 on all 54,304 | held |
| Residual = waits, CYC_ADV = M + 14, bit-exact | 100 % | 100 % | held |
| U_pred numbers in section 1 | hand list | wrong for M >= 16 (arithmetic slip); formula right | **my error**, see erratum; all comparisons use the formula |
| Wall clock: fabric ~2 % at M = 1000, ~7 % at 4096 | | 2.1 % and 6.1 % | held |

## Files

| File | What |
| --- | --- |
| `e8_jobs.csv` | every job of the run of record (54,304 rows): condition, workload, shape, M, K, C, repeat, job, CYC_TOTAL, prediction, CYC_ADV, IN_WAIT, OUT_WAIT, call time (tiles), bit_exact |
| `e8_tile_summary.csv` | per run, condition, M: counts, cycles, U predicted / measured, error, waits, call time |
| `e8_shape_summary.csv` | per run, condition, shape, M: GEMM cycles vs prediction, U, padding efficiency |
| `e8_model_error.csv` | per run and condition: Eq. (1) max/mean error, waits |
| `e8_waits.csv` | every job with a nonzero wait counter |
| `utilization_sweep.csv` | data behind Fig. 3 (one row per run, condition, workload, M) |
| `fig_utilization.png/.pdf` | U vs M: Eq. (1) at B = 4, the B = 1 textbook curve, measured tiles and shapes, worst memload job |
| `fig_waits.png/.pdf` | % of 8x8x8 jobs with OUT_WAIT > 0 vs M under memload (other conditions: 0) |
| `e8_env.txt`, `e8_load.csv` | board environment, MD5s, process list; load process reports (memload bandwidth) |
| `raw/e8_run_2026-12-19.txt` | full board log of the run of record |
| `raw/e8_quick_2026-12-19.txt`, `raw/quick/` | the first (quick, 20 repeats) run, also PASS; kept, not used for numbers |
| `raw/prediction_2026-12-19.txt` | prediction written before measuring (+ erratum) |
| `raw/e8_analyze_2026-12-19.txt` | output of `python/e8_analyze.py` |
| `run2_notebook/` | notebook repeat: executed notebook, every job, env, load report, nbconvert log |
| `raw/board_prep_2026-12-19.txt` | MD5 of every file on PC and board |
| `raw/regression_make_test_2026-12-19.txt`, `raw/run_phase1_2026-12-19.txt` | regression logs, both EXIT 0 (no data-path code changed) |
