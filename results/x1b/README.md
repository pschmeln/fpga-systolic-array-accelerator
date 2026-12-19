# X1b: k-tile accumulation in the fabric, measured against X1a

**What:** the wrapper now adds the k-tiles itself. One job runs all KT weight
tiles of one 8-column output block back to back (KT = 98 for layer 1, 8 for
layer 2) and keeps the running int32 sums in an on-chip buffer; only the
finished sums go back to DDR. So a batch needs **10 jobs instead of 800**,
and the A9 no longer sums 98 tiles per output. Everything else is the X1a
setup: same board, same Python 3.10 / PYNQ 3.1.1, same 784-64-10 int8 MLP,
same lean driver style (cacheable buffers, 4 cache syncs per batch, direct
register writes, one poll register). The "before" is the **unmodified X1a
driver run on the same X1b overlay** (KT = 1 is exactly the old job), in the
same session, interleaved repeat by repeat.

| | X1a (before) | X1b (after) |
| --- | --- | --- |
| jobs per batch | 800 (one per 8x8 tile) | **10** (one per 8-column block; KT passes each) |
| input buffer | (Ct, Kt, 8+M, 8) int8 | **the same bytes** (job c = slice c, one DMA transfer of Kt*(8+M)*8 B) |
| output buffer | every tile's (M, 8) int32: 98x / 8x larger | only the finished sums (M, 8) int32 per job |
| k-tile sum | A9, one NumPy reduction | **fabric**, int32 adds into a 1024 x 256-bit BRAM; A9 only re-orders |
| array cycles per job, no waits | 23 + 4M | (KT-1)(M+23) + 23 + 4M (only the last pass pays the 4-beat output link) |

| | |
| --- | --- |
| RTL | `rtl/systolic_axi.v` (KT register 0x20, MMAX register 0x24 = M_MAX = 1024, pass loop, `acc_mem`; `adv_end` registered). Header comment "K-TILE ACCUMULATION" explains the stream format and the cycle model |
| Verification | `tb/tb_systolic_axi.cpp` + `python/axi_vectors.py` (10 new cases with K = KT*8, incl. a real MNIST layer-1 column block over all 784 inputs, KT = 98; new corner cases); `scripts/mutation_test.py` (19 new mutants) |
| Overlay build | `vivado/e3b_overlay.tcl` with `-tclargs name x1b` (same block design as E3b; the `name` argument only changes the project, overlay and report paths) -> `overlays/x1b/accel.{bit,hwh}`, reports in `vivado/` here |
| Board scripts | `sw/x1b_kacc.py` (board; imports the unchanged `sw/x1a_lean.py`, `sw/e3d_mlp.py`, `sw/e5_timing.py`), `sw/x1b_kacc.ipynb` (Jupyter: runs it and plots) |
| PC scripts | `sw/pc_sim/x1b_pc_check.py` + `sw/pc_sim/x1b_mutation_check.sh` (host-logic check with a NumPy stand-in for the X1b fabric; not board evidence), `python/x1b_analyze.py` (tables, figure) |
| Commands | Vivado 2025.1, repo root: `vivado -mode batch -source vivado/e3b_overlay.tcl -tclargs name x1b`. Board, folder with `accel.bit`, `accel.hwh` (x1b), `e4_data.npz`, `e3d_mlp.py`, `e5_timing.py`, `x1a_lean.py`, `x1b_kacc.py`, `golden_model.py`, `quantize.py`, `data.py`: `sudo -S bash -c 'source /etc/profile.d/pynq_venv.sh; source /etc/profile.d/xrt_setup.sh; python3 x1b_kacc.py > log 2>&1; echo "EXIT $?" >> log'` (~3 min). PC (WSL, repo root): `make -C tb test`, `./scripts/run_phase1.sh`, `bash sw/pc_sim/x1b_mutation_check.sh`; analysis: `python python/x1b_analyze.py` (Windows Python 3.13 with matplotlib 3.10 for the figure) |
| Overlay | `overlays/x1b/accel.bit` MD5 20d93ac98d352da65bd3ee6f1414b4ca, `accel.hwh` ff77ea8c1c62defb075803fea6b5e993 |
| Files used on the board (MD5, PC = board) | `x1b_kacc.py` c236f5f874c5b2b08a609fd78ae74a8a; unchanged from X1a: `x1a_lean.py` df64357faf0ae0f87e3d00a36cb4175e, `e3d_mlp.py` 43a7ee11972c5456696ba0f7a92c247e, `e5_timing.py` ee008a1bd6bc5278fa46d8e6253c6802, `golden_model.py` 9b824e84e5148e2bd74aaade7d6c7caf, `quantize.py` 32216f98e15b349e1c395a4220357cd0, `data.py` e1755fe8e05a31b73e53f0d5081c7105, `e4_data.npz` a257f2262d5fa19b6528a272e272e4b5 (from `python/e4_export.py`, not committed). Printed at the top of `raw/x1b_run_2026-12-19.txt` |
| Tools | Vivado 2025.1 (xc7z020clg400-1), Verilator 5.032, board as in X1a: PYNQ 3.1.1, kernel 6.6.10-xilinx-v2024.1, Python 3.10.4, NumPy 1.21.5, A9 650 MHz fixed, FCLK0 100 MHz (`x1b_env.txt`) |
| Commit | the commit that adds this folder |
| Date | 2026-12-19; board run of record 06:25-06:28 UTC; notebook repeat 06:28-06:31 UTC |

## Prediction first (`prediction_2026-12-19.txt`)

Written from the X1a breakdown before any X1b RTL or software existed, with
the checks split into **correctness** (any failure = not built) and
**expectations** (recorded, never loosened). Go/no-go: the pessimistic end of
every range still gained >= 22 %, above the ~15 % bar, so X1b was built.

## Verification before the board

- **Verilator** (`raw/regression_make_test_2026-12-19.txt`): 133 jobs per
  build (OUT_W = 64 and 256), 286,453 / 202,366 checks, 0 failures. Every
  case runs clean and with random input gaps and/or output back-pressure.
  New K-accumulation cases (answer = `golden_model.matmul_int8` over the
  full K, cross-checked against the sum of the cycle-accurate model's
  per-tile results): MNIST layer 1 column block 0 over all 784 inputs (16
  images, KT = 98), MNIST layer 2 column block 0 (KT = 8), random KT = 2, 3,
  5, 7, 98 with M = 1, 17, 200, 1024 (= M_MAX), the worst int32 value at
  K = 784 (all -128 x -128 = 12,845,056), a sign-swinging case, and KT = 1 at
  M = 1500 > M_MAX. Clean jobs hit the cycle formula exactly (e.g. KT = 98,
  M = 1: 2,355 cycles; `tb/axi_cycles_w64.csv`), and the identity
  CYC_TOTAL = KT*8 + ADV + IN_WAIT + OUT_WAIT + 3M + KT held on every job.
  New corner cases: KT resets to 1; START refused with KT = 0 and with
  KT > 1, M > 1024; KT, M and START ignored while busy; byte strobes on KT;
  a misplaced input TLAST at the end of pass 0 is flagged; a multi-pass job
  takes exactly KT*(8+M) beats from a stream that already holds the next job.
- **Mutation testing:** **60/60 real mutants killed**, 2 documented
  equivalents (one old, one new: input TLAST is only meaningful while
  TVALID is high). 19 new X1b mutants, e.g. pass 0 adds the stale buffer,
  the buffer pointer is not reset between passes, the final-pass flag comes
  one pass early, KT ignored, write-back drops the new tile.
- **Lint** clean at N = 4, 8, 16.
- **PC host-logic check** (`raw/pc_mutation_check_2026-12-19.txt`): the
  X1b driver with a NumPy stand-in that decodes each job's DMA slice as KT
  passes is bit-exact on 226 images (M = 1, 7, 100) with 10 jobs per batch;
  6/6 driver mutants caught.
- **Regression:** `make -C tb test` EXIT 0 and `./scripts/run_phase1.sh`
  EXIT 0 (`raw/regression_make_test_2026-12-19.txt`,
  `raw/regression_run_phase1_2026-12-19.txt`). Attempt 1 of `run_phase1.sh`
  (`raw/regression_run_phase1_attempt1_unstaged_vectors_2026-12-19.txt`)
  passed every test and the mutation run, but its reproducibility gate
  printed FAIL and exited 1: the gate compares the regenerated
  `tb/vectors/axi_tests.txt` with the git index, and the new X1b vectors
  were not staged yet. They were staged unchanged and both regressions were
  re-run; the gate then confirmed that regeneration reproduces them byte for
  byte. (Between the attempts the testbench also started recording the
  KT = 98 MNIST job in its waveform; no check changed.)

## Overlay (`vivado/`)

| | E3b | X1b |
| --- | --- | --- |
| WNS / WHS at 100 MHz | +0.602 / +0.022 ns | **+0.977 / +0.030 ns** |
| critical path | `m_rows` -> 32-bit add/compare -> array enable (DSP CE) | AXI-Lite write (GP0) -> START decode (`start_ok`) -> buffer pointer reset; the array-enable path lost its adder (`adv_end` is now a register) |
| LUT / FF (whole design) | 3,097 / 5,141 | 3,409 / 5,229 |
| wrapper + array LUT / FF | 426 / 1,386 | 737 / 1,474 |
| block RAM tiles | 3 | 10.5 (the wrapper's buffer: 7 RAMB36 + 1 RAMB18) |
| DSP | 64 | 64 |

0 errors, 0 critical warnings; FCLK0 gate (`pynq_z2_check_hwh`) PASS, 100.000
MHz; the address map is unchanged (wrapper 0x40000000, DMA 0x40400000). The
reports' standard header had the build PC's host name; it is replaced by `<build-pc>` (header line only).

## Results on the board (`raw/x1b_run_2026-12-19.txt`, RESULT: PASS, EXIT 0)

Method as in X1a/E5: M = 1, 100, 1000 with 10, 100, 1000 images per repeat
(repeat r uses images r*n .. (r+1)*n-1), 1 warm-up + 7 timed repeats, five
modes interleaved on the same images: `x1a`, `x1a_timed`, `x1b` (**the
end to end of record**), `x1b_timed` (per-stage), `x1b_counted` (per-job
counter checks). Every image of every repeat in every mode (120 runs) is
bit-exact on xq, acc1, a1q, acc2, scores and class against the golden model
on the board and the PC golden tensors.

### End to end, ms per image, median of 7 (`x1b_before_after.csv`)

| M | X1a record (results/x1a) | X1a, this session (KT = 1) | **X1b** | IQR X1b | speed-up | gain | predicted X1b |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 11.449 | 11.481 | **3.976** | 0.7 % | **2.89x** | **65.4 %** | ~3.9 (3.0-6.0): held |
| 100 | 0.5626 | 0.5637 | **0.3171** | 0.3 % | **1.78x** | **43.7 %** | ~0.31 (0.25-0.40): held |
| 1000 | 0.4896 | 0.4908 | **0.3097** | 0.2 % | **1.58x** | **36.9 %** | ~0.31 (0.26-0.38): held |

The X1a driver on the new overlay reproduces the X1a record within 0.3 %, so
the before/after difference is the change, not the session. Best batch:
M = 1000, 0.310 ms/image (~3,230 images/s). Instrumentation (`x1b_timed`
vs `x1b`): +4.0 % / +0.5 % / +0.0 %. Reading all counters of every job
(`x1b_counted`): +8.5 % / +0.8 % / +0.1 % (10 jobs, not 800).

### Where the time goes, same session (`x1b_breakdown.csv`, `x1b_stage_vs_prediction.csv`, `fig_before_after.png`)

ms per image (% of that driver's instrumented end to end):

| Category | M = 1: X1a -> X1b | M = 100: X1a -> X1b | M = 1000: X1a -> X1b |
| --- | --- | --- | --- |
| DMA in, software (fill + flush) | 0.812 -> 0.793 (19 %) | 0.1404 -> 0.1408 (44 %) | 0.1323 -> 0.1324 (43 %) |
| DMA out, software (invalidate) | 0.444 -> 0.364 (9 %) | 0.0522 -> 0.0043 (1.4 %) | 0.0488 -> 0.0010 (0.3 %) |
| Control (job loop minus array) | **7.141 -> 0.211** (5 %) | 0.0823 -> 0.0024 (0.8 %) | 0.0077 -> 0.0002 (0.1 %) |
| **Array (counters)** | 0.216 -> 0.192 (4.6 %) | 0.0338 -> **0.0101** (3.2 %) | 0.0322 -> **0.0085** (2.7 %) |
| A9 network math (quantize, k-sum/re-order, post) | 2.766 -> 2.308 (56 %) | 0.2498 -> 0.1541 (48 %) | 0.2660 -> 0.1642 (53 %) |
| Python glue (residual) | 0.263 -> 0.268 | 0.0067 -> 0.0067 | 0.0039 -> 0.0040 |

The X1a array times are X1a's own counter values (`results/x1a`, exact
23 + 4M per job with zero waits); the X1b array times are this run's
counters. The k-sum stage became a re-order only: 0.1024 -> 0.0029 ms at
M = 1000 (`l1_ksum`). Unchanged, as predicted: `quantize`, `l1_fill`,
`l1_flush`, `l1_post`, `l2_post`.

**What dominates now:** at M = 1000, the A9 network math (53 %: quantize
42 %, the rest post-processing) and the activation fill (38 %). The fabric
is 2.7 %. At M = 1, the per-batch fixed costs: post-processing 39 %,
quantize 13 %, the 4 cache syncs (~0.94 ms) 23 %.

### Array cycles: the model holds exactly, and there were no waits

Every counted X1b job in the timing phase (960: 800 at M = 1, 80 at M = 100,
80 at M = 1000, warm-up included) and in the 10,000-image
run (1,000 jobs) took exactly (KT-1)(M+23) + 23 + 4M cycles: 19,230 /
101,400 / 848,400 cycles per batch at M = 1 / 100 / 1000, as predicted.
**IN_WAIT = OUT_WAIT = 0 on all 1,960 counted jobs**, although the
non-final passes take one 64-bit input beat every cycle (800 MB/s, the HP
port's peak at 100 MHz) through 790 KB transfers at M = 1000.

### All test images under X1b (`x1b_10k_runs.csv`, `x1b_10k_images.csv`)

| Run | images bit-exact | top-1 vs golden | correct | accuracy | scores SHA-256 (16) | ms/image |
| --- | --- | --- | --- | --- | --- | --- |
| all10k_M100 (counted, every job vs `matmul_int8` over the full K) | 10,000/10,000 | 10,000/10,000 | 9,801 | **98.01 %** | 14c48cfdac2a5d3f | 3.50 (job check dominates) |
| all10k_M1000 | 10,000/10,000 | 10,000/10,000 | 9,801 | **98.01 %** | 14c48cfdac2a5d3f | 0.312 |

The scores hash is the same as X1a's and E4's runs: identical outputs.

### Repeat: the notebook on the board (`raw/notebook_repeat/`)

`x1b_kacc.ipynb` executed with `jupyter nbconvert --execute` (quick mode: 2
timed repeats, first 1,000 images): RESULT PASS, 0 of 7 expectations failed,
gains 63.2 % / 39.4 % / 36.9 %. Times in the Jupyter kernel are 2-13 %
higher than the script's for both drivers (X1a 12.06 / 0.594 / 0.500 ms);
the quick mode's 2 repeats are not the record.

## Checks (as split in the prediction file)

| Check | Kind | Result |
| --- | --- | --- |
| C1 Verilator bit-exact incl. KT up to 98, identity on every job | correctness | PASS |
| C2 every new mutant killed | correctness | PASS (60/60 real) |
| C3 `make -C tb test`, `run_phase1.sh` | correctness | PASS, EXIT 0 both |
| C4 board: every image bit-exact; 10,000/10,000, 98.01 %, SHA = X1a | correctness | PASS |
| C5 board counted jobs: STATUS, DMA, length, CYC_ADV = KT(M+14), identity | correctness | PASS (1,960 jobs) |
| X1 end-to-end gain within the predicted ranges | expectation | PASS (all three M) |
| X2 waits < 15 % of array cycles | expectation | PASS (0 waits) |
| X3 timing met at 100 MHz | expectation (gates the bitstream) | PASS, WNS +0.977 ns |
| X4 X1a on the new overlay within 10 % of the X1a record | expectation | PASS (+0.2 to +0.3 %) |

## Prediction vs result

| | Predicted | Measured | Verdict |
| --- | --- | --- | --- |
| End to end M = 1 / 100 / 1000 | ~3.9 / ~0.31 / ~0.31 ms | 3.976 / 0.3171 / 0.3097 ms | held |
| Gain vs X1a | ~66 / ~45 / ~37 % | 65.4 / 43.7 / 36.9 % | held |
| Array cycles per batch, no waits | 19,230 / 101,400 / 848,400 | exactly these | held |
| Waits on the input (1 beat per cycle) | 0-15 % of cycles, point ~3 % | **0** on 1,960 jobs | **missed** (pessimistic: the DMA kept up) |
| WNS | +0.2 .. +1.5 ns | +0.977 ns | held |
| Block RAM for the buffer | 8 RAMB36 | 7 RAMB36 + 1 RAMB18 | held (close) |
| Unchanged stages (quantize, fill, flush, post) | unchanged | within 1-3 % | held |
| Job loop M = 1 | 0.27 + 0.024 ms | 0.323 + 0.081 ms | missed (x1.4; L2's 2 jobs cost ~40 us each, incl. 2 register writes and the batch error read) |
| Re-order instead of k-sum | 0.03 / 0.0005 / 0.0007 ms (L1) | 0.076 / 0.0036 / 0.0029 ms | missed (x2.5-7; still <= 2 % of the total) |
| Output invalidate M = 1 | ~154 us per sync | ~180 us | missed slightly (calibration shows ~161 us for a 256 B buffer) |
| What dominates at M = 1000 | quantize ~42 %, fill ~38 % | quantize 42.2 %, fill 37.7 % | held |
| Array share | ~5 / 3 / 3 % | 4.6 / 3.2 / 2.7 % | held |

## Files

| File | What |
| --- | --- |
| `prediction_2026-12-19.txt` | prediction and check split, written before any X1b code |
| `raw/x1b_run_2026-12-19.txt` | full board log of the run of record (last line `EXIT 0`, written by the shell after the script returned) |
| `x1b_reps.csv` | one row per M, mode, repeat: wall time, ms/image, bit-exact count, counters (counted mode), every stage (timed modes), residual, polls per job |
| `x1b_summary.csv` | per M and item (`x1a:<stage>`, `x1b:<stage>`, end to end per mode, `x1b:fabric`, waits): median, min, max, q1, q3, % of the driver's timed end to end |
| `x1b_breakdown.csv`, `x1b_before_after.csv`, `x1b_stage_vs_prediction.csv` | from `python/x1b_analyze.py` (`raw/x1b_analyze_2026-12-19.txt`) |
| `fig_before_after.png/.pdf` | per M: X1a and X1b stacked by category, scaled to the X1a total |
| `x1b_jobs_M1.csv`, `_M100`, `_M1000` | every job of the last counted repeat: M, KT, cycles, CYC_ADV, waits, predicted |
| `x1b_10k_runs.csv`, `x1b_10k_images.csv` | all 10,000 images under X1b |
| `x1b_calib.csv`, `x1b_env.txt` | timer and every X1b buffer's sync cost; environment |
| `vivado/` | utilization (flat and hierarchical), timing summary, clocks, address map, versions (WNS/WHS), FCLK0 gate |
| `raw/quick_run/` | the first (quick, 2-repeat) board run: PASS, gains 64.5 / 43.4 / 36.6 % |
| `raw/notebook_repeat/` | the executed notebook and its nbconvert log |
| `raw/regression_*`, `raw/pc_mutation_check_*` | regressions and the PC host-logic check |
