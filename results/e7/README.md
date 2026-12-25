# E7: CPU baseline on the A9 (the same int8 MLP in C, -O3, NEON), bit-exact

**Read first: three expectation checks FAILED; every correctness check passed.**
The prediction (`prediction_2026-12-19.txt`, written before any E7 code) split
the checks into correctness (any failure = not built) and expectations
(recorded, never loosened). Run of record: `RESULT: PASS`, `EXIT 0`, and
3 of 6 expectations FAIL. The notebook repeat gives the same pass/fail
pattern:

| Expectation | Predicted | Measured (run of record) | Why the result still stands |
| --- | --- | --- | --- |
| X2 speed order neon < autovec < scalar at M = 1000 | autovec ~0.12 ms (0.08-0.18) | **autovec 0.381 ms is 10 % SLOWER than scalar 0.345 ms** (neon 0.088) | Finding about gcc, not an error: the vectorizer did vectorize the layer-1 loop (`raw/vec_autovec.txt`, 72 NEON multiply/accumulate instructions in `forward_autovec`), but its 64 int32 accumulators need all 16 NEON q registers and are spilled to the stack every iteration (`raw/dis_forward_autovec.txt`: `vldr`/`vstr` pairs around each `vaddw.s16`). The paper must not call the auto-vectorized build "the NEON baseline". The baseline of record is the hand-written NEON one. |
| X4 2-thread speed-up 1.5-2.0x at M = 1000 | 1.5-2.0x | **2.13x** (notebook 2.16x; from the unrounded medians in `e7_reps.csv`, 0.08831 / 0.041555 = 2.125; the 5-decimal medians in `e7_summary.csv` give 2.12x) | Above the band (superlinear). Both halves are bit-exact. Unexplained; hypothesis (not tested): each core has its own 32 KB L1, so two cores hold twice the cached weight stream. Reported as measured. |
| X6 every C variant faster than X1b end to end | yes at every M | **C NEON (1 and 2 cores) is faster at every M; C scalar and C autovec are SLOWER than X1b at M = 100 and 1000** (X1b/C = 0.91x and 0.83x at M = 100; 0.90x and 0.81x at M = 1000) | Plain C without SIMD is slower than the Python-driven accelerator once the batch is large; hand-NEON C is 3.5x faster than it. That is the comparison the paper needs, and it is measured. |

Development before the run of record (all saved, all bit-exact): see "How
the NEON code got its final form" below. The prediction was not changed.

## What was run

The 784-64-10 int8 MNIST MLP, exactly as `python/quantize.py`
`QuantMLP.forward_int` + `python/golden_model.py` `matmul_int8` (quantize
float32 pixels with a float32 divide and round-half-to-even, int8 x int8
matmul with int32 accumulation + int32 bias, ReLU, fixed-point requantize,
second matmul, fixed-point class rescale, argmax), on the PYNQ-Z2's
Cortex-A9 only. The fabric is not used. One binary, four variants:

| Variant | Source | How it is compiled / run |
| --- | --- | --- |
| `scalar` | `sw/e7_cpu/mlp_plain.c` | -O3, auto-vectorization off (`-fno-tree-vectorize -fno-tree-slp-vectorize`), 1 core |
| `autovec` | the same `mlp_plain.c` | -O3 with NEON auto-vectorization, 1 core |
| `neon` (**baseline of record**) | `sw/e7_cpu/mlp_neon.c` | NEON intrinsics for both matmuls and the quantize post-divide; packed weights; two images per weight load; 1 core |
| `neon2t` | `mlp_neon.c` | each batch split in two halves, one pthread per A9 core (M >= 100) |
| `*_timed` | as above | same code with 6 timestamps per batch (per-stage split) |
| NumPy float32 | `sw/e7_cpu.py` | the float model (`x@W1+b1`, ReLU, `@W2+b2`, argmax), NumPy 1.21.5 on ATLAS 3.10.3 BLAS; reference only, not bit-exact by design |

All flags: `-O3 -mcpu=cortex-a9 -mtune=cortex-a9 -mfpu=neon -mfloat-abi=hard
-std=gnu11 -Wall -Wextra` (+ the two `-fno-*` for scalar); gcc resolves
`-march=armv7-a+mp+sec+simd -mthumb`. No `-ffast-math` (it would break the
bit-exact rounding). Built on the board by `sw/e7_cpu/build.sh`
(`raw/build_log_2026-12-19.txt`).

| | |
| --- | --- |
| Scripts | board: `sw/e7_cpu/build.sh`, `sw/e7_cpu/run_e7.sh`, `sw/e7_cpu.py` (imports the unchanged `sw/e3d_mlp.py` (golden on the board, 3-way compare) and `sw/e5_timing.py` (environment log)); Jupyter: `sw/e7_cpu.ipynb`. PC: `python/e7_analyze.py` (comparison table and figure) |
| Commands | board, as root from `~/jupyter_notebooks/e7` with the files below: `bash e7_cpu/run_e7.sh e7_run_2026-12-19.txt` (builds, then runs `python3 e7_cpu.py`; log ends with the real `EXIT` status). Repeat: `jupyter nbconvert --to notebook --execute e7_cpu.ipynb`. PC, repo root: `python python/e7_analyze.py` |
| Board files (MD5, PC = board) | `e7_cpu.py` ae83b6b350056989c2d709f7fdc30aac, `e7_cpu/build.sh` c5ccd3dc137a4cbc63a2c12ab6cf3067, `e7_main.c` 54c07569d63737e1dfd11860ae868fee, `mlp.h` 46bcb664a9d9381ede376f4f7042e926, `mlp_plain.c` d148bfd1492e9f906175a04cf864ce93, `mlp_neon.c` 3130bd5e376641cb27ea51e5b677466f, binary `e7_mlp` 4cbd9e9fdd66614abd5ca8504c9917e0. `e7_cpu/run_e7.sh` (the wrapper that builds, runs and appends `EXIT`) is not in the script's MD5 list; PC copy da7e054b0712d72fc5bdaa72aee70054, board copy not re-hashed (board offline when this folder was checked). Line endings: the board ran copies of `e7_main.c`, `mlp.h` and `mlp_plain.c` that contain CR (Windows) line endings; git stores them with LF only, so a fresh checkout hashes to 899fb362143948c25845e901c0b9a40d, 02b705085bfe99b9e9827cdd9628dde5 and e6ec02f79c6b73de5b252a42d74003c2 respectively (identical to the board files with the CRs removed; checked with `tr -d '\r' | md5sum`). Unchanged from X1b: `e3d_mlp.py` 43a7ee11..., `e5_timing.py` ee008a1b..., `golden_model.py` 9b824e84..., `quantize.py` 32216f98..., `data.py` e1755fe8..., `e4_data.npz` a257f226... (from `python/e4_export.py`, not committed); `python/artifacts/mlp_float32.npz` 978125ca..., `mlp_int8.npz` cd89ea7b... Full list at the top of `raw/e7_run_2026-12-19.txt` |
| Tools / board | gcc 11.2.0 (Ubuntu 11.2.0-19ubuntu1, the PYNQ image's own; nothing installed), PYNQ 3.1.1, kernel 6.6.10-xilinx-v2024.1, Python 3.10.4, NumPy 1.21.5 (ATLAS 3.10.3 libblas). A9 x2 at **650 MHz fixed** (pynq `Clocks.cpu_mhz`; no cpufreq driver, so no governor exists to set; `e7_env.txt`). Second core idle during single-thread runs (no other load; loadavg in `e7_env.txt`); threads not pinned (as X1a/X1b). PL had the X1b bitstream loaded (unused) |
| Commit | the commit that adds this folder |
| Date | 2026-12-19; run of record 15:48-15:50 UTC; notebook repeat 15:51-15:54 UTC |

## Correctness (all PASS)

| Check | Result | Where |
| --- | --- | --- |
| C1 all 10,000 images bit-exact on xq, acc1, a1q, acc2, scores, class, vs golden on the board AND vs PC golden, every variant, M = 100 and M = 1000 | **0 mismatched images in all 8 runs** (scalar, autovec, neon, neon2t x 2 batch sizes) | `e7_10k.csv`; `raw/e7_run_2026-12-19.txt` CHECK10K lines |
| C2 accuracy | **9,801/10,000 = 98.01 %** for every variant and M | `e7_10k.csv` |
| C3 every timed repeat bit-exact vs PC golden | **160/160 repeats, 0 mismatched images** | `e7_reps.csv` column `mismatched_images` |
| C4 golden on board == PC golden | 0 of 10,000 differ | run log |

The notebook repeat passes all four again (`raw/notebook_repeat/`).
NumPy float32: 98.01 % (PC float32 98.01 %), same class as the int8 golden
on 99.90 % of images (reference only).

## Vectorization proof (expectation X1: PASS)

`raw/build_log_2026-12-19.txt` and the `raw/vec_*.txt`, `raw/dis_*.txt` files:

- **autovec**: gcc reports `mlp_plain.c:31:27: optimized: loop vectorized
  using 16 byte vectors` (the `acc[j] += a * w[j]` loop, layer 1 and
  layer 2) and line 54 (bias add). `objdump` of `forward_autovec`: 72 NEON
  multiply/accumulate instructions (24 `vmull.s8`, 48 `vaddw.s16`).
- **neon**: 128 (32 `vmull.s8`, 32 `vmlal.s8`, 64 `vaddw.s16`).
- **scalar**: 0 NEON integer instructions; the vectorizer report has 0
  `optimized` lines.

## Timing (run of record; ms per image, median of 7 timed repeats after 1 warm-up)

Method as X1a/X1b: M = 1, 100, 1000 with 10, 100, 1000 images per repeat
(repeat r = images r*n .. (r+1)*n-1), every variant interleaved repeat by
repeat, `clock_gettime(CLOCK_MONOTONIC)` around each batch's forward call
(float pixels in, class out). Timer cost 1.33 us per call (median,
`e7_c_stdout`), i.e. 1.2 % of one M = 1 NEON image and negligible at
M >= 100. NumPy runs after the C program (same process as the golden check,
same method, not interleaved with C).

| M | C scalar | C autovec | **C NEON, 1 core** | C NEON, 2 cores | NumPy f32 | X1a system | X1b system | X1b fabric only |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 0.3482 | 0.3840 | **0.1134** | n/a | 0.5484 | 11.449 | 3.976 | 0.1923 |
| 100 | 0.3476 | 0.3815 | **0.0886** | 0.0448 | 0.1572 | 0.5626 | 0.3171 | 0.0101 |
| 1000 | 0.3451 | 0.3807 | **0.0883** | 0.0416 | 0.1599 | 0.4896 | 0.3097 | 0.0085 |

(`e7_summary.csv`, `e7_compare.csv`, `fig_e7_compare.png`.) X1a, X1b: end
to end of record (`results/x1a/x1a_before_after.csv`,
`results/x1b/x1b_before_after.csv`; Python driver on the A9 + fabric).
"X1b fabric only" = the array time from the fabric's cycle counters
(`results/x1b/x1b_breakdown.csv`, `array_hw`), no driver, no quantize.
IQR <= 3.1 % for every C row (max: neon M = 1); <= 1.8 % for NumPy.
Notebook repeat medians within 3.3 % of the run of record for every C row;
NumPy differs by up to 4.2 % at M >= 100 and by 20 % at M = 1 (0.548 vs
0.660 ms: NumPy at M = 1 is call-overhead bound and session dependent;
quote it as ~0.55-0.66 ms) (`raw/notebook_repeat/e7_summary.csv`).

What the table says, as ratios of the rows above:

- **C NEON, 1 core, is faster than the X1b accelerator system at every M:
  35x at M = 1, 3.6x at M = 100, 3.5x at M = 1000.** With 2 cores: 7.1x and
  7.4x at M = 100 / 1000.
- **The fabric alone is faster than C NEON at M >= 100**: 0.0085 vs
  0.0883 ms/image at M = 1000 (10.4x; 4.9x vs 2 cores). At M = 1 the fabric
  (0.19 ms, 98 passes of fill/drain for one image) is slower than C NEON
  (0.11 ms).
- So the accelerator *system* loses because of the A9 software around the
  fabric (X1b: quantize 42 %, activation fill 38 % at M = 1000; fabric
  2.7 %), not because of the array.
- Hand-written NEON is 3.9x faster than plain C (M = 1000); gcc's own
  auto-vectorization is 0.91x (slower, X2 above).
- C NEON int8 is 1.8x faster than NumPy float32 on ATLAS at M = 1000.
- C time per image barely depends on M (no per-batch driver cost): scalar
  and autovec within 1 %; NEON 1.28x slower at M = 1 because a batch of one
  image cannot share weight loads between two images.

### Where the C time goes (`*_timed`, M = 1000, % of the timed run)

| Variant | quantize | layer 1 matmul + bias | ReLU + requant | layer 2 | rescale + argmax |
| --- | --- | --- | --- | --- | --- |
| scalar | 13.7 | 84.1 | 1.4 | 0.7 | 0.1 |
| autovec | 12.4 | 85.5 | 1.3 | 0.7 | 0.1 |
| neon | 27.4 | 65.6 | 5.6 | 1.1 | 0.3 |

For NEON: layer 1 = 0.058 ms = 37.7 k cycles at 650 MHz for 50,176 MACs =
0.75 cycles/MAC; quantize = 0.024 ms = 20 cycles per pixel, close to the
A9's non-pipelined float32 divide (the divide must stay IEEE to be
bit-exact with NumPy; NEON on ARMv7 has no divide).

## Against the prediction

| | Predicted (ms/image) | Measured M = 1 / 100 / 1000 | |
| --- | --- | --- | --- |
| scalar | 0.30 (0.22-0.40) | 0.348 / 0.348 / 0.345 | in range |
| autovec | 0.12 (0.08-0.18) | 0.384 / 0.382 / 0.381 | **missed** (register spills, X2) |
| neon | 0.08 (0.06-0.12) | 0.113 / 0.089 / 0.088 | in range |
| neon2t | 0.05 (0.035-0.07/0.075) | n/a / 0.045 / 0.042 | in range |
| NumPy f32 | 0.6 / 0.3 / 0.25 (0.3-2.0 / 0.1-1.5 / 0.1-1.5) | 0.548 / 0.157 / 0.160 | in range |
| quantize | 0.03-0.055 ms | scalar 0.047, neon 0.024 (final code) | in range; dev run 1 (libm `rintf`) was 0.08: missed then |
| X1, X3, X5 | | PASS | |
| X2, X4, X6 | | FAIL (top of this file) | |

The predicted consequence held: C NEON beats the X1b system end to end at
every M (predicted ~50x / ~4x / ~4x, measured 35x / 3.6x / 3.5x).

## How the NEON code got its final form (development runs, before the run of record)

Correctness passed in every development run; only speed changed. Each
version's sources and log are saved:

| Run | Code | NEON ms/image M = 1000 | Change that followed, and why |
| --- | --- | --- | --- |
| dev 1 (`raw/dev_quick_run1_v1code_*`, src `raw/dev_v1_src/`) | `rintf()` per pixel; NEON matmul on the row-major W1 | 0.1615 (quantize 49 %) | the libm `rintf` call cost ~80 us/image: replaced by the exact IEEE add/subtract of 1.5*2^23 after clipping (`mlp.h` `quant_px`, all variants) |
| dev 2 (`raw/dev_quick_run2_v2code_*`, src `raw/dev_v2_src/`) | v1 + `quant_px` + activations via `vdup_lane` | 0.1237 | matmul at ~0.9 cycles/MAC: each 16-column pass strides through 50 KB of W1 using half of each cache line; and NumPy float32 (0.16) was nearly as fast, a sign of a weak baseline |
| dev 3 (`raw/dev_quick_run3_v3code_c_only_*`, C program only) | final `mlp_neon.c`: packed weights (built once at load), 2 images per weight load, quantize clip/round/narrow in NEON | 0.0809 | none; this is the code of the run of record |

These are standard CPU GEMM techniques (packing, register blocking). The
scalar and autovec builds use the same `quant_px` but otherwise stay plain
C on purpose: they show what the compiler alone does with the same source.
**Added 2026-12-25:** zero-skipping is now done and measured, `results/n2/README.md`: it is
1.8-1.9x faster than the `neon` row here at M >= 100. The zero share is 80.77 % of all test
pixels (`results/n2/n2_zero_share.csv`). The paragraph below is the state of Dec 19.

Not done (stated, not hidden): zero-skipping (about 80 % of MNIST pixels
quantize to 0; the array does not skip either), further register blocking,
an int8 NEON library (that is item X2).

## How to see it

- **Jupyter on the board**: http://pynq:9090, folder `e7`, open
  `e7_cpu.ipynb` and run all cells (~4 min). Step 1 prints the compiler,
  the flags, the vectorizer report and the NEON instruction counts; step 3
  shows the comparison table and a log-scale bar chart; step 5 the
  10,000-image table. The executed copy from the repeat run is
  `raw/notebook_repeat/e7_cpu_executed.ipynb`.
- **The NEON instructions themselves**: on the board,
  `less ~/jupyter_notebooks/e7/e7_cpu/dis_forward_neon.txt` (copies here as
  `raw/dis_forward_*.txt`); search for `vmull.s8`. In
  `dis_forward_autovec.txt` the `vldr`/`vstr` lines between the `vaddw.s16`
  are the register spills behind X2.
- **Figure**: `fig_e7_compare.png` (log scale, all rows of the table).

## Files

| File | What |
| --- | --- |
| `prediction_2026-12-19.txt` | prediction, written first |
| `e7_summary.csv` | per M and mode: median, min, max, quartiles, IQR %, stage %, images/s |
| `e7_reps.csv` | every repeat of every C mode (warm-up flagged), with mismatch count and stage ns |
| `e7_numpy_reps.csv` | every NumPy float32 repeat |
| `e7_10k.csv` | all-10,000-image runs: mismatches, accuracy per variant and M |
| `e7_compare.csv`, `fig_e7_compare.png/.pdf` | the comparison table and figure (`python/e7_analyze.py`; a rerun reproduces the CSV and PNG byte for byte; since R1 F1 (Dec 22) the PDF carries no creation date and a rerun reproduces it byte for byte too) |
| `e7_env.txt` | board environment (clock, cores, kernel, NumPy BLAS, gcc) |
| `raw/e7_run_2026-12-19.txt` | run of record log (MD5s, checks, summary, EXPECT lines, `RESULT: PASS`, `EXIT 0`) |
| `raw/e7_c_stdout_2026-12-19.txt` | the C program's own output (timer cost, CHECK10K, every REP line) |
| `raw/build_log_2026-12-19.txt`, `raw/vec_*.txt`, `raw/dis_forward_*.txt` | compiler, flags, vectorizer reports, disassembly of the three forward functions |
| `raw/notebook_repeat/` | the nbconvert repeat: executed notebook, its summary and 10k CSVs |
| `raw/dev_*` | development runs and sources (table above) |
| `raw/regression_*_2026-12-19.txt` | `make -C tb test` (EXIT 0; 60/60 real mutants killed) and `./scripts/run_phase1.sh` (EXIT 0; reproducibility gate PASS) logs. E7 changes no RTL or Python data path; an earlier `make` run was cut off by a session pause (`Hangup` in mutation) and was re-run in full; the file holds the complete re-run |

## Erratum (2026-12-22)

Line 108 ("7.4x at M = 100 / 1000", the 2-core C NEON speed-up over the X1b
system) is wrong at M = 1000: 0.3097 / 0.04156 = 7.45 (`e7_compare.csv`
row "X1b system", M = 1000; `e7_summary.csv` neon2t, M = 1000), which rounds
to **7.5x**. M = 100 (0.3171 / 0.04480 = 7.08, 7.1x) is right. The line is
left as written; this note corrects it. No measurement changes.

## Erratum (2026-12-22, X4v)

The "superlinear" 2-thread speed-up of 2.13x at M = 1000 (expectation X4
above) reflects the single-thread run on **core 1**, not a property of the
2-thread code. The same-boot study X4v (`results/x4v/README.md`) found that a
single-thread run on core 1 is 6-9 % slower than on core 0 (NEON C +8.4 % at
M = 1000, `results/x4v/x4v_core_effect.csv`), while the 2-core time does not
depend on where the thread starts. From `results/x4v/x4v_two_state.csv`
(M = 1000, ms per image): NEON C 1 core 0.079484 on core 0 and 0.086122 on
core 1, 2 cores 0.040584-0.040844. So the speed-up is **1.95-1.96x with the single
thread on core 0** (0.079484 / 0.040844 = 1.946 to 0.079484 / 0.040584 = 1.958)
and 2.11-2.12x on core 1, which matches the E7 run of record. The E7 single-
thread times (0.0883-0.0886) are slow-core values. The L1-doubling hypothesis
in the table above is **superseded**: superlinear only against the slow core.
The numbers above are left as measured; this note adds the explanation. E7 was
timed unpinned; nothing in E7 was re-measured.
