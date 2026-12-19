# X1a: the lean software driver, measured with the E5 method

**What:** the best software-only driver for the same hardware, measured
against the E5 driver. It's the "before" for X1b, the in-fabric k-tile
accumulation. Same E3b overlay, same Python 3.10 / PYNQ 3.1.1 on the A9,
same 784-64-10 int8 MLP, same 800 jobs of 8x8 per batch. No RTL change.
Only the host software is different:

| | E3d driver (E5 "before") | lean driver (`sw/x1a_lean.py`) |
| --- | --- | --- |
| DMA buffers | one small pair, reused by every job | one input and one output buffer per layer, holding **all** jobs of the batch |
| buffer memory | PYNQ default `allocate()` = **non-cacheable** (see finding 1) | `allocate(..., cacheable=True)` |
| data in | weights + activations copied per job | weight tiles written once at allocation; per batch one vectorized write of the activation rows |
| cache syncs | 4 per job (3,200 per batch) | 4 per batch (flush L1 in, invalidate L1 out, flush L2 in, invalidate L2 out) |
| sentinel | output filled + flushed per job | none |
| DMA programming | PYNQ `transfer()` (flushes again), `MMIO.write` | 4 register writes through a memoryview of PYNQ's mmap'd register array |
| completion | poll wrapper STATUS + 2 DMA `idle` properties | poll one register (S2MM_DMASR: idle and error bits) |
| per-job readback | 8 register reads + checks | none (`lean`); all of them, checked, in `lean_counted` |
| k-tile sum | 800 int64 adds per batch | one NumPy reduction over the output buffer (int32, exact: \|sum\| <= 98*8*127*128 < 2^31) |

| | |
| --- | --- |
| Scripts | `sw/x1a_lean.py` (board; imports the unchanged `sw/e3d_mlp.py` and `sw/e5_timing.py`), `sw/x1a_lean.ipynb` (Jupyter: runs it and plots), `sw/x1a_sync_check.py` (board negative control), `sw/pc_sim/x1a_pc_check.py` + `sw/pc_sim/x1a_mutation_check.sh` (PC host-logic check, not board evidence), `python/x1a_analyze.py` (PC: before/after tables and figure) |
| Commands | Board, folder holding `accel.bit`, `accel.hwh`, `e4_data.npz`, `e3d_mlp.py`, `e5_timing.py`, `x1a_lean.py`, `golden_model.py`, `quantize.py`, `data.py`: `sudo -S bash -c 'source /etc/profile.d/pynq_venv.sh; source /etc/profile.d/xrt_setup.sh; python3 x1a_lean.py'` (then `python3 x1a_sync_check.py`). PC (WSL, repo root): `bash sw/pc_sim/x1a_mutation_check.sh`; `.venv/bin/python python/x1a_analyze.py` (tables; the figure needs matplotlib: run it with Windows Python 3.13 / matplotlib 3.10.3) |
| Overlay | `overlays/e3b/accel.bit` MD5 7e2e11575b09222c4e2f5d33dcd53d17, `accel.hwh` 9ac63b7ca19845916f097455d29acf89 (unchanged since E3b) |
| Files used (MD5, PC = board) | `x1a_lean.py` df64357faf0ae0f87e3d00a36cb4175e, `e3d_mlp.py` 43a7ee11972c5456696ba0f7a92c247e, `e5_timing.py` ee008a1bd6bc5278fa46d8e6253c6802, `golden_model.py` 9b824e84e5148e2bd74aaade7d6c7caf, `quantize.py` 32216f98e15b349e1c395a4220357cd0, `data.py` e1755fe8e05a31b73e53f0d5081c7105, `e4_data.npz` a257f2262d5fa19b6528a272e272e4b5 (from `python/e4_export.py`, not committed). Printed by the run: `raw/x1a_run_2026-12-19.txt` |
| Board | PYNQ-Z2, PYNQ 3.1.1, kernel 6.6.10-xilinx-v2024.1, Python 3.10.4, NumPy 1.21.5; A9 650 MHz, 2 cores, no cpufreq driver (fixed clock, no governor); FCLK0 100 MHz (`x1a_env.txt`) |
| Timer | `time.perf_counter_ns` (CLOCK_MONOTONIC), ~5.1 us per call (`x1a_calib.csv`) |
| Commit | the commit that adds this folder |
| Date | 2026-12-19 (board clock UTC), run 05:41-05:48 UTC |

## Method (same as E5)

- Batch sizes M = 1, 100, 1000; one repeat uses 10, 100 and 1000 test
  images; repeat r uses images r*n .. (r+1)*n-1. 1 warm-up + 7 timed repeats.
  Same timer, same environment and governor logging (`e5_timing.environment`).
- **Four modes, interleaved repeat by repeat on the same images:**
  `e5plain` = the unmodified E3d driver (the before, re-measured in this
  session); `lean` = the lean driver with no timers (**the end to end of
  record**); `lean_timed` = the same code with ~20 timestamps per batch (the
  per-stage breakdown); `lean_counted` = the same code plus, per job, reads
  and checks of STATUS (DONE), MM2S_DMASR (idle, no error), S2MM length
  (32M), CYC_ADV (M+14), CYC_TOTAL (23+4M) and both wait counters (0).
- **Array time** = the sum of CYC_TOTAL from `lean_counted` (same images,
  same buffers) / 100 MHz. `jobs_minus_fabric` = the timed job loop minus
  that: the A9 programming and polling cost of the jobs.
- **Bit-exact:** every image of every repeat in every mode (96 runs, 3 M x 8 repeats x 4 modes), on xq,
  acc1, a1q, acc2, scores and class, against the golden model run on the
  board and against the PC golden tensors.
- **All test images** under the lean driver: `all10k_M100` (`lean_counted`
  plus a check of **every tile** against `golden_model.matmul_int8`) and
  `all10k_M1000` (`lean`).

## Results (`raw/x1a_run_2026-12-19.txt`)

### End to end, ms per image, median of 7 (`x1a_before_after.csv`)

| M | E5 run of record (E3d driver) | E3d driver, this session | **lean (X1a)** | IQR lean | speed-up vs this session | vs E5 record |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 1,334.0 | 1,301.7 | **11.45** | 0.2 % | **114x** | 117x |
| 100 | 15.62 | 14.79 | **0.563** | 0.3 % | **26x** | 28x |
| 1000 | 3.048 | 2.890 | **0.490** | 0.6 % | **5.9x** | 6.2x |

Best batch: M = 1000, 0.490 ms/image (~2,040 images/s).
Instrumentation (`lean_timed` vs `lean`): +1.7 % / +0.4 % / +0.1 %.
Stage-sum residual: 2.3 % / 1.2 % / 0.8 %. Per-job counter reads
(`lean_counted` vs `lean`): +181 % / +37 % / +4 %, about 26 us per job (7
register reads + checks). So reading every counter on every job is now a
large cost by itself.

### Where the lean driver's time goes, % of `lean_timed` (`x1a_breakdown.csv`, `x1a_summary.csv`)

| Category | items | M = 1 | M = 100 | M = 1000 |
| --- | --- | --- | --- | --- |
| DMA in, software | l1/l2_fill, l1/l2_flush | 6.9 % | 24.9 % | 27.1 % |
| DMA out, software | l1/l2_invalidate | 3.8 % | 9.3 % | 10.0 % |
| Control (job loop minus array) | jobs_minus_fabric | **61.4 %** | 14.4 % | 1.5 % |
| **Array (counters)** | fabric | **1.9 %** | **6.0 %** | **6.6 %** |
| A9 network math | quantize, l1/l2_ksum, l1/l2_post | 23.6 % | **44.0 %** | **54.1 %** |
| Python glue (residual) | residual | 2.3 % | 1.2 % | 0.8 % |

Largest single items: M = 1: the job loop (7.15 ms/image, 800 jobs at about
9.2 us each, one poll per job). M = 100: `l1_fill` 20.2 %, `quantize`
18.7 %, `l1_ksum` 16.9 %. M = 1000: `quantize` 26.8 % (0.131 ms/image),
`l1_fill` 23.9 %, `l1_ksum` 20.7 %, `l1_invalidate` 9.7 %. The 4 cache syncs
per batch are 8.9 % (M = 1), 13.5 % (M = 100), 12.6 % (M = 1000).

Array time per image is unchanged from E5 (exact counters): 0.216 / 0.0338 /
0.0322 ms. With the driver overhead removed, it is now 6-7 % of the time at
M >= 100, not 1 %.

### All test images under the lean driver (`x1a_10k_runs.csv`, `x1a_10k_images.csv`)

| Run | images bit-exact | top-1 vs golden | correct | accuracy | scores SHA-256 (16) | ms/image |
| --- | --- | --- | --- | --- | --- | --- |
| all10k_M100 (counted + every tile vs `matmul_int8`) | 10,000/10,000 | 10,000/10,000 | 9,801 | **98.01 %** | 14c48cfdac2a5d3f | 10.05 (tile check dominates) |
| all10k_M1000 (lean) | 10,000/10,000 | 10,000/10,000 | 9,801 | **98.01 %** | 14c48cfdac2a5d3f | 0.508 |

**The run's verdict is `RESULT: FAIL`, from the run's own strict counter
check.** In `all10k_M100`, 4 of the 80,000 counted jobs had
**IN_WAIT > 0 (15 cycles in total)**, so jobs_clean = 79,996. Every tile
and every image is still bit-exact. These are the first input-side waits
seen on this board: E3c-E8 saw none in more than 100,000 jobs, and E8's
DDR-load test produced only OUT_WAIT. A likely cause, supported but not
proven: the lean driver sends START about 2 us after it programs the
MM2S channel. The E3d driver left hundreds of us between the two, so the
DMA's input FIFO was always full when the array started. Now a slow DDR
read can leave the array waiting for an input beat. The cost is 0.15 us in
a 100 s run. The check was **not** loosened. In the timing phase (`lean_counted`,
8 repeats at each M: 76,800 jobs), every job was exactly 23 + 4M
with zero waits (`x1a_jobs_M*.csv` hold the last repeat).

### Negative control: are the 4 syncs per batch needed? (`raw/x1a_sync_check_2026-12-19.txt`)

| M | normal | output invalidate removed | input flush removed |
| --- | --- | --- | --- |
| 1 (8 batches) | 8/8 bit-exact | **0/8** | **0/8** |
| 100 (4 batches) | 400/400 | 400/400 (stale lines already evicted; informational) | **0/400** |

So with cacheable buffers the syncs are required. At M = 100 the 2.4 MB
output buffer does not fit in the 512 KB L2, and the next batch's own
traffic evicts the stale lines before they are read. That's luck, not
correctness. The first attempt only ran at M = 100 and expected that case
to fail; it is kept in `raw/x1a_sync_check_attempt1_2026-12-19.txt`.
The M = 1 case and its expectation were set before the second run.

## Findings that change the E5 reading

1. **PYNQ's default `allocate()` gives non-cacheable memory.** In pynq
   3.1.1, `_xrt_allocate(..., cacheable=0)` creates an XRT "normal" BO, and
   `PynqBuffer.cacheable` still returns True (it is `not coherent`). So the
   E3d/E5 driver's 4 syncs per job did no cache maintenance: each was about
   144 us of fixed ioctl cost (`invalidate_uncached_default_24500KB`
   137.9 us for 24.5 MB). Its NumPy reads ran on uncached memory:
   summing a 24.5 MB buffer takes 398 ms uncached vs 100 ms cacheable
   (`x1a_calib.csv`).
2. **On cacheable buffers a sync costs time in proportion to its size:**
   ~1.9 ns per byte (`x1a_calib.csv`: 6.2 MB flush 11.8 ms, 24.5 MB invalidate
   47.3 ms, 24 KB ~0.19 ms). So "one sync per buffer per batch" is not
   free at large M: 12.6 % of the time at M = 1000.
3. **Register access cost was mostly PYNQ's Python wrapper:**
   `MMIO.read` 19.7 us vs 5.8 us through the memoryview in the same timing
   loop (both include the ~5 us timer).

## Prediction vs result (`raw/prediction_2026-12-19.txt`, written before any X1a code ran)

| | Predicted | Measured | Verdict |
| --- | --- | --- | --- |
| End to end M = 1 | ~24 ms (15-50) | 11.45 ms | **missed** (faster: job 9.2 us, not ~22) |
| End to end M = 100 | ~0.5 ms (0.3-1.0) | 0.563 ms | held |
| End to end M = 1000 | ~0.32 ms (0.2-0.6) | 0.490 ms | held (range), point low |
| Job loop per job | 20-25 / ~25 / 50-55 us | 9.2 / 14.4 / 49.3 us (M = 1 / 100 / 1000) | missed low at M = 1 and 100; held at 1000 |
| Sync costs | 144 us each, size-independent to 32 KB; 6 MB flush 2-10 ms, 25 MB invalidate 10-40 ms | uncached: 144 us at any size; cacheable: 11.8 ms and 47.3 ms | **missed**: did not know the E5 buffers were uncached |
| k-tile sum, M = 1000 batch | 30-60 ms | 104 ms (cacheable) | missed (x2) |
| Activation fill, M = 1000 batch | 20-40 ms | 119 ms | **missed** (x3-6: 8 broadcast copies, strided) |
| Dominant at M = 1 | job loop ~75 % | job loop 61 % | held |
| Dominant at M = 1000 | A9 math + memory-bound parts > 60 %, quantize the largest single stage, job loop ~15 %, array ~10 % | 91 %, quantize 26.8 %, job loop 8.1 % incl. array, array 6.6 % | held |
| Instrumentation | < +2 % | +1.7 / +0.4 / +0.1 % | held |
| Bit-exact, 10,000 images, 98.01 % | yes | yes, both runs | held |
| Counted mode: every job 23 + 4M, zero waits | yes | yes in the timing phase; 4 / 80,000 jobs with IN_WAIT in all10k_M100 | **missed** (strict check FAIL; see above) |

## What X1b removes (sets its prediction; not measured)

The in-fabric k-tile accumulation turns 800 jobs per batch into about 10
and returns finished sums. From the lean breakdown, the time it can remove
is the job loop (control 61 % at M = 1), the k-tile sum (21 % at
M = 1000), and most of the L1 output invalidate (9.7 %), because the
output gets 98x smaller. It cannot remove `quantize`, the post-processing
or the array time. Whether it removes the activation fill depends on how
X1b streams the inputs. The X1b prediction will be written in
`results/x1b/` before it is measured.

## Files

| File | What |
| --- | --- |
| `x1a_reps.csv` | one row per M, mode, repeat: wall time, ms/image, bit-exact count, counters (counted mode), every stage (timed mode), residual, polls per job |
| `x1a_summary.csv` | per M and item: median ms/image over 7 repeats, min, max, q1, q3, % of `lean_timed` |
| `x1a_breakdown.csv`, `x1a_before_after.csv` | from `python/x1a_analyze.py`: categories; E5 vs E3d-this-session vs lean |
| `x1a_jobs_M1.csv`, `_M100`, `_M1000` | every job of the last counted repeat: cycles, CYC_ADV, waits |
| `x1a_10k_runs.csv`, `x1a_10k_images.csv` | all 10,000 images under the lean driver |
| `x1a_calib.csv`, `x1a_env.txt` | primitive costs (timer, MMIO vs memoryview, every sync size, cacheable vs uncached); environment |
| `fig_before_after.png/.pdf` | share of time per category, E5 driver vs lean, per M (totals on top) |
| `raw/prediction_2026-12-19.txt` | prediction, written before any X1a measurement |
| `raw/x1a_run_2026-12-19.txt` | full board log of the run of record (its last line `EXIT 0` is a logging slip, the shell expanded `$?` too early; the script printed `RESULT: FAIL` for the reason above) |
| `raw/quick_run/` | the first (quick, 2-repeat) run with the default non-cacheable buffers and numpy-view register access: all bit-exact, 17.4 / 0.88 / 0.76 ms/image; it is what showed finding 1 |
| `raw/x1a_sync_check*_2026-12-19.txt` | negative control, both attempts |
| `raw/pc_mutation_check_2026-12-19.txt` | PC host-logic check: unmodified PASS, 5/5 lean-logic mutants caught |
| `raw/x1a_analyze_2026-12-19.txt`, `raw/regression_*`, `raw/run_phase1_*` | analysis output, regressions |
