# E5: per-stage timing of the MNIST MLP on the board

**What:** where the wall time per image goes when the PYNQ-Z2 runs the
784-64-10 int8 MLP with the fabric doing every matrix multiply (the E4
workload: E3b overlay, E3d driver, MNIST test images). Each image's time is
split into DMA-in software, DMA-out software, control, array (hardware
counters), A9 network math and Python glue, at batch sizes M = 1, 100 and
1000. Every timed image is checked bit-exact.

| | |
| --- | --- |
| Scripts | `sw/e5_timing.py` (board; imports the unchanged E3d driver `sw/e3d_mlp.py`), `sw/e5_timing.ipynb` (the same in Jupyter, plus plots), `python/e5_analyze.py` (PC; groups and spreads, writes `e5_breakdown.csv`, `e5_spread.csv`, `e5_job_medians.csv`) |
| Commands | Board, folder holding `accel.bit`, `accel.hwh`, `e4_data.npz`, `e3d_mlp.py`, `e5_timing.py`, `golden_model.py`, `quantize.py`, `data.py`: `sudo -S bash -c 'source /etc/profile.d/pynq_venv.sh; source /etc/profile.d/xrt_setup.sh; python3 e5_timing.py'`. PC (WSL, repo root): `.venv/bin/python python/e5_analyze.py` |
| Overlay | `overlays/e3b/accel.bit` MD5 7e2e11575b09222c4e2f5d33dcd53d17, `accel.hwh` 9ac63b7ca19845916f097455d29acf89 (unchanged since E3b) |
| Files used | `e5_timing.py` ee008a1bd6bc5278fa46d8e6253c6802, `e3d_mlp.py` 43a7ee11972c5456696ba0f7a92c247e (same as E3d/E4), `golden_model.py` 9b824e84e5148e2bd74aaade7d6c7caf, `quantize.py` 32216f98e15b349e1c395a4220357cd0, `data.py` e1755fe8e05a31b73e53f0d5081c7105, `e4_data.npz` a257f2262d5fa19b6528a272e272e4b5 (from `python/e4_export.py`, not committed). All MD5-checked on the board: `raw/board_prep_2026-12-19.txt` |
| Board | PYNQ-Z2, PYNQ 3.1.1, kernel 6.6.10-xilinx-v2024.1, Python 3.10.4, NumPy 1.21.5; A9 at 650 MHz (PYNQ `Clocks.cpu_mhz`), 2 cores online, no cpufreq driver (no governor, no DVFS: fixed clock); FCLK0 100 MHz. `e5_env.txt` |
| Timer | `time.perf_counter_ns` = `clock_gettime(CLOCK_MONOTONIC)`, resolution 1 ns; cost of one call in a tight loop (incl. a NumPy store) median 5.33 us (`e5_calib.csv`, `timer_back_to_back`) |
| Commit | the commit that adds this folder (RTL unchanged since 352fcf5, driver since 645b765) |
| Date | 2026-12-19 (board clock UTC; Dec 18 US time) |

## Method

- **Workload:** test images; repeat r of batch size M uses images
  r*n .. (r+1)*n-1 with n = 10 (M = 1), 100 (M = 100), 1000 (M = 1000).
  800 DMA jobs per batch at every M (L1 98 x 8 tiles, L2 8 x 2).
- **Repeats:** 1 warm-up (run, checked, excluded from statistics) + 7 timed
  repeats per M and mode. Per-tile golden check off (it is not part of the
  pipeline); every end-to-end check on.
- **Two modes, interleaved repeat by repeat on the same images:** `plain` =
  the unmodified E3d `BoardMLP.forward`; `timed` = `timed_forward` in
  `e5_timing.py`, the same operations in the same order on the same Fabric
  object and DMA buffers, with timestamps between stages. The cost of
  instrumenting is `timed` minus `plain`.
- **Bit-exact during timing:** every image of every repeat (warm-up
  included, both modes) is compared with the golden model run on the board
  and with the PC golden tensors, on xq, acc1, a1q, acc2, scores and class.
  Plus per job: STATUS DONE, no DMA error bits, S2MM length 32M, CYC_ADV =
  M + 14; per repeat: CYC_TOTAL = 23 + 4M on every job, zero waits.
- **Array time** comes from the wrapper's CYC_TOTAL counter (cycles / 100
  MHz), never as a residual. It is split by the counter identity
  CYC_TOTAL = N + CYC_ADV + waits + (B-1)M + 1 (`rtl/systolic_axi.v` header).
- **Residual** = instrumented end-to-end minus the sum of all timed stages
  (Python loops and calls, the timers themselves).
- **Calibration** (`e5_calib.csv`): cost of the timer, one MMIO read, the DMA
  idle property, and one cache flush/invalidate at M = 1 and 1000.

## Results (run of record: the script run, `raw/e5_run_2026-12-19.txt`)

All repeats bit-exact: 48/48 rows `ok`, `checks failed: 0`, `RESULT: PASS`.

### End to end, ms per image (median of 7; `e5_spread.csv`)

| M | plain (unmodified driver) | instrumented | instrumentation | spread plain: IQR / range | residual (median) |
| --- | --- | --- | --- | --- | --- |
| 1 | 1,334.0 | 1,420.0 | +6.4 % | 1.8 % / 7.3 % | 2.88 % |
| 100 | 15.62 | 16.42 | +5.2 % | 0.3 % / 15.3 % (one outlier rep) | 2.87 % |
| 1000 | 3.048 | 3.179 | +4.3 % | 2.5 % / 5.2 % | 2.14 % |

Best batch of the three: **M = 1000** (3.05 ms/image, ~328 images/s). E8
sweeps more batch sizes.

### By category, % of instrumented end-to-end (`e5_breakdown.csv`)

| Category | stages (`e5_summary.csv` items) | M = 1 | M = 100 | M = 1000 |
| --- | --- | --- | --- | --- |
| DMA in, software | copy_in, flush_in, mm2s_program | 41.1 % | 37.2 % | 23.2 % |
| DMA out, software | sentinel_out, s2mm_program, invalidate, copy_out | 34.2 % | 32.1 % | 21.6 % |
| Control | mreg_write, start_poll_minus_fabric, readback | 16.4 % | 14.5 % | 8.0 % |
| **Array (hardware counters)** | fabric | **0.02 %** | **0.21 %** | **1.01 %** |
| A9 network math | slice, ksum, quantize, pad, l1_post, l2_post | 5.5 % | 13.1 % | 44.1 % (ksum alone 31.7 %) |
| Python glue (residual) | residual | 2.9 % | 2.9 % | 2.1 % |

Array time per image (exact, counters): 0.216 ms (M = 1), 0.0338 ms
(M = 100), 0.0322 ms (M = 1000). At M = 1000 it splits into 0.0081 ms array
steps and 0.0240 ms extra output beats (the 64-bit link sending int32 rows),
0 waits (`e5_summary.csv`, `fabric_*` rows).

### One DMA job, median us (`e5_job_medians.csv`)

| Stage | M = 1 | M = 1000 |
| --- | --- | --- |
| copy_in | 269 | 347 |
| flush_in | 156 | 222 |
| sentinel_out (fill + flush) | 274 | 329 |
| mreg_write | 40 | 54 |
| s2mm_program | 156 | 176 |
| mm2s_program (incl. PYNQ's own second flush) | 311 | 328 |
| start_write | 32 | 35 |
| poll_wait | 74 | 105 |
| invalidate | 156 | 165 |
| copy_out | 31 | 176 |
| readback (8 register reads + checks) | 148 | 157 |
| **sum** | **1,649** | **2,098** |
| fabric (counter) | 0.27 | 40.23 |

Calibration (`e5_calib.csv`): one cache flush or invalidate (XRT `bo.sync`)
costs 144-145 us **regardless of buffer size** (M = 1 and M = 1000 buffers);
one MMIO register read 20.6-20.8 us; the DMA `idle` property 26.2 us. A job
does four syncs (explicit flush of the input, flush of the output after the
sentinel, PYNQ's flush inside `sendchannel.transfer`, invalidate): ~580 us,
about a third of every job.

**Dominant stage:** the per-job driver overhead on the A9 (DMA in/out
software + control): 92 % of the time at M = 1, 53 % at M = 1000. At
M = 1000 the second largest is the ARM's k-tile summation (`ksum`, 31.7 %),
which exists only because the array returns one 8x8 tile per job.

## Prediction vs result

Prediction written before any E5 measurement: `raw/prediction_2026-12-19.txt`
(its file time shows 23:30 local because line endings were normalized after
the run; the content is unchanged and the run started 04:12 UTC = 23:12
local, after it was written).

| | Predicted | Measured | Verdict |
| --- | --- | --- | --- |
| End to end M = 1 / 100 / 1000 | ~1.4 s / ~15 ms / ~3.0 ms | 1.334 s / 15.6 ms / 3.05 ms | held |
| Array share | 0.015 % / 1.1 % (M = 1 / 1000) | 0.02 % / 1.01 % | held (exact cycles) |
| Dominant stage | per-job driver overhead | yes: 92 % (M = 1), 53 % (M = 1000) | held |
| Cache maintenance share of a job at M = 1 | 35-45 % | ~36 % (flush_in 156 + invalidate 156 + two hidden syncs ~144 each, of 1,649 us) | held, low edge |
| NumPy copies share at M = 1 | 5-15 % | copy_in 15.2 + sentinel fill ~7.2 (sentinel_out minus one ~144 us sync) + copy_out 1.8 + slice 1.3 + ksum 3.8 = ~29 % | **missed**: writing 72 bytes into a PYNQ buffer costs ~270 us |
| A9 network math at M = 1000 | < 3 % | 44 % (ksum 32 %) | **missed**: I treated the k-tile sum as negligible; it is 800 int64 adds of a 1000 x 8 block per batch |
| Instrumentation | < +5 % | +6.4 / +5.2 / +4.3 % | missed at M = 1 and 100 (16 timer calls per job at ~5 us) |
| Stage sum vs end-to-end | within 5 % | residual 2.1-2.9 % | held |
| Spread (max-min)/median | < 10 % (M = 1), < 5 % (M = 1000) | 6.7 % timed (M = 1); 12.3 % timed, 5.2 % plain (M = 1000) | missed at M = 1000; IQR <= 3.4 % everywhere. Use median + IQR |
| Bit-exact | every image | every image, every repeat, both modes | held |

## X1 candidates, ranked by expected gain from these numbers

Not implemented (X1 is a separate item). Upper bounds at M = 1000:

1. **Accumulate the k-tiles in the fabric** (one job streams all K/8 weight
   tiles of an output column and returns the finished sums): 800 -> 10 jobs
   per batch. Removes most per-job overhead (53 %) and the ARM k-sum
   (31.7 %) and slicing (7.2 %): bound ~90 % of the time. RTL change
   (wrapper keeps an accumulator per row across tiles). Not one of the three
   PAPER_PLAN candidates; it is closest to "keep data on chip".
2. **Lean driver (software only):** drop the sentinel and the duplicate
   flush, one sync per buffer per batch, read counters only on request,
   faster buffer writes. Rough bound ~25 % at M = 1000 (sentinel 8.5, hidden
   flush ~3.6, readback 4.0, part of copy_in 9.0), ~45 % at M = 1. Weak as
   a hardware contribution; it is the honest "before" baseline for 1.
3. **int8 outputs (B 4 -> 1):** fabric 1.0 % -> ~0.3 %, and copy_out
   shrinks (invalidate does not: its cost is size-independent): ~4 % at
   M = 1000. Ties to Eq. (1) but small end to end.
4. **Double buffering:** can hide at most the 1 % hardware time behind
   software; < 1 % unless 1 or 2 is done first.
5. **Requantize/ReLU in fabric:** l1_post + l2_post = 1.4 % at M = 1000.

## Files

| File | What |
| --- | --- |
| `e5_reps.csv` | one row per M, mode, repeat: wall time, ms/image, bit-exact count, cycles, every stage (timed mode), residual, polls per job |
| `e5_summary.csv` | per M and stage: median ms/image over 7 timed repeats, min, max, q1, q3, % of instrumented end-to-end |
| `e5_breakdown.csv` | per M: the six categories (from `python/e5_analyze.py`) |
| `e5_spread.csv` | per M and mode: median, min, max, IQR, range |
| `e5_job_medians.csv` | per M: median and p95 us per job and stage |
| `e5_jobs_M1.csv`, `_M100`, `_M1000` | every job of the last timed repeat (8,000 / 800 / 800 rows), us per stage, polls, counters |
| `e5_calib.csv`, `e5_env.txt` | timer and primitive costs; board environment |
| `raw/e5_run_2026-12-19.txt` | full board log of the run of record |
| `raw/e5_analyze_2026-12-19.txt` | output of `python/e5_analyze.py` |
| `raw/prediction_2026-12-19.txt` | prediction written before measuring |
| `raw/board_prep_2026-12-19.txt` | MD5 of every file on PC and board |
| `raw/regression_*`, `raw/run_phase1_*` | regression logs (EXIT 0) |

## Repeat: notebook run (run 2), and the first nonzero wait counter on the board

`sw/e5_timing.ipynb` was executed headless on the board right after the
script run (`raw/run2_notebook/`: executed notebook, `e5_reps.csv`,
`e5_summary.csv`, `e5_calib.csv`, `e5_env.txt`).

- **Data:** every image of every repeat bit-exact again (48/48 rows show
  `bit-exact n/n`).
- **Run verdict: `RESULT: FAIL`, by the run's own predefined check**, which
  requires every job to take exactly 23 + 4M cycles with zero waits. In one
  M = 1000 batch (plain mode, repeat 2) the S2MM side back-pressured the
  output stream for **26 cycles in total (OUT_WAIT = 26)**, so the batch took
  3,218,426 cycles instead of 3,218,400. The counter identity still balances
  exactly (3,218,400 + 26). It costs 0.26 us of a ~2.9 s batch, so it does
  not change any timing figure here. It is the first nonzero wait counter
  seen on the board (E3c-E4 and run 1: zero over 100,000+ jobs). Likely
  cause, not proven: DDR or HP-port contention while the DMA wrote results
  (the Jupyter/nbconvert process was also running). The check was **not**
  loosened; E8 must report wait counters per job and say how often they are
  nonzero (`paper/REVIEW.md`, E8/X3 rule).
- **Timing repeatability, run 2 vs run 1** (plain median, ms/image;
  `raw/run2_notebook/e5_reps.csv` vs `e5_reps.csv`): M = 1: 1,411.8 vs
  1,334.0 (+5.8 %); M = 100: 15.81 vs 15.62 (+1.2 %); M = 1000: 2.916 vs
  3.048 (-4.3 %). Run-to-run differences are about +-6 %, larger than the
  within-run IQR. The paper should give medians with the run-to-run spread,
  not three significant figures. Instrumentation cost in run 2: +7.8 / +5.9
  / +1.7 %. Calibration matched run 1 (flush 145-148 us).
