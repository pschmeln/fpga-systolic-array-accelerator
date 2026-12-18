# E3d: both MNIST layers on the board, bit-exact

**What:** the whole 784-64-10 int8 MLP runs on the PYNQ-Z2. The fabric (the
E3b overlay: AXI DMA + `systolic_axi`, 8x8 int8, FCLK0 100 MHz, unchanged)
does every matrix multiply, one 8x8 weight tile per DMA job. The ARM does the
rest: quantizes the input, splits both layers into tiles, adds the k-tile
partial sums and the bias, ReLU, requantize int32 -> int8, the layer-2 class
rescale, and argmax. Every intermediate tensor is compared with the golden
model (`quantize.QuantMLP.forward_int`, which calls
`golden_model.matmul_int8`; the code that scores 98.01% in Phase 1), run both
on the board's ARM and on the PC.

| | |
| --- | --- |
| Scripts | `python/e3d_export.py` (PC: model + images + PC golden tensors -> `sw/e3d_data.npz`), `sw/e3d_mlp.py` (board), `sw/e3d_mlp.ipynb` (the same in Jupyter) |
| Commands | PC, WSL, repo root: `.venv/bin/python python/e3d_export.py`. Board, in a folder holding `accel.bit`, `accel.hwh`, `e3d_data.npz`, `e3d_mlp.py`, `golden_model.py`, `quantize.py`, `data.py`: `sudo -S bash -c 'source /etc/profile.d/pynq_venv.sh; source /etc/profile.d/xrt_setup.sh; python3 e3d_mlp.py'` (exact lines at the top of `raw/e3d_run_2026-12-18.txt`) |
| Overlay | `overlays/e3b/accel.bit` MD5 7e2e11575b09222c4e2f5d33dcd53d17, `accel.hwh` MD5 9ac63b7ca19845916f097455d29acf89 (same as E3b/E3c) |
| Data file | `sw/e3d_data.npz` MD5 2bbb734660527b2113c1609fde20363b (not committed, 4.5 MB; regenerate with the command above). Model: `python/artifacts/mlp_int8.npz` |
| Board | PYNQ-Z2, PYNQ 3.1.1, board NumPy 1.21.5; PC NumPy 2.5.5 (WSL `.venv`) |
| Commit | the commit that adds this folder (RTL unchanged since E3a, 352fcf5) |
| Date | 2026-12-18 (board clock UTC) |

Every file sent to the board was MD5-checked against the repo
(`raw/board_prep_2026-12-18.txt`, and again at the top of
`raw/e3d_run_2026-12-18.txt`).

## What is checked

For every image of every run, all of these must hold (column `img_bit_exact`
counts images where all hold):

- driver (fabric + ARM) == golden on the board, on **xq** (int8 input),
  **acc1** (matmul + bias, before ReLU), **a1q** (int8 hidden activations),
  **acc2**, the integer class **scores** and the predicted class;
- golden on the board == golden on the PC (from `e3d_data.npz`), same tensors.

Per job (800 per batch: layer 1 = 98 k-tiles x 8 column tiles, layer 2 = 8 x 2
with the 10 outputs padded to 16), the run stops on the first failure of:
tile == `matmul_int8` of that tile (off in the two `_nocheck` runs), wrapper
STATUS == DONE only, no DMA error bits, S2MM length 32*M, CYC_ADV == M + 14.

## The runs

| Run | Images | Batch M | What it exercises |
| --- | --- | --- | --- |
| `first100_M100` | test 0-99 | 100 | the checked sample, one batch |
| `first100_M16` | test 0-99 | 16 (6 x 16 + 1 x 4) | same images, other tiling of the batch, M = 4 tail |
| `first8_M1` | test 0-7 | 1 | one image per batch (M = 1 jobs) |
| `edge_M15` | 15 edge cases | 15 | 3 smallest top-1/top-2 score margins (min 2), 3 quantization flips, 2 misclassified, largest acc1, most negative acc2, largest score; blank, saturated (every pixel 1.0 -> xq 127), checkerboard, uniform noise. Picked by `e3d_export.py` from all 10,000 |
| `smoke_M1000` | test 0-999 | 1000 | smoke check of a large batch (full 10,000 is E4) |
| `first100_M100_nocheck`, `first8_M1_nocheck` | as above | 100, 1 | same end-to-end checks, no per-tile golden check inside the timed loop (cleaner wall-time hint) |

## Results and where each number comes from

| Number | Value | Source |
| --- | --- | --- |
| Images bit-exact on all six tensors, three ways | 100/100, 100/100, 8/8, 15/15, 1000/1000, 100/100, 8/8 (all 7 runs) | `e3d_runs.csv`, column `img_bit_exact`; per image `e3d_images.csv`, column `bit_exact_all`; log `raw/e3d_run_2026-12-18.txt`, lines `CSV ...` |
| Top-1 agreement board vs golden | 100% in every run | `e3d_runs.csv`, column `top1_agree` |
| Edge cases, board class = golden class | 15/15, incl. the min-margin-2 near-tie (scores 10,498 vs 10,496) and both wrong-label cases | `raw/e3d_run_2026-12-18.txt`, lines `edge ...` |
| Jobs per batch | 800 (all runs: jobs = 800 x batches) | `e3d_runs.csv`, columns `jobs`, `batches` |
| CYC_TOTAL == 3N-1+4M | every job (e.g. 6,400/6,400 in `first8_M1`) | `e3d_runs.csv`, `jobs_clean` == `jobs`; `fabric_cycles` == `predicted_cycles` |
| Fabric cycles per batch | 800 x (23+4M): 21,600 (M=1), 338,400 (M=100), 3,218,400 (M=1000) | `e3d_runs.csv`, `fabric_cycles` (per batch = value / `batches`) |
| IN_WAIT, OUT_WAIT summed over all jobs | 0, 0 in every run | `e3d_runs.csv`, `in_wait_sum`, `out_wait_sum` |
| Top-1 vs labels, informational | 99/100 (first 100), 981/1000 (first 1000), the same as the golden model's own predictions | log lines `hw top-1 vs labels`; golden: `e3d_export.py` output (99.00%, 98.10%) |
| Repeatability | run 1 and run 2 identical except wall time | `raw/e3d_runs_run1.csv` vs `e3d_runs.csv` (columns 1-10 and 13-15 equal), `e3d_images.csv` identical in both runs |
| Notebook path | `e3d_mlp.ipynb` executes on the board, RESULT: PASS, plus a fresh 32-image batch (test 200-231) bit-exact with 800 jobs at 151 cycles | `raw/notebook_check_2026-12-18.txt` |

Run 2 (the notebook, `e3d_runs.csv`, `e3d_images.csv`) is the result of
record; run 1 is the script over SSH (`raw/e3d_run_2026-12-18.txt`,
`raw/e3d_runs_run1.csv`).

**Wall time is a hint only, not a paper number.** `wall_ms_per_image` is
Python's `perf_counter` around `forward()` on the ARM, including the
per-job checks: about 1.4 s per image at M = 1 and 15.8 ms per image at
M = 100 without the per-tile check (`*_nocheck` rows), i.e. about 1.75 ms of
ARM time per DMA job (11.196 s / 6,400 jobs), while the fabric needs 0.27 us
for an M = 1 job. Per-stage timing is E5.

## Prediction vs result

Written before the first run: `raw/prediction_2026-12-18.txt`.

| | Predicted | Measured | Verdict |
| --- | --- | --- | --- |
| Data | bit-exact, every tensor | all 7 runs, every image | held |
| Golden on board vs PC | identical | identical | held |
| CYC_TOTAL | 23+4M every job, no waits | every job, IN/OUT_WAIT 0 | held |
| Fabric cycles per batch | 800 x (23+4M) | equal in every run | held |
| Wall time per image, M=1 | ~100-160 ms | ~1,400 ms (no per-tile check) | **missed, ~10x**: I used E3c's ~110 us per job, but that was START-to-done only. The per-job setup (copying the tile into the DMA buffer, three cache flush/invalidate calls, two DMA `transfer()` calls, the counter reads) is ~1.6 ms more. Hint for E5 and X1 |
| Wall time per image, M=100 | ~1-1.6 ms | ~15.8 ms | missed for the same reason (800 jobs x ~2 ms / 100 images) |

## Host-side mutation check (PC only, not board evidence)

To show the comparison can fail, `sw/e3d_mlp.py` was run on the PC against a
NumPy stand-in for the fabric, with three single-line bugs in the driver
(`sw/pc_sim/e3d_mutation_check.sh`, which uses the stand-in in
`sw/pc_sim/pynq/`; log `raw/pc_mutation_check_2026-12-18.txt`):

| Mutation | Caught? |
| --- | --- |
| drop the 2**(n-1) rounding in the requantize (n >= 0 path) | yes: a1q, acc2, scores differ on 100/100 |
| drop the 2**30 rounding in the negative-shift path | no, **equivalent**: the only class with n < 0 has m0 = 2**30 exactly, so the term never changes the result |
| skip the last k-tile | yes: acc2 on 99/100; acc1 only on edge images (real digits have no ink in pixels 776-783, so only the synthetic images catch it at layer 1) |

## Regression (same day)

`make -C tb test` and `./scripts/run_phase1.sh`: see
`raw/regression_make_test_2026-12-18.txt` and
`raw/run_phase1_2026-12-18.txt` (EXIT lines at the end).
