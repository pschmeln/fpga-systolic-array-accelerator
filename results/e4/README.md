# E4: all 10,000 MNIST test images on the board, bit-exact, 98.01%

**What:** the whole MNIST test set (10,000 images) runs through the 784-64-10
int8 MLP on the PYNQ-Z2. The fabric (E3b overlay: AXI DMA + `systolic_axi`,
8x8 int8, FCLK0 100 MHz, unchanged) does every matrix multiply; the ARM does
quantize, k-tile sums, bias, ReLU, requantize, class rescale and argmax. This
is the E3d driver (`sw/e3d_mlp.py`), **unchanged**; E4 adds only a runner
(`sw/e4_mlp.py`) and an exporter for all 10,000 images (`python/e4_export.py`).
Every image is checked on every intermediate tensor, three ways.

| | |
| --- | --- |
| Scripts | `python/e4_export.py` (PC: model + 10,000 images + PC golden tensors -> `sw/e4_data.npz`), `sw/e4_mlp.py` (board; imports `sw/e3d_mlp.py`), `sw/e4_mlp.ipynb` (the same in Jupyter, plus an accuracy cell) |
| Commands | PC, WSL, repo root: `.venv/bin/python python/e4_export.py`. Board, in a folder holding `accel.bit`, `accel.hwh`, `e4_data.npz`, `e4_mlp.py`, `e3d_mlp.py`, `golden_model.py`, `quantize.py`, `data.py`: `sudo -S bash -c 'source /etc/profile.d/pynq_venv.sh; source /etc/profile.d/xrt_setup.sh; python3 e4_mlp.py'` (exact line at the top of `raw/e4_run_2026-12-19.txt`) |
| Overlay | `overlays/e3b/accel.bit` MD5 7e2e11575b09222c4e2f5d33dcd53d17, `accel.hwh` MD5 9ac63b7ca19845916f097455d29acf89 (same as E3b-E3d) |
| Driver and reference | `e3d_mlp.py` 43a7ee11972c5456696ba0f7a92c247e (same as E3d), `e4_mlp.py` 5e7d52f9f05f6ee3402362580589c78f, `golden_model.py` 9b824e84e5148e2bd74aaade7d6c7caf, `quantize.py` 32216f98e15b349e1c395a4220357cd0, `data.py` e1755fe8e05a31b73e53f0d5081c7105 |
| Data file | `sw/e4_data.npz` MD5 a257f2262d5fa19b6528a272e272e4b5 (6.9 MB, not committed; regenerate with the command above; the MD5 may differ after regeneration because the zip stores timestamps, the arrays do not). Model: `python/artifacts/mlp_int8.npz` |
| Board | PYNQ-Z2, PYNQ 3.1.1, PynqLinux 3.0, kernel 6.6.10-xilinx-v2024.1, Python 3.10.4, NumPy 1.21.5. PC: NumPy 2.5.5 (WSL `.venv`) |
| Commit | the commit that adds this folder (RTL unchanged since E3a, 352fcf5; driver unchanged since E3d, 645b765) |
| Date | 2026-12-19 (board clock UTC; 2026-12-18 US time) |

Every file sent to the board was MD5-checked against the repo
(`raw/board_prep_2026-12-19.txt`), and the script prints the MD5 of each file
it uses at the start of every run.

## What is checked

For every one of the 10,000 images (column `bit_exact_all` in `e4_images.csv`):

- driver (fabric + ARM) == golden on the board, on **xq** (int8 input),
  **acc1** (matmul + bias, before ReLU), **a1q** (int8 hidden), **acc2**, the
  integer class **scores** and the predicted class (one column per tensor,
  `*_ok`);
- golden on the board == golden on the PC (`ref_test_*` in `e4_data.npz`),
  same tensors.

"Golden" is `quantize.QuantMLP.forward_int` (which calls
`golden_model.matmul_int8`), the code that scores 98.01% in Phase 1.

Per DMA job (inside `Fabric.tile`, the run stops at the first failure):
wrapper STATUS == DONE only, no DMA error bits, S2MM length 32*M,
CYC_ADV == M + 14, and in the run of record the returned tile ==
`matmul_int8` of that tile. Per run, PASS also needs: 800 jobs per batch,
every job CYC_TOTAL == 23 + 4M, IN_WAIT = OUT_WAIT = 0, and 9,801 correct.

## The runs

| Run | Images | Batch M | Batches | Jobs | Per-tile golden check |
| --- | --- | --- | --- | --- | --- |
| `all10k_M100` (run of record) | test 0-9,999 | 100 | 100 | 80,000 | on |
| `all10k_M1000` | test 0-9,999 | 1000 | 10 | 8,000 | off (other tiling of the batch; end-to-end checks the same) |

Both runs were done twice: run 1 by the script over SSH, run 2 by executing
the notebook on the board. Run 2 is the result of record (`e4_runs.csv`,
`e4_images.csv`); run 1 is `raw/e4_run_2026-12-19.txt`,
`raw/e4_runs_run1.csv`, `raw/e4_images_run1.csv`.

## Results and where each number comes from

| Number | Value | Source |
| --- | --- | --- |
| Images bit-exact on all six tensors, three ways | 10,000/10,000 in both runs | `e4_runs.csv`, column `img_bit_exact`; per image `e4_images.csv`, column `bit_exact_all` (and `xq_ok` ... `pred_ok`) |
| Mismatched images | **0** in both runs | `e4_runs.csv`, column `mismatch_images` |
| Board predictions = golden (board) = golden (PC) | 10,000/10,000 | `e4_runs.csv`, `top1_agree`; `e4_images.csv`, `hw_pred`, `golden_board_pred`, `golden_pc_pred` |
| **Accuracy on the board** | **9,801/10,000 = 98.01%** in both runs (the golden model's 98.01%, `int_acc_integer` in `mlp_int8.npz`, asserted by `e4_export.py`) | `e4_runs.csv`, columns `correct`, `accuracy_pct`; per image `e4_images.csv`, `hw_correct`; notebook cell 2 in `raw/notebook_check_2026-12-19.txt` |
| Class scores byte-identical across runs and tilings | SHA-256 prefix 14c48cfdac2a5d3f for M = 100 and M = 1000, run 1 and run 2 | `e4_runs.csv`, `scores_sha256_16` |
| Jobs | 80,000 (M = 100) and 8,000 (M = 1000), 800 per batch | `e4_runs.csv`, `jobs`, `batches` |
| CYC_TOTAL == 3N-1+4M | every job (80,000/80,000 and 8,000/8,000) | `e4_runs.csv`, `jobs_clean` == `jobs` |
| Fabric cycles, whole test set | 33,840,000 (M = 100) and 32,184,000 (M = 1000), equal to the prediction | `e4_runs.csv`, `fabric_cycles`, `predicted_cycles` |
| IN_WAIT, OUT_WAIT summed over all jobs | 0, 0 | `e4_runs.csv`, `in_wait_sum`, `out_wait_sum` |
| Closest call between the top two classes | score margin 2 (image 8094, as found in E3d) | `e4_images.csv`, `score_margin` (minimum) |
| Repeatability | run 1 and run 2 identical except wall times | `e4_runs.csv` vs `raw/e4_runs_run1.csv` columns 1-17; `e4_images.csv` vs `raw/e4_images_run1.csv` columns 1-15 (stated in `raw/notebook_check_2026-12-19.txt`) |
| Notebook path | `e4_mlp.ipynb` executes on the board, RESULT: PASS, accuracy 98.01% counted in its own cell | `raw/notebook_check_2026-12-19.txt`, `raw/e4_mlp_executed.ipynb` |

**Wall time is a hint for E5 only, not a paper number.** Python
`perf_counter` around each `forward()` call on the ARM:

| Run | Whole test set | Per image | Source |
| --- | --- | --- | --- |
| M = 100, per-tile check on | 245.8 s (run 1), 254.1 s (run 2) | 24.6, 25.4 ms | `wall_s`, `wall_ms_per_image` |
| M = 1000, per-tile check off | 30.6 s (run 1), 30.2 s (run 2) | 3.06, 3.02 ms | same |

The fabric's share at M = 1000 is 32,184,000 cycles = 0.32 s of ~30 s, about
1%. Golden on the board (not part of the timed runs) took 78.8 s and 80.2 s.

## Prediction vs result

Written before the first run: `raw/prediction_2026-12-19.txt`.

| | Predicted | Measured | Verdict |
| --- | --- | --- | --- |
| Data | 0 mismatches, every tensor, three ways | 0, both runs, both tilings | held |
| Accuracy | 98.01% | 98.01% | held |
| Counters | 23+4M every job, waits 0; 33,840,000 and 32,184,000 cycles | exactly | held |
| Wall time, M = 100 with check | ~260 s | 246-254 s | held |
| Wall time, M = 1000 without check | ~15-20 s plus copies (2-4 ms/image) | ~30 s (3.0 ms/image) | inside the per-image range; the job count alone (8,000 x ~2 ms) under-predicts: larger batches make each job's copies and NumPy slicing slower. For E5 |

## Regression (same day)

No data-path code changed (`e3d_mlp.py`, `golden_model.py`, `quantize.py`
and the RTL have the MD5s above). `make -C tb test` and
`./scripts/run_phase1.sh` were re-run anyway:
`raw/regression_make_test_2026-12-19.txt`, `raw/run_phase1_2026-12-19.txt`
(EXIT lines at the end).
