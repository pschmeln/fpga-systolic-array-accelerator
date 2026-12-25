# N4: a C host that prepares the next batch while the array works is faster than zero-skipping NEON

**Status: built with open findings (2026-12-25).** Every correctness gate passed; three
expectations were missed (below).

**Read this first: N4 was added AFTER the array system had lost.** N2 (`results/n2`) found the C
host + array slower than one core of NEON C that skips zero inputs (NEON / array system
0.91-0.94). N4 is a second try for the side that lost, aimed at two causes named in a review
of N2. N2's result stays valid for the host it measured and is repeated here in the same
visits (row "N2 repeated"). Neither side is tuned again after this.

**Outcome in the wording fixed beforehand (7120bda): "FASTER", in one boot.** With both changes
the array system needs less time than one core of the skipping NEON code, on both cores, at
M = 100 and M = 1000, in all four sessions. Ratio = NEON time / array system time, same visit,
same core, all 10,000 test images per call (above 1 = array faster; `n4_summary.csv`):

| | core 0 | core 1 | range over 32 visits | session medians |
| --- | --- | --- | --- | --- |
| **M = 100** | **1.211** | **1.204** | 1.209-1.228 / 1.203-1.205 | 1.211-1.212 / 1.203-1.205 |
| **M = 1000** | **1.148** | **1.137** | 1.103-1.150 / 1.136-1.139 | 1.148-1.149 / 1.137-1.139 |
| M = 1 (reported only) | 0.201 | 0.208 | 0.200-0.201 / 0.208-0.209 | |

The guard (N2's own skipping binary as the opponent) gives the same word: 1.236 / 1.227 and
1.172 / 1.161.

**A second boot gave the same word (1.200-1.207 and 1.133-1.143): "faster" in two boots.** See "Second boot".

**What the win does not say:**
1. *It needs a queue of batches.* The gain comes from working on batch k+1 during batch k. A call
   holds 100 batches at M = 100 and 10 at M = 1000; the last one has no successor, which is
   why M = 1000 gains less. With a single batch there is nothing to overlap, and the polling
   host's result applies (0.954-0.960).
2. *One batch takes longer* (next section but one): it is throughput that improves, not latency.
3. *One core.* N2 measured skipping NEON on **two** cores at 0.023-0.026 ms per image; the array
   system here needs 0.035-0.039 ms with a one-core host. Different runs and images, so only
   roughly: two-core NEON is still about 1.4-1.7x faster.
4. *Batch 1:* skipping NEON is still 4.8-5.0x faster.
5. *One board.* The numbers in this table are from one boot, the same one as N2; the second boot is below.

## What each change does (paired in the same visits, `n4_summary.csv`)

| Effect, above 1 = faster | core 0, M = 100 / 1000 | core 1, M = 100 / 1000 |
| --- | --- | --- |
| **Shared object**, polling host (A / P) | 1.038 / 1.038 | 1.060 / 1.060 |
| Shared object, skipping NEON (S0 / S) | 1.021 / 1.021 | 1.020 / 1.021 |
| Shared object, dense NEON (D0 / D) | 0.968 / 0.969 | 0.962 / 0.963 |
| **Overlap** (P / O) | **1.270 / 1.196** | **1.257 / 1.186** |
| Both, host (A / O) | 1.318 / 1.241 | 1.333 / 1.257 |

The ratio against skipping NEON in three steps:

| | core 0, M = 100 / 1000 | core 1, M = 100 / 1000 | word by the same rule |
| --- | --- | --- | --- |
| N2 repeated, old binaries (S0 / A) | 0.938 / 0.944 | 0.921 / 0.924 | slower |
| shared object only (S / P) | 0.954 / 0.960 | 0.957 / 0.959 | no clear winner |
| shared object + overlap (S / O) | 1.211 / 1.148 | 1.204 / 1.137 | faster |

So the unequal compiled code did favour NEON in N2, but by 2-4 % only, and removing it alone does not
give the array a win. **The overlap does.** N2's all-images values (0.938 / 0.922, 0.944 / 0.923)
are repeated to within 0.002.

## Time per image (ms, median of 32 visits)

| M | core | A: X4 host | P: polling, shared | **O: overlapped, shared** | D: dense, shared | D0: dense, E7's | **S: skipping, shared** | S0: skipping, N2's |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 0 / 1 | 0.2876 / 0.2959 | 0.2866 / 0.2939 | 0.2325 / 0.2342 | 0.1015 / 0.1141 | 0.0941 / 0.1059 | 0.0467 / 0.0488 | 0.0460 / 0.0480 |
| 100 | 0 / 1 | 0.0468 / 0.0496 | 0.0451 / 0.0468 | **0.0355 / 0.0372** | 0.0823 / 0.0897 | 0.0797 / 0.0862 | **0.0430 / 0.0448** | 0.0439 / 0.0457 |
| 1000 | 0 / 1 | 0.0465 / 0.0496 | 0.0448 / 0.0468 | **0.0375 / 0.0394** | 0.0818 / 0.0892 | 0.0793 / 0.0859 | **0.0430 / 0.0449** | 0.0439 / 0.0458 |

How a call is timed: one interval around the whole loop, first pixel of image 0 in to last class
of image 9,999 out, for P, O, D and S. The first batch (nothing prepared) and the last (idle
waits) are inside. A, D0 and S0 are frozen binaries and report the sum of their batches.

Dense NEON: E7's own binary (D0) is 3-4 % faster than the version linked to the shared object, so
use D0 for a statement about dense NEON: 2.24 / 2.32x at M = 100, 2.11 / 2.18x at M = 1000.

## Latency of one batch (ms, first pixel started to last class out, `n4_latency.csv`)

| M | core | polling host | overlapped host | skipping NEON |
| --- | --- | --- | --- | --- |
| 100 | 0 / 1 | 4.48 / 4.66 | 5.35 / 5.44 | 4.27 / 4.46 |
| 1000 | 0 / 1 | 44.8 / 46.7 | 52.0 / 54.1 | 42.9 / 44.8 |

A batch starts being quantized while the one before it is still on the array, so it is in the system
16-20 % longer than with the polling host, and 21-25 % longer than with skipping NEON.

## Where the time goes (M = 1000, core 0, ms per image, `n4_stages.csv`)

| | quantize + fill before the jobs | jobs (both layers) | of that, used for the next batch | read-outs, layer-2 fill | ReLU + requantize, rescale |
| --- | --- | --- | --- | --- | --- |
| P | 0.0297 | 0.0085 | 0 | 0.0025 | 0.0042 |
| O | 0.0230 | 0.0086 | 0.0072 | 0.0025 | 0.0042 |

The jobs themselves do not get longer. The shared quantize takes 0.0239 ms in P, D and S alike (0.0255
on core 1); in N2 it was 0.0229-0.0257.

## The design (`sw/n4_overlap/`, fixed before any code)

- `n4_shared.c`: quantize, ReLU + requantize, rescale + argmax, compiled once; all four programs
  are in one library and call the same code at the same address (gate G5, from the
  disassembly). Same arithmetic as E7.
- `n4_host.c`: two sets of DMA buffers. While a job of batch k runs, the host quantizes batch k+1 one
  image at a time, then fills its input buffer, reading the DMA status between steps. Batch
  k+1's jobs start only after batch k is finished, so the array sees X4's register sequence.
- Overlay `overlays/x1b`, RTL and buffer layout unchanged. One host core.

**Development** (training images only; array and NEON programs never timed in the same run;
`raw/dev/`): 2 versions of the shared object (as written 0.0291, chosen; rescheduled 0.0310 ms per
image) and 2 chunk sizes for the host (112 pixels 0.0391; 784 pixels 0.0386, chosen).
Changes made before the freeze, all listed:
1. Dense NEON: gcc spilled one more register in E7's loop than in E7's build. The loop was put
   into a function of its own (0.0846 to 0.0820 ms; E7's binary 0.0795). This was a third
   build of something the prediction said would have no version; it only helps the
   opponent, and dense NEON is not the faster opponent at any M.
2. The G5 checker missed calls through the library's jump table and flagged the clock function's
   multiplication; both were errors of the checker (`raw/dev/build_before_freeze.txt`).

## Correctness (all PASS)

| Gate | Result |
| --- | --- |
| G1 10,000 test images, P, O, D, S at M = 1, 100, 1000, six tensors against the golden model | 10,000 / 10,000 in all 12 runs, 9,801 correct (`raw/n4_gates.txt`) |
| G2 200 edge images, M = 1 to 200, one batch, two, odd and even numbers | all bit-exact |
| G3 every timed call, buffers poisoned before it | 2,808 / 2,808 calls, 28,080,000 images |
| G4 sources, record binaries, overlay, data, FCLK0 100 MHz, golden board = PC | PASS in every session |
| G5 one copy of the shared stages | PASS (`raw/n4_build_log.txt`) |
| G6 counters of all 101,100 jobs of three counted calls | PASS |
| G7 negative controls | 7 / 7 caught |

| Control (wrong images of 3,000) | M = 1 | M = 100 | M = 1000 |
| --- | --- | --- | --- |
| m1 jobs read the other buffer set (stale input) | 3000 | 3000 | 3000 |
| m2 one input buffer instead of two | 2999 | **0** | **0** |
| m3 read-out from the other set's output | 3000 | 3000 | 3000 |
| m4 fill before the last pixels are quantized | 3000 | 30 | 3 |
| m5 jobs start before one input block is written | 2979 | 2979 | 1984 |
| m6 cacheable buffers, never flushed | 3000 | 3000 | 3000 |
| m7 prepared state not reset | 2998 | 2800 | 1000 |

m2 behaves as predicted: at M >= 100 the fill never starts before the jobs are over, so a
second buffer set is needed only at M = 1. **Not tested by this:** the two memory barriers. The
build without them also gave 0 wrong images, as in X4; they rest on the ARM ordering rules.

## Against the prediction

| | Predicted | Measured | |
| --- | --- | --- | --- |
| P1 shared object: host, skipping, dense | 1.00-1.08, 0.98-1.03, 0.96-1.02 | 1.038-1.060, 1.020-1.021, 0.962-0.969 | held |
| P2 S / P | 0.93-1.01, no array win | 0.954-0.960 | held |
| P3 O at M = 100 | 0.036-0.043 ms | 0.0355 on core 0 | **missed**, faster |
| P3 P / O at M = 100 | 1.10-1.24 | 1.270 / 1.257 | **missed**, larger |
| P4 S / O | 1.16 (1.06-1.22), 1.14 (1.04-1.20) | 1.20-1.21, 1.14-1.15 | held |
| P5 M = 1 | O 0.22-0.27 ms; NEON 4.5-6x faster | 0.233 / 0.234; 5.0 / 4.8x | held |
| P6 latency O / P | 1.1-1.4 | 1.16-1.20 | held |
| P7 chunk | 784 | 784 | held |
| P8 spread of session medians of S / O | <= 3 % | <= 0.13 % | held |
| P9 N2 repeated | within 0.015 | within 0.002 | held |
| other core idle | idle | not in 62 of 2,496 calls (10 ms or more) | **missed**, below |

The misses in P3 have one cause: I took off 12 % for overhead and memory contention, and hardly any
showed up.

## Open findings

1. **One boot**: closed on 2026-12-25 by the second boot (below), which opened a smaller one: the ratio moved by
   0.3-0.4 % between boots, more than between sessions.
2. **The operator logged in to the board once during S4** (09:05:48 UTC, a few seconds, to read the
   log; the run was slower than estimated). Three calls of one visit (S4, round 7, core 0) show
   29-44 ticks of load on the other core, and they are the extremes of the ranges above (1.228
   and 1.103). As fixed beforehand nothing is excluded; the medians do not move.
3. The array waited for input in almost every job of the counted overlapped calls (99.9-100 %; recorded,
   not compared with the polling host). Total job time did not grow measurably.
4. The skipping kernel and the overlapped host had different amounts of development (three versions of
   products in N2; two chunk sizes here). A still better CPU kernel is possible (N2 README), and
   so is a better host.

## Second boot: "faster" again

**By the rule fixed beforehand (prediction, section 6) the word stands for two boots: FASTER.**

Run on 2026-12-25 after one normal restart of the board (boot id hash c7cbf6cd, first boot
b2957b84), by the steps of `second_boot_plan.txt`; no crash, no re-run, nobody connected during the
sessions. One session of 8 rounds against four in the first boot. Same board, code and
compiler: this tests the boot only and is not an independent reproduction. The tables and text above and below this
section are the first boot's.

| Skipping NEON / overlapped array system | core 0: boot 1 | boot 2 | core 1: boot 1 | boot 2 | word, both boots |
| --- | --- | --- | --- | --- | --- |
| **M = 100** | 1.211 | **1.207** | 1.204 | **1.200** | faster |
| **M = 1000** | 1.148 | **1.143** | 1.137 | **1.133** | faster |
| M = 1 (reported only) | 0.201 | 0.201 | 0.208 | 0.208 | |
| guard, M = 100 | 1.236 | 1.232 | 1.227 | 1.223 | faster |
| guard, M = 1000 | 1.172 | 1.167 | 1.161 | 1.155 | faster |
| polling host, shared object (S / P), M = 100 | 0.954 | 0.951 | 0.957 | 0.954 | no clear winner |
| the same, M = 1000 | 0.960 | 0.956 | 0.959 | 0.955 | no clear winner |
| overlap alone (P / O), M = 100 | 1.270 | 1.269 | 1.257 | 1.257 | |
| the same, M = 1000 | 1.196 | 1.196 | 1.186 | 1.186 | |

- **Correctness:** all gates PASS; 702 / 702 timed calls bit-exact (7,020,000 images), 7 / 7 negative controls caught.
  Without barriers again 0 wrong images, so the barriers are still not tested.
- **Libraries:** compiled again, md5 equal to the first boot's (`libn4.so` 6457ad4d..., `lib_n2.so` 0ca4453f...).
- **Finding: a small shift between boots.** The ratio is 0.3-0.4 % lower in the second boot, outside the range
  of the first boot's four session medians (which spread by 0.13 % at most). The array system's time is the same
  within 0.12 %; skipping NEON was 0.3-0.5 % faster. Cause not tested. So the spread inside one boot
  understates the spread between boots. Over both boots: **1.20-1.21 at M = 100, 1.13-1.15 at M = 1000.**
- Lowest single visit at M >= 100: 1.132. Other core busy (10 ms or more) in 4 of 624 calls; the largest, 170 ms, in
  one call of X4's old host.

Files: `boot2/` (N4 and the N2 repeat), logs in `boot2/raw/`. Analysis: `python python/n4_analyze.py results/n4/boot2 B2`.

## Reproduce

| | |
| --- | --- |
| Board | PYNQ-Z2, PYNQ 3.1.1, kernel 6.6.10-xilinx-v2024.1, Python 3.10.4, gcc 11.2.0, A9 at 650 MHz, FCLK0 100 MHz, overlay `overlays/x1b`. Same boot as N2 |
| Run | as root in `~/jupyter_notebooks/n4` (files: `raw/n4_manifest.txt`, plus `accel.bit/.hwh`, `libx4.so`, `n2_skip/lib_n2.so`, `e4_data.npz`): `nohup bash n4_overlap/run_n4.sh > n4_study_log.txt 2>&1 &`, 72 min |
| When | 2026-12-25, 07:55-09:08 UTC |
| Analysis (PC) | `python python/n4_analyze.py` |
| Host check without the board | `python sw/pc_sim/n4_pc_check.py` (WSL), `raw/dev/pc_check.txt` |
| Commits | 7120bda prediction, 1aeee34 frozen code, and the one that adds this file |
| Regression | `make -C tb test` EXIT 0, `scripts/run_phase1.sh` EXIT 0, 60/60 mutants (`raw/regression_*`); no RTL or existing driver changed |

**See it yourself:** open Jupyter on the board, New -> Terminal, `cd ~/jupyter_notebooks/n4`, then
`cat n4_gates.txt`. For the result open `n4_visits.csv` in a spreadsheet and sort by `S/O`: every row
with M = 100 or 1000 is above 1.10.
