# N2: against NEON C that skips zero inputs, the array system is slower

**Status: built with open findings (2026-12-25).** Every correctness gate passed.
**Outcome in the wording fixed beforehand: "SLOWER".** With a NEON baseline that skips the
81 % zero inputs of MNIST, the C host + array takes longer than one core of the A9 on
both cores, at M = 100 and M = 1000, in all four sessions. Ratio = NEON time / array
system time, same visit, same core (above 1 = array faster; `n2_summary.csv`):

| | core 0 | core 1 | range over all 32 visits | session medians |
| --- | --- | --- | --- | --- |
| **M = 100, skipping NEON** | **0.926** | **0.910** | 0.918-0.930 / 0.904-0.916 | 0.921-0.927 / 0.905-0.912 |
| **M = 1000, skipping NEON** | **0.934** | **0.914** | 0.930-0.937 / 0.905-0.916 | 0.933-0.934 / 0.911-0.914 |
| M = 1, skipping NEON (reported only) | 0.158 | 0.161 | 0.158-0.162 / 0.160-0.161 | |
| M = 100, dense NEON | 1.693 | 1.729 | 1.679-1.712 / 1.713-1.744 | 1.684-1.703 / 1.717-1.738 |
| M = 1000, dense NEON | 1.704 | 1.728 | 1.681-1.710 / 1.709-1.738 | 1.688-1.708 / 1.712-1.736 |

So the earlier 1.70-1.75x (X4v) is reproduced, but only as a statement about a NEON
kernel that multiplies every zero. It is not a win over the best CPU code we have.

**The margin is small. Read this before quoting "slower":**
1. *Images.* The sessions time images 0-999, which are slightly sparser than the whole
   test set (142 against 151 non-zero inputs per image). On **all 10,000 images** the
   ratio is **0.938 / 0.944 (core 0) and 0.922 / 0.923 (core 1)** at M = 100 / 1000
   (`n2_full.csv`; run added after the outcome, `addendum_2026-12-25.txt`). Still below
   0.95 on both cores; on core 0 by only 0.6 points.
2. *Compiler.* Quantize, ReLU + requantize and rescale have the same C source on both
   sides, but gcc's code for them takes 0.8-1.9 us longer per image in the C host. With
   the shared stages set equal, the ratio is 0.95 (images 0-999) or 0.96 (all images),
   which the rule would call "no clear winner" (`n2_equalised.csv`; calculated afterwards,
   not measured as a whole). **The direction does not depend on this:** the products
   alone, list included, take 0.0144-0.0150 ms on the CPU against 0.0167-0.0170 ms for
   fill + array + read-out.
3. *Boots.* The numbers above are from one boot. A second boot gave the same word ("Second boot", below).

Everything was fixed first: prediction, kernel choice rule and wording in 00229ff; frozen
kernel, runner and analyzer in 4f68000, before the array was run at all in this item.

## Correctness (all PASS)

| Gate | Result |
| --- | --- |
| C1 all 10,000 test images, xq, acc1, a1q, acc2, scores, class = golden model on the board and on the PC; M = 1, 100, 1000 with 1 thread, M = 100, 1000 with 2 | 10,000 / 10,000 in all 5 runs, 9,801 correct (98.01 %) (`raw/n2_gates.txt`) |
| C2 200 edge images (all zero, no zero, both clip ends and beyond, one non-zero input, odd / even counts, negative inputs), M = 1, 7, 33, 100, 200, 1 and 2 threads | all bit-exact |
| C3 every timed call, all six tensors, no poison left | 11,592 / 11,592 calls (S1-S4), 1,200 / 1,200 (all-images run) |
| C4 sources, `libx4.so` (the X4 record's, unchanged), overlay, data, FCLK0 100 MHz, golden hashes board = PC | PASS in every session |
| C5 four kernels broken on purpose | 4 / 4 caught |
| C6 synthetic images have exactly the intended number of non-zeros | PASS |

## The kernel, and how it was chosen

`sw/n2_skip/n2_skip.c`. Per image: list the non-zero (index, value) pairs, then walk the
list with two inputs per `vmull`/`vmlal` step (2 x 127 x 127 = 32,258 fits int16) and
32 columns per block, so that one input's weights are one whole 32-byte cache line.
Building the list is timed. Flags, quantize, requantize and the 2-thread split are E7's.

Chosen by the rule committed beforehand (smallest mean of core 0 / 1 x M = 100 / 1000), on
1,000 **training** images, NEON kernels only; the array was not timed. Score in ms per
image, from `raw/dev/dev_round1b.txt` and `dev_round2.txt`:

| Version | Score |
| --- | --- |
| dense (E7), for scale | 0.0830 |
| V1: 16 columns per block (E7's packing) | 0.0492 |
| **V2: 32 columns per block (chosen)** | **0.0448** |
| V3: V2 + groups of 8 / 16 / 32 images per weight block | 0.0450 / 0.0453 / 0.0454 |
| the same with zeros skipped in layer 2 as well | 0.4 to 1.0 % slower in every version |

- Between the two runs of round 1, two code-generation problems found in the
  disassembly were corrected in all versions: quantize ran slower than the same source in
  E7 (0.030 against 0.023 ms) and the list went through the stack
  (`raw/dev/dev_round1.txt`: V2 was 0.0515 before).
- **Not improved on purpose:** quantize, 55 % of the chosen kernel's time. It divides
  every pixel, zeros too. The C host does the same, so a faster quantize belongs on both
  sides; it would move the ratio further away from 1, not towards it.
- Layer 1 still takes about twice the time its instruction count suggests, so a better
  kernel is possible. That would also make the array look worse, not better.

## Absolute times (ms per image, median of 32 visits)

| M | core | C host + array | dense NEON | skipping NEON | dense, 2 cores | skipping, 2 cores |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 0 / 1 | 0.2878 / 0.2961 | 0.0943 / 0.1060 | 0.0456 / 0.0476 | | |
| 100 | 0 / 1 | 0.0469 / 0.0498 | 0.0797 / 0.0862 | 0.0434 / 0.0453 | 0.0436 / 0.0433 | 0.0260 / 0.0252 |
| 1000 | 0 / 1 | 0.0465 / 0.0496 | 0.0792 / 0.0857 | 0.0434 / 0.0453 | 0.0408 / 0.0405 | 0.0233 / 0.0230 |

For the two-core columns, core 0 / 1 is only the visit the call was made in. The array
system, whose host uses one core, is **1.81-2.16x slower than skipping NEON on two cores**
(1.08-1.22x slower than dense NEON on two cores). Skipping makes NEON 1.83-1.90x faster than
dense at M >= 100 and 2.07-2.22x at M = 1.

## N2b: from which density on does the array system win?

Synthetic images, non-zero positions and values random. The array system's time changes by
0.1 % over the whole sweep; the skipping kernel's grows with every non-zero input
(`n2_density.csv`; ratio skipping NEON / array system, M = 1000):

| non-zero inputs | 5 % | 10 % | 15 % | 20 % | 25 % | 30 % | 50 % | 80 % | 100 % |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| core 0 | 0.80 | 0.88 | 0.96 | 1.03 | 1.09 | 1.15 | 1.37 | 1.70 | 1.93 |
| core 1 | 0.79 | 0.87 | 0.94 | 1.00 | 1.06 | 1.11 | 1.33 | 1.64 | 1.85 |

**Break-even density: 17.9-18.3 % non-zero on core 0, 19.8 % on core 1** (sessions 17.8 to
20.3 %; `n2_breakeven.csv`). Above it the array system wins, against this kernel; from about
80-89 % the dense kernel is the faster CPU code, and the array beats that one too.

**MNIST does not sit on this curve.** Its density is 18-19 % (`n2_zero_share.csv`), where the
random images give about a tie, but it measures 0.91-0.94. A likely reason, not tested:
MNIST's zeros come in long runs, which the list builder skips 16 at a time. So the break-even
density holds for scattered zeros; it is not a prediction for any one data set.

Zero inputs, counted (`python/n2_zero_share.py`): layer 1 **80.77 %** of 7,840,000, layer 2
71.94 % of 640,000. This is the source for the "about 80 %" in `results/e7/README.md`.

## Where the time goes (M = 1000, core 0, ms per image, `n2_stages.csv`)

| | quantize | fill or list | products | read-out | ReLU + requantize | layer 2, all | rescale |
| --- | --- | --- | --- | --- | --- | --- | --- |
| C host + array | 0.0257 | 0.0057 | 0.0083 | 0.0017 | 0.0039 | 0.0009 | 0.0003 |
| dense NEON | 0.0229 | | 0.0506 | | 0.0048 | 0.0009 | 0.0003 |
| skipping NEON | 0.0240 | 0.0055 | 0.0110 | | 0.0048 | 0.0009 | 0.0003 |

The skipping row's list and products together include about 0.003 ms for reading the clock
twice per image; the untimed runs above do not have it. That is why its stages add up to
more than 0.0434.

## Against the prediction

| | Predicted | Measured | |
| --- | --- | --- | --- |
| P1 skipping NEON, M = 1000 | 0.036-0.047 / 0.038-0.051 | 0.0434 / 0.0453 | in range, slower than the 0.039 / 0.042 expected |
| P2 ratio | 0.85 (0.77-1.02), "slower" | 0.91-0.93, "slower" | held |
| P3 dense ratio | 1.68-1.77 | 1.69-1.73 | held |
| P4 M = 1 | 0.055-0.080 ms; array 3.5-5.5x slower | 0.046-0.048 ms; 6.2-6.3x slower | **missed**, kernel better than expected |
| P5 two cores | 0.018-0.027 ms; 1.7-2.7x | 0.023-0.026 ms; 1.81-2.16x | held |
| P6 break-even density | 35 % (20-55) | 17.9-19.8 % | **missed**; the rest of P6 held |
| P7 V3 chosen | V3 | V2 | **missed**: image blocking gains nothing |
| P8 spread of session medians | <= 3 % | <= 0.8 % for the skipping ratio | held |

## Open findings

1. One boot only: closed on 2026-12-25 by the second boot (above).
2. The same quantize source runs at 0.0257 ms in the C host, 0.0229 in the dense and 0.0240
   in the skipping NEON library. "Quantize is common to both sides, so it cancels" is
   therefore only true to 3-4 us per image. All shared stages together explain a quarter
   (core 0) to under half (core 1) of the array system's deficit.
3. The array itself does not skip zeros either; nothing here says what one that did would do.

## Second boot: "slower" again

**By the rule fixed beforehand the word stands for two boots: SLOWER.**

Run on 2026-12-25 after one normal restart of the board (boot id hash c7cbf6cd, first boot
b2957b84), by the steps of `results/n4/second_boot_plan.txt`; no crash, no re-run, nobody connected during the
sessions. One session of 8 rounds against four in the first boot. Same board, code and
compiler: this tests the boot only and is not an independent reproduction. The tables and text above and below this
section are the first boot's.

| Skipping NEON / array system | core 0: boot 1 | boot 2 | core 1: boot 1 | boot 2 | word, both boots |
| --- | --- | --- | --- | --- | --- |
| **M = 100**, images 0-999 (rule) | 0.926 | **0.926** | 0.910 | **0.912** | slower |
| **M = 1000**, images 0-999 (rule) | 0.934 | **0.934** | 0.914 | **0.914** | slower |
| M = 100, all 10,000 images | 0.938 | 0.939 | 0.922 | 0.921 | |
| M = 1000, all 10,000 images | 0.944 | 0.944 | 0.923 | 0.923 | |
| M = 1 (reported only) | 0.158 | 0.159 | 0.161 | 0.161 | |
| dense NEON, M = 100 | 1.693 | 1.700 | 1.729 | 1.733 | |
| dense NEON, M = 1000 | 1.704 | 1.704 | 1.728 | 1.732 | |

- **Correctness:** all gates PASS; 2,898 / 2,898 timed calls bit-exact, 1,200 / 1,200 in the all-images run,
  4 / 4 broken kernels caught. `lib_n2.so` compiled again, same md5 (0ca4453f...).
- **The margin is as small as before.** With the shared stages set equal it is 0.95 (images 0-999) or 0.96 (all
  images), "no clear winner" by the same rule (`results/n4/boot2/n2_equalised.csv`). A second boot does not
  remove the compiler caveat above.
- Break-even density 17.9-18.2 % (core 0) and 19.9 % (core 1).
- A timed system job (`ua-timer`) ran once during the session (14:29 UTC) and touched calls of the density sweep
  (30 and 40 %, one round, core 0), not the MNIST calls of the rule; nothing was excluded.

Files: `results/n4/boot2/n2_*.csv`, logs in `results/n4/boot2/raw/`. Analysis: `python python/n2_analyze.py
results/n4/boot2 B2`, then `python python/n2_full_analyze.py results/n4/boot2`.

## Reproduce

| | |
| --- | --- |
| Board | PYNQ-Z2, PYNQ 3.1.1, kernel 6.6.10-xilinx-v2024.1, Python 3.10.4, gcc 11.2.0, A9 at 650 MHz, FCLK0 100 MHz, overlay `overlays/x1b`. Up 27 h at the start; no reboot, nothing installed |
| Run | as root in `~/jupyter_notebooks/n2` (files and md5s: `raw/n2_manifest.txt`, plus `accel.bit/.hwh`, `libx4.so`, `e4_data.npz`): `nohup bash n2_skip/run_n2.sh > n2_study_log.txt 2>&1 &`, 36 min; then `python3 n2_full.py`, 5 min |
| When | 2026-12-25, 06:25-07:02 UTC (S1-S4), 07:08-07:14 (all images). No connection to the board during S1-S4. None of its timed jobs ran in S1-S4 (`raw/n2_study_log.txt`); the other core was busy for a tick (10 ms) or two in 27 of 9,600 one-core calls |
| Analysis (PC) | `python python/n2_analyze.py`, `python python/n2_full_analyze.py`; inputs and hashes `python python/n2_refs.py`, zero count `python python/n2_zero_share.py` |
| Development | `sw/n2_dev.py`; logs and the source of each round in `raw/dev/`. `raw/smoke_no_array/` is a test of the runner with the dense kernel in the array's place |
| Commits | 00229ff prediction, 4f68000 frozen code, the addendum's commit, and the one that adds this file |
| Regression | `make -C tb test` EXIT 0, `scripts/run_phase1.sh` EXIT 0, 60/60 mutants (`raw/regression_*`); no RTL or existing driver changed |

**See it yourself:** open Jupyter on the board, New -> Terminal, `cd ~/jupyter_notebooks/n2`, then
`cat n2_gates.txt` for the bit-exact checks and the four caught mutants. To see the ratio in a
spreadsheet, open `n2_visits.csv` and sort by the column `S/A`: no row with M = 100 or 1000
reaches 0.95.
