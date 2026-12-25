# N3: with both cores in use on both sides, no clear winner

**Status: built with open findings (2026-12-25).** Every correctness gate passed; three
expectations were missed (below).

**Outcome in the wording fixed beforehand (8e2c3e2): "NO CLEAR WINNER", in one boot.** The array
plus one NEON core is 1.07-1.08x faster than NEON on both cores at batch 100, but only
1.02-1.03x at batch 1,000, under the 1.05 line. The rule asks for both batch sizes.

**A second boot gave the same words for both batch sizes** (1.075-1.076 and 1.020-1.026). See "Second boot".

**Order of events, to be told with every use:** N2 (`results/n2`): the array system lost to one core of
zero-skipping NEON. N4 (`results/n4`), added after that loss: with an overlapped host it won,
one core on each side. N3: the same frozen programs, now with the second core used on both
sides. Nothing was tuned or rebuilt for N3.

Ratio = time of NEON on both cores / time of the array system (overlapped host + array on one core,
NEON on the other), same visit, 30,000 images per call, first pixel to last class with thread start
and join inside. Above 1 = array system faster (`n3_summary.csv`):

| | array on core 0 | array on core 1 | range over 32 visits | session medians | word |
| --- | --- | --- | --- | --- | --- |
| **batch 100** | **1.077** | **1.074** | 1.074-1.082 / 1.072-1.077 | 1.076-1.077 / 1.074-1.075 | faster |
| **batch 1,000** | **1.027** | **1.021** | 1.020-1.029 / 1.020-1.024 | 1.026-1.027 / 1.020-1.023 | no clear winner |

Every session gives the same two words. The array system was ahead in all 128 pairs, so the sign is
stable; "no clear winner" says the lead is small, not that it is noise.

Guard (only the NEON versions the review named: even split and N2's two-thread code): 1.098 / 1.096
and 1.047 / 1.041, the same words. Array side with a proportional split at batch 100 (H100p, reported
only): 1.079 / 1.081.

**With only one core, the array system loses to two-core NEON**, now measured in the same visits:
two-core NEON is 1.60 / 1.68x faster at batch 100 and 1.67 / 1.76x at batch 1,000.

## Times (ms per image, whole call, median of 32 visits)

| array core | H100 | H1000 | H100p | NE | **NP** | N2T | O100 | O1000 | SS |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 0.02058 | 0.02159 | 0.02053 | 0.02260 | **0.02216** | 0.02352 | 0.03541 | 0.03695 | 0.04486 |
| 1 | 0.02063 | 0.02170 | 0.02050 | 0.02260 | **0.02215** | 0.02355 | 0.03716 | 0.03893 | 0.04301 |

H = array system on both cores (array batch 100 or 1,000, NEON batch 100). NE / NP = skipping NEON on both
cores, split 15,000 / 15,000 or 15,300 / 14,700; N2T = N2's own two-thread version, batch 1,000. NP is the
fastest on both, so it is the opponent. O100, O1000, SS = one core alone, the other idle.

The splits (H: 17,000 / 13,000 and 16,000 / 14,000) were fixed in the prediction from N4's
one-core times and not touched afterwards.

## Why so little (`n3_workers.csv`)

1. **The two workers slow each other down.** Against running alone: the array host 2.5-2.7 % (batch
   100) and 4.4 % (batch 1,000), the NEON core beside it 2.5-3.0 %. Two NEON cores lose
   only 0.5-0.9 %. The likely reason is the shared memory (DMA and uncached buffer writes); not tested.
2. **At batch 1,000 the split cannot be even.** The share must be whole batches, and one of the two
   workers waits 30-33 ms of about 650 ms. With perfectly even shares the ratio would be about 1.05-1.06
   on core 0 and 1.05 on core 1 (calculated from the workers' speeds, not measured), on the line, not
   clearly above it.

Thread start, pinning and join cost at most 1.8 ms per call (0.3 %), in both sides alike.

## Correctness (all PASS)

| Gate | Result |
| --- | --- |
| G1 / G3 all 30,000 images of every timed call, six tensors against the golden model, buffers poisoned before | 1,080 / 1,080 calls, 32,400,000 images, 29,403 (3 x 9,801) correct each |
| G2 split: ranges computed back from the pointers given to C; in the gates also a count of writes per image | as planned, each image exactly once, all modes and both array cores |
| G4 sources, `libn4.so` and `lib_n2.so` = the binaries of N4 and N2, overlay, data, FCLK0 100 MHz, golden board = PC | PASS in every session |
| G5 each worker on its own core before and after | PASS |
| G6 negative controls on the split | 6 / 6 caught |

| Control | Wrong images | Never written | Written twice | Caught by |
| --- | --- | --- | --- | --- |
| c1 missing: second range 100 late | 100 | 100 | 0 | golden, poison, pointers, count |
| c2 doubled: 100 images done by both | **0** | 0 | 100 | **pointers, count only** |
| c3 second range shifted by 100 | 100 | 100 | 100 | golden, poison, pointers, count |
| c4 inputs swapped | 30,000 | 0 | 0 | golden, pointers |
| c5 input one whole pass away | 13,000 | 0 | 0 | golden, pointers |
| c6 second worker never runs | 13,000 | 13,000 | 0 | golden, poison, pointers, count |

c2 shows why the range check exists: doubled work gives correct results. c5 is visible only because
the three passes over the test set start at different images.

## Against the prediction

| | Predicted | Measured | |
| --- | --- | --- | --- |
| P1 ratio, batch 100 | 1.075 / 1.075 (1.03-1.10) | 1.077 / 1.074 | held |
| P2 ratio, batch 1,000 | 1.035 / 1.035 (0.99-1.06) | 1.027 / 1.021 | held, lower |
| P3 word | no clear winner, 87 % | no clear winner | held |
| P4 NP fastest; its time; NE slower by | 0.0220-0.0230 ms; 1.5-2.5 % | 0.0222; 2.0 % | held |
| P5 H100, H1000 | 0.0201-0.0212, 0.0210-0.0220 ms | 0.0206, 0.0216-0.0217 | held |
| P6 one-core array system against two-core NEON | 0.59-0.65 | 0.600-0.626 on core 0; 0.596 and 0.569 on core 1 | **missed** at batch 1,000 on core 1 |
| P7 slow-down of a worker of H | 1-4 % | 2.5-4.4 % | **missed** at batch 1,000 |
| P8 spread of session medians | <= 2 % | <= 0.23 % | held |
| wall minus CPU time of a worker | < 1 % | 2 of 1,472 above, 2.2 and 1.5 %, both in one NE call | **missed** |

## Open findings

1. **One boot**: closed on 2026-12-25 by the second boot (below).
2. The word depends on the batch size. "Faster" at batch 100 alone is not the outcome, and must not be
   quoted without the batch-1,000 result.
3. The counter for CPU time of other programs shows 10-22 ticks (10 ms each) in all 128 calls of N2T and at most
   3 in every other call. As only N2T is affected, which starts a new thread for each of its 30 batches, I
   take it for an accounting effect; not proven. N2T is not the fastest NEON version.
4. Both workers are threads of one process; the internal review had proposed two processes. Same
   programs and parallel work, decided and written down before any code.
5. Throughput with 30,000 images waiting. Batch 1, latency and power were not measured here.

## Second boot: "no clear winner" again

**By the rule fixed beforehand (prediction, section 6) the word stands for two boots: NO CLEAR WINNER.**

Run on 2026-12-25 after one normal restart of the board (boot id hash c7cbf6cd, first boot
b2957b84), by the steps of `results/n4/second_boot_plan.txt`; no crash, no re-run, nobody connected during the
sessions. One session of 8 rounds against four in the first boot. Same board, code and
compiler: this tests the boot only and is not an independent reproduction. The tables and text above and below this
section are the first boot's.
It ran after the N4 and N2 repeats, in the same boot, with the first boot's binaries (md5s checked by the script).

| NEON on both cores / array system on both cores | array on core 0: boot 1 | boot 2 | array on core 1: boot 1 | boot 2 | word, both boots |
| --- | --- | --- | --- | --- | --- |
| **batch 100** | 1.077 | **1.076** | 1.074 | **1.075** | faster |
| **batch 1,000** | 1.027 | **1.026** | 1.021 | **1.020** | no clear winner |
| guard, batch 100 | 1.098 | 1.098 | 1.096 | 1.096 | faster |
| guard, batch 1,000 | 1.047 | 1.047 | 1.041 | 1.040 | no clear winner |
| one-core array system against two-core NEON, batch 100 | 0.626 | 0.625 | 0.596 | 0.596 | |
| the same, batch 1,000 | 0.599 | 0.599 | 0.569 | 0.569 | |

- **Correctness:** all gates PASS; 270 / 270 timed calls bit-exact (8,100,000 images), split as planned, 6 / 6 controls
  caught.
- The array system was ahead in all 32 pairs again (lowest 1.019). "Faster" at batch 100 is still not the outcome.
- Each ratio moved by 0.13 % at most. Workers slowed each other by 2.4-4.4 %, as before.
- A timed system job (`motd-news`) ran once during the session (14:48 UTC); nothing was excluded.
- The high tick count of N2T (finding 3) came back in this boot; still unexplained.

Files: `boot2/`, logs in `boot2/raw/`. Analysis: `python python/n3_analyze.py results/n3/boot2 B2`.

## Reproduce

| | |
| --- | --- |
| Board | PYNQ-Z2, PYNQ 3.1.1, kernel 6.6.10-xilinx-v2024.1, Python 3.10.4, A9 at 650 MHz, FCLK0 100 MHz, overlay `overlays/x1b`. Same boot as N2 and N4 |
| Folder | `~/jupyter_notebooks/n3`: a copy of the N4 folder with its compiled libraries, plus `n3_run.py`, `n3_manifest.txt`, `n3_split/` |
| Run | as root there: `nohup bash n3_split/run_n3.sh > n3_study_log.txt 2>&1 &`, 52 min |
| When | 2026-12-25, 09:32-10:24 UTC; nobody connected to the board during the run |
| Analysis (PC) | `python python/n3_analyze.py` (output: `raw/n3_analyze.txt`) |
| Commits | 8e2c3e2 prediction, a9fc986 frozen runner and analyzer, and the one that adds this file |
| Before the freeze | gates without times, and a smoke session with dense NEON in the array's place (`raw/smoke_no_array/`) |
| Regression | `make -C tb test` EXIT 0, `scripts/run_phase1.sh` EXIT 0, 60/60 mutants (`raw/regression_*`); no RTL or existing board program changed |

**See it yourself:** open Jupyter on the board, New -> Terminal, `cd ~/jupyter_notebooks/n3`, then `cat n3_gates.txt`.
For the result open `n3_visits.csv` in a spreadsheet: columns `best/H100` and `best/H1000` are the ratios.
