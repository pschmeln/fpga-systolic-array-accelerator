# X4v: same-boot variance study of the single-core X4 / E7 timing

**Status: built (2026-12-22).** Every correctness check passed: 14,688 of 14,688
timed calls bit-exact against the golden model (board and PC), no poison left, all
gates passed in all 4 sessions. Pre-registered verdicts: **H2 (thread placement)
SUPPORTED; H1, H4 CONTRADICTED; H3 not evaluable as written (between-visit
pgmigrate deltas not logged), contradicted by the pinning contrast; primary
endpoint ACCEPTED.** The "two speed states" of X4 R1 are the two CPU cores, in
the one boot studied: a single-thread run on **core 1 is 6-9 % slower at
M >= 100** (X4 6.0-6.6 %, NEON C 8.4 %; NEON C 12 % at M = 1) than the same run
on core 0, every time, and an unpinned thread lands on either one. The paired
ratio E7 / X4 is stable across sessions (spread 0.75 % at M = 100, 0.32 % at
M = 1000), but that spread describes the fixed core mix of this design; per
core the ratio is 1.70-1.71 (core 0) and 1.73-1.75 (core 1).

**Corrections (2026-12-22, after the Reviewer's check `review/X4V_CHECK_2026-12-22.md`,
objections R-2026-12-22-27..33; no re-measurement, prediction file unchanged):**
H3 relabelled (R-27); an untraceable pgmigrate count removed and the gap
length corrected (R-27); the analyzer's provenance and the rotation confound
stated (R-28, R-29); the per-core effect per code and stage added
(`x4v_core_effect.csv`, R-32); the paired core-0 2-core ratio added
(`x4v_r2_by_core.csv`, R-25); the mechanism paragraph softened (R-33). Both new
CSVs and the new lines of `raw/x4v_analyze.txt` come from the same
`python/x4v_analyze.py`, extended after the data; every earlier output file is
unchanged byte for byte. The text marked "(corrected)" below replaces the
original wording.

Prediction (committed alone before any code or timing): `prediction_2026-12-22.txt`,
commit 91e7bb7. Reviewer input: R-2026-12-22-16..23 (the X4 R1 check).

## Why

X4's independent repeat R1 failed its 5 % reproducibility criterion. The Reviewer
showed the board switches between a fast and a slow state inside one process,
and proposed three hypotheses (H1 other-core activity, H2 placement, H3 page
migration). The Worker added H4 (the idle core's sleep state, from the cpuidle
counters). This study tests all four in one boot (no reboot), and measures how
stable the number the paper quotes (the paired E7 / X4 ratio) really is.

## What was run

- Board: PYNQ-Z2, the same boot as X4 R1 (up 53 min at the start), no reboot, no
  installs, no /proc or /sys writes. Folder `~/jupyter_notebooks/x4v`, filled
  with the committed sources (CR-stripped md5s = `raw/x4v_manifest.txt`, checked
  on the board, and again by each session's gate C4). `libx4.so` rebuilt with the
  unchanged `build.sh`: md5 `eddd32fd24a1b5daf4fc7efd78a78448` = the X4 record's
  library (`raw/build/build_log.txt`). **No data-path code changed.**
- `sw/x4_chost/run_x4v.sh` (as root, detached with nohup; no SSH connection
  between launch 07:33:33 and reconnect 08:34:32 UTC) ran 4 sessions S1-S4
  (07:34-08:29 UTC), each a new Python process (`sw/x4v_variance.py`): gates, 1
  warm-up round (discarded), then 35 rounds in 12 minutes. `raw/x4v_study_log.txt`
  ends `EXIT 0`; each `raw/x4v_S*.txt` ends `RESULT: PASS`.
- A round visits 7 cells in a rotated order: **U-idle** (unpinned, the method of
  every earlier run), **P0/P1-idle** (Python thread pinned to core 0 / 1),
  **P0/P1-hog** (hog.c's memcpy loop on the other core), **P0/P1-spin** (a
  register-only spin loop on the other core). Load program:
  `sw/x4_chost/x4v_load.c`.
- A visit: state probe (x4_rep8_timed and e7_neon at M = 1), then at M = 100 and
  M = 1000 an ABBA sequence of x4_rep8 (A) and e7_neon (B) (plus e7_neon2t in
  U-idle), the timed stage profile at M = 1000, and the probe again. Per call:
  the CPU before/after, /proc/stat, /proc/interrupts, /proc/vmstat migrations,
  cpuidle counters, the thread's migrations; per visit: every thread's CPU time.
- Analysis: `python python/x4v_analyze.py` (`raw/x4v_analyze.txt`), applying the
  prediction's rules as written for H1, H2, H4 and the primary endpoint; H3's
  rule could not be applied as written (see below). (corrected) **The analyzer
  was committed with the results (2146f08), not with the prediction**, so its
  readings of ambiguous phrases in the prediction were fixed after the data:
  spin cells pooled over P0 and P1 for H1(c) and H4, "mostly SLOW" read as
  SLOW > FAST (140 vs 136 decides it), the one U-idle visit whose thread moved
  CPU is counted but not reported separately, and pgmigrate read within visits
  only. Of the verdicts, only H3's label depends on any of these.
- (corrected) **The order is a rotation, not a Latin or counterbalanced
  design.** Rotating a fixed list by one place per round keeps the cyclic
  order, so each cell has the same predecessor in every round except at the
  round start. For U-idle this ties the core it runs on to the cell before it
  (after P1-spin it stays on core 1; at a round start, after the `ps`
  snapshot, it ran on core 0 in 19 of 20 rounds), so U-idle alone cannot tell
  core from carry-over. The pinned cells decide H2 (their round-start visits
  give the same states: P0 FAST, P1 SLOW).

## Correctness (all PASS)

| Check | Result |
| --- | --- |
| C1 bit-exact, every call (6 tensors vs board golden and PC golden) | 14,688 / 14,688 calls (`x4v_calls_S*.csv`, `bit_exact` = `n`) |
| C2 no poison left (result arrays; DMA output buffers for X4 calls) | 0 everywhere |
| C3 no driver error code | 0 |
| C4 provenance gates (sources, libx4.so, overlay, data, FCLK0 100 MHz, golden board = PC on images 0..999) | PASS in S1-S4 |
| C5 load process gone after every visit | 560 / 560, none needed SIGKILL |

## Hypotheses (rules from the prediction, section 5)

States per cell, 140 visits each (4 sessions x 35 rounds; `x4v_states.csv`):

| Cell | FAST | SLOW | unclassified |
| --- | --- | --- | --- |
| U-idle (unpinned) | 18 | 120 | 2 |
| P0-idle | 133 | 0 | 7 |
| P1-idle | 0 | 140 | 0 |
| P0-spin | 136 | 0 | 4 |
| P1-spin | 0 | 140 | 0 |
| P0-hog | 0 | 0 | 140 |
| P1-hog | 0 | 140 | 0 |

| | Verdict | The deciding numbers |
| --- | --- | --- |
| **H2 placement** | **SUPPORTED** | P0-idle 100 % FAST, P1-idle 100 % SLOW; in U-idle the CPU at probe start predicts the state in 138 / 138 classified visits (18 on core 0 all FAST, 120 on core 1 all SLOW) |
| H1 other-core activity | CONTRADICTED | median busy fraction of the other core in SLOW idle visits 0.00 % (rule: < 1 % contradicts); the spin loop does not fix core 1 (P1-spin 140 / 140 SLOW). The hog does slow memory-bound stages (quantize +12.4 to +12.8 %, fill +74 to +76 %, E7 NEON L1 +27 to +28 %, fabric jobs +0.2 %, P0-hog vs P0-idle), but that is ordinary memory contention, not the state |
| H3 page migration | (corrected) **NOT EVALUABLE as written** (between-visit pgmigrate deltas not logged); **contradicted by the pinning contrast** | The rule asks for the pgmigrate_success delta "between the two visits". Only deltas inside each visit were logged; the gaps between visits were not (0.15-0.24 s before idle cells, 0.67-0.87 s before load cells, median 0.67 s, n = 976; `raw/x4v_analyze.txt`, H3 section, from `t0`/`t1` in `x4v_visit_table.csv`). Inside the visits: 262 of 262 state switches had delta 0, and pgmigrate_success summed over all 14,688 calls is 0. In substance H3 is still wrong: in every round the same process with the same buffers changes state when its pin changes. (An earlier version of this row quoted a counter rise over the hour that is in no committed file; it is withdrawn.) |
| H4 idle core's sleep state | CONTRADICTED | the other core's RAM_SR share of idle time: SLOW median 0.560, FAST median 0.594 (within 20 %) |

Two things the design did not plan for, found in the data:
- **The unpinned thread stays where it last ran.** U-idle ran on core 0 only when
  it was the first visit of a round (rounds 7, 14, 21, 28, 35, right after the
  per-round `ps` snapshot; 19 of these 20 visits were on core 0). Otherwise it
  came straight after P1-spin, which had pinned the thread to core 1, and the
  scheduler left it there. So U-idle's 86 % core-1 share is a consequence of the
  rotation, not a property of the earlier runs. It does not change the H2
  verdict (pinned cells decide it), but it means the earlier runs' state was
  decided by wherever the scheduler happened to put the thread.
- **P0-hog is "unclassified"** on all 140 visits: under the hog on core 1, core 0's
  fill stays at the fast value (3.44 M ns) while E7 at M = 1 is slower (0.131
  ms/image), so the two probes disagree. P1-hog is SLOW on both.

Why core 1 is slower is **not known**. Exploratory and not pre-registered: a
read-only dump of the L2 cache controller (PL310) and SCU registers after the
study (`raw/x4v_l2regs_exploratory.txt`, `sw/x4v_l2regs.py`) shows no lockdown by
master (all 16 lockdown registers 0), write-back on, and global prefetch
settings. So the L2 controller does not single out core 1. (corrected) A
per-core setting in the A9's own auxiliary control register (ACTLR) is only one
possibility, and a weaker one than first written: per the Reviewer, mainline
Linux (`arch/arm/mm/cache-l2x0.c`, checked in the 4.18 tree, not in the Xilinx
6.6 tree) sets ACTLR bits 3:1 on every CPU that starts when the PL310's
full-line-of-zero bit is on, and it is on here (aux_ctrl 0x76760001). Next
steps, in this order, all read-only: the `dmesg` L2C lines at the next boot;
pinned per-core microbenchmarks (register loop, L1-resident loop, L2-resident
stream, DDR read stream, memset, non-cacheable stores) to find the first level
of the memory hierarchy that shows the gap; per-core PMU counts if `perf` is
already present. A kernel module to read ACTLR changes the board's software
and comes, if at all, only after those.

Where the gap sits, by stage (corrected; P1-idle / P0-idle medians over all 140
visits of each pinned cell, `x4v_core_effect.csv`; not pre-registered):

| Code / stage | core 1 vs core 0 |
| --- | --- |
| X4 rep8 total, M = 100 / 1000 | +6.0 % / +6.6 % |
| NEON C 1 core total, M = 100 / 1000 | +8.4 % / +8.4 % |
| NEON C at M = 1 (probe) | +12.4 % |
| X4 l1_fill at M = 1 (probe) | +15.1 % |
| X4 quantize / l1_fill / l2_fill (M = 1000) | +10.8 % / +3.2 % / +5.8 % |
| X4 l1_post / l2_post / l1_read / l2_read | +1.9 % / +1.7 % / +0.4 % / +1.5 % |
| X4 fabric jobs l1_jobs / l2_jobs | +0.0 % / +0.0 % |
| NEON C quantize / layer-1 matmul / l1_post / layer 2 / l2_post | +8.2 % / +9.3 % / +2.1 % / +2.4 % / +1.2 % |

The fabric stages do not move; the CPU stages that stream through memory move
most. (The Reviewer's own derivation from the call log gave NEON C +8.3 % /
+8.5 %; the 0.1 pp difference is per-visit means vs per-call medians.)

## Primary endpoint and the numbers for the paper

Paired ratio R = E7 NEON 1 core / X4 rep8 (ms per image, ABBA within one visit;
> 1 means X4 faster), median per session over U-idle visits (`x4v_primary.csv`):

| | S1 | S2 | S3 | S4 | spread | rule |
| --- | --- | --- | --- | --- | --- | --- |
| **R, M = 100** | 1.748 | 1.735 | 1.746 | 1.739 | **0.75 %** | <= 5 %: ACCEPTED |
| **R, M = 1000** | 1.737 | 1.735 | 1.733 | 1.731 | **0.32 %** | <= 5 %: ACCEPTED |
| R, M = 100, pinned core 0 | 1.705 | 1.711 | 1.708 | 1.705 | 0.39 % | (secondary) |
| R, M = 1000, pinned core 0 | 1.709 | 1.708 | 1.705 | 1.704 | 0.30 % | |
| R, M = 100, pinned core 1 | 1.746 | 1.750 | 1.745 | 1.749 | 0.31 % | |
| R, M = 1000, pinned core 1 | 1.737 | 1.737 | 1.734 | 1.733 | 0.23 % | |
| R2 = X4 / E7 2 cores, M = 100 (U-idle) | 1.125 | 1.129 | 1.127 | 1.122 | 0.62 % | |
| R2 = X4 / E7 2 cores, M = 1000 (U-idle) | 1.221 | 1.222 | 1.224 | 1.224 | 0.27 % | |

Every single U-idle visit (138 classified + 2): R from 1.692 to 1.773 at M = 100
and from 1.700 to 1.746 at M = 1000. Context (not in the spread): the X4 record
1.742 / 1.740, R1 1.706 / 1.715 (paired, Reviewer's calculation).

Absolute times by core, medians over all sessions, ms per image (`x4v_two_state.csv`):

| | M = 100 X4 | M = 100 E7 1 core | M = 100 E7 2 cores | M = 1000 X4 | M = 1000 E7 1 core | M = 1000 E7 2 cores | like for like (E7 matmul / fabric jobs) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| core 0 (FAST; P0-idle, n = 133) | 0.0470 | 0.0803 | - | 0.0466 | 0.0795 | - | 6.06x |
| core 1 (SLOW; P1-idle, n = 140) | 0.0498 | 0.0871 | - | 0.0497 | 0.0861 | - | 6.61x |
| U-idle, both states (2 cores in U-idle only) | | | 0.0442 | | | 0.0406-0.0408 | |

What the paper can say: X4 is **1.70-1.75x faster than NEON C on one core** at
M = 100 and 1,000, measured in the same visit on the same core: 1.70-1.71x with
the thread on core 0 and 1.73-1.75x on core 1, each within 0.4 % across four
sessions (corrected: the 0.32-0.75 % U-idle spread reflects this design's fixed
core mix, not the unpinned method); the absolute times depend on which core runs
the thread (core 1 is 6-9 % slower at M >= 100, see the stage table above). The 2-core E7 times do not depend on the state
(0.0442 / 0.0406-0.0408 in both). X4 on one core vs NEON C on two cores is 1.12-1.13x
(M = 100) and 1.22x (M = 1000) slower here, mostly with X4 on core 1. (corrected)
Paired in the same U-idle visit, split by the core X4 ran on
(`x4v_r2_by_core.csv`): **core 0: 1.054x (M = 100, range 1.012-1.082) and
1.140x (M = 1000, range 1.131-1.146), n = 19; core 1: 1.129x and 1.223x,
n = 121.** Caveat: all 19 core-0 visits are round starts (after the `ps`
snapshot), so their core is confounded with that predecessor (see the rotation
note above).

## What this means for earlier items (not re-measured here)

E5, E7, X1a, X1b and X4 all timed single-thread code **unpinned**. Their absolute
single-core times are from whichever core the scheduler chose; the 6-10 % "drift"
between sessions (E5's "about +-6 %", X4 R1) fits that. A protocol fix (pin the
timed thread with `taskset` / `sched_setaffinity` and report the core) is for
the Manager to decide. Nothing was re-measured. (corrected) The Manager
decided on 2026-12-22: from E6 on, every timing pins the timed thread with
`taskset` (or `sched_setaffinity`) and records the core. The finding is from
one boot; the per-core check is to be repeated at the next boot (R-2026-12-22-26).

## Predictions vs results

| Predicted | Result |
| --- | --- |
| My expectation H1 or H4; H2 and H3 contradicted | Wrong: H2 supported, H1/H3/H4 contradicted |
| R_s 1.68-1.76 at both M, spread <= 3 % | Held: 1.731-1.748, spread 0.32-0.75 % |
| R2 1.13-1.23, spread 0-8 % | Held: 1.122-1.224, spread 0.27-0.62 % |
| Spin cells FAST | Half wrong: P0-spin FAST, P1-spin SLOW (the core decides) |
| Hog: x4_rep8 / e7_neon M = 1000 +10 to +60 % vs idle FAST | Held: X4 +24 % (P0-hog 0.0578 vs 0.0466), E7 +22 % (0.0966 vs 0.0795) |
| ~50 visits per cell per session | 35 (visits took longer than estimated; the 12-minute rule decided) |

A 2-round smoke test ran on the same boot before the study (folder `x4vdev`,
0.2 min, `raw/smoke/`, not study data). It already showed core 0 FAST / core 1
SLOW. The prediction was committed before it ran, and no rule was changed
afterwards.

## How to see it yourself

- **Jupyter on the board:** http://pynq:9090, open a terminal (New -> Terminal),
  `cd ~/jupyter_notebooks/x4v`, and look at `x4v_S1.txt`: one line per visit,
  e.g. `P0-idle FAST fill 3.418/3.417 M e7m1 0.0951/0.0952` next to
  `P1-idle SLOW fill 3.934/... e7m1 0.1070/...`.
- **See the core effect live** (as root in that terminal; not run as part of
  this study): `mkdir -p /tmp/o0; taskset -c 0 ../e7/e7_cpu/e7_mlp ../e7/e7_data /tmp/o0 | grep "^REP 1000,neon,"`,
  then the same with `taskset -c 1`. By this study the second should show NEON
  times about 8 % slower.
- **In a spreadsheet:** open `x4v_visit_table.csv`, filter `cell` = `U-idle`, and
  sort by `visit`: the `cpu` column shows 0 only at the start of a round, and
  `state` follows `cpu` exactly.

## Files

| | |
| --- | --- |
| Prediction | `prediction_2026-12-22.txt` (91e7bb7) |
| Code | `sw/x4v_variance.py`, `sw/x4_chost/x4v_load.c`, `sw/x4_chost/run_x4v.sh` (cadf297); `python/x4v_analyze.py`; exploratory `sw/x4v_l2regs.py` |
| Data | `x4v_calls_S*.csv` (every call: CPU, times, stages, all counter deltas), `x4v_visits_S*.csv` (per visit: state, probes, top threads, deltas), `x4v_visit_table.csv`, `x4v_primary.csv`, `x4v_states.csv`, `x4v_two_state.csv`; added after the Reviewer's check: `x4v_core_effect.csv`, `x4v_r2_by_core.csv` |
| Raw | `raw/x4v_study_log.txt`, `raw/x4v_S*.txt` (session logs), `raw/x4v_ps_S*.txt` (per-round `ps`), `raw/build/build_log.txt`, `raw/x4v_manifest.txt`, `raw/x4v_analyze.txt`, `raw/x4v_l2regs_exploratory.txt`, `raw/smoke/`, regression logs |

| | |
| --- | --- |
| Tools | board: PYNQ 3.1.1, kernel 6.6.10-xilinx-v2024.1, Python 3.10.4, NumPy 1.21.5, gcc 11.2.0, A9 650 MHz, FCLK0 100 MHz; PC: Windows Python 3.13 (analysis), WSL2 Ubuntu (regression) |
| Date | 2026-12-22 |
| Commit | the commit that adds this README |
| Regression | `make -C tb test` EXIT 0, `./scripts/run_phase1.sh` EXIT 0 (`raw/regression_*_2026-12-22.txt`); no data-path code changed |
