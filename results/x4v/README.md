# X4v: same-boot variance study of the single-core X4 / E7 timing

**Status: built (2026-12-22).** Every correctness check passed: 14,688 of 14,688
timed calls bit-exact against the golden model (board and PC), no poison left, all
gates passed in all 4 sessions. Pre-registered verdicts: **H2 (thread placement)
SUPPORTED; H1, H3, H4 CONTRADICTED; primary endpoint ACCEPTED.** The "two speed
states" of X4 R1 are the two CPU cores: a single-thread run on **core 1 is
6-8 % slower** than the same run on core 0, every time, and an unpinned thread
lands on either one. The paired ratio E7 / X4 is stable across sessions (spread
0.75 % at M = 100, 0.32 % at M = 1000).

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
  prediction's rules as written.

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
| H3 page migration | CONTRADICTED | 262 of 262 state switches between consecutive idle visits had pgmigrate_success delta 0; in 133 rounds two idle cells of the same process were in different states with no migration. (The counter did rise 1731 -> 2020 over the hour, outside the measured visits, most likely the sessions' buffer allocations; the gaps between visits, about 1 s each, are not covered.) |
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
settings. So the L2 controller does not single out core 1. A per-core setting
(e.g. the A9's own auxiliary control register, set separately for each core at
boot) would fit, but it cannot be read from user space.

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
M = 100 and 1,000, measured in the same visit on the same core, stable to within
1 % across four sessions; the absolute times depend on which core runs the
thread (core 1 is 6-8 % slower). The 2-core E7 times do not depend on the state
(0.0442 / 0.0406-0.0408 in both). X4 on one core vs NEON C on two cores is 1.12-1.13x
(M = 100) and 1.22x (M = 1000) slower here, mostly with X4 on core 1; with X4 on
core 0 it would be about 0.0466 / 0.0407 = 1.14x at M = 1000 (from the two tables,
not a paired measurement).

## What this means for earlier items (not re-measured here)

E5, E7, X1a, X1b and X4 all timed single-thread code **unpinned**. Their absolute
single-core times are from whichever core the scheduler chose; the 6-10 % "drift"
between sessions (E5's "about +-6 %", X4 R1) fits that. A protocol fix (pin the
timed thread with `taskset` / `sched_setaffinity` and report the core) is for
the Manager to decide. Nothing was re-measured.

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
| Data | `x4v_calls_S*.csv` (every call: CPU, times, stages, all counter deltas), `x4v_visits_S*.csv` (per visit: state, probes, top threads, deltas), `x4v_visit_table.csv`, `x4v_primary.csv`, `x4v_states.csv`, `x4v_two_state.csv` |
| Raw | `raw/x4v_study_log.txt`, `raw/x4v_S*.txt` (session logs), `raw/x4v_ps_S*.txt` (per-round `ps`), `raw/build/build_log.txt`, `raw/x4v_manifest.txt`, `raw/x4v_analyze.txt`, `raw/x4v_l2regs_exploratory.txt`, `raw/smoke/`, regression logs |

| | |
| --- | --- |
| Tools | board: PYNQ 3.1.1, kernel 6.6.10-xilinx-v2024.1, Python 3.10.4, NumPy 1.21.5, gcc 11.2.0, A9 650 MHz, FCLK0 100 MHz; PC: Windows Python 3.13 (analysis), WSL2 Ubuntu (regression) |
| Date | 2026-12-22 |
| Commit | the commit that adds this README |
| Regression | `make -C tb test` EXIT 0, `./scripts/run_phase1.sh` EXIT 0 (`raw/regression_*_2026-12-22.txt`); no data-path code changed |
