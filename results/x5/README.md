# X5: per-core range for the older unpinned single-thread timings

**Status: built (2026-12-22), with open expectation findings.** Every correctness
check passed: 16 / 16 pinned runs, every timed repeat bit-exact against the
golden model (on the board and the PC golden tensors), every 10,000-image run
10,000 / 10,000 bit-exact at 98.01 % (X1a and X1b scores SHA `14c48cfdac2a5d3f`),
every input file's md5 = the run of record's, every thread sample on its pinned
core. Five pre-registered **expectations failed** (listed first, below); none
of them touches correctness, and no rule was changed after the data.

Prediction (committed alone before any X5 code or run): `prediction_2026-12-22.txt`, commit 19ae4b1.

## Read first: the expectation checks that failed

| Check (prediction section 3) | Result | Why the numbers still stand |
| --- | --- | --- |
| X1 core-1 / core-0 ratio in [1.00, 1.12] on every CPU-timed metric | 30 / 31; **E7 NEON M = 1: 1.144** | Above the band, same direction. X4v's own probe gave +12.4 % at M = 1; the band was too tight. |
| X3 the 2 runs on one core within 3 % | 48 / 49; **E7 autovec M = 100 core 0: 3.04 %** | One metric, 0.04 pp over. The range below uses both runs, so it includes this spread. |
| X4 X1a, X1b, E7 scalar/autovec/NEON M = 1 inside their range or within 2 % | **E7 autovec M = 1000: old 0.3807 is 3.15 % above the range** (0.3562-0.3690) | Reported as measured: that old value is not explained by core placement alone. |
| X4 E5: at least one of 6 old values outside by > 2 % | **0 of 6 outside: all 6 inside** | My prediction was wrong in the good direction: the E5 record sits inside the per-core range. |
| X5 e7_cpu.py NEON vs X4v per core within 3 % | **2 of 4 over**: core 1 +4.1 % (M = 100), +3.3 % (M = 1000); core 0 +1.9 %, +2.5 % | The two harnesses differ (E7: the C program's own loop; X4v: e7_neon called through ctypes inside an ABBA visit). See "E7 NEON: which range" below. |

Also seen (not a pre-registered check): in all 4 X1a runs the strict counter
check of the script printed `RESULT: FAIL` because some `lean_counted` jobs had
**IN_WAIT > 0** (per run 1-7 of 24 counted repeats, 4-102 wait cycles in the
timing phase; 16-149 in all10k_M100), on both cores. Every such job's cycle
count is exactly the model plus its counted waits, and every image is
bit-exact; the X1a record saw the same kind of wait only in all10k_M100. The
analyzer accepts a script FAIL only when this holds (`_waits_only`), as the
prediction says. X1a's all10k_M1000, E5 and X1b runs: 0 waits.

## What was run

- Board: PYNQ-Z2, **the same boot as X4v** (up 6 h 32 min at the start), no
  reboot, no installs, no /proc or /sys writes. Session 13:13:04-14:36:19 UTC,
  `raw/x5_session_log.txt` ends `EXIT 0`.
- `sw/x5_run.sh` (as root, detached with nohup): for each run it copies the
  item's input files byte for byte from the original board folder into a new
  folder `~/jupyter_notebooks/x5/<item>_r<round>_c<core>/`, checks their md5
  against `sw/x5_manifest.txt` (= the md5s printed in the committed run-of-record
  logs), and runs the **unchanged** script with `taskset -c <core> python3
  <script>.py`. Every 2 s it logs the CPU of every thread of the process and its
  children (`raw/<run>/psr_<run>.txt`): 2,178 thread samples over 16 runs, 0 off the
  pinned core. Each script's own environment log also shows `affinity [0]` or
  `[1]`. (e7_cpu.py's env file still prints its hard-coded line "cpu affinity:
  not pinned"; that line is text from the original script, not a measurement.)
- Order (ABBA per item): round 1 E5 c0, E5 c1, X1a c0, X1a c1, X1b c0, X1b c1,
  E7 c0, E7 c1; round 2 the same items with c1 first. 30 s idle between runs.
- Scripts and protocol of each run: as the item's run of record (1 warm-up + 7
  timed repeats per M and mode, modes interleaved; M = 1, 100, 1000 with 10,
  100, 1000 images per repeat). `sw/e5_timing.py`, `sw/x1a_lean.py` (E3b
  overlay), `sw/x1b_kacc.py` (X1b overlay), `sw/e7_cpu.py` (existing `e7_mlp`
  binary, md5 = record; not rebuilt).
- **Runner not in the prediction commit** (R-2026-12-22-40): the prediction
  (19ae4b1) was committed at 13:11:57 UTC, the session started 13:13:04 UTC
  (board clock), and `sw/x5_run.sh` and `sw/x5_manifest.txt` were first
  committed afterwards, in 2d5cd00. So git cannot show that the runner was
  written after the prediction. The prediction fully specifies the design the
  runner follows. Future items commit the runner and manifest before the session.
- **No data-path code changed** (no RTL, testbench, golden model, driver or
  board script). New: `sw/x5_run.sh`, `sw/x5_manifest.txt`, `python/x5_analyze.py`.
  So `make -C tb test` and `./scripts/run_phase1.sh` were **not** re-run, as the
  prediction (section 4) says.
- Analysis: `python python/x5_analyze.py` (WSL `.venv`; console in
  `raw/x5_analyze.txt`). It first recomputes 18 record values from the committed
  reps files (self-test PASS), then takes the same median for every run.

## The table: old unpinned value vs pinned per core (ms per image)

Median of the 7 timed repeats per run; two runs per core (round 1, round 2).
Range = [min, max] of the four. Ratio = mean core 1 / mean core 0. Full table
with every column: `x5_range.csv`; every run and metric: `x5_runs.csv`.

| Item (claim) | Metric | M | Old (unpinned) | Core 0 | Core 1 | Core 1 / core 0 | Old inside? |
| --- | --- | --- | --- | --- | --- | --- | --- |
| E5 (C33) | E3d driver, plain | 1 | 1,334.0 | 1,324.0 / 1,338.5 | 1,402.5 / 1,392.9 | 1.050 | yes |
| | | 100 | 15.617 | 15.124 / 15.301 | 16.000 / 15.960 | 1.050 | yes |
| | | 1000 | 3.0476 | 2.9404 / 2.9556 | 3.0864 / 3.0544 | 1.042 | yes |
| E5 (C34) | instrumented | 1 | 1,420.0 | 1,416.2 / 1,423.3 | 1,491.7 / 1,483.8 | 1.048 | yes |
| | | 100 | 16.423 | 16.092 / 16.301 | 16.987 / 16.993 | 1.049 | yes |
| | | 1000 | 3.1794 | 3.0585 / 3.1037 | 3.2081 / 3.1986 | 1.040 | yes |
| E5 (C35) | array, counters | 1 / 100 / 1000 | 0.216 / 0.03384 / 0.03218 | same | same | 1.000 | yes (identical) |
| X1a (C55) | lean driver | 1 | 11.449 | 11.592 / 11.472 | 11.728 / 11.819 | 1.021 | no, 0.20 % below |
| | | 100 | 0.5626 | 0.5651 / 0.5620 | 0.5787 / 0.5801 | 1.028 | yes |
| | | 1000 | 0.4896 | 0.4912 / 0.4926 | 0.5122 / 0.5135 | 1.043 | no, 0.32 % below |
| X1a | lean, all 10,000 images | 1000 | 0.5078 | 0.4963 / 0.4980 | 0.5154 / 0.5112 | 1.033 | yes |
| X1a (C54) | E3d driver, X1a session | 1 | 1,301.7 | 1,316.4 / 1,332.0 | 1,395.6 / 1,413.2 | 1.061 | no, 1.12 % below |
| | | 100 | 14.789 | 15.067 / 15.280 | 15.928 / 16.010 | 1.052 | no, 1.84 % below |
| | | 1000 | 2.8897 | 2.9407 / 2.9417 | 3.0680 / 3.0870 | 1.046 | no, 1.73 % below |
| X1b (C64) | k-acc. driver | 1 | 3.9758 | 3.9735 / 3.9719 | 4.1555 / 4.1418 | 1.044 | yes |
| | | 100 | 0.3171 | 0.3173 / 0.3170 | 0.3289 / 0.3292 | 1.037 | yes |
| | | 1000 | 0.3097 | 0.3107 / 0.3097 | 0.3232 / 0.3228 | 1.041 | yes |
| X1b (C64) | lean, X1b session (KT = 1) | 1 | 11.481 | 11.429 / 11.505 | 11.617 / 11.575 | 1.011 | yes |
| | | 100 | 0.5637 | 0.5649 / 0.5636 | 0.5789 / 0.5782 | 1.025 | yes |
| | | 1000 | 0.4908 | 0.4904 / 0.4937 | 0.5134 / 0.5166 | 1.047 | yes |
| X1b (C69) | array, counters | 1 / 100 / 1000 | 0.1923 / 0.01014 / 0.00848 | same | same | 1.000 | yes (identical) |
| E7 (C88) | C scalar | 1 | 0.3482 | 0.3424 / 0.3425 | 0.3453 / 0.3466 | 1.010 | no, 0.49 % above |
| | | 100 | 0.3476 | 0.3456 / 0.3373 | 0.3497 / 0.3493 | 1.024 | yes |
| | | 1000 | 0.3451 | 0.3403 / 0.3368 | 0.3406 / 0.3404 | 1.006 | no, 1.34 % above |
| E7 (C88) | C autovec | 1 | 0.3840 | 0.3678 / 0.3637 | 0.3832 / 0.3796 | 1.043 | no, 0.20 % above |
| | | 100 | 0.3815 | 0.3676 / 0.3566 | 0.3780 / 0.3753 | 1.040 | no, 0.93 % above |
| | | 1000 | 0.3807 | 0.3573 / 0.3562 | 0.3690 / 0.3690 | 1.034 | no, 3.15 % above |
| E7 (C81) | C NEON 1 core, e7_cpu.py | 1 | 0.1134 | 0.1013 / 0.1011 | 0.1152 / 0.1161 | 1.144 | yes |
| | | 100 | 0.0886 | 0.0820 / 0.0816 | 0.0918 / 0.0895 | 1.108 | yes |
| | | 1000 | 0.0883 | 0.0814 / 0.0815 | 0.0890 / 0.0890 | 1.092 | yes |
| E7 (C92) | NumPy float32 | 1 | 0.5484 | 0.6192 / 0.6143 | 0.6662 / 0.6745 | 1.087 | no, 10.7 % below |
| | | 100 | 0.1572 | 0.1557 / 0.1561 | 0.1609 / 0.1611 | 1.033 | yes |
| | | 1000 | 0.1599 | 0.1603 / 0.1607 | 0.1614 / 0.1613 | 1.005 | no, 0.29 % below |

Reused from X4v, not re-run (pinned per core in X4v, `results/x4v/x4v_two_state.csv`,
rows P0-idle / P1-idle; medians over 133 / 140 visits):

| Item (claim) | Metric | M | Old | Core 0 | Core 1 | Old inside? |
| --- | --- | --- | --- | --- | --- | --- |
| X4 (C106) | C host rep8 | 100 | 0.0497 | 0.04699 | 0.04983 | yes |
| | | 1000 | 0.0496 | 0.04660 | 0.04967 | yes |
| E7 (C81) | C NEON 1 core, X4v harness | 100 | 0.0886 | 0.08031 | 0.08706 | no, 1.8 % above |
| | | 1000 | 0.0883 | 0.07948 | 0.08612 | no, 2.5 % above |
| E7 (C83) | C NEON 2 cores (U-idle; uses both cores, so no per-core value) | 100 / 1000 | 0.0448 / 0.0416 | 0.04417 / 0.04084 (FAST visits) | 0.04425 / 0.04058 (SLOW visits) | no (old 1.2-1.9 % above) |

## What it says

1. **Core 1 is slower on every CPU-timed number, by 0.5-14 %**: E5 +4.0 to
   +5.1 %, X1a +2.1 to +6.1 %, X1b +1.1 to +4.7 %, E7 scalar +0.6 to +2.4 %,
   autovec +3.4 to +4.3 %, NEON +9.2 to +14.4 %, NumPy +0.5 to +8.7 %
   (median of all 31 ratios 1.042). The fabric's counter times are identical on
   both cores to the last cycle (X2: 9 / 9), as they must be: the array runs on
   the PL clock.
2. **19 of the 31 CPU-timed old values lie inside their per-core range; 29 of
   31 are inside or within 2 % of it** (`x5_checks.txt`, X4 lines). The two
   exceptions: NumPy M = 1 (old 0.548, now 0.614-0.675; the E7 README already
   calls this number session dependent, 0.55-0.66) and E7 autovec M = 1000 (old
   0.3807, 3.15 % above core 1's 0.3690).
   The X1a session's E3d-driver numbers (C54) are 1.1-1.8 % **below** even core 0
   today, so placement does not explain all of the between-session spread; about
   1-3 % remains on top of it, in both directions.
   The 18 fabric cycle-count rows are a separate statement: they are identical on
   both cores by construction (9 of them are "minus waits" duplicates), so they
   cannot fall outside and are not evidence for the CPU ranges (18 / 18 inside;
   X2: 9 / 9 identical).
   Secondary, all 49 rows together: 37 / 49 inside. Do not quote this count
   alone; it is padded by the fabric rows (Reviewer R-2026-12-22-34).
   **X5 is one boot** (the same boot as X4v, 6.5 h up). It cannot separate a
   session effect from a boot effect, so each range is "measured in one later
   session", not "the true value lies here".
3. **The paper can print each older number with its measured per-core range**,
   for example "E5 end to end 3.05 ms per image at M = 1,000 (2.94 on core 0 to
   3.09 on core 1, same boot)". The ranges are from one boot.

## E7 NEON: which range

The same NEON code timed by two harnesses gives different per-core values.
Quoted per M (mean of the 2 X5 runs vs the X4v median, `x5_checks.txt` X5 line;
do not merge M = 100 and M = 1000 into one range):

| M | Core | e7_cpu.py (X5, 2 runs) | X4v | e7_cpu.py above X4v |
| --- | --- | --- | --- | --- |
| 100 | 0 | 0.0820 / 0.0816 | 0.08031 | +1.9 % |
| 100 | 1 | 0.0918 / 0.0895 | 0.08706 | +4.1 % |
| 1000 | 0 | 0.0814 / 0.0815 | 0.07948 | +2.5 % |
| 1000 | 1 | 0.0890 / 0.0890 | 0.08612 | +3.3 % |

So the offset is systematic, on **both** cores (+1.9 to +4.1 %), not a core-1
effect. e7_cpu.py is the E7 record's own harness (the C program's own timing
loop); X4v calls e7_neon through ctypes inside an ABBA visit. The old record
(0.0886 at M = 100, 0.0883 at M = 1000) is inside the e7_cpu.py range at each M
and above X4v's core-1 value (by 1.8 % and 2.5 %).

For the E7 record (C81) the like-for-like range is this X5 row (same binary,
harness, image schedule and protocol). The X4v values remain the right ones for
ratios measured in the same visit (C122, C123, C126). No ratio or range is
formed across the two harnesses.

Why the harnesses differ: **untested.** The Reviewer's hypothesis (from reading
the code, `review/X5_CHECK_2026-12-22.md` section 3) is cache state: e7_cpu.py
times fresh images on every repeat, while X4v times the same first n images on
every call right after X4 ran on them, so at M = 100 (about 0.31 MB of input)
the input can stay in the 512 KB L2. No run has tested this; it is not a finding.

## Predictions vs results

| Predicted | Result |
| --- | --- |
| E5 +4 % (+1 .. +8) | +4.0 to +5.1 %: held |
| X1a lean M = 1 +4 %, M >= 100 +6 % (+3 .. +10) | +2.1 % (M = 1, in band); +2.8 % (M = 100, **below band**), +4.3 % (M = 1000) |
| X1b M = 1 +4 %, M >= 100 +6 % (+3 .. +11) | +4.4 %; +3.7 %, +4.1 % (in band, low) |
| E7 scalar / autovec +6 % (+2 .. +12) | scalar +0.6 to +2.4 % (**mostly below band**); autovec +3.4 to +4.3 % |
| E7 NEON M = 1 +10 % (+5 .. +15) | +14.4 %: held (in this band; X1's [1.00, 1.12] failed) |
| NumPy +5 % (+2 .. +12) | +8.7 % (M = 1), +3.3 %, +0.5 % (M = 1000, **below band**) |
| Fabric identical on both cores | identical: held |
| Within-core runs <= 3 % | 48 / 49 (one at 3.04 %) |
| Old X1a/X1b/E7 values inside or within 2 % | all but E7 autovec M = 1000 (+3.15 %) |
| At least one E5 value outside by > 2 % | **wrong**: all 6 inside |
| e7_cpu.py NEON = X4v within 3 % | **wrong** on core 1 (+3.3, +4.1 %) |
| Old values sit at or just above the core-1 end | mixed: E5, X1b sit between the cores; the X1a session's E3d numbers are below core 0 |

Overall: the direction (core 1 slower, fabric equal) held everywhere. The size
of the effect was smaller than X4v's for the Python-driven code (+2 to +6 %)
and for plain scalar C (+0.6 to +2.4 %), and largest for NEON C (+9 to +14 %),
which matches X4v's finding that the gap sits in the memory-streaming CPU work.

## How to see it yourself

- **Jupyter on the board:** http://pynq:9090, New -> Terminal, `cd
  ~/jupyter_notebooks/x5`, `cat x5_session_log.txt` (one block per run: md5
  gate, affinity mask, psr samples, RESULT). Then compare one pair, e.g.
  `grep "M=1000 *plain" e5_r1_c0/e5_r1_c0.txt e5_r1_c1/e5_r1_c1.txt | head`:
  the core-1 lines are about 4 % slower.
- **Watch the pinning live** (not part of the record): in one terminal run
  `taskset -c 1 python3 -c "while True: pass"`, in a second `top`, press `1`:
  only Cpu1 goes to 100 %.
- **In a spreadsheet:** open `x5_range.csv`; sort by `ratio_core1_over_core0`;
  filter `old_inside` = `no` to see the twelve old values outside their range.

## Files

| | |
| --- | --- |
| Prediction | `prediction_2026-12-22.txt` (19ae4b1) |
| Code | `sw/x5_run.sh`, `sw/x5_manifest.txt` (board); `python/x5_analyze.py` (PC); the board scripts themselves are unchanged (`sw/e5_timing.py`, `sw/x1a_lean.py`, `sw/x1b_kacc.py`, `sw/e7_cpu.py`) |
| Tables | `x5_range.csv` (per metric: old, 4 runs, ratio, range, inside), `x5_runs.csv` (per run and metric), `x5_checks.txt` (gates and expectations) |
| Raw | `raw/x5_session_log.txt`; per run `raw/<item>_r<round>_c<core>/`: the script's full log `<run>.txt` (ends `EXIT n`), `psr_<run>.txt` (thread placement samples: time, pid, ppid, cpu, command), and the script's own outputs (`*_reps.csv`, `*_summary.csv`, `*_env.txt`, 10k CSVs, job CSVs, `e7_c_stdout.txt`); `raw/x5_analyze.txt` (analysis console) |
| Tools | board: PYNQ 3.1.1, kernel 6.6.10-xilinx-v2024.1, Python 3.10.4, NumPy 1.21.5, A9 650 MHz, FCLK0 100 MHz; PC: WSL2 Ubuntu `.venv` (analysis) |
| Date | 2026-12-22 (board clock UTC) |
| Commit | the commit that adds this README |
| Regression | not run: no data-path code changed (see "What was run") |
| Reproduce | `bash scripts/reproduce_all.sh` re-runs `python/x5_analyze.py` (step A) |
