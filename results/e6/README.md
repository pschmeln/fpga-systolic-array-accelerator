# E6: board power and energy per image

**Status: in progress. No meter reading has been read out or analysed. There is no power
or energy number in this folder yet.** What exists: the prediction with the fixed decision
rule, the programs, a dry run without a meter that checks correctness only, and the board
side of the pilot (its film of the meter is not evaluated).

| Step | State |
| --- | --- |
| Prediction, method, decision rule: `prediction_2026-12-23.txt` | committed alone, 48a38ba |
| Pilot, session and analysis programs | committed before any reading, 608e870, d14060e, and the job check of this commit |
| Dry run on the board (no meter) | done 2026-12-23, `dry_run/` |
| Analysis addendum: `analysis_addendum_2026-12-23.txt` | committed before any reading and before its code |
| Addendum 2: `analysis_addendum_2026-12-24.txt` (A6-A14) | committed after filming, before any power value was read and before its code |
| Check of the board before the pilot | done 2026-12-23, `pilot_check/`, all four points pass |
| Pilot (idle and synthetic loads, filmed meter) | run 2026-12-24; board side checked, `pilot/`; film copied (name, size, SHA-256 in addendum 2) but not looked at; photos and some of the operator's answers still missing |
| Method addendum (settling, windows, frame filter, reader programs) | after the pilot |
| Main session | not done |
| Resistor test of the meter | will not be done (A14): X10 "not tested", absolute W and uJ stay "uncalibrated" |

## Dry run (correctness only, NOT a measurement)

`sudo bash run_e6.sh dry` in the board folder: the whole session (4 rounds, 34
slots, a full correctness pass before it and after every round) with the active
window cut to 12 s and idle to 2 s, nobody at the board and no meter. The
slow-clock step is not part of a dry run and has not been run on the board.
The times in `slots.csv` come from these short windows, some with a single pass
in them. They are not results and are quoted nowhere.

Two runs, both `RESULT: PASS`, `EXIT 0`. `dry_run/` holds the second one
(16:58-17:11 UTC, programs of commit d14060e). The first (commit 608e870) stayed on the board.

| Check | Result (second run) |
| --- | --- |
| C1: full pass of every path, 9 paths x 5 times, all 6 tensors against the golden model | 45 / 45 bit-exact on 10,000 / 10,000, 9,801 correct (`checks.csv`) |
| C2: every timed pass, checksum over all scores | 459 / 459 correct; SHA of the last pass right in all 30 network slots |
| Cost of poison + checksum (limit 0.5 % of the time) | at most 0.41 % (X1000 on core 1), 0.40 % X1000 and T1000, 0.05-0.22 % the others |
| C3: overlay, INFO register, FCLK0 100 MHz | same in all 5 checks |
| C4: placement | pinned core 100 % busy in every one-core slot; T1000 both cores >= 97 % |
| Slots | 34, none void |

**Finding: the board's own timed jobs can fall into a slot.** In the first run the
image's `apt-daily` job kept the second core about 80 % busy through three slots in a row, 21-L1000, 22-N1 and
23-SHAM (16:45:17-16:46:01 UTC in the system journal; the note in `apt_daily_journal.txt` names
only the first two). All results stayed correct, but such a
slot would show a false power reading. Rule C4 does not void it, because the pinned
core was still 100 % busy; only expectation X7 would show it. Since then the
pilot waits until no such job is due and logs how busy both cores were in
every segment, and the session logs the jobs that are due. Decided since, before any
reading: a should-be-idle core over 3 % busy voids the slot (addendum A5). Applied to the
dry runs, for illustration, it would void 1 of the 34 slots of the second run, and 5 of
the first by their active windows. The rule is in the analysis; the session program gets it
after the pilot. (Other short bursts of about 17 % coincide with logins to look at the log; the
session itself has none.)

How the pass check is known to work: at every start the program shows that the
checksum accepts the golden scores and rejects poison, one wrong score, a stale
batch and two swapped images (`checksum control` in the log). In the per-pass
check the score array is poisoned completely; in the DMA buffer only the last
job's output block of each layer is.

Tests without the board:

- `python python/e6_analyze.py selftest`: 87 of 87. Made-up sessions that must
  come out as WINS, LOSES, UNRESOLVED and no verdict, void and spare slots,
  misread frames, pilots that must lead to "stop and redesign", and cases for the
  points A1-A9, A11 and A13 of the two addenda.
- `python python/e6_analyze.py simulate` -> `pilot_rule_simulation.txt`: see the next section.
- `.venv/bin/python sw/e6/e6_session_test.py` (WSL): 7 of 7. The paths a clean
  run never reaches: V key, spare slot, a wrong checksum that must stop the
  session, and the slow-clock step (stand-in clock register: the fabric is not
  touched while the clock is slow, and the clock comes back after an interrupt).

## What the pilot rules can and cannot find (made-up data, not a measurement)

300 made-up pilots per row, 5 mW reading noise, rules with A1-A9 and A11 (`pilot_rule_simulation.txt`).
This table replaces an earlier one. The first simulator started every segment from a settled level,
so a slow tail looked easier to find than it is; its "80.7 % stopped" is withdrawn.

| Meter, 5 mW of slow drift | Pilot goes on |
| --- | --- |
| good | 99.0 % |
| 10 % of each step late, 20 / 60 / 120 / 300 s | 80.0 / 55.0 / 81.0 / 98.0 % |
| 30 % late, 20 / 60 / 120 / 300 s | 10.7 / 0.0 / 9.7 / 80.7 % |
| 60 s, steps up only, 10 % / 30 % late | 93.3 / 23.7 % |

- **A pass does not show that the meter has no slow tail.** It is reported as "no lag found that this
  test can see". Absolute dP and E_net may be too small by about the share that comes late.
  A replay of the session with such a tail (A10) must be in the program before the main session.
- A good meter with 10 mW of drift goes on in 88.3 %.
- The time check (A8) cannot tell a wrong clock from a slow meter. A meter with a plain lag of
  4 s fails it in 39.3 % of the pilots, one with 6 s in 97.3 %. That stops the pilot, it hides nothing.
- A time error of up to about 2 s can pass the time check. In the self-test, 20 pilots with readings
  stamped 2 s early all pass it, and P3 then stops all 20. All delays are printed, so a common shift can be seen.

## Check of the board before the pilot (2026-12-23, over the network)

No board file was changed: the board already held the files of commit 815efd5.

| Point | Result | File in `pilot_check/` |
| --- | --- | --- |
| (a) Manifest on the board = `sw/e6/e6_manifest.txt`, every listed file matches | same md5, 22 of 22 files | `a_d_manifest_and_files.txt` |
| (b) `run_pilot.sh short` with the PC display connected | 15 of 15 segments, `RESULT: PASS`, `EXIT 0`, `busy0`/`busy1` logged; the display got every message | `b_*.txt`, `b_*.csv` |
| (c) `system_jobs(24*60)` against `systemctl list-timers --all` | same three jobs, same times within 1 s | `c_timers.txt` |
| (d) `out_pilot` absent; `../e7` program and data present | yes | `a_d_manifest_and_files.txt` |

`short` skips the job check and the wait for the display. Those two steps are in
`prompt_path_launchtest.txt` (same day, 22 files, real mode, ended on purpose after the start:
`EXIT 143`). `boot_check_test.txt` is a full run of `boot_check.sh` on the same boot
(`EXIT 0`); it is not a check on a new boot.

Not covered by the job check: `ua-timer`, `motd-news`, `logrotate`, `dpkg-db-backup` and
`systemd-tmpfiles-clean`. If one falls into the pilot, the busy columns show it (addendum A3).
Most jobs get a new random start time at every boot, so times read before a restart do not hold after it.

## Pilot, board side (2026-12-24, 18:12-18:32 UTC)

`sudo bash run_pilot.sh`, board files of commit 815efd5 (md5 gate). Only the board's own
records are judged here. Rules P1-P6 need the film and are open.

| Check | Result | File in `pilot/` |
| --- | --- | --- |
| Board files | `md5 gate PASS (22 files)` | `pilot_log.txt` |
| Completion | 15 of 15 segments, `RESULT: PASS`, `EXIT 0`, one start, no broken-off attempt | `pilot_log.txt`, `segments.csv` |
| True duty | S-1 0.99969, S-4 0.99991, S-6 0.99992, S-7 0.99991; T-2 0.99928 (core 0) and 0.99950 (core 1); D47-3 0.49896; D80-5 0.49939 | `pilot_log.txt` |
| Disturbance (addendum A3, limit 3 %) | no segment flagged; a core that should be idle was at most 0.32 % busy (core 1 in S-1, in which the hourly cron job ran) | `segments.csv`, `board_state.txt` |
| Timed jobs, logins | none due within 24 min at the start; no network login during the run | `pilot_log.txt`, `board_state.txt` |
| PC display log | all 15 segments and `END` present, same text and board time as `events.csv`; no FAIL, no key press logged. The one row with `repeat` 1 is the last message sent again when the display connected | `display.csv` |

**Core check on a second boot.** `boot_check.sh` ran after the pilot (18:35-18:37 UTC), in
another boot than results/x4v: NEON, M=1000, core 0 0.081232 and 0.081293 ms/image, core 1
0.088870 and 0.088681 ms/image, `EXIT 0`, 9,801 correct in every check
(`boot_check_up55034s.txt`). Core 1 is 9.2 % slower (mean of the two medians); the test run
of 2026-12-23, in the boot of x4v, gives 8.8 %. So the slower second core is not a
matter of one boot; this is one board and two boots. The script's own kernel section is
empty (the ring buffer had lost the first lines); the lines are in
`boot_kernel_lines.txt`, from the journal.

`operator_notes.txt` holds what the operator reported and what is still unconfirmed.

## How to see it

- **PC screen:** `python sw\e6\e6_display.py --demo` shows the display that is filmed
  next to the meter, including the red alarm (Q closes it).
- **Jupyter on the board:** http://pynq:9090, New -> Terminal, `cd
  ~/jupyter_notebooks/e6`, `less e6_log_dry.txt`: one block per slot with passes, CPU
  load of both cores and the share of the check code.
- **Pilot:** in Jupyter on the board, folder `e6`: `pilot_log.txt` and `out_pilot/segments.csv`.
- **Spreadsheet:** `dry_run/slots.csv`, columns `busy0`, `busy1`: 1.0 and 0.0 for core-0
  runs, the reverse for the two core-1 runs, both near 1.0 for T1000.

## Files

| | |
| --- | --- |
| Board programs | `sw/e6/`: `e6_power.py` (session), `e6_pilot.py`, `e6_status.py`, `e6_glue.c`, `e6_load.c`, `run_*.sh`, `boot_check.sh`, `e6_manifest.txt` (md5 of every file on the board, checked at every start) |
| PC programs | `sw/e6/e6_display.py`, `sw/e6/e6_session_test.py`, `python/e6_analyze.py` |
| Unchanged data path | `libx4.so` of results/x4v (md5 checked, not rebuilt), `sw/x4_chost.py`, `sw/x1b_kacc.py`, `sw/x1a_lean.py`, overlay `overlays/x1b` |
| `pilot/` | board side of the pilot: `pilot_log.txt`, `segments.csv`, `events.csv`, `env.txt` (unchanged copies from the board), `display.csv` (log of the PC display), `boot_check_up55034s.txt` (unchanged copy), `boot_kernel_lines.txt`, `board_state.txt`, `operator_notes.txt` |
| `dry_run/` | `slots_first_run.csv` and `apt_daily_journal.txt` (the finding above); second run: `e6_log_dry.txt` (ends with the exit status), `slots.csv`, `idles.csv`, `passes.csv`, `checks.csv`, `events.csv`, `env.txt`; `pilot_log_short.txt` (3 s segments, a test of the pilot program) |
