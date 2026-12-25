# E6: board power and energy per image

**Status: dropped on 2026-12-25, no energy result; records kept.** Both pilots failed the time check that was fixed
beforehand, and the author decided not to try a third method. **The main session was never run**, and nothing more will be
measured. The project claims no energy or power result for the array or the CPU. Everything below is the
record as it stood; steps written there as still to come will not be done.

**Where it stopped: at the pilot. Both pilots failed their time check (pilot 1: rule A8; pilot 2: A18, 1 of 10
load changes, 2.05 s against a limit of 2.0 s). The settling time (P3) and the known-answer test (P6) are not evaluated
for either, and the main session cannot start.** The result of pilot 2 is final (A34), and there is no pilot 3 without a
new design (A15). See "Pilot 2, result of the rules". There is no energy number and
no array or CPU power in this folder: the pilots run only idle and made-up loads.

| Step | State |
| --- | --- |
| Prediction, method, decision rule: `prediction_2026-12-23.txt` | committed alone, 48a38ba |
| Pilot, session and analysis programs | committed before any reading, 608e870, d14060e, and the job check of this commit |
| Dry run on the board (no meter) | done 2026-12-23, `dry_run/`; again with rule A5 2026-12-24, `dry_run_2/` |
| Analysis addendum: `analysis_addendum_2026-12-23.txt` | committed before any reading and before its code |
| Addendum 2: `analysis_addendum_2026-12-24.txt` (A6-A14) | committed after filming, before any power value was read and before its code |
| Addendum 3: `analysis_addendum_3_2026-12-24.txt` (A15-A23, idle test): pilot 2 and main session | committed alone, before its code and before pilot 2; **written after pilot 1 was seen, so not blind** |
| Addendum 4: `analysis_addendum_4_2026-12-24.txt` (A24-A29) | committed alone (bb8a29f), before its code and before pilot 2 is filmed; **written after pilot 1 was seen** |
| Addendum 5: `analysis_addendum_5_2026-12-24.txt` (A30-A32) | committed alone (54d0f89), before pilot 2 is filmed and before the code of A30 (A31, A32 are not code); **written after pilot 1 was seen** |
| Main-session guards in the analysis: tail guard A10 with A27, time check A22, second reading A23, meter error on a switching load A28 | in the code with self-test cases, before any reading of the main session |
| Pilot 2 (new load list, both cores pulsed together) and idle test | run 2026-12-24 local time; **board side passes, `DECISION: NOT disturbed: the film may be read`**; films read into tables; rules run 2026-12-25: **TIME CHECK FAILED**, P3 and P6 not evaluated, final |
| Addendum 6: `analysis_addendum_6_2026-12-24.txt` (A33-A36) | committed alone (3aab7ba), after the film of pilot 2 was read into tables and before any rule was run on them; **not blind to single displayed values of pilot 2** |
| Check of the board before the pilot | done 2026-12-23, `pilot_check/`, all four points pass |
| Pilot (idle and synthetic loads, filmed meter) | run 2026-12-24; board side passes, film read; **time check failed**, P3 and P6 not evaluated |
| Readers of the filmed meter: `python/e6_reader_a.py`, `e6_reader_b.py`, `e6_frames.py` | committed (529e461) before any rule was run on their output |
| Method addendum (settling, windows, frame filter, reader programs) | not written as a separate document; E6 dropped |
| Main session | never run; E6 dropped 2026-12-25 |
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
the first by their active windows. The rule is in the analysis, and since 2026-12-24 in the session program
too (next section). (Other short bursts of about 17 % coincide with logins to look at the log; the
session itself has none.)

How the pass check is known to work: at every start the program shows that the
checksum accepts the golden scores and rejects poison, one wrong score, a stale
batch and two swapped images (`checksum control` in the log). In the per-pass
check the score array is poisoned completely; in the DMA buffer only the last
job's output block of each layer is.

Tests without the board:

- `python python/e6_analyze.py selftest`: 180 of 180 (177 before addendum 6), in the project's `.venv` in WSL and in Windows Python. Made-up sessions that must
  come out as WINS, LOSES, UNRESOLVED and no verdict, void and spare slots,
  misread frames, pilots that must lead to "stop and redesign", and cases for the
  points A1-A11, A13, A15-A30 and A34 (main session) of the six addenda. One case makes the committed result of pilot 1 again:
  text exactly, numbers within 1e-6 (the last digits of `T_u_s` differ between the two NumPy versions).
- `python python/e6_analyze.py simulate` -> `pilot_rule_simulation.txt`: see the next section.
- `.venv/bin/python sw/e6/e6_session_test.py` (WSL): 25 of 25 (7 of 7 before rule A5 was added). The
  paths a clean run never reaches: V key, spare slot, a wrong checksum that must stop the
  session, and the slow-clock step (stand-in clock register: the fabric is not
  touched while the clock is slow, and the clock comes back after an interrupt).

## Second dry run, session program with rule A5 (2026-12-24, correctness only, NOT a measurement)

`sudo bash run_e6.sh dry`, 19:58-20:11 UTC, programs of commit ce725bb, no meter, nobody logged in.
`RESULT: PASS`, `EXIT 0`. Files in `dry_run_2/`. As before, its times are not results.

| Check | Result |
| --- | --- |
| md5 gate | 23 of 23 files (`sw/e6/e6_manifest.txt`; `e6_plan.py` is new) |
| C1 | 45 / 45 bit-exact on 10,000 / 10,000, 9,801 correct |
| C2 | 459 / 459 passes correct |
| Cost of poison + checksum (limit 0.5 %) | at most 0.40 % |
| C4, A5 | 34 slots, none void; a core that should be idle was at most 0.3 % busy in an active window and 0.5 % in an idle window |
| `loads.csv` | 128 rows without a hole |

What is new in the program:

- **A5:** a core that should be idle and was more than 3 % busy in the active window, or in the idle window
  before or after it, voids the slot. The first void slot of a round is repeated in the spare slot.
- **Lengths** come from `e6_params.json`, written by `sw/e6/e6_plan.py` from the method addendum. Values that
  rules P3 and P4 cannot give are refused.
- **`loads.csv`:** what the board did from the first second to the last, for the tail guard (A10).
- The session waits first if a timed job of the board's system is due before it would end, as the pilot did.

**Rule A5 on the real board** (`a5_test_log.txt`): a second dry run in which a busy loop was put on core 1 for 6 s
in slot 02, ended on purpose after round 1 (`EXIT 143`). Slot 02 was void (core 1 55.0 % busy). Slots 01 and 05 were
void too, at 3.3 to 3.9 %: the test script itself looked into the log every half second to one second. The
first void slot was repeated. So even that small a program is seen, and nobody may be logged in during the session.

**Start of the real mode** (`main_start.txt`): with made-up parameters (30 s settling) up to the request for the
display, then ended on purpose. A second start while it ran, and one after the error, were both refused.
Not tested on the board: the slow-clock step, and a whole session with the real lengths.

Planned length from the start of the warm-up, active window 60 s, idle window 40 s (`python sw/e6/e6_plan.py 10`
or `30`; the session test runs the real program on a made-up clock and agrees within 1 %):

| Settling | No spare slot | All four spare slots | Rounds 1 to 4 end at (min) | Video files |
| --- | --- | --- | --- | --- |
| 10 s | 91 min | 99 min | 22, 45, 64, 83 | 5 |
| 30 s | 116 min | 127 min | 28, 58, 82, 107 | 5 |

A new video file starts in the 2 min gap after each round. Loading and the first check (about 2 min) come before.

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
  The main session is therefore replayed with such a tail (A10, in the program since 2026-12-24, with 70 % tails added by A27): a verdict
  that this could change is printed as "not robust to a slow meter tail".
- A good meter with 10 mW of drift goes on in 88.3 %.
- The time check (A8) cannot tell a wrong clock from a slow meter. A meter with a plain lag of
  4 s fails it in 39.3 % of the pilots, one with 6 s in 97.3 %. That stops the pilot, it hides nothing.
- A time error of up to about 2 s can pass the time check. In the self-test, 20 pilots with readings
  stamped 2 s early all pass it, and P3 then stops all 20. All delays are printed, so a common shift can be seen.

**For pilot 2** (`python python/e6_analyze.py simulate2` -> `pilot2_rule_simulation.txt`; 300 made-up pilots per
row, made-up steps of 0.09 and 0.18 W, 3 mW reading noise):

| Meter | Goes on | Stopped by P3 | Stopped: P6 limit over 20 % (A25) | All three pulsed loads "passed" | Lag share at 10 s (A27) |
| --- | --- | --- | --- | --- | --- |
| good, scatter between the T loads 0.5 / 1.0 / 2.0 mW | 100 / 100 / 99.7 % | 0 % | 0 / 0 / 0.3 % | 96.3 / 68.3 / 26.7 % | 0.0 % (sd 0.2) |
| good, 3 / 5 / 8 mW of slow drift | 99.7 / 85.7 / 51.0 % | 0 % | 0 / 13.0 / 42.3 % | 30.0 / 12.7 / 3.3 % | 0.0 % (sd 0.6 / 0.9 / 1.4) |
| clock 3 s wrong, either way | 0 % (time check) | - | - | - | - |
| one pulsed load read 15 mW high | 0 % (missed) | 0 % | 0 % | 0 % | 0.0 % |
| 30 % of each step late, 20 / 60 / 300 s | 100 / 100 / 100 % | 0 % | 0 % | 46.0 / 3.0 / 5.3 % | +9.0 / +8.1 / +2.1 % |
| 50 % late, 60 / 120 / 300 / 600 s | 4.3 / 89.3 / 99.3 / 99.7 % | 95.3 / 0 / 0 / 0 % | 12.0 / 10.7 / 0.7 / 0.3 % | 0 % | +15.8 / +10.5 / +4.8 / +2.5 % |
| 70 % late, 120 / 300 / 600 s | 0.3 / 0 / 0 % | 91.7 / 0 / 0 % | 98.0 / 99.3 / 96.7 % | 0 % | +20.4 / +10.2 / +5.9 % |

- **With steps this small, P3 does not find a slow tail of 30 %, nor one of 50 % that takes 120 s or more, nor one of 70 %
  that takes 300 s or more**: its tolerance is at least 6 mW. The table above used steps of 0.30 and 0.55 W, which the
  prediction assumed. In these made-up pilots a 70 % tail is stopped, but by the cap on the P6 limit: the
  measured T steps, and with them the known answer, shrink to about a third while the limit stays at 7 to 8 mW. No test was
  made to find it, and with larger real steps the cap may let it pass. So the pilot cannot say that the meter settles within some time.
  The main session is replayed with 30 % late (20 to 600 s) and 70 % late (120, 300, 600 s) (A10, A27).
- The cap of A25 also stops a good meter when the board drifts: 13.0 % of the pilots at 5 mW, 42.3 % at 8 mW.
- "Inconclusive" does not stop the work (A1), and a little drift is enough for it.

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
records are judged here; the film is in the next section.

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

`operator_notes.txt` holds what the operator reported.

## Pilot, meter side (2026-12-24): the time check failed

`python python/e6_analyze.py pilot results/e6/pilot` -> `pilot/e6_pilot_rules.txt`:

    DECISION: TIME CHECK FAILED: P3 and P6 are not evaluated (A8); second failure: final

| Rule | Outcome |
| --- | --- |
| P1 | update period T_u 0.401 s; display step q 1 mW (what the rule gives; the 1 mW comes from half-written digits, and addendum 3 sets q = 6 mW from pilot 2 on) |
| P2 | V, A and W are not synchronous (0 % of the clip frames within 0.02 %): W alone is used, V and A only catch gross errors |
| P3 settling time | **not evaluated** |
| P4 windows | 60 s active, 40 s idle |
| P5 | needs the SHAM slots of the main session |
| P6 known answer, scatter | **not evaluated** |
| A7 readable windows | no window under 80 %; 1179 of 1205 readings accepted (inside the segments 1055 of 1081) |
| A8 time check | **FAIL** at load changes 6, 9 and 10; the other 11 are seen 0.53 to 1.10 s after the board's log |

**Why it failed, as far as the readings show.** The three changes are the end of D47 and the start
and end of D80, the loads that switch on and off every 47 and 80 ms. While they run, the display does
not settle: single readings go from 1.824 to 1.870 W (D47) and from 1.806 to 1.894 W (D80), so three readings in a row can lie on the
wrong side of the 25 % line by themselves. A wrong clock does not fit: the good changes just before and
after the three failed ones are seen at the normal delay, and the 20 clock readings, spread over the whole
film, lie on one straight line within 79 ms and were read again by a second program with the same result.
(Corrected 2026-12-24: this paragraph used to say that a wrong clock would move all 14 changes. That is too
strong; a slip of the clock in one place would not.) The rule was
written for a display that is steady under a steady load. It is kept as written: the result is a
failed time check, and what follows is decided in a dated addendum, not here.
The swing itself means that one displayed value does not average over many of these on/off periods
(prediction, weak point W2). Whether the mean of many readings is still right is what P6 tests, and P6
was not evaluated.

**Seen in the displayed values, outside the rules:** idle is about 1.80 to 1.82 W. The prediction
expected 3.0 to 3.5 W, and results/b1 read 3.19 to 3.21 W with another overlay and the micro-USB cable
plugged in. The cause is not known. One busy core shows about 1.89 W, a much smaller step than the
0.2 to 0.5 W assumed for a CPU run. These are displayed values, not evaluated dPs.

How the film was read:

- One frame per second (A13) and every frame of the clip (80 to 140 s of the film, inside the first
  idle): 2982 frames with the 40 template frames. Time stamps are those of the video file.
- Reader A: digit templates (NumPy) cut from 40 pilot frames; leave-one-out on them: 0 wrong, 0 without a
  value. Reader B: RapidOCR 3.10.1 with its built-in PP-OCRv6 model, ONNX Runtime 1.32.0. No shared code.
- W, one frame per second: the readers agree in 1183 of 1205; in the clip in 1761 of 1798.
- 69 frames in which the readers differed on V, A or W were read by eye **by the agent that wrote the
  readers, not by the operator**, from crops in random order without slot name or clock. In 59 of them
  the watts are two numbers on top of each other (the display changed during the exposure) and count as not readable.
- 100 random frames read by eye the same way: 97 had readable watts, 0 errors in V, A and W. The other 3 are such
  double pictures; in 2 of them both readers gave the same value and it is in the table.
- Not blind: whoever read the frames has seen idle, one-core, two-core and pulsed values. Any new rule
  for this pilot is therefore written after the data were seen and must say so.
- 14 photos of the meter's pages exist. None was opened: they carry no time, so it cannot be shown that they
  were taken before `boot_check.sh`, after which the MAX page must stay unread.

## Board programs of pilot 2 and the idle test, checked without the meter (2026-12-24, NOT a measurement)

Programs of commits 053ed06 and 01d608b (the second one brings rule A24), files in `pilot2_check/`. No meter was read, and
the display was a test program that uses the connection code of `e6_display.py`, not its window. The finished pilot 1 stays on the board as `out_pilot1`.

- **`run_pilot.sh`:** the 17 loads of A17. In a pulsed load both cores start each busy half from one shared start time
  (`e6_load duty2`). `segments.csv` has the duty of each core and the largest skew, `pilot_log.txt` also the mean skew.
- **`run_idle.sh`:** the idle test, its own program, log and display log. It loads the overlays itself between the parts
  (x1b, base, x1b) and asks for the micro-USB cable on the display; the operator presses P. At the end, and after any
  error, the x1b overlay is loaded again and its INFO register and clock are checked.
- Both wait for the board's own timed jobs (26 and 20 minutes ahead) and give up if no display connects within 5 minutes.
  They watch five units only (`apt-daily`, `apt-daily-upgrade`, `man-db`, `e2scrub_all`, `fstrim`). **Not watched: `logrotate` and
  `dpkg-db-backup`, both due 00:00 UTC (19:00 local), and `ua-timer`** (`pilot2_check/timers.txt`). A film must be timed around
  them by hand; how long they run was not recorded.

| Check on the board | Result | File |
| --- | --- | --- |
| md5 gate | 25 of 25 files | every log |
| Pilot, full length, display connected | 17 of 17 segments, `EXIT 0`; 20.5 min from the display's connection to `END` | `rehearsal_*` |
| True duty, core 0 / core 1 | S 0.9999 / 0; T 0.9988 to 0.9998; DD47 0.49892 / 0.49898; DD80 0.49938 / 0.49938; DD41 0.49878 / 0.49880 | `rehearsal_segments.csv` |
| Skew between the cores, mean (limit 4 ms, A26) / largest | DD47 0.0017 / 0.319 ms; DD80 0.0021 / 0.013 ms; DD41 0.0015 / 0.096 ms; 1915, 1125 and 2196 periods | `rehearsal_pilot_log.txt` |
| Short pilot (3 s segments) with the final program | 17 of 17, `EXIT 0`, none disturbed; mean skew at most 0.095 ms, one late wake-up of 4.6 ms | `short_*` |
| No display | gives up after 5 min, `EXIT 1`; the next start keeps that attempt under another name | `no_display_pilot_log.txt` |
| Idle test, full length | parts of 120, 120, 120 and 60 s, no core over 0.11 % busy; overlays x1b, base, x1b, and x1b again at the end; `EXIT 0`. The key P came from a test program, **no cable was plugged in** | `idle_*` |
| Correctness after the overlay changes: a third dry run of the session program | C1 45 / 45 bit-exact on 10,000 / 10,000, 9,801 correct; C2 459 / 459 passes correct; 34 slots, none void; `EXIT 0` | `dry_*` |

**The rehearsal was disturbed, by a login.** In segment 14 the author logged in to look at the log: core 1 was 5.3 %
busy, the program said so, and `e6_analyze.py board` on the real files answers "REPEAT". So one short login is enough to
spoil a pilot; nobody may be logged in while it is filmed. The program of the rehearsal still had the older rule (idle cores only);
this segment is flagged by both.

PC test: `.venv/bin/python sw/e6/e6_pilot2_test.py` (WSL), 28 of 28.

## Pilot 2 and idle test, board side (2026-12-25, 01:56-03:17 UTC)

Only the board's records and the PC's display log are judged here. This was written before a film was opened.

| Check | Pilot 2 | File in `pilot2/` |
| --- | --- | --- |
| Board files | `md5 gate PASS (25 files)` | `pilot_log.txt` |
| Completion | 17 of 17 segments, `RESULT: PASS`, `EXIT 0` | `pilot_log.txt`, `segments.csv` |
| True duty, core 0 / core 1 | S 0.99991 and 0.99992 / 0; T 0.99970 / 0.99979, 0.99973 / 0.99980, 0.99790 / 0.99784; DD47 0.49885 / 0.49894; DD80 0.49919 / 0.49925; DD41 0.49873 / 0.49886 | `segments.csv` |
| Skew between the cores, mean (limit 4 ms, A26) / largest | DD47 0.0033 / 1.8271 ms; DD80 0.0039 / 1.2979 ms; DD41 0.0019 / 1.1766 ms; 1915, 1125 and 2196 periods | `pilot_log.txt` |
| Disturbed segments (A24, limit 3 %) | none; largest busy minus duty 0.7 % (DD41, core 0) | `segments.csv` |
| Jobs and logins in the 17 segments | no journal entry; the hourly cron job came after `END` | `board_state.txt` |
| PC display log | all segments and `END`, same text and board time as `events.csv` | `display.csv` |
| Decision before the film (A29, A30) | `DECISION: NOT disturbed: the film may be read` | `board_decision.txt` |

**Idle test:** the second attempt counts: 4 of 4 parts, `EXIT 0`, no core over 0.12 % busy (`idle_test/`). The PC's device list shows
the micro-USB cable in at 03:15:08 and out at 03:16:36 UTC, so for the whole part `usb`. The first attempt broke off because
the cable was not plugged in and P was not pressed within 5 minutes (`EXIT 1`); it is kept in `idle_test/attempt1_broken_off/` and is
not used. The X1b overlay is loaded again on the board (`idle_test/board_state.txt`).

## Pilot 2, result of the rules (2026-12-25): TIME CHECK FAILED, final

The rules were run once on the full folder and once on a copy without the clock reading at 1350 s (A34). Nothing was changed or
run again. Both outputs are here:

| | All 23 clock readings | Without the reading at 1350 s |
| --- | --- | --- |
| Output | `pilot2/e6_pilot_rules.txt` | `pilot2/e6_pilot_rules_without_1350.txt` |
| Time check (A18): delay of each judged load change, allowed -0.2 to +2.0 s | 0.60 to 1.24 s, and **2.05 s at change 6** | 0.67 to 1.21 s, and **2.05 s at change 6** |
| `DECISION` | TIME CHECK FAILED | TIME CHECK FAILED |
| P3 (settling time), P6 (known answer), U, line for `rules.json` | not evaluated, none | not evaluated, none |
| q, windows (active / idle), sync | 0.006 W, 60 / 40 s, False | the same |
| Clock fit, video to PC, largest residual | 421 ms | 87 ms |

- **The two runs agree, so neither is the stricter one.** The failure does not depend on the stalled clock reading.
- The `DECISION` line says "check the clock readings once, then run again". That was not done: A34 had already used up that one
  check, so a failed time check in either run is final. By A31 it is not turned into a repeat.
- **What the table shows at change 6** (one core busy to idle, `readings.csv`; looked at after the failure, changes nothing): one reading per second. 1.894 W at
  510.03 s, about where the board logs the change; not readable at 511.03 s (reader A no value, reader B 1.807, by eye x); 1.802 W at 512.03 s and low from there on.
  So the accepted readings place the step only somewhere in these 2 s, and the rule counts the first accepted low one, 2.05 s. With
  one reading per second, one unreadable picture right after a change is enough to break the limit. The failure is therefore no
  evidence that the clock is wrong, and no evidence that it is right. The rule is kept as written.
- The windows and q printed above are not released for use: they come from a pilot that failed.

## Pilot 2 and idle test, films read (written before the rules were run)

Tables only. P3, P6 and the power steps of pilot 2 have not been computed. The operator's statements are in (nobody touched
anything, the filming device did not move, the meter's page did not change; the film was trimmed at its end):
`pilot2/operator_notes.txt`, `idle_test/operator_notes.txt`. His 20 check readings are in (A36, below).

| | Pilot 2 | Idle test |
| --- | --- | --- |
| Film, SHA-256, clock | `pilot2/reader/film.txt` | `idle_test/reader/film.txt` |
| Readings used; W readable | 2484; 2403 | 584; 517 (the rest: cable being handled) |
| Both readers give the same W | 2182 | 513 |
| Lowest readable share of a segment / part | 91.7 % (first T) | 97.5 % |
| 100 random check frames, by eye | 0 errors, W readable in 90 | 0 errors, W readable in 85 |
| Filmed clock on a straight line | within 421 ms; within 87 ms without one reading | within 59 ms |

- **All by-eye readings here were typed by the AI agent that ran the programs, not by a person.** The operator read
  20 of the 100 check frames of pilot 2 himself; he had been told the rough level before.
- **The operator's 20 (A36):** 19 equal to the table, 0 different numbers. Picture 12: he read 1.866, the table has "not readable" (two numbers
  on top of each other); at a second, enlarged look, blind to reason and table, he answered "x". That is 0 errors if his x is taken as
  "not readable", 1 if it is taken as "cannot decide". With 0 errors in the 100 check frames the total is at most 1 either way, so the
  rules may run (limit: more than 1). Details: `pilot2/reader/film.txt`, answers: `pilot2/reader/operator_20_answers.txt`.
- **Reader A was changed after the film of pilot 2 was opened: a post-hoc change** (commit 699995a, accepted in addendum 6, A33). A white reflection behind the first digit
  of W left it without a value in 3031 of 4222 frames. It now takes a smooth background out of cell and template; its limits are the same.
  Four conditions were set before its effect on pilot 2 was looked at. Met: no wrong value on the template frames; the film of pilot 1
  gives 2878 values equal to the committed table and 0 different; 0 errors in the check frames, typed before the change. Missed by one
  frame: of 2785 W values the old version gave, 1 differs, in a frame that shows two values on top of each other (it counts as not readable).
  Under load the old version gave a value in at most 0.8 % of the frames, in idle in 69.7 %. The four
  conditions are recorded only in the commit message, written after the change. The title of 699995a is too strong: raw reader
  files of pilot 2 existed; `readings.csv` did not.
- **The film of pilot 2 was trimmed at the end by the operator, original not kept** (his statement, 23:38 local; A35). Its
  container is 27 min younger than its last frame. It has no gap in the judged part, and it runs on for 171 s after `END`.
- **One clock reading comes from a display that stood still**, 119 s after `END`. It is kept as typed. It moves the time axis by at most
  0.08 s over the segments; the time check (A18) allows -0.2 to +2.0 s.
  The rules will be run with it and a second time without it; the stricter result holds (A34).
- In pilot 2 the meter was found at the same place in all 23 sampled pictures (moved by less than 1 pixel).

**Idle test result** (descriptive, enters no rule; displayed values, uncalibrated; mean of each part without its first 30 s;
`idle_test/e6_idle_test.txt`):

| Part | W |
| --- | --- |
| X1b overlay, first | 1.806 |
| base overlay | 2.925 |
| X1b overlay, second | 1.811 |
| X1b overlay, micro-USB cable plugged into the PC | 2.076 |

- The base overlay draws 1.117 W more than the X1b overlay; the two X1b parts differ by 0.004 W; the cable adds 0.265 W at the meter.
- The idle value of `results/b1` (3.19 to 3.21 W) counts as **unexplained**: the base part had to lie between 3.1 and 3.3 W (addendum 3).
- Seen only afterwards: base plus cable would add up to 3.190 W, and B1 was measured with both. The two were not measured together
  here, so this is a possible explanation, not a test.
- With the cable in, the meter still showed more, not less. Why is not tested.

## Reading the next film (pilot 2, idle test, main session)

`python/e6_film.py` replaces `e6_frames.py` for every film after pilot 1. It finds the meter in the picture by itself
(any position, 0.6 to 3.5 times as large as in pilot 1, turned by up to 8 degrees) and starts both readers. In the project folder:

    python python/e6_analyze.py board results/e6/pilot2
        before the film is opened (A29, A30): "REPEAT" = the film is kept and not read
    python python/e6_film.py start C:\fpga\e6_video\<film> C:\fpga\e6_video\work_pilot2
        look at meter_check.png; read clock.png, type clock_eye.csv (n,clock)
    python python/e6_film.py read C:\fpga\e6_video\work_pilot2 results/e6/pilot2
        read eye_*.png -> eye.csv, check_*.png -> check_eye.csv (n,V,A,W); the operator fills in
        operator_20_answers.txt from operator_20.png (20 of the 100 check frames, numbers only)
    python python/e6_film.py merge results/e6/pilot2 C:\fpga\e6_video\work_pilot2
    python python/e6_analyze.py pilot2 results/e6/pilot2

The idle test, its own film, the same way (no `board` step; it enters no rule):

    python python/e6_film.py start C:\fpga\e6_video\<film 2> C:\fpga\e6_video\work_idle
    python python/e6_film.py read C:\fpga\e6_video\work_idle results/e6/idle_test
    python python/e6_film.py merge results/e6/idle_test C:\fpga\e6_video\work_idle
    python python/e6_analyze.py idletest results/e6/idle_test

`results/e6/pilot2` must hold the board's `segments.csv` and `pilot_log.txt` and the PC's `display.csv` first. The rules need the
mean skew of each DD load, the line `skew_ms <largest> mean <mean> periods <n>` in `pilot_log.txt` (A26). A DD load with its cores
out of step counts like a disturbed one: with fewer than two good DD loads `board` already says "REPEAT" (A30). There is one repeat
in all, whatever the cause (A31).
**The operator's 20 check readings of pilot 2 are not blind to the rough level:** before the film he had been told roughly what the
board drew in idle, in pilot 1 and in December's first check, and what one busy core added in pilot 1.
`merge` writes no table before `check_eye.csv` is complete. With more than 1 error in the 100 check frames it writes
`all_*.png` instead; every reading is then typed into `all_eye.csv`, and `merge` runs again (A29). The result is in
`check_frames.csv`, without which the rules refuse to run.
If the pilot goes on, the last line of `e6_pilot_rules.txt` is the content of `rules.json` for the main session. It holds U, the largest
(miss + limit) / known answer: a main-session verdict that could change if the meter read one of the two paths wrong by that share is
printed as "not robust to the meter's error on a switching load" (A28). **Limitation (A32):** U comes from two-core loads only, but A28
uses it for the one-core paths too. This assumes that the meter's error grows at least in proportion to the swing of the load. It is
not tested, and has to be stated wherever a verdict of A28 is quoted. `results/e6/idle_test` must hold `idle_test.csv` and `display.csv`. The main session
has one work folder per film and one `merge` with all of them.

**Main session, nothing after `END` (A34, in the code before that film exists).** `read` takes the time of `END` from the PC's
display log, leaves out every clock reading after it and reads no meter frame after it; `e6_analyze.py main` refuses tables that go on
after `END`. If the film runs on so long that too few clock readings are left (A8), `read` stops and names the command
(`e6_film.py clock <work> <seconds>`) that takes new clock frames up to `END`. Without an `END` in the log (session broken off) nothing is cut, and
the program says so. The pilots and the idle test are read as before.
Tried 2026-12-24 on the film of pilot 2 as if it were a main session, in a scratch folder, without `merge` and without any rule: the readings
at 1290 and 1350 s are left out, the other 21 lie on a line within 84 ms, the last frame read is 0.2 s before `END`,
and all 6152 rows of each reader equal the committed ones. In their own mode, the committed tables of pilot 2 and of the idle test
keep the same frames and the same `clock.csv`.

Checked on the film of pilot 1 (2026-12-24), without running any rule on it:

- Read again with the new program: 2855 frames in which both readers agree and the committed table has a
  number, 0 different. The digit templates are the same; they are now in `reader/template_crops.png`.
- The same film made 1.2 times as large, turned by 2 degrees, moved and darker: 2853 frames compared, 0 different.
- `python python/e6_film.py test`: 30 of 30 (made-up pictures and answer sheets, and the clock readings of pilot 2; 23 of 23
  before addendum 6, 16 of 16 before pilot 2).
- Time on this PC, 20 min of film, 7521 crops: `start` 42 to 60 s, `read` 143 s (292 s in a run in which the readers
  got too many threads). Pilot 1: 278 s from the finished crops to the tables, 109 s of it for typing 69 + 100 + 20 frames.

## How to see it

- **Pilot 2 and idle test, film against table:** `pilot2/reader/IMG_0299_*.jpg`, `idle_test/reader/IMG_0301_*.jpg`: the meter once per
  second, 20 per row, in the order of the film.

- **Next film:** `meter_check.png` in the work folder: left the meter of pilot 1, right six moments of the new film.

- **Film against table:** `reader/frames_0000.jpg` and following: the meter in every frame of
  `pilot/readings.csv`, 20 per row, in the order of the file. The pulsed loads are at 539 to 599 s (D47)
  and 779 to 839 s (D80) of the film.

- **PC screen:** `python sw\e6\e6_display.py --demo` shows the display that is filmed
  next to the meter, including the red alarm (Q closes it).
- **Jupyter on the board:** http://pynq:9090, New -> Terminal, `cd
  ~/jupyter_notebooks/e6`, `less e6_log_dry.txt`: one block per slot with passes, CPU
  load of both cores and the share of the check code.
- **Pilot:** in Jupyter on the board, folder `e6`: `pilot_log.txt` and `out_pilot/segments.csv` (pilot 1:
  `pilot_log_pilot1.txt`, `out_pilot1/`; idle test: `idle_log.txt`, `out_idle/`).
- **Spreadsheet:** `dry_run/slots.csv`, columns `busy0`, `busy1`: 1.0 and 0.0 for core-0
  runs, the reverse for the two core-1 runs, both near 1.0 for T1000.

## Files

| | |
| --- | --- |
| Board programs | `sw/e6/`: `e6_power.py` (session), `e6_plan.py` (run matrix, limits, time plan; also runs on the PC), `e6_pilot.py` (pilot 2), `e6_idle.py` (idle test), `e6_status.py`, `e6_glue.c`, `e6_load.c`, `run_*.sh`, `boot_check.sh`, `e6_manifest.txt` (md5 of every file on the board, checked at every start) |
| PC programs | `sw/e6/e6_display.py`, `sw/e6/e6_session_test.py`, `sw/e6/e6_pilot2_test.py`, `python/e6_analyze.py` |
| Unchanged data path | `libx4.so` of results/x4v (md5 checked, not rebuilt), `sw/x4_chost.py`, `sw/x1b_kacc.py`, `sw/x1a_lean.py`, overlay `overlays/x1b` |
| `pilot/` | film: `readings.csv`, `clip.csv`, `clock.csv`, `e6_pilot_rules.txt`, `time_check_failures.txt` (two lines: before and after the clock was checked); board side of the pilot: `pilot_log.txt`, `segments.csv`, `events.csv`, `env.txt` (unchanged copies from the board), `display.csv` (log of the PC display), `boot_check_up55034s.txt` (unchanged copy), `boot_kernel_lines.txt`, `board_state.txt`, `operator_notes.txt` |
| `reader/` | `template_frames.csv` (labels of reader A), `template_crops.png` (their pictures, 8 per row, same order), `reader_a.csv`, `reader_b.csv` (raw output), `eye.csv`, `check_eye.csv`, `clock_eye.csv` (typed by eye), `clock_frames.csv`, `frames_*.jpg` |
| `dry_run/` | `slots_first_run.csv` and `apt_daily_journal.txt` (the finding above); second run: `e6_log_dry.txt` (ends with the exit status), `slots.csv`, `idles.csv`, `passes.csv`, `checks.csv`, `events.csv`, `env.txt`; `pilot_log_short.txt` (3 s segments, a test of the pilot program) |
| `pilot2_check/` | board programs of pilot 2 without the meter: `rehearsal_*` (full pilot), `short_*`, `idle_*` (full idle test), `no_display_pilot_log.txt`, `dry_*` (correctness after the overlay change), `timers.txt` |
| `pilot2/` | board side of pilot 2: unchanged copies `pilot_log.txt`, `segments.csv`, `events.csv`, `env.txt`; `display.csv` (log of the PC display); `board_decision.txt` (output of `e6_analyze.py board`), `board_state.txt`; rules: `e6_pilot_rules.txt`, `time_check_failures.txt` and both again as `*_without_1350.txt`; film: `readings.csv`, `clip.csv`, `clock.csv`, `check_frames.csv`, `reader/` (raw output of both readers, by-eye files, `film.txt`, `readable_share.txt`, pictures) |
| `idle_test/` | the same for the idle test (`idle_test.csv`, `idle_log.txt`, result `e6_idle_test.txt`); `attempt1_broken_off/`: the first attempt, not used |
| `dry_run_2/` | the same files of the second dry run, plus `loads.csv`, `a5_test_log.txt` and `main_start.txt` |
