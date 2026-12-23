# E6: board power and energy per image

**Status: in progress. No power has been measured. There is no energy number in
this folder yet.** What exists: the prediction with the fixed decision rule, the
programs, and a dry run without a meter that checks correctness only.

| Step | State |
| --- | --- |
| Prediction, method, decision rule: `prediction_2026-12-23.txt` | committed alone, 48a38ba |
| Pilot, session and analysis programs | committed before any reading, 608e870, d14060e, and the job check of this commit |
| Dry run on the board (no meter) | done 2026-12-23, `dry_run/` |
| Pilot (idle and synthetic loads, filmed meter) | not done |
| Method addendum (settling, windows, frame filter, reader programs) | after the pilot |
| Main session | not done |
| Resistor test of the meter | later; until then absolute W and uJ are "uncalibrated" |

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
image's `apt-daily` job kept the second core about 80 % busy through two slots
(16:45:17-16:46:01 UTC in the system journal). All results stayed correct, but such a
slot would show a false power reading. Rule C4 does not void it, because the pinned
core was still 100 % busy; only expectation X7 would show it. Since then the
pilot waits until no such job is due and logs how busy both cores were in
every segment, and the session logs the jobs that are due. Whether a busy second core should void a slot of the
main session has to be decided, and written down, before that session. (Other
short bursts of about 17 % coincide with logins to look at the log; the
session itself has none.)

How the pass check is known to work: at every start the program shows that the
checksum accepts the golden scores and rejects poison, one wrong score, a stale
batch and two swapped images (`checksum control` in the log). In the per-pass
check the score array is poisoned completely; in the DMA buffer only the last
job's output block of each layer is.

Tests without the board:

- `python python/e6_analyze.py selftest`: 34 of 34. Made-up sessions that must
  come out as WINS, LOSES, UNRESOLVED and no verdict, void and spare slots,
  misread frames, and pilots that must lead to "stop and redesign".
- `.venv/bin/python sw/e6/e6_session_test.py` (WSL): 7 of 7. The paths a clean
  run never reaches: V key, spare slot, a wrong checksum that must stop the
  session, and the slow-clock step (stand-in clock register: the fabric is not
  touched while the clock is slow, and the clock comes back after an interrupt).

## How to see it

- **PC screen:** `python sw\e6\e6_display.py --demo` shows the display that is filmed
  next to the meter, including the red alarm (Q closes it).
- **Jupyter on the board:** http://pynq:9090, New -> Terminal, `cd
  ~/jupyter_notebooks/e6`, `less e6_log_dry.txt`: one block per slot with passes, CPU
  load of both cores and the share of the check code.
- **Spreadsheet:** `dry_run/slots.csv`, columns `busy0`, `busy1`: 1.0 and 0.0 for core-0
  runs, the reverse for the two core-1 runs, both near 1.0 for T1000.

## Files

| | |
| --- | --- |
| Board programs | `sw/e6/`: `e6_power.py` (session), `e6_pilot.py`, `e6_status.py`, `e6_glue.c`, `e6_load.c`, `run_*.sh`, `boot_check.sh`, `e6_manifest.txt` (md5 of every file on the board, checked at every start) |
| PC programs | `sw/e6/e6_display.py`, `sw/e6/e6_session_test.py`, `python/e6_analyze.py` |
| Unchanged data path | `libx4.so` of results/x4v (md5 checked, not rebuilt), `sw/x4_chost.py`, `sw/x1b_kacc.py`, `sw/x1a_lean.py`, overlay `overlays/x1b` |
| `dry_run/` | `slots_first_run.csv` and `apt_daily_journal.txt` (the finding above); second run: `e6_log_dry.txt` (ends with the exit status), `slots.csv`, `idles.csv`, `passes.csv`, `checks.csv`, `events.csv`, `env.txt`; `pilot_log_short.txt` (3 s segments, a test of the pilot program) |
