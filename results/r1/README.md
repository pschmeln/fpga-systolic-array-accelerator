# R1: one script re-runs every PC-side step behind results/

## Verdict (current, 2026-12-25, commit `68bd521`)

**`R1 overall: PASS`, exit 0, in the working folder, with the paper's final figure and number scripts.**

| Step (in run order) | Result |
| --- | --- |
| A, 17 analysis runs (first and second boots of N2, N4, N3 included) | all exit 0, `git status` empty afterwards |
| C, board data files | both have the MD5 of the READMEs; `n2_zero_share.csv` and `n2_refs.csv` identical |
| B, host-logic checks on the PC | 6 / 6 exit 0; the E3d and X1a logs differ only as described below |
| F, regression | `make -C tb test` EXIT 0, all 60 real bugs on the list killed; `scripts/run_phase1.sh` EXIT 0, byte-identical |
| D, E3a testbench CSVs | **differ, as expected** (F2 below). Not part of the pass criterion |
| E, paper figures, tables and number files | 26 / 26 identical, 0 not rebuilt, 0 new. This includes `boot_ranges.csv`, the ranges over both boots |
| G, not re-run | everything that needs the board or Vivado; `results/e6` is dropped, records only |

**Step E is stricter than in the earlier runs.** It now empties the output folder before the build, so a file that no
script writes any more is reported as not rebuilt; before, it was compared with its own copy and passed. A
paper file that is different, not rebuilt or new now makes the overall verdict FAIL; before, it was only printed. The
block was tried with a stub build: a stale file, a changed file and a crashing build each gave FAIL.

Log: `raw/reproduce_all_2026-12-25c.txt`. Expectation, committed before the run: `prediction_2026-12-25c.txt`
(b4a93ab); every point held. Not repeated for this version: the fresh clone (only step E changed, and `paper/` is not in
the repo). It passed at `7a93fa6`, next section. **The run shows that tables and figures follow from the committed raw
timings. It does not repeat any board measurement.**

## Known surviving mutant

"60 of 60" means the 60 bugs on the list in `scripts/mutation_test.py`, not every possible bug. One that is not on the
list passes. Tried in a throw-away clone, log and script in `raw/async_clr_survivor_2026-12-25.txt`; RTL,
testbenches and list are unchanged.

| Change in `rtl/mac_cell.v` | Three testbenches, rules of `mutation_test.py` | `make lint` (part of `make test`) |
| --- | --- | --- |
| only `clr` asynchronous (`posedge clk or posedge clr`) | **survives** | **passes** |
| `rst_n` asynchronous in one of the two registers' blocks, or `clr` and `rst_n` both in the compute block | survives | stops the build: Verilator `SYNCASYNCNET` |

- **Why it survives:** the testbenches raise `clr` half a clock before the edge and look at the outputs one cycle later. They
  check that the register is cleared, not when.
- **Not equivalent:** the cell behaves differently as soon as `clr` rises between clock edges.
- **Effect on the measured design:** none. `rtl/systolic_axi.v` ties `clr` to 0, so the added event never happens.
- **Option, not applied:** one line in `tb/tb_mac_cell.cpp`, directly after the first `clr` cycle,
  `check_eq(h.psum_out, 12345 + 77 * -55, "clr waits for the clock edge");`. In the clone it killed both variants with an
  asynchronous `clr`, and the unmodified design still passed (65,595 checks instead of 65,594). The two variants with only
  `rst_n` changed still get past the testbenches and are stopped by lint alone.

## Earlier run the same day, commit `7a93fa6` (working folder and fresh clone)

**`R1 overall: PASS`, exit 0, in the working folder and in a fresh clone in the Linux file system.** The
script now also re-runs the N2, N4 and N3 analyses, for the first boot and for the second
(`results/n4/boot2`, `results/n3/boot2`). Every checked file under `results/`, `tb/vectors` and
`python/artifacts` came out byte-identical. The consoles of all nine N2 / N4 / N3 / X5 analyses match
the committed logs with 0 differing lines.

| Step (in run order) | Result |
| --- | --- |
| A, 17 analysis runs | all exit 0, `git status` empty afterwards |
| C, board data files | both have the MD5 of the READMEs; `n2_zero_share.csv` and `n2_refs.csv` identical |
| B, host-logic checks on the PC | 6 / 6 exit 0. The E3d log differs from the committed one in wall times and a header, the X1a log in 5 lines of a separate script (see the table below) |
| F, regression | `make -C tb test` EXIT 0, 60/60 real mutants killed; `scripts/run_phase1.sh` EXIT 0, byte-identical |
| D, E3a testbench CSVs | **differ, as expected** (F2 below; the testbench has grown). Not part of the pass criterion |
| E, paper figures | working folder: 25 / 25 files identical, folder put back. Not in the clone: `paper/` is not in the repo |
| G, not re-run | everything that needs the board or Vivado; `results/e6` is dropped, records only |

**F3, found and fixed today: the script did not pass in a fresh clone.** The first run today
(`12140e2`, `raw/reproduce_all_2026-12-25a.txt`) passed in the working folder. A fresh clone then marked 23
CSV files of e5, e7, e8, x1a, x1b, x4 and x4v as modified and skipped step B. That try was stopped after its step C, so
it has no log here. The 23 files differed only in line endings: seven analysis scripts wrote Windows line endings, which
git had hidden in the working folder. The scripts now write Unix line endings, and step C, which makes the data files, runs before
step B. No committed table changed. So the PASS of Dec 22 held for the working folder only.

Logs: `raw/reproduce_all_2026-12-25b.txt` and `raw/reproduce_all_2026-12-25b_fresh_clone.txt`. Expectations, each
committed alone or with the fix, before its run: `prediction_2026-12-25.txt` (5c1c079),
`prediction_2026-12-25b.txt` (7a93fa6). The points of the second held; the first held in the working folder.
**This shows that the tables follow from the committed raw timings. It does not repeat any board
measurement.** Both runs were on the same PC.

## Tools and first run

Date: 2026-12-22. Commit tested: `325e7f9` (the script and this folder were
added in the next commit; see `git log -- results/r1`). Script:
`scripts/reproduce_all.sh`. Tools: WSL2 Ubuntu, Python 3.14.4 / NumPy 2.5.5
(`.venv`), Verilator 5.032; Windows Python 3.13.3 / NumPy 2.2.6 /
matplotlib 3.10.3 for the scripts that draw figures (called from WSL as
`python.exe`). No board and no Vivado were used.

## Second verdict (after F1 and F2: Dec 22, commit `ae53cfd`, kept as history)

**`R1 overall: PASS`, exit 0.** Every checked file under `results/`,
`tb/vectors` and `python/artifacts` re-runs byte-for-byte, including the 5
PDF figures. Both regressions exit 0 (60/60 real mutants killed;
run_phase1's own gate PASS). The Presenter's `paper/figures/build_all.py`
gives 14/14 byte-identical files. Raw log:
`raw/reproduce_all_2026-12-22b.txt` (ends in `EXIT 0`). The only remaining difference is the E3a
testbench CSVs (step D, informational, not part of the pass criterion),
explained in F2 below: the committed E3a and P1 records are tied to the tb
at 352fcf5 and reproduce byte-for-byte there.

Prediction for F1, committed alone before the change:
`prediction_2026-12-22b.txt` (41ddc9a). All four points held, including
the predicted `startxref` shift.

## First verdict (run of record before F1, commit `325e7f9`, kept as history)

**Not byte-identical, for one reason only: 5 committed PDF figures differ in
their embedded `CreationDate` line.** With that line removed they are
identical. Every CSV, every PNG, both board data files and every regression
re-run byte-for-byte. Both regressions exit 0. The script reports `R1 overall: FAIL`
and exits 1, because its pass criterion is strict byte identity. I did not
change any committed file to make it pass.

Expectation written before the run: every CSV identical (same scripts, same
inputs); PNGs identical with the same matplotlib; PDFs differ in their
creation date (the E7 README already noted this for `fig_e7_compare.pdf`);
E3a and P1 logs differ because the testbench grew after they were recorded.
All four held. Note: this expectation was not committed on its own before
the run (R1 was requested as one commit). It is stated here, not proven by git.

## How to run it

```
# WSL, repo root, results/ tb/vectors python/artifacts clean:
bash scripts/reproduce_all.sh             # leaves the re-run files in place for `git diff`
bash scripts/reproduce_all.sh --restore   # same, then `git restore`s them after the report
```

It refuses to start if the checked files are already modified. It takes
about 21 minutes (run of record: 09:18 to 09:39 UTC).
**To see it yourself:** after a run without `--restore`, `git status` and
`git diff --stat` list what changed. Open one PDF pair (for example
`git show HEAD:results/e8/fig_utilization.pdf > old.pdf`) next to the new
file. They look the same, and `grep -a CreationDate` on each shows the only
difference.

## Every results/ item (as of the first run; since F1 the e7/e8/x1a/x1b PDFs reproduce too, and F2 below explains e3a/p1)

| Item | What was re-run on the PC | Result |
| --- | --- | --- |
| p1 | `make -C tb test`, `./scripts/run_phase1.sh` (fresh logs in `raw/`) | **Reproduced** as a pipeline: EXIT 0 both, 60/60 real mutants killed, run_phase1's own gate PASS (`python/artifacts`, `tb/vectors` byte-identical). The committed `p1/*.txt` are dated logs from 352fcf5 (42 mutants then; the X1b mutants came later). They are history, so they were not regenerated in place |
| e1 | none | **Not reproducible on PC:** Vivado synthesis/implementation reports |
| b1 | none | **Not reproducible on PC:** board boot and a hand-read meter |
| b2 | none | **Not reproducible on PC:** Vivado build plus board clock and GPIO checks |
| e3a | `make -C tb axi` (inside `make -C tb test`), CSVs compared with `results/e3a/` | **Mismatch (expected).** The testbench changed in 0801532 (X1b): a new `kt` column, 134 rows now vs 108. All 54/55 (w64/w256) `clean` rows match on the original 10 columns. The 53/54 rows with random stalls (`in-gaps`, `out-stalls`, `both`) have different wait counts (example: `zeros,in-gaps` 66 cycles / 11 IN_WAIT then, 64 / 9 now). Likely cause, not verified: the added cases shift the testbench's random-number sequence. The bit-exact checks still pass. `mutation_test.txt` is history, like p1 |
| e3b | none | **Not reproducible on PC:** Vivado block design |
| e3c | none | **Not reproducible on PC:** board run |
| e3d | `python/e3d_export.py`; `sw/pc_sim/e3d_mutation_check.sh` | **Reproduced:** `sw/e3d_data.npz` MD5 2bbb7346... = the README's, all 32 arrays identical. PC mutation check gives the same verdicts and counts. Only the wall-time columns (s, ms/image) differ, as expected for timers. Board run not reproducible on PC |
| e4 | `python/e4_export.py` | **Reproduced:** `sw/e4_data.npz` MD5 a257f226... = the README's, all 22 arrays identical. Board run not reproducible on PC |
| e5 | `python/e5_analyze.py` | **Reproduced:** 3 CSVs byte-identical; console identical to `raw/e5_analyze_2026-12-19.txt`. Board CSVs not reproducible on PC |
| e7 | `python/e7_analyze.py` (Windows Python) | **CSV and PNG reproduced; PDF mismatch:** `fig_e7_compare.pdf` differs only in CreationDate. Board CSVs not reproducible on PC |
| e8 | `python/e8_analyze.py`, `python/e8_plot.py` (Windows Python) | **5 CSVs and 2 PNGs reproduced; PDF mismatch:** `fig_utilization.pdf`, `fig_waits.pdf` differ only in CreationDate. Console identical to `raw/e8_analyze_2026-12-19.txt` |
| x1a | `python/x1a_analyze.py` (Windows Python); `sw/pc_sim/x1a_mutation_check.sh` | **CSVs and PNG reproduced; PDF mismatch** (CreationDate only). Mutation check identical. The committed log also holds the output of a separate `x1a_pc_check.py` run at its top (5 lines), which the script does not repeat |
| x1b | `python/x1b_analyze.py` (Windows Python); `sw/pc_sim/x1b_mutation_check.sh` | **3 CSVs and PNG reproduced; PDF mismatch** (CreationDate only). Console and mutation-check log identical to the committed ones. `x1b/vivado` not reproducible on PC |
| x4 | `python/x4_analyze.py`; `sw/pc_sim/x4_pc_check.py` and `--mutants` | **Reproduced:** all `x4_*_{record,r1}.csv` and `x4_r1_compare.csv` byte-identical. Every line of both committed analysis logs is in the new log. PC check and 16/16 mutants identical apart from the date line |
| x4v | `python/x4v_analyze.py` | **Reproduced:** 6 CSVs byte-identical. The console differs only in the folder path on line 1 (the committed log ran under Windows) |
| paper (not results/) | `paper/figures/build_all.py` (Windows Python). Reads only `results/` (enforced in `_common.py`). Its `out/` was snapshotted and restored, and nothing in `paper/` was committed | 11 of 14 files byte-identical. `fig_arch.pdf`, `fig_breakdown.pdf`, `fig_utilization.pdf` differ only in CreationDate/ModDate |

## F1 and F2: closed Dec 22 (Manager decision)

**F1 closed, fixed.** `python/e7_analyze.py`, `e8_plot.py`,
`x1a_analyze.py` and `x1b_analyze.py` save their PDFs with
`metadata={"CreationDate": None, "ModDate": None}` (PNG call unchanged).
The 5 PDFs were regenerated once and recommitted (ae53cfd). Evidence:
`raw/f1_pdf_dates_2026-12-22.txt`. Two consecutive regenerations are
byte-identical. Compared with the old PDFs, only the `/CreationDate` line
is gone, and the `startxref` offset drops by that line's 40 bytes. No
content stream, font or xref entry changed, so no plotted data changed.
No CSV or PNG changed. (The paper figures in `paper/` are the Presenter's;
this run found them byte-identical already.)

**F2 closed, explained.** Hypothesis: "the added X1b test cases shift the
random stall sequence". **Refuted as worded; the mechanism is confirmed.**
Evidence: `raw/f2_e3a_stall_rows_2026-12-22.txt`.
1. The tb at 352fcf5, run in a temporary git worktree, reproduces
   `results/e3a/axi_cycles_w64.csv` and `_w256.csv` byte-for-byte. Its
   `make -C tb test` gives the same PASS lines and the same 42/42 mutants
   as `results/p1/make_test_output.txt`.
2. The tb draws every stall, gap and AXI-Lite delay from one shared LCG.
   The first stalled job of the run (`zeros,in-gaps`, the 2nd job) already
   differs (66 / 11 IN_WAIT then, 64 / 9 now). The new `kacc_*` cases only
   run after all 51 E3a-era cases, so they cannot be the cause.
3. 0801532 also added two AXI-Lite reads at reset (`R_KT`, `R_MMAX`) and a
   `KT` write in every job, and each of these draws random delays. A
   throw-away patch removed only those draws for KT = 1 jobs (it was never
   committed; it is printed in the evidence file). With it, today's tb
   gives all 102 E3a main-loop rows, at both widths, byte-identical to
   `results/e3a/` on the original 10 columns. So today's RTL produces the
   same cycle counts for the same stall pattern.

`results/e3a/` and `results/p1/` are therefore records of the tb at
352fcf5, and they are reproducible there:
```
git worktree add --detach ../wt352 352fcf5
cd ../wt352 && make -C tb test PYTHON=<repo>/.venv/bin/python
cmp tb/axi_cycles_w64.csv <repo>/results/e3a/axi_cycles_w64.csv   # and w256
cd <repo> && git worktree remove ../wt352
```

## Finding to decide (first run; now closed, see above)

**F1 (minor): PDF figures cannot be byte-identical as written.** matplotlib
stamps the current time into each PDF. Fix for later, if Peter and the
Manager want it: call `savefig(..., metadata={"CreationDate": None})` (or set
`SOURCE_DATE_EPOCH`) in the 4 analysis scripts, then regenerate and recommit
the 5 PDFs once. The same applies to the Presenter's `paper/figures/_common.py`.
Until then, the evidence that the figures match is the PNGs, which do.

**F2 (minor): `results/e3a/` and `results/p1/` are history.** They describe
the testbench at 352fcf5. The current equivalents are in this folder's
`raw/regression_*.txt`. Regenerating them in place would be a decision that
changes recorded evidence, so it was not done.

## Files

| File | What it holds |
| --- | --- |
| `prediction_2026-12-22b.txt` | F1 prediction, committed alone (41ddc9a) before the script change |
| `prediction_2026-12-25b.txt`, `raw/reproduce_all_2026-12-25b.txt`, `..._fresh_clone.txt` | Second run of that day, working folder and fresh clone, `EXIT 0`; `...25.txt` and `...25a.txt` are the first |
| `prediction_2026-12-25c.txt`, `raw/reproduce_all_2026-12-25c.txt` | **Current run of record**: expectation and full console, `EXIT 0`. The per-step logs, regressions and `status_*.txt` below are from this run |
| `raw/async_clr_survivor_2026-12-25.txt` | The surviving mutant: log and script |
| `raw/reproduce_all_2026-12-22b.txt` | Second run (after F1, commit ae53cfd): `R1 overall: PASS`, `EXIT 0`. `final.diff` is written only on a mismatch, so it is gone (the first run's copy is in git at 5eea7a8) |
| `raw/f1_pdf_dates_2026-12-22.txt` | F1 evidence: two regenerations compared, `diff -a` of each old vs new PDF |
| `raw/f2_e3a_stall_rows_2026-12-22.txt` | F2 evidence: 352fcf5 worktree runs, first differing row, the experiment patch and its result, P1 comparison |
| `raw/reproduce_all_2026-12-22.txt` | The full console of the run of record, ending in its real `EXIT` status. Run with `--restore`, after one earlier identical run that was used to look at the diffs |
| `raw/<step>.txt` | Console of each re-run step (analysis scripts, PC checks, exporters, `paper_build_all.txt`) |
| `raw/regression_make_test.txt`, `raw/regression_run_phase1.txt` | Both regressions, each ending in `EXIT` |
| `raw/status_after_A.txt`, `raw/status_final.txt`, `raw/final.diff` | `git status` after the analysis step and at the end, plus the binary diff of what changed |
