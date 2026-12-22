# R1: one script re-runs every PC-side step behind results/

Date: 2026-12-22. Commit tested: `325e7f9` (the script and this folder were
added in the next commit; see `git log -- results/r1`). Script:
`scripts/reproduce_all.sh`. Tools: WSL2 Ubuntu, Python 3.14.4 / NumPy 2.5.5
(`.venv`), Verilator 5.032; Windows Python 3.13.3 / NumPy 2.2.6 /
matplotlib 3.10.3 for the scripts that draw figures (called from WSL as
`python.exe`). No board and no Vivado were used.

## Verdict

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

## Every results/ item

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

## Finding to decide (not fixed)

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
| `raw/reproduce_all_2026-12-22.txt` | The full console of the run of record, ending in its real `EXIT` status. Run with `--restore`, after one earlier identical run that was used to look at the diffs |
| `raw/<step>.txt` | Console of each re-run step (analysis scripts, PC checks, exporters, `paper_build_all.txt`) |
| `raw/regression_make_test.txt`, `raw/regression_run_phase1.txt` | Both regressions, each ending in `EXIT` |
| `raw/status_after_A.txt`, `raw/status_final.txt`, `raw/final.diff` | `git status` after the analysis step and at the end, plus the binary diff of what changed |
