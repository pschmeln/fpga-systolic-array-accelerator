# P1: Phase 1 regression logs (MAC cell, 8x8 array, int8 MNIST model)

Date: 2026-12-17. Commit tested: `352fcf5` (the files here were added in the
next commit; see `git log -- results/p1`). Tools: Verilator 5.032, g++ 15.2.0,
GNU Make 4.4.1, Python 3.14.4, NumPy 2.5.5, all in WSL2 Ubuntu.

These are the raw console logs behind the Phase 1 numbers. Every Phase 1 number
quoted elsewhere should point here, not to a notes doc.

## How these files were produced

From the repo root, in WSL with the project venv active:

```
./scripts/run_phase1.sh > results/p1/run_phase1_output.txt 2>&1   # exit 0
make -C tb test         > results/p1/make_test_output.txt  2>&1   # exit 0
```

Terminal color codes were then stripped (`sed 's/\x1b\[[0-9;]*m//g'`).
`run_phase1.sh` ran in its default verify mode: it starts from the committed
float32 model and does not retrain.

| File | What it holds |
| --- | --- |
| `run_phase1_output.txt` | Full Phase 1 pipeline: golden-model self-test, lint at N = 4/8/16, MAC, array and AXI testbenches, mutation audit, int8 quantization, vector export, reproducibility gate |
| `make_test_output.txt` | The RTL regression on its own: vectors, MAC, array, AXI (64- and 256-bit), mutation audit |

## Results (with the log line to look for)

| Number | Value | Where in `run_phase1_output.txt` |
| --- | --- | --- |
| Golden model self-test | 300/300 random 8x8 matmuls bit-exact, plus directed corner cases | `PASS -- 300/300 matmuls bit-exact` |
| MAC cell | all 65,536 int8 x int8 pairs swept; 65,594 checks, 0 failures | `[6] exhaustive sweep`, `PASS: tb_mac_cell` |
| 8x8 array | 49 cases, 6,000 checks, 0 failures, bit-exact vs NumPy | `PASS: tb_systolic_array` |
| AXI wrapper (E3a) | 107 jobs per build, 0 failures (94,456 checks at 64-bit, 57,634 at 256-bit) | `PASS: tb_systolic_axi` |
| Mutation testing | 42/42 real mutants killed (17 in the MAC cell and array, 25 in the AXI wrapper); 1 known-equivalent mutant survived as expected; 0 did not build | `killed: 42/42 real mutants` |
| float32 MNIST test accuracy | 98.01% | `float32 test accuracy` |
| int8 fully integer accuracy (incl. argmax) | 98.01%; 10 of 10,000 predictions changed (5 newly right, 5 newly wrong) | `int8 FULLY INTEGER` |
| Reproducibility | every file under `python/artifacts` and `tb/vectors` reproduced byte-for-byte | `PASS: every file under` |

What these numbers are and are not: they are simulation and software results.
The 98.01% int8 accuracy is what the bit-exact hardware should score; it is
measured on the board only in E4.

The 17/17 mutation count used in earlier Phase 1 notes is the first 17 rows of
the mutation list here. The same run now also includes the 25 wrapper mutants
added in E3a.
