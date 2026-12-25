# FPGA systolic-array accelerator against NEON C on the same chip

An 8x8 int8 weight-stationary systolic array in Verilog, running a quantized
784-64-10 MNIST network on a PYNQ-Z2 board (Zynq-7020, array clock 100 MHz). It
is compared with the same integer network written in C with NEON intrinsics on
the board's own Arm Cortex-A9 (650 MHz). Every program is checked bit-exact
against one integer reference model (`python/golden_model.py`,
`python/quantize.py`).

**Short answer: the same array loses or wins depending on what the processor does around it, on
how good the processor code it is compared with is, and on how many cores each side uses.**

## Results

Speed is time per image on MNIST test images (all 10,000, or the first 1,000 where
stated), in batches of 100 or 1,000. The FPGA design is the same in every row. Ratio = NEON time / array system time, so
**above 1 the array system is faster**. Every range covers both A9 cores, both batch sizes
unless one is named, and **two boots** of one board (medians of each). The words
"faster" (above 1.05 everywhere), "slower" (below 0.95 everywhere) and "no clear winner" were
fixed before each comparison ran.

| Comparison | Ratio | Outcome | Where |
| --- | --- | --- | --- |
| Host waits for the array, against NEON C that multiplies every input (first 1,000 images) | 1.69-1.73 | array faster | [`results/n2`](results/n2/README.md) |
| Host waits, against NEON C that **skips zero inputs** (first 1,000 images) | 0.91-0.93 | **array slower**, by a small margin | [`results/n2`](results/n2/README.md) |
| the same on all 10,000 images | 0.92-0.94 | array slower | [`results/n2`](results/n2/README.md) |
| Host **prepares the next batch while the array runs**, against zero-skipping NEON, one core on each side | 1.20-1.21 (batch 100), 1.13-1.15 (batch 1,000) | **array faster** | [`results/n4`](results/n4/README.md) |
| Both cores in use on both sides | 1.07-1.08 (batch 100), 1.02-1.03 (batch 1,000) | **no clear winner** | [`results/n3`](results/n3/README.md) |
| Array system with one core, against NEON on two cores | 0.57-0.63 | array slower (NEON 1.60-1.76x faster) | [`results/n3`](results/n3/README.md) |
| Batch size 1, against zero-skipping NEON | 0.16 (waiting host), 0.20-0.21 (overlapped host) | array slower (NEON 4.8-6.3x faster) | [`results/n2`](results/n2/README.md), [`results/n4`](results/n4/README.md) |

Read these with the numbers:

- **The overlapped host was written after the waiting host had lost** to the
  zero-skipping code. The loss stays valid for the host it measured.
- The loss is narrow. The compiler made slightly different code from the same source on the two
  sides; with those stages set equal the ratio is 0.95-0.96, "no clear winner"
  (`n2_equalised.csv`).
- The win is one of throughput. It needs several batches waiting, and each batch takes 16-20 %
  longer from first pixel to last class than with the waiting host (`n4_latency.csv`).
- One board, one small network. The second boot repeats the same programs on the same board; it is
  not an independent reproduction.
- **No energy or power result.** Two pilot measurements failed a timing check that was fixed
  beforehand, so the measurement was dropped. The records are in
  [`results/e6`](results/e6/README.md).
- No comparison with a published int8 library was made.

Second-boot data: `results/n4/boot2` (N4 and N2) and `results/n3/boot2`.

### Correctness, hardware and cycle model

| What | Result | Where |
| --- | --- | --- |
| MNIST on the board | 10,000 / 10,000 images bit-exact, 98.01 % correct, the same as the float32 model | [`results/e4`](results/e4/README.md), [`results/p1`](results/p1/README.md) |
| RTL tests | all 65,536 int8 pairs in the MAC cell; array 49 cases, 6,000 checks; all 60 bugs on the list in `scripts/mutation_test.py` caught. Not on the list and not caught: an asynchronous `clr` in the MAC cell (that input is tied to 0 in the full design) | [`results/r1`](results/r1/README.md#known-surviving-mutant) |
| Cycle model | a one-tile job takes 4M + 23 cycles for M rows: exact on all jobs without other memory traffic, 14 batch sizes, 5 shapes. With heavy memory traffic up to 2.9 % of the jobs wait longer | [`results/e8`](results/e8/README.md) |
| Full design, post-route | 3,409 LUT, 5,229 FF, 64 DSP, 10.5 block RAM, 100 MHz met with 0.977 ns to spare | [`results/x1b/vivado`](results/x1b/vivado) |
| Array alone, post-route | 64 DSP, 704 FF, 21 LUT, about 257 MHz, limited by the DSP block | [`results/e1`](results/e1/README.md) |

### Every results folder

| Folder | What it answers |
| --- | --- |
| `p1`, `e1`, `e3a` | simulation tests; synthesis of the array alone; AXI wrapper in simulation |
| `b1`, `b2` | board start-up and tool-version check |
| `e3b`, `e3c`, `e3d`, `e4` | first full design; one tile, one network, then all 10,000 images on the board |
| `e5` | where the time goes with the first Python driver |
| `x1a`, `x1b` | a leaner Python driver; summing partial results in the fabric (1.58-2.89x faster than `x1a`) |
| `e7`, `x4` | the NEON C baseline; the C host that waits for the array |
| `x4v`, `x5` | why unpinned timings vary: one A9 core is slower than the other, so later runs are pinned and given per core |
| `e8` | cycle counters against the model |
| `n2`, `n4`, `n3` | the three comparisons in the table above, in the order they were made |
| `e6` | dropped power measurement, records only |
| `r1` | log of the script that re-runs the analysis |

Each folder has a README with the commands, versions, failed checks and limits.
`prediction_*.txt` files were written before the measurement they belong to; from `x4` on they are also
committed before it, so git shows the order. In the older folders they were committed together with the
results, so git cannot show it. A few notes name files under
`docs/`, `review/`, `agents/` or `paper/`: those are private working notes and are not needed here.

## Run it yourself

Needs Linux or WSL2 with Verilator 5, a C++ compiler, make and Python 3 (used here: 3.14; GTKWave to look at
waveforms). From the repo root:

```
python3 -m venv .venv
.venv/bin/pip install -r python/requirements.txt
./scripts/run_phase1.sh              # model, RTL tests, injected bugs; fails unless every
                                     # generated file is byte-identical to the committed one
. .venv/bin/activate
make -C tb test                      # RTL tests only
make -C tb wave-axi                  # look at the wrapper in GTKWave
bash scripts/reproduce_all.sh        # re-runs every PC-side analysis behind results/
```

The first run downloads MNIST. `run_phase1.sh` and `make -C tb test` took about 9 minutes each here,
`reproduce_all.sh` about 25. `reproduce_all.sh` recomputes the result tables from the
committed raw timings, compares them byte for byte and lists what it cannot re-run (anything that needs the
board or Vivado). It redraws the figures only where Windows Python with matplotlib is reachable
(WSL).

To rebuild the FPGA design: Vivado 2025.1, `vivado -mode batch -source vivado/e3b_overlay.tcl
-tclargs name x1b`. The built design is in `overlays/x1b`. For the board runs, use the
commands in the folder's README.

## Repo layout

```
rtl/        mac_cell.v, systolic_array.v, systolic_axi.v (AXI wrapper, counters, accumulation)
tb/         Verilator testbenches and test vectors
python/     reference model, training, quantization, analysis scripts (*_analyze.py)
sw/         programs for the board: Python drivers, C hosts, NEON code
vivado/     scripts for synthesis and the block design
overlays/   built bitstreams
scripts/    run_phase1.sh, mutation_test.py, reproduce_all.sh
results/    raw data, tables and a README for every experiment
```

The committed float32 model is the starting point. Retraining is seeded, but float32 results vary between
NumPy builds; everything after the model is reproducible.
