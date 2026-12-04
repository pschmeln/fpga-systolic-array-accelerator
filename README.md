# FPGA Systolic-Array AI Accelerator

TPU-style systolic-array neural-network inference engine in Verilog, targeting
a Xilinx Zynq FPGA (PYNQ-Z2). int8 weight-stationary MAC array, verified
bit-exact against a NumPy golden model, running a quantized MNIST MLP.

Full plan: see `docs/AI_Accelerator_Action_Plan.md` and
`docs/AI_Accelerator_Project_Brief.md`.

## Status

- [x] **Phase 0** — toolchain setup
- [x] **Phase 1** — the engine, in simulation ✅
  - [x] Track A: int8 MAC cell + 8x8 systolic array, bit-exact vs NumPy
  - [x] Track B: MNIST MLP (98.01%) + int8 quantization (98.01%) + exported vectors
- [ ] **Phase 2** — board bring-up (no dependency on Phase 1, can start now)
- [ ] **Phase 3** — end-to-end MNIST in simulation
- [ ] **Phase 4** — onto the hardware
- [ ] **Phase 5** — tiling controller, int4 sweep, roofline, transformer attention

Phase 1 results and every design decision: **`docs/PHASE1_NOTES.md`**.

| | |
| --- | --- |
| Array verification | 49 cases / 6,000 comparisons, bit-exact vs NumPy |
| MAC cell verification | all 65,536 int8 x int8 pairs (exhaustive) |
| Mutation testing | 17/17 injected RTL bugs caught |
| MNIST float32 / int8 | 98.01% / 98.01% (fully integer, incl. argmax) |
| int4 (Phase 5 preview) | 97.76% |

## Repo layout

```
rtl/          mac_cell.v, systolic_array.v (+ counter.v, the Phase 0 check)
tb/           Verilator C++ testbenches
tb/vectors/   generated test vectors (array_tests.txt, mnist/*.hex)
python/       golden model, MNIST training, int8 quantization, vector export
docs/         project brief, action plan, Phase 1 engineering notes
scripts/      run_phase1.sh, mutation_test.py, windows_setup.md
```

## Quickstart

Verify all of Phase 1 (~2 minutes):

```
./scripts/run_phase1.sh            # rebuild from the committed model; fails unless
                                   # every artifact comes out byte-identical
./scripts/run_phase1.sh --retrain  # also retrain the float32 model
```

The committed float32 model is the canonical artifact: training is seeded but
float32 results vary across NumPy/BLAS builds, while everything downstream of
the model is integer math and reproduces exactly. See
`docs/PHASE1_NOTES.md` §7.

Or piece by piece:

```
make -C tb lint       # elaborate the RTL at N = 4, 8, 16
make -C tb mac        # MAC cell testbench (exhaustive)
make -C tb array      # 8x8 array, bit-exact against NumPy
make -C tb mutation   # inject 17 RTL bugs, require all to be caught
make -C tb test       # all of the above
make -C tb wave-array # open the waveform in GTKWave
make -C tb counter    # the original Phase 0 toolchain sanity check
```

See `scripts/windows_setup.md` for how to install Verilator/GTKWave and the
Python environment on Windows.
