# Python track

Set up the environment:

```
python -m venv .venv
.venv\Scripts\activate      # Windows
pip install -r requirements.txt
```

## Scripts (Phase 1, Track B -- all complete)

Run them in this order; each depends on the one before it.

| script | what it does | output |
| --- | --- | --- |
| `data.py` | MNIST loader (parses the raw IDX format, no framework) | caches `data/mnist/` |
| `golden_model.py` | NumPy int8 matmul reference + a cycle-accurate model of the array + test-vector emitter | `../tb/vectors/array_tests.txt` |
| `train_mlp.py` | trains the 784-64-10 float32 MLP | `artifacts/mlp_float32.npz` |
| `quantize.py` | post-training int8 quantization, integer-only inference, accuracy delta | `artifacts/mlp_int8.npz` |
| `export_vectors.py` | dumps int8 weights + golden intermediates as `.hex` for the RTL | `../tb/vectors/mnist/` |

Useful flags:

```
python golden_model.py --selftest     # check the cycle model against NumPy
python quantize.py --sweep            # compare calibration strategies
python quantize.py --bits 4           # the Phase 5 int4 sweep, already wired
python export_vectors.py --images 64  # export more test images
```

Or run the whole of Phase 1 at once from the repo root:

```
./scripts/run_phase1.sh
```
