#!/usr/bin/env bash
# =============================================================================
# run_phase1.sh -- run the entire Phase 1 pipeline from scratch and report.
#
# Order matters and mirrors the dependency graph in the action plan:
#   Track B step 3 (golden model)  must precede  Track A step 2 (array TB)
#   Track B steps 4-5 (train, quantize)  must precede  step 6 (export)
#
# Usage:  ./scripts/run_phase1.sh  [--quick]
#         --quick  trains for 5 epochs instead of 30 (for smoke-testing)
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")/.."
EPOCHS=30
[ "${1:-}" = "--quick" ] && EPOCHS=5

hdr () { printf '\n\033[1m=== %s ===\033[0m\n' "$1"; }

hdr "Track B step 3 -- NumPy golden model (self-test + emit RTL vectors)"
python3 python/golden_model.py

hdr "RTL elaboration gate (N = 4, 8, 16)"
make -C tb lint

hdr "Track A step 1 -- int8 MAC cell"
make -C tb mac

hdr "Track A step 2 -- 8x8 systolic array, bit-exact vs NumPy"
make -C tb array

hdr "Verification audit -- can the testbench actually fail?"
python3 scripts/mutation_test.py

hdr "Track B step 4 -- train the float32 MNIST MLP"
python3 python/train_mlp.py --epochs "$EPOCHS"

hdr "Track B step 5 -- post-training int8 quantization"
python3 python/quantize.py --sweep

hdr "Track B step 6 -- export fixed-point vectors for the RTL"
python3 python/export_vectors.py

hdr "PHASE 1 COMPLETE"
cat <<'EOF'
Definition of done (from the action plan):
  [x] the 8x8 array is bit-exact against NumPy
  [x] a quantized MLP reference exists with a known accuracy number

Next: Phase 2 (board bring-up) can start immediately -- it has no dependency
on this RTL. Phase 3 consumes tb/vectors/mnist/.
EOF
