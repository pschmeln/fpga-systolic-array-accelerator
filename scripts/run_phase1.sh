#!/usr/bin/env bash
# =============================================================================
# run_phase1.sh -- run the Phase 1 pipeline and report.
#
# Usage:  ./scripts/run_phase1.sh                 verify (default)
#         ./scripts/run_phase1.sh --retrain       retrain the float model too
#         ./scripts/run_phase1.sh --retrain --quick   5 epochs instead of 30
#
# DEFAULT MODE (verify) starts from the COMMITTED float32 model
# (python/artifacts/mlp_float32.npz) and re-runs everything downstream of it:
# golden model, RTL tests, mutation audit, int8 quantization, vector export.
# It then requires every committed artifact to come out BYTE-IDENTICAL.
#
# Why training is not in the default: training is seeded and bit-reproducible
# within one environment, but float32 results depend on the order additions
# happen in, which depends on the NumPy/BLAS build and the CPU. Retraining on a
# different machine gives slightly different weights (Dec 2026: 98.10% instead
# of the committed 98.01%). Everything after training is either elementwise
# float math or pure integer math, and reproduces exactly on any machine. So the
# committed float32 model is the canonical artifact, and this script proves the
# rest of the chain is deterministic.
#
# --retrain regenerates the canonical model and therefore OVERWRITES the golden
# vectors. Only commit the result if you mean to replace the reference set (and
# update the accuracy numbers in README.md and docs/PHASE1_NOTES.md).
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")/.."

# Use the repo's Python venv (numpy etc.) without the caller having to
# activate it. An already-active venv is left alone. A missing .venv is not an
# error here: the first python3 call fails loudly if a package is missing.
if [ -z "${VIRTUAL_ENV:-}" ] && [ -f .venv/bin/activate ]; then
    # shellcheck disable=SC1091
    source .venv/bin/activate
fi
echo "python3: $(command -v python3)"

RETRAIN=0
EPOCHS=30
for arg in "$@"; do
    case "$arg" in
        --retrain) RETRAIN=1 ;;
        --quick)   EPOCHS=5 ;;
        -h|--help) sed -n '2,26p' "$0"; exit 0 ;;
        *) echo "unknown option: $arg (try --help)" >&2; exit 2 ;;
    esac
done
if [ "$EPOCHS" != 30 ] && [ "$RETRAIN" = 0 ]; then
    echo "--quick only makes sense with --retrain" >&2; exit 2
fi

hdr () { printf '\n\033[1m=== %s ===\033[0m\n' "$1"; }

hdr "Track B step 3 -- NumPy golden model (self-test + emit RTL vectors)"
python3 python/golden_model.py

hdr "RTL elaboration gate (N = 4, 8, 16)"
make -C tb lint

hdr "Track A step 1 -- int8 MAC cell"
make -C tb mac

hdr "Track A step 2 -- 8x8 systolic array, bit-exact vs NumPy"
make -C tb array

hdr "E3a -- AXI wrapper around the array, bit-exact vs NumPy (64- and 256-bit output)"
python3 python/axi_vectors.py
make -C tb axi

hdr "Verification audit -- can the testbench actually fail?"
python3 scripts/mutation_test.py

if [ "$RETRAIN" = 1 ]; then
    hdr "Track B step 4 -- train the float32 MNIST MLP ($EPOCHS epochs)"
    python3 python/train_mlp.py --epochs "$EPOCHS"
else
    hdr "Track B step 4 -- using the committed float32 model (no retrain)"
    echo "  python/artifacts/mlp_float32.npz  (pass --retrain to regenerate)"
fi

hdr "Track B step 5 -- post-training int8 quantization"
python3 python/quantize.py --sweep

hdr "Track B step 6 -- export fixed-point vectors for the RTL"
python3 python/export_vectors.py

# -----------------------------------------------------------------------------
# Reproducibility gate: the committed artifacts must come out unchanged.
# -----------------------------------------------------------------------------
GOLDEN="python/artifacts tb/vectors"
if [ "$RETRAIN" = 1 ]; then
    hdr "Artifacts regenerated from a fresh training run"
    git status --short -- $GOLDEN 2>/dev/null || true
    echo "  Review the diff before committing; restore with: git restore $GOLDEN"
elif git rev-parse --is-inside-work-tree >/dev/null 2>&1; then
    hdr "Reproducibility gate -- committed artifacts must be byte-identical"
    if git diff --quiet -- $GOLDEN; then
        echo "  PASS: every file under $GOLDEN reproduced byte-for-byte"
    else
        echo "  FAIL: regenerated artifacts differ from the committed ones:" >&2
        git diff --stat -- $GOLDEN >&2
        echo "  Restore them with: git restore $GOLDEN" >&2
        exit 1
    fi
else
    echo "  (not a git checkout -- skipping the reproducibility gate)"
fi

hdr "PHASE 1 COMPLETE"
cat <<'EOF'
Definition of done (from the action plan):
  [x] the 8x8 array is bit-exact against NumPy
  [x] a quantized MLP reference exists with a known accuracy number

Next: Phase 2 (board bring-up) can start immediately -- it has no dependency
on this RTL. Phase 3 consumes tb/vectors/mnist/.
EOF
