#!/usr/bin/env bash
# E3d host-side mutation check (PC, WSL). Runs sw/e3d_mlp.py against the NumPy
# stand-in in sw/pc_sim/pynq, first unmodified (must PASS), then with three
# single-line driver bugs (each should FAIL, except an equivalent mutant).
# Needs sw/e3d_data.npz (python/e3d_export.py). Not board evidence.
set -u
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
PY="$REPO/.venv/bin/python"
W="$(mktemp -d)"
cp "$REPO/sw/e3d_mlp.py" "$REPO/sw/e3d_data.npz" "$REPO/python/golden_model.py" \
   "$REPO/python/quantize.py" "$REPO/python/data.py" "$W/"
touch "$W/accel.bit"
cd "$W"
run() { PYTHONPATH="$REPO/sw/pc_sim" "$PY" "$1" 2>&1 | grep -E "^CSV first100_M100,|^CSV edge|^RESULT"; }
echo "== unmodified (expect PASS)"; run e3d_mlp.py
i=0
for m in \
  's/out\[:, pos\] = (v + rnd) >> np_/out[:, pos] = v >> np_/' \
  's/(((a << nn) \* m0\[:, ~pos\]) + (1 << 30)) >> 31/((a << nn) * m0[:, ~pos]) >> 31/' \
  's/for k0 in range(0, Kp, N):/for k0 in range(0, Kp - N, N):/'; do
  i=$((i+1)); sed "$m" e3d_mlp.py > mut$i.py
  if cmp -s mut$i.py e3d_mlp.py; then echo "== mutation $i NOT APPLIED: $m"; continue; fi
  echo "== mutation $i: $m"; run mut$i.py
done
rm -rf "$W"
