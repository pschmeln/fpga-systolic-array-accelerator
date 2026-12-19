#!/usr/bin/env bash
# X1a host-side mutation check (PC, WSL). Runs sw/pc_sim/x1a_pc_check.py on
# sw/x1a_lean.py unmodified (must PASS), then on single-line bugs in the lean
# logic (each must FAIL or crash). Needs sw/e4_data.npz. Not board evidence.
set -u
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
PY="$REPO/.venv/bin/python"
W="$(mktemp -d)"
export PYTHONPATH="$REPO/sw/pc_sim:$REPO/sw:$REPO/python"
run() { "$PY" "$REPO/sw/pc_sim/x1a_pc_check.py" "$1" 2>&1 | grep -E "^RESULT|Error" | head -2; }
echo "== unmodified (expect PASS)"; run "$REPO/sw/x1a_lean.py"
i=0
for m in \
  's/in4\[:, :, :N, :\] = tiles\[:, :, ::-1, :\]/in4[:, :, :N, :] = tiles/' \
  's/s = L.out4.sum(axis=1, dtype=np.int32)/s = L.out4[:, 1:].sum(axis=1, dtype=np.int32)/' \
  's/(((acc \* self.m0p + (1 << 30)) >> 31) + self.rnd) >> self.np_$/((acc * self.m0p + (1 << 30)) >> 31) >> self.np_/' \
  's/self.addrs = \[(pout + j \* self.out_len, pin + j \* self.in_len)/self.addrs = [(pout + j * self.out_len, pin + (j \/\/ 2) * self.in_len)/' \
  's/tiles = Wp.reshape(self.Kt, N, self.Ct, N).transpose(2, 0, 1, 3)/tiles = Wp.reshape(self.Kt, N, self.Ct, N).transpose(2, 0, 3, 1)/'; do
  i=$((i+1)); sed "$m" "$REPO/sw/x1a_lean.py" > "$W/mut$i.py"
  if cmp -s "$W/mut$i.py" "$REPO/sw/x1a_lean.py"; then echo "== mutation $i NOT APPLIED: $m"; continue; fi
  echo "== mutation $i: $m"; run "$W/mut$i.py"
done
rm -rf "$W"
