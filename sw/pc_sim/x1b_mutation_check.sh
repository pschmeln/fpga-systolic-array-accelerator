#!/usr/bin/env bash
# X1b host-side mutation check (PC, WSL). Runs sw/pc_sim/x1b_pc_check.py on
# sw/x1b_kacc.py unmodified (must PASS), then on single-line bugs in the X1b
# host logic (each must FAIL or crash). Needs sw/e4_data.npz. Not board evidence.
set -u
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
PY="$REPO/.venv/bin/python"
W="$(mktemp -d)"
export PYTHONPATH="$REPO/sw/pc_sim:$REPO/sw:$REPO/python"
run() { "$PY" "$REPO/sw/pc_sim/x1b_pc_check.py" "$1" 2>&1 | grep -E "^RESULT|Error" | head -2; }
echo "== unmodified (expect PASS)"; run "$REPO/sw/x1b_kacc.py"
i=0
for m in \
  's/in4\[:, :, :N, :\] = tiles\[:, :, ::-1, :\]/in4[:, :, :N, :] = tiles/' \
  's/self.in_len = self.Kt \* (N + M) \* N/self.in_len = (N + M) * N/' \
  's/self.addrs = \[(pout + c \* self.out_len, pin + c \* self.in_len)/self.addrs = [(pout + c * self.out_len, pin)/' \
  's/out = L.out3.transpose(1, 0, 2).reshape(M, L.Ct \* N)/out = L.out3.reshape(M, L.Ct * N)/' \
  's/L.act\[...\] = A.reshape(M, L.Kt, N).transpose(1, 0, 2)/L.act[...] = A.reshape(L.Kt, M, N)/' \
  's/tiles = Wp.reshape(self.Kt, N, self.Ct, N).transpose(2, 0, 1, 3)/tiles = Wp.reshape(self.Kt, N, self.Ct, N).transpose(2, 0, 3, 1)/'; do
  i=$((i+1)); sed "$m" "$REPO/sw/x1b_kacc.py" > "$W/mut$i.py"
  if cmp -s "$W/mut$i.py" "$REPO/sw/x1b_kacc.py"; then echo "== mutation $i NOT APPLIED: $m"; continue; fi
  echo "== mutation $i: $m"; run "$W/mut$i.py"
done
rm -rf "$W"
