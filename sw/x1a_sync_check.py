"""X1a negative control (board): are the lean driver's cache syncs load-bearing?

With cacheable buffers the one flush per input buffer and one invalidate per
output buffer per batch are required. This runs batches on
different images and counts bit-exact images; done at M = 1 (8 batches)
and M = 100 (4 batches):
  normal          the lean driver as measured (expect all bit-exact)
  no_invalidate   output invalidate replaced by a no-op (expect failures:
                  the CPU reads stale cached results of the previous batch)
  no_flush        input flush replaced by a no-op (expect failures: the DMA
                  reads stale activations from DDR)
Expectation for no_invalidate holds only at M = 1: the 24 KB output buffer
stays in the 512 KB L2 between batches. At M = 100 (2.4 MB) the next batch's
own traffic evicts the stale lines before they are read, so it may pass by
luck (first run: 400/400); that row is informational, not a pass criterion.
Run: sudo python3 x1a_sync_check.py   (same folder as x1a_lean.py)
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(globals().get("__file__", "./x")))
sys.path.insert(0, HERE)
from e3d_mlp import TENSORS, Fabric, compare, golden_on_board  # noqa: E402
from x1a_lean import LeanFabric, LeanMLP  # noqa: E402


def main():
    d = dict(np.load(os.path.join(HERE, "e4_data.npz")))
    fab = Fabric(os.path.join(HERE, "accel.bit"))
    lean = LeanFabric(fab)
    mlp = LeanMLP(lean, d)
    gold = golden_on_board(d)
    bad = 0
    for M, nb in ((1, 8), (100, 4)):
        x = d["x_test"][:M * nb]
        gb = gold(x)
        pc = {t: d[f"ref_test_{t}"][:M * nb] for t in TENSORS}
        mlp.forward(x[:M])                               # allocate the buffers
        for mode in ("normal", "no_invalidate", "no_flush", "normal"):
            for L in lean.bufs.values():
                L.outb.invalidate = ((lambda: None) if mode == "no_invalidate"
                                     else type(L.outb).invalidate.__get__(L.outb))
                L.inb.flush = ((lambda: None) if mode == "no_flush"
                               else type(L.inb).flush.__get__(L.inb))
            hw = {t: [] for t in TENSORS}
            for s in range(0, M * nb, M):
                out = mlp.forward(x[s:s + M])
                for t in TENSORS:
                    hw[t].append(out[t])
            hw = {t: np.concatenate(v) for t, v in hw.items()}
            fails, ok = compare(hw, gb, pc)
            if mode == "no_invalidate" and M != 1:
                verdict = "informational"
            else:
                good = bool(ok.all()) == (mode == "normal")
                bad += not good
                verdict = "as expected" if good else "UNEXPECTED"
            print(f"M={M:<4} {mode:<14} bit-exact {int(ok.sum())}/{M * nb}  {verdict}  "
                  f"{fails if fails else ''}")
    print(f"RESULT: {'PASS' if bad == 0 else 'FAIL'}")
    lean.free()
    fab.free()
    return bad


if __name__ == "__main__":
    rc = main()
    if "ipykernel" not in sys.modules:
        sys.exit(rc)
