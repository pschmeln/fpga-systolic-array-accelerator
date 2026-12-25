"""N2, PC side: golden SHA-256 of every input set the board uses, and the training
images for the development timing.

    python python/n2_refs.py        (repo root; needs sw/e4_data.npz from e4_export.py)

Writes results/n2/n2_refs.csv (committed: set, images, non-zero inputs per image,
SHA-256 of each golden tensor) and sw/n2_train.npz (not committed: the first 1,000
MNIST TRAINING images). The board recomputes the golden tensors with the same model
and must get the same hashes (gate C4).
"""
import csv
import os
import sys

import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path[:0] = [os.path.join(ROOT, "sw"), os.path.join(ROOT, "python")]
from data import load_mnist  # noqa: E402
import n2_common as c  # noqa: E402

d = dict(np.load(os.path.join(ROOT, "sw", "e4_data.npz")))
sx = float(d["s_x"])
gold = c.golden_fn(d)
tx = load_mnist()[0][:1000].astype(np.float32)
np.savez_compressed(os.path.join(ROOT, "sw", "n2_train.npz"), x_train=tx)

sets = [("train1000", tx, None), ("test10000", d["x_test"], None)]
v, want = c.edge_ints()
sets.append(("edge200", c.to_float(v, sx), want))
for p in c.DENSITIES:
    q, _ = c.density_ints(p)
    sets.append((f"density{p}", c.to_float(q, sx), q))

rows = []
for name, x, want in sets:
    g = gold(x)
    if want is not None:
        assert np.array_equal(g["xq"], want), name + ": input does not quantize as intended"
    if name == "test10000":
        assert all(np.array_equal(g[t], d["ref_test_" + t]) for t in c.TENSORS)
    nz, nz2 = (g["xq"] != 0).sum(1), (g["a1q"] != 0).sum(1)
    rows.append([name, len(x), nz.min(), f"{nz.mean():.3f}", nz.max(), f"{nz2.mean():.3f}"]
                + [c.sha(g[t]) for t in c.TENSORS])
    print(*rows[-1][:6])
os.makedirs(os.path.join(ROOT, "results", "n2"), exist_ok=True)
with open(os.path.join(ROOT, "results", "n2", "n2_refs.csv"), "w", newline="\n") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow(["set", "images", "nonzero_in_min", "nonzero_in_mean", "nonzero_in_max",
                "nonzero_l2_in_mean"] + ["sha256_" + t for t in c.TENSORS])
    w.writerows(rows)
