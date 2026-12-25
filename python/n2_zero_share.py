"""N2: how many inputs of each layer are zero, on the real MNIST test images.

    python python/n2_zero_share.py       (repo root; needs sw/e4_data.npz)

Layer 1's inputs are the quantized pixels xq (784 per image), layer 2's the ReLU +
requantize outputs a1q (64 per image), both from the golden tensors in e4_data.npz.
Writes results/n2/n2_zero_share.csv.
"""
import csv
import os

import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
d = np.load(os.path.join(ROOT, "sw", "e4_data.npz"))
SPLITS = [("all 10,000", slice(0, 10000)), ("0-999 (timed in X4v and N2)", slice(0, 1000)),
          ("1000-7999 (timed in E7 and X4 at M=1000)", slice(1000, 8000))]
rows = []
for layer, key in (("layer 1", "ref_test_xq"), ("layer 2", "ref_test_a1q")):
    a = d[key]
    for name, s in SPLITS:
        b = a[s]
        nz = (b != 0).sum(1)
        zeros = int((b == 0).sum())
        rows.append([layer, name, len(b), b.shape[1], b.size, zeros, f"{100 * zeros / b.size:.2f}",
                     f"{nz.mean():.2f}", int(nz.min()), int(np.median(nz)), int(nz.max())])
hdr = ["layer", "images", "n_images", "inputs_per_image", "inputs", "zero_inputs", "zero_pct",
       "nonzero_per_image_mean", "nonzero_min", "nonzero_median", "nonzero_max"]
with open(os.path.join(ROOT, "results", "n2", "n2_zero_share.csv"), "w", newline="\n") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow(hdr)
    w.writerows(rows)
print(*hdr, sep="  ")
for r in rows:
    print(*r, sep="  ")
