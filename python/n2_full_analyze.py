"""N2, analyses added AFTER the outcome was known; they do not change it.

    python python/n2_full_analyze.py              (after python/n2_analyze.py)
    python python/n2_full_analyze.py <folder>     another folder, e.g. results/n4/boot2, after
                                                  python python/n2_analyze.py <folder> <tag>

1. n2_full.csv: the addendum run on all 10,000 images (n2_calls_FULL.csv).
2. n2_equalised.csv: how much of S/A comes from stages both sides share. Quantize,
   ReLU + requantize and rescale have the same C source on both sides, but gcc's
   machine code differs in speed. "Products" = untimed total minus those three stages
   (staged runs, M = 1000): for A fill + array + read-out, for S list + products. S's
   own list and layer-1 stage times are not used, because reading the clock twice per
   image adds about 3 us to them. Equalised ratio = both sides given the same shared time.
"""
import csv
import os
import sys
from collections import defaultdict

import numpy as np

DIR = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                         "..", "results", "n2")
calls = list(csv.DictReader(open(os.path.join(DIR, "n2_calls_FULL.csv"))))
ok = sum(r["bit_exact"] == r["n"] and r["poison"] == "0" and r["dma_poison"] == "0" for r in calls)
print(f"{ok} of {len(calls)} calls bit-exact")
T = defaultdict(float)                         # ns summed over the ten blocks and both calls
for r in calls:
    if r["warmup"] == "0":
        T[(int(r["core"]), int(r["M"]), int(r["round"]), r["mode"])] += int(r["ns"]) / 1e6 / 20000
rows = []
for core in (0, 1):
    for M in (100, 1000):
        rn = sorted({k[2] for k in T})
        t = {m: np.array([T[(core, M, q, m)] for q in rn]) for m in "ADS"}
        for what, v in (("A ms/image", t["A"]), ("D ms/image", t["D"]), ("S ms/image", t["S"]),
                        ("S/A", t["S"] / t["A"]), ("D/A", t["D"] / t["A"])):
            rows.append([core, M, what, len(rn), f"{np.median(v):.5f}", f"{v.min():.5f}", f"{v.max():.5f}"])
            print(*rows[-1], sep="  ")
with open(os.path.join(DIR, "n2_full.csv"), "w", newline="\n") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow(["core", "M", "what", "rounds", "median", "min", "max"])
    w.writerows(rows)

st = {(int(r["core"]), r["mode"], r["stage"]): float(r["median_ms_per_image"])
      for r in csv.DictReader(open(os.path.join(DIR, "n2_stages.csv")))}
tot = {(int(r["core"]), r["what"]): float(r["median"])
       for r in csv.DictReader(open(os.path.join(DIR, "n2_summary.csv")))
       if r["kind"] == "ms_per_image" and r["M"] == "1000"}
full = {(r[0], r[2][0]): float(r[4]) for r in rows if r[1] == 1000 and "ms" in r[2]}
out = []
print("\nM = 1000, ms per image")
for core in (0, 1):
    com = {m: sum(st[(core, m, k)] for k in ("quantize", "l1_post", "l2_post")) for m in "ADS"}
    for name, t in (("images 0-999", {m: tot[(core, m)] for m in "ADS"}),
                    ("all 10,000", {m: full[(core, m)] for m in "ADS"})):
        pr = {m: t[m] - com[m] for m in "ADS"}
        r = [core, name] + [f"{v:.5f}" for v in (com["A"], com["S"], pr["A"], pr["S"])] + [
            f"{t['S'] / t['A']:.3f}", f"{pr['S'] / pr['A']:.3f}", f"{t['S'] / (pr['A'] + com['S']):.3f}",
            f"{(pr['S'] + com['A']) / t['A']:.3f}"]
        out.append(r)
hdr = ["core", "images", "shared_A", "shared_S", "products_A", "products_S", "S/A", "S/A_products_only",
       "S/A_both_with_S_shared", "S/A_both_with_A_shared"]
print(*hdr, sep="  ")
for r in out:
    print(*r, sep="  ")
with open(os.path.join(DIR, "n2_equalised.csv"), "w", newline="\n") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow(hdr)
    w.writerows(out)
