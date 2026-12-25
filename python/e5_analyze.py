"""E5, PC side: summarize the board's per-stage timing files in results/e5/.

Reads  results/e5/e5_summary.csv, e5_reps.csv, e5_jobs_M<M>.csv, e5_calib.csv
Writes results/e5/e5_breakdown.csv  (per M: the paper's categories, ms/image
                                      and % of the instrumented end-to-end)
       results/e5/e5_spread.csv     (per M and mode: median, min, max, IQR and
                                      (max-min)/median over the timed repeats)
       results/e5/e5_job_medians.csv (per M: median and p95 us per DMA job and stage)
and prints all three. No board needed.

Run (WSL, repo root):  .venv/bin/python python/e5_analyze.py
"""
import csv
import os
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results", "e5")

# Paper categories (Fig. 2). "cache_sync" is shown separately inside the DMA
# groups because it is the single biggest mechanism; it is NOT added twice.
ORDER = ("dma_in_sw", "dma_out_sw", "control_sw", "array_hw", "a9_network", "python_glue")


def rows(name):
    with open(os.path.join(RES, name)) as f:
        return list(csv.DictReader(f))


def main():
    summ = rows("e5_summary.csv")
    reps = rows("e5_reps.csv")
    Ms = sorted({int(r["M"]) for r in summ})

    out_b = [("M", "group", "median_ms_per_image", "pct_of_timed_end_to_end", "items")]
    for M in Ms:
        rs = [r for r in summ if int(r["M"]) == M]
        tot = float(next(r for r in rs if r["item"] == "end_to_end_timed")["median_ms_per_image"])
        plain = float(next(r for r in rs if r["item"] == "end_to_end_plain")["median_ms_per_image"])
        g, items = defaultdict(float), defaultdict(list)
        for r in rs:
            if r["group"] in ORDER:
                g[r["group"]] += float(r["median_ms_per_image"])
                items[r["group"]].append(r["item"])
        print(f"M = {M}: end-to-end {tot:.3f} ms/image instrumented, {plain:.3f} plain "
              f"(+{100 * (tot / plain - 1):.1f} % instrumentation)")
        s = 0.0
        for k in ORDER:
            s += g[k]
            out_b.append((M, k, f"{g[k]:.6f}", f"{100 * g[k] / tot:.2f}", "+".join(items[k])))
            print(f"   {k:<12} {g[k]:11.4f} ms  {100 * g[k] / tot:6.2f} %")
        print(f"   sum of medians {s:.4f} ms = {100 * s / tot:.2f} % of the median end-to-end")
        out_b.append((M, "sum_of_group_medians", f"{s:.6f}", f"{100 * s / tot:.2f}", ""))
        out_b.append((M, "end_to_end_timed", f"{tot:.6f}", "100.00", ""))
        out_b.append((M, "end_to_end_plain", f"{plain:.6f}", f"{100 * plain / tot:.2f}", ""))

    out_s = [("M", "mode", "n_reps", "median_ms_per_image", "min", "max", "q1", "q3",
              "range_pct_of_median", "iqr_pct_of_median", "residual_pct_median")]
    for M in Ms:
        for mode in ("plain", "timed"):
            rr = [r for r in reps if int(r["M"]) == M and r["mode"] == mode and r["warmup"] == "0"]
            v = np.array([float(r["ms_per_image"]) for r in rr])
            med = np.median(v)
            q1, q3 = np.percentile(v, [25, 75])
            resid = ""
            if mode == "timed":
                resid = f"{np.median([100 * float(r['residual_ms']) / (float(r['wall_s']) * 1e3) for r in rr]):.2f}"
            out_s.append((M, mode, len(v), f"{med:.4f}", f"{v.min():.4f}", f"{v.max():.4f}",
                          f"{q1:.4f}", f"{q3:.4f}", f"{100 * (v.max() - v.min()) / med:.1f}",
                          f"{100 * (q3 - q1) / med:.1f}", resid))
    print("\nspread over the timed repeats (warm-up excluded)")
    for r in out_s[1:]:
        print("   " + ", ".join(f"{h}={x}" for h, x in zip(out_s[0], r)))

    out_j = [("M", "stage", "median_us_per_job", "p95_us_per_job", "jobs")]
    print("\nper DMA job (last timed repeat), median us")
    for M in Ms:
        J = rows(f"e5_jobs_M{M}.csv")
        keys = [k for k in J[0] if k.endswith("_us")]
        tot = np.zeros(len(J))
        line = []
        for k in keys:
            v = np.array([float(j[k]) for j in J])
            tot += v
            out_j.append((M, k[:-3], f"{np.median(v):.1f}", f"{np.percentile(v, 95):.1f}", len(J)))
            line.append(f"{k[:-3]} {np.median(v):.0f}")
        out_j.append((M, "sum_job_stages", f"{np.median(tot):.1f}",
                      f"{np.percentile(tot, 95):.1f}", len(J)))
        cyc = int(J[0]["cyc_total"])
        out_j.append((M, "fabric_counter", f"{cyc / 100:.2f}", f"{cyc / 100:.2f}", len(J)))
        print(f"   M={M}: " + ", ".join(line) + f"; sum {np.median(tot):.0f}; fabric {cyc / 100:.2f}")

    for name, data in (("e5_breakdown.csv", out_b), ("e5_spread.csv", out_s),
                       ("e5_job_medians.csv", out_j)):
        with open(os.path.join(RES, name), "w", newline="") as f:
            csv.writer(f, lineterminator="\n").writerows(data)
    print("\nwrote e5_breakdown.csv, e5_spread.csv, e5_job_medians.csv")


if __name__ == "__main__":
    main()
