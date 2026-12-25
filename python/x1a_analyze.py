"""X1a, PC side: E5 driver ("before") vs the lean driver, per stage and end to end.

Reads  results/x1a/x1a_summary.csv, x1a_reps.csv   (board, sw/x1a_lean.py)
       results/e5/e5_breakdown.csv, e5_spread.csv  (E5 run of record)
Writes results/x1a/x1a_breakdown.csv   per M: the E5 categories for the lean
                                        driver, ms/image and % of lean_timed
       results/x1a/x1a_before_after.csv per M: E5 (run of record), E3d driver
                                        re-measured in the X1a session, lean;
                                        median, IQR, speed-up
       results/x1a/fig_before_after.png/.pdf  stacked bars per category
Run (WSL, repo root):  .venv/bin/python python/x1a_analyze.py
"""
import csv
import os
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
X1A = os.path.join(HERE, "..", "results", "x1a")
E5 = os.path.join(HERE, "..", "results", "e5")
ORDER = ("dma_in_sw", "dma_out_sw", "control_sw", "array_hw", "a9_network", "python_glue")
LABEL = {"dma_in_sw": "DMA in (software)", "dma_out_sw": "DMA out (software)",
         "control_sw": "control / job loop", "array_hw": "array (counters)",
         "a9_network": "A9 network math", "python_glue": "Python glue"}


# PDF without CreationDate/ModDate, so reruns are byte-identical (R1 F1).
NO_DATE = {"CreationDate": None, "ModDate": None}


def rows(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def main():
    summ = rows(os.path.join(X1A, "x1a_summary.csv"))
    reps = rows(os.path.join(X1A, "x1a_reps.csv"))
    e5b = rows(os.path.join(E5, "e5_breakdown.csv"))
    e5s = rows(os.path.join(E5, "e5_spread.csv"))
    Ms = sorted({int(r["M"]) for r in summ})

    brk = [("M", "group", "median_ms_per_image", "pct_of_lean_timed", "items")]
    groups = {}
    for M in Ms:
        rs = [r for r in summ if int(r["M"]) == M]
        tot = float(next(r for r in rs if r["item"] == "end_to_end_lean_timed")["median_ms_per_image"])
        g, items = defaultdict(float), defaultdict(list)
        for r in rs:
            if r["group"] in ORDER:
                g[r["group"]] += float(r["median_ms_per_image"])
                items[r["group"]].append(r["item"])
        groups[M] = (g, tot)
        print(f"M = {M}: lean_timed {tot:.4f} ms/image")
        s = 0.0
        for k in ORDER:
            s += g[k]
            brk.append((M, k, f"{g[k]:.6f}", f"{100 * g[k] / tot:.2f}", "+".join(items[k])))
            print(f"   {k:<12} {g[k]:10.4f} ms  {100 * g[k] / tot:6.2f} %   ({'+'.join(items[k])})")
        brk.append((M, "sum_of_group_medians", f"{s:.6f}", f"{100 * s / tot:.2f}", ""))
        # biggest single stage
        st = [r for r in rs if r["group"] in ORDER]
        top = max(st, key=lambda r: float(r["median_ms_per_image"]))
        print(f"   largest single item: {top['item']} {float(top['median_ms_per_image']):.4f} ms "
              f"({float(top['pct_of_lean_timed_end_to_end']):.1f} %)")

    ba = [("M", "driver", "source", "median_ms_per_image", "q1", "q3", "iqr_pct",
           "speedup_vs_e5_record", "speedup_vs_same_session_e3d")]
    print("\nbefore vs after, ms per image (median of 7 timed repeats)")
    for M in Ms:
        e5 = next(r for r in e5s if int(r["M"]) == M and r["mode"] == "plain")
        e5m = float(e5["median_ms_per_image"])
        vals = {}
        for mode in ("e5plain", "lean", "lean_timed", "lean_counted"):
            v = np.array([float(r["ms_per_image"]) for r in reps
                          if int(r["M"]) == M and r["mode"] == mode and r["warmup"] == "0"])
            q1, q3 = np.percentile(v, [25, 75])
            vals[mode] = (np.median(v), q1, q3)
        same = vals["e5plain"][0]
        ba.append((M, "e3d (E5 plain)", "results/e5 run of record", f"{e5m:.4f}",
                   e5["q1"], e5["q3"], e5["iqr_pct_of_median"], "1.00", ""))
        for mode, name in (("e5plain", "e3d (E5 plain), X1a session"), ("lean", "lean (X1a)"),
                           ("lean_timed", "lean, batch timers"),
                           ("lean_counted", "lean + per-job counter reads")):
            m, q1, q3 = vals[mode]
            ba.append((M, name, "results/x1a", f"{m:.4f}", f"{q1:.4f}", f"{q3:.4f}",
                       f"{100 * (q3 - q1) / m:.1f}", f"{e5m / m:.2f}", f"{same / m:.2f}"))
        print(f"   M={M:<5} E5 record {e5m:10.3f} | E3d same session {same:10.3f} | "
              f"lean {vals['lean'][0]:8.4f}  -> {e5m / vals['lean'][0]:5.1f}x vs E5, "
              f"{same / vals['lean'][0]:5.1f}x same session")

    for name, data in (("x1a_breakdown.csv", brk), ("x1a_before_after.csv", ba)):
        with open(os.path.join(X1A, name), "w", newline="") as f:
            csv.writer(f, lineterminator="\n").writerows(data)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib missing: no figure")
        return
    colors = {"dma_in_sw": "#4C72B0", "dma_out_sw": "#55A868", "control_sw": "#C44E52",
              "array_hw": "#000000", "a9_network": "#DD8452", "python_glue": "#8C8C8C"}
    fig, axes = plt.subplots(1, len(Ms), figsize=(11.5, 3.6))
    for ax, M in zip(axes, Ms):
        e5g = {r["group"]: float(r["median_ms_per_image"]) for r in e5b if int(r["M"]) == M}
        g, _ = groups[M]
        tot = np.array([sum(e5g.get(k, 0.0) for k in ORDER), sum(g[k] for k in ORDER)])
        bottom = np.zeros(2)
        for k in ORDER:
            v = 100 * np.array([e5g.get(k, 0.0), g[k]]) / tot
            ax.bar([0, 1], v, bottom=bottom, color=colors[k], label=LABEL[k], width=0.6)
            bottom += v
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["E5 driver", "lean (X1a)"])
        ax.set_ylim(0, 112)
        ax.set_title(f"M = {M}")
        ax.set_ylabel("% of time per image")
        for i, t in enumerate(tot):
            ax.text(i, 102, f"{t:.3g} ms/image", ha="center", fontsize=8)
    axes[-1].legend(fontsize=7, loc="center left", bbox_to_anchor=(1.0, 0.5))
    fig.suptitle("Share of time per image by category (instrumented runs; total on top)",
                 fontsize=10)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(X1A, f"fig_before_after.{ext}"), dpi=150,
                    metadata=NO_DATE if ext == "pdf" else None)
    print("wrote x1a_breakdown.csv, x1a_before_after.csv, fig_before_after.png/.pdf")


if __name__ == "__main__":
    main()
