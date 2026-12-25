"""X1b, PC side: X1a (lean driver, 800 jobs) vs X1b (k-accumulation in the
fabric, 10 jobs), per stage and end to end, against the saved prediction.

Reads  results/x1b/x1b_summary.csv, x1b_reps.csv   (board, sw/x1b_kacc.py)
       results/x1a/x1a_summary.csv                 (X1a record: its array
                                                    time from the counters)
Writes results/x1b/x1b_breakdown.csv     per M and driver: E5/X1a categories,
                                          ms/image and % of the driver's
                                          instrumented end to end
       results/x1b/x1b_before_after.csv  per M: X1a record, X1a same session,
                                          X1b; median, IQR, speed-up, gain,
                                          and the predicted X1b value
       results/x1b/x1b_stage_vs_prediction.csv  per stage: X1a, X1b, predicted
       results/x1b/fig_before_after.png/.pdf    stacked bars, ms/image scaled
                                          to the X1a total (= 100 %)
Run (WSL, repo root):  .venv/bin/python python/x1b_analyze.py
(the figure needs matplotlib; Windows Python 3.13 has it)
"""
import csv
import os
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
X1B = os.path.join(HERE, "..", "results", "x1b")
X1A = os.path.join(HERE, "..", "results", "x1a")
ORDER = ("dma_in_sw", "dma_out_sw", "control_sw", "array_hw", "a9_network", "python_glue")
LABEL = {"dma_in_sw": "DMA in (software)", "dma_out_sw": "DMA out (software)",
         "control_sw": "control / job loop", "array_hw": "array (counters)",
         "a9_network": "A9 network math", "python_glue": "Python glue"}
STAGES = ("quantize", "l1_fill", "l1_flush", "l1_jobs", "l1_invalidate", "l1_ksum",
          "l1_post", "l2_fill", "l2_flush", "l2_jobs", "l2_invalidate", "l2_ksum", "l2_post")
GROUP = {"quantize": "a9_network", "l1_post": "a9_network", "l2_post": "a9_network",
         "l1_ksum": "a9_network", "l2_ksum": "a9_network",
         "l1_fill": "dma_in_sw", "l2_fill": "dma_in_sw",
         "l1_flush": "dma_in_sw", "l2_flush": "dma_in_sw",
         "l1_invalidate": "dma_out_sw", "l2_invalidate": "dma_out_sw"}
# From results/x1b/prediction_2026-12-19.txt (written before any X1b code ran).
PRED_STAGE = {
    1:    dict(quantize=0.544, l1_fill=0.165, l1_flush=0.366, l1_jobs=0.27, l1_invalidate=0.154,
               l1_ksum=0.03, l1_post=0.798, l2_fill=0.050, l2_flush=0.227, l2_jobs=0.024,
               l2_invalidate=0.154, l2_ksum=0.03, l2_post=0.843),
    100:  dict(quantize=0.1057, l1_fill=0.1139, l1_flush=0.0201, l1_jobs=0.011,
               l1_invalidate=0.0019, l1_ksum=0.0005, l1_post=0.0293, l2_fill=0.0029,
               l2_flush=0.0035, l2_jobs=0.0005, l2_invalidate=0.0016, l2_ksum=0.0003,
               l2_post=0.0133),
    1000: dict(quantize=0.1312, l1_fill=0.1171, l1_flush=0.0124, l1_jobs=0.0083,
               l1_invalidate=0.0006, l1_ksum=0.0007, l1_post=0.0250, l2_fill=0.0024,
               l2_flush=0.0007, l2_jobs=0.0002, l2_invalidate=0.0003, l2_ksum=0.0002,
               l2_post=0.0044)}
PRED_E2E = {1: (3.9, 3.0, 6.0), 100: (0.31, 0.25, 0.40), 1000: (0.31, 0.26, 0.38)}
PRED_FABRIC = {1: 0.1923, 100: 0.01014, 1000: 0.008484}   # ms/image, no waits


# PDF without CreationDate/ModDate, so reruns are byte-identical (R1 F1).
NO_DATE = {"CreationDate": None, "ModDate": None}


def rows(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def main():
    summ = rows(os.path.join(X1B, "x1b_summary.csv"))
    reps = rows(os.path.join(X1B, "x1b_reps.csv"))
    x1a_rec = rows(os.path.join(X1A, "x1a_summary.csv"))
    Ms = sorted({int(r["M"]) for r in summ})

    def val(M, item, src=summ, col="median_ms_per_image"):
        return float(next(r for r in src if int(r["M"]) == M and r["item"] == item)[col])

    brk = [("M", "driver", "group", "median_ms_per_image", "pct_of_driver_timed", "items")]
    groups = {}
    stage_rows = [("M", "stage", "x1a_same_session_ms", "x1b_ms", "x1b_predicted_ms",
                   "x1b_minus_x1a_ms")]
    for M in Ms:
        for drv in ("x1a", "x1b"):
            tot = val(M, f"end_to_end_{drv}_timed")
            g, items = defaultdict(float), defaultdict(list)
            for s in STAGES:
                if s in GROUP:
                    g[GROUP[s]] += val(M, f"{drv}:{s}")
                    items[GROUP[s]].append(s)
            jobs = val(M, f"{drv}:l1_jobs") + val(M, f"{drv}:l2_jobs")
            # array time: X1b from its own counters; X1a from the X1a record
            # (every job 23+4M with zero waits in X1a's counted timing phase)
            fab = val(M, "x1b:fabric") if drv == "x1b" else val(M, "fabric", x1a_rec)
            g["array_hw"] = fab
            items["array_hw"] = ["fabric (x1b counters)" if drv == "x1b"
                                 else "fabric (results/x1a counters)"]
            g["control_sw"] = jobs - fab
            items["control_sw"] = ["l1_jobs+l2_jobs-fabric"]
            g["python_glue"] = val(M, f"{drv}:residual")
            items["python_glue"] = ["residual"]
            groups[(M, drv)] = (g, tot)
            for k in ORDER:
                brk.append((M, drv, k, f"{g[k]:.6f}", f"{100 * g[k] / tot:.2f}", "+".join(items[k])))
            brk.append((M, drv, "sum_of_group_medians", f"{sum(g.values()):.6f}",
                        f"{100 * sum(g.values()) / tot:.2f}", ""))
        print(f"M = {M}: per stage, ms/image (X1a same session -> X1b, predicted)")
        for s in STAGES:
            a, b, p = val(M, f"x1a:{s}"), val(M, f"x1b:{s}"), PRED_STAGE[M][s]
            stage_rows.append((M, s, f"{a:.6f}", f"{b:.6f}", f"{p}", f"{b - a:.6f}"))
            print(f"   {s:<14} {a:9.4f} -> {b:9.4f}   (pred {p})")
        f_ = val(M, "x1b:fabric")
        stage_rows.append((M, "fabric", f"{val(M, 'fabric', x1a_rec):.6f}", f"{f_:.6f}",
                           f"{PRED_FABRIC[M]}", ""))
        print(f"   {'fabric':<14} {val(M, 'fabric', x1a_rec):9.4f} -> {f_:9.4f}   "
              f"(pred {PRED_FABRIC[M]}; X1a value from results/x1a)")

    ba = [("M", "driver", "source", "median_ms_per_image", "q1", "q3", "iqr_pct",
           "speedup_vs_x1a_same_session", "gain_pct_vs_x1a_same_session",
           "predicted_ms", "predicted_range")]
    print("\nbefore vs after, ms per image (median of 7 timed repeats)")
    for M in Ms:
        vals = {}
        for mode in ("x1a", "x1a_timed", "x1b", "x1b_timed", "x1b_counted"):
            v = np.array([float(r["ms_per_image"]) for r in reps
                          if int(r["M"]) == M and r["mode"] == mode and r["warmup"] == "0"])
            q1, q3 = np.percentile(v, [25, 75])
            vals[mode] = (np.median(v), q1, q3)
        before = vals["x1a"][0]
        rec = val(M, "end_to_end_lean", x1a_rec)
        ba.append((M, "x1a lean (X1a record)", "results/x1a", f"{rec:.4f}",
                   val(M, "end_to_end_lean", x1a_rec, "q1"), val(M, "end_to_end_lean", x1a_rec, "q3"),
                   "", "", "", "", ""))
        for mode, name in (("x1a", "x1a lean, X1b session (KT=1)"),
                           ("x1a_timed", "x1a lean, batch timers"),
                           ("x1b", "x1b (k-accumulation)"),
                           ("x1b_timed", "x1b, batch timers"),
                           ("x1b_counted", "x1b + per-job counter reads")):
            m, q1, q3 = vals[mode]
            pr = PRED_E2E[M] if mode == "x1b" else ("", "", "")
            ba.append((M, name, "results/x1b", f"{m:.4f}", f"{q1:.4f}", f"{q3:.4f}",
                       f"{100 * (q3 - q1) / m:.1f}", f"{before / m:.2f}",
                       f"{100 * (1 - m / before):.1f}", pr[0],
                       f"{pr[1]}-{pr[2]}" if pr[1] != "" else ""))
        b = vals["x1b"][0]
        print(f"   M={M:<5} X1a record {rec:8.4f} | X1a same session {before:8.4f} | "
              f"X1b {b:8.4f} -> {before / b:4.2f}x, gain {100 * (1 - b / before):4.1f} % "
              f"(predicted {PRED_E2E[M][0]}, range {PRED_E2E[M][1]}-{PRED_E2E[M][2]})")

    for name, data in (("x1b_breakdown.csv", brk), ("x1b_before_after.csv", ba),
                       ("x1b_stage_vs_prediction.csv", stage_rows)):
        with open(os.path.join(X1B, name), "w", newline="") as f:
            csv.writer(f, lineterminator="\n").writerows(data)
    print("wrote x1b_breakdown.csv, x1b_before_after.csv, x1b_stage_vs_prediction.csv")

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
        ga, _ = groups[(M, "x1a")]
        gb, _ = groups[(M, "x1b")]
        ref = sum(ga[k] for k in ORDER)
        tot = [ref, sum(gb[k] for k in ORDER)]
        bottom = np.zeros(2)
        for k in ORDER:
            v = 100 * np.array([ga[k], gb[k]]) / ref
            ax.bar([0, 1], v, bottom=bottom, color=colors[k], label=LABEL[k], width=0.6)
            bottom += v
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["X1a (800 jobs)", "X1b (10 jobs)"])
        ax.set_ylim(0, 112)
        ax.set_title(f"M = {M}")
        ax.set_ylabel("% of X1a time per image")
        for i, t in enumerate(tot):
            ax.text(i, bottom[i] + 2, f"{t:.3g} ms/image", ha="center", fontsize=8)
    axes[-1].legend(fontsize=7, loc="center left", bbox_to_anchor=(1.0, 0.5))
    fig.suptitle("Time per image by category, same session (instrumented runs; X1a = 100 %)",
                 fontsize=10)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(X1B, f"fig_before_after.{ext}"), dpi=150,
                    metadata=NO_DATE if ext == "pdf" else None)
    print("wrote fig_before_after.png/.pdf")


if __name__ == "__main__":
    main()
