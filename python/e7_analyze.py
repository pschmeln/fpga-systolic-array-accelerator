"""E7, PC side: the CPU baseline next to the accelerator system (X1a, X1b).

Reads  results/e7/e7_summary.csv            (board, sw/e7_cpu.py: C variants, NumPy f32)
       results/x1a/x1a_before_after.csv     (X1a record, end to end)
       results/x1b/x1b_before_after.csv     (X1b record, end to end)
       results/x1b/x1b_breakdown.csv        (array time from the fabric counters)
Writes results/e7/e7_compare.csv            per M: every row in ms/image, images/s,
                                            and its ratio to C NEON (1 thread)
       results/e7/fig_e7_compare.png/.pdf   bars, log scale
Run (repo root):  python python/e7_analyze.py   (figure needs matplotlib; Windows
                  Python 3.13 has it, the WSL venv may not: then only the CSV is written)

All numbers are copied from the CSVs above; nothing is computed here except ratios.
"""
import csv
import os

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
E7 = os.path.join(RES, "e7")

ROWS = [  # (key in e7_summary, label)
    ("scalar", "C scalar (-O3, no vectorization), 1 core"),
    ("autovec", "C auto-vectorized (-O3 NEON), 1 core"),
    ("neon", "C NEON intrinsics, 1 core"),
    ("neon2t", "C NEON intrinsics, 2 cores"),
    ("numpy_f32", "NumPy float32 (ATLAS), reference"),
]


# PDF without CreationDate/ModDate, so reruns are byte-identical (R1 F1).
NO_DATE = {"CreationDate": None, "ModDate": None}


def read(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def main():
    e7 = {(int(r["M"]), r["mode"]): r for r in read(os.path.join(E7, "e7_summary.csv"))}
    x1a = {int(r["M"]): float(r["median_ms_per_image"])
           for r in read(os.path.join(RES, "x1a", "x1a_before_after.csv")) if r["driver"] == "lean (X1a)"}
    x1b = {int(r["M"]): float(r["median_ms_per_image"])
           for r in read(os.path.join(RES, "x1b", "x1b_before_after.csv"))
           if r["driver"] == "x1b (k-accumulation)"}
    arr = {int(r["M"]): float(r["median_ms_per_image"])
           for r in read(os.path.join(RES, "x1b", "x1b_breakdown.csv"))
           if r["driver"] == "x1b" and r["group"] == "array_hw"}
    out = []
    for M in (1, 100, 1000):
        neon = float(e7[(M, "neon")]["median_ms_per_image"])
        rows = [(lab, float(e7[(M, k)]["median_ms_per_image"]), float(e7[(M, k)]["iqr_pct"]),
                 "results/e7/e7_summary.csv") for k, lab in ROWS if (M, k) in e7]
        rows += [("X1a system: fabric + lean Python driver (800 jobs/batch)", x1a[M], "",
                  "results/x1a/x1a_before_after.csv"),
                 ("X1b system: fabric k-accumulation + Python driver (10 jobs/batch)", x1b[M], "",
                  "results/x1b/x1b_before_after.csv"),
                 ("X1b fabric only (array counters, no driver)", arr[M], "",
                  "results/x1b/x1b_breakdown.csv")]
        for lab, ms, iqr, src in rows:
            out.append(dict(M=M, row=lab, ms_per_image=f"{ms:.4f}", iqr_pct=iqr,
                            images_per_s=f"{1e3 / ms:.0f}",
                            ratio_to_c_neon_1core=f"{ms / neon:.2f}", source=src))
    with open(os.path.join(E7, "e7_compare.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(out)
    for r in out:
        print(f"M={r['M']:<5} {r['ms_per_image']:>9} ms  x{r['ratio_to_c_neon_1core']:>6} vs C NEON  {r['row']}")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not available: CSV only")
        return
    labels = list(dict.fromkeys(r["row"] for r in out))
    fig, ax = plt.subplots(figsize=(11, 4.5))
    width = 0.8 / len(labels)
    for i, lab in enumerate(labels):
        xs, ys = [], []
        for j, M in enumerate((1, 100, 1000)):
            for r in out:
                if r["M"] == M and r["row"] == lab:
                    xs.append(j + i * width)
                    ys.append(float(r["ms_per_image"]))
        ax.bar(xs, ys, width, label=lab)
    ax.set_xticks([j + 0.4 - width / 2 for j in range(3)])
    ax.set_xticklabels(["M = 1", "M = 100", "M = 1000"])
    ax.set_yscale("log")
    ax.set_ylabel("ms per image (log), median of 7")
    ax.set_title("E7: CPU baseline on the A9 vs the accelerator system (PYNQ-Z2)")
    ax.legend(fontsize=7, loc="upper right")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(E7, f"fig_e7_compare.{ext}"), dpi=150,
                    metadata=NO_DATE if ext == "pdf" else None)
    print("wrote fig_e7_compare.png/.pdf")


if __name__ == "__main__":
    main()
