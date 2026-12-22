"""E8 figures, from results/e8/ only (for the paper's Fig. 3 and the notes).

Reads  results/e8/utilization_sweep.csv, results/e8/e8_tile_summary.csv
       (both written by python/e8_analyze.py)
Writes results/e8/fig_utilization.png / .pdf  measured U vs M against Eq. (1)
       results/e8/fig_waits.png / .pdf        % of jobs with an OUT_WAIT, per M
                                              and condition
Needs matplotlib (not in the WSL .venv; Windows Python or the board's
PYNQ Python have it):   python python/e8_plot.py
"""
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results", "e8")
RUN = "run1_script"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"   # validated default slots 1-3
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


# PDF without CreationDate/ModDate, so reruns are byte-identical (R1 F1).
NO_DATE = {"CreationDate": None, "ModDate": None}


def rows(name):
    with open(os.path.join(RES, name)) as f:
        return list(csv.DictReader(f))


def style(ax):
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2)


def fig_utilization():
    u = [r for r in rows("utilization_sweep.csv") if r["run"] == RUN]
    fig, ax = plt.subplots(figsize=(6.0, 3.6), dpi=200)
    style(ax)
    Ms = [2 ** (i / 8) for i in range(0, 8 * 12 + 1)]
    ax.plot(Ms, [100 * m / (23 + 4 * m) for m in Ms], color=INK, lw=1.5,
            label="Eq. (1), B = 4: M / (23 + 4M)")
    ax.plot(Ms, [100 * m / (m + 23) for m in Ms], color=INK2, lw=1.2, ls="--",
            label="B = 1 textbook M / (M + 3N - 1), not built")
    t = [r for r in u if r["condition"] == "quiet" and r["workload"] == "tile"]
    ax.plot([int(r["M"]) for r in t], [float(r["U_meas_mean_pct"]) for r in t], "o",
            ms=7, color=BLUE, mec="white", mew=1.5, ls="none",
            label="measured, 8x8x8 jobs (quiet)")
    s = [r for r in u if r["condition"] == "quiet" and r["workload"] == "shape"]
    ax.plot([int(r["M"]) for r in s], [float(r["U_meas_mean_pct"]) for r in s],
            "s", ms=7, color=ORANGE, mec="white", mew=1.5, ls="none",
            label="measured, whole GEMMs, 5 shapes (quiet)")
    ax.plot([int(r["M"]) for r in s], [float(r["U_pred_pct"]) for r in s], "+", ms=9,
            color=INK, mew=1.2, ls="none",
            label="Eq. (1) per shape, padding of K, C to 8 included")
    m = [r for r in u if r["condition"] == "memload" and r["workload"] == "tile"]
    ax.plot([int(r["M"]) for r in m], [float(r["U_meas_min_pct"]) for r in m], "^",
            ms=7, color=AQUA, mec="white", mew=1.5, ls="none",
            label="worst job under memory load")
    ax.set_xscale("log", base=2)
    ax.set_xlim(0.8, 5000)
    ax.set_ylim(0, 100)
    ax.set_xlabel("batch size M (activation rows per job)", color=INK)
    ax.set_ylabel("array utilization (%)", color=INK)
    ax.legend(frameon=False, fontsize=7.5, loc="upper left", labelcolor=INK)
    ax.annotate("ceiling 1/B = 25 %", xy=(4096, 25), xytext=(300, 38), fontsize=7.5,
                color=INK2, arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(RES, f"fig_utilization.{ext}"),
                    metadata=NO_DATE if ext == "pdf" else None)
    plt.close(fig)


def fig_waits():
    t = [r for r in rows("e8_tile_summary.csv") if r["run"] == RUN]
    fig, ax = plt.subplots(figsize=(6.0, 3.0), dpi=200)
    style(ax)
    rs = sorted((r for r in t if r["condition"] == "memload"), key=lambda r: int(r["M"]))
    ax.plot([int(r["M"]) for r in rs], [float(r["jobs_with_wait_pct"]) for r in rs],
            marker="^", ms=7, lw=1.5, color=AQUA, mec="white", mew=1.2)
    quiet = [r for r in t if r["condition"] in ("quiet", "cpuload", "quiet2")]
    nq = sum(int(r["jobs"]) for r in quiet)
    wq = sum(int(r["jobs_with_wait"]) for r in quiet)
    nm = sum(int(r["jobs"]) for r in rs)
    ax.text(1, 0.95 * max(float(r["jobs_with_wait_pct"]) for r in rs),
            f"memory load on the other core: {sum(int(r['jobs_with_wait']) for r in rs)} of {nm} jobs\n"
            f"quiet, CPU load, quiet repeat: {wq} of {nq} jobs (all M)",
            fontsize=7.5, color=INK, va="top")
    ax.set_xscale("log", base=2)
    ax.set_xlabel("batch size M (8x8x8 jobs)", color=INK)
    ax.set_ylabel("jobs with OUT_WAIT > 0 (%)", color=INK)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(RES, f"fig_waits.{ext}"),
                    metadata=NO_DATE if ext == "pdf" else None)
    plt.close(fig)


if __name__ == "__main__":
    fig_utilization()
    fig_waits()
    print("wrote fig_utilization.{png,pdf}, fig_waits.{png,pdf} in results/e8")
