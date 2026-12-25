"""E8, PC side: measured cycles and utilization vs Eq. (1), from results/e8/.

Reads  results/e8/e8_jobs.csv            (every job of the run of record,
                                          written by sw/e8_sweep.py on the board)
       results/e8/run2_notebook/e8_jobs_nb.csv  (the notebook repeat, if present)
Writes results/e8/e8_tile_summary.csv    per run, condition, M: 8x8x8 jobs
       results/e8/e8_shape_summary.csv   per run, condition, shape, M: whole GEMMs
       results/e8/e8_model_error.csv     per run and condition: Eq. (1) error,
                                         max and mean, in cycles and %, plus waits
       results/e8/e8_waits.csv           every job with a nonzero wait counter
       results/e8/utilization_sweep.csv  the data behind Fig. 3 (one row per
                                         run, condition, workload, M)
and prints them. No board needed.

Definitions (all from the counters; nothing is a timer):
  pred     = 3N - 1 + B*M = 23 + 4M  (Eq. 1 at the built B = 4)
  residual = CYC_TOTAL - pred; the wrapper guarantees residual = IN_WAIT + OUT_WAIT
  U        = M / CYC_TOTAL per job; for a shape, M*K*C / (64 * sum CYC_TOTAL)
             (so zero-padding of K and C counts as lost utilization)
  error %  = 100 * residual / pred  (cycles); U error in percentage points too

Run (WSL, repo root):  .venv/bin/python python/e8_analyze.py
"""
import csv
import os
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results", "e8")
N, B = 8, 4
RUNS = [("run1_script", "e8_jobs.csv"), ("run2_notebook", os.path.join("run2_notebook", "e8_jobs_nb.csv"))]


def pred(M):
    return 3 * N - 1 + B * M


def load():
    out = []
    for run, rel in RUNS:
        p = os.path.join(RES, rel)
        if not os.path.exists(p):
            continue
        with open(p) as f:
            for r in csv.DictReader(f):
                d = {k: (int(v) if k not in ("condition", "kind", "shape", "tile_call_us") else v)
                     for k, v in r.items()}
                d["run"] = run
                out.append(d)
    return out


def write(name, cols, rows):
    with open(os.path.join(RES, name), "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(cols)
        w.writerows(rows)
    print(f"\n{name}")
    print("  " + ",".join(cols))
    for r in rows[:200]:
        print("  " + ",".join(str(x) for x in r))


def f3(x):
    return float(f"{x:.6g}")


def main():
    jobs = load()
    if not jobs:
        raise SystemExit("no e8_jobs.csv in results/e8")
    # sanity: the counter identity and CYC_ADV on every job (the board checks it too)
    bad = [j for j in jobs if j["cyc_pred"] != pred(j["M"])
           or j["cyc_total"] - j["cyc_pred"] != j["in_wait"] + j["out_wait"]
           or j["cyc_adv"] != j["M"] + 2 * N - 2 or j["bit_exact"] != 1]
    print(f"jobs {len(jobs)}; violating pred/identity/CYC_ADV/bit-exact: {len(bad)}")

    runs = list(dict.fromkeys(j["run"] for j in jobs))
    groups = defaultdict(list)
    for j in jobs:
        groups[(j["run"], j["condition"], j["kind"], j["shape"], j["M"])].append(j)

    # ---- tile summary ----
    tile_rows, util_rows = [], []
    for (run, cond, kind, shape, M), js in groups.items():
        if kind != "tile":
            continue
        cyc = np.array([j["cyc_total"] for j in js], float)
        iw = np.array([j["in_wait"] for j in js])
        ow = np.array([j["out_wait"] for j in js])
        u = M / cyc
        up = M / pred(M)
        nz = ow[ow > 0]
        wall = np.array([float(j["tile_call_us"]) for j in js if j["tile_call_us"]])
        tile_rows.append([run, cond, M, len(js), sum(j["bit_exact"] for j in js), pred(M),
                          int(cyc.min()), int(cyc.max()), f3(cyc.mean()),
                          f3(100 * up), f3(100 * u.mean()), f3(100 * u.min()),
                          f3(100 * (cyc.max() - pred(M)) / pred(M)),
                          f3(100 * (cyc.mean() - pred(M)) / pred(M)),
                          int(np.sum((iw + ow) > 0)), f3(100 * np.mean((iw + ow) > 0)),
                          int(iw.max()), int(iw.sum()), int(ow.max()), int(ow.sum()),
                          f3(nz.mean()) if len(nz) else 0,
                          f3(np.median(wall)) if len(wall) else "",
                          f3(100 * pred(M) / 100.0 / np.median(wall)) if len(wall) else ""])
        util_rows.append([run, cond, "tile", "tile8", M, N, N, len(js), f3(100 * up),
                          f3(100 * u.mean()), f3(100 * u.min()), f3(100 * u.max()),
                          int(np.sum((iw + ow) > 0))])
    tile_rows.sort(key=lambda r: (r[0], r[1], r[2]))
    write("e8_tile_summary.csv",
          ["run", "condition", "M", "jobs", "bit_exact", "cyc_pred", "cyc_min", "cyc_max",
           "cyc_mean", "U_pred_pct", "U_meas_mean_pct", "U_meas_min_pct",
           "err_max_pct", "err_mean_pct", "jobs_with_wait", "jobs_with_wait_pct",
           "in_wait_max", "in_wait_sum", "out_wait_max", "out_wait_sum",
           "out_wait_mean_when_nonzero", "tile_call_us_median",
           "fabric_share_of_call_pct"], tile_rows)

    # ---- shape summary (whole GEMMs) ----
    shape_rows = []
    sgroups = defaultdict(list)
    for j in jobs:
        if j["kind"] == "shape":
            sgroups[(j["run"], j["condition"], j["shape"], j["M"], j["K"], j["C"])].append(j)
    for (run, cond, shape, M, K, C), js in sgroups.items():
        reps = len({j["rep"] for j in js})
        cyc = sum(j["cyc_total"] for j in js)
        pr = sum(j["cyc_pred"] for j in js)
        waits = sum(j["in_wait"] + j["out_wait"] for j in js)
        kt, ct = -(-K // N), -(-C // N)
        assert len(js) == reps * kt * ct, (shape, M, len(js))
        macs = reps * M * K * C
        shape_rows.append([run, cond, shape, M, K, C, reps, kt * ct, len(js),
                           min(j["bit_exact"] for j in js), cyc, pr, waits,
                           sum(1 for j in js if j["in_wait"] + j["out_wait"] > 0),
                           f3(100 * macs / (64 * pr)), f3(100 * macs / (64 * cyc)),
                           f3(100 * (cyc - pr) / pr),
                           f3(100 * K * C / (64 * kt * ct))])
        util_rows.append([run, cond, "shape", shape, M, K, C, len(js),
                          f3(100 * macs / (64 * pr)), f3(100 * macs / (64 * cyc)), "", "",
                          sum(1 for j in js if j["in_wait"] + j["out_wait"] > 0)])
    shape_rows.sort(key=lambda r: (r[0], r[1], r[2], r[3]))
    write("e8_shape_summary.csv",
          ["run", "condition", "shape", "M", "K", "C", "reps", "jobs_per_gemm", "jobs",
           "bit_exact", "cyc_sum", "cyc_pred_sum", "wait_sum", "jobs_with_wait",
           "U_pred_pct", "U_meas_pct", "cyc_err_pct", "padding_efficiency_pct"], shape_rows)

    # ---- model error per run and condition ----
    err_rows = []
    for run in runs:
        for cond in dict.fromkeys(j["condition"] for j in jobs if j["run"] == run):
            js = [j for j in jobs if j["run"] == run and j["condition"] == cond]
            res = np.array([j["cyc_total"] - j["cyc_pred"] for j in js])
            rel = np.array([100 * (j["cyc_total"] - j["cyc_pred"]) / j["cyc_pred"] for j in js])
            ow = np.array([j["out_wait"] for j in js])
            iw = np.array([j["in_wait"] for j in js])
            Ms = sorted({j["M"] for j in js})
            err_rows.append([run, cond, len(js), len(Ms), int(res.max()), f3(res.mean()),
                             f3(rel.max()), f3(rel.mean()), int(np.sum(res == 0)),
                             int(np.sum(res == iw + ow)), int(np.sum(iw > 0)), int(iw.sum()),
                             int(np.sum(ow > 0)), int(ow.sum()), int(ow.max()),
                             min((j["M"] for j in js if j["out_wait"] > 0), default="")])
    write("e8_model_error.csv",
          ["run", "condition", "jobs", "batch_sizes", "resid_max_cyc", "resid_mean_cyc",
           "err_max_pct", "err_mean_pct", "jobs_exact_eq1", "jobs_resid_eq_waits",
           "jobs_in_wait", "in_wait_sum", "jobs_out_wait", "out_wait_sum", "out_wait_max",
           "smallest_M_with_out_wait"], err_rows)

    # ---- every waited job ----
    wait_rows = [[j["run"], j["condition"], j["kind"], j["shape"], j["M"], j["rep"], j["job"],
                  j["cyc_total"], j["cyc_pred"], j["in_wait"], j["out_wait"],
                  f3(100 * (j["cyc_total"] - j["cyc_pred"]) / j["cyc_pred"])]
                 for j in jobs if j["in_wait"] + j["out_wait"] > 0]
    write("e8_waits.csv", ["run", "condition", "kind", "shape", "M", "rep", "job", "cyc_total",
                           "cyc_pred", "in_wait", "out_wait", "err_pct"], wait_rows)

    util_rows.sort(key=lambda r: (r[0], r[1], r[2], r[3], r[4]))
    write("utilization_sweep.csv",
          ["run", "condition", "workload", "shape", "M", "K", "C", "jobs", "U_pred_pct",
           "U_meas_mean_pct", "U_meas_min_pct", "U_meas_max_pct", "jobs_with_wait"], util_rows)
    if bad:
        raise SystemExit(f"FAIL: {len(bad)} jobs violate the checks")
    print("\nall jobs: bit-exact, CYC_ADV = M+14, residual = IN_WAIT + OUT_WAIT")


if __name__ == "__main__":
    main()
