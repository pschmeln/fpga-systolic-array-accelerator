"""N2 analysis on the PC: applies results/n2/prediction_2026-12-25.txt, section 4.

    python python/n2_analyze.py                  sessions S1..S5 in results/n2
    python python/n2_analyze.py <folder> <tag>   any folder and tag (smoke test)

A = C host + array, D / S = dense / zero-skipping NEON on the same core, D2 / S2 = on two
cores. Every ratio is formed inside one visit (mean of the two calls of each mode),
then the median over visits is taken. r > 1 means the array system is faster.
Writes n2_visits.csv, n2_summary.csv, n2_sessions.csv, n2_stages.csv, n2_density.csv,
n2_breakeven.csv next to the input and prints the wording of the outcome rule.
"""
import csv
import glob
import os
import sys
from collections import defaultdict

import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
DIR = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "results", "n2")
TAG = sys.argv[2] if len(sys.argv) > 2 else "S?"
RATIOS = [("S/A", "S", "A"), ("D/A", "D", "A"), ("D/S", "D", "S"), ("A/S2", "A", "S2"), ("A/D2", "A", "D2")]


def write(name, hdr, rows):
    with open(os.path.join(DIR, name), "w", newline="\n") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(hdr)
        w.writerows(rows)


def word(v0, v1):
    if v0 > 1.05 and v1 > 1.05:
        return "faster"
    if v0 < 0.95 and v1 < 0.95:
        return "slower"
    return "no clear winner"


calls = []
for p in sorted(glob.glob(os.path.join(DIR, f"n2_calls_{TAG}.csv"))):
    calls += list(csv.DictReader(open(p)))
exact = sum(r["bit_exact"] == r["n"] and r["poison"] == "0" and r["dma_poison"] == "0" for r in calls)
print(f"C3: {exact} of {len(calls)} calls bit-exact, no poison left "
      f"({sum(int(r['n']) for r in calls)} images)")
calls = [r for r in calls if r["warmup"] == "0"]
sessions = sorted({r["session"] for r in calls})
jif = [int(r["other_busy_jiffies"]) for r in calls if r["mode"] in ("A", "D", "S")]
print(f"other core busy during 1-core calls: {sum(j > 0 for j in jif)} of {len(jif)} calls with >= 1 "
      f"jiffy (10 ms), largest {max(jif)}")

V = defaultdict(lambda: defaultdict(list))            # (kind, density, session, round, core, M) -> mode -> ms
for r in calls:
    if not r["mode"].endswith("_timed"):
        V[(r["kind"], r["density"], r["session"], int(r["round"]), int(r["core"]), int(r["M"]))][
            r["mode"]].append(float(r["ms_per_image"]))
vis = {k: {m: float(np.mean(t)) for m, t in v.items()} for k, v in V.items()}
assert all(len(t) == 2 for v in V.values() for t in v.values()), "a visit lacks calls"


def sel(kind, dens, core, M, ses=None):
    return [v for k, v in vis.items() if k[0] == kind and k[1] == dens and k[4] == core and k[5] == M
            and (ses is None or k[2] == ses)]


def ratio(vs, a, b):
    return np.array([v[a] / v[b] for v in vs])


write("n2_visits.csv", ["session", "round", "core", "M"] + list("ADS") + ["D2", "S2", "S/A", "D/A"],
      [[k[2], k[3], k[4], k[5]] + [f"{v[m]:.6f}" if m in v else "" for m in ("A", "D", "S", "D2", "S2")]
       + [f"{v['S'] / v['A']:.4f}", f"{v['D'] / v['A']:.4f}"]
       for k, v in sorted(vis.items()) if k[0] == "main"])

# ------------------------------------------------------------------ main result
rows, base = [], {}
print("\nms per image, median over visits")
print("core    M  visits " + "".join(f"{m:>10s}" for m in ("A", "D", "S", "D2", "S2")))
for core in (0, 1):
    for M in (1, 100, 1000):
        vs = sel("main", "mnist", core, M)
        t = {m: np.median([v[m] for v in vs]) for m in ("A", "D", "S", "D2", "S2") if m in vs[0]}
        base[(core, M)] = "S" if t["S"] < t["D"] else "D"
        print(f"{core:4d} {M:4d} {len(vs):6d}  " + "".join(f"{t.get(m, np.nan):10.5f}" for m in ("A", "D", "S", "D2", "S2")))
        for m, x in t.items():
            y = [v[m] for v in vs]
            rows.append([core, M, "ms_per_image", m, len(vs), f"{x:.6f}", f"{min(y):.6f}", f"{max(y):.6f}", "", ""])
        for name, a, b in RATIOS:
            if a in vs[0] and b in vs[0]:
                q = ratio(vs, a, b)
                sm = [np.median(ratio(sel("main", "mnist", core, M, s), a, b)) for s in sessions]
                rows.append([core, M, "ratio", name, len(vs), f"{np.median(q):.4f}", f"{q.min():.4f}", f"{q.max():.4f}",
                             f"{min(sm):.4f}", f"{max(sm):.4f}"])
write("n2_summary.csv", ["core", "M", "kind", "what", "visits", "median", "min_visit", "max_visit",
                         "min_session_median", "max_session_median"], rows)
print("\nratios (median; range over visits; range of the session medians)")
for r in rows:
    if r[2] == "ratio":
        print(f"  core {r[0]} M={r[1]:<5d} {r[3]:5s} {r[5]}  [{r[6]}, {r[7]}]  sessions [{r[8]}, {r[9]}]")

print("\nOUTCOME RULE (NEON baseline / array system; > 1.05 both cores faster, < 0.95 both slower)")
words, srows = [], []
for M in (1, 100, 1000):
    med = [np.median(ratio(sel("main", "mnist", k, M), base[(k, M)], "A")) for k in (0, 1)]
    w = word(*med)
    print(f"  M={M:<5d} baseline {base[(0, M)]}/{base[(1, M)]}  r core 0 {med[0]:.4f}  core 1 {med[1]:.4f}  -> {w}"
          + ("  (reported only)" if M == 1 else ""))
    srows.append(["all", M, f"{med[0]:.4f}", f"{med[1]:.4f}", w])
    for s in sessions:
        m2 = [np.median(ratio(sel("main", "mnist", k, M, s), base[(k, M)], "A")) for k in (0, 1)]
        srows.append([s, M, f"{m2[0]:.4f}", f"{m2[1]:.4f}", word(*m2)])
        if M > 1:
            words.append(word(*m2))
    if M > 1:
        words.append(w)
write("n2_sessions.csv", ["session", "M", "r_core0", "r_core1", "word"], srows)
print(f"  every session and both M: {sorted(set(words))}")
print(f"OUTCOME: {words[0] if len(set(words)) == 1 else 'no clear winner'}")

# ---------------------------------------------------------------------- stages
ST = [c for c in calls[0] if c.startswith("st_")]
rows, stage = [], {}
for core in (0, 1):
    for m in ("A", "D", "S"):
        rs = [r for r in calls if r["mode"] == m + "_timed" and int(r["core"]) == core]
        for s in ST:
            v = [int(r[s]) / 1e6 / int(r["n"]) for r in rs if r[s] != ""]
            if v:
                stage[(core, m, s[3:])] = float(np.median(v))
                rows.append([core, m, s[3:], len(v), f"{np.median(v):.6f}", f"{min(v):.6f}", f"{max(v):.6f}"])
write("n2_stages.csv", ["core", "mode", "stage", "visits", "median_ms_per_image", "min", "max"], rows)
print("\nstages at M = 1000, ms per image (median)")
for core in (0, 1):
    for m in ("A", "D", "S"):
        print(f"  core {core} {m}: " + "  ".join(f"{k[2]} {v:.5f}" for k, v in stage.items() if k[:2] == (core, m)))
    g = lambda m, names: sum(stage.get((core, m, n), 0.0) for n in names)  # noqa: E731
    pa = g("A", ("l1_fill", "l1_jobs", "l1_read", "l2_fill", "l2_jobs", "l2_read"))
    pd, ps = g("D", ("l1", "l2")), g("S", ("list", "l1", "l2"))
    print(f"  core {core} products only (no quantize / requantize): array fill+jobs+read {pa:.5f}, dense {pd:.5f}, "
          f"skipping with list {ps:.5f} -> D/A {pd / pa if pa else np.nan:.3f}  S/A {ps / pa if pa else np.nan:.3f}")

# --------------------------------------------------------------------- density
dens = sorted({int(k[1]) for k in vis if k[0] == "density"})


def cross(x, y):
    """first grid interval where y goes from below 1 to above 1, linear interpolation"""
    for i in range(len(x) - 1):
        if y[i] < 1 <= y[i + 1]:
            return x[i] + (1 - y[i]) * (x[i + 1] - x[i]) / (y[i + 1] - y[i])
    return None


rows, br = [], []
print("\ndensity sweep (synthetic inputs): S/A median, A and S in ms")
for M in (100, 1000):
    for core in (0, 1):
        med = {}
        for p in dens:
            vs = sel("density", str(p), core, M)
            q = ratio(vs, "S", "A")
            med[p] = float(np.median(q))
            rows.append([M, core, p, len(vs)] + [f"{np.median([v[m] for v in vs]):.6f}" for m in "ADS"]
                        + [f"{med[p]:.4f}", f"{q.min():.4f}", f"{q.max():.4f}",
                           f"{np.median(ratio(vs, 'D', 'A')):.4f}", f"{np.median(ratio(vs, 'S', 'D')):.4f}"])
        print(f"  M={M:<5d} core {core}: " + "  ".join(f"{p}%:{med[p]:.3f}" for p in dens))
        for what, a, b in (("S/A", "S", "A"), ("S/D", "S", "D")):
            y = [np.median(ratio(sel("density", str(p), core, M), a, b)) for p in dens]
            per = [cross(dens, [np.median(ratio(sel("density", str(p), core, M, s), a, b)) for p in dens])
                   for s in sessions]
            d0 = cross(dens, y)
            fm = lambda v: "none in 5-100" if v is None else f"{v:.1f}"  # noqa: E731
            ok = [v for v in per if v is not None]
            br.append([M, core, what, fm(d0), fm(min(ok) if ok else None), fm(max(ok) if ok else None),
                       len(ok), len(per)])
write("n2_density.csv", ["M", "core", "nonzero_pct", "visits", "A_ms", "D_ms", "S_ms", "S/A", "S/A_min", "S/A_max",
                         "D/A", "S/D"], rows)
write("n2_breakeven.csv", ["M", "core", "ratio_crossing_1", "nonzero_pct", "min_session", "max_session",
                           "sessions_with_crossing", "sessions"], br)
for b in br:
    print(f"  break-even {b[2]} = 1, M={b[0]:<5d} core {b[1]}: {b[3]} % non-zero (sessions {b[4]} to {b[5]})")
a = {(int(r[0]), r[1]): [float(q[4]) for q in rows if q[0] == r[0] and q[1] == r[1]] for r in rows}
for (M, core), v in a.items():
    print(f"  array system over the sweep, M={M} core {core}: {min(v):.5f} to {max(v):.5f} ms "
          f"({100 * (max(v) / min(v) - 1):.1f} %)")
