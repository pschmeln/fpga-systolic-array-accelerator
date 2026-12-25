"""N3 analysis on the PC: applies results/n3/prediction_2026-12-25.txt, section 4.

    python python/n3_analyze.py                         sessions S1..S5 in results/n3
    python python/n3_analyze.py results/n3/boot2 B2     the second boot, one session
    python python/n3_analyze.py <folder> <tag>          any folder and tag (smoke test)

H100 / H1000 / H100p = overlapped host + array on one core, skipping NEON on the other;
NE / NP / N2T = skipping NEON on both cores; O100 / O1000 / SS = one core, the other idle.
30,000 images per call, one interval around start and join of the threads. Every ratio is
formed inside one visit (mean of the two calls of a mode), then the median over visits.
Writes n3_visits.csv, n3_summary.csv, n3_sessions.csv, n3_workers.csv.
"""
import csv
import glob
import os
import sys
from collections import defaultdict

import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
DIR = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "results", "n3")
TAG = sys.argv[2] if len(sys.argv) > 2 else "S?"
ARR, NN, ALONE = ("H100", "H1000", "H100p"), ("NE", "NP", "N2T"), ("O100", "O1000", "SS")
MODES, GUARD = ARR + NN + ALONE, ("NE", "N2T")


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
for p in sorted(glob.glob(os.path.join(DIR, f"n3_calls_{TAG}.csv"))):
    calls += list(csv.DictReader(open(p)))
exact = sum(r["bit_exact"] == r["n"] == "30000" and r["poison"] == "0" and r["correct"] == "29403"
            and r["split_ok"] == "1" for r in calls)
print(f"G3: {exact} of {len(calls)} calls bit-exact, 29,403 correct, no poison left, split as planned "
      f"({sum(int(r['n']) for r in calls):,} images)")
if not calls or exact != len(calls):
    sys.exit("G3 FAIL: no result")
calls = [r for r in calls if r["warmup"] == "0"]
sessions = sorted({r["session"] for r in calls})
jif = [int(r["foreign_jiffies"]) for r in calls]
print(f"CPU time of other programs: {sum(j > 1 for j in jif)} of {len(jif)} calls with more than 1 tick (10 ms), "
      f"largest {max(jif)}")
lost = [1 - int(r["cpu_ns_" + k]) / (int(r["end_ns_" + k]) - int(r["start_ns_" + k]))
        for r in calls for k in "ab" if r["core_" + k] not in ("", "-1")]
print(f"wall minus CPU time of a worker: median {100 * np.median(lost):.3f} %, largest {100 * max(lost):.3f} %, "
      f"{sum(v >= 0.01 for v in lost)} of {len(lost)} at 1 % or more")

V = defaultdict(lambda: defaultdict(list))
for r in calls:
    V[(r["session"], int(r["round"]), int(r["array_core"]))][r["mode"]].append(float(r["ms_per_image"]))
for k, v in V.items():
    assert all(len(v[m]) == (1 if m in ALONE else 2) for m in MODES), f"visit {k} lacks calls"
vis = {k: {m: float(np.mean(t)) for m, t in v.items()} for k, v in V.items()}


def sel(a, ses=None):
    return [v for k, v in sorted(vis.items()) if k[2] == a and (ses is None or k[0] == ses)]


def ratio(vs, x, y):
    return np.array([v[x] / v[y] for v in vs])


med = {(a, m): float(np.median([v[m] for v in sel(a)])) for a in (0, 1) for m in MODES}
best = {a: min(NN, key=lambda m: med[(a, m)]) for a in (0, 1)}
gbest = {a: min(GUARD, key=lambda m: med[(a, m)]) for a in (0, 1)}

rows = []
print("\nms per image, whole call, median over visits")
print("array core  visits " + "".join(f"{m:>9s}" for m in MODES) + "   fastest NEON")
for a in (0, 1):
    print(f"{a:10d} {len(sel(a)):7d} " + "".join(f"{med[(a, m)]:9.5f}" for m in MODES) + f"   {best[a]}")
    for m in MODES:
        y = [v[m] for v in sel(a)]
        rows.append([a, "ms_per_image", m, len(y), f"{med[(a, m)]:.6f}", f"{min(y):.6f}", f"{max(y):.6f}", "", ""])
print("\nratios: median [range over visits] sessions [range of the session medians]; above 1 = second one faster")
for a in (0, 1):
    pairs = [(n, h) for h in ARR for n in NN] + [(best[a], "O100"), (best[a], "O1000"), ("SS", best[a]),
                                                 ("O100", "H100"), ("O1000", "H1000"), ("NE", "NP")]
    for x, y in pairs:
        q, sm = ratio(sel(a), x, y), [np.median(ratio(sel(a, s), x, y)) for s in sessions]
        rows.append([a, "ratio", f"{x}/{y}", len(q), f"{np.median(q):.4f}", f"{q.min():.4f}", f"{q.max():.4f}",
                     f"{min(sm):.4f}", f"{max(sm):.4f}"])
        r = rows[-1]
        print(f"  array core {a}  {r[2]:11s} {r[4]}  [{r[5]}, {r[6]}]  sessions [{r[7]}, {r[8]}]"
              + ("   <- rule" if x == best[a] and y in ("H100", "H1000") else ""))
write("n3_summary.csv", ["array_core", "kind", "what", "visits", "median", "min_visit", "max_visit",
                         "min_session_median", "max_session_median"], rows)
write("n3_visits.csv", ["session", "round", "array_core"] + list(MODES)
      + [f"best/{h}" for h in ARR],
      [list(k) + [f"{v[m]:.6f}" for m in MODES] + [f"{v[best[k[2]]] / v[h]:.4f}" for h in ARR]
       for k, v in sorted(vis.items())])

print("\nOUTCOME RULE (NEON on both cores / array system on both cores; > 1.05 with both array cores faster, "
      "< 0.95 slower)")
srows, kinds = [], defaultdict(set)
for label, nb in (("rule", best), ("guard", gbest)):
    for h in ("H100", "H1000"):
        for s in [None] + sessions:
            r2 = [float(np.median(ratio(sel(a, s), nb[a], h))) for a in (0, 1)]
            w = word(*r2)
            kinds[label].add(w)
            srows.append([label, s or "all", h[1:], f"{nb[0]}/{nb[1]}", f"{r2[0]:.4f}", f"{r2[1]:.4f}", w])
            if s is None:
                print(f"  {label:5s} M={h[1:]:5s} NEON {nb[0]}/{nb[1]:4s} r array on core 0 {r2[0]:.4f}  "
                      f"on core 1 {r2[1]:.4f}  -> {w}")
write("n3_sessions.csv", ["test", "session", "M", "neon", "r_array_core0", "r_array_core1", "word"], srows)
for label in ("rule", "guard"):
    print(f"  {label}, every session and both M: {sorted(kinds[label])}")
both = kinds["rule"] | kinds["guard"]
print(f"OUTCOME: {both.pop() if len(both) == 1 else 'no clear winner'}")

print("\nworkers: ms per image of their own share, inside the whole call; alone = same program, same core, "
      "other core idle")
al = {(int(r["core_a"]), r["mode"]): [] for r in calls if r["mode"] in ALONE}
for r in calls:
    if r["mode"] in ALONE:
        al[(int(r["core_a"]), r["mode"])].append(int(r["c_ns_a"]) / 1e6 / int(r["n_a"]))
rows = []
for a in (0, 1):
    for m in ARR + ("NE", "NP"):
        rs = [r for r in calls if r["mode"] == m and int(r["array_core"]) == a]
        end = {k: [int(r["end_ns_" + k]) / 1e6 for r in rs] for k in "ab"}
        ov = np.median([(int(r["ns"]) - max(int(r["c_ns_a"]), int(r["c_ns_b"]))) / 1e6 for r in rs])
        for k in "ab":
            core, prog, M = int(rs[0]["core_" + k]), rs[0]["prog_" + k], rs[0]["M_" + k]
            t = float(np.median([int(r["c_ns_" + k]) / 1e6 / int(r["n_" + k]) for r in rs]))
            ref = float(np.median(al[(core, "SS" if prog == "S" else "O" + M)]))
            idle = float(np.median([max(x, y) - e for x, y, e in zip(end["a"], end["b"], end[k])]))
            rows.append([a, m, core, prog, M, rs[0]["n_" + k], len(rs), f"{t:.6f}", f"{ref:.6f}", f"{t / ref:.4f}",
                         f"{np.median(end[k]):.2f}", f"{idle:.2f}", f"{ov:.3f}"])
            print(f"  array core {a} {m:5s} {prog} on core {core} M={M:4s} {rs[0]['n_' + k]:>5s} images  {t:.5f}  "
                  f"alone {ref:.5f}  x{t / ref:.4f}  waits {idle:6.2f} ms at the end")
write("n3_workers.csv", ["array_core", "mode", "core", "program", "M", "images", "calls", "ms_per_image_of_share",
                         "alone_ms_per_image", "slowdown", "end_ms", "idle_at_end_ms",
                         "call_minus_slower_worker_ms"], rows)
