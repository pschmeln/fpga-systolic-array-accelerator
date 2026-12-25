"""N4 analysis on the PC: applies results/n4/prediction_2026-12-25.txt, section 4.

    python python/n4_analyze.py                         sessions S1..S5 in results/n4
    python python/n4_analyze.py results/n4/boot2 B2     the second boot, one session
    python python/n4_analyze.py <folder> <tag>          any folder and tag (smoke test)

A = X4's host, P = polling host + shared object, O = overlapped host + shared object;
D / S = dense / zero-skipping NEON + shared object, D0 / S0 = the same as measured in N2.
All 10,000 test images per call. Every ratio is formed inside one visit (mean of the two
calls of each mode at M >= 100, one call at M = 1), then the median over visits is taken.
Writes n4_visits.csv, n4_summary.csv, n4_sessions.csv, n4_stages.csv, n4_latency.csv.
"""
import csv
import glob
import os
import sys
from collections import defaultdict

import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
DIR = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "results", "n4")
TAG = sys.argv[2] if len(sys.argv) > 2 else "S?"
MODES = ("A", "P", "O", "D", "S", "D0", "S0")
RATIOS = [("S/O", "S", "O", "NEON skipping / overlapped host"),
          ("S0/O", "S0", "O", "N2's own skipping binary / overlapped host (guard)"),
          ("D/O", "D", "O", "NEON dense / overlapped host"),
          ("D0/O", "D0", "O", "E7's own dense binary / overlapped host"),
          ("S/P", "S", "P", "NEON skipping / polling host, both with the shared object"),
          ("S0/A", "S0", "A", "N2 repeated"),
          ("D0/A", "D0", "A", "X4v / N2 dense ratio repeated"),
          ("P/O", "P", "O", "effect of the overlap"),
          ("A/P", "A", "P", "effect of the shared object on the host"),
          ("S0/S", "S0", "S", "effect of the shared object on skipping NEON"),
          ("D0/D", "D0", "D", "effect of the shared object on dense NEON"),
          ("A/O", "A", "O", "both changes, host")]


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
for p in sorted(glob.glob(os.path.join(DIR, f"n4_calls_{TAG}.csv"))):
    calls += list(csv.DictReader(open(p)))
exact = sum(r["bit_exact"] == r["n"] == "10000" and r["poison"] == "0" and r["correct"] == "9801" for r in calls)
print(f"G3: {exact} of {len(calls)} calls bit-exact with 9,801 correct and no poison left "
      f"({sum(int(r['n']) for r in calls):,} images)")
if exact != len(calls):
    sys.exit("G3 FAIL: no result")
calls = [r for r in calls if r["warmup"] == "0"]
sessions = sorted({r["session"] for r in calls})
jif = [int(r["other_busy_jiffies"]) for r in calls]
print(f"other core busy: {sum(j > 0 for j in jif)} of {len(jif)} calls with >= 1 jiffy (10 ms), largest {max(jif)}")
out = [int(r["py_ns"]) / int(r["ns"]) - 1 for r in calls if r["py_ns"] and int(r["M"]) > 1]
print(f"Python's outer clock above the C time, M >= 100: median {100 * np.median(out):.3f} %, "
      f"largest {100 * max(out):.3f} %  ({'within' if max(out) < 0.01 else 'OUTSIDE'} 1 %)")

V, L = defaultdict(lambda: defaultdict(list)), defaultdict(list)
for r in calls:
    k = (r["session"], int(r["round"]), int(r["core"]), int(r["M"]))
    if not r["mode"].endswith("_timed"):
        V[k][r["mode"]].append(float(r["ms_per_image"]))
        if r["lat_median_ns"]:
            L[(k[2], k[3], r["mode"])].append([int(r[c]) / 1e6 for c in ("lat_first_ns", "lat_median_ns", "lat_max_ns")])
for k, v in V.items():
    assert all(len(v[m]) == (1 if k[3] == 1 else 2) for m in MODES), f"visit {k} lacks calls"
vis = {k: {m: float(np.mean(t)) for m, t in v.items()} for k, v in V.items()}


def sel(core, M, ses=None):
    return [v for k, v in vis.items() if k[2] == core and k[3] == M and (ses is None or k[0] == ses)]


def ratio(vs, a, b):
    return np.array([v[a] / v[b] for v in vs])


write("n4_visits.csv", ["session", "round", "core", "M"] + list(MODES) + [r[0] for r in RATIOS],
      [list(k) + [f"{v[m]:.6f}" for m in MODES] + [f"{v[a] / v[b]:.4f}" for _, a, b, _ in RATIOS]
       for k, v in sorted(vis.items())])

rows, base = [], {}
print("\nms per image, median over visits")
print("core    M  visits " + "".join(f"{m:>10s}" for m in MODES))
for core in (0, 1):
    for M in (1, 100, 1000):
        vs = sel(core, M)
        t = {m: float(np.median([v[m] for v in vs])) for m in MODES}
        base[(core, M)] = "S" if t["S"] < t["D"] else "D"
        print(f"{core:4d} {M:4d} {len(vs):6d}  " + "".join(f"{t[m]:10.5f}" for m in MODES))
        for m in MODES:
            y = [v[m] for v in vs]
            rows.append([core, M, "ms_per_image", m, len(vs), f"{t[m]:.6f}", f"{min(y):.6f}", f"{max(y):.6f}", "", ""])
        for name, a, b, _ in RATIOS:
            q = ratio(vs, a, b)
            sm = [np.median(ratio(sel(core, M, s), a, b)) for s in sessions]
            rows.append([core, M, "ratio", name, len(vs), f"{np.median(q):.4f}", f"{q.min():.4f}", f"{q.max():.4f}",
                         f"{min(sm):.4f}", f"{max(sm):.4f}"])
write("n4_summary.csv", ["core", "M", "kind", "what", "visits", "median", "min_visit", "max_visit",
                         "min_session_median", "max_session_median"], rows)
print("\nratios: median [range over visits] sessions [range of the session medians]")
for name, _, _, text in RATIOS:
    print(f"  {name}: {text}")
    for r in rows:
        if r[3] == name:
            print(f"      core {r[0]} M={r[1]:<5d} {r[5]}  [{r[6]}, {r[7]}]  sessions [{r[8]}, {r[9]}]")

print("\nOUTCOME RULE (NEON / overlapped array system; > 1.05 on both cores faster, < 0.95 on both slower)")
srows, words = [], []
for label, neon in (("rule", None), ("guard", "S0")):
    for M in (1, 100, 1000):
        for s in [None] + sessions:
            b = [neon or base[(k, M)] for k in (0, 1)]
            m2 = [float(np.median(ratio(sel(k, M, s), b[k], "O"))) for k in (0, 1)]
            w = word(*m2)
            srows.append([label, s or "all", M, "/".join(b), f"{m2[0]:.4f}", f"{m2[1]:.4f}", w])
            if M > 1:
                words.append((label, w))
            if s is None:
                print(f"  {label:5s} M={M:<5d} NEON {'/'.join(b):6s} r core 0 {m2[0]:.4f}  core 1 {m2[1]:.4f}  -> {w}"
                      + ("  (reported only)" if M == 1 else ""))
write("n4_sessions.csv", ["test", "session", "M", "neon", "r_core0", "r_core1", "word"], srows)
kinds = {w for _, w in words}
print(f"  rule, every session and both M: {sorted({w for t, w in words if t == 'rule'})}")
print(f"  guard, every session and both M: {sorted({w for t, w in words if t == 'guard'})}")
print(f"OUTCOME: {kinds.pop() if len(kinds) == 1 else 'no clear winner'}")

st = [k for k in calls[0] if k.startswith("st_")]
rows = []
print("\nstages at M = 1000, ms per image (median); work_in_jobs is inside l1_jobs + l2_jobs")
for core in (0, 1):
    for m in "PODS":
        rs = [r for r in calls if r["mode"] == m + "_timed" and int(r["core"]) == core]
        line = []
        for s in st:
            v = [int(r[s]) / 1e6 / int(r["n"]) for r in rs]
            if max(v) > 0:
                rows.append([core, m, s[3:], len(v), f"{np.median(v):.6f}", f"{min(v):.6f}", f"{max(v):.6f}"])
                line.append(f"{s[3:]} {np.median(v):.5f}")
        if m == "O":
            v = [(int(r["st_l1_jobs"]) + int(r["st_l2_jobs"]) - int(r["st_work_in_jobs"])) / 1e6 / int(r["n"])
                 for r in rs]
            rows.append([core, m, "jobs_minus_work", len(v), f"{np.median(v):.6f}", f"{min(v):.6f}", f"{max(v):.6f}"])
            line.append(f"jobs_minus_work {np.median(v):.5f}")
        print(f"  core {core} {m}: " + "  ".join(line))
write("n4_stages.csv", ["core", "mode", "stage", "visits", "median_ms_per_image", "min", "max"], rows)

rows = []
print("\nlatency per batch, ms, first pixel started to last class out (median over calls of: first batch, median, largest)")
for (core, M, m), v in sorted(L.items()):
    q = np.median(np.array(v), axis=0)
    rows.append([core, M, m, len(v)] + [f"{a:.4f}" for a in q])
    print(f"  core {core} M={M:<5d} {m}: first {q[0]:9.4f}  median {q[1]:9.4f}  largest {q[2]:9.4f}")
write("n4_latency.csv", ["core", "M", "mode", "calls", "first_batch_ms", "median_batch_ms", "largest_batch_ms"], rows)
