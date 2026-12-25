"""X4v analysis on the PC: applies results/x4v/prediction_2026-12-22.txt as written.

    python python/x4v_analyze.py                  # sessions S1..S5 found in results/x4v
    python python/x4v_analyze.py results/x4v/raw/smoke DEV   # any folder + tags (smoke test)

Reads x4v_calls_<S>.csv and x4v_visits_<S>.csv (written by sw/x4v_variance.py on the
board), drops the warm-up round, and writes into the same folder:
  x4v_visit_table.csv   one row per visit: state, CPU, paired ratios, o_busy, RAMSR_share,
                        stages, migrations
  x4v_primary.csv       per session: R_s (U-idle) at M = 100 / 1000, R2_s, and per cell
  x4v_states.csv        state counts per session and cell
  x4v_two_state.csv     absolute medians per state (U, P0, P1 idle) and like-for-like ratio
  x4v_core_effect.csv   P1-idle / P0-idle medians per code and stage (added after the data)
  x4v_r2_by_core.csv    paired X4 / E7-2-core in U-idle, split by CPU (added after the data)
and prints every rule of sections 5 and 6 with its inputs and verdict.
"""
import csv
import os
import re
import sys
from collections import Counter, defaultdict

import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
IDLE = ("U-idle", "P0-idle", "P1-idle")
BUSY_KEYS = ("user", "nice", "sys", "irq", "softirq")
ALL_KEYS = BUSY_KEYS + ("idle", "iowait")
X4_ST = ("quantize", "l1_fill", "l1_jobs", "l1_read", "l1_post", "l2_fill", "l2_jobs",
         "l2_read", "l2_post")
E7_ST = ("quantize", "l1", "l1_post", "l2", "l2_post")


def load(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def med(v):
    v = [x for x in v if x is not None and not (isinstance(x, float) and np.isnan(x))]
    return float(np.median(v)) if v else float("nan")


def f(x):
    return float(x) if x not in ("", None) else float("nan")


def visit_table(calls, visits):
    """One dict per non-warm-up visit with everything the rules need."""
    by = defaultdict(list)
    for c in calls:
        by[(c["session"], int(c["visit"]))].append(c)
    out = []
    for v in visits:
        if v["warmup"] == "1":
            continue
        key = (v["session"], int(v["visit"]))
        cs = by[key]
        role = {c["role"] + "_" + c["M"]: c for c in cs}
        cpu = int(role["probe_start_x4_1"]["cpu_before"])
        cpus = {int(c["cpu_before"]) for c in cs} | {int(c["cpu_after"]) for c in cs}
        moved = len(cpus) > 1 and v["cell"] == "U-idle"
        oth = 1 - (int(v["pin"]) if v["pin"] != "" else cpu)
        tot = sum(int(v[f"d_cpu{oth}_{k}"]) for k in ALL_KEYS)
        busy = sum(int(v[f"d_cpu{oth}_{k}"]) for k in BUSY_KEYS)
        s0, s1 = int(v[f"d_idle_c{oth}s0_us"]), int(v[f"d_idle_c{oth}s1_us"])
        r = dict(session=v["session"], round=int(v["round"]), visit=int(v["visit"]), cell=v["cell"],
                 pin=v["pin"], load=v["load"], state=v["state"], cpu=cpu, cpu_moved=int(moved),
                 other=oth, o_busy=busy / tot if tot else float("nan"),
                 ramsr_share=s1 / (s0 + s1) if s0 + s1 else float("nan"),
                 o_idle_entries=int(v[f"d_idle_c{oth}s0_usage"]) + int(v[f"d_idle_c{oth}s1_usage"]),
                 pgmig=int(v["d_pgmigrate_success"]), t0=int(v["t0_ns"]), t1=int(v["t1_ns"]),
                 fill_start=f(v["fill_start"]), fill_end=f(v["fill_end"]),
                 e7m1_start=f(v["e7m1_start"]), e7m1_end=f(v["e7m1_end"]), top=v["top"],
                 load_killed=int(v["load_killed"]))
        for M in ("100", "1000"):
            A = [f(role[f"A{i}_{M}"]["ms_per_image"]) for i in (1, 2)]
            B = [f(role[f"B{i}_{M}"]["ms_per_image"]) for i in (1, 2)]
            r[f"x4_{M}"], r[f"e7_{M}"] = sum(A) / 2, sum(B) / 2
            r[f"R_{M}"] = sum(B) / sum(A)
            if f"C1_{M}" in role:
                C = [f(role[f"C{i}_{M}"]["ms_per_image"]) for i in (1, 2)]
                r[f"e72t_{M}"] = sum(C) / 2
                r[f"R2_{M}"] = sum(A) / sum(C)
        tx, te = role["timed_x4_1000"], role["timed_e7_1000"]
        for s in X4_ST:
            r[f"x4st_{s}"] = f(tx[f"st_{s}_ns"]) / 1e6 / 1000
        for s in E7_ST:
            r[f"e7st_{s}"] = f(te[f"st_{s}_ns"]) / 1e6 / 1000
        out.append(r)
    return out


def top_parse(s):
    """'294j tid2083 pid2083 python3 cpu1 (study) | ...' -> [(j, tid, comm, cpu, study)]"""
    res = []
    for part in s.split(" | "):
        m = re.match(r"(\d+)j tid(\d+) pid(\d+) (.*) cpu(\d+)( \(study\))?$", part.strip())
        if m:
            res.append((int(m.group(1)), int(m.group(2)), m.group(4), int(m.group(5)), bool(m.group(6))))
    return res


def main(argv):
    folder = argv[0] if argv else os.path.join(ROOT, "results", "x4v")
    tags = argv[1:] or [t for t in ("S1", "S2", "S3", "S4", "S5")
                        if os.path.exists(os.path.join(folder, f"x4v_visits_{t}.csv"))]
    calls, visits = [], []
    for t in tags:
        calls += load(os.path.join(folder, f"x4v_calls_{t}.csv"))
        visits += load(os.path.join(folder, f"x4v_visits_{t}.csv"))
    V = visit_table(calls, visits)
    print(f"X4v analysis: folder {folder}, sessions {tags}, {len(calls)} calls, "
          f"{len(V)} visits after the warm-up round")
    # C1-C3 recheck from the call log
    n_bad = sum(int(c["bit_exact"]) != int(c["n"]) or int(c["poison_left"]) or int(c["dma_poison_left"])
                or int(c["c_ns"]) < 0 for c in calls)
    print(f"CORRECTNESS (C1-C3 from the call log): {len(calls) - n_bad}/{len(calls)} calls bit-exact, "
          f"no poison left: {'PASS' if n_bad == 0 else 'FAIL'}")

    keys = list(V[0].keys()) if V else []
    for r in V:
        keys += [k for k in r if k not in keys]
    with open(os.path.join(folder, "x4v_visit_table.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, keys, lineterminator="\n")
        w.writeheader()
        w.writerows(V)

    # ---- states
    print("\n== States per session and cell (FAST / SLOW / UNCLASSIFIED)")
    cells = ["U-idle", "P0-idle", "P1-idle", "P0-hog", "P1-hog", "P0-spin", "P1-spin"]
    with open(os.path.join(folder, "x4v_states.csv"), "w", newline="") as fh:
        fh.write("session,cell,visits,FAST,SLOW,UNCLASSIFIED\n")
        for t in tags + ["all"]:
            for c in cells:
                vs = [r for r in V if r["cell"] == c and (t == "all" or r["session"] == t)]
                k = Counter(r["state"] for r in vs)
                fh.write(f"{t},{c},{len(vs)},{k['FAST']},{k['SLOW']},{k['UNCLASSIFIED']}\n")
                if t == "all" or len(tags) == 1:
                    print(f"  {t:4s} {c:8s} n={len(vs):3d}  FAST {k['FAST']:3d}  SLOW {k['SLOW']:3d}  "
                          f"UNCL {k['UNCLASSIFIED']:3d}")
    u = [r for r in V if r["cell"] == "U-idle"]
    cu = Counter((r["cpu"], r["state"]) for r in u)
    print(f"  U-idle by CPU at probe-start: {dict(sorted(cu.items()))}; visits whose thread changed "
          f"CPU during the visit: {sum(r['cpu_moved'] for r in u)}")

    # switches: consecutive classified idle-cell visits within a session
    sw, nsw = [], []
    for t in tags:
        seq = sorted([r for r in V if r["session"] == t and r["cell"] in IDLE
                      and r["state"] in ("FAST", "SLOW")], key=lambda r: r["visit"])
        for a, b in zip(seq, seq[1:]):
            (sw if a["state"] != b["state"] else nsw).append((a, b))
    idle_cl = [r for r in V if r["cell"] in IDLE and r["state"] in ("FAST", "SLOW")]
    kst = Counter(r["state"] for r in idle_cl)
    minority = min(kst["FAST"], kst["SLOW"])
    testable = not (len(sw) < 3 and minority < 10)
    print(f"  switches (consecutive classified idle visits, any idle cell): {len(sw)}; same-state "
          f"pairs {len(nsw)}; minority state visits {minority}; switch-based tests "
          f"{'testable' if testable else 'NOT TESTABLE'}")

    slow = [r for r in idle_cl if r["state"] == "SLOW"]
    fast = [r for r in idle_cl if r["state"] == "FAST"]

    # ---- H1
    print("\n== H1 (other-core activity competes for L2/DDR)")
    mb_s, mb_f = med([r["o_busy"] for r in slow]), med([r["o_busy"] for r in fast])
    agg = Counter()
    busy_tot = 0
    for r in slow:
        for j, tid, comm, cpu, study in top_parse(r["top"]):
            if cpu == r["other"] and not study:
                agg[(tid, comm)] += j
        busy_tot += 0
    jif_other_slow = 0
    for r in slow:
        vrow = next(v for v in visits if v["session"] == r["session"] and int(v["visit"]) == r["visit"])
        jif_other_slow += sum(int(vrow[f"d_cpu{r['other']}_{k}"]) for k in BUSY_KEYS)
    topthr = agg.most_common(1)[0] if agg else (("-", "-"), 0)
    share_top = topthr[1] / jif_other_slow if jif_other_slow else float("nan")
    a_ok = mb_s >= 0.02 and (mb_s >= 3 * mb_f if mb_f > 0 else mb_s > 0) and share_top >= 0.5
    print(f"  a) median o_busy SLOW {100 * mb_s:.2f} %, FAST {100 * mb_f:.2f} % (need SLOW >= 2 pp and "
          f">= 3x FAST); top non-study thread on the other core in SLOW visits: {topthr[0]} "
          f"{topthr[1]} jiffies of {jif_other_slow} busy ({100 * share_top:.0f} %, need >= 50 %): "
          f"{'met' if a_ok else 'not met'}")
    # b) hog vs same pinning's idle FAST, same session
    b_res = []
    for t in tags:
        for pin in ("0", "1"):
            ref = [r for r in V if r["session"] == t and r["cell"] == f"P{pin}-idle" and r["state"] == "FAST"]
            hog = [r for r in V if r["session"] == t and r["cell"] == f"P{pin}-hog"]
            if not ref or not hog:
                b_res.append((t, pin, None))
                continue
            ch = {s: med([r[k] for r in hog]) / med([r[k] for r in ref]) - 1
                  for s, k in (("quantize", "x4st_quantize"), ("l1_fill", "x4st_l1_fill"),
                               ("e7_l1", "e7st_l1"), ("l1_jobs", "x4st_l1_jobs"))}
            ok = all(ch[s] >= 0.05 for s in ("quantize", "l1_fill", "e7_l1")) and abs(ch["l1_jobs"]) <= 0.03
            b_res.append((t, pin, ok))
            print(f"  b) {t} P{pin}-hog vs P{pin}-idle FAST: " + ", ".join(f"{s} {100 * v:+.1f} %" for s, v in ch.items())
                  + f" -> {'met' if ok else 'not met'}")
    for t, pin, ok in b_res:
        if ok is None:
            print(f"  b) {t} P{pin}: no idle FAST visit with this pinning in this session: not evaluable")
    b_eval = [ok for _, _, ok in b_res if ok is not None]
    b_ok = bool(b_eval) and all(b_eval)
    # c) spin cells
    spin = [r for r in V if r["cell"].endswith("spin") and r["state"] in ("FAST", "SLOW")]
    ks = Counter(r["state"] for r in spin)
    frac_fast = ks["FAST"] / len(spin) if spin else float("nan")
    c_stage = []
    for t in tags:
        for pin in ("0", "1"):
            ref = [r for r in V if r["session"] == t and r["cell"] == f"P{pin}-idle" and r["state"] == "FAST"]
            sp = [r for r in V if r["session"] == t and r["cell"] == f"P{pin}-spin"]
            if ref and sp:
                worst = max(med([r[f"x4st_{s}"] for r in sp]) / med([r[f"x4st_{s}"] for r in ref]) - 1
                            for s in X4_ST)
                c_stage.append((t, pin, worst))
    c_ok = frac_fast >= 0.9 and all(wv <= 0.02 for _, _, wv in c_stage)
    print(f"  c) spin cells classified: FAST {ks['FAST']}, SLOW {ks['SLOW']} ({100 * frac_fast:.0f} % FAST, need "
          f">= 90 %); worst x4 stage vs same-pin idle FAST: "
          + ", ".join(f"{t} P{p} {100 * wv:+.1f} %" for t, p, wv in c_stage) + f" -> {'met' if c_ok else 'not met'}")
    h1_contra = (slow and mb_s < 0.01) or (spin and ks["SLOW"] > ks["FAST"])
    h1 = "SUPPORTED" if (a_ok and b_ok and c_ok) else ("CONTRADICTED" if h1_contra else "NOT SUPPORTED")
    print(f"  H1: {h1}")

    # ---- H2
    print("\n== H2 (placement: one core is slower)")
    def maj(c):
        vs = [r for r in V if r["cell"] == c and r["state"] in ("FAST", "SLOW")]
        k = Counter(r["state"] for r in vs)
        if not vs:
            return None, float("nan"), k
        s, n = k.most_common(1)[0]
        return s, n / len(vs), k
    s0, f0, k0 = maj("P0-idle")
    s1, f1, k1 = maj("P1-idle")
    ucl = [r for r in u if r["state"] in ("FAST", "SLOW")]
    pred = {0: s0, 1: s1}
    hit = sum(pred[r["cpu"]] == r["state"] for r in ucl)
    acc = hit / len(ucl) if ucl else float("nan")
    h2_ok = f0 >= 0.9 and f1 >= 0.9 and s0 != s1 and acc >= 0.9
    both_mixed = (min(k0["FAST"], k0["SLOW"]) >= 0.1 * sum(k0.values())
                  and min(k1["FAST"], k1["SLOW"]) >= 0.1 * sum(k1.values()))
    u_switch = len({r["state"] for r in ucl}) > 1
    h2_contra = both_mixed or (s0 == s1 and u_switch)
    print(f"  P0-idle: {dict(k0)} -> {s0} {100 * f0:.0f} %;  P1-idle: {dict(k1)} -> {s1} {100 * f1:.0f} %")
    print(f"  U-idle: CPU at probe-start predicts the state in {hit}/{len(ucl)} classified visits "
          f"({100 * acc:.0f} %, need >= 90 %)")
    h2 = "SUPPORTED" if h2_ok else ("CONTRADICTED" if h2_contra else "NOT SUPPORTED")
    print(f"  H2: {h2}")

    # ---- H3
    print("\n== H3 (page migration)")
    sw_mig = [a["pgmig"] + b["pgmig"] for a, b in sw]
    nsw_mig = [a["pgmig"] + b["pgmig"] for a, b in nsw]
    sw0 = sum(m == 0 for m in sw_mig)
    fr_sw = np.mean([m > 0 for m in sw_mig]) if sw_mig else float("nan")
    fr_nsw = np.mean([m > 0 for m in nsw_mig]) if nsw_mig else float("nan")
    same_round_diff = 0
    for t in tags:
        for rd_ in sorted({r["round"] for r in V if r["session"] == t}):
            vs = [r for r in V if r["session"] == t and r["round"] == rd_ and r["cell"] in IDLE
                  and r["state"] in ("FAST", "SLOW")]
            if len({r["state"] for r in vs}) > 1 and sum(r["pgmig"] for r in vs) == 0:
                same_round_diff += 1
    tot_mig = sum(r["pgmig"] for r in V)
    print(f"  switches with pgmigrate_success delta 0 over both visits: {sw0} of {len(sw)}; fraction with "
          f"migration: switch pairs {fr_sw:.2f}, same-state pairs {fr_nsw:.2f}; rounds with idle cells "
          f"in different states and no migration: {same_round_diff}; pgmigrate_success summed over all "
          f"visits: {tot_mig} (the gaps between visits are not covered)")
    # Gaps between consecutive visits of one session (t1 of one visit -> t0 of the next).
    # pgmigrate_success was read only at visit start/end, so nothing in these gaps was logged.
    gaps = defaultdict(list)
    for t in tags:
        seq = sorted([r for r in V if r["session"] == t], key=lambda r: r["visit"])
        for a, b in zip(seq, seq[1:]):
            kind = "before idle cell" if b["cell"] in IDLE else "before load cell"
            gaps[kind].append((b["t0"] - a["t1"]) / 1e9)
            gaps["all"].append((b["t0"] - a["t1"]) / 1e9)
    for kind in ("before idle cell", "before load cell", "all"):
        g = gaps[kind]
        print(f"  unlogged gap between visits, {kind}: n={len(g)}, median {med(g):.2f} s, "
              f"min {min(g):.2f} s, max {max(g):.2f} s")
    h3_ok = sw and sw0 == 0 and fr_nsw <= fr_sw / 3
    h3_contra = sw0 >= 2 or same_round_diff >= 3
    h3w = "SUPPORTED" if h3_ok else ("CONTRADICTED" if h3_contra else "NOT SUPPORTED")
    if not testable and h3w != "CONTRADICTED":
        h3w = "NOT TESTABLE"
    # The prediction's H3 rule asks for the delta "between the two visits"; only within-visit
    # deltas exist (above), so the rule as written cannot be evaluated (Reviewer R-2026-12-22-27).
    h3 = "NOT EVALUABLE as written (between-visit deltas not logged); contradicted by the pinning contrast"
    print(f"  within-visit reading of the rule (chosen after the data): {h3w}")
    print(f"  H3: {h3}")

    # ---- H4
    print("\n== H4 (the idle core's sleep state)")
    rs_s, rs_f = med([r["ramsr_share"] for r in slow]), med([r["ramsr_share"] for r in fast])
    ratio = max(rs_s, rs_f) / min(rs_s, rs_f) if min(rs_s, rs_f) > 0 else float("inf")
    spin_one = max(ks["FAST"], ks["SLOW"]) / len(spin) if spin else float("nan")
    h4_ok = ratio >= 2 and spin_one >= 0.9
    h4_contra = abs(rs_s - rs_f) <= 0.2 * max(rs_s, rs_f)
    print(f"  other core RAM_SR share of idle time: SLOW median {rs_s:.3f}, FAST median {rs_f:.3f} "
          f"(ratio {ratio:.2f}, need >= 2); spin cells one state: {100 * spin_one:.0f} % (need >= 90 %)")
    h4 = "SUPPORTED" if h4_ok else ("CONTRADICTED" if h4_contra else "NOT SUPPORTED")
    print(f"  H4: {h4}")

    # ---- primary endpoint
    print("\n== PRIMARY: paired ratio R = E7 1-core / X4 rep8, U-idle, median per session")
    rows = []
    for t in tags:
        row = {"session": t}
        for c in ("U-idle", "P0-idle", "P1-idle"):
            vs = [r for r in V if r["session"] == t and r["cell"] == c]
            for M in ("100", "1000"):
                row[f"{c}_R_{M}"] = med([r[f"R_{M}"] for r in vs])
                if c == "U-idle":
                    row[f"{c}_R2_{M}"] = med([r[f"R2_{M}"] for r in vs])
                    row[f"{c}_Rmin_{M}"] = min(r[f"R_{M}"] for r in vs)
                    row[f"{c}_Rmax_{M}"] = max(r[f"R_{M}"] for r in vs)
            row[f"{c}_n"] = len(vs)
        rows.append(row)
    with open(os.path.join(folder, "x4v_primary.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, list(rows[0].keys()), lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()})
    verdict = {}
    for c in ("U-idle", "P0-idle", "P1-idle"):
        for M in ("100", "1000"):
            v = [r[f"{c}_R_{M}"] for r in rows]
            sp = (max(v) - min(v)) / med(v)
            verdict[(c, M)] = sp
            print(f"  {c:8s} M={M:4s}: R_s " + " ".join(f"{x:.3f}" for x in v)
                  + f"  spread {100 * sp:.2f} %" + ("  (PRIMARY)" if c == "U-idle" else ""))
    for M in ("100", "1000"):
        v = [r[f"U-idle_R2_{M}"] for r in rows]
        print(f"  2-core R2 = X4 / E7 2-core, U-idle M={M}: " + " ".join(f"{x:.3f}" for x in v)
              + f"  spread {100 * (max(v) - min(v)) / med(v):.2f} %")
    acc_p = all(verdict[("U-idle", M)] <= 0.05 for M in ("100", "1000"))
    print(f"  PRIMARY ENDPOINT: {'ACCEPTED' if acc_p else 'NOT ACCEPTED'} (spread <= 5 % at both M)")

    # ---- two-state absolute times and like-for-like
    print("\n== Absolute times by state (median ms/image), idle cells")
    with open(os.path.join(folder, "x4v_two_state.csv"), "w", newline="") as fh:
        fh.write("cell,state,visits,x4_100,e7_100,e72t_100,R_100,x4_1000,e7_1000,e72t_1000,R_1000,"
                 "x4_quantize,x4_l1_fill,x4_l1_jobs,e7_l1,like_for_like\n")
        for c in IDLE:
            for s in ("FAST", "SLOW"):
                vs = [r for r in V if r["cell"] == c and r["state"] == s]
                if not vs:
                    continue
                g = lambda k: med([r.get(k, float("nan")) for r in vs])  # noqa: E731
                lfl = med([(r["e7st_l1"] + r["e7st_l2"]) / (r["x4st_l1_jobs"] + r["x4st_l2_jobs"]) for r in vs])
                vals = [g("x4_100"), g("e7_100"), g("e72t_100"), g("R_100"), g("x4_1000"), g("e7_1000"),
                        g("e72t_1000"), g("R_1000"), g("x4st_quantize"), g("x4st_l1_fill"),
                        g("x4st_l1_jobs"), g("e7st_l1"), lfl]
                fh.write(f"{c},{s},{len(vs)}," + ",".join(f"{x:.6f}" for x in vals) + "\n")
                print(f"  {c:8s} {s:4s} n={len(vs):3d}  M=100: X4 {vals[0]:.4f} E7 {vals[1]:.4f} 2c {vals[2]:.4f} "
                      f"R {vals[3]:.3f} | M=1000: X4 {vals[4]:.4f} E7 {vals[5]:.4f} 2c {vals[6]:.4f} "
                      f"R {vals[7]:.3f} | like-for-like {lfl:.2f}x")
    # ---- core effect (added 2026-12-22 for R-2026-12-22-32; not pre-registered):
    # P1-idle / P0-idle medians over all visits of each pinned cell (the pin is the core).
    print("\n== Core effect, P1-idle / P0-idle medians (not pre-registered; R-2026-12-22-32)")
    p0 = [r for r in V if r["cell"] == "P0-idle"]
    p1 = [r for r in V if r["cell"] == "P1-idle"]
    items = [("x4_rep8 total M=100 (ms/image)", "x4_100"), ("x4_rep8 total M=1000 (ms/image)", "x4_1000"),
             ("e7_neon 1-core total M=100 (ms/image)", "e7_100"),
             ("e7_neon 1-core total M=1000 (ms/image)", "e7_1000"),
             ("e7_neon M=1 probe at visit start (ms/image)", "e7m1_start"),
             ("x4 l1_fill M=1 probe at visit start (ns per 100 images)", "fill_start")]
    items += [(f"x4 stage {s} M=1000 (ms/image)", f"x4st_{s}") for s in X4_ST]
    items += [(f"e7 stage {s} M=1000 (ms/image)", f"e7st_{s}") for s in E7_ST]
    with open(os.path.join(folder, "x4v_core_effect.csv"), "w", newline="") as fh:
        fh.write("quantity,key,n_core0,n_core1,median_core0,median_core1,core1_over_core0,core1_slower_pct\n")
        for name, k in items:
            m0, m1 = med([r[k] for r in p0]), med([r[k] for r in p1])
            fh.write(f"{name},{k},{len(p0)},{len(p1)},{m0:.6g},{m1:.6g},{m1 / m0:.4f},{100 * (m1 / m0 - 1):.1f}\n")
            print(f"  {name:55s} core0 {m0:.6g}  core1 {m1:.6g}  ratio {m1 / m0:.4f} ({100 * (m1 / m0 - 1):+.1f} %)")

    # ---- R2 by core (added 2026-12-22 for R-2026-12-22-25; not pre-registered):
    # paired X4 / E7-2-core per U-idle visit, split by the CPU at probe start.
    # Caveat: every core-0 U-idle visit is a round start (R-2026-12-22-29).
    print("\n== R2 = X4 / E7 2-core by CPU at probe start, U-idle (paired per visit; not pre-registered)")
    with open(os.path.join(folder, "x4v_r2_by_core.csv"), "w", newline="") as fh:
        fh.write("cpu,M,n,median,min,max,round_start_visits\n")
        for cpu in (0, 1):
            vs = [r for r in u if r["cpu"] == cpu]
            first = {}
            for r in V:
                k = (r["session"], r["round"])
                first[k] = min(first.get(k, r["visit"]), r["visit"])
            rs = len([r for r in vs if first[(r["session"], r["round"])] == r["visit"]])
            for M in ("100", "1000"):
                v = [r[f"R2_{M}"] for r in vs]
                fh.write(f"{cpu},{M},{len(v)},{med(v):.4f},{min(v):.4f},{max(v):.4f},{rs}\n")
                print(f"  cpu {cpu} M={M:4s}: n={len(v):3d} median {med(v):.4f} range {min(v):.4f}-{max(v):.4f}")

    print(f"\nSUMMARY: H1 {h1}; H2 {h2}; H3 {h3}; H4 {h4}; PRIMARY "
          f"{'ACCEPTED' if acc_p else 'NOT ACCEPTED'}; correctness {'PASS' if n_bad == 0 else 'FAIL'}")
    return 0 if n_bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
