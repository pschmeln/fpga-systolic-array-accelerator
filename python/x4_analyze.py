"""X4 analysis (PC): tables and verdicts from the board CSVs in results/x4/.

Reads   results/x4/x4_reps_<tag>.csv, x4_e7_standalone_<tag>.csv, x4_gates_<tag>.csv,
        x4_10k_runs_<tag>.csv (tag = record, and r1 if it exists)
Writes  results/x4/x4_summary_<tag>.csv   every mode x M: median, min, max, Q1, Q3, IQR %,
                                          all 7 values (S3), stage medians
        results/x4/x4_checks_<tag>.csv    every AFTER check of the addendum and every
                                          expectation X1-X7 of the prediction, PASS/FAIL
        results/x4/x4_compare_<tag>.csv   X4 vs E7 (1 and 2 cores) and vs X1b, ratios
        results/x4/x4_r1_compare.csv      run of record vs R1 (only if R1 exists)
Run:    python python/x4_analyze.py
All criteria are the ones written in results/x4/prediction_2026-12-19.txt and
results/x4/prediction_addendum_2026-12-22.txt before any measurement.
"""
import csv
import os
import sys

import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RES = os.path.join(REPO, "results", "x4")
STAGES = ("quantize", "l1_fill", "l1_jobs", "l1_read", "l1_post", "l2_fill", "l2_jobs",
          "l2_read", "l2_post")
E7_STAGES = ("quantize", "l1", "l1_post", "l2", "l2_post")
MS = (1, 100, 1000)
FCLK_HZ = 100e6
# records (results/e7/e7_summary.csv, results/x1b/x1b_before_after.csv), ms/image
E7_REC = {"e7_neon": {1: 0.1134, 100: 0.0886, 1000: 0.0883}, "e7_neon2t": {100: 0.0448, 1000: 0.0416}}
X1B_REC = {1: 3.976, 100: 0.3171, 1000: 0.3097}
# prediction_2026-12-19.txt, PER STAGE table: rep8 1 core (point, lo, hi) and share
PRED_REP8 = {1: (0.265, 0.22, 0.33), 100: (0.051, 0.042, 0.068), 1000: (0.050, 0.040, 0.065)}
PRED_SHARE = {1: (1.8, 1.0, 4.3), 100: (0.059, 0.048, 0.090), 1000: (0.044, 0.036, 0.058)}


def rd(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def num(v):
    return float(v) if v not in ("", None) else None


def iqr_stats(v):
    v = np.asarray(v, float)
    q1, q3 = np.percentile(v, 25), np.percentile(v, 75)
    return dict(median=float(np.median(v)), min=float(v.min()), max=float(v.max()), q1=float(q1),
                q3=float(q3), iqr_pct=float(100 * (q3 - q1) / np.median(v)), n=len(v))


class Run:
    def __init__(self, tag):
        self.tag = tag
        self.rows = [r for r in rd(os.path.join(RES, f"x4_reps_{tag}.csv"))]
        self.timed = [r for r in self.rows if r["warmup"] == "0"]
        self.modes = sorted({r["mode"] for r in self.rows})

    def series(self, mode, M, field="ms_per_image"):
        """timed repeats in repeat order -> list of float"""
        rs = sorted((r for r in self.timed if r["mode"] == mode and int(r["M"]) == M),
                    key=lambda r: int(r["rep"]))
        return [float(r[field]) / (int(r["images"]) * 1e6 if field.endswith("_ns") else 1) for r in rs]

    def med(self, mode, M, field="ms_per_image"):
        s = self.series(mode, M, field)
        return float(np.median(s)) if s else None

    def by_rep(self, mode, M):
        return {int(r["rep"]): float(r["ms_per_image"]) for r in self.timed
                if r["mode"] == mode and int(r["M"]) == M}


def pairwise(run, a, b, M):
    """S2: A faster than B? -> (verdict, wins of A, pairs, median A, median B)"""
    A, B = run.by_rep(a, M), run.by_rep(b, M)
    reps = sorted(set(A) & set(B))
    wins = sum(A[r] < B[r] for r in reps)
    ma, mb = float(np.median([A[r] for r in reps])), float(np.median([B[r] for r in reps]))
    if wins >= len(reps) - 1 and ma < mb:
        v = "A faster"
    elif len(reps) - wins >= len(reps) - 1 and ma > mb:
        v = "A slower"
    else:
        v = "not distinguishable"
    return v, wins, len(reps), ma, mb


def e7_standalone(tag):
    p = os.path.join(RES, f"x4_e7_standalone_{tag}.csv")
    out = {}
    for r in rd(p):
        out.setdefault((r["half"], r["mode"], int(r["M"])), []).append(float(r["ms_per_image"]))
    return out


def analyze(tag):
    run = Run(tag)
    checks, summary, compare = [], [], []

    def chk(cid, kind, ok, detail):
        checks.append((cid, kind, "PASS" if ok else ("FAIL" if ok is False else str(ok)), detail))

    # ---- S3 summary --------------------------------------------------------------
    for M in MS:
        for mode in run.modes:
            s = run.series(mode, M)
            if not s:
                continue
            st = iqr_stats(s)
            out = [f"rep{i + 1}={v:.6f}" for i, v in enumerate(s) if v > st["q3"] + 1.5 * (st["q3"] - st["q1"])]
            row = dict(M=M, item=mode, **{k: st[k] for k in ("median", "min", "max", "q1", "q3", "iqr_pct", "n")},
                       values=" ".join(f"{v:.6f}" for v in s), outliers=" ".join(out))
            summary.append(row)
        for mode in ("x4_rep8_timed", "x4_share_timed"):
            for sname in STAGES:
                s = run.series(mode, M, f"st_{sname}_ns")
                if s:
                    st = iqr_stats(s)
                    summary.append(dict(M=M, item=f"{mode}:{sname}", **{k: st[k] for k in
                                   ("median", "min", "max", "q1", "q3", "iqr_pct", "n")},
                                   values=" ".join(f"{v:.6f}" for v in s), outliers=""))
        for sname in E7_STAGES:
            s = run.series("e7_neon_timed", M, f"e7st_{sname}_ns")
            if s:
                st = iqr_stats(s)
                summary.append(dict(M=M, item=f"e7_neon_timed:{sname}", **{k: st[k] for k in
                               ("median", "min", "max", "q1", "q3", "iqr_pct", "n")},
                               values=" ".join(f"{v:.6f}" for v in s), outliers=""))
        # array time from the counted rows: CYC sum / 100 MHz per image
        for lay in ("rep8", "share"):
            rs = [r for r in run.timed if r["mode"] == f"x4_{lay}_counted" and int(r["M"]) == M]
            if rs:
                v = [float(r["cyc_sum"]) / FCLK_HZ * 1e3 / int(r["images"]) for r in rs]
                st = iqr_stats(v)
                summary.append(dict(M=M, item=f"x4_{lay}:array_counters", **{k: st[k] for k in
                               ("median", "min", "max", "q1", "q3", "iqr_pct", "n")},
                               values=" ".join(f"{x:.6f}" for x in v), outliers=""))
    outl = [f"M={r['M']} {r['item']}: {r['outliers']}" for r in summary if r["outliers"]]
    chk("S3", "AFTER", True, "all 7 values, min, max, IQR in x4_summary; outliers > Q3+1.5 IQR: "
        + ("; ".join(outl) if outl else "none"))

    # ---- E1 / E2 -------------------------------------------------------------------
    sa = e7_standalone(tag)
    e1_rows = []
    best = {}
    for mode, smode in (("e7_neon", "neon"), ("e7_neon2t", "neon2t")):
        for M in MS:
            lib = run.med(mode, M)
            pre, post = sa.get(("pre", smode, M)), sa.get(("post", smode, M))
            if lib is None or not pre or not post:
                continue
            stand = (np.median(pre) + np.median(post)) / 2
            dev = lib / stand - 1
            e1_rows.append((mode, M, lib, float(np.median(pre)), float(np.median(post)), dev))
            best[(mode, M)] = min(lib, stand)
    e1_ok = all(abs(r[5]) <= 0.02 for r in e1_rows)
    chk("E1", "AFTER", e1_ok, "; ".join(f"{m} M={M}: in-library {lib:.4f} vs standalone pre {p:.4f} / "
                                        f"post {q:.4f} ({100 * dv:+.1f} %)" for m, M, lib, p, q, dv in e1_rows)
        + "; ratios below use the FASTER of the two (addendum E1, CHANGED)")
    e2 = []
    for M in MS:
        a = run.med("x4_rep8_timed", M, "st_quantize_ns")
        b = run.med("e7_neon_timed", M, "e7st_quantize_ns")
        e2.append((M, a, b, a / b - 1))
    chk("E2", "AFTER", all(abs(x[3]) <= 0.05 for x in e2),
        "; ".join(f"M={M}: X4 quantize {a:.5f} vs E7 {b:.5f} ms/image ({100 * dv:+.1f} %)" for M, a, b, dv in e2))

    # ---- S1 --------------------------------------------------------------------------
    s1a, s1b = [], []
    for M in MS:
        for mode in run.modes:
            rs = [r for r in run.timed if r["mode"] == mode and int(r["M"]) == M]
            if not rs:
                continue
            k = int(rs[0]["k_modes"])
            first = [float(r["ms_per_image"]) for r in rs if int(r["pos"]) == 0]
            last = [float(r["ms_per_image"]) for r in rs if int(r["pos"]) == k - 1]
            h1 = [float(r["ms_per_image"]) for r in rs if int(r["pos"]) < k / 2]
            h2 = [float(r["ms_per_image"]) for r in rs if int(r["pos"]) >= k / 2]
            if first and last:
                d = np.median(first) / np.median(last) - 1
                s1a.append((M, mode, d))
            if h1 and h2:
                d = np.median(h1) / np.median(h2) - 1
                s1b.append((M, mode, d, len(h1), len(h2)))
    worst_a = max(s1a, key=lambda x: abs(x[2])) if s1a else None
    worst_b = max(s1b, key=lambda x: abs(x[2]))
    ok_a = all(abs(x[2]) <= 0.03 for x in s1a)
    ok_b = all(abs(x[2]) <= 0.03 for x in s1b)
    chk("S1a", "AFTER", ok_a, f"{len(s1a)} mode/M with both a first and a last occurrence; worst "
        + (f"M={worst_a[0]} {worst_a[1]} {100 * worst_a[2]:+.1f} %" if worst_a else "n/a")
        + "; over 3 %: " + (", ".join(f"M={m} {md} {100 * d:+.1f} %" for m, md, d in s1a if abs(d) > 0.03) or "none"))
    chk("S1b", "AFTER", ok_b, f"first half vs second half of the order, every mode/M; worst M={worst_b[0]} "
        f"{worst_b[1]} {100 * worst_b[2]:+.1f} %; over 3 %: "
        + (", ".join(f"M={m} {md} {100 * d:+.1f} % ({a}/{b} reps)" for m, md, d, a, b in s1b if abs(d) > 0.03) or "none"))

    # ---- W1, W2, instrumentation, F3, counted ---------------------------------------------
    w1bad = []
    for r in run.rows:
        if not (r["mode"].startswith("x4_") or r["mode"].startswith("e7_")):
            continue
        c, p = float(r["c_total_ns"]), float(r["py_wall_ns"])
        lim = 0.10 if int(r["M"]) == 1 else 0.02
        if not (c <= p and (p - c) / p < lim):
            w1bad.append(f"M={r['M']} {r['mode']} rep {r['rep']}: C {c / 1e6:.3f} ms, Python {p / 1e6:.3f} ms "
                         f"({100 * (p - c) / p:.2f} %)")
    worst = max(((float(r["py_wall_ns"]) - float(r["c_total_ns"])) / float(r["py_wall_ns"]), r["M"], r["mode"])
                for r in run.rows if r["mode"].startswith(("x4_", "e7_")) and int(r["M"]) >= 100)
    chk("W1", "AFTER", not w1bad, f"{sum(1 for r in run.rows if r['mode'].startswith(('x4_', 'e7_')))} calls; "
        f"largest gap at M>=100: {100 * worst[0]:.2f} % (M={worst[1]} {worst[2]})"
        + ("; FAILS: " + "; ".join(w1bad[:8]) if w1bad else ""))
    w2bad, w2txt = [], []
    for r in run.rows:
        if r["mode"].endswith("_timed") and r["mode"].startswith("x4_"):
            c = float(r["c_total_ns"])
            ssum = sum(float(r[f"st_{s}_ns"]) for s in STAGES)
            res = (c - ssum) / c
            if not (0 <= res < 0.03):
                w2bad.append(f"M={r['M']} {r['mode']} rep {r['rep']}: residual {100 * res:.2f} %")
    for M in MS:
        for lay in ("rep8", "share"):
            p_ = run.med(f"x4_{lay}", M)
            w2txt.append(f"M={M} {lay}: timed {100 * (run.med(f'x4_{lay}_timed', M) / p_ - 1):+.1f} %, "
                         f"counted {100 * (run.med(f'x4_{lay}_counted', M) / p_ - 1):+.1f} %")
    chk("W2", "AFTER", not w2bad, "timed residual in [0, 3 %) on every timed call"
        + ("; FAILS: " + "; ".join(w2bad[:8]) if w2bad else "") + "; instrumentation cost vs plain: " + "; ".join(w2txt))
    f3 = [r for r in run.rows if r["mode"] in ("x4_rep8", "x4_share")]
    f3bad = [f"M={r['M']} {r['mode']} rep {r['rep']} cyc {r['f3_cyc']} inw {r['f3_inw']}" for r in f3 if r["f3_ok"] != "1"]
    shw = sorted({int(r["f3_inw"]) for r in f3 if r["mode"] == "x4_share"})
    chk("F3", "AFTER", not f3bad, f"{len(f3)} plain calls: rep8 CYC_TOTAL = formula, share CYC_ADV = 8(M+14) + identity; "
        f"polls >= 10 x batches; share IN_WAIT of the last L2 job: {shw[:6]}{'...' if len(shw) > 6 else ''}"
        + ("; FAILS: " + "; ".join(f3bad[:6]) if f3bad else ""))
    cnt = [r for r in run.rows if r["mode"].endswith("_counted")]
    chk("C3/N15/K1 (timing run)", "AFTER", all(r["counted_ok"] == "1" for r in cnt),
        f"{len(cnt)} counted calls, {sum(int(r['jobs']) for r in cnt)} jobs, every job checked; share probes "
        f"{sum(int(r['probe_runs']) for r in cnt)} run, {sum(int(r['probe_bad']) for r in cnt)} wrong")

    # ---- expectations of the prediction -----------------------------------------------
    for M in MS:
        m = run.med("x4_rep8", M)
        pt, lo, hi = PRED_REP8[M]
        chk(f"X1 M={M}", "EXPECT", lo <= m <= hi, f"x4_rep8 {m:.4f} ms/image vs predicted ~{pt} ({lo}-{hi})")
    for M in MS:
        v, w, n, a, b = pairwise(run, "x4_rep8", "e7_neon", M)
        want = "A slower" if M == 1 else "A faster"
        chk(f"X2 M={M}", "EXPECT", v == want, f"x4_rep8 vs e7_neon (in-library): {v} ({w}/{n} reps faster), "
            f"medians {a:.4f} vs {b:.4f}; wanted {want}")
    for mode, rec in (("e7_neon", E7_REC["e7_neon"]), ("e7_neon2t", E7_REC["e7_neon2t"]), ("x1b", X1B_REC)):
        for M, rv in rec.items():
            m = run.med(mode, M)
            note = " (M = 1 record used n = 10 images; here n = 100, S4)" if M == 1 else ""
            chk(f"X3 {mode} M={M}", "EXPECT", abs(m / rv - 1) <= 0.05,
                f"{m:.4f} vs record {rv} ({100 * (m / rv - 1):+.1f} %){note}")
    rep8c = [r for r in run.rows if r["mode"] == "x4_rep8_counted"]
    w = sum(int(r["inw_sum"]) + int(r["outw_sum"]) for r in rep8c)
    chk("X4 (waits, timing run)", "EXPECT", w == 0, f"rep8 counted: IN_WAIT + OUT_WAIT summed over "
        f"{sum(int(r['jobs']) for r in rep8c)} jobs = {w}")
    for M in MS:
        v, wn, n, a, b = pairwise(run, "x4_share", "x4_rep8", M)
        want = "A faster" if M == 1000 else "A slower"
        chk(f"X5 M={M}", "EXPECT", v == want, f"share vs rep8: {v} ({wn}/{n} reps faster), medians {a:.4f} vs {b:.4f}; "
            f"wanted {want}")
    for M in (100, 1000):
        v, wn, n, a, b_ = pairwise(run, "x4_rep8", "e7_neon2t", M)
        chk(f"S2 X4 1 core vs E7 2 cores M={M}", "AFTER", True, f"x4_rep8 vs e7_neon2t (in-library): {v} "
            f"({wn}/{n} reps faster), medians {a:.4f} vs {b_:.4f}")
    e2c = best[("e7_neon2t", 1000)]
    m = run.med("x4_rep8", 1000)
    chk("X6", "EXPECT", abs(m / e2c - 1) <= 0.25, f"x4_rep8 {m:.4f} vs E7 2 cores {e2c:.4f} (faster of in-library "
        f"and standalone): {100 * (m / e2c - 1):+.1f} %")
    # X7 / T2
    neon_mm = run.med("e7_neon_timed", 1000, "e7st_l1_ns") + run.med("e7_neon_timed", 1000, "e7st_l2_ns")
    arr = [r for r in summary if r["M"] == 1000 and r["item"] == "x4_rep8:array_counters"][0]["median"]
    jobs = run.med("x4_rep8_timed", 1000, "st_l1_jobs_ns") + run.med("x4_rep8_timed", 1000, "st_l2_jobs_ns")
    chk("X7 (a) counters", "EXPECT", 6 <= neon_mm / arr <= 8, f"NEON L1+L2 matmul stages {neon_mm:.5f} ms/image "
        f"vs array counters {arr:.5f} -> {neon_mm / arr:.2f}x (predicted 6-8x)")
    chk("T2 (b) wall", "AFTER", True, f"NEON L1+L2 matmul stages {neon_mm:.5f} vs X4 l1_jobs + l2_jobs wall "
        f"{jobs:.5f} ms/image -> {neon_mm / jobs:.2f}x. Boundaries: (a) array busy cycles only, no DMA set-up, "
        "no fill, no read-out; (b) from the first register write of a layer to the end of its last S2MM poll, "
        "incl. job control and DMA streaming, no fill/read-out. Any like-for-like claim uses (b).")

    # ---- comparison table -------------------------------------------------------------
    for M in MS:
        x4r, x4s = run.med("x4_rep8", M), run.med("x4_share", M)
        e1 = best.get(("e7_neon", M), run.med("e7_neon", M))
        e2_ = best.get(("e7_neon2t", M))
        x1b = run.med("x1b", M)
        compare.append(dict(M=M, x4_rep8=x4r, x4_share=x4s, e7_neon_1core=e1, e7_neon_2core=e2_ or "",
                            x1b_python=x1b, x4_rep8_vs_e7_1core=e1 / x4r,
                            x4_rep8_vs_e7_2core=(e2_ / x4r) if e2_ else "",
                            x4_vs_x1b=x1b / x4r, best_x4=min(x4r, x4s),
                            pred_rep8=PRED_REP8[M][0], pred_share=PRED_SHARE[M][0]))
    return run, checks, summary, compare


def write(tag, checks, summary, compare):
    with open(os.path.join(RES, f"x4_summary_{tag}.csv"), "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["M", "item", "median_ms_per_image", "min", "max", "q1", "q3", "iqr_pct", "n", "values", "outliers"])
        for r in summary:
            w.writerow([r["M"], r["item"]] + [f"{r[k]:.6f}" for k in ("median", "min", "max", "q1", "q3")]
                       + [f"{r['iqr_pct']:.2f}", r["n"], r["values"], r["outliers"]])
    with open(os.path.join(RES, f"x4_checks_{tag}.csv"), "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["check", "kind", "result", "detail"])
        w.writerows(checks)
    with open(os.path.join(RES, f"x4_compare_{tag}.csv"), "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        keys = list(compare[0])
        w.writerow(keys)
        for r in compare:
            w.writerow([f"{r[k]:.6f}" if isinstance(r[k], float) else r[k] for k in keys])


def r1_compare(rec, r1, ck_rec, ck_r1, comp=None):
    rows, ok = [], True
    for M in MS:
        for mode in rec.modes:
            a, b = rec.series(mode, M), r1.series(mode, M)
            if not a or not b:
                continue
            sa, sb = iqr_stats(a), iqr_stats(b)
            d = sb["median"] / sa["median"] - 1
            # Addendum R1: within 5 %, OR within "the larger of the two runs' IQR-based ranges".
            # Fixed 2026-12-22 (found when R1 was evaluated): the first version used the UNION of
            # the two ranges, which always holds both medians (each run's median lies in its own
            # range), so the alternative could never fail. Now: the wider of the two ranges, and
            # both medians must lie inside it. Stricter than the union, never looser.
            ra = (sa["q1"] - 1.5 * (sa["q3"] - sa["q1"]), sa["q3"] + 1.5 * (sa["q3"] - sa["q1"]))
            rb = (sb["q1"] - 1.5 * (sb["q3"] - sb["q1"]), sb["q3"] + 1.5 * (sb["q3"] - sb["q1"]))
            lo, hi = ra if ra[1] - ra[0] >= rb[1] - rb[0] else rb
            in5 = abs(d) <= 0.05
            in_iqr = lo <= sb["median"] <= hi and lo <= sa["median"] <= hi
            inside = in5 or in_iqr
            ok &= inside
            rows.append((M, mode, sa["median"], sb["median"], 100 * d, "yes" if in5 else "no",
                         f"[{lo:.6f}, {hi:.6f}]", "yes" if in_iqr else "no", "PASS" if inside else "FAIL"))
    vr = {c[0]: c[2] for c in ck_rec if c[1] == "EXPECT"}
    v1 = {c[0]: c[2] for c in ck_r1 if c[1] == "EXPECT"}
    same = [k for k in vr if vr[k] == v1.get(k)]
    diff = [f"{k}: {vr[k]} -> {v1.get(k)}" for k in vr if vr[k] != v1.get(k)]
    with open(os.path.join(RES, "x4_r1_compare.csv"), "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["M", "mode", "median_record", "median_r1", "diff_pct", "within_5pct",
                    "wider_iqr_range", "both_in_range", "verdict"])
        w.writerows([(m, md, f"{a:.6f}", f"{b:.6f}", f"{d:+.2f}", p5, rg, pi, s)
                     for m, md, a, b, d, p5, rg, pi, s in rows])
        w.writerow([])
        w.writerow(["expectation verdicts equal", len(same), "differ", "; ".join(diff) or "none"])
        if comp is not None:
            # Addendum R1, FAIL clause: the paper gets the SLOWER X4 number and the FASTER E7
            # number of the two runs (E7 = the faster of in-library and standalone, per run).
            w.writerow([])
            w.writerow(["M", "x4_rep8_slower_of_two", "e7_neon_1core_faster_of_two",
                        "e7_neon_2core_faster_of_two", "x4_vs_e7_1core", "x4_vs_e7_2core"])
            for ca, cb in zip(*comp):
                x4 = max(ca["x4_rep8"], cb["x4_rep8"])
                e1 = min(ca["e7_neon_1core"], cb["e7_neon_1core"])
                e2 = (min(ca["e7_neon_2core"], cb["e7_neon_2core"])
                      if isinstance(ca["e7_neon_2core"], float) else None)
                w.writerow([ca["M"], f"{x4:.6f}", f"{e1:.6f}", "" if e2 is None else f"{e2:.6f}",
                            f"{e1 / x4:.4f}", "" if e2 is None else f"{e2 / x4:.4f}"])
    return ok and not diff, rows, diff


def main():
    out = {}
    for tag in ("record", "r1"):
        if os.path.exists(os.path.join(RES, f"x4_reps_{tag}.csv")):
            run, checks, summary, compare = analyze(tag)
            write(tag, checks, summary, compare)
            out[tag] = (run, checks, compare)
            print(f"== {tag}")
            for c in checks:
                print(f"  {c[2]:<5} {c[1]:<6} {c[0]}: {c[3]}")
            for r in compare:
                print("  " + ", ".join(f"{k} {v:.4f}" if isinstance(v, float) else f"{k} {v}" for k, v in r.items()))
    if "r1" in out:
        ok, rows, diff = r1_compare(out["record"][0], out["r1"][0], out["record"][1], out["r1"][1],
                                    (out["record"][2], out["r1"][2]))
        print(f"== R1: {'PASS' if ok else 'FAIL'}; verdict changes: {diff or 'none'}")
        for r in rows:
            if r[8] != "PASS":
                print(f"  outside: M={r[0]} {r[1]} {r[2]:.4f} -> {r[3]:.4f} ({r[4]:+.1f} %; "
                      f"wider IQR range {r[6]})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
