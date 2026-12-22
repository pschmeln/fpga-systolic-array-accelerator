"""X5: per-core range for the older unpinned single-thread timings.

Reads the pinned re-runs pulled from the board into results/x5/raw/<item>_r<round>_c<core>/
and the committed runs of record (results/e5, x1a, x1b, e7), and writes
  results/x5/x5_runs.csv    one row per run and metric: median of the 7 timed repeats
  results/x5/x5_range.csv   per metric: old unpinned value, core 0 runs, core 1 runs,
                            core-1/core-0 ratio, range [min, max], inside or not
  results/x5/x5_checks.txt  correctness gates C1-C5 and expectations X1-X5
Rules: results/x5/prediction_2026-12-22.txt (committed before any X5 code or run).
Median = numpy median of ms_per_image over the non-warm-up repeats of a (M, mode),
the way every record was computed; the self-test below recomputes the records first.

usage (repo root): python python/x5_analyze.py
"""
import csv
import glob
import os
import re
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
X5 = os.path.join(RES, "x5")
RAW = os.path.join(X5, "raw")
MS = (1, 100, 1000)
SHA = "14c48cfdac2a5d3f"

# item -> (reps file, [(mode, metric label, claim)], fabric mode or None)
ITEMS = {
    "e5": ("e5_reps.csv", [("plain", "E3d driver end to end (plain)", "C33"),
                           ("timed", "E3d driver instrumented", "C34")], "timed"),
    "x1a": ("x1a_reps.csv", [("lean", "lean driver end to end", "C55"),
                             ("e5plain", "E3d driver, X1a session", "C54")], "lean_counted"),
    "x1b": ("x1b_reps.csv", [("x1b", "k-acc. driver end to end", "C64"),
                             ("x1a", "lean driver, X1b session (KT=1)", "C64")], "x1b_counted"),
    "e7": ("e7_reps.csv", [("scalar", "C scalar 1 thread", "C88"),
                           ("autovec", "C autovec 1 thread", "C88"),
                           ("neon", "C NEON 1 core (M=100/1000: cross-check only, cited per core from X4v)", "C81")],
           None),
}
RECORD_DIR = {"e5": "e5", "x1a": "x1a", "x1b": "x1b", "e7": "e7"}


def read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def medians(rows, mode, field="ms_per_image"):
    out = {}
    for M in MS:
        v = [float(r[field]) for r in rows
             if int(r["M"]) == M and r["mode"] == mode and int(r["warmup"]) == 0 and r[field] != ""]
        if v:
            out[M] = float(np.median(v))
    return out


def fabric_ms(rows, mode, minus_waits=False):
    """Array time per image from CYC_TOTAL (100 MHz); minus_waits: without the counted DMA waits."""
    out = {}
    for M in MS:
        v = [(float(r["fabric_cycles"]) - (float(r["in_wait_sum"]) + float(r["out_wait_sum"])
                                           if minus_waits else 0.0)) / float(r["images"]) / 1e5
             for r in rows
             if int(r["M"]) == M and r["mode"] == mode and int(r["warmup"]) == 0
             and r["fabric_cycles"] != ""]
        if v:
            out[M] = float(np.median(v))
    return out


def metrics_of(folder, item):
    """{(metric, M): value} for one run folder (or a record folder)."""
    reps_name, modes, fab = ITEMS[item]
    rows = read_csv(os.path.join(folder, reps_name))
    out = {}
    for mode, label, claim in modes:
        for M, v in medians(rows, mode).items():
            out[(f"{mode}", M)] = v
    if fab:
        for M, v in fabric_ms(rows, fab).items():
            out[("array (counters)", M)] = v
        for M, v in fabric_ms(rows, fab, True).items():
            out[("array (counters) minus waits", M)] = v
    if item == "e7":
        nrows = read_csv(os.path.join(folder, "e7_numpy_reps.csv"))
        for M, v in medians(nrows, "numpy_f32").items():
            out[("numpy_f32", M)] = v
    if item == "x1a":
        for r in read_csv(os.path.join(folder, "x1a_10k_runs.csv")):
            if r["run"] == "all10k_M1000":
                out[("all10k_M1000 lean", 1000)] = float(r["ms_per_image"])
    return out


def self_test():
    """The records, recomputed from the committed reps files, must give the printed values."""
    want = {("e5", "plain", 1): 1334.0408, ("e5", "plain", 100): 15.6169, ("e5", "plain", 1000): 3.0476,
            ("e5", "timed", 1000): 3.1794, ("e5", "array (counters)", 1000): 0.0322,
            ("x1a", "lean", 1): 11.4494, ("x1a", "lean", 1000): 0.4896, ("x1a", "e5plain", 1): 1301.6910,
            ("x1b", "x1b", 1): 3.976, ("x1b", "x1b", 100): 0.3171, ("x1b", "x1b", 1000): 0.3097,
            ("x1b", "x1a", 1): 11.4811, ("x1b", "array (counters)", 1): 0.1923,
            ("e7", "scalar", 1000): 0.3451, ("e7", "autovec", 1000): 0.3807,
            ("e7", "neon", 100): 0.0886, ("e7", "neon", 1000): 0.0883, ("e7", "numpy_f32", 1): 0.5484}
    bad = []
    rec = {it: metrics_of(os.path.join(RES, RECORD_DIR[it]), it) for it in ITEMS}
    for (it, m, M), w in want.items():
        got = rec[it][(m, M)]
        digits = len(str(w).split(".")[1])
        if round(got, digits) != w:
            bad.append(f"{it} {m} M={M}: {got} vs record {w}")
    return rec, bad


def check_run(folder, item, core):
    """Correctness gates C1-C5 for one run. Returns (list of failures, notes)."""
    tag = os.path.basename(folder)
    fails, notes = [], []
    log = open(os.path.join(folder, f"{tag}.txt"), errors="replace").read()
    # C5 exit status
    m = re.search(r"^EXIT (\d+)\s*$", log, re.M)
    if not m:
        fails.append("C5 no EXIT line")
    exit_rc = int(m.group(1)) if m else None
    # C3 md5 printed by the script = manifest
    man = {}
    for ln in open(os.path.join(ROOT, "sw", "x5_manifest.txt")):
        if ln.startswith("#") or not ln.strip():
            continue
        s, it, fn = ln.split()
        if it == item:
            man[fn] = s
    printed = dict((fn, s) for s, fn in re.findall(r"^md5 ([0-9a-f]{32})  (\S+)", log, re.M))
    for fn, s in man.items():
        if printed.get(fn, s) != s:
            fails.append(f"C3 md5 {fn}")
    if not printed:
        fails.append("C3 no md5 lines printed")
    # C4 placement
    psr = [ln.split() for ln in open(os.path.join(folder, f"psr_{tag}.txt")) if ln.strip()]
    off = [p for p in psr if int(p[3]) != core]
    if not psr or off:
        fails.append(f"C4 placement: {len(psr)} samples, {len(off)} off core {core}")
    notes.append(f"psr samples {len(psr)}, off the pinned core {core}: {len(off)}")
    # C1 every repeat bit-exact
    reps_name = ITEMS[item][0]
    rows = read_csv(os.path.join(folder, reps_name))
    if item == "e7":
        badr = [r for r in rows if int(r["mismatched_images"]) != 0]
    else:
        badr = [r for r in rows if r["bit_exact_images"] != r["images"]]
    if badr or not rows:
        fails.append(f"C1 {len(badr)} repeats not bit-exact (of {len(rows)})")
    notes.append(f"repeats bit-exact {len(rows) - len(badr)}/{len(rows)}")
    if item != "e7":
        cnt = [r for r in rows if r["fabric_cycles"] != ""]
        wr = [r for r in cnt if int(r["in_wait_sum"]) + int(r["out_wait_sum"]) > 0]
        notes.append(f"counted repeats with waits {len(wr)}/{len(cnt)}, IN_WAIT sum "
                     f"{sum(int(r['in_wait_sum']) for r in cnt)}, OUT_WAIT sum {sum(int(r['out_wait_sum']) for r in cnt)}")
    # C2 10,000 images
    if item == "e7":
        for r in read_csv(os.path.join(folder, "e7_10k.csv")):
            if int(r["mismatched_images"]) != 0 or int(r["correct"]) != 9801:
                fails.append(f"C2 e7 {r['variant']} M={r['M']}")
        notes.append("e7_10k: all variants 0 mismatched, 9801 correct" if not any(
            f.startswith("C2") for f in fails) else "e7_10k FAIL")
    elif item in ("x1a", "x1b"):
        for r in read_csv(os.path.join(folder, f"{item}_10k_runs.csv")):
            ok = (r["img_bit_exact"] == "10000/10000" and int(r["correct"]) == 9801
                  and r["scores_sha256_16"] == SHA)
            if not ok:
                fails.append(f"C2 {r['run']}")
            notes.append(f"{r['run']}: {r['img_bit_exact']} bit-exact, {r['correct']} correct, "
                         f"sha {r['scores_sha256_16']}, waits in/out {r['in_wait_sum']}/{r['out_wait_sum']}, "
                         f"script verdict {r['result']}")
    # the script's own verdict: a FAIL is allowed only if every failed check is a wait/cycle check
    res = re.search(r"^RESULT: (\w+)", log, re.M)
    verdict = res.group(1) if res else "none"
    cf = re.search(r"^checks failed: (\d+)(.*?)(?:end|$)", log, re.M)
    notes.append(f"script RESULT {verdict}, exit {exit_rc}, " + (f"checks failed: {cf.group(1)}{cf.group(2).rstrip()}" if cf else ""))
    if verdict != "PASS":
        waits_only = (not any(f.startswith(("C1", "C2")) for f in fails)) and _waits_only(folder, item, log)
        if waits_only:
            notes.append("script FAIL is wait/cycle-counter only, every image bit-exact: expectation finding")
        else:
            fails.append(f"script RESULT {verdict} not explained by wait counters")
    return fails, notes


def _waits_only(folder, item, log):
    """True if the run's failed checks are all wait / cycle-count checks."""
    if item == "e7":
        return False                    # E7's RESULT is correctness only
    if item in ("x1a", "x1b"):
        # "checks failed" counts every failed counted repeat (warm-up included) and every
        # non-PASS 10k row. Accept only if that count = (counted repeats whose cycles differ
        # from the model) + (non-PASS 10k rows), every such repeat has cycles = model + waits,
        # and every non-PASS 10k row has waits > 0 (images bit-exact is checked in C1/C2)
        runs = read_csv(os.path.join(folder, f"{item}_10k_runs.csv"))
        n10 = sum(1 for r in runs if r["result"] != "PASS")
        waits10 = all(int(r["in_wait_sum"]) + int(r["out_wait_sum"]) > 0
                      for r in runs if r["result"] != "PASS")
        rows = [r for r in read_csv(os.path.join(folder, f"{item}_reps.csv")) if r["fabric_cycles"] != ""]
        bad_cyc = [r for r in rows if r["fabric_cycles"] != r["predicted_cycles"]]
        ident = all(int(r["in_wait_sum"]) + int(r["out_wait_sum"]) ==
                    int(r["fabric_cycles"]) - int(r["predicted_cycles"]) for r in bad_cyc)
        cf = re.search(r"^checks failed: (\d+)", log, re.M)
        return bool(cf) and int(cf.group(1)) == n10 + len(bad_cyc) and waits10 and ident
    if item == "e5":
        rows = read_csv(os.path.join(folder, "e5_reps.csv"))
        bad_cyc = [r for r in rows if r["fabric_cycles"] != r["predicted_cycles"]]
        waits = all(int(r["in_wait_sum"]) + int(r["out_wait_sum"]) ==
                    int(r["fabric_cycles"]) - int(r["predicted_cycles"]) for r in bad_cyc)
        return bool(bad_cyc) and waits
    return False


def main():
    rec, bad = self_test()
    out = []
    out.append("X5 checks (python/x5_analyze.py)")
    out.append("self-test, records recomputed from committed reps: " + ("PASS" if not bad else "FAIL " + "; ".join(bad)))
    runs = {}
    allfails = []
    for folder in sorted(glob.glob(os.path.join(RAW, "*_r[12]_c[01]"))):
        tag = os.path.basename(folder)
        item, r, c = re.match(r"(\w+?)_r(\d)_c(\d)$", tag).groups()
        fails, notes = check_run(folder, item, int(c))
        allfails += [f"{tag}: {f}" for f in fails]
        out.append(f"{tag}: {'PASS' if not fails else 'FAIL ' + '; '.join(fails)}")
        out += ["   " + n for n in notes]
        runs[(item, int(r), int(c))] = metrics_of(folder, item)
    if bad:
        allfails.append("self-test")
    nruns = len(runs)
    out.append(f"runs found: {nruns} (design: 16)")
    if nruns != 16:
        allfails.append(f"{nruns} runs, not 16")

    # per-run table
    with open(os.path.join(X5, "x5_runs.csv"), "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["item", "round", "core", "metric", "M", "median_ms_per_image"])
        for (item, r, c), mets in sorted(runs.items()):
            for (m, M), v in sorted(mets.items(), key=lambda kv: (kv[0][0], kv[0][1])):
                w.writerow([item, r, c, m, M, f"{v:.6f}"])

    # range table
    rows = []
    exp_fail = []
    claim = {(it, mode): cl for it, (_, modes, _) in ITEMS.items() for mode, _, cl in modes}
    claim.update({("e5", "array (counters)"): "C35", ("x1b", "array (counters)"): "C69",
                  ("x1a", "array (counters)"): "-", ("e7", "numpy_f32"): "C92",
                  ("e5", "array (counters) minus waits"): "-", ("x1a", "array (counters) minus waits"): "-",
                  ("x1b", "array (counters) minus waits"): "-",
                  ("x1a", "all10k_M1000 lean"): "-"})
    for item in ITEMS:
        keys = sorted(rec[item].keys(), key=lambda k: (k[0], k[1]))
        for key in keys:
            m, M = key
            c0 = [runs[(item, r, 0)][key] for r in (1, 2) if (item, r, 0) in runs and key in runs[(item, r, 0)]]
            c1 = [runs[(item, r, 1)][key] for r in (1, 2) if (item, r, 1) in runs and key in runs[(item, r, 1)]]
            if not c0 or not c1:
                continue
            old = rec[item][key]
            allv = c0 + c1
            lo, hi = min(allv), max(allv)
            ratio = np.mean(c1) / np.mean(c0)
            inside = lo <= old <= hi
            outside_pct = 0.0 if inside else ((old - hi) / hi * 100 if old > hi else (old - lo) / lo * 100)
            wc0 = abs(c0[0] - c0[1]) / np.mean(c0) * 100 if len(c0) == 2 else float("nan")
            wc1 = abs(c1[0] - c1[1]) / np.mean(c1) * 100 if len(c1) == 2 else float("nan")
            rows.append([item, claim.get((item, m), ""), m, M, old] + c0 + c1 +
                        [ratio, lo, hi, "yes" if inside else "no", outside_pct, wc0, wc1])
    hdr = ["item", "claim", "metric", "M", "old_unpinned", "core0_r1", "core0_r2", "core1_r1", "core1_r2",
           "ratio_core1_over_core0", "range_lo", "range_hi", "old_inside", "old_outside_pct",
           "within_core0_diff_pct", "within_core1_diff_pct"]
    with open(os.path.join(X5, "x5_range.csv"), "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(hdr)
        for r in rows:
            w.writerow([x if isinstance(x, str) or isinstance(x, int) else f"{x:.6f}" for x in r])

    # expectations
    out.append("")
    out.append("EXPECTATIONS (prediction section 3)")
    x1 = [r for r in rows if not r[2].startswith("array")]
    x1bad = [f"{r[0]} {r[2]} M={r[3]} {r[9]:.4f}" for r in x1 if not (1.00 <= r[9] <= 1.12)]
    out.append(f"X1 core-1/core-0 ratio in [1.00, 1.12] on every CPU-timed metric: "
               f"{'PASS' if not x1bad else 'FAIL'} ({len(x1) - len(x1bad)}/{len(x1)})" +
               (" outside: " + "; ".join(x1bad) if x1bad else ""))
    ratios = sorted(r[9] for r in x1)
    out.append(f"   ratios: min {ratios[0]:.4f}, median {np.median(ratios):.4f}, max {ratios[-1]:.4f}")
    fab = [r for r in rows if r[2] == "array (counters) minus waits"]
    x2bad = [f"{r[0]} M={r[3]}" for r in fab if r[10] != r[11]]
    out.append(f"X2 array time without counted waits identical on both cores: {'PASS' if not x2bad else 'FAIL'} "
               f"({len(fab) - len(x2bad)}/{len(fab)})" + (" differ: " + "; ".join(x2bad) if x2bad else ""))
    x3bad = [f"{r[0]} {r[2]} M={r[3]} c0 {r[14]:.2f} c1 {r[15]:.2f}" for r in rows
             if r[14] > 3 or r[15] > 3]
    out.append(f"X3 within-core run-to-run <= 3 %: {'PASS' if not x3bad else 'FAIL'} "
               f"({len(rows) - len(x3bad)}/{len(rows)})" + (" over: " + "; ".join(x3bad) if x3bad else ""))
    outs = [f"{r[0]} {r[2]} M={r[3]} {r[13]:+.2f} %" for r in rows if r[12] == "no"]
    out.append(f"X4 old values inside their range: {len(rows) - len(outs)}/{len(rows)}; outside: " +
               ("; ".join(outs) if outs else "none"))
    # split (R-2026-12-22-34): the fabric cycle-count rows cannot fall outside, so count CPU-timed rows alone
    cpu = [r for r in rows if not r[2].startswith("array")]
    fabr = [r for r in rows if r[2].startswith("array")]
    cpu_in = sum(1 for r in cpu if r[12] == "yes")
    cpu_2 = sum(1 for r in cpu if abs(r[13]) <= 2)
    fab_in = sum(1 for r in fabr if r[12] == "yes")
    out.append(f"   CPU-timed old values inside their per-core range: {cpu_in}/{len(cpu)}; "
               f"inside or within 2 %: {cpu_2}/{len(cpu)}")
    out.append(f"   fabric cycle-count rows (identical on both cores by construction, not evidence): "
               f"{fab_in}/{len(fabr)} inside")
    grp_rule = [r for r in rows if r[0] in ("x1a", "x1b") or (r[0] == "e7" and r[2] in ("scalar", "autovec")) or
                (r[0] == "e7" and r[2] == "neon" and r[3] == 1)]
    gbad = [f"{r[0]} {r[2]} M={r[3]} {r[13]:+.2f} %" for r in grp_rule if abs(r[13]) > 2]
    out.append(f"   X4 rule (X1a, X1b, E7 scalar/autovec/NEON M=1 inside or within 2 %): "
               f"{'PASS' if not gbad else 'FAIL'}" + (" -> " + "; ".join(gbad) if gbad else ""))
    e5o = [r for r in rows if r[0] == "e5" and r[2] in ("plain", "timed") and abs(r[13]) > 2]
    out.append(f"   X4 rule (E5: at least one of 6 outside by > 2 %): {'PASS' if e5o else 'FAIL'} ({len(e5o)} of 6)")
    # X5 cross-check with X4v
    x4v = {r["cell"]: r for r in read_csv(os.path.join(RES, "x4v", "x4v_two_state.csv"))}
    xs = []
    for M in (100, 1000):
        for c, cell in ((0, "P0-idle"), (1, "P1-idle")):
            mine = [runs[("e7", r, c)][("neon", M)] for r in (1, 2) if ("e7", r, c) in runs]
            ref = float(x4v[cell][f"e7_{M}"])
            d = (np.mean(mine) / ref - 1) * 100 if mine else float("nan")
            xs.append((M, c, np.mean(mine) if mine else float("nan"), ref, d))
    x5bad = [x for x in xs if not abs(x[4]) <= 3]
    out.append("X5 E7 NEON (e7_cpu.py pinned) vs X4v per core within 3 %: " + ("PASS" if not x5bad else "FAIL") +
               " | " + "; ".join(f"M={M} core {c}: {a:.5f} vs X4v {b:.5f} ({d:+.2f} %)" for M, c, a, b, d in xs))
    out.append("")
    out.append("CORRECTNESS: " + ("PASS (all runs)" if not allfails else "FAIL: " + "; ".join(allfails)))
    txt = "\n".join(out) + "\n"
    open(os.path.join(X5, "x5_checks.txt"), "w", newline="\n").write(txt)
    print(txt)
    return 0 if not allfails else 3


if __name__ == "__main__":
    sys.exit(main())
