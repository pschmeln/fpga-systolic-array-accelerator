"""E6 analysis: the parameter rules (pilot) and the verdicts (main session), exactly as
fixed in results/e6/prediction_2026-12-23.txt, sections 3, 5, 7 and 8, with the additions
of results/e6/analysis_addendum_2026-12-23.txt (A1-A5) and analysis_addendum_2026-12-24.txt
(A6-A14; A10, the tail guard, is NOT in the code yet). Committed before the first reading.
NumPy only.

  python python/e6_analyze.py selftest
        made-up data with known answers: must give WINS, LOSES, UNRESOLVED, no verdict,
        drop only the pairs of a void slot, reject misread frames, and so on
  python python/e6_analyze.py pilot <dir>
        <dir>: segments.csv (board), display.csv (PC display log), clock.csv,
        readings.csv, clip.csv  ->  e6_pilot_rules.txt with T_u, q, filter, settling, windows, P6
  python python/e6_analyze.py main <dir>
        <dir>: slots.csv, idles.csv (board), display.csv, clock.csv, readings.csv,
        rules.json (q_W, sync)  ->  e6_slots.csv, e6_summary.csv, e6_pairs.csv, e6_analysis.txt
  python python/e6_analyze.py simulate
        how often the pilot rules stop a good and a lagging meter (made-up data)

readings.csv (about 1 frame per second) and clip.csv (every frame): columns
  video  file name
  pts_s  the frame's own time stamp in the video file, seconds (A4; never number / 30)
  V, A   volts and amps as shown
  Wa, Wb watts from reader A and reader B
  Weye   watts read by eye, only where the readers disagree or the frame was rejected (else
         empty); "x" = looked at by eye, not readable
readings.csv holds the first frame at or after each whole second of pts_s (A13, first_per_second).
clock.csv: video, pts_s, pc_unix_s = frames in which the filmed PC clock was read; at least one
in every tenth of every video (A8). It ties the video time stamps to the PC clock.
Every absolute value is as displayed by a meter without a specification ("uncalibrated").
"""
import csv
import json
import math
import os
import sys
import tempfile

import numpy as np

T95 = {3: 4.303 / math.sqrt(3), 4: 3.182 / 2}      # section 8: factor on sd
PAIRS = [("X1000", "T1000"), ("X1000", "N1000"), ("X1", "N1")]
STEPS = [("K1000", "L1000"), ("X1000", "K1000")]
FOUR = ["X1000", "N1000", "T1000", "X1", "N1", "K1000", "L1000", "SHAM"]
MIN_FRAC = 0.80
FLOOR_W = 0.005
BUSY_MAX = 0.03            # A3, A5: a core that should be idle
WANDER_W = 0.020           # A2: no single change may miss by more, whatever the cause
CONCLUSIVE = 0.10          # A1: P6 limit / known answer
SETTLE = (10, 15, 20, 25, 30)
CLOCKS = 10                # A8: clock readings per video, one in each equal part
STEP_S, STEP_FRAC = 2.0, 0.25      # A8: a load change is seen within 2 s; moved by > 25 % of the step
MIN_CHANGES = 10           # A3, A8: of the 14 load changes
PRED_T_US = {"X1000": 46.6, "N1000": 79.5, "T1000": 40.8, "X1": 290.0, "N1": 96.0,
             "K1000": 310.0, "L1000": 492.0}
PRED_DP = {"N1000": (0.20, 0.50), "N1": (0.20, 0.50), "T1000": (0.40, 0.90), "X1000": (0.25, 0.60),
           "X1": (0.25, 0.65), "K1000": (0.20, 0.55), "L1000": (0.20, 0.55), "SHAM": (-0.01, 0.01)}
PRED_VERDICT = {("X1000", "T1000"): ("LOSES", "WINS"), ("X1000", "N1000"): ("WINS", "WINS"),
                ("X1", "N1"): ("LOSES", "LOSES")}   # (E_tot, E_net)


# ------------------------------------------------------------------- input
def rows(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return math.nan


def line_fit(p):
    """points (x, y) of two clocks -> function x -> y (offset and rate), largest residual"""
    p = np.asarray(p, float)
    x0 = p[0, 0]
    d = p[:, 1] - p[:, 0]
    if len(p) >= 3 and np.ptp(p[:, 0]) > 60:
        k, c = np.polyfit(p[:, 0] - x0, d, 1)
    else:
        k, c = 0.0, float(np.median(d))
    worst = float(np.abs(d - (c + k * (p[:, 0] - x0))).max())
    return lambda t: t + c + k * (t - x0), worst


def clock_fit(display):
    """display.csv rows -> function PC unix time -> board monotonic time"""
    p = [[float(r["pc_unix_s"]), float(r["board_mono_s"])] for r in display if r["board_mono_s"]]
    if not p:
        raise SystemExit("display log holds no board times")
    return line_fit(p)


def video_fit(clock):
    """A4. clock.csv rows -> {video: function time stamp -> PC unix time}, largest residual"""
    pts = {}
    for r in clock:
        pts.setdefault(r["video"], []).append([float(r["pts_s"]), float(r["pc_unix_s"])])
    fits = {v: line_fit(p) for v, p in pts.items()}
    worst = max((w for _, w in fits.values()), default=math.inf)
    if worst > 0.5:
        raise SystemExit(f"clock.csv: video and PC clock disagree by {worst:.2f} s (> 0.5): a misread clock?")
    return {v: f for v, (f, _) in fits.items()}, worst


def clock_spread(clock, readings):
    """A8: each of 10 equal parts of the read part of every video holds a clock reading"""
    for v in sorted({r["video"] for r in readings}):
        p = np.array([float(r["pts_s"]) for r in readings if r["video"] == v])
        c = np.array([float(r["pts_s"]) for r in clock if r["video"] == v])
        lo, hi = p.min(), p.max()
        c = c[(c >= lo - 1) & (c <= hi + 1)]
        part = np.clip(np.floor((c - lo) / max(hi - lo, 1e-9) * CLOCKS), 0, CLOCKS - 1)
        empty = sorted(set(range(CLOCKS)) - set(part.astype(int)))
        if empty:
            raise SystemExit(f"clock.csv: {v}: no clock reading in " + ", ".join(
                f"{lo + (hi - lo) * k / CLOCKS:.0f}-{lo + (hi - lo) * (k + 1) / CLOCKS:.0f} s" for k in empty))


def first_per_second(pts):
    """A13: indices of the frames to read, the first at or after each whole second"""
    pts = np.asarray(pts, float)
    i = np.searchsorted(pts, np.arange(math.ceil(pts[0]), math.floor(pts[-1]) + 1))
    return np.unique(i[i < len(pts)])


def one_per_second(readings):
    """A13: refuses two readings in one whole second. -> latest reading after its whole second"""
    late = 0.0
    for v in {r["video"] for r in readings}:
        p = np.array([float(r["pts_s"]) for r in readings if r["video"] == v])
        if len(np.unique(np.floor(p))) < len(p):
            raise SystemExit(f"readings.csv: {v}: more than one reading in a whole second")
        late = max(late, float((p - np.floor(p)).max()))
    return late


def load_readings(rs, to_board, to_pc):
    a = {k: np.array([num(r.get(k)) for r in rs]) for k in ("pts_s", "V", "A", "Wa", "Wb", "Weye")}
    if not np.isfinite(a["pts_s"]).all():
        raise SystemExit("a frame has no video time stamp (pts_s)")          # A4
    for r in rs:
        if r["video"] not in to_pc:
            raise SystemExit(f"clock.csv has no clock reading for video {r['video']}")
    a["eye"] = np.array([bool(str(r.get("Weye") or "").strip()) for r in rs])     # A7: looked at by eye
    a["t_pc"] = np.array([to_pc[r["video"]](x) for r, x in zip(rs, a["pts_s"])])
    a["t"] = to_board(a["t_pc"])
    return a


def accept(a, sync):
    """Rule P2. -> (W, accepted). The two readers agree, or the eye reading decides."""
    W = np.where(np.isfinite(a["Weye"]), a["Weye"], np.where(a["Wa"] == a["Wb"], a["Wa"], np.nan))
    with np.errstate(invalid="ignore", divide="ignore"):
        e = np.abs(W - a["V"] * a["A"]) / W
        ok = np.isfinite(W) & np.isfinite(e)
        ok &= (e <= 0.0002) if sync else ((a["V"] > 11) & (a["V"] < 13) & (e <= 0.10))
    return W, ok


def window(t, W, ok, w0, w1):
    """-> (mean, accepted, expected at 1 per s, readable)"""
    m = (t >= w0) & (t < w1) & ok
    n, want = int(m.sum()), w1 - w0
    secs = len(np.unique(np.floor(t[m] - w0)))      # seconds that hold an accepted frame
    good = secs >= MIN_FRAC * want - 1e-9
    return (float(W[m].mean()) if n else math.nan), secs, want, good


def too_busy(used, b0, b1):
    """A3, A5: which cores that should be idle were over 3 % busy. used: cores the load runs on"""
    return ", ".join(f"core {c} {100 * b:.1f} % busy" for c, b in ((0, b0), (1, b1))
                     if c not in used and not b <= BUSY_MAX)


# ------------------------------------------------------------ the decision rule
def verdict(ea, eb, qa, qb, B, dp_bad=False):
    """ea, eb: energies of array and CPU per complete round. Section 8."""
    n = len(ea)
    if n < 3:
        return dict(n=n, verdict="NO VERDICT", ratio=math.nan, lo=math.nan, hi=math.nan, h=math.nan)
    if dp_bad:
        return dict(n=n, verdict="UNRESOLVED", ratio=math.nan, lo=math.nan, hi=math.nan, h=math.nan)
    r = np.log(np.asarray(ea) / np.asarray(eb))
    m, s = float(r.mean()), float(r.std(ddof=1))
    h = T95[n] * s + B * math.sqrt(1 / qa**2 + 1 / qb**2)
    v = "WINS" if m + h < 0 else "LOSES" if m - h > 0 else "UNRESOLVED"
    return dict(n=n, verdict=v, ratio=math.exp(m), lo=math.exp(m - h), hi=math.exp(m + h), h=h)


def analyze(slots, idles, rd, q_w, sync):
    """slots, idles: rows of the board's CSVs. -> dict of results"""
    W, ok = accept(rd, sync)
    t = rd["t"]
    idl = []
    for i in idles:
        mean, n, want, good = window(t, W, ok, float(i["w0_s"]), float(i["w1_s"]))
        idl.append(dict(idle=int(i["idle"]), block=int(i["block"]), W=mean, frames=n, want=want,
                        readable=good, busy0=float(i["busy0"]), busy1=float(i["busy1"])))
    out = []
    for s in slots:
        P, n, want, good = window(t, W, ok, float(s["w0_s"]), float(s["w1_s"]))
        a, b = idl[int(s["idle_before"])], idl[int(s["idle_after"])]
        assert a["idle"] == int(s["idle_before"]) and a["block"] == b["block"]
        why = s["void_why"]
        for nm, g in (("active", good), ("idle before", a["readable"]), ("idle after", b["readable"])):
            if not g:
                why = (why + "; " if why else "") + nm + " window not readable"
        used = () if s["cond"] == "SHAM" else tuple(int(c) for c in s["cores"].split("+"))
        for nm, u, x in (("active", used, s), ("idle before", (), a), ("idle after", (), b)):
            bz = too_busy(u, float(x["busy0"]), float(x["busy1"]))              # A5
            if bz:
                why = (why + "; " if why else "") + f"{nm}: {bz}"
        dP = P - (a["W"] + b["W"]) / 2
        tu = float(s["t_img_us"])
        out.append(dict(slot=s["slot"], round=int(s["round"]), cond=s["cond"], spare=int(s["spare"]),
                        frames=n, want=want, P_act=P, idle_before=a["W"], idle_after=b["W"], dP=dP,
                        t_us=tu, E_net_uJ=dP * tu, E_tot_uJ=P * tu, valid=int(not why), why=why,
                        busy0=float(s["busy0"]), busy1=float(s["busy1"]), cores=s["cores"]))
    # the valid slot of each (round, condition); a spare takes the place of a void slot
    use = {}
    for s in out:
        if s["valid"]:
            use.setdefault((s["round"], s["cond"]), s)
    four = {c: [use[(r, c)] for r in (1, 2, 3, 4) if (r, c) in use] for c in FOUR}
    sham = [s["dP"] for s in four["SHAM"]]
    B = max(abs(float(np.mean(sham))), q_w, FLOOR_W) if len(sham) >= 3 else math.nan
    pairs = []
    for kind, lst in (("pair", PAIRS), ("step", STEPS)):
        for a, b in lst:
            rr = [r for r in (1, 2, 3, 4) if (r, a) in use and (r, b) in use]
            A, C = [use[(r, a)] for r in rr], [use[(r, b)] for r in rr]
            for metric, e, q in (("E_tot", "E_tot_uJ", "P_act"), ("E_net", "E_net_uJ", "dP")):
                bad = metric == "E_net" and any(x["dP"] <= 0 for x in A + C)
                if not math.isfinite(B):
                    v = dict(n=len(rr), verdict="NO VERDICT", ratio=math.nan, lo=math.nan,
                             hi=math.nan, h=math.nan)
                else:
                    v = verdict([x[e] for x in A], [x[e] for x in C],
                                np.mean([x[q] for x in A]) if A else math.nan,
                                np.mean([x[q] for x in C]) if C else math.nan, B, bad)
                if kind == "step":
                    v["verdict"] = {"WINS": "LOWER", "LOSES": "HIGHER"}.get(v["verdict"], v["verdict"])
                pairs.append(dict(kind=kind, a=a, b=b, metric=metric, rounds=" ".join(map(str, rr)), **v))
    # free null test: every idle window against its two neighbours of the same block
    nul = [idl[k]["W"] - (idl[k - 1]["W"] + idl[k + 1]["W"]) / 2 for k in range(1, len(idl) - 1)
           if idl[k - 1]["block"] == idl[k]["block"] == idl[k + 1]["block"]
           and all(idl[j]["readable"] for j in (k - 1, k, k + 1))]
    return dict(slots=out, idles=idl, four=four, B=B, sham=sham, pairs=pairs, null=nul)


def headline(pairs):
    """The unqualified sentence of section 8, or the reason why it is not allowed."""
    v = [p["verdict"] for p in pairs if p["kind"] == "pair" and p["a"] == "X1000"]
    if len(v) == 4 and all(x == "WINS" for x in v):
        return "allowed: the array uses less energy at batch 1000"
    if len(v) == 4 and all(x == "LOSES" for x in v):
        return "allowed: the array uses more energy at batch 1000"
    return "NOT allowed without naming the metric and the core count"


def expectations(R):
    f, out = R["four"], []

    def add(n, ok, d):
        out.append(f"  {n:4s} {'PASS' if ok else 'FAIL'}  {d}")
    if R["sham"]:
        m = float(np.mean(R["sham"]))
        add("X1", abs(m) <= 0.010, f"mean SHAM dP {1e3 * m:+.1f} mW (<= 10)")
    val = [s for s in R["slots"] if s["valid"]]
    if val:
        d = max(abs(s["idle_before"] - s["idle_after"]) for s in val)
        add("X2", d <= 0.020, f"largest idle before/after difference {1e3 * d:.1f} mW (<= 20)")
    w = [i["W"] for i in R["idles"] if i["readable"]]
    if w:
        add("X3", max(w) - min(w) <= 0.060, f"range of all idle windows {1e3 * (max(w) - min(w)):.1f} mW (<= 60)")
    for c in FOUR:
        if len(f[c]) >= 3:
            sd = float(np.std([s["dP"] for s in f[c]], ddof=1))
            add("X4", sd <= 0.010, f"{c}: sd of dP {1e3 * sd:.1f} mW (<= 10)")
    for c, p in PRED_T_US.items():
        if f[c]:
            r = float(np.mean([s["t_us"] for s in f[c]])) / p - 1
            lo, hi = (-0.08, 0.08) if c in ("X1", "N1") else (-0.02, 0.05)
            add("X5", lo <= r <= hi, f"{c}: time {100 * r:+.1f} % against the prediction")
    for c, (lo, hi) in PRED_DP.items():
        if f[c]:
            m = float(np.mean([s["dP"] for s in f[c]]))
            add("X6", lo <= m <= hi, f"{c}: dP {m:.4f} W, predicted {lo} to {hi}")
    # over all slots, void ones too: A5 voids what this expectation is there to show
    one = [s["busy1"] if s["cores"] == "0" else s["busy0"] for s in R["slots"]
           if s["cores"] in ("0", "1") and s["cond"] != "SHAM"]
    ib = [max(i["busy0"], i["busy1"]) for i in R["idles"]] + \
         [max(s["busy0"], s["busy1"]) for s in R["slots"] if s["cond"] == "SHAM"]
    if one and ib:
        add("X7", max(one) < 0.03 and max(ib) < 0.03,
            f"other core at most {100 * max(one):.1f} % busy, idle at most {100 * max(ib):.1f} % (< 3)")
    for (a, b), want in PRED_VERDICT.items():
        got = tuple(next(p["verdict"] for p in R["pairs"] if (p["a"], p["b"], p["metric"]) == (a, b, m))
                    for m in ("E_tot", "E_net"))
        add("X8", got == want, f"{a} vs {b}: E_tot {got[0]} (predicted {want[0]}), E_net {got[1]} ({want[1]})")
    if R["null"]:
        m = float(np.mean(R["null"]))
        add("X9", abs(m) <= 0.005, f"idle against its neighbours: mean {1e3 * m:+.1f} mW, sd "
            f"{1e3 * float(np.std(R['null'])):.1f} mW, n = {len(R['null'])}")
    return out


TAIL_NOTE = "Absolute dP and E_net may be too small by about the share of a slow meter tail that the pilot cannot see (A9)."


def report(R, extra=()):
    L = ["E6 analysis. Power is as displayed by a meter without a specification (uncalibrated).", TAIL_NOTE, *extra,
         "TAIL GUARD (addendum A10) IS NOT IN THE CODE YET: no verdict below is final.", ""]
    L.append(f"B = {1e3 * R['B']:.2f} mW from {len(R['sham'])} valid SHAM slots: "
             + " ".join(f"{1e3 * x:+.1f}" for x in R["sham"]) + " mW")
    bad = [s for s in R["slots"] if not s["valid"]]
    L.append("void slots: " + ("none" if not bad else "; ".join(f"{s['slot']} ({s['why']})" for s in bad)))
    L += ["", "cond      n   P_act W    dP W      t us/img   E_tot uJ   E_net uJ   (mean of the valid rounds, "
              "+- 95 % of the mean)"]
    for c in FOUR:
        f = R["four"][c]
        if not f:
            L.append(f"{c:8s}  0")
            continue
        k = T95.get(len(f))
        cell = []
        for q, d in (("P_act", 4), ("dP", 4), ("t_us", 2), ("E_tot_uJ", 1), ("E_net_uJ", 1)):
            v = [s[q] for s in f]
            hw = k * float(np.std(v, ddof=1)) if k else math.nan
            cell.append(f"{np.mean(v):.{d}f}+-{hw:.{d}f}")
        L.append(f"{c:8s}  {len(f)}  " + "  ".join(cell))
    for s in R["slots"]:
        if s["cond"].endswith("c1"):
            L.append(f"{s['cond']:8s}  1  {s['P_act']:.4f}  {s['dP']:.4f}  {s['t_us']:.2f}  {s['E_tot_uJ']:.1f}  "
                     f"{s['E_net_uJ']:.1f}   one run, descriptive only")
    L += ["", "array / CPU (total-board first; both metrics always together)"]
    for p in R["pairs"]:
        L.append(f"  {p['a']:6s}/ {p['b']:6s} {p['metric']}  n={p['n']}  {p['ratio']:.3f} "
                 f"[{p['lo']:.3f}, {p['hi']:.3f}]  {p['verdict']}")
    L += ["", "Unqualified sentence: " + headline(R["pairs"]), "", "EXPECTATIONS (a FAIL is a finding, nothing is loosened)"]
    return "\n".join(L + expectations(R)) + "\n"


def write_csv(path, rs):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, rs[0].keys(), lineterminator="\n")
        w.writeheader()
        w.writerows({k: (f"{v:.6f}" if isinstance(v, float) else v) for k, v in r.items()} for r in rs)


# ----------------------------------------------------------------- pilot rules
def time_check(segs, t, W, ok, end, skip):
    """A8. -> {change: seconds from the board's log to the step seen in the readings}. The step is
    seen at the first of 3 consecutive accepted readings that moved by > 25 % of it (inf: never)."""
    out = {}
    for i in range(1, len(segs)):
        if skip[i] or skip[i - 1]:
            continue
        t0, t1 = segs[i][1:3]
        m = (t >= t0 - 20) & (t < t1) & ok
        step = end[i] - end[i - 1]
        mv = (W[m] - end[i - 1]) * step > STEP_FRAC * step * step
        k = np.flatnonzero(mv[:-2] & mv[1:-1] & mv[2:]) if len(mv) > 2 else []
        out[i] = round(float(t[m][k[0]] - t0), 2) if len(k) else math.inf
    return out


def pilot_rules(segs, rd, clip):
    """Rules P1-P4 and P6 with A1-A3, A6-A9 and A11. segs: (kind, t0, t1, duty, busy0, busy1), board
    time. Ends early, without any P3 or P6 value, if frames must first be read by eye (A7) or
    the time check fails (A8)."""
    R, stop, repeat, eye = {}, [], [], []
    used = {"idle": (), "T": (0, 1)}                   # S and D: core 0
    flag = [too_busy(used.get(s[0], (0,)), s[4], s[5]) for s in segs]
    tc, W = clip["t"], np.where(np.isfinite(clip["Weye"]), clip["Weye"],
                                np.where(clip["Wa"] == clip["Wb"], clip["Wa"], np.nan))
    g = np.isfinite(W)
    tc, W, V, A = tc[g], W[g], clip["V"][g], clip["A"][g]
    if len(tc) < 2 or tc[-1] - tc[0] < 30:
        stop.append("the clip is shorter than 30 s")
    ch = np.flatnonzero(np.diff(W) != 0) + 1
    R["T_u_s"] = float(np.median(np.diff(tc[ch]))) if len(ch) > 1 else math.inf
    R["q_W"] = float(np.round(np.abs(np.diff(W)[ch - 1]).min(), 6)) if len(ch) else math.inf
    same = np.zeros(len(W), bool)                      # equal to the frame before and after
    if len(W) > 2:
        eq = (np.diff(W) == 0) & (np.diff(V) == 0) & (np.diff(A) == 0)
        same[1:-1] = eq[:-1] & eq[1:]
    e = np.abs(W - V * A) / W
    R["sync_frac"] = float((e[same] <= 0.0002).mean()) if same.any() else 0.0
    R["sync"] = R["sync_frac"] >= 0.99
    up10 = lambda x: 10 * math.ceil(x / 10 - 1e-9) if math.isfinite(x) else math.inf  # noqa: E731
    R["act_win_s"], R["idle_win_s"] = up10(max(60, 30 * R["T_u_s"])), up10(max(40, 20 * R["T_u_s"]))
    if R["act_win_s"] > 120:
        stop.append("P4: the active window would be longer than 120 s")
    R["P3"], R["P6"], R["repeat"], R["stop"], R["eye_first"] = "not evaluated", [], repeat, stop, eye
    Wr, ok = accept(rd, R["sync"])
    t = rd["t"]

    def mean(a, b):
        m = (t >= a) & (t < b) & ok
        return float(Wr[m].mean()) if m.any() else math.nan

    def untried(a, b):
        return int(((t >= a) & (t < b) & ~ok & ~rd["eye"]).sum())
    k0, a0, b0 = segs[0][:3]
    assert k0 == "idle"
    first = [(x, x + 20) for x in np.arange(a0, b0 - 19.9, 20)]
    # A7: every window that P3 or P6 can use, for every candidate settling time
    unread, unread_end = [], []
    for i, (kind, a, b, *_) in enumerate(segs):
        win = [(b - 20, b)] + [(a + s, b) for s in SETTLE] + (first if i == 0 else [(a + s, a + s + 20) for s in SETTLE])
        bad = [w for w in win if not window(t, Wr, ok, *w)[3]]
        unread.append(bool(bad))
        unread_end.append((b - 20, b) in bad)
        n = max((untried(*w) for w in bad), default=0)
        if n:
            eye.append(f"segment {i} {kind}: {len(bad)} windows under 80 %, {n} rejected frames not yet read by eye")
        if bad:
            flag[i] += ("; " if flag[i] else "") + f"{len(bad)} windows under 80 % readable"
    R["flagged"] = [f"segment {i} {segs[i][0]}: {f}" for i, f in enumerate(flag) if f]
    if eye:
        return R
    # A8
    end = [mean(b - 20, b) for _, _, b, *_ in segs]
    R["step_seen_s"] = seen = time_check(segs, t, Wr, ok, end, unread)
    late = [i for i, x in seen.items() if not abs(x) <= STEP_S]
    R["time_check"] = f"FAIL at load changes {late}" if late else f"pass, {len(seen)} of {len(segs) - 1} load changes"
    if late:
        eye += [f"load change {i}: {n} rejected frames near it not yet read by eye" for i in late
                if (n := untried(segs[i][1] - STEP_S, segs[i][1] + 5))]
        return R
    if len(seen) < MIN_CHANGES:
        repeat.append(f"time check: only {len(seen)} of {len(segs) - 1} load changes can be checked (10 needed)")
        return R
    n20 = float(np.std([mean(*w) for w in first], ddof=1))
    R["tol_W"] = tol = min(WANDER_W, max(FLOOR_W, R["q_W"], 0.0 if flag[0] else 3 * n20))         # A6
    # P3: one settling time that fits EVERY change; flagged segments are left out (A3)
    use = [i for i in range(1, len(segs)) if not flag[i]]
    miss = {s: np.array([mean(segs[i][1] + s, segs[i][1] + s + 20) - end[i] for i in use]) for s in SETTLE}
    step = np.array([math.nan if unread_end[i - 1] else end[i] - end[i - 1] for i in use])          # A7
    R["P3_worst_miss_W"] = {s: round(float(np.abs(m).max()), 5) if len(m) else math.nan for s, m in miss.items()}
    settle = 30
    if len(use) < MIN_CHANGES:
        R["P3"] = "not decided"
        repeat.append(f"P3: only {len(use)} of {len(segs) - 1} load changes are undisturbed (10 needed)")
    elif (fit := [s for s in SETTLE if (np.abs(miss[s]) <= tol).all()]):
        R["P3"], settle = "no lag found that this test can see (one time fits every change)", fit[0]
    else:
        # A2: a lagging meter misses towards the level BEFORE the change, in proportion to the
        # step; drift does not know the direction of the step.
        lag = {}
        for s in SETTLE:
            lag[s] = max(abs(float(-(miss[s][m] * step[m]).sum() / (step[m] ** 2).sum())) if m.any() else math.inf
                         for m in (step > 0, step < 0)) * float(np.nanmax(np.abs(step)))
        R["P3_lag_W"] = {s: round(x, 5) for s, x in lag.items()}
        if any(lag[s] <= tol and np.abs(miss[s]).max() <= WANDER_W for s in SETTLE) and \
                np.abs(miss[settle]).max() <= WANDER_W:                                 # A11, A6: 30 s
            R["P3"] = "slow drift or a small slow tail, not distinguished (A2): go on, stated as a limitation"
        else:
            R["P3"] = "lag or a large disturbance"
            stop.append("P3: no settling time up to 30 s fits, and slow drift does not explain it (A2). Next (A12): "
                        "a new pilot with 30 s settling and longer loads; the rules are not relaxed")
    R["settle_s"] = settle
    P = [mean(a + settle, b) for _, a, b, *_ in segs]
    dp = [(s[0], P[i] - (P[i - 1] + P[i + 1]) / 2, s[3], not any(flag[i - 1:i + 2])) for i, s in enumerate(segs)
          if s[0] != "idle" and i + 1 < len(segs)]
    R["dP_W"] = [(k, round(x, 5), d, "used" if c else "disturbed, not used") for k, x, d, c in dp]
    S = [x for k, x, _, c in dp if k == "S" and c]
    if len(S) < 3:
        repeat.append(f"P6: only {len(S)} undisturbed one-core loads (3 needed)")
        return R
    sd = float(np.std(S, ddof=1))
    R["sd_S_W"] = sd
    if not sd <= 0.020:
        stop.append(f"P6: sd of the one-core dPs is {1e3 * sd:.1f} mW (> 20)")
    lim = max(R["q_W"], FLOOR_W) + {4: 2.24, 3: 2.31}[len(S)] * sd      # 2 x sqrt(1 + 1/n)
    for k, x, d, clean in dp:
        if not k.startswith("D"):
            continue
        if not clean:
            R["P6"].append(f"{k}: inconclusive (disturbed segment, not used)")
            continue
        known = d * float(np.mean(S))
        m = x - known
        if not abs(m) <= lim:
            res = "MISSED"
            stop.append(f"P6: {k} misses its known answer by {1e3 * m:+.1f} mW (limit {1e3 * lim:.1f})")
        else:                                                                  # A1
            res = "passed" if lim <= CONCLUSIVE * known else "inconclusive (limit over 10 % of the known answer)"
        R["P6"].append(f"{k}: miss {1e3 * m:+.1f} +- {1e3 * lim:.1f} mW = {100 * m / known:+.1f} +- "
                       f"{100 * lim / abs(known):.1f} % of {1e3 * known:.1f} mW: {res}")
    return R


def decision(R):
    if R["eye_first"]:
        return "NONE YET: read the rejected frames of the windows in eye_first by eye, then run again (A7)"
    if R.get("time_check", "").startswith("FAIL"):
        return "TIME CHECK FAILED: P3 and P6 are not evaluated (A8)"
    return "STOP and redesign" if R["stop"] else "REPEAT the pilot (disturbed)" if R["repeat"] else "go on"


# ------------------------------------------------------------------- self-test
def fake_readings(tr, rng, noise, blocks, phase=0.3):
    """1 frame per s over [t0, t1); tr(t) = true power. Displayed like the meter does."""
    t = np.arange(blocks[0], blocks[1], 1.0) + phase
    W = np.array([tr(x) for x in t]) + rng.normal(0, noise, len(t))
    A = np.round(W / 12.05, 5)
    V = np.full(len(t), 12.05)
    W = np.round(V * A, 5)
    n = np.full(len(t), np.nan)
    return dict(t=t, t_pc=t + 1000, V=V, A=A, Wa=W.copy(), Wb=W.copy(), Weye=n, eye=np.zeros(len(t), bool))


R1 = ["X1000", "N1000", "SHAM", "X1", "N1", "T1000", "K1000", "L1000"]
R3 = ["N1000", "X1000", "L1000", "N1", "SHAM", "K1000", "X1", "T1000"]


def fake_session(dp, tus, seed=1, noise=0.004, scatter=0.003, drift=0.0, void=(), spare=()):
    """void: {(round, cond)} voided by the runner; spare: conditions that got a spare slot"""
    rng = np.random.default_rng(seed)
    slots, idles, seg = [], [], []
    t, blk = 0.0, 0

    def idle():
        nonlocal t
        idles.append(dict(idle=len(idles), block=blk, w0_s=t + 10, w1_s=t + 50, busy0=0.0, busy1=0.0))
        t += 50
    for rnd, order in enumerate((R1, R1[::-1], R3, R3[::-1]), 1):
        idle()
        seq = [(c, 0) for c in order] + [(c, 1) for r, c in spare if r == rnd]
        for c, sp in seq:
            v = (rnd, c) in void and not sp
            p = dp[c] + (0 if c == "SHAM" else rng.normal(0, scatter))
            seg.append((t, t + 70, p + (0.5 if v else 0)))      # a void slot holds nonsense
            slots.append(dict(slot=f"{len(slots) + 1}-{c}", round=rnd, cond=c, spare=sp,
                              w0_s=t + 10, w1_s=t + 70, idle_before=len(idles) - 1, idle_after=len(idles),
                              t_img_us=tus.get(c, 0) * (1 + rng.normal(0, 0.001)), void_why="test" if v else "",
                              busy0=0.0 if c == "SHAM" else 1.0, busy1=1.0 if c == "T1000" else 0.0,
                              cores="0+1" if c == "T1000" else "0"))
            t += 70
            idle()
        blk += 1
        t += 70

    def tr(x):
        p = 3.2 + drift * x
        for a, b, q in seg:
            if a <= x < b:
                return p + q
        return p
    return slots, idles, fake_readings(tr, rng, noise, (0, t))


KINDS = [("idle", 120), ("S", 60), ("idle", 120), ("T", 60), ("idle", 120), ("D47", 60), ("idle", 60),
         ("S", 60), ("idle", 60), ("D80", 60), ("idle", 60), ("S", 60), ("idle", 60), ("S", 60), ("idle", 60)]


def fake_pilot(tau=1.0, tail=0.0, d80=0.5, sd=0.002, period=0.5, sync=True, seed=3, noise=0.003,
               wander=0.0, busy=None, extra=None, d47=0.0, tail_s=60.0, rising=False, late=0.0, phase=0.3, raw=False):
    """A made-up pilot through pilot_rules. tau: lag of the meter (s); tail: share of every step
    (rising: of steps up only) that arrives with tail_s; what is left of it at the end of a segment
    goes on in the next ones; late: false time stamps of the readings (s); phase: of the readings in
    the second; raw: the inputs of pilot_rules instead of its result; wander: sd (W) of slow drift (correlation time 60 s); busy: {segment:
    (busy0, busy1)}; extra: {segment: W added}; d47: false reading of D47 (W)."""
    rng = np.random.default_rng(seed)
    lv = {"idle": 0, "S": 0.30, "T": 0.55, "D47": 0.151 + d47, "D80": 0.30 * d80 + 0.001}
    t, segs, lev = 0.0, [], []
    for i, (k, n) in enumerate(KINDS):
        b = (busy or {}).get(i, (0.0 if k == "idle" else 0.5 if k[0] == "D" else 1.0, 1.0 if k == "T" else 0.0))
        segs.append((k, t, t + n, {"S": 1.0, "T": 1.0, "D47": 0.503, "D80": 0.503}.get(k, 0.0), *b))
        lev.append(lv[k] + (rng.normal(0, sd) if k != "idle" else 0) + (extra or {}).get(i, 0.0))
        t += n
    fast, tl = [0.0], [0.0]                            # still missing at the start of each segment
    for i in range(1, len(segs)):
        dt, st = segs[i - 1][2] - segs[i - 1][1], lev[i - 1] - lev[i]
        f, s_ = fast[-1] * math.exp(-dt / tau), tl[-1] * math.exp(-dt / tail_s)
        down = rising and st > 0                       # then a fall has no tail and ends the old one
        fast.append(f + s_ + st if down else f + (1 - tail) * st)
        tl.append(0.0 if down else s_ + tail * st)
    slow = np.zeros(int(t) + 2)
    if wander:
        a = math.exp(-1 / 60)
        slow[0] = rng.normal(0, wander)
        for x in range(1, len(slow)):
            slow[x] = a * slow[x - 1] + rng.normal(0, wander * math.sqrt(1 - a * a))

    def tr(x):
        j = next(j for j, s_ in enumerate(segs) if s_[1] <= x < s_[2])
        u = x - segs[j][1]
        return 3.2 + slow[int(x)] + lev[j] + fast[j] * math.exp(-u / tau) + tl[j] * math.exp(-u / tail_s)
    rd_ = fake_readings(tr, rng, noise, (0, t), phase)
    rd_["t"] = rd_["t"] + late
    tc = np.arange(5, 40, 1 / 30)
    W = np.round(3.2 + rng.normal(0, 0.003, 200), 3)[((tc - 5) / period).astype(int)]
    A_ = np.round(W / 12.05, 5)
    V_ = np.full(len(tc), 12.05)
    W = np.round(V_ * A_, 5) if sync else np.round(W * 1.002, 5)
    cl = dict(t=tc, t_pc=tc, V=V_, A=A_, Wa=W, Wb=W.copy(), Weye=np.full(len(tc), np.nan))
    return (segs, rd_, cl) if raw else pilot_rules(segs, rd_, cl)


def simulate(n=300):
    """How often the pilot decision is a false stop (good meter) or a missed lag. Made-up data,
    reading noise 5 mW; the loads are those of fake_pilot. Not a measurement."""
    print(f"made-up pilots, {n} per row, reading noise 5 mW; steps 0.30 W (one core) and 0.55 W (two).\n"
          "The tail is carried from one segment into the next. P6 is not counted here.\n")
    print("                              slow    go on:   of these          stop:    time check")
    print("meter                         drift            no lag   A2       P3       failed")
    kinds = [("good (lag 1 s)", {}, (0, 3, 5, 10)), ("lag 4 s", dict(tau=4.0), (0, 5)), ("lag 6 s", dict(tau=6.0), (0, 5))]
    kinds += [(f"tail {100 * a:.0f} %, {x:.0f} s", dict(tail=a, tail_s=x), (0, 5)) for a in (0.1, 0.3) for x in (20., 60., 120., 300.)]
    kinds += [(f"tail {100 * a:.0f} %, 60 s, rising only", dict(tail=a, rising=True), (5,)) for a in (0.1, 0.3)]
    for name, kw, wander in kinds:
        for w in wander:
            r = [fake_pilot(seed=1000 + k, noise=0.005, wander=w / 1e3, phase=k * 0.618 % 1, **kw) for k in range(n)]
            pc = lambda f: f"{100 * sum(map(f, r)) / n:5.1f} %"  # noqa: E731
            a, b = (lambda x: x["P3"].startswith("no lag")), (lambda x: x["P3"].startswith("slow drift"))
            print(f"{name:28s} {w:3d} mW  {pc(lambda x: a(x) or b(x))}  {pc(a)}  {pc(b)}  "
                  f"{pc(lambda x: x['P3'].startswith('lag'))}  {pc(lambda x: 'FAIL' in x['time_check'])}")
    return 0


def selftest():
    res = []

    def check(name, ok, detail=""):
        res.append(bool(ok))
        print(f"  {'PASS' if ok else 'FAIL'}  {name}  {detail}")

    def V(R, a, b):
        return tuple(next(p["verdict"] for p in R["pairs"] if (p["a"], p["b"], p["metric"]) == (a, b, m))
                     for m in ("E_tot", "E_net"))
    base = {"X1000": 0.38, "N1000": 0.35, "T1000": 0.60, "X1": 0.40, "N1": 0.35, "K1000": 0.36,
            "L1000": 0.36, "SHAM": 0.0}
    tus = dict(PRED_T_US)

    print("decision rule by hand")
    v = verdict([90, 91, 89, 90], [100, 100, 100, 100], 0.4, 0.4, 0.005)
    r = np.log([.90, .91, .89, .90])
    h = 3.182 * np.std(r, ddof=1) / 2 + 0.005 * math.sqrt(2) / 0.4
    check("4 rounds", v["verdict"] == "WINS" and abs(v["h"] - h) < 1e-12
          and abs(v["ratio"] - math.exp(r.mean())) < 1e-12, f"ratio {v['ratio']:.4f} h {v['h']:.5f}")
    v = verdict([110, 111, 109], [100] * 3, 0.4, 0.4, 0.005)
    h = 4.303 * np.std(np.log([1.10, 1.11, 1.09]), ddof=1) / math.sqrt(3) + 0.005 * math.sqrt(2) / 0.4
    check("3 rounds", v["verdict"] == "LOSES" and abs(v["h"] - h) < 1e-12)
    check("2 rounds", verdict([1, 1], [2, 2], 1, 1, 0)["verdict"] == "NO VERDICT")
    check("dP <= 0", verdict([1] * 4, [2] * 4, 1, 1, 0, True)["verdict"] == "UNRESOLVED")

    print("whole sessions, 32 slots each, meter noise 4 mW, slot scatter 3 mW")
    s, i, rd = fake_session(base, tus)
    R = analyze(s, i, rd, 0.0001, True)
    check("the predicted case: LOSES / WINS against two cores", V(R, "X1000", "T1000") == ("LOSES", "WINS"))
    check("WINS on both against one core", V(R, "X1000", "N1000") == ("WINS", "WINS"))
    check("LOSES on both at M = 1", V(R, "X1", "N1") == ("LOSES", "LOSES"))
    check("mixed verdicts: no unqualified sentence", headline(R["pairs"]).startswith("NOT"))
    check("steps are LOWER", V(R, "K1000", "L1000") == ("LOWER", "LOWER") and V(R, "X1000", "K1000") == ("LOWER", "LOWER"))
    f = R["four"]["X1000"]
    check("dP and E recovered", abs(np.mean([x["dP"] for x in f]) - 0.38) < 0.005
          and abs(np.mean([x["E_tot_uJ"] for x in f]) / (3.58 * 46.6) - 1) < 0.005)
    check("B is its 5 mW floor", abs(R["B"] - 0.005) < 1e-12, f"{1e3 * R['B']:.2f} mW")

    s, i, rd = fake_session(dict(base, T1000=0.434), tus, scatter=0.008)
    R = analyze(s, i, rd, 0.0001, True)
    check("equal active-minus-idle energy: UNRESOLVED", V(R, "X1000", "T1000")[1] == "UNRESOLVED",
          "ratio %.3f" % next(p["ratio"] for p in R["pairs"] if p["metric"] == "E_net"))
    s, i, rd = fake_session(dict(base, X1000=0.9), tus)
    R = analyze(s, i, rd, 0.0001, True)
    check("a power-hungry array: LOSES / LOSES to two cores", V(R, "X1000", "T1000") == ("LOSES", "LOSES"))
    s, i, rd = fake_session(dict(base, X1000=0.2), dict(tus, X1000=20.0))
    R = analyze(s, i, rd, 0.0001, True)
    check("a fast, cool array wins all four", headline(R["pairs"]).startswith("allowed: the array uses less"))
    s, i, rd = fake_session(dict(base, X1000=0.9), dict(tus, X1000=95.0))
    R = analyze(s, i, rd, 0.0001, True)
    check("a slow, hot array loses all four", headline(R["pairs"]).startswith("allowed: the array uses more"))
    s, i, rd = fake_session(base, tus, drift=0.05 / 4400)
    R = analyze(s, i, rd, 0.0001, True)
    check("50 mW linear drift over the session does not bias dP",
          abs(np.mean([x["dP"] for x in R["four"]["X1000"]]) - 0.38) < 0.005 and abs(np.mean(R["sham"])) < 0.003)

    s, i, rd = fake_session(dict(base, SHAM=0.03), tus)
    R = analyze(s, i, rd, 0.0001, True)
    check("a false SHAM dP of 30 mW becomes B", abs(R["B"] - 0.03) < 0.003, f"{1e3 * R['B']:.1f} mW")
    check("  and widens the intervals", next(p for p in R["pairs"] if p["metric"] == "E_net")["h"] > 0.09)

    s, i, rd = fake_session(base, tus, void={(2, "T1000")})
    R = analyze(s, i, rd, 0.0001, True)
    n = {(p["a"], p["b"]): p["n"] for p in R["pairs"]}
    check("one void slot drops its round only for its own pair",
          n[("X1000", "T1000")] == 3 and n[("X1000", "N1000")] == 4 and n[("X1", "N1")] == 4)
    s, i, rd = fake_session(base, tus, void={(2, "T1000")}, spare=[(2, "T1000")])
    R = analyze(s, i, rd, 0.0001, True)
    n = {(p["a"], p["b"]): p["n"] for p in R["pairs"]}
    check("the spare slot takes its place", n[("X1000", "T1000")] == 4
          and abs(np.mean([x["dP"] for x in R["four"]["T1000"]]) - 0.60) < 0.005)
    s, i, rd = fake_session(base, tus, void={(2, "X1"), (3, "X1")})
    R = analyze(s, i, rd, 0.0001, True)
    check("two void slots: no verdict for that pair only", V(R, "X1", "N1") == ("NO VERDICT",) * 2
          and V(R, "X1000", "N1000") == ("WINS", "WINS"))
    s, i, rd = fake_session(base, tus, void={(2, "SHAM"), (3, "SHAM")})
    R = analyze(s, i, rd, 0.0001, True)
    check("two void SHAM slots: no verdict at all",
          all(p["verdict"] == "NO VERDICT" for p in R["pairs"]))

    s, i, rd = fake_session(base, tus)
    rng = np.random.default_rng(5)
    k = rng.choice(len(rd["t"]), len(rd["t"]) // 10, replace=False)
    rd["Wa"][k] += 1.0                                      # reader A misreads 10 % of the frames
    half = k[: len(k) // 2]
    rd["Wb"][half] += 1.0                                   # half of them wrong in both readers
    R = analyze(s, i, rd, 0.0001, True)
    check("misread frames are rejected (V x A filter and two readers)",
          abs(np.mean([x["dP"] for x in R["four"]["X1000"]]) - 0.38) < 0.005)
    s, i, rd = fake_session(base, tus)
    a, b = s[1]["w0_s"], s[1]["w1_s"]
    m = np.flatnonzero((rd["t"] >= a) & (rd["t"] < b))
    rd["Wa"][m[:13]] = np.nan                               # 47 of 60 left: under 80 %
    R = analyze(s, i, rd, 0.0001, True)
    check("a window under 80 % readable voids the slot", not R["slots"][1]["valid"] and
          sum(not x["valid"] for x in R["slots"]) == 1)
    rd["Weye"][m[:1]] = np.round(rd["V"][m[:1]] * rd["A"][m[:1]], 5)
    R = analyze(s, i, rd, 0.0001, True)
    check("  one eye reading brings it to exactly 80 %", R["slots"][1]["valid"] == 1)

    print("files: write, read back, clock fit")
    with tempfile.TemporaryDirectory() as d:
        s, i, rd = fake_session(base, tus)
        for r in s:
            r.setdefault("void", 0)
        off = 1.7e9
        write_csv(os.path.join(d, "slots.csv"), s)
        write_csv(os.path.join(d, "idles.csv"), i)
        write_csv(os.path.join(d, "display.csv"), [dict(pc_unix_s=off + x * (1 + 2e-5), board_mono_s=x, kind="", slot="",
                                                       repeat=0, text="") for x in np.arange(0, 4400, 60.0)])
        write_csv(os.path.join(d, "readings.csv"), [
            dict(video="v1", pts_s=rd["t"][k] * (1 + 2e-5) - 0.1, V=rd["V"][k], A=rd["A"][k], Wa=rd["Wa"][k], Wb=rd["Wb"][k], Weye="")
            for k in range(len(rd["t"]))])
        write_csv(os.path.join(d, "clock.csv"), [dict(video="v1", pts_s=x - 0.1, pc_unix_s=f"{off + x:.4f}")
                                                 for x in np.arange(1, 4400, 60.0)])
        with open(os.path.join(d, "rules.json"), "w") as f:
            json.dump(dict(q_W=0.0001, sync=True), f)
        R = run_main(d, quiet=True)
        check("same verdicts through the files", V(R, "X1000", "T1000") == ("LOSES", "WINS")
              and V(R, "X1", "N1") == ("LOSES", "LOSES"))

    print("pilot rules")
    R = fake_pilot()
    check("a good meter passes", not R["stop"] and R["settle_s"] == 10 and R["sync"] and
          abs(R["T_u_s"] - 0.5) < 0.05 and (R["act_win_s"], R["idle_win_s"]) == (60, 40),
          f"T_u {R['T_u_s']:.2f} s, q {1e3 * R['q_W']:.2f} mW, settling {R['settle_s']} s {R['stop']}")
    R = fake_pilot(sync=False)
    check("fields that do not match: W-only filter", not R["sync"])
    R = fake_pilot(period=2.6)
    check("a slow display lengthens the windows", (R["act_win_s"], R["idle_win_s"]) == (80, 60), f"T_u {R['T_u_s']:.2f} s")
    R = fake_pilot(period=5.0)
    check("a very slow display: redesign", any("P4" in x for x in R["stop"]))
    R = fake_pilot(tau=4.0)
    check("a lagging meter lengthens the settling", R["settle_s"] > 10, f"{R['settle_s']} s {R['stop']}")
    check("  and it is the text's rule: one time that fits every change", R["P3"].startswith("no lag found") and
          R["P3_worst_miss_W"][R["settle_s"]] <= R["tol_W"] < R["P3_worst_miss_W"][R["settle_s"] - 5])
    R = fake_pilot(tail=0.3)
    check("a long tail: redesign", any("P3" in x for x in R["stop"]))
    R = fake_pilot(d80=0.8)
    check("a meter that aliases with the 80 ms load: redesign", any("P6: D80" in x for x in R["stop"]))
    R = fake_pilot(sd=0.05)
    check("scatter over 20 mW: redesign", any("sd of the one-core" in x for x in R["stop"]))

    print("addendum A1: P6 has three outcomes")
    R = fake_pilot(sd=0.001)
    check("small scatter: passed, limit under 10 %", len(R["P6"]) == 2 and all(x.endswith("passed") for x in R["P6"]),
          R["P6"][0])
    R = next(r for r in (fake_pilot(sd=0.012, seed=k) for k in range(50))
             if 0.008 < r["sd_S_W"] < 0.020 and not r["stop"])
    check("large scatter: inconclusive, never passed, no stop", len(R["P6"]) == 2 and
          all("inconclusive" in x for x in R["P6"]) and decision(R) == "go on", R["P6"][0])
    R = fake_pilot(sd=0.001, d47=0.03)
    check("a 30 mW bias is still a stop", "MISSED" in R["P6"][0] and decision(R).startswith("STOP"), R["P6"][0])

    print("addendum A2: P3, drift or lag")
    rs = [fake_pilot(seed=k, noise=0.005, wander=0.005) for k in range(60)]
    R = [r for r in rs if r["P3"].startswith("slow drift")]
    check("slow drift that no settling time fits: go on, with a note, settling 30 s (A11)", len(R) > 0 and
          all(r["P3_worst_miss_W"][30] > r["tol_W"] and r["settle_s"] == 30 and decision(r) == "go on" for r in R), f"{len(R)} of 60 pilots")
    check("  no pilot of a good meter stops at P3 more than 1 time in 20",
          sum(any("P3" in x for x in r["stop"]) for r in rs) <= 3)
    rs = [fake_pilot(seed=k, noise=0.005, wander=0.005, tail=0.3) for k in range(20)]
    check("  the same drift does not hide a real long tail", all(any("P3" in x for x in r["stop"]) for r in rs))
    R = fake_pilot(tail=0.3)
    check("  a long tail is called lag", R["P3"].startswith("lag"), str(R["P3_lag_W"]))

    print("addendum A3: disturbed pilot segments")
    R = fake_pilot(busy={7: (1.0, 0.17)}, extra={7: 0.05})
    check("one disturbed S: flagged, not used, no stop", R["flagged"] == ["segment 7 S: core 1 17.0 % busy"] and
          decision(R) == "go on" and sum("not used" in x[3] for x in R["dP_W"]) == 1)
    check("  the same without the busy column would stop", decision(fake_pilot(extra={7: 0.05})).startswith("STOP"))
    R = fake_pilot(busy={6: (0.0, 0.031)})
    check("a disturbed idle takes both neighbouring loads out", [x[0] for x in R["dP_W"] if "not used" in x[3]] ==
          ["D47", "S"] and "inconclusive" in R["P6"][0] and decision(R) == "go on")
    R = fake_pilot(busy={6: (0.0, 0.030)})
    check("exactly 3 % is not over 3 %", not R["flagged"])
    R = fake_pilot(busy={3: (1.0, 1.0), 5: (0.5, 0.0)})
    check("busy cores of the load itself are no flag", not R["flagged"])
    R = fake_pilot(busy={7: (1.0, 0.8), 11: (1.0, 0.8)})
    check("two disturbed S: repeat the pilot", decision(R).startswith("REPEAT"), str(R["repeat"]))
    R = fake_pilot(busy={0: (0.5, 0.0)})
    check("a disturbed first idle cannot widen the tolerance", R["tol_W"] == 0.005 and R["flagged"])

    print("addendum A4: the video's own time stamps")
    rng = np.random.default_rng(9)
    pts = np.cumsum(rng.choice([1 / 30, 2 / 30, 1 / 24], 1200))              # variable frame rate
    W = 3.2 + 0.001 * (np.floor(pts / 0.5) % 7)
    f = lambda t_: float(np.median(np.diff(t_[np.flatnonzero(np.diff(W) != 0) + 1])))  # noqa: E731
    rs = [dict(video="a", pts_s=x, V=12, A=.26, Wa=w, Wb=w, Weye="") for x, w in zip(pts, W)]
    fit, _ = video_fit([dict(video="a", pts_s=x, pc_unix_s=1.7e9 + 5 + x) for x in (0, 20, 40)])
    a = load_readings(rs, lambda t_: t_ - 1.7e9, fit)
    check("T_u right with a variable frame rate; frame number / 30 is wrong",
          abs(f(a["t"]) - 0.5) < 0.05 < abs(f(np.arange(len(pts)) / 30) - 0.5),
          f"{f(a['t']):.2f} s against {f(np.arange(len(pts)) / 30):.2f} s")
    check("  and the board time of a frame is right", float(np.abs(a["t"] - (pts + 5)).max()) < 1e-3)

    def refused(fn):
        try:
            fn()
        except SystemExit as e:
            return str(e)
        return ""
    check("a frame without a time stamp is refused",
          refused(lambda: load_readings([dict(rs[0], pts_s="")], lambda t_: t_, fit)))
    check("a video without a clock reading is refused",
          refused(lambda: load_readings([dict(rs[0], video="b")], lambda t_: t_, fit)))
    check("a misread clock is refused", refused(lambda: video_fit(
        [dict(video="a", pts_s=x, pc_unix_s=1.7e9 + x + (10 if x == 30 else 0)) for x in (0, 30, 60, 90)])))

    print("addendum A6: a ceiling on the tolerance")
    rs = [fake_pilot(seed=k, noise=0.005, wander=0.020) for k in range(60)]
    on = [r for r in rs if r["P3"].startswith(("no lag", "slow drift"))]
    wide = [r for r in rs if not r["P3"].startswith("not") and r["tol_W"] == WANDER_W]
    check("a noisy first idle cannot lift tol over 20 mW", len(wide) > 10 and all(r["tol_W"] <= 0.020 for r in rs if "tol_W" in r),
          f"{len(wide)} of 60 pilots at the ceiling")
    check("  no pilot goes on with a miss over 20 mW at its settling time",
          all(r["P3_worst_miss_W"][r["settle_s"]] <= 0.020 for r in on), f"{len(on)} go on")

    print("addendum A7: the 80 % rule in the pilot")

    def pilot_with(change, **kw):
        g_, r_, c_ = fake_pilot(raw=True, **kw)
        change(g_, r_)
        return pilot_rules(g_, r_, c_)

    def blind(seg, keep=10, eye=True, frm=0):
        def f_(g_, r_):
            m_ = np.flatnonzero((r_["t"] >= g_[seg][1] + frm) & (r_["t"] < g_[seg][2]))[keep:]
            r_["Wb"][m_] = r_["Wa"][m_] + 0.5            # the readers disagree
            r_["eye"][m_] = eye
        return f_
    R = pilot_with(blind(11, eye=False))
    check("10 of 60 frames readable: eye reading first, no P3 or P6 value yet", decision(R).startswith("NONE YET") and
          "P3_worst_miss_W" not in R and "dP_W" not in R and not R["P6"], (R["eye_first"] or [""])[0])
    R = pilot_with(blind(11))
    check("  still unreadable after the eye: flagged, load not used, go on", len(R["flagged"]) == 1 and
          sum("not used" in x[3] for x in R["dP_W"]) == 1 and decision(R) == "go on", str(R["flagged"]))

    def by_eye(g_, r_):
        blind(11)(g_, r_)
        r_["Weye"] = np.where(r_["Wa"] == r_["Wb"], np.nan, r_["Wa"])
    check("  read by eye: used again", not pilot_with(by_eye)["flagged"])
    R = pilot_with(blind(0, frm=40, keep=0))
    check("unreadable windows in the first idle: no scatter term, S-1 not used", R["tol_W"] == 0.005 and
          "not used" in R["dP_W"][0][3] and R["flagged"][0].startswith("segment 0"))

    def stray(n_):                                       # n_ readable but wrong frames in the last 20 s of T
        def f_(g_, r_):
            m_ = np.flatnonzero((r_["t"] >= g_[3][2] - 20) & (r_["t"] < g_[3][2]))[:n_]
            for q in ("V", "Wa", "Wb"):
                r_[q][m_] *= 0.95
            blind(3, frm=40, keep=n_)(g_, r_)
        return f_
    rs = [[pilot_with(stray(n_), seed=k, noise=0.005, wander=0.006).get("P3_lag_W") for n_ in (0, 5)]
          for k in range(40)]
    rs = [x for x in rs if x[0]]
    check("an unknown step is left out of the lag share: finite, and 5 wrong frames do not change it", len(rs) > 0 and
          all(x[0] == x[1] and all(map(math.isfinite, x[0].values())) for x in rs), f"{len(rs)} of 40 pilots use A2")
    n = [pilot_with(blind(2, keep=0, frm=x))["flagged"] for x in (116, 115)]
    check("16 of 20 s readable is enough, 15 is not", n[0] == [] and len(n[1]) == 1)

    print("addendum A8: the time check")
    R = fake_pilot(noise=0.005)
    check("a good pilot: all 14 changes seen within 2 s", R["time_check"].startswith("pass, 14") and
          all(0 <= x <= 2 for x in R["step_seen_s"].values()), str(sorted(set(R["step_seen_s"].values()))))
    for x in (8.0, -4.0, 3.0):
        rs = [fake_pilot(seed=k, noise=0.005, wander=0.005, late=x) for k in range(20)]
        check(f"readings stamped {x:+.0f} s: P3 and P6 not evaluated, no value given",
              all(decision(r).startswith("TIME CHECK") and "P3_worst_miss_W" not in r and "dP_W" not in r for r in rs))
    rs = [fake_pilot(seed=k, noise=0.005, wander=0.005, late=-2.0) for k in range(20)]
    check("2 s early passes the time check (its limit), and P3 stops it", all(r["time_check"].startswith("pass") and
          decision(r).startswith("STOP") for r in rs))
    R = pilot_with(lambda g_, r_: (blind(3)(g_, r_), blind(6)(g_, r_)))
    check("changes at unreadable segments are left out, 10 remain", R["time_check"].startswith("pass, 10") and len(R["flagged"]) == 2)
    R = pilot_with(lambda g_, r_: [blind(x)(g_, r_) for x in (3, 6, 9)])
    check("  fewer than 10: repeat the pilot", decision(R).startswith("REPEAT") and R["P3"] == "not evaluated")
    rs = [dict(video="a", pts_s=x) for x in range(1200)]
    cl = [dict(video="a", pts_s=60 + 120 * k, pc_unix_s=1.7e9 + 60 + 120 * k) for k in range(10)]
    check("10 clock readings, one per tenth of the video, are accepted", not refused(lambda: clock_spread(cl, rs)))
    check("  nine are refused", "1079-1199" in refused(lambda: clock_spread(cl[:9], rs)), refused(lambda: clock_spread(cl[:9], rs)))
    check("  ten in one place are refused", refused(lambda: clock_spread([dict(cl[0], pts_s=60 + k) for k in range(10)], rs)))

    print("addendum A9, A13 and the pilot through its files")
    check("no output says 'drift, not lag' or a bare 'fits'", not any("not lag" in r["P3"] or r["P3"].startswith("fits") for r in
                                                              [fake_pilot(seed=k, noise=0.005, wander=0.005) for k in range(30)]))
    pts = np.cumsum(np.random.default_rng(2).choice([1 / 30, 2 / 30, 1 / 24], 900)) + 0.4
    k = first_per_second(pts)
    check("the frame read is the first at or after each whole second", len(k) == math.floor(pts[-1]) and
          all(pts[j] >= n_ > pts[j - 1] for n_, j in enumerate(k, 1)))
    check("two readings in one second are refused", refused(lambda: one_per_second([dict(video="a", pts_s=x) for x in (3.0, 3.9)])))

    def pilot_files(clocks, shift=0.0, runs=1):
        g_, r_, c_ = fake_pilot(raw=True)
        off = 1.7e9
        with tempfile.TemporaryDirectory() as d:
            w = lambda f_, x: write_csv(os.path.join(d, f_), x)  # noqa: E731
            w("segments.csv", [dict(zip(("kind", "t0_mono_s", "t1_mono_s", "duty", "busy0", "busy1"), x)) for x in g_])
            w("display.csv", [dict(pc_unix_s=f"{off + x}", board_mono_s=x[()]) for x in np.arange(0.0, 1100, 60)])
            for f_, a_ in (("readings.csv", r_), ("clip.csv", c_)):
                w(f_, [dict(video="v", pts_s=float(a_["t"][j]), **{q: float(a_[q][j]) for q in ("V", "A", "Wa", "Wb")}, Weye="")
                       for j in range(len(a_["t"]))])
            w("clock.csv", [dict(video="v", pts_s=float(x), pc_unix_s=f"{off + x + shift}") for x in clocks])
            return [run_pilot(d, quiet=True)[1] for _ in range(runs)][-1]
    ten = np.linspace(20, 1060, 10)
    check("files: go on", "DECISION: go on" in pilot_files(ten))
    check("  one clock reading only: refused", refused(lambda: pilot_files(ten[:1])))
    check("  every clock misread by 10 s: time check failed", "TIME CHECK FAILED" in pilot_files(ten, 10.0))
    check("  a second failure is final", "second failure" in pilot_files(ten, 10.0, 2) and
          "second failure" not in pilot_files(ten, 10.0))

    print("addendum A5: a should-be-idle core over 3 % busy voids a slot of the main session")

    def disturbed(change):
        s_, i_, rd_ = fake_session(base, tus)
        change({(x["round"], x["cond"]): x for x in reversed(s_)}, i_)
        R_ = analyze(s_, i_, rd_, 0.0001, True)
        return R_, [x["cond"] for x in R_["slots"] if not x["valid"]]
    R, v = disturbed(lambda s_, i_: None)
    check("a clean session keeps all slots (own cores are no reason)", v == [])
    R, v = disturbed(lambda s_, i_: s_[(3, "X1000")].update(busy1=0.17))
    n = {(p["a"], p["b"]): p["n"] for p in R["pairs"]}
    check("active window: only this slot, only its pairs", v == ["X1000"] and n[("X1000", "T1000")] == 3 and
          n[("X1", "N1")] == 4, next(x["why"] for x in R["slots"] if not x["valid"]))
    check("  X7 still reports it", any(x.strip().startswith("X7") and "FAIL" in x for x in expectations(R)))
    R, v = disturbed(lambda s_, i_: s_[(3, "X1000")].update(busy1=0.03))
    check("  exactly 3 % is kept", v == [])
    R, v = disturbed(lambda s_, i_: s_[(1, "SHAM")].update(busy0=0.04))
    check("SHAM: core 0 counts too", v == ["SHAM"])
    R, v = disturbed(lambda s_, i_: s_[(2, "T1000")].update(busy0=0.97, busy1=0.96))
    check("two-core slot: no idle core in the active window", v == [])
    R, v = disturbed(lambda s_, i_: i_[2].update(busy0=0.05))
    check("an idle window voids the slot before it and the slot after it", v == ["N1000", "SHAM"])
    s, i, rd = fake_session(base, tus, spare=[(2, "N1")])
    next(x for x in s if (x["round"], x["cond"], x["spare"]) == (2, "N1", 0))["busy1"] = 0.8
    R = analyze(s, i, rd, 0.0001, True)
    check("a spare slot takes the place of the voided one",
          next(p["n"] for p in R["pairs"] if (p["a"], p["b"]) == ("X1", "N1")) == 4 and
          next(x for x in R["four"]["N1"] if x["round"] == 2)["spare"] == 1)
    print(f"SELFTEST: {'PASS' if all(res) else 'FAIL'} ({sum(res)} of {len(res)})")
    return 0 if all(res) else 1


# ---------------------------------------------------------------------- main
def run_main(d, quiet=False):
    P = lambda f: os.path.join(d, f)  # noqa: E731
    with open(P("rules.json")) as f:
        rules = json.load(f)
    to_board, worst = clock_fit(rows(P("display.csv")))
    to_pc, vw = video_fit(rows(P("clock.csv")))
    clock_spread(rows(P("clock.csv")), rows(P("readings.csv")))                            # A8
    one_per_second(rows(P("readings.csv")))                                             # A13
    rd = load_readings(rows(P("readings.csv")), to_board, to_pc)
    R = analyze(rows(P("slots.csv")), rows(P("idles.csv")), rd, float(rules["q_W"]), bool(rules["sync"]))
    txt = report(R, [f"rules {rules}; PC-to-board clock fit: largest residual {1e3 * worst:.0f} ms; "
                   f"video to PC clock: {1e3 * vw:.0f} ms"])
    write_csv(P("e6_slots.csv"), R["slots"])
    write_csv(P("e6_pairs.csv"), R["pairs"])
    summ = [dict(cond=c, n=len(f), **{f"{q}_{s}": float(g([x[q] for x in f])) for q in
                 ("P_act", "dP", "t_us", "E_tot_uJ", "E_net_uJ") for s, g in
                 (("mean", np.mean), ("sd", lambda v: np.std(v, ddof=1) if len(v) > 1 else math.nan))})
            for c, f in R["four"].items() if f]
    if summ:
        write_csv(P("e6_summary.csv"), summ)
    with open(P("e6_analysis.txt"), "w", newline="\n") as f:
        f.write(txt)
    if not quiet:
        print(txt)
    return R


def run_pilot(d, quiet=False):
    P = lambda f: os.path.join(d, f)  # noqa: E731
    to_board, worst = clock_fit(rows(P("display.csv")))
    to_pc, vw = video_fit(rows(P("clock.csv")))
    clock_spread(rows(P("clock.csv")), rows(P("readings.csv")))                            # A8
    off = one_per_second(rows(P("readings.csv")))                                       # A13
    segs = [(r["kind"], *(float(r[k]) for k in ("t0_mono_s", "t1_mono_s", "duty", "busy0", "busy1")))
            for r in rows(P("segments.csv"))]
    R = pilot_rules(segs, load_readings(rows(P("readings.csv")), to_board, to_pc),
                    load_readings(rows(P("clip.csv")), to_board, to_pc))
    what = decision(R)
    if what.startswith("TIME CHECK"):          # A8: the clock readings are checked once, not until it fits
        old = os.path.exists(P("time_check_failures.txt"))
        with open(P("time_check_failures.txt"), "a", newline="\n") as f:
            f.write(f"{R['time_check']}; step_seen_s {R['step_seen_s']}\n")
        what += "; second failure: final" if old else "; check the clock readings once, then run again"
    txt = "E6 pilot, rules P1-P4 and P6 with addenda A1-A13 (uncalibrated readings)\n" + TAIL_NOTE + "\n" + "".join(
        f"{k} = {v}\n" for k, v in R.items())
    txt += (f"clock fit residual: PC to board {1e3 * worst:.0f} ms, video to PC {1e3 * vw:.0f} ms; "
            f"readings at most {1e3 * off:.0f} ms after their whole second\nDECISION: {what}\n")
    with open(P("e6_pilot_rules.txt"), "w", newline="\n") as f:
        f.write(txt)
    if not quiet:
        print(txt)
    return R, txt


if __name__ == "__main__":
    a = sys.argv[1:]
    if a == ["selftest"]:
        sys.exit(selftest())
    if len(a) == 2 and a[0] == "pilot":
        run_pilot(a[1])
        sys.exit(0)
    if a == ["simulate"]:
        sys.exit(simulate())
    if len(a) == 2 and a[0] == "main":
        run_main(a[1])
        sys.exit(0)
    print(__doc__)
    sys.exit(2)
