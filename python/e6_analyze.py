"""E6 analysis: the parameter rules (pilot) and the verdicts (main session), exactly as
fixed in results/e6/prediction_2026-12-23.txt, sections 3, 5, 7 and 8, with the additions
of results/e6/analysis_addendum_2026-12-23.txt (A1-A5), analysis_addendum_2026-12-24.txt
(A6-A14), analysis_addendum_3_2026-12-24.txt (A15-A23, idle test),
analysis_addendum_4_2026-12-24.txt (A24-A29), analysis_addendum_5_2026-12-24.txt (A30-A32;
A31 and A32 are not code) and analysis_addendum_6_2026-12-24.txt (A33-A36; code: only the main-session
part of A34). Every rule was committed before the rules were run on the film it judges; A33-A36
after the film of pilot 2 had been read into tables. NumPy only.

  python python/e6_analyze.py selftest
        made-up data with known answers: must give WINS, LOSES, UNRESOLVED, no verdict,
        drop only the pairs of a void slot, reject misread frames, and so on
  python python/e6_analyze.py pilot <dir>
        <dir>: segments.csv (board), display.csv (PC display log), clock.csv,
        readings.csv, clip.csv  ->  e6_pilot_rules.txt with T_u, q, filter, settling, windows, P6
        (the rules of pilot 1; kept as they were, so that its result can be made again)
  python python/e6_analyze.py board <dir>
        BEFORE the film of pilot 2 is opened (A29, A30): segments.csv and pilot_log.txt only. Says whether
        the pilot has to be repeated because of disturbed segments or cores out of step
  python python/e6_analyze.py pilot2 <dir>
        the same files with the rules of addenda 3 and 4. segments.csv has duty0, duty1 (each core)
        and skew_ms; pilot_log.txt (board) has the mean skew; readings.csv holds a frame every
        0.2 s; check_frames.csv (e6_film.py merge) says how the 100 check frames came out
  python python/e6_analyze.py idletest <dir>
        idle_test.csv, display.csv, clock.csv, readings.csv  ->  e6_idle_test.txt
  python python/e6_analyze.py main <dir>
        <dir>: slots.csv, idles.csv, loads.csv (board), display.csv, clock.csv, readings.csv (a frame
        every 0.2 s), check_frames.csv, rules.json (q_W, sync, U: printed by pilot2)  ->  e6_slots.csv, e6_summary.csv, e6_pairs.csv, e6_analysis.txt
  python python/e6_analyze.py simulate
        how often the pilot rules stop a good and a lagging meter (made-up data);
        simulate2: the same for pilot 2

readings.csv (about 1 frame per second) and clip.csv (every frame): columns
  video  file name
  pts_s  the frame's own time stamp in the video file, seconds (A4; never number / 30)
  V, A   volts and amps as shown
  Wa, Wb watts from reader A and reader B
  Weye   watts read by eye, only where the readers disagree or the frame was rejected (else
         empty); "x" = looked at by eye, not readable
readings.csv holds the first frame at or after each whole second of pts_s (A13, first_per_second);
from pilot 2 on the first one at or after every 0.2 s, and the program takes the one-per-second
frames out of it where a rule asks for them (A21).
clock.csv: video, pts_s, pc_unix_s = frames in which the filmed PC clock was read; at least one
in every tenth of every video (A8). It ties the video time stamps to the PC clock.
Every absolute value is as displayed by a meter without a specification ("uncalibrated").
"""
import csv
import json
import math
import os
import re
import shutil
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
P6_CAP = 0.20              # A25: above this share of the known answer P6 cannot decide
SKEW_MS = 4.0              # A26: mean time between the two cores starting the same busy half
SETTLE = (10, 15, 20, 25, 30)
CLOCKS = 10                # A8: clock readings per video, one in each equal part
STEP_S, STEP_FRAC = 2.0, 0.25      # A8: a load change is seen within 2 s; moved by > 25 % of the step
Q_W = 0.006                # A16: display step, from pilot 2 on
FINE_US = 200_000          # A21, A23: one frame per 0.2 s, in microseconds of the video's time stamps
# What differs between the two pilots. ref: the load whose dP is the known answer; lo, hi: a load
# change is seen this many seconds after the board's log; pulsed: judge the pulsed loads' changes too
PILOT1 = dict(ref="S", ref_name="one-core", need=10, lo=-STEP_S, hi=STEP_S, q=None, pulsed=True)
PILOT2 = dict(ref="T", ref_name="two-core", need=8, lo=-0.2, hi=2.0, q=Q_W, pulsed=False)          # A16, A18-A20
KINDS2 = [("idle", 120), ("T", 60), ("idle", 60), ("DD47", 90), ("idle", 60), ("S", 60), ("idle", 60),
          ("DD80", 90), ("idle", 60), ("T", 60), ("idle", 60), ("DD41", 90), ("idle", 60), ("S", 60),
          ("idle", 60), ("T", 60), ("idle", 60)]                                                     # A17
TAILS = [(0.30, x) for x in (20.0, 60.0, 120.0, 300.0, 600.0)] + [(0.70, x) for x in (120.0, 300.0, 600.0)]     # A10, A27: share, s
EDGE = (-0.2, 2.0)         # A22: seconds from the board's log to the edge seen
DECIDED = ("WINS", "LOSES", "LOWER", "HIGHER")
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


def session_end(display):
    """A34: PC time at which the display first showed END; inf if the log has no END"""
    return min((float(r["pc_unix_s"]) for r in display if r.get("kind") == "END"), default=math.inf)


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


def steps(pts, us=FINE_US):
    """number of the 0.2 s step of the video's time stamps in which each frame lies (whole microseconds)"""
    return np.round(np.asarray(pts, float) * 1e6).astype(np.int64) // us


def first_per_step(pts, us=FINE_US):
    """A21: indices of the frames to read, the first at or after every 0.2 s"""
    p = np.round(np.asarray(pts, float) * 1e6).astype(np.int64)
    i = np.searchsorted(p, np.arange(-(-p[0] // us), p[-1] // us + 1) * us)
    return np.unique(i[i < len(p)])


def one_per_step(readings):
    """A21: refuses two readings in one step of 0.2 s. -> per reading: is it the A13 frame (the
    first of its whole second)?, latest reading after its step (s)"""
    v = np.array([r["video"] for r in readings])
    p = np.array([float(r["pts_s"]) for r in readings])
    k, first, late = steps(p), np.zeros(len(p), bool), 0.0
    for x in np.unique(v):
        m = np.flatnonzero(v == x)
        m = m[np.argsort(p[m])]
        if len(np.unique(k[m])) < len(m):
            raise SystemExit(f"readings.csv: {x}: more than one reading in a step of 0.2 s")
        f = m[np.unique(k[m] // 5, return_index=True)[1]]
        first[f[1:] if k[f[0]] % 5 else f] = True          # a film that starts inside a second: not that one
        late = max(late, float((p[m] - k[m] * 0.2).max()))
    return first, late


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
    W = np.where(np.isfinite(a["Weye"]) | a["eye"], a["Weye"], np.where(a["Wa"] == a["Wb"], a["Wa"], np.nan))
    with np.errstate(invalid="ignore", divide="ignore"):
        e = np.abs(W - a["V"] * a["A"]) / W
        ok = np.isfinite(W) & np.isfinite(e)
        ok &= (e <= 0.0002) if sync else ((a["V"] > 11) & (a["V"] < 13) & (e <= 0.10))
    return W, ok


def window(t, W, ok, w0, w1, step=None):
    """-> (mean, accepted, expected, readable). Counted in seconds, or in steps of 0.2 s if step
    (the step number of every reading) is given (A21)"""
    m = (t >= w0) & (t < w1) & ok
    n, want = int(m.sum()), w1 - w0
    if step is None:
        secs = len(np.unique(np.floor(t[m] - w0)))  # seconds that hold an accepted frame
    else:
        secs, want = len(np.unique(step[m])), round(want * 1e6 / FINE_US)
    good = secs >= MIN_FRAC * want - 1e-9
    return (float(W[m].mean()) if n else math.nan), secs, want, good


def too_busy(used, b0, b1):
    """A3, A5: which cores that should be idle were over 3 % busy. used: cores the load runs on"""
    return ", ".join(f"core {c} {100 * b:.1f} % busy" for c, b in ((0, b0), (1, b1))
                     if c not in used and not b <= BUSY_MAX)


def over_duty(busy, duty):
    """A24: cores on which something else than the load ran for over 3 % of the segment"""
    return ", ".join(f"core {c} {100 * b:.1f} % busy" + (f", its load {100 * d:.1f} %" if d else "")
                     for c, (b, d) in enumerate(zip(busy, duty)) if not b - d <= BUSY_MAX + 1e-9)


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


def analyze(slots, idles, rd, q_w, sync, fine=False):
    """slots, idles: rows of the board's CSVs. fine: the readings are one per 0.2 s (A23) and are
    counted that way. -> dict of results"""
    W, ok = accept(rd, sync)
    t = rd["t"]
    step = steps(rd["pts_s"]) if fine else None

    def spread(w0, w1):
        """A23: sd of the single readings, and first half of the window minus second half"""
        m, h = (t >= w0) & (t < w1) & ok, (w0 + w1) / 2
        a_, b_ = W[m & (t < h)], W[m & (t >= h)]
        return (float(W[m].std(ddof=1)), float(a_.mean() - b_.mean())) if min(len(a_), len(b_)) > 1 else (math.nan,) * 2
    idl = []
    for i in idles:
        mean, n, want, good = window(t, W, ok, float(i["w0_s"]), float(i["w1_s"]), step)
        idl.append(dict(idle=int(i["idle"]), block=int(i["block"]), W=mean, frames=n, want=want,
                        readable=good, busy0=float(i["busy0"]), busy1=float(i["busy1"])))
    out = []
    for s in slots:
        P, n, want, good = window(t, W, ok, float(s["w0_s"]), float(s["w1_s"]), step)
        sd_read, half = spread(float(s["w0_s"]), float(s["w1_s"]))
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
                        busy0=float(s["busy0"]), busy1=float(s["busy1"]), cores=s["cores"],
                        sd_read=sd_read, half_diff=half))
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


def edge(t, W, t0):
    """A22: seconds from t0 (board's log) to the first reading after the best split of the readings
    within 20 s of it into two levels (least squares). inf: under 80 % of the 40 s readable."""
    m = np.abs(t - t0) <= 20
    x, y = t[m], W[m]
    if len(np.unique(np.floor(x - t0))) < MIN_FRAC * 40:
        return math.inf
    k = np.argsort(x)
    x, y = x[k], y[k] - y.mean()
    n, c = np.arange(1, len(y)), np.cumsum(y)[:-1]
    # least squares into two levels = the largest c^2 (1/n + 1/(N - n)), because the mean is 0
    return float(x[np.argmax(c * c * (1 / n + 1 / (len(y) - n))) + 1] - t0)


def edge_check(slots, rd, W, ok):
    """A22. rd: the one-per-second readings with rd["video"]. -> dict: per video the edges, the verdict"""
    vid, unseen = {}, 0
    for s in slots:
        if s["cond"] == "SHAM":
            continue
        for q in ("t0_s", "t_end_s"):
            t0 = float(s[q])
            j = int(np.argmin(np.abs(rd["t"] - t0)))
            if abs(rd["t"][j] - t0) > 20:
                unseen += 1
                continue
            vid.setdefault(str(rd["video"][j]), []).append(edge(rd["t"][ok], W[ok], t0))
    out, inside = {}, lambda x: EDGE[0] <= x <= EDGE[1]  # noqa: E731
    for v, d in sorted(vid.items()):
        share, med = float(np.mean([inside(x) for x in d])), float(np.median(d))
        out[v] = dict(edges=len(d), inside=share, median=med, ok=share >= MIN_FRAC - 1e-9 and inside(med),
                      delays=[round(x, 2) for x in d])
    return dict(videos=out, unseen=unseen, ok=bool(out) and all(v["ok"] for v in out.values()))


def tail_shifts(R, slots, idles, loads, tails=TAILS):
    """A10, A27: the measured session replayed with a slow tail. -> {(a, b, metric): largest shift of the
    mean log ratio}"""
    ld = sorted(loads, key=lambda r: float(r["t0_s"]))
    t0 = np.array([float(r["t0_s"]) for r in ld])
    if any(abs(float(a["t1_s"]) - float(b["t0_s"])) > 0.01 for a, b in zip(ld, ld[1:])):
        raise SystemExit("loads.csv has a hole")
    piece = lambda t: int(np.searchsorted(t0, t, "right")) - 1  # noqa: E731
    P = {x["slot"]: x["P_act"] for x in R["slots"]}
    cond = {}
    for x in R["slots"]:
        if math.isfinite(x["P_act"]):
            cond.setdefault(x["cond"], []).append(x["P_act"])
    lev = np.full(len(ld), np.nan)
    ip = [piece(float(i["w0_s"])) for i in idles]
    for j, x in zip(ip, R["idles"]):
        lev[j] = x["W"]
    known = np.flatnonzero(np.isfinite(lev))
    if not len(known):
        return {}
    for j, r in enumerate(ld):
        if r["kind"] == "run" and math.isfinite(P.get(r["slot"], math.nan)):
            lev[j] = P[r["slot"]]
        elif r["kind"] in ("run", "check") and r["cond"] in cond:
            lev[j] = float(np.mean(cond[r["cond"]]))
        elif not math.isfinite(lev[j]):
            k = known[known >= j]
            lev[j] = lev[k[0] if len(k) else known[-1]]
    sp = [piece(float(x["w0_s"])) for x in slots]
    assert all(ld[j]["slot"] == x["slot"] for j, x in zip(sp, slots)), "loads.csv does not match slots.csv"
    used = {x["slot"]: k for k, x in enumerate(R["slots"])}
    by = {(x["round"], c): x for c, f in R["four"].items() for x in f}
    big = {}
    for tail, tau in tails:
        for rising in (False, True):
            _, tl = carry(t0, lev, tail, tau, rising)

            def add(j, w):                        # mean of what the tail adds in a window of piece j
                a, b = float(w["w0_s"]) - t0[j], float(w["w1_s"]) - t0[j]
                return tl[j] * tau * (math.exp(-a / tau) - math.exp(-b / tau)) / (b - a)
            ia, sa = [add(j, w) for j, w in zip(ip, idles)], [add(j, w) for j, w in zip(sp, slots)]
            for p in R["pairs"]:
                d = []
                for r in map(int, p["rounds"].split()):
                    e = []
                    for c in (p["a"], p["b"]):
                        x = by[(r, c)]
                        k = used[x["slot"]]
                        P1 = x["P_act"] + sa[k]
                        old, new = x["P_act"], P1
                        if p["metric"] == "E_net":
                            old = x["dP"]
                            new = P1 - sum(R["idles"][n]["W"] + ia[n] for n in (int(slots[k]["idle_before"]),
                                                                                int(slots[k]["idle_after"]))) / 2
                        e.append(math.log(new / old) if new > 0 < old else math.inf)      # the times are the same
                    d.append(e[0] - e[1] if math.isfinite(e[0] + e[1]) else math.inf)
                key = (p["a"], p["b"], p["metric"])
                big[key] = max(big.get(key, 0.0), abs(float(np.mean(d))) if d else 0.0)
    return big


def meter_shifts(R, U):
    """A28: one path's dP read wrong by the share U, the other right, the worse of the two.
    -> {(a, b, metric): shift of the log ratio}"""
    by, out = {(x["round"], c): x for c, f in R["four"].items() for x in f}, {}
    ln = lambda x: -math.log(1 - x) if x < 1 else math.inf  # noqa: E731
    for p in R["pairs"]:
        f = [[by[(r, c)] for r in map(int, p["rounds"].split())] for c in (p["a"], p["b"])]
        share = [abs(np.mean([x["dP"] for x in g]) / np.mean([x["P_act"] for x in g])) if g else math.nan for g in f]
        out[p["a"], p["b"], p["metric"]] = ln(U) if p["metric"] == "E_net" else max(ln(U * x) for x in share) if f[0] else math.nan
    return out


def guards(R, R2, edges, shifts, meter):
    """What may only weaken a verdict, in this order: time check (A22), second reading (A23), tail (A10),
    the meter's error on a switching load (A28)"""
    for p, p2 in zip(R["pairs"], R2["pairs"]):
        assert (p["a"], p["b"], p["metric"]) == (p2["a"], p2["b"], p2["metric"])
        p["verdict_1_per_s"], p["verdict_0_2_s"] = p["verdict"], p2["verdict"]
        p["ratio_0_2_s"] = p2["ratio"]
        p["tail_shift"] = sh = shifts.get((p["a"], p["b"], p["metric"]), math.nan)
        p["meter_shift"] = mt = meter.get((p["a"], p["b"], p["metric"]), math.nan)
        if not edges["ok"]:
            p["verdict"] = "NO VERDICT (time check failed)"
        elif p["verdict"] != "NO VERDICT" and p2["verdict"] != p["verdict"]:
            p["verdict"] = "UNRESOLVED (depends on sampling)"
        elif p["verdict"] in DECIDED:
            room = abs(math.log(p["ratio"])) - p["h"]
            p["verdict"] += ("" if sh < room else ", not robust to a slow meter tail") + \
                            ("" if mt < room else ", not robust to the meter's error on a switching load")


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


def report(R, extra=(), edges=None, R2=None):
    L = ["E6 analysis. Power is as displayed by a meter without a specification (uncalibrated).", TAIL_NOTE, *extra, ""]
    if edges:
        L.append(f"time check (A22): {'pass' if edges['ok'] else 'FAIL, no verdict from this session'}; "
                 f"{edges['unseen']} edges in no video")
        L += [f"  {v}: {100 * x['inside']:.0f} % of {x['edges']} edges between {EDGE[0]} and {EDGE[1]} s, median "
              f"{x['median']:.2f} s{'' if x['ok'] else '  FAIL'}   {x['delays']}" for v, x in edges["videos"].items()]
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
        if "tail_shift" in p:
            L.append(f"        read every 0.2 s: {p['ratio_0_2_s']:.3f} {p['verdict_0_2_s']}; one per second: "
                     f"{p['verdict_1_per_s']}; largest shift by a slow tail {100 * p['tail_shift']:.2f} %, "
                     f"by the meter's error U on one path {100 * p['meter_shift']:.2f} %, room {100 * (abs(math.log(p['ratio'])) - p['h']):.2f} %" if p["ratio"] > 0 else "        no ratio")
    if R2:
        L += ["", "single readings, one per 0.2 s (A23): sd within the window, first half minus second half (mW, mean of the slots)"]
        for c in FOUR:
            f = [x for x in R2["slots"] if x["cond"] == c and math.isfinite(x["sd_read"])]
            if f:
                L.append(f"  {c:6s} sd {1e3 * math.sqrt(np.mean([x['sd_read'] ** 2 for x in f])):6.1f}   half "
                         f"{1e3 * np.mean([x['half_diff'] for x in f]):+6.1f}   n = {len(f)}")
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


def pulsed(kind):
    return kind.startswith("D")


def thin(segs, rd, first):
    """A21: which readings of a film read every 0.2 s are used: all of them in the pulsed loads,
    the first of every whole second (A13) elsewhere"""
    m = np.asarray(first, bool).copy()
    for kind, t0, t1, *_ in segs:
        if pulsed(kind):
            m |= (rd["t"] >= t0) & (rd["t"] < t1)
    return {k: x[m] for k, x in rd.items()}


def judged_changes(segs):
    """A18, A19: the load changes that count, without those into and out of a pulsed load"""
    return [i > 0 and not (pulsed(segs[i][0]) or pulsed(segs[i - 1][0])) for i in range(len(segs))]


def board_repeat(segs):
    """A29, A30: decided from segments.csv and pilot_log.txt, before the film is opened. -> (flagged
    segments, reasons to repeat the pilot)"""
    flag, X = [over_duty(s[4:6], s[6:8]) for s in segs], PILOT2
    clean = lambda k: sum(k(s[0]) and not any(flag[i - 1:i + 2]) and s[8] <= SKEW_MS for i, s in enumerate(segs) if i)  # noqa: E731  s[8]: A30, 0 outside DD
    n, why = sum(j and not f for j, f in zip(judged_changes(segs), flag)), []
    if (t := clean(lambda k: k == X["ref"])) < 3:
        why.append(f"only {t} of 3 {X['ref_name']} loads are undisturbed (A20)")
    if n < X["need"]:
        why.append(f"only {n} of 10 load changes are undisturbed, {X['need']} needed (A19)")
    if (t := clean(pulsed)) < 2:
        why.append(f"only {t} of 3 pulsed loads are undisturbed and in step, 2 needed (A25, A30)")
    return [f"segment {i} {segs[i][0]}: {f}" for i, f in enumerate(flag) if f], why


def pilot_rules(segs, rd, clip, X=PILOT1):
    """Rules P1-P4 and P6 with A1-A3, A6-A9 and A11; X=PILOT2: also A16, A18-A21 and A24-A26.
    segs: (kind, t0, t1, duty, busy0, busy1), board time; pilot 2 also duty0, duty1, mean skew in ms. Ends early, without any P3 or P6 value, if frames must first be read by eye (A7) or
    the time check fails (A8)."""
    R, stop, repeat, eye = {}, [], [], []
    used = {"idle": (), "T": (0, 1), "DD47": (0, 1), "DD80": (0, 1), "DD41": (0, 1)}      # S and D: core 0
    judged = [i > 0 for i in range(len(segs))] if X["pulsed"] else judged_changes(segs)            # A18, A19
    fine = [not X["pulsed"] and pulsed(s[0]) for s in segs]                                     # A21
    flag = [too_busy(used.get(s[0], (0,)), s[4], s[5]) if X["pulsed"] else over_duty(s[4:6], s[6:8]) for s in segs]     # A3, A24
    tc, W = clip["t"], np.where(np.isfinite(clip["Weye"]), clip["Weye"],
                                np.where(clip["Wa"] == clip["Wb"], clip["Wa"], np.nan))
    g = np.isfinite(W)
    tc, W, V, A = tc[g], W[g], clip["V"][g], clip["A"][g]
    if len(tc) < 2 or tc[-1] - tc[0] < 30:
        stop.append("the clip is shorter than 30 s")
    ch = np.flatnonzero(np.diff(W) != 0) + 1
    R["T_u_s"] = float(np.median(np.diff(tc[ch]))) if len(ch) > 1 else math.inf
    R["q_W"] = float(np.round(np.abs(np.diff(W)[ch - 1]).min(), 6)) if len(ch) else math.inf
    if X["q"]:                                         # A16
        R["clip_smallest_change_W"], R["q_W"] = R["q_W"], X["q"]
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
        win = [(b - 20, b)] + [(a + s, b) for s in SETTLE] + (first if i == 0 else [(a + s, a + s + 20) for s in SETTLE]
                                                              if judged[i] else [])
        bad = [w for w in win if not window(t, Wr, ok, *w, step=steps(rd["pts_s"]) if fine[i] else None)[3]]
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
    seen = time_check(segs, t, Wr, ok, end, unread)
    R["step_seen_s"] = {i: x for i, x in seen.items() if judged[i]}
    if not X["pulsed"]:
        R["step_seen_pulsed_s"] = {i: x for i, x in seen.items() if not judged[i]}      # printed, not judged
    seen = R["step_seen_s"]
    late = [i for i, x in seen.items() if not X["lo"] <= x <= X["hi"]]
    R["time_check"] = f"FAIL at load changes {late}" if late else f"pass, {len(seen)} of {sum(judged)} load changes"
    if late:
        eye += [f"load change {i}: {n} rejected frames near it not yet read by eye" for i in late
                if (n := untried(segs[i][1] - STEP_S, segs[i][1] + 5))]
        return R
    if len(seen) < X["need"]:
        repeat.append(f"time check: only {len(seen)} of {sum(judged)} load changes can be checked ({X['need']} needed)")
        return R
    n20 = float(np.std([mean(*w) for w in first], ddof=1))
    R["tol_W"] = tol = min(WANDER_W, max(FLOOR_W, R["q_W"], 0.0 if flag[0] else 3 * n20))         # A6
    # P3: one settling time that fits EVERY change; flagged segments are left out (A3)
    use = [i for i in range(1, len(segs)) if judged[i] and not flag[i]]
    miss = {s: np.array([mean(segs[i][1] + s, segs[i][1] + s + 20) - end[i] for i in use]) for s in SETTLE}
    step = np.array([math.nan if unread_end[i - 1] else end[i] - end[i - 1] for i in use])          # A7
    R["P3_worst_miss_W"] = {s: round(float(np.abs(m).max()), 5) if len(m) else math.nan for s, m in miss.items()}
    if not X["pulsed"]:                                                                    # A27: decides nothing
        f_ = lambda s, m: f"{-100 * (miss[s][m] * step[m]).sum() / (step[m] ** 2).sum():+.1f}" if m.any() else "none"  # noqa: E731
        R["lag_share_percent"] = {s: f"up {f_(s, step > 0)}, down {f_(s, step < 0)}, pooled {f_(s, np.isfinite(step))}" for s in SETTLE}
    settle = 30
    if len(use) < X["need"]:
        R["P3"] = "not decided"
        repeat.append(f"P3: only {len(use)} of {sum(judged)} load changes are undisturbed ({X['need']} needed)")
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
    dp = [(s[0], P[i] - (P[i - 1] + P[i + 1]) / 2, s[3], not any(flag[i - 1:i + 2]), s[8] if len(s) > 8 else 0.0)
          for i, s in enumerate(segs) if s[0] != "idle" and i + 1 < len(segs)]
    R["dP_W"] = [(k, round(x, 5), d, "used" if c else "disturbed, not used") for k, x, d, c, _ in dp]
    S = [x for k, x, _, c, _ in dp if k == X["ref"] and c]                                         # A20: T
    if len(S) < 3:
        repeat.append(f"P6: only {len(S)} undisturbed {X['ref_name']} loads (3 needed)")
        return R
    sd = float(np.std(S, ddof=1))
    R[f"sd_{X['ref']}_W"] = sd
    if not sd <= 0.020:
        stop.append(f"P6: sd of the {X['ref_name']} dPs is {1e3 * sd:.1f} mW (> 20)")
    lim = max(R["q_W"], FLOOR_W) + {4: 2.24, 3: 2.31}[len(S)] * sd      # 2 x sqrt(1 + 1/n)
    n = 0
    for k, x, d, clean, skew in dp:
        if not pulsed(k):
            continue
        if not clean:
            R["P6"].append(f"{k}: inconclusive (disturbed segment, not used)")
            continue
        if not X["pulsed"] and not skew <= SKEW_MS:                              # A26
            R["P6"].append(f"{k}: inconclusive (cores not in step: mean skew {skew:.2f} ms, limit {SKEW_MS:.0f})")
            continue
        n += 1
        known = d * float(np.mean(S))
        m = x - known
        if not X["pulsed"]:                                                      # A28
            R["U"] = max(R.get("U", 0.0), (abs(m) + lim) / abs(known))
        if not abs(m) <= lim:
            res = "MISSED"
            stop.append(f"P6: {k} misses its known answer by {1e3 * m:+.1f} mW (limit {1e3 * lim:.1f})")
        elif not X["pulsed"] and not lim <= P6_CAP * known:                      # A25 (b)
            res = "CANNOT DECIDE, counts as missed (limit over 20 % of the known answer)"
            stop.append(f"P6: {k}: the limit is {100 * lim / abs(known):.1f} % of the known answer (> 20): counts as missed (A25)")
        else:                                                                  # A1
            res = "passed" if lim <= CONCLUSIVE * known else "inconclusive (limit over 10 % of the known answer)"
        R["P6"].append(f"{k}: miss {1e3 * m:+.1f} +- {1e3 * lim:.1f} mW = {100 * m / known:+.1f} +- "
                       f"{100 * lim / abs(known):.1f} % of {1e3 * known:.1f} mW: {res}")
    if not X["pulsed"] and n < 2:                                                # A25 (a)
        repeat.append(f"P6: only {n} of the pulsed loads could be judged (2 needed)")
    return R


def decision(R):
    if R["eye_first"]:
        return "NONE YET: read the rejected frames of the windows in eye_first by eye, then run again (A7)"
    if R.get("time_check", "").startswith("FAIL"):
        return "TIME CHECK FAILED: P3 and P6 are not evaluated (A8)"
    return "STOP and redesign" if R["stop"] else "REPEAT the pilot (disturbed)" if R["repeat"] else "go on"


# ------------------------------------------------------------------- self-test
def same_text(a, b):
    """equal text, with numbers equal within 1e-6: the last digits of a fit differ from one NumPy to another"""
    n = r"[-+]?\d+\.?\d*(?:[eE][-+]?\d+)?"
    x, y = re.findall(n, a), re.findall(n, b)
    return re.split(n, a) == re.split(n, b) and len(x) == len(y) and all(abs(float(p) - float(q)) <= 1e-6 for p, q in zip(x, y))


def fake_readings(tr, rng, noise, blocks, phase=0.3, dt=1.0):
    """1 frame per dt (s) over [t0, t1); tr(t) = true power. Displayed like the meter does."""
    t = np.arange(round((blocks[1] - blocks[0]) / dt)) * dt + blocks[0] + phase
    W = np.array([tr(x) for x in t]) + rng.normal(0, noise, len(t))
    A = np.round(W / 12.05, 5)
    V = np.full(len(t), 12.05)
    W = np.round(V * A, 5)
    n = np.full(len(t), np.nan)
    return dict(video=np.full(len(t), "v1"), t=t, t_pc=t + 1000, pts_s=t.copy(), V=V, A=A, Wa=W.copy(), Wb=W.copy(), Weye=n, eye=np.zeros(len(t), bool))


R1 = ["X1000", "N1000", "SHAM", "X1", "N1", "T1000", "K1000", "L1000"]
R3 = ["N1000", "X1000", "L1000", "N1", "SHAM", "K1000", "X1", "T1000"]


def fake_loads(slots, idles):
    """loads.csv of a made-up session: what lies between the runs and the idles is 'wait'"""
    p = [dict(t0_s=x["t0_s"], t1_s=x["t_end_s"], kind="run", cond=x["cond"], cores=x["cores"], block=0, slot=x["slot"]) for x in slots]
    p += [dict(t0_s=x["w0_s"] - 10, t1_s=x["w1_s"], kind="idle", cond="", cores="", block=0, slot="") for x in idles]
    p.sort(key=lambda r: r["t0_s"])
    out = []
    for a, b in zip(p, p[1:] + [None]):
        out.append(a)
        if b and b["t0_s"] - a["t1_s"] > 0.01:
            out.append(dict(a, t0_s=a["t1_s"], t1_s=b["t0_s"], kind="wait", cond="", cores="", slot=""))
    return out


def fake_session(dp, tus, seed=1, noise=0.004, scatter=0.003, drift=0.0, void=(), spare=(), dt=1.0, extra=None):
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
                              t0_s=t, t_end_s=t + 70, w0_s=t + 10, w1_s=t + 70, idle_before=len(idles) - 1, idle_after=len(idles),
                              t_img_us=tus.get(c, 0) * (1 + rng.normal(0, 0.001)), void_why="test" if v else "",
                              busy0=0.0 if c == "SHAM" else 1.0, busy1=1.0 if c == "T1000" else 0.0,
                              cores="0+1" if c == "T1000" else "0"))
            t += 70
            idle()
        blk += 1
        t += 70

    def tr(x):
        p = 3.2 + drift * x
        if extra:
            p += extra(x)
        for a, b, q in seg:
            if a <= x < b:
                return p + q
        return p
    return slots, idles, fake_readings(tr, rng, noise, (0, t), dt=dt, phase=0.3 if dt == 1 else 0.02)


KINDS = [("idle", 120), ("S", 60), ("idle", 120), ("T", 60), ("idle", 120), ("D47", 60), ("idle", 60),
         ("S", 60), ("idle", 60), ("D80", 60), ("idle", 60), ("S", 60), ("idle", 60), ("S", 60), ("idle", 60)]


def carry(t0, lev, tail, tail_s, rising, tau=None):
    """What a slow meter still misses at the start of each piece (start times t0, true levels lev):
    a fast part that dies out with tau, and a share tail of every step that dies out with tail_s.
    Rising: only steps up have a tail; a fall ends the old one. tau None: no fast part."""
    fast, tl = [0.0], [0.0]
    for i in range(1, len(lev)):
        dt, st = t0[i] - t0[i - 1], lev[i - 1] - lev[i]
        f, s_ = fast[-1] * math.exp(-dt / tau) if tau else 0.0, tl[-1] * math.exp(-dt / tail_s)
        down = rising and st > 0
        fast.append(f + s_ + st if down else f + (1 - tail) * st)
        tl.append(0.0 if down else s_ + tail * st)
    return fast, tl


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
    fast, tl = carry([s_[1] for s_ in segs], lev, tail, tail_s, rising, tau)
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


def fake_pilot2(tau=0.15, tail=0.0, tail_s=60.0, sd=0.0005, noise=0.003, wander=0.0, late=0.0, seed=3, busy=None,
                extra=None, slice_s=0.030, duty=(0.5, 0.5), X=PILOT2, raw=False, skew=None):
    """A made-up pilot 2 as the display shows it: a new value every 0.221 s, each the mean of the last
    slice_s seconds, in steps of 5.8 mW. On a pulsed load the slices catch it on or off, so the display
    swings; that is what pilot 1 ran into. Read every 0.2 s. late: false time stamps (s);
    extra: {segment: W added}; duty: true duty of each core in the pulsed loads; skew: {segment: mean skew,
    ms} (as logged, the made-up power does not follow it). The levels are made up."""
    rng = np.random.default_rng(seed)
    one = {"idle": 0.0, "S": 0.09, "T": 0.18}
    t, segs, lev = 0.0, [], []
    for i, (k, n) in enumerate(KINDS2):
        d = {"idle": 0.0, "S": 1.0, "T": 1.0}.get(k, sum(duty) / 2)
        own = {"idle": (0.0, 0.0), "S": (1.0, 0.0), "T": (1.0, 1.0)}.get(k, duty)
        segs.append((k, t, t + n, d, *(busy or {}).get(i, own), *own, (skew or {}).get(i, 0.05 if pulsed(k) else 0.0)))
        lev.append((one[k] if k in one else d * one["T"]) + (rng.normal(0, sd) if k != "idle" else 0) + (extra or {}).get(i, 0.0))
        t += n
    t0 = np.array([s[1] for s in segs])
    fast, tl = (np.array(x) for x in carry(t0, lev, tail, tail_s, False, tau))
    slow = np.zeros(int(t) + 2)
    if wander:
        a = math.exp(-1 / 60)
        slow[0] = rng.normal(0, wander)
        for x in range(1, len(slow)):
            slow[x] = a * slow[x - 1] + rng.normal(0, wander * math.sqrt(1 - a * a))
    ph, frame, off = rng.random() * 0.221, rng.random() / 30, rng.random()       # off: video against board clock
    up = np.arange(-1, int(t / 0.221) + 2) * 0.221 + ph             # when the display changes
    x = np.clip(up, 0, t - 1e-6)
    j = np.searchsorted(t0, x, "right") - 1
    u = x - t0[j]
    P = 1.80 + slow[x.astype(int)] + np.array(lev)[j] + fast[j] * np.exp(-u / tau) + tl[j] * np.exp(-u / tail_s)
    for i, (k, *_) in enumerate(segs):
        if pulsed(k):
            T, m = float(k[2:]) / 1e3, np.flatnonzero((j == i) & (u >= slice_s))
            on = lambda y, w: np.floor(y / T) * w * T + np.minimum(y % T, w * T)  # noqa: E731  busy time up to y
            for w in duty:
                P[m] += one["T"] / 2 * ((on(u[m], w) - on(u[m] - slice_s, w)) / slice_s - w)
    shown = np.round(np.round((P + rng.normal(0, noise, len(P))) / 0.0058) * 0.0058, 3)

    def frames(a, b, dt):
        pts = np.arange(math.ceil((a + off) / dt), int((b + off) / dt)) * dt + frame
        x_ = pts - off
        W = shown[np.searchsorted(up, x_, "right") - 1]
        V = np.full(len(x_), 12.15)
        return dict(t=x_, t_pc=pts, pts_s=pts.copy(), V=V, A=np.round(W / V, 3), Wa=W, Wb=W.copy(),
                    Weye=np.full(len(x_), np.nan), eye=np.zeros(len(x_), bool))
    rd, cl = frames(0, t, 0.2), frames(20, 80, 1 / 30)
    W = cl["Wa"]
    half = np.flatnonzero(np.diff(W))[::7] + 1                       # a half-written digit now and then
    W[half] += 0.001
    cl["Wb"] = W.copy()
    rd["t"] = rd["t"] + late
    if raw:
        return segs, rd, cl
    first, _ = one_per_step([dict(video="v", pts_s=x_) for x_ in rd["pts_s"]])
    return pilot_rules(segs, thin(segs, rd, first), cl, X)


def simulate2(n=300):
    """The same question for pilot 2 (addendum 3). Made-up data, not a measurement."""
    print(f"made-up pilots with the loads of pilot 2, {n} per row; steps 0.09 W (one core), 0.18 W (two); the display\n"
          "shows the mean of the last 30 ms, new every 0.221 s, in steps of 5.8 mW, reading noise 3 mW.\n"
          "slow = slow drift of the board (sd, mW); T sd = scatter between the loads (sd, mW).\n"
          "P6 ok = no pulsed load missed and none inconclusive.")
    print("over 20 % = limit over 20 % of the known answer, counts as missed (A25). lag share = pooled, at 10 s (A27): mean +- sd.\n")
    print("meter                      slow  T sd   go on     time check   P3 stop   P6: ok   inconcl.   missed     over 20 %   lag share, %")
    for name, kw, w, sd in (
            ("good", {}, 0, 0.5), ("good", {}, 0, 1.0), ("good", {}, 0, 2.0), ("good", {}, 3, 0.5), ("good", {}, 5, 0.5), ("good", {}, 8, 0.5),
            ("clock 1 s early", dict(late=-1.0), 0, 0.5), ("clock 1 s late", dict(late=1.0), 0, 0.5),
            ("clock 3 s early", dict(late=-3.0), 0, 0.5), ("clock 3 s late", dict(late=3.0), 0, 0.5),
            ("lag 4 s", dict(tau=4.0), 0, 0.5), ("tail 10 %, 60 s", dict(tail=0.1), 0, 0.5),
            ("tail 30 %, 20 s", dict(tail=0.3, tail_s=20.0), 0, 0.5), ("tail 30 %, 60 s", dict(tail=0.3), 0, 0.5),
            ("tail 30 %, 300 s", dict(tail=0.3, tail_s=300.0), 0, 0.5),
            *((f"tail {a} %, {b} s", dict(tail=a / 100, tail_s=float(b)), 0, 0.5) for a, t in ((50, (60, 120, 300, 600)), (70, (120, 300, 600))) for b in t),
            ("DD80 reads 15 mW high", dict(extra={7: 0.015}), 0, 0.5)):
        r = [fake_pilot2(seed=5000 + k, wander=w / 1e3, sd=sd / 1e3, **kw) for k in range(n)]
        pc = lambda f: f"{100 * sum(bool(f(x)) for x in r) / n:5.1f} %"  # noqa: E731
        p6 = lambda x, y: any(y in z for z in x["P6"])  # noqa: E731

        def share(r):
            v = [float(x["lag_share_percent"][10].split("pooled ")[1]) for x in r if "lag_share_percent" in x]
            return f"{np.mean(v):+5.1f} +- {np.std(v):.1f}" if len(v) > 1 else "-"
        print(f"{name:26s} {w:3d}   {sd:.1f}  {pc(lambda x: decision(x) == 'go on')}  {pc(lambda x: 'FAIL' in x['time_check'])}"
              f"      {pc(lambda x: x['P3'].startswith('lag'))}   {pc(lambda x: x['P6'] and all(z.endswith('passed') for z in x['P6']))}"
              f"  {pc(lambda x: p6(x, 'inconclusive') and not p6(x, 'MISSED') and not p6(x, 'CANNOT'))}    {pc(lambda x: p6(x, 'MISSED'))}"
              f"    {pc(lambda x: p6(x, 'CANNOT DECIDE'))}     {share(r)}")
    return 0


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

    def refused(fn):
        try:
            fn()
        except SystemExit as e:
            return str(e)
        return ""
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

    def main_files(s, i, rd, shift=0.0, q=0.006, change=None, cut=None, U=0.10, end=math.inf, stop=()):
        """through the files; shift: clock misread (s); change(readings), cut: start of a second video;
        end: the display shows END from here on; stop: the tables that end there"""
        off = 1.7e9
        with tempfile.TemporaryDirectory() as d:
            w = lambda f_, x: write_csv(os.path.join(d, f_), x)  # noqa: E731
            w("slots.csv", s)
            w("idles.csv", i)
            w("loads.csv", fake_loads(s, i))
            w("display.csv", [dict(pc_unix_s=off + x * (1 + 2e-5), board_mono_s=x, kind="END" if x >= end else "", slot="",
                                   repeat=0, text="") for x in np.arange(0, 4400, 60.0)])
            v = lambda x: "v2" if cut and x >= cut else "v1"  # noqa: E731
            rr = [dict(video=v(rd["t"][k]), pts_s=rd["t"][k] * (1 + 2e-5), V=rd["V"][k], A=rd["A"][k], Wa=rd["Wa"][k], Wb=rd["Wb"][k], Weye="")
                  for k in range(len(rd["t"]))]
            if change:
                change(rr)
            w("readings.csv", [r for r in rr if "readings" not in stop or r["pts_s"] < end])
            w("check_frames.csv", [dict(video=x, frames=100, errors=0, all_by_eye=0) for x in ("v1", "v2")])
            w("clock.csv", [dict(video=v(x), pts_s=x, pc_unix_s=f"{off + x + (shift if v(x) == v(9e9) else 0):.4f}") for x in np.arange(1, min(4400, end) if "clock" in stop else 4400, 60.0)])
            with open(os.path.join(d, "rules.json"), "w") as f:
                json.dump(dict(q_W=q, sync=True, **({} if U is None else dict(U=U))), f)
            R = run_main(d, quiet=True)
            with open(os.path.join(d, "e6_analysis.txt")) as f:
                return R, f.read()
    s5 = fake_session(base, tus, dt=0.2)
    R, x = main_files(*s5)
    check("same verdicts through the files", V(R, "X1000", "T1000") == ("LOSES", "WINS") and V(R, "X1", "N1") == ("LOSES", "LOSES"))

    print("main session: nothing after END (A34)")
    last = max(x_["t_end_s"] for x_ in s5[0])
    e_ = 60.0 * math.ceil((last + 50) / 60)                                             # the idle after the last slot is needed
    check("clock readings or meter readings after END are refused", last < e_ < s5[2]["t"].max() - 1 and all(
        "after END (A34)" in refused(lambda: main_files(*s5, end=e_, stop=k_)) for k_ in ((), ("clock",), ("readings",))), f"last slot ends at {last:.0f} s, END {e_:.0f} s")
    R_, x_ = main_files(*s5, end=e_, stop=("clock", "readings"))
    check("  tables that end at END give the same verdicts", [p_["verdict"] for p_ in R_["pairs"]] == [p_["verdict"] for p_ in R["pairs"]] and "time check (A22): pass" in x_)
    check("  the first END counts, none = no end", session_end([dict(pc_unix_s=x_, kind=k_) for x_, k_ in ((1, "RUN"), (7, "END"), (9, "END"))]) == 7 and
          session_end([dict(pc_unix_s="1", kind="RUN")]) == math.inf)

    print("main session: time check (A22)")
    check("good session: every edge seen, 64 of them less SHAM", "time check (A22): pass" in x and "100 % of 56 edges" in x)
    R, y = main_files(*s5, shift=3.0)
    check("clock 3 s wrong: no verdict at all", all(p["verdict"].startswith("NO VERDICT") for p in R["pairs"]) and "FAIL" in y and
          headline(R["pairs"]).startswith("NOT"))
    R, y = main_files(*s5, shift=3.0, cut=2125)
    check("  in one of two videos: the same", all(p["verdict"].startswith("NO VERDICT") for p in R["pairs"]) and
          "v1: 100 %" in y and "v2: 0 %" in y)
    W_, ok_ = accept(s5[2], True)
    one_ = {k: v[one_per_step([dict(video="v", pts_s=z) for z in s5[2]["pts_s"]])[0]] for k, v in s5[2].items()}
    swing = dict(one_, Wa=one_["Wa"] + 0.15 * np.sin(2 * np.pi * one_["t"] / 7.3))        # a load that swings inside the batch
    ec = lambda r_, s_=s5[0]: edge_check(s_, dict(r_, Wb=r_["Wa"]), r_["Wa"], np.isfinite(r_["Wa"]))  # noqa: E731
    e_ = ec(swing)
    check("a swing of +-0.15 W does not fail it; three readings in a row over 25 % would",
          e_["ok"] and any(not x_ for x_ in [0 <= d_ <= 2 for d_ in time_check(
              [("idle", a_["t0_s"] - 50, a_["t0_s"]) if k_ % 2 == 0 else ("run", a_["t0_s"], a_["t_end_s"]) for a_ in s5[0][:8] for k_ in (0, 1)],
              swing["t"], swing["Wa"], np.isfinite(swing["Wa"]), [3.2, 3.55] * 8, [False] * 16).values()]))
    t_ = [float(x_["t0_s"]) for x_ in s5[0] if x_["cond"] != "SHAM"]

    def blank(n_):
        W2 = one_["Wa"].copy()
        for z in t_[:n_]:
            W2[np.abs(one_["t"] - z - 13) <= 5] = np.nan      # 10 of the 40 s, not at the edge itself
        return ec(dict(one_, Wa=W2))
    a_, b_ = blank(11), blank(12)
    check("edges that cannot be read count as outside: 45 of 56 is enough, 44 is not", a_["ok"] and not b_["ok"] and
          abs(b_["videos"]["v1"]["inside"] - 44 / 56) < 1e-9)
    check("the edge is placed right on hand-made data", edge(np.arange(-20, 21.0), np.where(np.arange(-20, 21) >= 1, 2.0, 1.0), 0.0) == 1.0)
    check("  SHAM slots have no edge", sum(v["edges"] for v in ec(one_, [x_ for x_ in s5[0] if x_["cond"] == "SHAM"])["videos"].values()) == 0)

    print("main session: second reading (A23)")
    check("both readings are printed, with sd and halves per condition", "read every 0.2 s:" in x and "  SHAM   sd" in x and "  T1000  sd" in x)
    R = main_files(*s5)[0]
    check("  the main analysis is the one per second", abs(R["slots"][0]["P_act"] - R["slots"][0]["idle_before"] - 0.38) < 0.01 and
          R["slots"][0]["want"] == 60)

    def lean(rr):                                        # the first frame of every second reads T1000 too high
        for r in rr:
            p_ = float(r["pts_s"])
            if any(z["w0_s"] - 10 <= p_ <= z["w1_s"] for z in s5[0] if z["cond"] == "T1000") and steps(p_) % 5:
                r["Wa"] = r["Wb"] = round(float(r["Wa"]) - 0.30, 5)
                r["A"] = r["Wa"] / 12.05
    R, y = main_files(*s5, change=lean)
    p_ = next(p for p in R["pairs"] if (p["a"], p["b"], p["metric"]) == ("X1000", "T1000", "E_net"))
    check("verdicts that differ: UNRESOLVED (depends on sampling)", p_["verdict"] == "UNRESOLVED (depends on sampling)" and
          p_["verdict_1_per_s"] == "WINS" != p_["verdict_0_2_s"], f"{p_['verdict_1_per_s']} against {p_['verdict_0_2_s']}")
    check("  the other pairs keep theirs", V(R, "X1", "N1") == ("LOSES", "LOSES"))
    mk = lambda v_, r_=0.5: dict(a="a", b="b", metric="E_net", verdict=v_, ratio=r_, h=0.1)  # noqa: E731

    def after(v1, v2, ok_=True, sh=0.0, r_=0.5, mt=0.0):
        P1, P2 = mk(v1, r_), mk(v2)
        guards(dict(pairs=[P1]), dict(pairs=[P2]), dict(ok=ok_), {("a", "b", "E_net"): sh}, {("a", "b", "E_net"): mt})
        return P1["verdict"]
    check("it can only weaken", after("NO VERDICT", "WINS") == "NO VERDICT" and after("UNRESOLVED", "WINS").startswith("UNRESOLVED") and
          after("WINS", "NO VERDICT").startswith("UNRESOLVED") and after("WINS", "WINS") == "WINS" and
          after("WINS", "WINS", False).startswith("NO VERDICT"))

    print("main session: tail guard (A10)")
    room = math.log(2) - 0.1
    check("shift just under and at the room of the verdict", after("WINS", "WINS", sh=room - 1e-9) == "WINS" and
          after("WINS", "WINS", sh=room) == "WINS, not robust to a slow meter tail" and
          after("LOSES", "LOSES", sh=0.6, r_=2.0) == "LOSES, not robust to a slow meter tail" and
          after("LOWER", "LOWER", sh=math.nan) == "LOWER, not robust to a slow meter tail" and after("UNRESOLVED", "UNRESOLVED", sh=9) == "UNRESOLVED")
    s, i, rd = fake_session(base, tus, scatter=0.0, noise=0.0)
    ld = fake_loads(s, i)
    R = analyze(s, i, rd, Q_W, True)
    sh = tail_shifts(R, s, i, ld)
    check("no tail, no shift", max(tail_shifts(R, s, i, ld, tails=[(0.0, 60.0)]).values()) < 1e-12)
    # the same by brute force: every step of the session leaves 30 or 70 % of itself behind
    lev = [next((x["P_act"] for x in R["slots"] if x["slot"] == r["slot"]), 3.2) if r["kind"] == "run" else 3.2 for r in ld]
    got, got30 = {}, {}
    for part, tau in TAILS:
        for up in (False, True):
            tt = np.arange(0, ld[-1]["t1_s"], 0.05)
            D, miss_, prev, j = np.empty(len(tt)), 0.0, lev[0], 0
            for k, x in enumerate(tt):
                miss_ *= math.exp(-0.05 / tau)
                while j + 1 < len(ld) and x >= ld[j + 1]["t0_s"] - 1e-9:
                    j += 1
                    st = lev[j] - prev
                    miss_ = 0.0 if up and st < 0 else miss_ + part * st
                    prev = lev[j]
                D[k] = prev - miss_
            mw = lambda a, b: float(D[(tt >= a - 1e-9) & (tt < b - 1e-9)].mean())  # noqa: E731
            E = {}
            for z in s:
                a_, b_ = (i[z[q]] for q in ("idle_before", "idle_after"))
                pa = mw(z["w0_s"], z["w1_s"])
                E[z["round"], z["cond"]] = (pa, pa - (mw(a_["w0_s"], a_["w1_s"]) + mw(b_["w0_s"], b_["w1_s"])) / 2)
            for a_, b_ in PAIRS + STEPS:
                for n_, met in enumerate(("E_tot", "E_net")):
                    ref = [np.log(base[a_] + 3.2 * (1 - n_)) - np.log(base[b_] + 3.2 * (1 - n_))]
                    d_ = abs(np.mean([math.log(E[r, a_][n_] / E[r, b_][n_]) for r in (1, 2, 3, 4)]) - ref[0])
                    got[a_, b_, met] = max(got.get((a_, b_, met), 0), d_)
                    if part == 0.30:
                        got30[a_, b_, met] = max(got30.get((a_, b_, met), 0), d_)
    check("the replay agrees with a step-by-step one", all(abs(got[k] - sh[k]) < 3e-4 for k in sh) and max(sh.values()) > 0.002,
          "largest shift %.2f %%, largest difference %.3f %%" % (100 * max(sh.values()), 100 * max(abs(got[k] - sh[k]) for k in sh)))
    check("  the 70 % tails of A27 are in it and count: larger than any 30 % tail for some pair", len(TAILS) == 8 and
          TAILS[5:] == [(0.7, 120.0), (0.7, 300.0), (0.7, 600.0)] and any(sh[k] > got30[k] + 1e-3 for k in sh) and
          all(sh[k] > got30[k] - 3e-4 for k in sh), "largest 30 %% shift %.2f %%, with 70 %% %.2f %%" % (100 * max(got30.values()), 100 * max(sh.values())))
    k = ("X1000", "T1000", "E_tot")
    n = next(q for q, r in enumerate(ld) if r["kind"] == "wait")
    ld2 = [dict(r) for r in ld]
    ld2[n].update(kind="check", cond="T1000")
    check("a correctness pass in a gap counts with the power of its path", tail_shifts(R, s, i, ld2) != sh)
    ld2[n]["t1_s"] -= 5
    check("  a hole in loads.csv is refused", "hole" in refused(lambda: tail_shifts(R, s, i, ld2)))
    fine5 = fake_session(base, dict(tus, T1000=tus["X1000"] * 3.58 / 3.80 / 1.007), scatter=0.0005, noise=0.001, dt=0.2)
    R, y = main_files(*fine5, U=1e-6)
    p_ = next(p for p in R["pairs"] if (p["a"], p["b"], p["metric"]) == k)
    check("a narrow win or loss is marked, a wide one is not", p_["verdict"] == "LOSES, not robust to a slow meter tail" and
          V(R, "X1", "N1") == ("LOSES", "LOSES") and p_["verdict_1_per_s"] == p_["verdict_0_2_s"] == "LOSES" and "not robust" in y,
          f"ratio {p_['ratio']:.4f}, h {100 * p_['h']:.2f} %, shift {100 * p_['tail_shift']:.2f} %")
    print("main session: the meter's error on a switching load (A28)")
    sw = ", not robust to the meter's error on a switching load"
    check("shift just under and at the room; both words together; nothing on UNRESOLVED", after("WINS", "WINS", mt=room - 1e-9) == "WINS" and
          after("WINS", "WINS", mt=room) == "WINS" + sw and after("LOSES", "LOSES", mt=0.6, r_=2.0) == "LOSES" + sw and
          after("WINS", "WINS", sh=room, mt=room) == "WINS, not robust to a slow meter tail" + sw and after("LOWER", "LOWER", mt=math.nan) == "LOWER" + sw and
          after("UNRESOLVED", "UNRESOLVED", mt=9) == "UNRESOLVED" and after("WINS", "LOSES", mt=9) == "UNRESOLVED (depends on sampling)" and
          after("WINS", "WINS", False, mt=9).startswith("NO VERDICT"))
    s, i, rd = fake_session(base, tus, scatter=0.0, noise=0.0)
    mt = meter_shifts(analyze(s, i, rd, Q_W, True), 0.20)
    check("by hand: E_net -ln(0.8); E_tot from the path with the larger share of dP", abs(mt["X1000", "T1000", "E_net"] - 0.223144) < 1e-6 and
          abs(mt["X1000", "T1000", "E_tot"] + math.log(1 - 0.2 * 0.60 / 3.80)) < 1e-4 and
          abs(mt["X1000", "N1000", "E_tot"] + math.log(1 - 0.2 * 0.38 / 3.58)) < 1e-4)
    close = fake_session(dict(base, N1000=0.38), dict(tus, N1000=tus["X1000"] * 1.25), scatter=0.0005, noise=0.001, dt=0.2)
    R, y = main_files(*close, U=0.10)
    R2_, _ = main_files(*close, U=0.30)
    check("through the files: a win of 20 % holds with U = 10 %; with 30 % only E_net gets the words", V(R, "X1000", "N1000") == ("WINS", "WINS") and
          V(R2_, "X1000", "N1000") == ("WINS", "WINS" + sw) and headline(R2_["pairs"]).startswith("NOT"), str(V(R2_, "X1000", "N1000")))
    check("  U missing, 0 or over 40 % in rules.json is refused", all("A28" in refused(lambda: main_files(*s5, U=z)) for z in (None, 0, 0.5)))
    check("q of the main session is 6 mW (A16)", R["B"] == 0.006 and "A16" in refused(lambda: main_files(*s5, q=0.001)))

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

    print("pilot 1 stays as committed")
    check("same_text: numbers within 1e-6, everything else exactly", same_text("a = 0.40081638958872645 s", "a = 0.4008163896287442 s") and
          not same_text("a = 0.400816", "a = 0.400819") and not same_text("a = 1 s", "b = 1 s") and not same_text("x 1", "x 1 2") and
          not same_text("pass, 10 of 10", "pass, 9 of 10"))
    here = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "e6", "pilot")
    with tempfile.TemporaryDirectory() as d:
        for f_ in ("segments.csv", "display.csv", "clock.csv", "readings.csv", "clip.csv"):
            shutil.copy(os.path.join(here, f_), d)
        with open(os.path.join(d, "time_check_failures.txt"), "w") as f:
            f.write("the first of the two\n")
        with open(os.path.join(here, "e6_pilot_rules.txt"), newline="") as f:
            check("results/e6/pilot gives its committed e6_pilot_rules.txt again (numbers within 1e-6, text exactly)",
                  same_text(run_pilot(d, quiet=True)[1], f.read().replace("\r\n", "\n")))
        check("  and cannot be judged by the rules of pilot 2", "A17" in refused(lambda: run_pilot2(d, quiet=True)))

    print("addendum 3, pilot 2: time check A18")
    N2 = 30
    good2 = [fake_pilot2(seed=k) for k in range(N2)]
    check("perfect clock, pulsed loads: passes, 10 of 10 changes", all(r["time_check"] == "pass, 10 of 10 load changes" for r in good2))
    rs = [fake_pilot2(seed=k, X=PILOT1) for k in range(N2)]
    check("  the rule of pilot 1 fails most of the same pilots", sum("FAIL" in r["time_check"] for r in rs) > N2 / 2,
          f"{sum('FAIL' in r['time_check'] for r in rs)} of {N2}")
    check("  the 6 pulsed changes are printed, not judged", all(sorted(r["step_seen_pulsed_s"]) == [3, 4, 7, 8, 11, 12] for r in good2) and
          any(not -0.2 <= x <= 2 for r in good2 for x in r["step_seen_pulsed_s"].values()))
    for x in (3.0, -3.0):
        rs = [fake_pilot2(seed=k, late=x) for k in range(N2)]
        check(f"clock {x:+.0f} s wrong: fails, no P3 or P6 value", all(decision(r).startswith("TIME CHECK") and
              "P3_worst_miss_W" not in r and "dP_W" not in r and not r["P6"] for r in rs))
    rs = [[fake_pilot2(seed=k, late=-1.6, X=x) for k in range(N2)] for x in (PILOT2, dict(PILOT2, lo=-2.0))]
    check("clock 1.6 s early: fails; the old limit of -2 s lets it pass", all("FAIL" in r["time_check"] for r in rs[0]) and
          all("pass" in r["time_check"] for r in rs[1]))

    def two_with(change, X=PILOT2, **kw):
        g_, r_, c_ = fake_pilot2(raw=True, **kw)
        change(g_, r_)
        first_ = one_per_step([dict(video="v", pts_s=x_) for x_ in r_["pts_s"]])[0]
        return pilot_rules(g_, thin(g_, r_, first_), c_, X)
    R = two_with(lambda g_, r_: blind(5, keep=0)(g_, r_))
    check("one unreadable S: 8 changes left, enough", R["time_check"] == "pass, 8 of 10 load changes" and decision(R) == "go on" and
          len(R["P6"]) == 3)
    R = two_with(lambda g_, r_: [blind(x, keep=0)(g_, r_) for x in (5, 13)])
    check("  two: 6 left, repeat the pilot", decision(R).startswith("REPEAT") and "8 needed" in R["repeat"][0])

    print("addendum 3, pilot 2: q (A16), P3 (A19), P6 (A20)")
    R = good2[0]
    check("q is 6 mW although the clip has changes of 1 mW", all(r["q_W"] == 0.006 and r["clip_smallest_change_W"] <= 0.0011 and
                                                         r["tol_W"] >= 0.006 for r in good2))
    check("a good meter goes on", all(decision(r) == "go on" for r in good2))
    check("  and the test is decidable: all three pulsed loads passed in most pilots",
          sum(all(x.endswith("passed") for x in r["P6"]) for r in good2) > 0.8 * N2, R["P6"][0])
    f = [x[1] for x in R["dP_W"] if x[0] == "T"]
    check("the known answer is half of the three T, the limit 6 mW + 2.31 sd", len(f) == 3 and all(
        f"+- {1e3 * (0.006 + 2.31 * np.std(f, ddof=1)):.1f} mW" in x and f"of {500 * np.mean(f):.1f} mW" in x for x in R["P6"]))
    R = fake_pilot2(extra={5: 0.06, 13: -0.04})
    check("a wrong S does not touch P6", decision(R) == "go on" and len(R["P6"]) == 3 and "sd_S_W" not in R and R["sd_T_W"] < 0.003)
    for i_, k_ in ((3, "DD47"), (7, "DD80"), (11, "DD41")):
        R = fake_pilot2(extra={i_: 0.02})
        check(f"{k_} reads 20 mW high: missed, stop", decision(R).startswith("STOP") and any(x.startswith(k_) and "MISSED" in x for x in R["P6"])
              and sum("MISSED" in x for x in R["P6"]) == 1)
    rs = [r for r in (fake_pilot2(seed=k, sd=0.004) for k in range(N2)) if r["sd_T_W"] > 0.0025 and not r["stop"]]
    check("scatter of T over about 1 mW: inconclusive, never passed", len(rs) > 5 and
          all("inconclusive (limit" in x for r in rs for x in r["P6"]), f"{len(rs)} pilots")
    R = fake_pilot2(extra={1: 0.06})
    check("scatter of T over 20 mW: stop", any("sd of the two-core" in x for x in R["stop"]))
    R = fake_pilot2(busy={2: (0.0, 0.04)})
    check("a disturbed idle next to a T: repeat (all three T are needed)", decision(R).startswith("REPEAT") and "P6: only 2" in R["repeat"][0])
    R = fake_pilot2(busy={6: (0.0, 0.04)})
    check("  next to a DD: that one inconclusive, the others judged", "inconclusive (disturbed" in R["P6"][1] and "miss" in R["P6"][0] and
          "miss" in R["P6"][2] and decision(R) == "go on")
    check("both cores busy is no flag in T and DD, core 1 is one in S", not good2[0]["flagged"] and
          fake_pilot2(busy={5: (1.0, 0.5)})["flagged"] == ["segment 5 S: core 1 50.0 % busy"])
    rs = [fake_pilot2(seed=k, busy={i_: (0.04, 0.0) for i_ in (2, 6, 10)}) for k in range(5)]
    check("three disturbed idles: 7 changes left, P3 not decided", all(r["P3"] == "not decided" and "8 needed" in r["repeat"][0] for r in rs))
    rs = [fake_pilot2(seed=k, tau=8.0, X=dict(PILOT2, hi=9.0)) for k in range(10)]
    check("P3 still sees a lag of 8 s: longer settling or a stop", all(r["settle_s"] > 10 or r["stop"] for r in rs),
          str([r["settle_s"] for r in rs]))

    print("addendum 4: another program in a pulsed load (A24), P6 as a gate (A25), cores in step (A26)")
    R = fake_pilot2(busy={7: (0.60, 0.5)}, extra={7: 0.02})
    check("10 % of one core taken in the pauses of DD80: flagged, that one inconclusive, go on",
          R["flagged"] == ["segment 7 DD80: core 0 60.0 % busy, its load 50.0 %"] and decision(R) == "go on" and
          "inconclusive (disturbed" in R["P6"][1], str(R["flagged"]))
    check("  exactly 3 % over the duty is no flag, 3.1 % is", not fake_pilot2(busy={7: (0.5, 0.53)})["flagged"] and
          len(fake_pilot2(busy={7: (0.5, 0.531)})["flagged"]) == 1)
    g_, r_, c_ = fake_pilot2(raw=True)
    g_[9] = (*g_[9][:6], 1.0, 0.95, 0.0)                    # both cores 100 % busy, the load got 95 % of core 1
    check("time taken from a T shows only in its duty: flagged, repeat", decision(R := pilot_rules(
        g_, thin(g_, r_, one_per_step([dict(video="v", pts_s=x_) for x_ in r_["pts_s"]])[0]), c_, PILOT2)).startswith("REPEAT") and
        "segment 9 T: core 1 100.0 % busy, its load 95.0 %" in R["flagged"])
    R = fake_pilot2(busy={i_: (0.6, 0.5) for i_ in (3, 7, 11)})
    check("no DD judged: repeat, not go on", decision(R).startswith("REPEAT") and "only 0 of the pulsed" in R["repeat"][0])
    check("  one judged: repeat; two: go on", decision(fake_pilot2(busy={i_: (0.6, 0.5) for i_ in (3, 7)})).startswith("REPEAT") and
          decision(fake_pilot2(busy={3: (0.6, 0.5)})) == "go on")
    R = fake_pilot2(busy={i_: (0.6, 0.5) for i_ in (3, 7)}, extra={11: 0.04})
    check("  one judged and missed: the stop comes first", decision(R).startswith("STOP"))
    seen_ = {}
    for k in range(400):
        R = fake_pilot2(seed=k, sd=0.0055)
        m_ = [float(x.split("= ")[1].split("+- ")[1].split(" %")[0]) for x in R["P6"]]
        if m_ and not any("MISSED" in x for x in R["P6"]) and R["sd_T_W"] <= 0.020 and max(m_) < 22 and min(m_) > 18:
            seen_.setdefault("over" if min(m_) > 20.05 else "under" if max(m_) < 19.95 else "at", (R, m_))
        if {"over", "under"} <= set(seen_):
            break
    (a_, x), (b_, y) = seen_["over"], seen_["under"]
    check("limit of about 21 % of the known answer: stop", decision(a_).startswith("STOP") and all("CANNOT DECIDE" in z for z in a_["P6"]) and
          "A25" in a_["stop"][0], f"{x} %")
    check("  just under 20 %: inconclusive, go on", decision(b_) == "go on" and all("inconclusive (limit" in z for z in b_["P6"]), f"{y} %")
    R = fake_pilot2(skew={3: 5.0})
    check("mean skew 5 ms: inconclusive (cores not in step), the other two judged", "inconclusive (cores not in step" in R["P6"][0] and
          decision(R) == "go on" and sum("miss" in x for x in R["P6"]) == 2)
    check("  4 ms is in step; two loads out of step: repeat", "miss" in fake_pilot2(skew={3: 4.0})["P6"][0] and
          decision(fake_pilot2(skew={3: 5.0, 11: 4.1})).startswith("REPEAT"))
    rng, same_, n_ = np.random.default_rng(8), 0, [0, 0]
    for k in range(60):
        bz = {int(i_): (0.9, 0.9) if KINDS2[i_][0][0] == "D" else (0.5, 0.5) if KINDS2[i_][0] == "idle" else (1.0, 0.5)
              for i_ in rng.choice(17, rng.integers(0, 5), replace=False) if KINDS2[i_][0] != "T"}
        R = fake_pilot2(seed=k, busy=bz)
        f_, why_ = board_repeat(fake_pilot2(seed=k, busy=bz, raw=True)[0])
        n_[bool(why_)] += 1
        same_ += bool(why_) == bool(R["repeat"]) and f_ == R["flagged"]
    check("the board check before the film (A29) and the rules agree on the repeat", same_ == 60 and min(n_) > 10, f"{n_[1]} repeats of 60")
    rng, same_, n_ = np.random.default_rng(9), 0, [0, 0]
    for k in range(40):
        bz = {int(i_): (0.9, 0.9) for i_ in rng.choice((3, 7, 11), rng.integers(0, 3), replace=False)}
        sk = {int(i_): 5.0 for i_ in rng.choice((3, 7, 11), rng.integers(0, 3), replace=False)}
        R, why_ = fake_pilot2(seed=k, busy=bz, skew=sk), board_repeat(fake_pilot2(seed=k, busy=bz, skew=sk, raw=True)[0])[1]
        n_[bool(why_)] += 1
        same_ += bool(why_) == bool(R["repeat"])
    check("  also with cores out of step (A30)", same_ == 40 and min(n_) > 8, f"{n_[1]} repeats of 40")
    r_ = dict(V=np.array([12.0] * 2), A=np.array([0.15] * 2), Wa=np.array([1.8] * 2), Wb=np.array([1.8] * 2), Weye=np.array([np.nan] * 2), eye=np.array([False, True]))
    check("a frame marked x by eye is not readable, also where both programs agree", list(accept(r_, False)[1]) == [True, False])

    print("addendum 4: lag share (A27) and U (A28) of the pilot")
    lg = lambda R_, s_=10: [float(x.split()[1]) for x in R_["lag_share_percent"][s_].split(", ")]  # noqa: E731
    rs = [[fake_pilot2(seed=k, **kw) for k in range(20)] for kw in ({}, dict(tail=0.3, tail_s=20.0))]
    a_, b_ = (np.array([lg(r) for r in q]) for q in rs)
    check("always printed, five times, up, down and pooled", all(list(r["lag_share_percent"]) == list(SETTLE) for q in rs for r in q) and a_.shape == (20, 3))
    check("  a good meter gives about 0, a 30 % tail of 20 s about +9 %", np.abs(a_[:, 2]).max() < 3 and abs(b_[:, 2].mean() - 9) < 2.5 and
          (b_[:, 2] > a_[:, 2].max()).all(), f"pooled {a_[:, 2].mean():+.1f} and {b_[:, 2].mean():+.1f} %")
    check("  it decides nothing", all(decision(r) == "go on" for q in rs for r in q))
    check("  not printed after a failed time check", "lag_share_percent" not in fake_pilot2(late=3.0))
    R = fake_pilot2(extra={7: 0.004})
    m_ = [[abs(float(z)) for z in re.search(r"= ([-+.\d]+) \+- ([.\d]+) %", x).groups()] for x in R["P6"]]
    check("U is the largest |miss| + limit in % of the known answer", abs(100 * R["U"] - max(map(sum, m_))) < 0.11 and max(map(sum, m_)) == sum(m_[1]), f"{100 * R['U']:.1f} %, {m_}")
    R = fake_pilot2(extra={7: 0.004}, busy={7: (0.6, 0.5)})
    check("  only from judged loads", R["U"] < sum(m_[1]) / 100 - 0.01)

    print("addendum 3, pilot 2: a frame every 0.2 s (A21), files, idle test")
    pts = np.cumsum(np.random.default_rng(2).choice([1 / 30, 2 / 30, 1 / 24], 900)).round(6) + 0.4
    k = first_per_step(pts)
    check("the frame read is the first at or after every 0.2 s", len(k) > 180 and all(
        pts[j] >= n_ * 0.2 - 1e-9 and pts[j - 1] < n_ * 0.2 for j, n_ in zip(k, steps(pts[k])) if j) and len(np.unique(steps(pts[k]))) == len(k))
    check("  a time stamp exactly on the step counts for it", list(first_per_step([0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6])) == [0, 2, 4, 6])
    rs = [dict(video="v", pts_s=x) for x in pts[k]]
    first_, _ = one_per_step(rs)
    check("  the one-per-second frames in it are those of A13", list(pts[k][first_]) == list(pts[first_per_second(pts)]))
    check("two readings in one step are refused", refused(lambda: one_per_step([dict(video="a", pts_s=x) for x in (3.0, 3.19)])))
    g_, r_, c_ = fake_pilot2(raw=True)
    m_ = thin(g_, r_, one_per_step([dict(video="v", pts_s=x) for x in r_["pts_s"]])[0])
    n = [int(((m_["t"] >= s_[1]) & (m_["t"] < s_[2])).sum()) for s_ in g_]
    check("5 frames per second in DD, one elsewhere", all(abs(x - (s_[2] - s_[1]) * (5 if pulsed(s_[0]) else 1)) <= 2 for x, s_ in zip(n, g_)), str(n))

    def two_of_five(g_, r_):
        k_ = np.flatnonzero((r_["t"] >= g_[7][1]) & (r_["t"] < g_[7][2]))
        k_ = k_[steps(r_["pts_s"][k_]) % 5 < 2]
        r_["Wb"][k_] += 0.5
        r_["eye"][k_] = True
    R = two_with(two_of_five)
    check("DD with 3 of 5 frames readable is under 80 %", len(R["flagged"]) == 1 and R["flagged"][0].startswith("segment 7") and
          "inconclusive" in R["P6"][1])

    def pilot2_files(shift=0.0, change=None, means=(0.05, 0.05, 0.05), log=None, chk=dict(frames=100, errors=1, all_by_eye=0), run=None):
        g_, r_, c_ = fake_pilot2(raw=True)
        off = 1.7e9
        with tempfile.TemporaryDirectory() as d:
            w = lambda f_, x: write_csv(os.path.join(d, f_), x)  # noqa: E731
            sg = [dict(seg=i_, kind=x[0], t0_mono_s=x[1], t1_mono_s=x[2], duty0=x[3] + (0.05 if pulsed(x[0]) else 0),
                       duty1=0.0 if x[0] in ("S", "idle") else x[3] - (0.05 if pulsed(x[0]) else 0),
                       busy0=x[4] + (0.05 if pulsed(x[0]) else 0), busy1=x[5] - (0.05 if pulsed(x[0]) else 0),
                       skew_ms=0.1 if pulsed(x[0]) else 0.0) for i_, x in enumerate(g_)]
            if change:
                change(sg)
            w("segments.csv", sg)
            with open(os.path.join(d, "pilot_log.txt"), "w") as f:
                f.write(log or "".join(f"[1.0] RUN    {k_}\n   cpu 0 wall 90.0 cpu_s 45.0 duty 0.5 rc 0 x 1\n   skew_ms 0.1000 mean {y_:.4f} "
                                       f"periods {n_}\n" for k_, y_, n_ in zip(("DD47-2", "DD80-4", "DD41-6"), means, (1915, 1125, 2196))))
            if run:
                return run(d)
            if chk:
                w("check_frames.csv", [dict(video="v", **chk)])
            w("display.csv", [dict(pc_unix_s=f"{off + x}", board_mono_s=x[()]) for x in np.arange(0.0, 1171, 60)])
            for f_, a_ in (("readings.csv", r_), ("clip.csv", c_)):
                w(f_, [dict(video="v", pts_s=float(a_["pts_s"][j]), **{q: float(a_[q][j]) for q in ("V", "A", "Wa", "Wb")}, Weye="")
                       for j in range(len(a_["t"]))])
            o_ = float(r_["pts_s"][0] - r_["t"][0])
            w("clock.csv", [dict(video="v", pts_s=float(x), pc_unix_s=f"{off + x - o_ + shift}") for x in np.linspace(20, 1150, 12)])
            return run_pilot2(d, quiet=True)[1]
    x = pilot2_files()
    check("files: go on, the known answer uses the mean duty of both cores", "DECISION: go on" in x and x.count("% of 9") + x.count("% of 8") == 3
          and "skew_ms = {'3 DD47': 'mean 0.0500, largest 0.1000'" in x)
    y = re.search(r"^U = (.*)$", x, re.M)
    check("  it ends with the values for the main session", f'"sync": false, "U": {round(float(y[1]), 4)}}}' in x.splitlines()[-1])
    check("  clock misread by 3 s: time check failed", "TIME CHECK FAILED" in pilot2_files(3.0))
    check("  mean skew 5 ms in the log of one DD: that one inconclusive, go on; 4 ms is still in step", "DECISION: go on" in
          (x := pilot2_files(means=(5.0, 4.0, 0.1))) and "DD47: inconclusive (cores not in step" in x and x.count("not in step") == 1)
    check("  in two: only one judged, repeat", "DECISION: REPEAT" in pilot2_files(means=(5.0, 0.1, 5.0)))
    three = "skew_ms 0.1000 mean 0.0500 periods 1915\nskew_ms 0.1000 mean 0.0500 periods 1125\nskew_ms 0.1000 mean 0.0500 periods 2196\n"
    check("  a log without the means, from another run or of other periods is refused", all("A26" in refused(lambda: pilot2_files(log=y)) for y in (
        "skew_ms 0.1000\n" * 3, three[:-41], three.replace("0.1000", "0.3000"), three.replace("1125", "1915"), three + three[:41])))
    for name, y in (("no check_frames.csv", None), ("99 frames", dict(frames=99, errors=0, all_by_eye=0)),
                    ("2 errors", dict(frames=100, errors=2, all_by_eye=0))):
        check(f"  100 check frames (A29): {name}: refused", "A29" in refused(lambda: pilot2_files(chk=y)))
    check("    2 errors, but all windows read by eye: the rules run", "DECISION: go on" in pilot2_files(chk=dict(frames=100, errors=2, all_by_eye=1)))
    say = lambda **k: pilot2_files(run=lambda d_: run_board(d_, quiet=True), **k)  # noqa: E731
    check("  board check without any film: a clean pilot may be opened, a disturbed T is repeated", "NOT disturbed" in say() and
          "REPEAT" in say(change=lambda g_: g_[9].update(busy1=1.0, duty1=0.9)))
    mix = lambda g_: g_[3].update(busy0=0.6)  # noqa: E731  5 % of core 0 taken from DD47
    x = say(change=mix, means=(0.05, 5.0, 0.05))
    check("  one DD disturbed and another out of step (A30): repeat before the film is opened, as the rules say after it", "DECISION: REPEAT" in x and
          "only 1 of 3 pulsed loads" in x and "DECISION: REPEAT" in pilot2_files(change=mix, means=(0.05, 5.0, 0.05)))
    check("    two out of step: repeat; one of either kind, or both in the same DD: may be read", "DECISION: REPEAT" in say(means=(5.0, 0.05, 5.0)) and
          all("DECISION: NOT disturbed" in say(**k) for k in (dict(change=mix), dict(means=(0.05, 5.0, 0.05)), dict(change=mix, means=(5.0, 0.05, 0.05)))))
    check("  another load list is refused", "A17" in refused(lambda: pilot2_files(change=lambda g_: g_[3].update(kind="DD80"))) and
          "A17" in refused(lambda: pilot2_files(change=lambda g_: g_[3].update(t1_mono_s=g_[3]["t0_mono_s"] + 60))))
    with tempfile.TemporaryDirectory() as d:
        w = lambda f_, x: write_csv(os.path.join(d, f_), x)  # noqa: E731
        w("idle_test.csv", [dict(part=a_, t0_mono_s=b_, t1_mono_s=c_) for a_, b_, c_ in
                            (("x1b_1", 0, 120), ("base", 140, 260), ("x1b_2", 280, 400), ("usb", 430, 490))])
        w("display.csv", [dict(pc_unix_s=1.7e9 + x, board_mono_s=float(x)) for x in range(0, 500, 50)])
        w("clock.csv", [dict(video="v", pts_s=float(x), pc_unix_s=1.7e9 + x) for x in range(0, 500, 40)])
        lv = lambda x: 3.21 if 135 <= x < 270 else 1.75 if x >= 410 else 1.80 if x >= 30 else 2.5  # noqa: E731
        w("readings.csv", [dict(video="v", pts_s=x / 5, V=12.15, A=round(lv(x / 5) / 12.15, 3), Wa=lv(x / 5), Wb=lv(x / 5), Weye="")
                           for x in range(2500)])
        m_, x = run_idletest(d, quiet=True)
        check("idle test: base 1.41 W above x1b, cable -0.05 W, first 30 s of a part not used", "x1b parts  +1.4100 W" in x and
              "-0.0500 W" in x and "explained by the overlay" in x)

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
    if float(rules["q_W"]) != Q_W:
        raise SystemExit("rules.json: q_W is not the 6 mW of A16")
    U = num(rules.get("U"))
    if not 0 < U <= 2 * P6_CAP:                            # A25: |miss| <= L <= 20 % in every pilot that goes on
        raise SystemExit("rules.json: U, the largest (|miss| + limit) / known answer of pilot 2, is missing or impossible (A28)")
    rr = rows(P("readings.csv"))
    check_frames(d, {r["video"] for r in rr})                                             # A29
    end = session_end(rows(P("display.csv")))                                             # A34
    if (any(float(r["pc_unix_s"]) > end for r in rows(P("clock.csv"))) or
            any(to_pc[r["video"]](float(r["pts_s"])) > end + 0.01 for r in rr if r["video"] in to_pc)):
        raise SystemExit("clock.csv or readings.csv goes on after END (A34): read the film again with e6_film.py")
    clock_spread(rows(P("clock.csv")), rr)                                                # A8
    first, _ = one_per_step(rr)
    fine = load_readings(rr, to_board, to_pc)
    fine["video"] = np.array([r["video"] for r in rr])
    rd = {k: x[first] for k, x in fine.items()}                                         # A13: the main analysis
    slots, idles, sync = rows(P("slots.csv")), rows(P("idles.csv")), bool(rules["sync"])
    R, R2 = analyze(slots, idles, rd, Q_W, sync), analyze(slots, idles, fine, Q_W, sync, fine=True)
    edges = edge_check(slots, rd, *accept(rd, sync))
    guards(R, R2, edges, tail_shifts(R, slots, idles, rows(P("loads.csv"))), meter_shifts(R, U))
    txt = report(R, [f"rules {rules}; PC-to-board clock fit: largest residual {1e3 * worst:.0f} ms; "
                   f"video to PC clock: {1e3 * vw:.0f} ms"], edges, R2)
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


def check_frames(d, videos):
    """A29: the rules run only after the 100 check frames of every film were read by eye; more than
    one error: only if all windows were read by eye. check_frames.csv is written by e6_film.py merge"""
    f = os.path.join(d, "check_frames.csv")
    got = {r["video"]: r for r in rows(f)} if os.path.exists(f) else {}
    for v in sorted(videos):
        if v not in got or int(got[v]["frames"]) < 100:
            raise SystemExit(f"{v}: the 100 check frames are not read yet (A29): type check_eye.csv, then e6_film.py merge")
        if int(got[v]["errors"]) > 1 and got[v]["all_by_eye"] != "1":
            raise SystemExit(f"{v}: {got[v]['errors']} errors in the check frames: all windows must be read by eye first (A29)")


def log_skew(path, segs):
    """A26: pilot_log.txt of the board -> {segment: mean skew in ms}. The load program prints one line
    "skew_ms <largest> mean <mean> periods <n>" for each DD load. segs: rows of segments.csv"""
    if not os.path.exists(path):
        raise SystemExit("pilot_log.txt is missing: it holds the mean skew of the pulsed loads (A26)")
    with open(path, encoding="utf-8", errors="replace") as f:
        w = [ln.split() for ln in f]
    w = [x for x in w if x and x[0] == "skew_ms"]
    dd = [(i, r) for i, r in enumerate(segs) if pulsed(r["kind"])]
    if len(w) != len(dd) or any(len(x) != 6 or (x[2], x[4]) != ("mean", "periods") for x in w):
        raise SystemExit(f"pilot_log.txt: expected {len(dd)} lines 'skew_ms <largest> mean <mean> periods <n>', one for each DD load (A26)")
    out = {}
    for x, (i, r) in zip(w, dd):
        want = 90e3 / float(r["kind"][2:])
        if abs(float(x[1]) - float(r["skew_ms"])) > 1e-3 or abs(int(x[5]) - want) > 2:
            raise SystemExit(f"pilot_log.txt and segments.csv do not belong together: segment {i} {r['kind']} (A26)")
        out[i] = float(x[3])
    return out


def segments2(d):
    """segments.csv and pilot_log.txt of pilot 2 -> segments for pilot_rules, skew in words"""
    s = rows(os.path.join(d, "segments.csv"))
    got = [(r["kind"], float(r["t1_mono_s"]) - float(r["t0_mono_s"])) for r in s]
    if [k for k, _ in got] != [k for k, _ in KINDS2] or any(abs(x - n) > 1 for (_, x), (_, n) in zip(got, KINDS2)):
        raise SystemExit("segments.csv is not the load list of A17")
    segs = [(r["kind"], float(r["t0_mono_s"]), float(r["t1_mono_s"]),
             (float(r["duty0"]) + float(r["duty1"])) / 2 if r["kind"][0] in "TD" else float(r["duty0"]),        # A20
             float(r["busy0"]), float(r["busy1"]), float(r["duty0"]), float(r["duty1"])) for r in s]
    mean = log_skew(os.path.join(d, "pilot_log.txt"), s)
    return ([(*x, mean.get(i, 0.0)) for i, x in enumerate(segs)],
            {f"{i} {s[i]['kind']}": f"mean {m:.4f}, largest {float(s[i]['skew_ms']):.4f}" for i, m in mean.items()})


def run_board(d, quiet=False):
    """A29, A30: before the film of pilot 2 is opened"""
    segs, skew = segments2(d)
    flag, why = board_repeat(segs)
    late = [f"{i} {s[0]}" for i, s in enumerate(segs) if s[8] > SKEW_MS]
    txt = "\n".join(["E6 pilot 2, board side only, before the film is opened (A24, A26, A29, A30)", f"flagged = {flag}", f"skew_ms = {skew}",
                     f"not in step = {late}",
                     "DECISION: " + ("REPEAT the pilot, do not open this film: " + "; ".join(why) if why else "NOT disturbed: the film may be read")]) + "\n"
    if not quiet:
        print(txt)
    return txt


def run_pilot2(d, quiet=False):
    """addenda 3 and 4. Reads segments.csv with duty0, duty1 and skew_ms, the mean skew in
    pilot_log.txt and a film read every 0.2 s"""
    segs, skew = segments2(d)
    check_frames(d, {r["video"] for r in rows(os.path.join(d, "readings.csv"))})
    return run_pilot(d, quiet, segs, skew)


def run_pilot(d, quiet=False, segs=None, skew=None):
    two = segs is not None
    P = lambda f: os.path.join(d, f)  # noqa: E731
    to_board, worst = clock_fit(rows(P("display.csv")))
    to_pc, vw = video_fit(rows(P("clock.csv")))
    clock_spread(rows(P("clock.csv")), rows(P("readings.csv")))                            # A8
    rd = load_readings(rows(P("readings.csv")), to_board, to_pc)
    if two:
        first, off = one_per_step(rows(P("readings.csv")))                              # A21
        rd = thin(segs, rd, first)
    else:
        off = one_per_second(rows(P("readings.csv")))                                   # A13
        segs = [(r["kind"], *(float(r[k]) for k in ("t0_mono_s", "t1_mono_s", "duty", "busy0", "busy1")))
                for r in rows(P("segments.csv"))]
    R = pilot_rules(segs, rd, load_readings(rows(P("clip.csv")), to_board, to_pc), PILOT2 if two else PILOT1)
    if two:
        R["skew_ms"] = skew                    # between the two cores; the mean is judged (A26)
    what = decision(R)
    if what.startswith("TIME CHECK"):          # A8: the clock readings are checked once, not until it fits
        old = os.path.exists(P("time_check_failures.txt"))
        with open(P("time_check_failures.txt"), "a", newline="\n") as f:
            f.write(f"{R['time_check']}; step_seen_s {R['step_seen_s']}\n")
        what += "; second failure: final" if old else "; check the clock readings once, then run again"
    txt = ("E6 pilot 2, rules P1-P4 and P6 with addenda A1-A13, A15-A21 and A24-A30" if two else
           "E6 pilot, rules P1-P4 and P6 with addenda A1-A13") + " (uncalibrated readings)\n" + TAIL_NOTE + "\n" + "".join(
        f"{k} = {v}\n" for k, v in R.items())
    txt += (f"clock fit residual: PC to board {1e3 * worst:.0f} ms, video to PC {1e3 * vw:.0f} ms; "
            f"readings at most {1e3 * off:.0f} ms after their {'step of 0.2 s' if two else 'whole second'}\nDECISION: {what}\n")
    if two and what == "go on":
        txt += "rules.json of the main session: " + json.dumps(dict(q_W=R["q_W"], sync=bool(R["sync"]), U=round(R["U"], 4))) + "\n"
    with open(P("e6_pilot_rules.txt"), "w", newline="\n") as f:
        f.write(txt)
    if not quiet:
        print(txt)
    return R, txt


def run_idletest(d, quiet=False):
    """Addendum 3, idle test: descriptive, enters no rule"""
    P = lambda f: os.path.join(d, f)  # noqa: E731
    to_board, _ = clock_fit(rows(P("display.csv")))
    to_pc, _ = video_fit(rows(P("clock.csv")))
    rd = load_readings(rows(P("readings.csv")), to_board, to_pc)
    first, _ = one_per_step(rows(P("readings.csv")))
    rd = {k: x[first] for k, x in rd.items()}
    W, ok = accept(rd, False)
    m, L = {}, ["E6 idle test (addendum 3): descriptive, as displayed (uncalibrated), enters no rule and no verdict"]
    for r in rows(P("idle_test.csv")):
        a, b = float(r["t0_mono_s"]) + 30, float(r["t1_mono_s"])
        v, n, want, good = window(rd["t"], W, ok, a, b)
        m[r["part"]] = v if good else math.nan
        L.append(f"{r['part']:6s} {v:.4f} W  {n} of {want:.0f} s readable{'' if good else '  UNDER 80 %, not used'}")
    x = (m["x1b_1"] + m["x1b_2"]) / 2
    L += [f"base minus the mean of the two x1b parts  {m['base'] - x:+.4f} W",
          f"x1b_2 minus x1b_1                         {m['x1b_2'] - m['x1b_1']:+.4f} W",
          f"usb minus x1b_2                           {m['usb'] - m['x1b_2']:+.4f} W",
          "idle of results/b1 (3.19 to 3.21 W): " + ("explained by the overlay" if 3.1 <= m["base"] <= 3.3 else "unexplained")]
    txt = "\n".join(L) + "\n"
    with open(P("e6_idle_test.txt"), "w", newline="\n") as f:
        f.write(txt)
    if not quiet:
        print(txt)
    return m, txt


if __name__ == "__main__":
    a = sys.argv[1:]
    if a == ["selftest"]:
        sys.exit(selftest())
    if len(a) == 2 and a[0] == "pilot":
        run_pilot(a[1])
        sys.exit(0)
    if len(a) == 2 and a[0] == "board":
        run_board(a[1])
        sys.exit(0)
    if len(a) == 2 and a[0] == "pilot2":
        run_pilot2(a[1])
        sys.exit(0)
    if len(a) == 2 and a[0] == "idletest":
        run_idletest(a[1])
        sys.exit(0)
    if a in (["simulate"], ["simulate2"]):
        sys.exit(simulate2() if a[0] == "simulate2" else simulate())
    if len(a) == 2 and a[0] == "main":
        run_main(a[1])
        sys.exit(0)
    print(__doc__)
    sys.exit(2)
