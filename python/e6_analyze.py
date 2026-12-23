"""E6 analysis: the parameter rules (pilot) and the verdicts (main session), exactly as
fixed in results/e6/prediction_2026-12-23.txt, sections 3, 5, 7 and 8. Committed before
the first reading. NumPy only.

  python python/e6_analyze.py selftest
        made-up data with known answers: must give WINS, LOSES, UNRESOLVED, no verdict,
        drop only the pairs of a void slot, reject misread frames, and so on
  python python/e6_analyze.py pilot <dir>
        <dir>: segments.csv (board), display.csv (PC display log), readings.csv,
        clip.csv  ->  e6_pilot_rules.txt with T_u, q, filter, settling, windows, P6
  python python/e6_analyze.py main <dir>
        <dir>: slots.csv, idles.csv (board), display.csv, readings.csv, rules.json
        (q_W, sync)  ->  e6_slots.csv, e6_summary.csv, e6_pairs.csv, e6_analysis.txt

readings.csv (about 1 frame per second) and clip.csv (every frame): columns
  t_pc   PC clock of the frame, unix seconds
  V, A   volts and amps as shown
  Wa, Wb watts from reader A and reader B
  Weye   watts read by eye, only where the readers disagree (else empty)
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


def clock_fit(display):
    """display.csv rows -> function PC unix time -> board monotonic time (straight line)"""
    p = np.array([[float(r["pc_unix_s"]), float(r["board_mono_s"])] for r in display
                  if r["board_mono_s"]])
    if len(p) == 0:
        raise SystemExit("display log holds no board times")
    x0 = p[0, 0]
    d = p[:, 1] - p[:, 0]
    if len(p) >= 3 and np.ptp(p[:, 0]) > 60:
        k, c = np.polyfit(p[:, 0] - x0, d, 1)
    else:
        k, c = 0.0, float(np.median(d))
    worst = float(np.abs(d - (c + k * (p[:, 0] - x0))).max())
    return lambda t: t + c + k * (t - x0), worst


def load_readings(rs, to_board):
    a = {k: np.array([num(r.get(k)) for r in rs]) for k in ("t_pc", "V", "A", "Wa", "Wb", "Weye")}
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
    one = [s["busy1"] if s["cores"] == "0" else s["busy0"] for s in val if s["cores"] in ("0", "1")]
    ib = [max(i["busy0"], i["busy1"]) for i in R["idles"]] + \
         [max(s["busy0"], s["busy1"]) for s in val if s["cond"] == "SHAM"]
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


def report(R, extra=()):
    L = ["E6 analysis. Power is as displayed by a meter without a specification (uncalibrated).", *extra, ""]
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
def pilot_rules(segs, rd, clip):
    """Rules P1-P4 and P6. segs: list of (kind, t0, t1, duty) in board time."""
    R, stop = {}, []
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
    Wr, ok = accept(rd, R["sync"])
    t = rd["t"]

    def mean(a, b):
        m = (t >= a) & (t < b) & ok
        return float(Wr[m].mean()) if m.any() else math.nan
    k0, a0, b0, _ = segs[0]
    assert k0 == "idle"
    n20 = float(np.std([mean(x, x + 20) for x in np.arange(a0, b0 - 19.9, 20)], ddof=1))
    tol = max(FLOOR_W, R["q_W"], 3 * n20)
    R["tol_W"] = tol
    need = []
    for kind, a, b, _ in segs[1:]:
        end = mean(b - 20, b)
        need.append(next((s for s in (10, 15, 20, 25, 30) if abs(mean(a + s, a + s + 20) - end) <= tol), None))
    R["settle_each_s"] = need
    if None in need:
        stop.append(f"P3: segment {1 + need.index(None)} has not settled after 30 s")
        settle = 30
    else:
        settle = max(need)
    R["settle_s"] = settle
    up10 = lambda x: 10 * math.ceil(x / 10 - 1e-9) if math.isfinite(x) else math.inf  # noqa: E731
    R["act_win_s"], R["idle_win_s"] = up10(max(60, 30 * R["T_u_s"])), up10(max(40, 20 * R["T_u_s"]))
    if R["act_win_s"] > 120:
        stop.append("P4: the active window would be longer than 120 s")
    P = [mean(a + settle, b) for _, a, b, _ in segs]
    dp = [(k, P[i] - (P[i - 1] + P[i + 1]) / 2, d) for i, (k, _, _, d) in enumerate(segs)
          if k != "idle" and i + 1 < len(segs)]
    R["dP_W"] = [(k, round(x, 5), d) for k, x, d in dp]
    S = [x for k, x, _ in dp if k == "S"]
    sd = float(np.std(S, ddof=1))
    R["sd_S_W"] = sd
    if not sd <= 0.020:
        stop.append(f"P6: sd of the one-core dPs is {1e3 * sd:.1f} mW (> 20)")
    lim = max(R["q_W"], FLOOR_W) + 2.24 * sd
    R["duty_limit_W"] = lim
    R["duty_miss_W"] = []
    for k, x, d in dp:
        if k.startswith("D"):
            miss = x - d * float(np.mean(S))
            R["duty_miss_W"].append((k, round(miss, 5)))
            if not abs(miss) <= lim:
                stop.append(f"P6: {k} misses its known answer by {1e3 * miss:+.1f} mW (limit {1e3 * lim:.1f})")
    R["stop"] = stop
    return R


# ------------------------------------------------------------------- self-test
def fake_readings(tr, rng, noise, blocks, bias_field=False):
    """1 frame per s over [t0, t1); tr(t) = true power. Displayed like the meter does."""
    t = np.arange(blocks[0], blocks[1], 1.0) + 0.3
    W = np.array([tr(x) for x in t]) + rng.normal(0, noise, len(t))
    A = np.round(W / 12.05, 5)
    V = np.full(len(t), 12.05)
    W = np.round(V * A, 5)
    n = np.full(len(t), np.nan)
    return dict(t=t, t_pc=t + 1000, V=V, A=A, Wa=W.copy(), Wb=W.copy(), Weye=n)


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


def selftest():
    res = []

    def check(name, ok, detail=""):
        res.append(ok)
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
            dict(t_pc=off + rd["t"][k] * (1 + 2e-5), V=rd["V"][k], A=rd["A"][k], Wa=rd["Wa"][k], Wb=rd["Wb"][k], Weye="")
            for k in range(len(rd["t"]))])
        with open(os.path.join(d, "rules.json"), "w") as f:
            json.dump(dict(q_W=0.0001, sync=True), f)
        R = run_main(d, quiet=True)
        check("same verdicts through the files", V(R, "X1000", "T1000") == ("LOSES", "WINS")
              and V(R, "X1", "N1") == ("LOSES", "LOSES"))

    print("pilot rules")
    kinds = [("idle", 120), ("S", 60), ("idle", 120), ("T", 60), ("idle", 120), ("D47", 60), ("idle", 60),
             ("S", 60), ("idle", 60), ("D80", 60), ("idle", 60), ("S", 60), ("idle", 60), ("S", 60), ("idle", 60)]

    def pilot(tau=1.0, tail=0.0, d80=0.5, sd=0.002, period=0.5, sync=True, seed=3):
        rng = np.random.default_rng(seed)
        lv = {"idle": 0, "S": 0.30, "T": 0.55, "D47": 0.151, "D80": 0.30 * d80 + 0.001}
        t, segs, lev = 0.0, [], []
        for k, n in kinds:
            segs.append((k, t, t + n, {"S": 1.0, "T": 1.0, "D47": 0.503, "D80": 0.503}.get(k, 0.0)))
            lev.append(lv[k] + (rng.normal(0, sd) if k != "idle" else 0))
            t += n

        def tr(x):
            j = next(j for j, s_ in enumerate(segs) if s_[1] <= x < s_[2])
            prev = lev[j - 1] if j else 0.0
            u = x - segs[j][1]
            return 3.2 + lev[j] + (prev - lev[j]) * ((1 - tail) * math.exp(-u / tau) + tail * math.exp(-u / 60))
        rd_ = fake_readings(tr, rng, 0.003, (0, t))
        tc = np.arange(5, 40, 1 / 30)
        W = np.round(3.2 + rng.normal(0, 0.003, 200), 3)[((tc - 5) / period).astype(int)]
        A_ = np.round(W / 12.05, 5)
        V_ = np.full(len(tc), 12.05)
        W = np.round(V_ * A_, 5) if sync else np.round(W * 1.002, 5)
        cl = dict(t=tc, t_pc=tc, V=V_, A=A_, Wa=W, Wb=W.copy(), Weye=np.full(len(tc), np.nan))
        return pilot_rules(segs, rd_, cl)
    R = pilot()
    check("a good meter passes", not R["stop"] and R["settle_s"] == 10 and R["sync"] and
          abs(R["T_u_s"] - 0.5) < 0.05 and (R["act_win_s"], R["idle_win_s"]) == (60, 40),
          f"T_u {R['T_u_s']:.2f} s, q {1e3 * R['q_W']:.2f} mW, settling {R['settle_s']} s {R['stop']}")
    R = pilot(sync=False)
    check("fields that do not match: W-only filter", not R["sync"])
    R = pilot(period=2.6)
    check("a slow display lengthens the windows", (R["act_win_s"], R["idle_win_s"]) == (80, 60), f"T_u {R['T_u_s']:.2f} s")
    R = pilot(period=5.0)
    check("a very slow display: redesign", any("P4" in x for x in R["stop"]))
    R = pilot(tau=6.0)
    check("a lagging meter lengthens the settling", R["settle_s"] > 10, f"{R['settle_s']} s {R['stop']}")
    R = pilot(tail=0.3)
    check("a long tail: redesign", any("P3" in x for x in R["stop"]))
    R = pilot(d80=0.8)
    check("a meter that aliases with the 80 ms load: redesign", any("P6: D80" in x for x in R["stop"]))
    R = pilot(sd=0.05)
    check("scatter over 20 mW: redesign", any("sd of the one-core" in x for x in R["stop"]))
    print(f"SELFTEST: {'PASS' if all(res) else 'FAIL'} ({sum(res)} of {len(res)})")
    return 0 if all(res) else 1


# ---------------------------------------------------------------------- main
def run_main(d, quiet=False):
    P = lambda f: os.path.join(d, f)  # noqa: E731
    with open(P("rules.json")) as f:
        rules = json.load(f)
    to_board, worst = clock_fit(rows(P("display.csv")))
    rd = load_readings(rows(P("readings.csv")), to_board)
    R = analyze(rows(P("slots.csv")), rows(P("idles.csv")), rd, float(rules["q_W"]), bool(rules["sync"]))
    txt = report(R, [f"rules {rules}; PC-to-board clock fit: largest residual {1e3 * worst:.0f} ms"])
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


def run_pilot(d):
    P = lambda f: os.path.join(d, f)  # noqa: E731
    to_board, worst = clock_fit(rows(P("display.csv")))
    segs = [(r["kind"], float(r["t0_mono_s"]), float(r["t1_mono_s"]), float(r["duty"])) for r in rows(P("segments.csv"))]
    R = pilot_rules(segs, load_readings(rows(P("readings.csv")), to_board),
                    load_readings(rows(P("clip.csv")), to_board))
    txt = "E6 pilot, rules P1-P4 and P6 (uncalibrated readings)\n" + "".join(f"{k} = {v}\n" for k, v in R.items())
    txt += f"clock fit residual {1e3 * worst:.0f} ms\nDECISION: {'STOP and redesign' if R['stop'] else 'go on'}\n"
    with open(P("e6_pilot_rules.txt"), "w", newline="\n") as f:
        f.write(txt)
    print(txt)
    return 0


if __name__ == "__main__":
    a = sys.argv[1:]
    if a == ["selftest"]:
        sys.exit(selftest())
    if len(a) == 2 and a[0] == "pilot":
        sys.exit(run_pilot(a[1]))
    if len(a) == 2 and a[0] == "main":
        run_main(a[1])
        sys.exit(0)
    print(__doc__)
    sys.exit(2)
