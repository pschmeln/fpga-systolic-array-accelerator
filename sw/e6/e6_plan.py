"""E6 main session: run matrix, parameter limits, the busy-core rule and the time plan.
Plain Python, no board needed:

  python sw/e6/e6_plan.py 10                 time plan for 10 s settling (60 s active, 40 s idle)
  python sw/e6/e6_plan.py 30 60 40           settling, active window, idle window (s)
  python sw/e6/e6_plan.py 30 60 40 --json <commit of the method addendum>
                                             prints e6_params.json for the board instead

The values themselves come from the pilot (rules P3 and P4) and the committed method
addendum. Nothing here chooses them; check_params only refuses what the rules cannot give.
"""
import json
import sys

R1 = ["X1000", "N1000", "SHAM", "X1", "N1", "T1000", "K1000", "L1000"]
R3 = ["N1000", "X1000", "L1000", "N1", "SHAM", "K1000", "X1", "T1000"]
ROUNDS = [R1, R1[::-1] + ["X1000c1", "N1000c1"], R3, R3[::-1]]
WARMUP_S, GAP_S = 300.0, 120.0                    # prediction, section 2
PROMPT_S = 180                                    # wait for the P key before the last step
SLOW_S = 60.0                                     # idle window with the clock slowed
BUSY_IDLE_MAX = 0.03                              # A5; the same number as in python/e6_analyze.py
# median seconds per pass and per full correctness pass of all paths, only for the time
# plan (results/e6/dry_run/passes.csv, checks.csv of 2026-12-23)
PASS_S = {"X1000": 0.467, "N1000": 0.796, "T1000": 0.411, "X1": 2.893, "N1": 0.959, "K1000": 3.137,
          "L1000": 4.946, "SHAM": 0.0, "X1000c1": 0.497, "N1000c1": 0.864}
CHECK_S = 20.0


def check_params(p):
    """-> list of reasons why these parameters cannot be right"""
    bad = []
    for k in ("settle_s", "act_win_s", "idle_win_s", "warmup_s", "gap_min_s"):
        if not isinstance(p.get(k), (int, float)) or isinstance(p.get(k), bool):
            bad.append(f"{k} missing or not a number")
    if bad:
        return bad
    if p["settle_s"] not in (10, 15, 20, 25, 30):
        bad.append("settle_s must be 10, 15, 20, 25 or 30 (rule P3)")
    if not 60 <= p["act_win_s"] <= 120 or p["act_win_s"] % 10:
        bad.append("act_win_s must be 60 to 120 in steps of 10 (rule P4)")
    if p["idle_win_s"] < 40 or p["idle_win_s"] % 10:
        bad.append("idle_win_s must be at least 40 in steps of 10 (rule P4)")
    if p["warmup_s"] < 60 or p["gap_min_s"] < 60:
        bad.append("warmup_s and gap_min_s must be at least 60")
    c = str(p.get("addendum_commit") or "")
    if not 7 <= len(c) <= 40 or set(c) - set("0123456789abcdef"):
        bad.append("addendum_commit must be the commit of the method addendum")
    return bad


def too_busy(used, b0, b1, where):
    """A5: cores that should be idle and were more than 3 % busy. used: cores the load runs on.
    No commas: the text goes into a CSV field."""
    return [f"{where}: core {c} {100 * b:.1f} % busy" for c, b in ((0, b0), (1, b1))
            if c not in used and not b <= BUSY_IDLE_MAX]


def slot_s(p, cond):
    """random delay (mean 0.5) + active run, which ends with a whole pass + idle after it"""
    return 0.5 + 2 * p["settle_s"] + p["act_win_s"] + PASS_S[cond] / 2 + p["idle_win_s"]


def plan(p):
    """-> [(name, seconds)] from the start of the recording to the end, no spare slot used"""
    idle = p["settle_s"] + p["idle_win_s"]
    gap = max(p["gap_min_s"], CHECK_S)
    r = [("warm-up", p["warmup_s"])]
    for n, order in enumerate(ROUNDS, 1):
        r += [(f"round {n}", idle + sum(slot_s(p, c) for c in order)), (f"gap {n}", gap)]
    return r + [("last step (at most, with the wait for P)", PROMPT_S + 3 * p["settle_s"] +
                 2 * p["idle_win_s"] + SLOW_S + CHECK_S)]


def longest(p):
    """seconds, with a spare slot (the longest one) in every round"""
    return sum(s for _, s in plan(p)) + len(ROUNDS) * max(slot_s(p, c) for c in PASS_S)


def main(argv):
    commit = None
    if "--json" in argv:
        i = argv.index("--json")
        commit = argv[i + 1]
        argv = argv[:i]
    v = [float(x) for x in argv] + [60.0, 40.0][max(0, len(argv) - 1):]
    if not argv or len(v) != 3:
        print(__doc__)
        return 2
    p = dict(settle_s=v[0], act_win_s=v[1], idle_win_s=v[2], warmup_s=WARMUP_S, gap_min_s=GAP_S,
             addendum_commit=commit or "0000000")
    bad = check_params(p)
    if bad:
        print("\n".join(bad), file=sys.stderr)
        return 1
    if commit:
        print(json.dumps(p, indent=1))
        return 0
    print(f"settling {v[0]:g} s, active window {v[1]:g} s, idle window {v[2]:g} s")
    t = 0.0
    film = {"warm-up": "video file 1", "round 2": "video file 2", "round 3": "video file 3",
            "round 4": "video file 4", "last": "video file 5"}
    for name, s in plan(p):
        print(f"  {t / 60:6.1f} to {(t + s) / 60:6.1f} min  {name:42s}"
              f"{film.get(name, film['last'] if name.startswith('last') else '')}")
        t += s
    print(f"  total {t / 60:.0f} min; every spare slot adds {slot_s(p, 'L1000') / 60:.1f} min at most; "
          f"with four of them {longest(p) / 60:.0f} min")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
