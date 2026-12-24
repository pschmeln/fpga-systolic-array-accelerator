"""E6 pilot 2 and idle test: PC test of the board programs (run in WSL):
  .venv/bin/python sw/e6/e6_pilot2_test.py
1. e6_load.c, compiled here: two-core pulsed load (shared start, skew, duty), bad arguments.
2. e6_pilot.py, 3 s segments, with the real e6_load; then the full lengths on a made-up clock:
   load list, column names and slot names against python/e6_analyze.py and addendum 3.
3. e6_idle.py with a stand-in for the two overlays and a real display connection: overlay
   order, the P key at both cable steps, the X1b overlay loaded and checked at the end, also after
   an error; its idle_test.csv goes through the idle test of python/e6_analyze.py.
The duty and the skew of a PC say nothing about the board; those are measured there.
"""
import contextlib
import csv
import io
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import types

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
for p in ("python", "sw", "sw/e6"):
    sys.path.insert(0, os.path.join(ROOT, p))
import e6_analyze as A  # noqa: E402
import e6_idle as I  # noqa: E402
import e6_pilot as P  # noqa: E402
import e6_status  # noqa: E402

PORT = 5707
res = []
sys.modules["e5_timing"] = types.SimpleNamespace(environment=lambda: ["PC test"])


def check(name, ok, det=""):
    res.append(bool(ok))
    print(f"  >>> {'PASS' if ok else 'FAIL'}  {name}  {det}", flush=True)


def table(path):
    with open(path) as f:
        return list(csv.DictReader(f))


tmp = tempfile.mkdtemp()
exe = os.path.join(tmp, "e6_load")
subprocess.run(["gcc", "-O3", "-std=gnu11", "-Wall", "-Wextra", "-Werror", "-o", exe,
                os.path.join(ROOT, "sw/e6/e6_load.c"), "-lpthread"], check=True)

print("1. the load")
for per in (41, 47, 80):
    r = subprocess.run([exe, "duty2", "2", str(per)], capture_output=True, text=True)
    d0, d1, skew = P.parse_load(r.stdout)
    n = int(re.search(r"periods (\d+)", r.stdout).group(1))
    wall = [float(x) for x in re.findall(r"wall ([\d.]+)", r.stdout)]
    check(f"duty2 {per} ms: both cores, whole number of periods, ends within one period",
          r.returncode == 0 and 0 < d0 <= 0.6 and 0 < d1 <= 0.6 and n == -(-2000 // per)
          and all(2 <= w < 2 + per / 1000 + 0.05 for w in wall), f"duty {d0} {d1} skew {skew} ms, {n} periods")
r = subprocess.run([exe, "spin", "1"], capture_output=True, text=True)
check("spin: core 0 only, no skew line", P.parse_load(r.stdout)[1:] == (0.0, 0.0) and "skew" not in r.stdout)
r = subprocess.run([exe, "spin2", "1"], capture_output=True, text=True)
check("spin2: a duty for each core", min(P.parse_load(r.stdout)[:2]) > 0)
bad = [["duty2", "1"], ["duty2", "0", "47"], ["duty2", "1", "0"], ["x", "1"], []]
check("bad arguments: exit 2", all(subprocess.run([exe] + a, capture_output=True).returncode == 2 for a in bad))

print("2. the pilot")
grid = [(b0, b1, d0, d1) for b0 in (0, 0.03, 0.031, 0.5, 0.531, 1) for b1 in (0, 0.03, 0.0301, 0.53, 1) for d0 in (0, 0.5, 1)
        for d1 in (0, 0.5, 1)]
check("disturbed by the same rule as the analysis (A24)", P.BUSY_MAX == A.BUSY_MAX and
      all(bool(P.over_duty("", x[:2], x[2:])) == bool(A.over_duty(x[:2], x[2:])) for x in grid), f"{len(grid)} cases")
check("load list = addendum 3 (A17) as the analysis checks it, 1170 s", P.SEQ == A.KINDS2 and sum(s for _, s in P.SEQ) == 1170)
check("looks for timed jobs over the whole run and the wait before it", P.JOB_MIN * 60 >= 300 + 60 + 1170, f"{P.JOB_MIN} min")
COLS = "seg,kind,t0_mono_s,t1_mono_s,duty0,duty1,busy0,busy1,skew_ms"
NAMES = "i0 T-1 i2 DD47-2 i4 S-3 i6 DD80-4 i8 T-5 i10 DD41-6 i12 S-7 i14 T-8 i16".split()
P.load_x1b = lambda: "stand-in"


def names(path):
    return [r["slot"] for r in table(path) if r["kind"] in ("IDLE", "RUN")]


P.HERE = tmp
P.Status = lambda path: e6_status.Status(path, PORT)
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    rc = P.main(["short"])
print(buf.getvalue())
with open(os.path.join(tmp, "out_pilot_short", "log.txt"), "w") as f:
    f.write(buf.getvalue())
s = table(os.path.join(tmp, "out_pilot_short", "segments.csv"))
check("short run with the real load: exit 0, 17 segments, names", rc == 0 and [r["kind"] for r in s] == [k for k, _ in A.KINDS2]
      and [int(r["seg"]) for r in s] == list(range(17)) and names(os.path.join(tmp, "out_pilot_short", "events.csv")) == NAMES)
check("header", open(os.path.join(tmp, "out_pilot_short", "segments.csv")).readline().strip() == COLS)
ok = True
sk = [x.split() for x in open(os.path.join(tmp, "out_pilot_short", "log.txt")) if x.split()[:1] == ["skew_ms"]]
check("log: one line 'skew_ms <largest> mean <mean> periods <n>' per pulsed load, as segments.csv (A26)", len(sk) == 3 and
      all(len(x) == 6 and (x[2], x[4]) == ("mean", "periods") and float(x[3]) <= float(x[1]) for x in sk) and
      [float(x[1]) for x in sk] == [float(r["skew_ms"]) for r in s if r["kind"][:2] == "DD"])
for r in s:
    d0, d1, sk = float(r["duty0"]), float(r["duty1"]), float(r["skew_ms"])
    ok &= {"idle": d0 == d1 == sk == 0, "S": d0 > 0 and d1 == sk == 0, "T": min(d0, d1) > 0 and sk == 0}.get(
        r["kind"], min(d0, d1) > 0 and sk > 0)
check("duty0, duty1, skew_ms filled exactly where the interface says", ok)


class Clock:
    t = 1000.0


def fake_load(cmd, **_):
    if cmd[0] == "ps":
        return types.SimpleNamespace(stdout="", stderr="", returncode=0)
    secs = float(cmd[2])
    Clock.t += secs + 0.03
    x = [f"cpu {c} wall {secs} cpu_s 1 duty {0.5 if 'duty2' in cmd else 0.999} rc 0 x 1" for c in (0, 1)[:1 + (cmd[1] != "spin")]]
    return types.SimpleNamespace(stdout="\n".join(x + (["skew_ms 0.0500 mean 0.0100 periods 9"] if cmd[1] == "duty2" else [])),
                                 stderr="", returncode=0)


class Quiet:
    msgs, display = [], True

    def __init__(self, path):
        Quiet.msgs = []

    def emit(self, kind, text="", slot="", until=None):
        Quiet.msgs.append((Clock.t, kind, slot, text))
        return Clock.t

    def poll(self):
        return []

    def wait_display(self, timeout):
        Clock.t += 10 if Quiet.display else timeout
        return Quiet.display

    def close(self):
        pass


def ticks_for(disturb):
    """as busy as the made-up load; core 1 4 % more in segment number `disturb`"""
    n = [0]

    def ticks():
        n[0] += 1
        seg, end = divmod(n[0] - 1, 2)
        kind = P.SEQ[seg][0]
        d = {"idle": (0, 0), "S": (0.999, 0)}.get(kind, (0.999, 0.999) if kind == "T" else (0.5, 0.5))
        return [(1000 * end, int(1000 * end * (d[c] + (0.04 if seg == disturb and c == 1 else 0)))) for c in (0, 1)]
    return ticks


keep = {k: getattr(P, k) for k in ("mono", "time", "subprocess", "Status", "core_ticks", "system_jobs")}
P.mono = lambda: Clock.t
P.time = types.SimpleNamespace(sleep=lambda d: setattr(Clock, "t", Clock.t + max(d, 0) + 1e-6))
P.subprocess = types.SimpleNamespace(run=fake_load)
P.Status, P.system_jobs = Quiet, lambda m: []
for disturb in (None, 2, 7):                                    # 2 is an idle, 7 is DD80
    P.HERE = tempfile.mkdtemp(dir=tmp)
    P.core_ticks = ticks_for(disturb)
    rc = P.main([])
    s = table(os.path.join(P.HERE, "out_pilot", "segments.csv"))
    end = Quiet.msgs[-1]
    if disturb is None:
        got = [(r["kind"], float(r["t1_mono_s"]) - float(r["t0_mono_s"])) for r in s]
        check("full lengths: every segment within 1 s of addendum 3", rc == 0 and len(got) == 17 and
              all(k == q and abs(x - n) < 1 for (k, x), (q, n) in zip(got, A.KINDS2)))
        check("clean run: END without a warning", end[1] == "END" and "disturbed" not in end[3])
    else:
        check(f"another program on 4 % of core 1 in segment {disturb} {P.SEQ[disturb][0]}: END says so (A24)",
              end[1] == "END" and "disturbed" in end[3])
P.HERE, P.core_ticks, Quiet.display = tempfile.mkdtemp(dir=tmp), ticks_for(None), False
t = Clock.t
try:
    P.main([])
    check("no display: gives up", False)
except RuntimeError as e:
    check("no display: gives up after 5 min, no segment run", "no display" in str(e) and Clock.t - t < 310 and
          not table(os.path.join(P.HERE, "out_pilot", "segments.csv")))
for k, v in keep.items():
    setattr(P, k, v)

print("3. the idle test")
check("parts and lengths as in addendum 3", I.PARTS == [("x1b_1", 120), ("base", 120), ("x1b_2", 120), ("usb", 60)])
check("looks for timed jobs long enough", I.JOB_MIN * 60 >= 300 + 60 + 420 + I.KEY_S, f"{I.JOB_MIN} min")
log = []


def over(name, fail=()):
    def f():
        log.append((name, time.monotonic()))
        if len(log) in fail:
            raise RuntimeError("made-up overlay error")
        time.sleep(0.2)
        return name
    return f


def display(keys, seen):
    """presses P at the prompts named in keys, and once too early in the first part"""
    s = None
    while s is None:
        try:
            s = socket.create_connection(("127.0.0.1", PORT), timeout=30)
            s.settimeout(None)            # a prompt can stay silent for 30 s
        except OSError:
            time.sleep(0.2)
    buf = b""
    try:
        while True:
            b = s.recv(4096)
            if not b:
                return
            *ls, buf = (buf + b).split(b"\n")
            for ln in ls:
                m = json.loads(ln)
                seen.append((m["kind"], m["slot"], m["text"], time.monotonic()))
                if m["slot"] in keys or m["slot"] == "x1b_2":
                    if m["kind"] == "PROMPT":
                        time.sleep(1)
                    s.sendall((json.dumps(dict(cmd="PRESENT", slot=m["slot"], kind=m["kind"])) + "\n").encode())
    except OSError:
        return


def idle(keys, fail=()):
    log.clear()
    seen = []
    I.HERE = tempfile.mkdtemp(dir=tmp)
    I.Status = lambda path: e6_status.Status(path, PORT)
    I.load_x1b, I.load_base = over("x1b", fail), over("base", fail)
    th = threading.Thread(target=display, args=(keys, seen), daemon=True)
    th.start()
    try:
        rc = I.main(["short"])
    except RuntimeError as e:
        rc = str(e)
    th.join(5)
    return rc, table(os.path.join(I.HERE, "out_idle_short", "idle_test.csv")), seen, [x for x, _ in log]


rc, rows, seen, lo = idle(("cable in", "cable out"))
f = lambda r, k: float(r[k])  # noqa: E731
check("four parts in order, header", rc == 0 and [r["part"] for r in rows] == ["x1b_1", "base", "x1b_2", "usb"]
      and list(rows[0]) == ["part", "t0_mono_s", "t1_mono_s"])
check("overlay order: x1b, base, x1b, and x1b again at the end", lo == ["x1b", "base", "x1b", "x1b"])
check("no overlay is loaded inside a part", not [1 for r in rows for _, x in log if f(r, "t0_mono_s") <= x < f(r, "t1_mono_s")])
pr = [x for x in seen if x[0] == "PROMPT"]
check("P pressed before the question does not count; the usb part starts after P", len(pr) == 2 and
      f(rows[3], "t0_mono_s") - pr[0][3] > 0.9)
check("END is the last message", seen[-1][0] == "END")
rc, rows, seen, lo = idle(("cable in", "cable out"), fail=(2,))
check("base overlay fails: FAIL on the display, x1b loaded again", "made-up" in str(rc) and seen[-1][0] == "FAIL"
      and lo == ["x1b", "base", "x1b"] and len(rows) == 1)
rc, rows, seen, lo = idle(())
check("no P key: FAIL that names the cable, first three parts kept", "cable out" in str(rc) and seen[-1][0] == "FAIL" and
      len(rows) == 3 and lo[-1] == "x1b")

# the file of a run with the full lengths, through the analysis
d = tempfile.mkdtemp(dir=tmp)
Clock.t = 5000.0
I.HERE, I.mono, I.time = d, (lambda: Clock.t), types.SimpleNamespace(sleep=lambda x: setattr(Clock, "t", Clock.t + max(x, 0) + 1e-6))
P.mono, P.time = I.mono, I.time


class Keys(Quiet):
    def poll(self):
        return [dict(cmd="PRESENT")] if Quiet.msgs[-1][1] == "PROMPT" else []


def step(x):
    def g():
        Clock.t += 6
        return x
    return g


Quiet.display = True
I.Status, I.wait_jobs, I.load_x1b, I.load_base = Keys, lambda st, m: None, step("x1b"), step("base")
rc = I.main([])
o = os.path.join(d, "out_idle")
rows = table(os.path.join(o, "idle_test.csv"))
off = 1.7e9
t0, t9 = f(rows[0], "t0_mono_s") - 20, f(rows[3], "t1_mono_s") + 20
A.write_csv(os.path.join(o, "display.csv"), [dict(pc_unix_s=off + t0 + 30 * k, board_mono_s=t0 + 30 * k) for k in range(20)])
A.write_csv(os.path.join(o, "clock.csv"), [dict(video="v", pts_s=30.0 * k, pc_unix_s=off + t0 + 30 * k) for k in range(20)])
lev = dict(zip(("x1b_1", "base", "x1b_2", "usb"), (2.0, 3.0, 2.0, 2.5)))            # made up


def shown(t):
    return next((lev[r["part"]] for r in rows if f(r, "t0_mono_s") <= t < f(r, "t1_mono_s")), 9.0)


A.write_csv(os.path.join(o, "readings.csv"), [dict(video="v", pts_s=k / 5, V=12.0, A=round(shown(t0 + k / 5) / 12, 3),
                                                   Wa=shown(t0 + k / 5), Wb=shown(t0 + k / 5), Weye="")
                                              for k in range(int(5 * (t9 - t0)))])
m, _ = A.run_idletest(o, quiet=True)
check("full lengths: the analysis reads all four parts, each at its made-up level", rc == 0 and
      all(abs(m[k] - v) < 1e-6 for k, v in lev.items()) and
      [round(f(r, "t1_mono_s") - f(r, "t0_mono_s")) for r in rows] == [120, 120, 120, 60], str(m))
shutil.rmtree(tmp)
print(f"PILOT 2 TEST: {'PASS' if all(res) else 'FAIL'} ({sum(res)} of {len(res)})")
sys.exit(0 if all(res) else 1)
