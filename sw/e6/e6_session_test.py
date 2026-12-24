"""E6: PC test of the session logic that a clean board run never reaches (run in WSL):
  .venv/bin/python sw/e6/e6_session_test.py
The real Session class runs with a stand-in for the array and CPU paths and a stand-in
clock register. Cases: the V key voids a slot and the spare slot repeats it; a C4 miss does
the same; a wrong checksum stops the session with exit 1 and a FAIL message; the slow-clock
step runs only after the P key, touches the fabric at no point while the clock is slow,
and restores the dividers in the safe order, also when it is interrupted.
A5: a core that should be idle over 3 % busy voids the slot; the first void slot is repeated.
Then whole sessions with the real window lengths (10 s and 30 s settling) on a made-up clock:
lengths of all windows, no message inside a window, loads.csv without holes, the wait for
timed jobs of the image, and the duration against the plan of e6_plan.py.
"""
import csv
import json
import os
import socket
import sys
import tempfile
import threading
import time
import types

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
for p in ("sw/pc_sim", "python", "sw", "sw/e6"):
    sys.path.insert(0, os.path.join(ROOT, p))
import e6_status  # noqa: E402
import e6_plan  # noqa: E402
import e6_power as E  # noqa: E402

PAR = dict(settle_s=0.05, act_win_s=0.25, idle_win_s=0.05, warmup_s=0.0, gap_min_s=0.0, addendum_commit="test")


class Reg:
    writes = []
    DIVISOR0, DIVISOR1 = 10, 1


class FakeClock:
    PL_CLK_CTRLS = [Reg]

    def set_pl_clk(self, i, d0, d1):
        for name, v in (("DIVISOR0", d0), ("DIVISOR1", d1)):     # PYNQ writes them in this order
            setattr(Reg, name, v)
            mhz = 1000 / (Reg.DIVISOR0 * Reg.DIVISOR1)
            Reg.writes.append(mhz)


class Clk:
    _instance = FakeClock()

    @property
    def fclk0_mhz(self):
        return 1000 / (Reg.DIVISOR0 * Reg.DIVISOR1)


class Paths:
    """Every fabric access goes through touch(); it fails if the clock is slow."""
    fail_at, count = None, 0

    def __init__(self, out):
        self.kf = types.SimpleNamespace(set_kt=lambda k: self.touch())
        self.x4 = types.SimpleNamespace(err=lambda: "")
        self.o = {c: dict(scores=None) for c in E.CONDS}

    def touch(self):
        assert abs(E.Clocks.fclk0_mhz - 100) < 1e-6, "FABRIC TOUCHED WHILE THE CLOCK IS SLOW"

    overlay_check = touch

    def full_check(self, c):
        self.touch()
        return True, "stand-in", 0.02

    def prepare(self, c):
        def one():
            self.touch()
            Paths.count += 1
            t = E.mono()
            time.sleep(0.02)
            return t, t, E.mono(), E.mono(), 0, 1, Paths.count != Paths.fail_at
        return one


def display(port, keys, seen):
    """keys: {(kind, slot prefix): command}, each sent once"""
    s = socket.create_connection(("127.0.0.1", port), timeout=20)
    buf = b""
    try:
        while True:
            b = s.recv(4096)
            if not b:
                return
            buf += b
            *ls, buf = buf.split(b"\n")
            for ln in ls:
                m = json.loads(ln)
                seen.append(m["kind"])
                for k in list(keys):
                    if m["kind"] == k[0] and m["slot"].startswith(k[1]):
                        s.sendall((json.dumps(dict(cmd=keys.pop(k), slot=m["slot"], kind=m["kind"])) + "\n").encode())
    except OSError:
        return


def fake_busy(disturb):
    """a load keeps its own cores busy, everything else is 0; disturb: {slot prefix of the
    active window, or number of the idle window: (busy0, busy1)}"""
    def busy(a, b):
        fr = sys._getframe(1)
        v = fr.f_locals
        if fr.f_code.co_name == "idle":
            return list(disturb.get(len(v["self"].idles), (0.0, 0.0)))
        used = () if v["drv"] == "sham" else v["cores"]
        return list(disturb.get(v["sid"][:2], [float(c in used) for c in (0, 1)]))
    return busy


def run(keys, fail_at=None, disturb=None, idle_hook=None):
    Reg.DIVISOR0, Reg.DIVISOR1, Reg.writes = 10, 1, []
    Paths.fail_at, Paths.count = fail_at, 0
    seen = []
    E.busy = fake_busy(disturb or {})
    with tempfile.TemporaryDirectory() as d:
        E.HERE = d
        json.dump(PAR, open(os.path.join(d, "e6_params.json"), "w"))
        th = threading.Thread(target=lambda: (time.sleep(0.3), display(PORT, dict(keys), seen)), daemon=True)
        th.start()
        old = E.Session.idle
        if idle_hook:
            E.Session.idle = idle_hook(old)
        try:
            rc = E.main(["main"])
        finally:
            E.Session.idle = old
        th.join(5)
        s = list(csv.DictReader(open(os.path.join(d, "out_main", "slots.csv")))) \
            if os.path.exists(os.path.join(d, "out_main", "slots.csv")) else []
    return rc, s, seen


PORT = 5706
E.PROMPT_S, E.SLOW_S = 4, 0.2
E.check_params, E.system_jobs = lambda p: [], lambda m: []        # very short windows, no systemd
E.Clocks = Clk()
E.Paths, E.sha16 = Paths, lambda s: E.SHA_REF
E.environment = lambda: ["PC test"]
E.Status = lambda path: e6_status.Status(path, PORT)
res = []


def check(name, ok, det=""):
    res.append(ok)
    print(f"  >>> {'PASS' if ok else 'FAIL'}  {name}  {det}", flush=True)


rc, s, seen = run({("RUN", "02-"): "VOID", ("PROMPT", ""): "PRESENT"})
v = [x["slot"] for x in s if x["void"] == "1"]
sp = [(x["slot"], x["cond"], x["round"]) for x in s if x["spare"] == "1"]
check("V key: slot 2 void, repeated once in round 1's spare slot", rc == 0 and v == ["02-N1000"]
      and len(sp) == 1 and sp[0][1:] == ("N1000", "1") and len(s) == 35, f"rc {rc} void {v} spare {sp} slots {len(s)}")
check("END reached the display", seen[-1] == "END", str(seen[-3:]))
check("slow clock: 63 x 63, then the old dividers, never above 100 MHz", len(Reg.writes) == 4
      and max(Reg.writes) <= 100 and min(Reg.writes) < 0.26 and (Reg.DIVISOR0, Reg.DIVISOR1) == (10, 1),
      " ".join(f"{x:.3f}" for x in Reg.writes))
rc, s, _ = run({("IDLE", "03-"): "VOID"})
v = [x["slot"] for x in s if x["void"] == "1"]
check("V key in an idle voids the slots on both sides", rc == 0 and [x[:2] for x in v] == ["03", "04"], str(v))
rc, s, _ = run({("PROMPT", ""): "PRESENT"}, disturb={"02": (0.5, 0.0)})
v = [(x["slot"], x["void_why"]) for x in s if x["void"] == "1"]
check("C4 miss voids the slot", rc == 0 and v == [("02-N1000", "C4 placement")]
      and sum(x["spare"] == "1" for x in s) == 1, str(v))
rc, s, seen = run({}, fail_at=40)
check("wrong checksum: exit 1, FAIL on the display", rc == 1 and "FAIL" in seen and "END" not in seen)


def hook(old):
    def idle(self, slot, *a, **k):
        r = old(self, slot, *a, **k)
        if slot == "C-slow":
            raise KeyboardInterrupt("test")
        return r
    return idle


rc, s, seen = run({("PROMPT", ""): "PRESENT"}, idle_hook=hook)
check("interrupted while slow: the clock is restored", rc == 1 and (Reg.DIVISOR0, Reg.DIVISOR1) == (10, 1)
      and "FAIL" in seen)


# ------------------------------------------------ whole sessions on a made-up clock

class Clock:
    t = 1000.0

    @classmethod
    def sleep(cls, d):
        cls.t += max(0.0, d) + 1e-6


class Quiet:
    """Status without a socket: keeps every message; the P key is pressed at the prompt"""
    def __init__(self, path):
        Quiet.msgs = self.m = []

    def emit(self, kind, text="", slot="", until=None):
        self.m.append((Clock.t, kind, slot, text, until))

    def poll(self):
        return [dict(cmd="PRESENT")] if self.m[-1][1] == "PROMPT" else []

    def wait_display(self, timeout):
        return True

    def close(self):
        pass


class SlowPaths(Paths):
    """passes and checks take as long as in the dry run"""
    def full_check(self, c):
        Clock.sleep(e6_plan.CHECK_S / 9)
        return True, "stand-in", e6_plan.CHECK_S / 9

    def prepare(self, c):
        def one():
            t = Clock.t
            Clock.sleep(e6_plan.PASS_S[c])
            return t, t, Clock.t, Clock.t, 0, 1, True
        return one


def whole(settle, disturb=None, jobs=None, args=("main",)):
    Clock.t = 1000.0
    Reg.DIVISOR0, Reg.DIVISOR1, Reg.writes = 10, 1, []
    E.mono, E.time = (lambda: Clock.t), types.SimpleNamespace(sleep=Clock.sleep, time=lambda: Clock.t)
    E.Status, E.Paths, E.busy = Quiet, SlowPaths, fake_busy(disturb or {})
    E.check_params, E.PROMPT_S, E.SLOW_S = e6_plan.check_params, e6_plan.PROMPT_S, e6_plan.SLOW_S
    E.system_jobs = jobs or (lambda m: [])
    par = dict(settle_s=settle, act_win_s=60, idle_win_s=40, warmup_s=300, gap_min_s=120,
               addendum_commit="abcdef1")
    with tempfile.TemporaryDirectory() as d:
        E.HERE = d
        json.dump(par, open(os.path.join(d, "e6_params.json"), "w"))
        rc = E.main(list(args))
        f = lambda n: list(csv.DictReader(open(os.path.join(d, "out_main", n + ".csv"))))  # noqa: E731
        return rc, par, f("slots"), f("idles"), f("loads"), list(Quiet.msgs)


F = float
for settle in (10, 30):
    rc, par, s, idl, lo, msg = whole(settle)
    n = f"settling {settle} s: "
    check(n + "34 slots, none void, exit 0", rc == 0 and len(s) == 34 and not any(int(x["void"]) for x in s))
    win = [(F(x["w0_s"]), F(x["w1_s"])) for x in s + idl]
    slow = [x for x in lo if x["kind"] == "slow"]
    check(n + "every window has its length and starts one settling time after the change",
          all(abs(F(x["w1_s"]) - F(x["w0_s"]) - 60) < 1e-3 and abs(F(x["w0_s"]) - F(x["t0_s"]) - settle) < 1e-3
              for x in s)
          and sorted(round(F(x["w1_s"]) - F(x["w0_s"])) for x in idl) == [40] * (len(idl) - 1) + [60]
          and all(abs(F(idl[int(x["idle_after"])]["w0_s"]) - F(x["t_end_s"]) - settle) < 1e-3 for x in s)
          and not any(int(x["settle_overrun"]) for x in idl))
    check(n + "no message inside a window", not [m for m in msg for a, b in win if a <= m[0] < b])
    check(n + "loads.csv: no holes, first second to last, every run at its logged time",
          all(a["t1_s"] == b["t0_s"] for a, b in zip(lo, lo[1:])) and F(lo[0]["t0_s"]) == 1000.0
          and [(x["slot"], x["t0_s"], x["t1_s"], x["cond"]) for x in lo if x["kind"] == "run"]
          == [(x["slot"], x["t0_s"], x["t_end_s"], x["cond"]) for x in s] and len(slow) == 1,
          f"{len(lo)} rows")
    t0 = next(m[0] for m in msg if m[3].startswith("Warm-up"))
    end = next(m[0] for m in msg if m[1] == "END") - t0
    want = sum(x for _, x in e6_plan.plan(par)) - e6_plan.PROMPT_S         # P is pressed at once here
    rl = [msg[k][0] - t0 for k in range(len(msg)) if msg[k][1] == "GAP"]
    check(n + "duration as planned within 1 %", abs(end / want - 1) < 0.01,
          f"{end / 60:.1f} min, plan {want / 60:.1f}; rounds end at " + " ".join(f"{x / 60:.1f}" for x in rl))

    # a disturbed active window (third slot, SHAM), as apt-daily did in the first dry run
    rc, par, s, *_ = whole(settle, {"03": (0.0, 0.8)})
    v = [(x["slot"], x["void_why"]) for x in s if x["void"] == "1"]
    sp = [(x["slot"], x["round"]) for x in s if x["spare"] == "1"]
    check(n + "disturbed slot void and repeated in the spare slot", rc == 0 and len(s) == 35 and
          v == [("03-SHAM", "active: core 1 80.0 % busy")] and sp == [("09-SHAMs", "1")], f"{v} {sp}")

rc, _, s, *_ = whole(10, {2: (0.0, 0.17)})
v = [(x["slot"], x["void_why"]) for x in s if x["void"] == "1"]
check("disturbed idle window voids both neighbours, the first is repeated", rc == 0 and v ==
      [("02-N1000", "idle after: core 1 17.0 % busy"), ("03-SHAM", "idle before: core 1 17.0 % busy")]
      and [x["cond"] for x in s if x["spare"] == "1"] == ["N1000"], str(v))
rc, _, s, *_ = whole(10, {"01": (1.0, 0.03), "06": (1.0, 1.0), "02": (1.0, 0.031)})   # 09 is the spare
v = [x["slot"] for x in s if x["void"] == "1"]
check("exactly 3 % is no void; T1000 may use both cores; core-1 runs may use core 1",
      v == ["02-N1000"] and [(x["cond"], F(x["busy1"])) for x in s[17:19]] ==
      [("X1000c1", 1.0), ("N1000c1", 1.0)], str(v))
rc, _, s, *_ = whole(10, {"18": (0.05, 1.0)})
v = [(x["slot"], x["void_why"]) for x in s if x["void"] == "1"]
check("core 0 busy in a core-1 run voids it", v == [("18-N1000c1", "active: core 0 5.0 % busy")], str(v))
need = []


def job(m):
    need.append(m)
    left = 1500 - Clock.t
    return [("apt-daily", max(0, int(left)))] if left > -40 and left < 60 * m else []


rc, par, s, _, _, msg = whole(30, jobs=job)
w = [m for m in msg if "own job" in m[3]]
st = next(m[0] for m in msg if m[3].startswith("Start the display"))
check("a timed job of the image due in the session is waited for", rc == 0 and len(w) > 3 and st > 1540
      and need[0] * 60 > e6_plan.longest(par), f"{len(w)} waits, display asked for at {st:.0f} s, looks {need[0]} min ahead")
rc, par, s, _, _, msg = whole(30, jobs=job, args=("main", "nowait"))
check("main nowait does not wait", rc == 0 and not [m for m in msg if "own job" in m[3]])
bad = [dict(par, settle_s=5), dict(par, settle_s=12), dict(par, act_win_s=50), dict(par, act_win_s=130),
       dict(par, idle_win_s=30), dict(par, addendum_commit=""), {k: v for k, v in par.items() if k != "idle_win_s"}]
check("parameters outside the rules are refused, good ones not",
      all(e6_plan.check_params(p) for p in bad) and not e6_plan.check_params(par))
print(f"SESSION TEST: {'PASS' if all(res) else 'FAIL'} ({sum(res)} of {len(res)})")
sys.exit(0 if all(res) else 1)
