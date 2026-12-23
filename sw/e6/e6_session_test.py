"""E6: PC test of the session logic that a clean board run never reaches (run in WSL):
  .venv/bin/python sw/e6/e6_session_test.py
The real Session class runs with a stand-in for the array and CPU paths and a stand-in
clock register. Cases: the V key voids a slot and the spare slot repeats it; a C4 miss does
the same; a wrong checksum stops the session with exit 1 and a FAIL message; the slow-clock
step runs only after the P key, touches the fabric at no point while the clock is slow,
and restores the dividers in the safe order, also when it is interrupted.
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


def run(keys, fail_at=None, busy_miss=None, idle_hook=None):
    Reg.DIVISOR0, Reg.DIVISOR1, Reg.writes = 10, 1, []
    Paths.fail_at, Paths.count = fail_at, 0
    seen, n = [], [0]

    def busy(a, b):
        n[0] += 1
        return [0.5, 0.5] if n[0] == busy_miss else [1.0, 1.0]
    E.busy = busy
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
rc, s, _ = run({("PROMPT", ""): "PRESENT"}, busy_miss=5)     # busy() calls: idle, idle, slot 1, idle, slot 2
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
print(f"SESSION TEST: {'PASS' if all(res) else 'FAIL'} ({sum(res)} of {len(res)})")
sys.exit(0 if all(res) else 1)
