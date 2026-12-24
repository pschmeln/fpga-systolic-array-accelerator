"""E6 pilot 2, board side: idle and synthetic loads only (results/e6/prediction_2026-12-23.txt,
section 5, with the load list of addendum 3, A17). It loads the X1b overlay, so the idle state is the one of the main session, and
then never touches the array: no DMA job and no network inference, so it cannot show any
ratio between the compared paths.

  python3 e6_pilot.py            the pilot, 19.5 min (via run_pilot.sh)
  python3 e6_pilot.py short      every segment 3 s: a test of the program only

Writes out_pilot[_short]/segments.csv (start and end of every segment on the board's
monotonic clock, the true duty of the load on each core, how busy both cores were, and for the
pulsed loads the largest time between the two cores starting the same busy half), events.csv, env.txt.
"""
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from e6_status import Status, core_ticks, mono, system_jobs  # noqa: E402

SEQ = [("idle", 120), ("T", 60), ("idle", 60), ("DD47", 90), ("idle", 60), ("S", 60), ("idle", 60),
       ("DD80", 90), ("idle", 60), ("T", 60), ("idle", 60), ("DD41", 90), ("idle", 60), ("S", 60),
       ("idle", 60), ("T", 60), ("idle", 60)]
TEXT = {"S": "one core busy", "T": "two cores busy", "DD47": "both cores half busy (47 ms)",
        "DD80": "both cores half busy (80 ms)", "DD41": "both cores half busy (41 ms)"}
ARGS = {"S": ["spin"], "T": ["spin2"], "DD47": ["duty2", "47"], "DD80": ["duty2", "80"],
        "DD41": ["duty2", "41"]}
BUSY_MAX = 0.03                               # A24; the same number as in python/e6_analyze.py
DISPLAY_S = 300                               # the display must connect within this time
LEAD_S = 60
# minutes without a timed job of the image, looked at before the display is asked for
JOB_MIN = int((DISPLAY_S + LEAD_S + sum(s for _, s in SEQ)) / 60) + 1


def over_duty(where, busy, duty):
    """addendum 4, A24: cores on which something else than the load ran for over 3 % of the
    segment. No commas. What it means for the pilot is decided on the PC (e6_analyze.py board)."""
    return [f"{where}: core {c} {100 * b:.1f} % busy; its load {100 * d:.1f} %"
            for c, (b, d) in enumerate(zip(busy, duty)) if not b - d <= BUSY_MAX + 1e-9]


def parse_load(txt):
    """output of e6_load -> (duty of core 0, duty of core 1, skew in ms)"""
    duty, skew = [0.0, 0.0], 0.0
    for ln in txt.splitlines():
        w = ln.split()
        if w and w[0] == "cpu":
            duty[int(w[1])] = float(w[w.index("duty") + 1])
        elif w and w[0] == "skew_ms":
            skew = float(w[1])
    return duty[0], duty[1], skew


def load_x1b():
    """download the X1b overlay and check that it is the right one. -> what was read"""
    from pynq import MMIO, Overlay
    from pynq.ps import Clocks
    from e3d_mlp import INFO, INFO_EXPECTED
    from x1a_lean import md5
    from x4_chost import BIT_MD5, HWH_MD5
    bit = os.path.join(HERE, "accel.bit")
    assert md5(bit) == BIT_MD5 and md5(os.path.join(HERE, "accel.hwh")) == HWH_MD5, "overlay md5"
    ol = Overlay(bit, download=True)
    info = MMIO(ol.ip_dict["systolic"]["phys_addr"], 0x40).read(INFO)
    assert info == INFO_EXPECTED and abs(Clocks.fclk0_mhz - 100) < 1e-3, "INFO or FCLK0"
    return f"x1b overlay loaded: INFO {info:#010x} FCLK0 {Clocks.fclk0_mhz} MHz"


def wait_jobs(st, minutes):
    """not while the image's own timed jobs run"""
    while True:
        due = system_jobs(minutes)
        print(f"system jobs due within {minutes} min:", due, flush=True)
        if not due:
            return
        st.emit("WAIT", f"The board has its own job to do first: {due[0][0]} in {due[0][1] // 60} min. Wait.")
        time.sleep(60)


def sleep_until(t):
    while True:
        d = t - mono()
        if d <= 0:
            return
        time.sleep(d)


def main(argv):
    short = "short" in argv
    out = os.path.join(HERE, "out_pilot" + ("_short" if short else ""))
    os.makedirs(out)                          # never overwrites an earlier run
    st = Status(os.path.join(out, "events.csv"))
    rows, rc = [], 1
    try:
        st.emit("WAIT", "loading the overlay")
        what = load_x1b()
        print(what, flush=True)
        from e5_timing import environment
        with open(os.path.join(out, "env.txt"), "w") as f:
            f.write("\n".join(environment()) + f"\n{what}\n")
            f.write(subprocess.run(["ps", "-eLo", "pid,psr,pcpu,comm"], capture_output=True,
                                   text=True).stdout)
        if not short:
            wait_jobs(st, JOB_MIN)
            st.emit("WAIT", "Start the display on the PC now")
            if not st.wait_display(DISPLAY_S):
                raise RuntimeError(f"no display connected within {DISPLAY_S // 60} min")
        lead = 3 if short else LEAD_S
        st.emit("WAIT", "Close the browser tab. Start the recording.", until=mono() + lead)
        time.sleep(lead)
        n, bad = 0, []
        for i, (kind, secs) in enumerate(SEQ):
            secs = 3 if short else secs
            k0 = core_ticks()
            if kind == "idle":
                t0 = st.emit("IDLE", "idle", f"i{i}", until=mono() + secs)
                sleep_until(t0 + secs)
                d0 = d1 = skew = 0.0
            else:
                n += 1
                t0 = st.emit("RUN", TEXT[kind], f"{kind}-{n}", until=mono() + secs)
                a = ARGS[kind]
                p = subprocess.run([os.path.join(HERE, "e6_load"), a[0], str(secs)] + a[1:],
                                   capture_output=True, text=True)
                print("   " + p.stdout.strip().replace("\n", "\n   "), flush=True)
                if p.returncode:
                    raise RuntimeError(f"load {kind} failed: {p.stdout}{p.stderr}")
                d0, d1, skew = parse_load(p.stdout)
            t1, k1 = mono(), core_ticks()
            b0, b1 = [(b[1] - a[1]) / max(1, b[0] - a[0]) for a, b in zip(k0, k1)]
            rows.append([i, kind, t0, t1, d0, d1, b0, b1, skew])
            bad += over_duty(f"segment {i} {kind}", (b0, b1), (d0, d1))
            st.poll()                         # a V key press is only logged
        rc = 0
        print("disturbed segments (busy minus duty over 3 %; A24):", bad or "none", flush=True)
        st.emit("END", "Pilot finished. Stop the recording."
                + (" A segment was disturbed: tell the Worker." if bad else ""))
    except BaseException as e:  # noqa: BLE001
        st.emit("FAIL", f"{type(e).__name__}: {e}")
        raise
    finally:
        with open(os.path.join(out, "segments.csv"), "w") as f:
            f.write("seg,kind,t0_mono_s,t1_mono_s,duty0,duty1,busy0,busy1,skew_ms\n")
            for r in rows:
                f.write(f"{r[0]},{r[1]},{r[2]:.6f},{r[3]:.6f},{r[4]:.5f},{r[5]:.5f},"
                        f"{r[6]:.4f},{r[7]:.4f},{r[8]:.4f}\n")
        print(f"segments {len(rows)} of {len(SEQ)}")
        print(f"RESULT: {'PASS' if rc == 0 else 'FAIL'}{' (SHORT TEST)' if short else ''}", flush=True)
        st.close()
    return rc


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
