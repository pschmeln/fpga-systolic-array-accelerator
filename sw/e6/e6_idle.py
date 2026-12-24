"""E6 idle test, board side (results/e6/analysis_addendum_3_2026-12-24.txt, "Idle test").
Descriptive: it enters no rule and no verdict. It asks why idle was about 1.80 W in pilot 1
and 3.19 to 3.21 W in results/b1 (base overlay, micro-USB cable plugged in).

  x1b_1  120 s   X1b overlay, idle
  base   120 s   base overlay of the PYNQ image, idle
  x1b_2  120 s   X1b overlay again, idle
  usb     60 s   the same, with the micro-USB cable to the PC plugged in

The program loads the overlays itself, between the parts, so nobody has to be logged in.
The two cable steps are done by the operator, who presses P on the PC display after each.
Every part starts after the overlay is loaded or the cable is in, and holds no action.
No inference and no DMA job at any time. At the end the X1b overlay is loaded once more
and checked, also after an error.

  python3 e6_idle.py             about 9 min plus the cable steps (via run_idle.sh)
  python3 e6_idle.py short       every part 3 s, needs a display too: a test of the program

Writes out_idle[_short]/idle_test.csv (start and end of every part on the board's monotonic
clock), events.csv, env.txt.
"""
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from e6_pilot import DISPLAY_S, LEAD_S, load_x1b, sleep_until, wait_jobs  # noqa: E402
from e6_status import Status, core_ticks, mono  # noqa: E402

PARTS = [("x1b_1", 120), ("base", 120), ("x1b_2", 120), ("usb", 60)]
TEXT = {"x1b_1": "idle, x1b overlay", "base": "idle, base overlay", "x1b_2": "idle, x1b overlay again",
        "usb": "idle, micro-USB cable plugged in"}
KEY_S = 300                                   # wait for the P key at a cable step
LOAD_S = 30                                   # allowance for loading one overlay
JOB_MIN = int((DISPLAY_S + LEAD_S + 2 * LOAD_S + KEY_S + sum(s for _, s in PARTS)) / 60) + 1
# the files of the PYNQ 3.1.1 image, read 2026-12-24
BASE_BIT_MD5 = "9f63e89548732917d9c0754bed31b6a0"
BASE_HWH_MD5 = "098a519f0ab6dfa850fb4e57a481acc7"
PLUG = ("Plug the micro-USB cable in: small plug into the board, then the big plug into the PC. "
        "Hands off. Then press P.")
UNPLUG = "Take the micro-USB cable out: at the PC first, then at the board. Then press P."


def load_base():
    """the base overlay the way results/b1 loaded it. -> what was read"""
    import pynq.overlays.base as pkg
    from pynq.ps import Clocks
    from x1a_lean import md5
    d = os.path.dirname(pkg.__file__)
    assert md5(os.path.join(d, "base.bit")) == BASE_BIT_MD5 and \
        md5(os.path.join(d, "base.hwh")) == BASE_HWH_MD5, "base overlay md5"
    ol = pkg.BaseOverlay("base.bit")
    assert ol.is_loaded() and "systolic" not in ol.ip_dict, "base overlay not loaded"
    return f"base overlay loaded: {len(ol.ip_dict)} IPs, FCLK0 {Clocks.fclk0_mhz} MHz"


def wait_key(st, text, slot, secs):
    """the P key; one pressed before the question does not count"""
    st.poll()
    end = mono() + secs
    st.emit("PROMPT", text, slot, until=end)
    while mono() < end:
        time.sleep(0.2)
        if any(m.get("cmd") == "PRESENT" for m in st.poll()):
            return
    raise RuntimeError("the P key was not pressed in time. Take the micro-USB cable out")


def main(argv):
    short = "short" in argv
    out = os.path.join(HERE, "out_idle" + ("_short" if short else ""))
    os.makedirs(out)                          # never overwrites an earlier run
    st = Status(os.path.join(out, "events.csv"))
    rows, rc, x1b = [], 1, False              # x1b: the last overlay loaded is X1b
    key_s = 30 if short else KEY_S
    env = open(os.path.join(out, "env.txt"), "w", buffering=1)

    def note(s):
        env.write(s + "\n")
        print(s, flush=True)

    def part(name, secs):
        secs = 3 if short else secs
        k0 = core_ticks()
        t0 = st.emit("IDLE", TEXT[name], name, until=mono() + secs)
        sleep_until(t0 + secs)
        t1, k1 = mono(), core_ticks()
        rows.append((name, t0, t1))
        bz = [100 * (b[1] - a[1]) / max(1, b[0] - a[0]) for a, b in zip(k0, k1)]
        note(f"{name}: {t1 - t0:.3f} s, cores {bz[0]:.2f} / {bz[1]:.2f} % busy")
        st.poll()                             # a V key press is only logged

    try:
        st.emit("WAIT", "loading the overlay")
        note(load_x1b())
        x1b = True
        from e5_timing import environment
        env.write("\n".join(environment()) + "\n")
        if not short:
            wait_jobs(st, JOB_MIN)
        st.emit("WAIT", "Start the display on the PC now")
        if not st.wait_display(DISPLAY_S):
            raise RuntimeError(f"no display connected within {DISPLAY_S // 60} min")
        lead = 3 if short else LEAD_S
        st.emit("WAIT", "Close the browser tab. Start the recording.", until=mono() + lead)
        time.sleep(lead)
        part(*PARTS[0])
        st.emit("WAIT", "loading the base overlay. Touch nothing.")
        x1b = False
        note(load_base())
        part(*PARTS[1])
        st.emit("WAIT", "loading the x1b overlay. Touch nothing.")
        note(load_x1b())
        x1b = True
        part(*PARTS[2])
        wait_key(st, PLUG, "cable in", key_s)
        part(*PARTS[3])
        wait_key(st, UNPLUG, "cable out", key_s)
        st.emit("WAIT", "last check. Touch nothing.")
        x1b = False
        note("at the end: " + load_x1b())
        x1b = True
        rc = 0
        st.emit("END", "Idle test finished. Stop the recording. Is the micro-USB cable out?")
    except BaseException as e:  # noqa: BLE001
        st.emit("FAIL", f"{type(e).__name__}: {e}")
        raise
    finally:
        if not x1b:                           # never leave another overlay behind
            try:
                note("after an error: " + load_x1b())
            except Exception as e:  # noqa: BLE001
                note(f"X1B OVERLAY NOT RESTORED: {type(e).__name__}: {e}")
        with open(os.path.join(out, "idle_test.csv"), "w") as f:
            f.write("part,t0_mono_s,t1_mono_s\n")
            for r in rows:
                f.write(f"{r[0]},{r[1]:.6f},{r[2]:.6f}\n")
        print(f"parts {len(rows)} of {len(PARTS)}")
        print(f"RESULT: {'PASS' if rc == 0 else 'FAIL'}{' (SHORT TEST)' if short else ''}", flush=True)
        env.close()
        st.close()
    return rc


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
