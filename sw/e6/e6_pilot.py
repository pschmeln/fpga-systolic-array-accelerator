"""E6 pilot, board side: idle and synthetic loads only (results/e6/prediction_2026-12-23.txt,
section 5). It loads the X1b overlay, so the idle state is the one of the main session, and
then never touches the array: no DMA job and no network inference, so it cannot show any
ratio between the compared paths.

  python3 e6_pilot.py            the pilot, about 19 min (via run_pilot.sh)
  python3 e6_pilot.py short      every segment 3 s: a test of the program only

Writes out_pilot[_short]/segments.csv (start and end of every segment on the board's
monotonic clock, the true duty of every load, how busy both cores were), events.csv, env.txt.
"""
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from e6_status import Status, core_ticks, mono, system_jobs  # noqa: E402

SEQ = [("idle", 120), ("S", 60), ("idle", 120), ("T", 60), ("idle", 120), ("D47", 60),
       ("idle", 60), ("S", 60), ("idle", 60), ("D80", 60), ("idle", 60), ("S", 60),
       ("idle", 60), ("S", 60), ("idle", 60)]
TEXT = {"S": "one core busy", "T": "two cores busy", "D47": "one core half busy (47 ms)",
        "D80": "one core half busy (80 ms)"}
ARGS = {"S": ["spin"], "T": ["spin2"], "D47": ["duty", "47"], "D80": ["duty", "80"]}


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
        from pynq import MMIO, Overlay
        from pynq.ps import Clocks
        from e3d_mlp import INFO, INFO_EXPECTED
        from e5_timing import environment
        from x1a_lean import md5
        from x4_chost import BIT_MD5, HWH_MD5
        bit = os.path.join(HERE, "accel.bit")
        assert md5(bit) == BIT_MD5 and md5(os.path.join(HERE, "accel.hwh")) == HWH_MD5, "overlay md5"
        ol = Overlay(bit, download=True)
        info = MMIO(ol.ip_dict["systolic"]["phys_addr"], 0x40).read(INFO)
        assert info == INFO_EXPECTED and abs(Clocks.fclk0_mhz - 100) < 1e-3, "INFO or FCLK0"
        with open(os.path.join(out, "env.txt"), "w") as f:
            f.write("\n".join(environment()) + f"\nINFO {info:#010x}\n")
            f.write(subprocess.run(["ps", "-eLo", "pid,psr,pcpu,comm"], capture_output=True,
                                   text=True).stdout)
        while not short:                      # not while the image's own timed jobs run
            due = system_jobs(24)
            print("system jobs due within 24 min:", due, flush=True)
            if not due:
                break
            st.emit("WAIT", f"The board has its own job to do first: {due[0][0]} in {due[0][1] // 60} min. Wait.")
            time.sleep(60)
        if not short:
            st.emit("WAIT", "Start the display on the PC now")
            if not st.wait_display(900):
                raise RuntimeError("no display connected within 15 min")
        lead = 3 if short else 60
        st.emit("WAIT", "Close the browser tab. Start the recording.", until=mono() + lead)
        time.sleep(lead)
        n = 0
        for i, (kind, secs) in enumerate(SEQ):
            secs = 3 if short else secs
            k0 = core_ticks()
            if kind == "idle":
                t0 = st.emit("IDLE", "idle", f"i{i}", until=mono() + secs)
                sleep_until(t0 + secs)
                duty = 0.0
            else:
                n += 1
                t0 = st.emit("RUN", TEXT[kind], f"{kind}-{n}", until=mono() + secs)
                a = ARGS[kind]
                p = subprocess.run([os.path.join(HERE, "e6_load"), a[0], str(secs)] + a[1:],
                                   capture_output=True, text=True)
                print("   " + p.stdout.strip().replace("\n", "\n   "), flush=True)
                if p.returncode:
                    raise RuntimeError(f"load {kind} failed: {p.stdout}{p.stderr}")
                duty = float(p.stdout.split("duty")[1].split()[0])
            t1, k1 = mono(), core_ticks()
            rows.append([i, kind, t0, t1, duty] + [(b[1] - a[1]) / max(1, b[0] - a[0]) for a, b in zip(k0, k1)])
            st.poll()                         # a V key press is only logged
        rc = 0
        st.emit("END", "Pilot finished. Stop the recording.")
    except BaseException as e:  # noqa: BLE001
        st.emit("FAIL", f"{type(e).__name__}: {e}")
        raise
    finally:
        with open(os.path.join(out, "segments.csv"), "w") as f:
            f.write("seg,kind,t0_mono_s,t1_mono_s,duty,busy0,busy1\n")
            for r in rows:
                f.write(f"{r[0]},{r[1]},{r[2]:.6f},{r[3]:.6f},{r[4]:.5f},{r[5]:.4f},{r[6]:.4f}\n")
        print(f"segments {len(rows)} of {len(SEQ)}")
        print(f"RESULT: {'PASS' if rc == 0 else 'FAIL'}{' (SHORT TEST)' if short else ''}", flush=True)
        st.close()
    return rc


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
