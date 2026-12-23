"""E6, PC side: the big clock and slot display that is filmed next to the meter.

  python sw\\e6\\e6_display.py               connects to the board (host "pynq")
  python sw\\e6\\e6_display.py --host <ip>   if the name does not resolve
  python sw\\e6\\e6_display.py --demo        no board: a made-up sequence, to try the
                                            screen, the alarm and the camera position

Needs only Python with tkinter (part of the Windows installer). While it runs, Windows
does not sleep and does not switch the screen off.
Keys: V = "this slot was filmed badly" (the runner voids it and uses the spare slot)
      P = "I am at the board" (asked for once, before the slow-clock step)
      F11 = full screen on/off   Q = quit (asks nothing; the board keeps running)
Colours: blue idle, green run, grey gap or wait, yellow question, RED + sound = the
run failed, the connection is lost, or an expected message is more than 10 s late.
Writes e6_display_<date>_<time>.csv in the current folder: PC clock and board clock of
every message. That file is needed to match the video to the board's log.
"""
import argparse
import ctypes
import json
import os
import socket
import sys
import time
import tkinter as tk

BG = {"IDLE": "#0b3d91", "RUN": "#0a6b2d", "GAP": "#444444", "WAIT": "#444444",
      "PROMPT": "#a07800", "END": "#222222", "FAIL": "#d00000"}
LATE_S = 10.0


class Demo:
    """Stands in for the board."""
    SEQ = [("WAIT", "", "demo: get ready", 4), ("IDLE", "", "idle", 6),
           ("RUN", "S1", "one core busy", 6), ("IDLE", "S1", "idle", 6),
           ("PROMPT", "", "press P", 6), ("FAIL", "S1", "demo of the alarm", 6), ("END", "", "demo over", 0)]

    def __init__(self):
        self.i, self.t = 0, time.monotonic()

    def recv(self):
        if self.i < len(self.SEQ) and time.monotonic() >= self.t:
            k, s, tx, d = self.SEQ[self.i]
            self.i += 1
            self.t = time.monotonic() + d
            return [dict(kind=k, slot=s, text=tx, until=self.t if d else None, mono=time.monotonic())]
        return []

    def send(self, m):
        print("demo: would send", m)


class Link:
    def __init__(self, host, port):
        self.host, self.port, self.s, self.buf, self.next_try = host, port, None, b"", 0.0

    def recv(self):
        if self.s is None:
            if time.monotonic() < self.next_try:
                return []
            self.next_try = time.monotonic() + 3
            try:
                self.s = socket.create_connection((self.host, self.port), timeout=1.5)
                self.s.setblocking(False)
                self.buf = b""
            except OSError:
                self.s = None
                return []
        try:
            b = self.s.recv(65536)
            if not b:
                raise OSError("closed")
            self.buf += b
        except (BlockingIOError, InterruptedError):
            return []
        except OSError:
            self.s = None
            return []
        *lines, self.buf = self.buf.split(b"\n")
        return [json.loads(x) for x in lines]

    def send(self, m):
        if self.s is not None:
            try:
                self.s.sendall((json.dumps(m) + "\n").encode())
            except OSError:
                self.s = None


class App:
    def __init__(self, link, logpath):
        self.link = link
        self.log = open(logpath, "w", buffering=1)
        self.log.write("pc_unix_s,board_mono_s,kind,slot,repeat,text\n")
        self.st = None                        # last message
        self.off = 0.0                        # board mono - pc monotonic
        self.lost_since = None
        self.beep_at = 0.0
        self.note, self.note_until = "", 0.0
        r = self.r = tk.Tk()
        r.title("E6 display")
        r.attributes("-fullscreen", True)
        self.full = True
        h = r.winfo_screenheight()
        f = lambda k: ("Consolas", -max(14, int(h * k)), "bold")  # noqa: E731  (negative = pixels)
        self.clock = tk.Label(r, font=f(0.24), fg="white")
        self.slot = tk.Label(r, font=f(0.17), fg="white")
        self.state = tk.Label(r, font=f(0.12), fg="white")
        self.text = tk.Label(r, font=f(0.045), fg="white", wraplength=int(r.winfo_screenwidth() * 0.95))
        self.keys = tk.Label(r, font=f(0.025), fg="#dddddd",
                             text="V = badly filmed   P = I am at the board   F11 = full screen   Q = quit")
        for w in (self.clock, self.slot, self.state, self.text):
            w.pack(expand=True, fill="both")
        self.keys.pack(side="bottom", fill="x")
        for k in "vV":
            r.bind(k, lambda e: self.cmd("VOID", "marked as badly filmed"))
        for k in "pP":
            r.bind(k, lambda e: self.cmd("PRESENT", "confirmed: at the board"))
        for k in "qQ":
            r.bind(k, lambda e: r.destroy())
        r.bind("<F11>", self.toggle)
        self.tick()

    def toggle(self, _):
        self.full = not self.full
        self.r.attributes("-fullscreen", self.full)

    def cmd(self, c, note):
        st = self.st or {}
        self.link.send(dict(cmd=c, slot=st.get("slot", ""), kind=st.get("kind", "")))
        self.log.write(f"{time.time():.4f},,KEY_{c},{st.get('slot', '')},,\n")
        self.note, self.note_until = note, time.monotonic() + 4

    def tick(self):
        try:
            msgs = self.link.recv()
        except ValueError:
            msgs = []
        for m in msgs:
            self.off = m["mono"] - time.monotonic()
            self.st = m
            text = m.get("text", "").replace(",", ";")
            self.log.write(f"{time.time():.4f},{m['mono']:.6f},{m['kind']},{m.get('slot', '')},"
                           f"{m.get('repeat', 0)},{text}\n")
        now = time.time()
        self.clock["text"] = time.strftime("%H:%M:%S", time.localtime(now)) + f".{int(now * 10) % 10}"
        st = self.st
        kind, slot, text, alarm = "WAIT", "", "waiting for the board", False
        if st:
            kind, slot, text = st["kind"], st.get("slot", ""), st.get("text", "")
            alarm = kind == "FAIL"
            left = None if st.get("until") is None else st["until"] - (time.monotonic() + self.off)
            state = kind if left is None else f"{kind} {max(0, int(left + 0.999)):4d} s"
            if left is not None and left < -LATE_S and kind not in ("END", "FAIL"):
                alarm, state, text = True, "NO MESSAGE", "The board is late. Note the time; touch nothing."
            if isinstance(self.link, Link) and self.link.s is None and kind not in ("END", "FAIL"):
                self.lost_since = self.lost_since or time.monotonic()
                if time.monotonic() - self.lost_since > LATE_S:
                    alarm, state, text = True, "NO CONNECTION", "Lost the board. Note the time; touch nothing."
            else:
                self.lost_since = None
        else:
            state = "WAIT"
        bg = BG["FAIL"] if alarm else BG.get(kind, "#444444")
        if alarm and int(now * 2) % 2:
            bg = "#600000"
        self.slot["text"] = slot or "-"
        self.state["text"] = state
        self.text["text"] = self.note if time.monotonic() < self.note_until else text
        self.r["bg"] = bg
        for w in (self.clock, self.slot, self.state, self.text, self.keys):
            w["bg"] = bg
        if alarm and time.monotonic() > self.beep_at:
            self.beep_at = time.monotonic() + 1.5
            try:
                import winsound
                winsound.PlaySound("SystemHand", winsound.SND_ALIAS | winsound.SND_ASYNC)
            except (ImportError, RuntimeError):
                self.r.bell()
        self.r.after(50, self.tick)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="pynq")
    ap.add_argument("--port", type=int, default=5606)
    ap.add_argument("--demo", action="store_true")
    a = ap.parse_args()
    if sys.platform == "win32":               # no sleep, no screen off, while this runs
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x1 | 0x2)
    path = os.path.abspath(time.strftime("e6_display_%Y-%m-%d_%H%M%S.csv"))
    print("log:", path)
    App(Demo() if a.demo else Link(a.host, a.port), path).r.mainloop()
    print("log saved:", path)


if __name__ == "__main__":
    main()
