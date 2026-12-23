"""E6, board side: state messages for the PC display, and the event log.

The runner (e6_power.py) or the pilot (e6_pilot.py) calls emit() at a state change.
That writes one row to the event log and sends one short JSON line over TCP to every
connected display (e6_display.py on the PC). Between state changes nothing is sent
and nothing runs: the PC opens the connection, the kernel holds it, and emit()/poll()
are the only places that touch the socket. All state changes lie in discarded time.
All times are CLOCK_MONOTONIC seconds; the display logs its own clock next to them,
which gives the board-PC clock offset.
"""
import json
import socket
import subprocess
import time

PORT = 5606


def mono():
    return time.clock_gettime(time.CLOCK_MONOTONIC)


HEAVY = ("apt-daily", "apt-daily-upgrade", "man-db", "e2scrub_all", "fstrim")


def system_jobs(minutes):
    """Read-only look at the image's own timed jobs. In the dry run of 2026-12-23
    apt-daily kept the second core busy for 40 s in the middle of a slot.
    -> [(unit, seconds until it starts; 0 = running now)] within the given time"""
    out = []
    for u in HEAVY:
        def show(unit, prop):
            return subprocess.run(["systemctl", "show", unit, "-p", prop, "--value"],
                                  capture_output=True, text=True).stdout.strip()
        if show(u + ".service", "ActiveState") in ("active", "activating"):
            out.append((u, 0))
            continue
        nxt = show(u + ".timer", "NextElapseUSecRealtime")
        try:                                  # "Wed 2026-12-23 19:15:37 UTC"
            t = time.mktime(time.strptime(" ".join(nxt.split()[1:3]), "%Y-%m-%d %H:%M:%S"))
        except ValueError:
            continue
        if t - time.time() < 60 * minutes:
            out.append((u, max(0, int(t - time.time()))))
    return out


def core_ticks():
    """per core (total, busy) jiffies from /proc/stat"""
    r = []
    with open("/proc/stat") as f:
        for ln in f.read().splitlines()[1:3]:
            v = [int(x) for x in ln.split()[1:9]]
            r.append((sum(v), sum(v) - v[3] - v[4]))
    return r


class Status:
    def __init__(self, path, port=PORT):
        self.log = open(path, "w", buffering=1)
        self.log.write("mono_s,realtime_s,kind,slot,text,until_mono_s\n")
        self.srv = socket.socket()
        self.srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.srv.bind(("", port))
        self.srv.listen(4)
        self.srv.setblocking(False)
        self.conns = []                      # [socket, unread bytes]
        self.last = None

    def _accept(self):
        while True:
            try:
                c, _ = self.srv.accept()
            except (BlockingIOError, InterruptedError):
                return
            c.setblocking(False)
            c.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            self.conns.append([c, b""])
            if self.last:                    # with a fresh clock value
                self._send(self.conns[-1], dict(self.last, mono=mono(), repeat=1))

    def _send(self, conn, msg):
        try:
            conn[0].sendall((json.dumps(msg) + "\n").encode())
        except OSError:
            conn[0].close()
            if conn in self.conns:
                self.conns.remove(conn)

    def emit(self, kind, text="", slot="", until=None):
        """kind: WAIT IDLE RUN GAP PROMPT FAIL END. until: planned end (mono s)."""
        t = mono()
        clean = text.replace(",", ";").replace("\n", " ")
        self.log.write(f"{t:.6f},{time.time():.6f},{kind},{slot},{clean},"
                       f"{'' if until is None else round(until, 3)}\n")
        print(f"[{t:.3f}] {kind:6s} {slot:14s} {text}", flush=True)
        self._accept()
        self.last = dict(mono=t, kind=kind, slot=slot, text=text, until=until)
        for c in list(self.conns):
            self._send(c, dict(self.last, mono=mono()))
        return t

    def poll(self):
        """-> list of command dicts sent by the display since the last call"""
        self._accept()
        out = []
        for c in list(self.conns):
            try:
                while True:
                    b = c[0].recv(4096)
                    if not b:
                        c[0].close()
                        self.conns.remove(c)
                        break
                    c[1] += b
            except (BlockingIOError, InterruptedError):
                pass
            except OSError:
                self.conns.remove(c)
            *lines, c[1] = c[1].split(b"\n")
            for ln in lines:
                try:
                    out.append(json.loads(ln))
                except ValueError:
                    pass
        for m in out:
            t = mono()
            self.log.write(f"{t:.6f},{time.time():.6f},CMD_{m.get('cmd')},{m.get('slot', '')},"
                           f"shown state {m.get('kind', '')},\n")
            print(f"[{t:.3f}] command from the display: {m}", flush=True)
        return out

    def wait_display(self, timeout):
        end = mono() + timeout
        while mono() < end:
            self._accept()
            if self.conns:
                return True
            time.sleep(0.5)
        return False

    def close(self):
        self.poll()                          # unread input would turn close() into a reset,
        for c, _ in self.conns:              # and the display would lose the last message
            try:
                c.shutdown(socket.SHUT_WR)
            except OSError:
                pass
        time.sleep(1)
        for c, _ in self.conns:
            c.close()
        self.srv.close()
        self.log.close()
