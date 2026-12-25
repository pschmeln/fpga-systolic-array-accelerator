"""E6: from a film of the meter to the tables that python/e6_analyze.py reads, for every film after
pilot 1 (pilot 1 was read with e6_frames.py, which stays as it was). It reads no digits itself: the
readers are e6_reader_a.py and e6_reader_b.py, which see only the crops written here.

Run in Git Bash or PowerShell in the project folder. The readers are started from here in WSL.
<work>: a new folder outside the repository, one per film. <board>: folder with segments.csv and
display.csv (pilot 2), idle_test.csv and display.csv (idle test), or slots.csv, idles.csv, loads.csv
and display.csv (main session).

  0. pilot 2 only, before the film is opened: python python/e6_analyze.py board <board>
         "REPEAT": stop here, the film is kept and not read (A29)
  1. python python/e6_film.py start <film> <work>
         hash, time stamps, position of the meter, frames with the clock
     by eye: meter_check.png (every row the same picture, upright, digits whole)
     by eye: clock.png -> <work>/clock_eye.csv, lines "n,clock", e.g. 0,13:13:49.2
     only if the meter was pushed to another place during the film (idle test, cable):
         python python/e6_film.py moved <work> <from> <to>     seconds of the film in which it lay still again
     by eye: meter_check_moved.png
     main session only, if "read" asks for it because the film runs on for long after END (A8, A34):
         python python/e6_film.py clock <work> <seconds>       new frames with the clock, only up to there
     by eye: clock.png -> clock_eye.csv again
  2. python python/e6_film.py read <work> <board>
         crops (a frame every 0.2 s, and every frame of the clip), both readers, pictures to read by eye.
         Main session: nothing after END is used, no clock reading and no meter reading (A34)
     by eye: eye_*.png   -> <work>/eye.csv        lines "n,V,A,W"; x = not readable
     by eye: check_*.png -> <work>/check_eye.csv  the same (100 random frames)
     operator: operator_20.png, operator_20_answers.txt (20 of the 100)
  3. python python/e6_film.py merge <out> <work> [<work> ...]
         readings.csv, clip.csv, clock.csv, check_frames.csv in <out>; compares the frames read by eye with
         the table. Writes nothing before check_eye.csv is complete (A29). With more than 1 error it
         writes all_*.png instead, every reading not read by eye yet:
     by eye: all_*.png   -> <work>/all_eye.csv    the same columns; then merge again
  4. python python/e6_film.py publish <out> <work> [<from>-<to>,...]
         <film>_*.jpg: the crops behind the one-per-second readings, 20 per row; without the given seconds
         of the film (hands in the picture)
  5. python python/e6_analyze.py pilot2 <out>     (or idletest, or main)

  python python/e6_film.py test      made-up pictures and answers with known results

Rules for reading by eye, as for pilot 1: two numbers on top of each other (the display changed
during the exposure) = x; a clear number is typed as shown, also when it looks odd.
Needs NumPy, OpenCV, ffmpeg and ffprobe; the readers need the .venv in WSL.
"""
import datetime
import glob
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from e6_analyze import (board_repeat, clock_fit, clock_spread, first_per_step, one_per_step, pulsed, rows, segments2, session_end, video_fit)  # noqa: E402

CROPS = os.path.join(HERE, "..", "results", "e6", "reader", "template_crops.png")     # 40 crops of pilot 1, 8 per row
W, H = 100, 90                             # size of a crop, as in pilot 1
SEED = 20261224
PARTS = 8                                  # processes per reader


def template_crops():
    p = cv2.imread(CROPS)
    return [p[y:y + H, x:x + W] for y in range(0, p.shape[0], H) for x in range(0, p.shape[1], W)]


def info(work, **new):
    f = os.path.join(work, "info.json")
    d = {}
    if os.path.exists(f):
        with open(f) as h:
            d = json.load(h)
    if new:
        d.update(new)
        with open(f, "w", newline="\n") as h:
            json.dump(d, h, indent=1)
    return d


def clocked(work, name, t0):
    s = info(work).get("seconds", {})
    s[name] = round(time.time() - t0, 1)
    info(work, seconds=s)
    print(f"  {name}: {s[name]} s", flush=True)


def decode(film, vf, w, h):
    p = subprocess.Popen(["ffmpeg", "-v", "fatal", "-i", film, "-an", "-vf", vf, "-fps_mode", "passthrough",
                          "-f", "rawvideo", "-pix_fmt", "bgr24", "-"], stdout=subprocess.PIPE)
    while len(b := p.stdout.read(w * h * 3)) == w * h * 3:
        yield np.frombuffer(b, np.uint8).reshape(h, w, 3)
    if p.wait():
        raise SystemExit("ffmpeg failed")


# --------------------------------------------------------------- where is the meter
def warp(pic, M):
    """the meter as a 100 x 90 crop; M: crop -> picture. Enlarged 3 times and averaged down"""
    S = np.array([[1 / 3, 0, -1 / 3], [0, 1 / 3, -1 / 3], [0, 0, 1]])
    big = cv2.warpAffine(pic, (np.vstack([M, [0, 0, 1]]) @ S)[:2], (3 * W, 3 * H), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
    return cv2.resize(big, (W, H), interpolation=cv2.INTER_AREA)


def refine(pic, ref, M):
    gray = lambda x: cv2.GaussianBlur(x.max(2), (0, 0), 1.0)  # noqa: E731
    try:
        c, M = cv2.findTransformECC(gray(ref), cv2.GaussianBlur(pic.max(2), (0, 0), max(1.0, np.hypot(*M[:, 0]))),
                                    M.astype(np.float32), cv2.MOTION_AFFINE, (3, 200, 1e-6), None, 1)
    except cv2.error:
        return 0.0, M
    return c, M.astype(float)


def find_meter(pics, ref):
    """-> M of the middle picture, correlation there, largest movement of a corner over the film (pixels)"""
    pic = pics[len(pics) // 2]
    g, r = cv2.resize(pic, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA).max(2), ref[4:82, 10:92].max(2)
    best = (-1,)
    for s in np.geomspace(0.6, 3.5, 32):
        for a in range(-8, 9, 2):
            c, n = np.cos(np.radians(a)) * s / 2, np.sin(np.radians(a)) * s / 2
            h, w = r.shape
            q = np.array([[c, -n, 0], [n, c, 0]])
            box = np.abs(q[:, :2]) @ [w, h]
            q[:, 2] = box / 2 - q[:, :2] @ [w / 2, h / 2]
            t = cv2.warpAffine(r, q, tuple(int(np.ceil(x)) for x in box), borderMode=cv2.BORDER_REPLICATE, flags=cv2.INTER_AREA)
            if min(t.shape) < 12 or t.shape[0] > g.shape[0] or t.shape[1] > g.shape[1]:
                continue
            m = cv2.matchTemplate(g, t, cv2.TM_CCOEFF_NORMED)
            _, v, _, (x, y) = cv2.minMaxLoc(m)
            if v > best[0]:
                M = q.copy()
                M[:, 2] += [x, y]
                M *= 2                                              # half size -> picture
                M[:, 2] -= M[:, :2] @ [10, 4]                       # cut-out -> whole crop
                best = (v, M)
    v, M = best
    cc, M = refine(pic, ref, M)
    corner = np.array([[0, W, 0, W], [0, 0, H, H], [1, 1, 1, 1]])
    move = []
    for p in pics:
        c, m = refine(p, ref, M)
        move.append(float(np.abs(m @ corner - M @ corner).max()) if c > 0.8 else float("inf"))         # inf: no meter there (seen: 0.87 and more with, 0.73 and less without)
    return M, float(cc), move


def shown(text):
    """ffprobe's "pts_time,flags" lines -> time stamps in order, without the packets that the file marks as "D" (discard):
    a film whose end was cut off keeps some that no player shows and ffmpeg does not decode"""
    t = [x.strip().split(",") for x in text.split()]
    return np.sort([float(x[0]) for x in t if "D" not in x[1]])


def clock_frames(work, film, pts, size, to):
    """pictures of the filmed clock from the start of the film to <to> (s), at least 15, at most 60 s apart"""
    w, hh = size
    every = min(60.0, (to - pts[0]) / 15)                      # A8: 10 equal parts, each with a clock reading
    clk = np.unique(np.searchsorted(pts, np.arange(pts[0] + every / 2, to, every)))
    pics = list(decode(film, "select='" + "+".join(f"eq(n\\,{i})" for i in clk) + "'", w, hh))
    assert len(pics) == len(clk)
    os.makedirs(os.path.join(work, "clock"), exist_ok=True)
    small = []
    for k, p in enumerate(pics):
        top = p[:int(hh * 0.45)]
        cv2.imwrite(os.path.join(work, "clock", f"{k:03d}.png"), top)
        q = cv2.resize(top, (480, 480 * top.shape[0] // w), interpolation=cv2.INTER_AREA)
        cv2.putText(q, str(k), (4, 20), 0, .7, (0, 255, 255), 2)
        small.append(q)
    small += [np.zeros_like(small[0])] * (-len(small) % 4)
    cv2.imwrite(os.path.join(work, "clock.png"), np.vstack([np.hstack(small[k:k + 4]) for k in range(0, len(small), 4)]))
    with open(os.path.join(work, "clock_frames.csv"), "w", newline="\n") as f:
        f.write("n,pts_s\n" + "".join(f"{k},{pts[i]:.6f}\n" for k, i in enumerate(clk)))
    return pics


def clock(work, to):
    """new clock frames, only up to second <to> of the film; what was typed for the old ones is kept as *_first.csv"""
    I, pts = info(work), np.load(os.path.join(work, "pts.npy"))
    if not pts[0] < float(to) <= pts[-1]:
        raise SystemExit(f"the film goes from {pts[0]:.0f} to {pts[-1]:.0f} s")
    for f in ("clock_eye", "clock_again", "clock_frames", "clock_ocr"):
        if os.path.exists(os.path.join(work, f + ".csv")):
            os.replace(os.path.join(work, f + ".csv"), os.path.join(work, f + "_first.csv"))
    for f in glob.glob(os.path.join(work, "clock", "*.png")):
        os.remove(f)
    n = len(clock_frames(work, I["film"], pts, I["size"], float(to)))
    wsl("python/e6_reader_b.py", work, "clock")
    print(f"{n} clock frames up to {float(to):.1f} s: read clock.png by eye again -> clock_eye.csv")


def start(film, work):
    os.makedirs(work, exist_ok=True)
    if os.path.exists(os.path.join(work, "info.json")):
        raise SystemExit("this work folder is already in use")
    t0 = time.time()
    h = hashlib.sha256()
    with open(film, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    t = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "packet=pts_time,flags",
                        "-of", "csv=p=0", film], capture_output=True, text=True, check=True).stdout
    pts = shown(t)
    assert (np.diff(pts) > 0).all()
    np.save(os.path.join(work, "pts.npy"), pts)
    size = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height:stream_side_data=rotation",
                           "-of", "json", film], capture_output=True, text=True, check=True).stdout
    st = json.loads(size)["streams"][0]
    w, hh = st["width"], st["height"]
    if any(abs(x.get("rotation", 0)) == 90 for x in st.get("side_data_list", [])):
        w, hh = hh, w
    info(work, film=os.path.abspath(film), name=os.path.basename(film), sha256=h.hexdigest(), frames=len(pts), size=[w, hh])
    clocked(work, "hash and time stamps", t0)
    t0 = time.time()
    pics = clock_frames(work, film, pts, (w, hh), pts[-1])
    clocked(work, "clock frames", t0)
    t0 = time.time()
    ref = template_crops()[2]                                   # 12.15 / 0.148 / 1.806
    M, cc, move = find_meter(pics, ref)
    zoom = float(np.sqrt(abs(np.linalg.det(M[:, :2]))))
    info(work, meter=M.tolist(), correlation=round(cc, 3), zoom=round(zoom, 3), moved_px=[round(x, 1) for x in move])
    pick = np.linspace(0, len(pics) - 1, 6).astype(int)
    up = lambda x: cv2.resize(x, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)  # noqa: E731
    cv2.imwrite(os.path.join(work, "meter_check.png"), np.vstack([
        np.hstack([up(ref)] + [up(warp(pics[k], M)) for k in pick[:3]]), np.hstack([up(ref)] + [up(warp(pics[k], M)) for k in pick[3:]])]))
    clocked(work, "position of the meter", t0)
    t0 = time.time()
    wsl("python/e6_reader_b.py", work, "clock")
    clocked(work, "clock by program", t0)
    print(f"{len(pts)} frames, {len(pics)} clock frames; meter found with correlation {cc:.3f}, {zoom:.2f} times as large as in "
          f"pilot 1, moved by at most {max(move):.1f} pixels" + ("  <- LOOK AT meter_check.png" if cc < 0.9 or max(move) / zoom > 1.5 else ""))


def moved(work, a, b):
    """a second position of the meter, for the frames from a to b (seconds of the film)"""
    I, a, b = info(work), float(a), float(b)
    pics = [next(decode(I["film"], f"select='gte(t\\,{t})'", *I["size"])) for t in np.linspace(a, b, 7)[1:-1]]
    ref = template_crops()[2]
    M, cc, move = find_meter(pics, ref)
    up = lambda x: cv2.resize(x, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)  # noqa: E731
    cv2.imwrite(os.path.join(work, "meter_check_moved.png"), np.hstack([up(ref)] + [up(warp(p, M)) for p in pics]))
    info(work, moved=dict(a=a, b=b, meter=M.tolist(), correlation=round(cc, 3), moved_px=[round(x, 1) for x in move]))
    print(f"meter from {a} to {b} s found with correlation {cc:.3f}, moved by at most {max(move):.1f} pixels: LOOK AT meter_check_moved.png")


# --------------------------------------------------------------- crops and readers
def wsl_path(p):
    p = os.path.abspath(p).replace("\\", "/")
    return re.sub(r"^([A-Za-z]):", lambda m: "/mnt/" + m[1].lower(), p)


def wsl(script, work, *arg, wait=True):
    # few threads per process: eight of them run at once
    cmd = ["env", "OPENBLAS_NUM_THREADS=2", "OMP_NUM_THREADS=2", ".venv/bin/python", script, wsl_path(work), *arg]
    if os.name == "nt":
        cmd = ["wsl", "-e", *cmd]
    p = subprocess.Popen(cmd, cwd=os.path.join(HERE, ".."))
    if wait and p.wait():
        raise SystemExit(f"{script} failed")
    return p


def clock_table(work, board):
    """clock_eye.csv (typed) -> rows of clock.csv. The day and the time zone follow from the PC's display log."""
    name = info(work)["name"]
    disp = [float(r["pc_unix_s"]) for r in rows(os.path.join(board, "display.csv"))]
    mid = (min(disp) + max(disp)) / 2
    at = {r["n"]: r["pts_s"] for r in rows(os.path.join(work, "clock_frames.csv"))}
    ocr = {r["n"]: r["clock"] for r in rows(os.path.join(work, "clock_ocr.csv"))}
    eye = rows(os.path.join(work, "clock_eye.csv"))
    tenths = lambda x: sum(int(y) * z for y, z in zip(re.split("[:.]", x), (36000, 600, 10, 1)))  # noqa: E731
    f = os.path.join(work, "clock_again.csv")                   # n, clock: looked at a second time, in clock/<n>.png
    again = {(r["n"], r["clock"]) for r in rows(f)} if os.path.exists(f) else set()
    bad = [(r["n"], r["clock"], ocr[r["n"]]) for r in eye if ocr.get(r["n"]) and r["clock"] != "x" and (r["n"], r["clock"]) not in again and
           abs(tenths(ocr[r["n"]]) - tenths(r["clock"])) > 1]          # 0.1 s: the clock changed during the exposure
    print(f"clock: {len(eye)} read by eye, {sum(bool(ocr.get(r['n'])) for r in eye)} also by program, {len(again)} misread by the program")
    if bad:
        raise SystemExit(f"clock_eye.csv: eye and program differ by more than 0.1 s, look again at clock/<n>.png; if the eye was right, repeat its line in clock_again.csv: {bad}")
    out = []
    zone = datetime.datetime.fromtimestamp(mid).astimezone().tzinfo
    for r in eye:
        if r["clock"] == "x":
            continue
        hms, tenth = r["clock"].split(".")
        day = datetime.datetime.fromtimestamp(mid, zone).date()
        c = [datetime.datetime.combine(day + datetime.timedelta(days=k), datetime.time.fromisoformat(hms), zone).timestamp()
             for k in (-1, 0, 1)]                              # a film may run past midnight
        u = min(c, key=lambda x: abs(x - mid)) + int(tenth) / 10
        out.append(dict(video=name, pts_s=at[r["n"]], pc_unix_s=f"{u:.1f}", shown=r["clock"]))
    return out


def before_end(clock, display):
    """A34, main session: the clock readings before END, and END in PC time (inf: not in the log). After END the display
    can stand still. A clock that shows 0.1 s steps: a reading in the step in which END came is left out too"""
    end = session_end(display)
    if end == float("inf"):
        print("NO END IN display.csv: the film is read to its end. Session broken off, or a display log missing?")
    keep = [r for r in clock if float(r["pc_unix_s"]) + 0.1 <= end]
    gone = [r for r in clock if r not in keep]
    if gone:
        print("clock readings after END, not used (A34): " + ", ".join(r["shown"] for r in gone))
    if not keep:
        raise SystemExit("no clock reading before END (A34)")
    if gone and min(float(r["pts_s"]) for r in gone) < max(float(r["pts_s"]) for r in keep):
        raise SystemExit("clock_eye.csv: a reading after END comes before another one in the film: a misread clock?")
    return keep, end


def choose(pts, clock, board):
    """which frames are read: one per second, for the rules, in the clip; and the clock readings that are used"""
    has = lambda f: os.path.exists(os.path.join(board, f))  # noqa: E731
    disp = rows(os.path.join(board, "display.csv"))
    main, end = has("slots.csv"), float("inf")
    if main:
        clock, end = before_end(clock, disp)
    fit, worst = video_fit(clock)
    pc = fit[clock[0]["video"]](pts)
    t = clock_fit(disp)[0](pc)
    grid = first_per_step(pts)
    grid = np.asarray(grid)[pc[grid] < end]                    # A34: the part that is read ends at END
    if main:
        try:
            clock_spread(clock, [dict(video=clock[0]["video"], pts_s=pts[k]) for k in grid[[0, -1]]])
        except SystemExit as e:
            raise SystemExit(f"{e}\ntoo few clock readings before END: python python/e6_film.py clock <work> {pts[grid[-1]]:.1f}")
    print(f"clock readings on a straight line within {1e3 * worst:.0f} ms")
    sec, _ = one_per_step([dict(video="v", pts_s=x) for x in pts[grid]])
    is_sec, need, clip = np.zeros(len(pts), bool), np.zeros(len(pts), bool), np.zeros(len(pts), bool)
    is_sec[grid[sec]] = True
    if has("segments.csv"):                                    # A21
        need |= is_sec
        s = [(r["kind"], float(r["t0_mono_s"]), float(r["t1_mono_s"])) for r in rows(os.path.join(board, "segments.csv"))]
        for k, a, b in s:
            if pulsed(k):
                need[grid[(t[grid] >= a) & (t[grid] < b)]] = True
        assert s[0][0] == "idle"
        clip = (t >= s[0][1] + 20) & (t < s[0][1] + 80)        # "the clip": every frame of 60 s in the first idle
    elif has("idle_test.csv"):
        need |= is_sec
    elif main:                                                 # A23
        need[grid] = True
    else:
        raise SystemExit("no segments.csv, idle_test.csv or slots.csv in " + board)
    want = np.zeros(len(pts), bool)
    want[grid] = True
    want |= clip
    return clock, is_sec, need, clip, want


def read(work, board):
    I = info(work)
    if os.path.exists(os.path.join(board, "segments.csv")) and (why := board_repeat(segments2(board)[0])[1]):
        raise SystemExit("the pilot has to be repeated, this film is kept and not read (A29): " + "; ".join(why))
    pts = np.load(os.path.join(work, "pts.npy"))
    clock, is_sec, need, clip, want = choose(pts, clock_table(work, board), board)
    with open(os.path.join(work, "clock.csv"), "w", newline="\n") as f:
        f.write("video,pts_s,pc_unix_s,shown\n" + "".join(",".join(r.values()) + "\n" for r in clock))
    # one pass over the film, only the part of the picture around the meter
    t0 = time.time()
    mv = I.get("moved")
    Ms = [np.array(I["meter"])] + ([np.array(mv["meter"])] if mv else [])
    which = ((pts >= mv["a"]) & (pts < mv["b"])).astype(int) if mv else np.zeros(len(pts), int)
    c = np.hstack([M @ np.array([[0, W, 0, W], [0, 0, H, H], [1, 1, 1, 1]]) for M in Ms])
    x0, y0 = (np.maximum(0, np.floor(c.min(1)) - 6).astype(int) // 2 * 2).tolist()
    w, h = (min(I["size"][k], int(np.ceil(c[k].max())) + 6) - (x0, y0)[k] for k in (0, 1))
    w, h = w // 2 * 2, h // 2 * 2
    for M in Ms:
        M[:, 2] -= [x0, y0]
    got, n = [], 0
    for p in decode(I["film"], f"crop={w}:{h}:{x0}:{y0}", w, h):
        if n < len(want) and want[n]:
            got.append(warp(p, Ms[which[n]]))
        n += 1
    assert n == len(pts), "frames and time stamps differ in number"
    np.savez(os.path.join(work, "frames.npz"), frame=np.flatnonzero(want), pts=pts[want], bgr=np.stack(got),
             sec=is_sec[want], need=need[want], clip=clip[want], film=np.array(I["name"]))
    clocked(work, "crops", t0)
    print(f"{want.sum()} crops: {need.sum()} readings for the rules, {clip.sum()} in the clip")
    for r in "ab":
        t0 = time.time()
        ps = [wsl(f"python/e6_reader_{r}.py", work, f"{k}/{PARTS}", wait=False) for k in range(PARTS)]
        if any([p.wait() for p in ps]):
            raise SystemExit(f"reader {r} failed")
        part = [open(os.path.join(work, f"reader_{r}.{k}.csv")).read().splitlines() for k in range(PARTS)]
        with open(os.path.join(work, f"reader_{r}.csv"), "w", newline="\n") as f:
            f.write("\n".join(part[0][:1] + [x for q in part for x in q[1:]]) + "\n")
        for k in range(PARTS):
            os.remove(os.path.join(work, f"reader_{r}.{k}.csv"))
        clocked(work, f"reader {r}", t0)
    pictures(work)


def load(work):
    d = np.load(os.path.join(work, "frames.npz"))
    a, b = rows(os.path.join(work, "reader_a.csv")), rows(os.path.join(work, "reader_b.csv"))
    f = d["frame"].tolist()
    assert [int(r["frame"]) for r in a] == f == [int(r["frame"]) for r in b]
    return d, a, b


def differ(d, a, b):
    """positions, in a fixed random order, that a person has to read"""
    use = d["need"] | d["clip"]
    k = [i for i in range(len(a)) if use[i] and any(not a[i][q] or a[i][q] != b[i][q] for q in "VAW")]
    return np.random.default_rng(SEED).permutation(np.array(k, int))


def check_idx(d):
    """100 random frames of the readings; the operator reads the first 20 of them"""
    k = np.flatnonzero(d["need"])
    return np.random.default_rng(SEED + 1).choice(k, min(100, len(k)), replace=False)


def sheet(bgr, first, fx=4):
    """numbered crops, 5 x 4, nothing else in the picture"""
    T = []
    for n, b in enumerate(bgr):
        c = cv2.resize(b[5:80, 12:88], None, fx=fx, fy=fx, interpolation=cv2.INTER_CUBIC)
        c = cv2.copyMakeBorder(c, 26, 6, 3, 3, cv2.BORDER_CONSTANT)
        cv2.putText(c, str(n + first), (4, 20), 0, .7, (255, 255, 255), 2)
        T.append(c)
    T += [np.zeros_like(T[0])] * (-len(T) % 20)
    return np.vstack([np.hstack(T[r:r + 5]) for r in range(0, 20, 5)])


SHEET = """E6, 20 check frames, read by the operator

Open operator_20.png. It shows 20 pictures of the meter, numbered 1 to 20, in random order.
For each one type the three numbers exactly as you see them:
  V = the yellow number, A = the green one, W = the blue one. Example:  0:  V=12.34  A=0.123  W=1.234
If a number is two numbers on top of each other, or you cannot read it, type x.
Type what you see, also if it looks odd. Do not look at any other file or picture first.
Then save this file, or paste the 20 lines back.

"""


def pictures(work):
    d, a, b = load(work)
    for f in glob.glob(os.path.join(work, "eye_*.png")) + glob.glob(os.path.join(work, "check_*.png")):
        os.remove(f)
    k, c = differ(d, a, b), check_idx(d)
    for name, i in (("eye", k), ("check", c)):
        for q in range(0, len(i), 20):
            cv2.imwrite(os.path.join(work, f"{name}_{q // 20:02d}.png"), sheet(d["bgr"][i[q:q + 20]], q))
    cv2.imwrite(os.path.join(work, "operator_20.png"), sheet(d["bgr"][c[:20]], 1))
    f = os.path.join(work, "operator_20_answers.txt")
    if not os.path.exists(f):
        with open(f, "w", newline="\r\n") as h:
            h.write(SHEET + "".join(f"{n:2d}:  V=       A=       W=\n" for n in range(1, 21)))
    print(f"{len(k)} frames to read by eye (eye_*.png), {len(c)} check frames (check_*.png), 20 for the operator")


# --------------------------------------------------------------- tables
def operator(work):
    """the operator's 20 -> {n: {V, A, W}}; empty if not filled in"""
    f, out = os.path.join(work, "operator_20_answers.txt"), {}
    if os.path.exists(f):
        with open(f, encoding="utf-8-sig") as h:
            for ln in h:
                m = re.match(r"\s*(\d+):\s*V=\s*(\S*?)\s*A=\s*(\S*?)\s*W=\s*(\S*)\s*$", ln)
                if m and 1 <= int(m[1]) <= 20 and any(m.groups()[1:]):
                    out[int(m[1])] = {q: (x.replace(",", ".").lower() or "x") for q, x in zip("VAW", m.groups()[1:])}
    return out


def compare(name, seen):
    """seen: [(label, {V, A, W}, row of the table)]. "x" is not compared"""
    bad = [(n, q, e[q], x) for n, e, r in seen for q, x in (("V", r[2]), ("A", r[3]), ("W", r[6] or (r[4] if r[4] == r[5] else "")))
           if e[q] != "x" and x not in ("", "x") and float(e[q]) != float(x)]
    print(f"{name}: {len(seen)} frames, W readable in {sum(e['W'] != 'x' for _, e, _ in seen)}, {len(bad)} errors {bad}")
    return bad


def typed(work, name, n):
    """n frames typed by eye, lines "n,V,A,W" in order, every cell a number or x"""
    f = os.path.join(work, name)
    if not os.path.exists(f):
        raise SystemExit(f"{f} is missing: {n} frames must be read by eye first; nothing written")
    got = rows(f)
    if [r["n"] for r in got] != [str(i) for i in range(n)]:
        raise SystemExit(f"{f}: expected the numbers 0 to {n - 1} in order; nothing written")
    for r in got:
        if not all(re.fullmatch(r"x|\d+\.\d+", r.get(q) or "") for q in "VAW"):
            raise SystemExit(f"{f}: line {r['n']}: a number or x is missing; nothing written")
    return got


def merge(out, *works):
    """tables of one or more films (the main session has one film per round)"""
    os.makedirs(out, exist_ok=True)
    R, C, K, Q = [], [], [], []
    names = [info(w)["name"] for w in works]
    assert len(set(names)) == len(names), "two films with the same name"
    for work in works:
        d, a, b = load(work)
        name = info(work)["name"]
        k = differ(d, a, b)
        eye = {}
        if len(k):
            eye = {int(i): r for i, r in zip(k, rows(os.path.join(work, "eye.csv")), strict=True)}
            assert [int(r["n"]) for r in eye.values()] == list(range(len(k))), "eye.csv: numbers not in order"
        tab, n = {}, dict(eye=len(k), W_not_readable=0, a_wrong=0, b_wrong=0)
        for i in range(len(a)):
            v, weye = {q: a[i][q] for q in "VA"}, ""
            if i in eye:
                e = eye[i]
                for q in "VA":                                 # the readers where they agree, else the eye
                    if not a[i][q] or a[i][q] != b[i][q]:
                        v[q] = "" if e[q] == "x" else e[q]
                if not a[i]["W"] or a[i]["W"] != b[i]["W"]:
                    weye = e["W"]
                    n["W_not_readable"] += weye == "x"
                    n["a_wrong"] += weye != "x" and a[i]["W"] not in ("", weye)
                    n["b_wrong"] += weye != "x" and b[i]["W"] not in ("", weye)
            tab[i] = [name, f"{d['pts'][i]:.6f}", v["V"], v["A"], a[i]["W"], b[i]["W"], weye]
        # A29: the 100 check frames first; more than 1 error = every reading by eye
        c = check_idx(d)
        bad = compare("  100 random frames", [(r["n"], r, tab[int(i)]) for i, r in zip(c, typed(work, "check_eye.csv", len(c)), strict=True)])
        op = operator(work)
        if op:
            compare("  operator's frames", [(n_, e, tab[int(c[n_ - 1])]) for n_, e in op.items()])
        else:
            print("  the operator's 20 frames are not filled in yet")
        if len(bad) > 1:
            rest = np.random.default_rng(SEED + 2).permutation(np.setdiff1d(np.flatnonzero(d["need"]), k))
            if not os.path.exists(os.path.join(work, "all_eye.csv")):
                for q in range(0, len(rest), 20):
                    cv2.imwrite(os.path.join(work, f"all_{q // 20:03d}.png"), sheet(d["bgr"][rest[q:q + 20]], q))
                raise SystemExit(f"MORE THAN 1 ERROR in the check frames: all windows must be read by eye first (A29). {len(rest)} frames in "
                                 "all_*.png -> all_eye.csv (n,V,A,W), then merge again; nothing written")
            for i, e in [*zip(rest, typed(work, "all_eye.csv", len(rest)), strict=True), *eye.items()]:
                tab[int(i)][2:4] = ["" if e[q] == "x" else e[q] for q in "VA"]
                tab[int(i)][6] = e["W"]
        Q.append([name, str(len(c)), str(len(bad)), str(int(len(bad) > 1))])
        # every 0.2 s in the pulsed loads (or everywhere: main session), one per second elsewhere
        for lst, m in ((R, d["need"]), (C, d["clip"])):
            i = np.flatnonzero(m)
            lst += [tab[j] for j in i]
            if len(i):
                print(f"{name}: {len(i)} frames; W: readers agree {sum(a[j]['W'] == b[j]['W'] != '' for j in i)}, no value "
                      f"from A {sum(not a[j]['W'] for j in i)}, from B {sum(not b[j]['W'] for j in i)}")
        print("  read by eye:", n)
        K += rows(os.path.join(work, "clock.csv"))
    for f, head, lst in (("readings", "video,pts_s,V,A,Wa,Wb,Weye", R), ("clip", "video,pts_s,V,A,Wa,Wb,Weye", C),
                         ("clock", "video,pts_s,pc_unix_s,shown", [r.values() for r in K]),
                         ("check_frames", "video,frames,errors,all_by_eye", Q)):
        if lst:
            with open(os.path.join(out, f + ".csv"), "w", newline="\n") as h:
                h.write(head + "\n" + "".join(",".join(r) + "\n" for r in lst))


def publish(out, work, leave_out=""):
    d = np.load(os.path.join(work, "frames.npz"))
    k = d["sec"].copy()
    for x in filter(None, leave_out.split(",")):
        a, b = map(float, x.split("-"))
        k &= (d["pts"] < a) | (d["pts"] >= b)
    b = d["bgr"][k]
    stem = os.path.splitext(info(work)["name"])[0]
    for q in range(0, len(b), 240):
        s = list(b[q:q + 240])
        s += [np.zeros_like(b[0])] * (240 - len(s))
        cv2.imwrite(os.path.join(out, f"{stem}_{q:04d}.jpg"),
                    np.vstack([np.hstack(s[r:r + 20]) for r in range(0, 240, 20)]), [cv2.IMWRITE_JPEG_QUALITY, 92])


def test():
    res = []

    def ok(name, x, d=""):
        res.append(bool(x))
        print(f"  {'PASS' if x else 'FAIL'}  {name}  {d}")
    T = template_crops()
    ok("40 template crops", len(T) == 40)
    ok("a packet marked as discarded is left out", shown("0.0,K__\n0.2,___\n0.3,_D_\n0.1,___\n").tolist() == [0.0, 0.1, 0.2])
    rng = np.random.default_rng(1)
    for s_, a in ((0.8, -3), (1.0, 0), (1.3, 5), (2.2, 2), (3.0, -6)):
        c, n = np.cos(np.radians(a)) * s_, np.sin(np.radians(a)) * s_
        M = np.array([[c, -n, 900.0], [n, c, 500.0]])
        bg = cv2.GaussianBlur(rng.integers(0, 255, (1080, 1920, 3), np.uint8), (0, 0), 9)
        pics = [cv2.warpAffine(T[k], M + [[0, 0, k / 4], [0, 0, 0]], (1920, 1080), dst=bg.copy(), borderMode=cv2.BORDER_TRANSPARENT) for k in range(5)]
        F, cc, move = find_meter(pics, T[2])
        q = np.array([[0, W, 0, W], [0, 0, H, H], [1, 1, 1, 1]])
        e = float(np.abs(F @ q - (M + [[0, 0, 0.5], [0, 0, 0]]) @ q).max()) / s_
        gone = find_meter(pics[:4] + [bg], T[2])[2]
        ok("  a picture without the meter is reported as lost", gone[4] == float("inf") and max(gone[:4]) < 1.5 * s_)
        ok(f"meter found, {s_} times as large, turned by {a} degrees", e < 1.0 and max(move) < 1.5 * s_, f"off by {e:.2f} pixels of the crop, correlation {cc:.3f}")
    with tempfile.TemporaryDirectory() as d:
        f = os.path.join(d, "operator_20_answers.txt")
        blank = SHEET + "".join(f"{n:2d}:  V=       A=       W=\n" for n in range(1, 21))
        with open(f, "w") as h:
            h.write(blank)
        ok("an empty answer sheet counts as not filled in", operator(d) == {})
        with open(f, "w") as h:
            h.write(blank.replace(" 3:  V=       A=       W=", " 3:  V=12.15  A=0,155  W= X").replace("20:  V=       A=       W=", "20: V=12.15 A=0.148 W=1.806"))
        ok("answers are read, also with a comma or an x", operator(d) == {3: dict(V="12.15", A="0.155", W="x"), 20: dict(V="12.15", A="0.148", W="1.806")}, str(operator(d)))
        t0 = datetime.datetime(2026, 12, 24, 23, 59, 30).astimezone().timestamp()
        w = lambda f_, x: open(os.path.join(d, f_), "w").write(x)  # noqa: E731
        w("info.json", '{"name": "v.MOV"}')
        w("display.csv", "pc_unix_s,board_mono_s\n" + "".join(f"{t0 + x},{x}\n" for x in (0, 60)))
        w("clock_frames.csv", "n,pts_s\n0,1.0\n1,61.0\n")
        w("clock_ocr.csv", "n,clock\n0,23:59:31.0\n1,00:00:31.1\n")
        w("clock_eye.csv", "n,clock\n0,23:59:31.0\n1,00:00:31.0\n")
        r = clock_table(d, d)
        ok("clock past midnight, 0.1 s between eye and program allowed", [float(x["pc_unix_s"]) - t0 for x in r] == [1.0, 61.0])
        w("clock_eye.csv", "n,clock\n0,23:59:31.0\n1,00:00:37.0\n")
        try:
            clock_table(d, d)
            ok("a mistyped clock is refused", False)
        except SystemExit as e:
            ok("a mistyped clock is refused", "look again" in str(e))
        w("clock_ocr.csv", "n,clock\n0,23:59:31.0\n1,00:00:37.0\n")
        w("clock_eye.csv", "n,clock\n0,23:59:31.0\n1,00:00:31.0\n")
        w("clock_again.csv", "n,clock\n1,00:00:31.0\n")
        ok("  accepted if the same value was read a second time", len(clock_table(d, d)) == 2)
    # A34, main session, with the clock readings and the display log of pilot 2 (two readings after END, the last from a clock that stood still)
    p2 = os.path.join(HERE, "..", "results", "e6", "pilot2")
    ck, disp = rows(os.path.join(p2, "clock.csv")), rows(os.path.join(p2, "display.csv"))
    pts, end = np.arange(0, 1402.4, 1 / 30), session_end(disp)
    with tempfile.TemporaryDirectory() as d:
        def chosen(clk=ck, ds=disp, p=pts):
            with open(os.path.join(d, "display.csv"), "w", newline="") as h:
                h.write("pc_unix_s,board_mono_s,kind\n" + "".join(f"{x['pc_unix_s']},{x['board_mono_s']},{x['kind']}\n" for x in ds))
            try:
                return choose(p, clk, d)
            except SystemExit as e:
                return str(e)
        open(os.path.join(d, "slots.csv"), "w").close()
        c, sec, need, clip, want = chosen()
        ok("main session: the two clock readings after END are not used (A34)", c == ck[:21] and video_fit(ck)[1] > 0.4 and video_fit(c)[1] < 0.1)
        last = float(video_fit(c)[0]["IMG_0299.MOV"](pts[want][-1]))
        ok("  no frame after END is read, the last one is less than 0.2 s before it", 0 < end - last < 0.2 and need.sum() == want.sum() and not clip.any(), f"{end - last:.3f} s")
        x = chosen(clk=ck[:21] + [dict(ck[21], pc_unix_s=str(end - 0.05))])
        ok("  a reading in the 0.1 s in which END came is not used", x[0] == ck[:21])
        ok("  a reading after END in the middle of the film is refused", "misread clock?" in chosen(clk=ck[:5] + [dict(ck[5], pc_unix_s=str(end + 9))] + ck[6:]))
        early = [dict(x_, kind="END") if x_["slot"] == "T-1" else x_ for x_ in disp]
        x, y = chosen(ds=early), float(video_fit(ck)[0]["IMG_0299.MOV"](0.0))
        m = re.search(r"e6_film.py clock <work> ([\d.]+)$", str(x))
        ok("  a film that runs on for long after END: more clock readings are asked for, up to END", m and abs(y + float(m[1]) - session_end(early)) < 0.7, m and m[0])
        x = chosen(ds=disp[:-1])
        ok("  no END in the log: the whole film is read", x[0] == ck and pts[x[4]][-1] > 1402)
        os.remove(os.path.join(d, "slots.csv"))
        with open(os.path.join(d, "segments.csv"), "w") as h, open(os.path.join(p2, "segments.csv")) as g:
            h.write(g.read())
        x = chosen()
        ok("  pilot 2 itself: all 23 readings and the whole film, as committed", x[0] == ck and pts[x[4]][-1] > 1402 and x[3].any())
    r = ["v", "1", "12.15", "0.148", "1.806", "1.806", ""]
    ok("a wrong frame is counted, x is not", len(compare("test", [(1, dict(V="12.15", A="0.148", W="1.801"), r), (2, dict(V="x", A="x", W="x"), r)])) == 1)
    with tempfile.TemporaryDirectory() as d:
        n = 300
        w = lambda f_, x: open(os.path.join(d, f_), "w").write(x)  # noqa: E731
        w("info.json", '{"name": "v.MOV"}')
        w("clock.csv", "video,pts_s,pc_unix_s,shown\nv.MOV,1.0,5.0,00:00:05.0\n")
        for q in "ab":
            w(f"reader_{q}.csv", "frame,V,A,W\n" + "".join(f"{i},12.15,0.148,1.806\n" for i in range(n)))
        np.savez(os.path.join(d, "frames.npz"), frame=np.arange(n), pts=np.arange(n) * 0.2, bgr=np.zeros((n, H, W, 3), np.uint8),
                 sec=np.arange(n) % 5 == 0, need=np.ones(n, bool), clip=np.zeros(n, bool), film=np.array("v.MOV"))
        out = os.path.join(d, "out")
        has = lambda f_: os.path.exists(os.path.join(out, f_))  # noqa: E731

        def tried():
            try:
                merge(out, d)
            except SystemExit as e:
                return str(e)
            return ""
        ok("no check_eye.csv: nothing written (A29)", "check_eye.csv is missing" in tried() and not has("readings.csv"))
        good = ["12.15,0.148,1.806"] * 100
        eye = lambda f_, x: w(f_, "n,V,A,W\n" + "".join(f"{i},{y}\n" for i, y in enumerate(x)))  # noqa: E731
        eye("check_eye.csv", good[:99])
        a = tried()
        eye("check_eye.csv", good[:99] + ["12.15,0.148,"])
        ok("99 lines, or an empty cell: nothing written", "0 to 99" in a and "line 99" in tried() and not has("readings.csv"))
        eye("check_eye.csv", ["12.15,0.148,1.801"] * 2 + good[2:])
        ok("2 errors: all windows by eye first, nothing written", "MORE THAN 1 ERROR" in tried() and not has("readings.csv") and
           len(glob.glob(os.path.join(d, "all_*.png"))) == 15)
        eye("all_eye.csv", ["12.15,0.148,1.801", "x,x,x"] + ["12.15,0.148,1.806"] * 298)
        a, t = tried(), rows(os.path.join(out, "readings.csv"))
        ok("  then the eye decides every reading", not a and sorted(r["Weye"] for r in t)[:: 299] == ["1.801", "x"] and all(r["Weye"] for r in t) and
           rows(os.path.join(out, "check_frames.csv")) == [dict(video="v.MOV", frames="100", errors="2", all_by_eye="1")])
        eye("check_eye.csv", ["12.15,0.148,1.801"] + good[1:])
        ok("1 error: tables from the two programs", not tried() and not any(r["Weye"] for r in rows(os.path.join(out, "readings.csv"))) and
           rows(os.path.join(out, "check_frames.csv"))[0]["errors"] == "1")
    print(f"TEST: {'PASS' if all(res) else 'FAIL'} ({sum(res)} of {len(res)})")
    sys.exit(not all(res))


if __name__ == "__main__":
    cmd, *arg = sys.argv[1:] or [""]
    n = dict(start=2, clock=2, moved=3, read=2, pictures=1, publish=2, test=0).get(cmd)
    if n == len(arg) or (cmd == "merge" and len(arg) >= 2) or (cmd == "publish" and len(arg) == 3):
        globals()[cmd](*arg)
    else:
        raise SystemExit(__doc__)
