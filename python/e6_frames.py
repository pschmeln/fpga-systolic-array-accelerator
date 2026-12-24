"""E6: from the film of the meter to the tables that python/e6_analyze.py reads.
It reads no digits itself. The two readers are e6_reader_a.py and e6_reader_b.py; they share
no code with each other and see only the crops written here.

  python python/e6_frames.py crop <video> <sha256> <work>
        frames.npz (crops of the meter, colour, 100 x 90 pixels) and clock.png
        frames: the first one at or after each whole second (A13), every frame of the clip,
        and the frames the digit templates are cut from
  ... then in the project venv: e6_reader_a.py <work>, e6_reader_b.py <work>
  python python/e6_frames.py eye <work>
        lists where the readers differ on V, A or W, or one of them gives no value, and draws
        those crops in random order, numbered, without slot name, clock or reader values
  python python/e6_frames.py check <work>
        100 random frames of the 1-per-second readings, drawn the same way
  python python/e6_frames.py merge <work> <outdir>
        readings.csv, clip.csv, clock.csv from the readers and the eye readings;
        compares the 100 frames read by eye with the merged table
  python python/e6_frames.py publish <work> <outdir>
        frames_*.jpg: every crop behind readings.csv, 20 per row, in the order of that file
        (added after the pilot was read; it changes no reading)

Files typed by hand in <work>: eye.csv, check_eye.csv (n,V,A,W; "x" = not readable) and
clock_eye.csv (n,clock as shown). Rules for reading by eye, fixed before any was made:
two numbers on top of each other (the display changed during the exposure) = "x"; a clear
number is typed as shown, also when it looks odd.
The time stamp of a frame is the one stored in the video file (A4).
Needs NumPy, OpenCV (pictures only) and ffmpeg/ffprobe.
"""
import csv
import datetime
import hashlib
import os
import subprocess
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from e6_analyze import first_per_second  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
TEMPL = os.path.join(HERE, "..", "results", "e6", "reader", "template_frames.csv")
METER = (100, 90, 1132, 896)               # w, h, x, y in the 1920 x 1080 picture (pilot)
CLOCK = (1440, 220, 290, 55)
CLIP_S = (80.0, 140.0)                     # inside the first idle (59 to 179 s of the video)
CLOCK_EVERY_S = 60
SEED = 20261224


def rows(p):
    with open(p, newline="") as f:
        return list(csv.DictReader(f))


def crop(video, sha, work):
    h = hashlib.sha256()
    with open(video, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    if h.hexdigest() != sha:
        raise SystemExit("this is not the recorded video (SHA-256 differs)")
    t = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "frame=pts_time",
                        "-of", "csv=p=0", video], capture_output=True, text=True, check=True).stdout
    pts = np.array([float(x.strip().strip(",")) for x in t.split()])
    assert (np.diff(pts) > 0).all()
    sec = set(first_per_second(pts).tolist())
    clip = set(np.flatnonzero((pts >= CLIP_S[0]) & (pts < CLIP_S[1])).tolist())
    templ = {int(r["frame"]) for r in rows(TEMPL)}
    clk = np.searchsorted(pts, np.arange(CLOCK_EVERY_S / 2, pts[-1], CLOCK_EVERY_S)).tolist()
    want = sorted(sec | clip | templ)
    got, pics = [], []
    for (w, hh, x, y), idx, out in ((METER, set(want), got), (CLOCK, set(clk), pics)):
        p = subprocess.Popen(["ffmpeg", "-v", "fatal", "-i", video, "-an", "-vf", f"crop={w}:{hh}:{x}:{y}",
                              "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"],
                             stdout=subprocess.PIPE)
        n = 0
        while len(b := p.stdout.read(w * hh * 3)) == w * hh * 3:
            if n in idx:
                out.append(np.frombuffer(b, np.uint8).reshape(hh, w, 3))
            n += 1
        assert n == len(pts), "frames and time stamps differ in number"
    os.makedirs(work, exist_ok=True)
    np.savez_compressed(os.path.join(work, "frames.npz"), frame=want, pts=pts[want], bgr=np.stack(got),
                        sec=[i in sec for i in want], clip=[i in clip for i in want])
    np.savetxt(os.path.join(work, "clock_frames.csv"), np.c_[np.arange(len(clk)), pts[clk]], fmt=("%d", "%.6f"),
               delimiter=",", header="n,pts_s", comments="")
    small = [cv2.resize(p, None, fx=.33, fy=.33, interpolation=cv2.INTER_AREA) for p in pics]
    for k, p in enumerate(small):
        cv2.putText(p, str(k), (2, 14), 0, .5, (0, 255, 255), 1)
    small += [np.zeros_like(small[0])] * (-len(small) % 3)
    cv2.imwrite(os.path.join(work, "clock.png"), np.vstack([np.hstack(small[k:k + 3]) for k in range(0, len(small), 3)]))
    print(f"{len(pts)} frames, {len(sec)} one per second, {len(clip)} in the clip, {len(clk)} clock frames")


def sheets(work, name, bgr):
    """numbered crops, 5 x 4 per picture"""
    T = []
    for n, b in enumerate(bgr):
        c = cv2.resize(b[5:80, 12:88], None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC)
        cv2.putText(c, str(n), (258, 20), 0, .6, (255, 255, 255), 1)
        T.append(c)
    for q in range(0, len(T), 20):
        s = T[q:q + 20] + [np.zeros_like(T[0])] * (-len(T[q:q + 20]) % 20)
        cv2.imwrite(os.path.join(work, f"{name}_{q // 20}.png"),
                    np.vstack([np.hstack(s[r:r + 5]) for r in range(0, 20, 5)]))


def load(work):
    d = np.load(os.path.join(work, "frames.npz"))
    a, b = rows(os.path.join(work, "reader_a.csv")), rows(os.path.join(work, "reader_b.csv"))
    f = d["frame"].tolist()
    assert [int(r["frame"]) for r in a] == f == [int(r["frame"]) for r in b]
    return d, a, b


def differ(d, a, b):
    """positions, in a fixed random order, that a person has to read"""
    use = d["sec"] | d["clip"]
    k = [i for i in range(len(a)) if use[i] and any(not a[i][q] or a[i][q] != b[i][q] for q in "VAW")]
    return np.random.default_rng(SEED).permutation(np.array(k, int))


def merge(work, out):
    d, a, b = load(work)
    k = differ(d, a, b)
    eye = {}
    for i, r in zip(k, rows(os.path.join(work, "eye.csv")), strict=True):
        eye[int(i)] = r
    n = dict(eye=len(k), x=0, eye_a_wrong=0, eye_b_wrong=0)
    tab = {}
    for i in range(len(a)):
        v = {q: a[i][q] for q in "VAW"}
        weye = ""
        if i in eye:
            e = eye[i]
            # V and A: the readers where they agree, else the eye
            for q in "VA":
                if not a[i][q] or a[i][q] != b[i][q]:
                    v[q] = "" if e[q] == "x" else e[q]
            if not a[i]["W"] or a[i]["W"] != b[i]["W"]:
                weye = e["W"]
                n["x"] += weye == "x"
                n["eye_a_wrong"] += weye != "x" and a[i]["W"] not in ("", weye)
                n["eye_b_wrong"] += weye != "x" and b[i]["W"] not in ("", weye)
        tab[i] = ["IMG_0297.MOV", f"{d['pts'][i]:.6f}", v["V"], v["A"], a[i]["W"], b[i]["W"], weye]
    for name, m in (("readings", d["sec"]), ("clip", d["clip"])):
        with open(os.path.join(out, name + ".csv"), "w", newline="\n") as f:
            f.write("video,pts_s,V,A,Wa,Wb,Weye\n")
            f.writelines(",".join(tab[i]) + "\n" for i in np.flatnonzero(m))
        w = np.flatnonzero(m)
        print(f"{name}: {len(w)} frames; W: readers agree {sum(a[i]['W'] == b[i]['W'] != '' for i in w)}, "
              f"no value from A {sum(not a[i]['W'] for i in w)}, from B {sum(not b[i]['W'] for i in w)}")
    print("read by eye:", n)
    c = {r["n"]: r["pts_s"] for r in rows(os.path.join(work, "clock_frames.csv"))}
    with open(os.path.join(out, "clock.csv"), "w", newline="\n") as f:
        f.write("video,pts_s,pc_unix_s,shown\n")
        for r in rows(os.path.join(work, "clock_eye.csv")):
            hms, tenth = r["clock"].split(".")
            z = datetime.timezone(datetime.timedelta(hours=-5))
            u = datetime.datetime.strptime("2026-12-24 " + hms, "%Y-%m-%d %H:%M:%S").replace(tzinfo=z).timestamp()
            f.write(f"IMG_0297.MOV,{c[r['n']]},{u + int(tenth) / 10:.1f},{r['clock']}\n")
    ck = os.path.join(work, "check_eye.csv")
    if os.path.exists(ck):
        bad = []
        for i, r in zip(check_idx(d), rows(ck), strict=True):
            t = tab[int(i)]
            w = t[6] or (t[4] if t[4] == t[5] else "")
            for q, x in (("V", t[2]), ("A", t[3]), ("W", w)):
                if r[q] != "x" and x not in ("", "x") and r[q] != x:
                    bad.append((r["n"], q, r[q], x))
        print(f"100 random frames: {len(bad)} errors", bad)


def check_idx(d):
    return np.random.default_rng(SEED + 1).choice(np.flatnonzero(d["sec"]), 100, replace=False)


def publish(work, out):
    d = np.load(os.path.join(work, "frames.npz"))
    b = d["bgr"][np.flatnonzero(d["sec"])]
    for q in range(0, len(b), 240):
        s = list(b[q:q + 240])
        s += [np.zeros_like(b[0])] * (240 - len(s))
        cv2.imwrite(os.path.join(out, f"frames_{q:04d}.jpg"),
                    np.vstack([np.hstack(s[r:r + 20]) for r in range(0, 240, 20)]), [cv2.IMWRITE_JPEG_QUALITY, 92])


if __name__ == "__main__":
    cmd, *arg = sys.argv[1:] or [""]
    if cmd == "crop":
        crop(*arg)
    elif cmd == "eye":
        d, a, b = load(arg[0])
        k = differ(d, a, b)
        sheets(arg[0], "eye", d["bgr"][k])
        print(len(k), "frames to read by eye")
    elif cmd == "check":
        d = np.load(os.path.join(arg[0], "frames.npz"))
        sheets(arg[0], "check", d["bgr"][check_idx(d)])
    elif cmd == "merge":
        merge(*arg)
    elif cmd == "publish":
        publish(*arg)
    else:
        raise SystemExit(__doc__)
