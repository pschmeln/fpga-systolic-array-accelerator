"""E6 reader A: a digit-template matcher made for this meter's V / A / W page.

  .venv/bin/python python/e6_reader_a.py <work>          reads frames.npz, writes reader_a.csv
  .venv/bin/python python/e6_reader_a.py <work> test     leave-one-out on the template frames
  .venv/bin/python python/e6_reader_a.py <work> 3/8      part 3 of 0..7, writes reader_a.3.csv

Films after pilot 1 (frames.npz written by e6_film.py): the templates are still those of pilot 1,
taken from results/e6/reader/template_crops.png, and the cells, shifts and limits are unchanged. New: a
smooth background (a plane, brightness rising evenly across the cell) is taken out of cell and template
before they are compared, where pilot 1 took out only the mean. In pilot 2 a white reflection lay behind
the first digit of W and pushed its score just under MIN_SCORE. Pilot 1 stays read as it was.

NumPy only; no code in common with reader B. The templates are the mean pictures of the digits
in the frames of results/e6/reader/template_frames.csv (pilot frames, labelled by eye without
seeing slot name or clock). Every digit stands in a fixed cell. A cell is compared with all
templates at small shifts (the camera sank by about 1 pixel during the film) by normalised
correlation. No value is given if a cell matches badly or two digits match about equally well.
"""
import csv
import os
import sys

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

TEMPL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "e6", "reader", "template_frames.csv")
CROPS = os.path.join(os.path.dirname(TEMPL), "template_crops.png")
UP = 3                                       # enlargement before matching
CW, CH = 11, 20                              # cell size, pixels of the video
DX, DY = 1, 2                                # largest shift, pixels
CY = {"V": 20.0, "A": 41.5, "W": 63.0}       # centre of each line in the crop
CX = {"V": (26.0, 38.3, 53.7, 65.8), "A": (26.2, 42.0, 53.8, 65.8), "W": (26.5, 42.5, 55.0, 67.0)}
FMT = {"V": "{}{}.{}{}", "A": "{}.{}{}{}", "W": "{}.{}{}{}"}
MIN_SCORE, MIN_LEAD = 0.80, 0.04
PLANE = False                                # set for films after pilot 1


def enlarge(g):
    """bilinear, UP times"""
    for ax in (0, 1):
        n = g.shape[ax]
        x = np.arange((n - 1) * UP + 1) / UP
        i = np.minimum(x.astype(int), n - 2)
        f = (x - i).reshape((-1, 1) if ax == 0 else (1, -1))
        g = np.take(g, i, ax) * (1 - f) + np.take(g, i + 1, ax) * f
    return g


def patch(g, line, c):
    """the cell plus the margin for the shifts"""
    y, x = round((CY[line] - CH / 2 - DY) * UP), round((CX[line][c] - CW / 2 - DX) * UP)
    return g[y:y + (CH + 2 * DY) * UP, x:x + (CW + 2 * DX) * UP]


def norm(v):
    v = v - v.mean(-1, keepdims=True)
    if PLANE:
        y, x = np.mgrid[-1:1:CH * UP * 1j, -1:1:CW * UP * 1j]
        for p in (x.ravel(), y.ravel()):     # at right angles to each other and to the mean
            v = v - (v @ p)[..., None] * p / (p @ p)
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-9)


def windows(p):
    w = sliding_window_view(p, (CH * UP, CW * UP))
    return norm(w.reshape(-1, CH * UP * CW * UP))


def make(grays, labels):
    """-> {line: (digits, templates)}; a digit never seen in a line is taken from the others"""
    ex = {}
    for g, lab in zip(grays, labels):
        for line in "VAW":
            for c, d in enumerate(lab[line].replace(".", "")):
                ex.setdefault((line, int(d)), []).append(windows(patch(g, line, c)))
    mid = (2 * DY * UP + 1) * (2 * DX * UP + 1) // 2
    T = {}
    for k, w in ex.items():
        t = w[0][mid]
        for _ in range(3):                   # align the examples to their own mean
            t = norm(np.mean([x[np.argmax(x @ t)] for x in w], 0))
        T[k] = t
    out = {}
    for line in "VAW":
        ds, ts = [], []
        for d in range(10):
            for src in (line,) if (line, d) in T else "VAW":
                if (src, d) in T:
                    ds.append(d)
                    ts.append(T[src, d])
        assert set(ds) == set(range(10)), f"no template: {set(range(10)) - set(ds)}"
        out[line] = np.array(ds), np.array(ts)
    return out


def read(g, T):
    r = {}
    for line in "VAW":
        ds, ts = T[line]
        s, txt = 1.0, []
        lead = 1.0
        for c in range(4):
            m = (windows(patch(g, line, c)) @ ts.T).max(0)
            best = np.array([m[ds == d].max() for d in range(10)])
            o = np.argsort(best)[::-1]
            txt.append(o[0])
            s, lead = min(s, best[o[0]]), min(lead, best[o[0]] - best[o[1]])
        r[line] = FMT[line].format(*txt) if s >= MIN_SCORE and lead >= MIN_LEAD else ""
        r["s" + line], r["l" + line] = round(float(s), 3), round(float(lead), 3)
    return r


def main(work, test=False, part=None):
    global PLANE
    d = np.load(os.path.join(work, "frames.npz"))
    fr = d["frame"].tolist()
    PLANE = "film" in d
    to_gray = lambda b: enlarge(b.astype(float) @ np.array([0.114, 0.587, 0.299]))  # noqa: E731
    gray = lambda i: to_gray(d_bgr[i])  # noqa: E731
    d_bgr = d["bgr"]
    with open(TEMPL, newline="") as f:
        lab = list(csv.DictReader(f))
    if "film" in d:                          # a later film: its frame numbers are not those of pilot 1
        import cv2
        p = cv2.imread(CROPS)
        tg = [to_gray(p[k // 8 * 90:k // 8 * 90 + 90, k % 8 * 100:k % 8 * 100 + 100]) for k in range(len(lab))]
    else:
        tg = [gray(fr.index(int(r["frame"]))) for r in lab]
    if test:
        bad = none = 0
        for k, r in enumerate(lab):
            try:
                T = make(tg[:k] + tg[k + 1:], lab[:k] + lab[k + 1:])
            except AssertionError as e:
                print(r["frame"], e)
                continue
            x = read(tg[k], T)
            for q in "VAW":
                if r[q]:
                    none += x[q] == ""
                    bad += x[q] not in ("", r[q])
                    if x[q] != r[q]:
                        print(r["frame"], q, "shown", r[q], "read", x[q], x["s" + q], x["l" + q])
        print(f"leave-one-out, {len(lab)} frames: {bad} wrong, {none} without a value")
        return
    T = make(tg, lab)
    k, n = map(int, part.split("/")) if part else (0, 1)
    with open(os.path.join(work, f"reader_a.{k}.csv" if part else "reader_a.csv"), "w", newline="\n") as f:
        f.write("frame,V,A,W,score_W,lead_W\n")
        for i, n in list(enumerate(fr))[len(fr) * k // n:len(fr) * (k + 1) // n]:
            x = read(gray(i), T)
            f.write(f"{n},{x['V']},{x['A']},{x['W']},{x['sW']},{x['lW']}\n")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:] == ["test"], next((x for x in sys.argv[2:] if "/" in x), None))
