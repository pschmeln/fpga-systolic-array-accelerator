"""E6 reader B: a general OCR program (RapidOCR 3.10.1 with its built-in PP-OCRv6 small
recognition model, ONNX Runtime 1.32.0), used as it comes: not trained or tuned on this meter.

  .venv/bin/python python/e6_reader_b.py <work>          reads frames.npz, writes reader_b.csv
  .venv/bin/python python/e6_reader_b.py <work> 3/8      part 3 of 0..7, writes reader_b.3.csv
  .venv/bin/python python/e6_reader_b.py <work> clock    the filmed PC clock: clock/*.png -> clock_ocr.csv, a
                                                         second reading next to the one by eye

No code in common with reader A. Each of the three lines is cut out, enlarged 4 times and given
to the recogniser. The text must have the form dd.dd (V) or d.ddd (A, W); otherwise no value.
"""
import glob
import os
import re
import sys

import cv2
import numpy as np
from rapidocr import RapidOCR

LINE = {"V": (8, 32), "A": (30, 53), "W": (51, 75)}      # rows of the crop
X = (17, 73)                                             # columns, without the unit
FORM = {"V": r"\d\d\.\d\d", "A": r"\d\.\d{3}", "W": r"\d\.\d{3}"}


def clock(work):
    ocr = RapidOCR(params={"Global.log_level": "error", "EngineConfig.onnxruntime.intra_op_num_threads": 4})
    with open(os.path.join(work, "clock_ocr.csv"), "w", newline="\n") as f:
        f.write("n,clock\n")
        for p in sorted(glob.glob(os.path.join(work, "clock", "*.png"))):
            r = ocr(cv2.resize(cv2.imread(p), None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA))
            # the clock may come in two pieces, without its point, or with other signs that look like a colon
            x = "".join(r.txts or ()).replace(" ", "")
            t = re.findall(r"(\d\d)[^\w.](\d\d)[^\w.](\d\d)[^\w]{0,2}(\d)", x)
            f.write(f"{int(os.path.basename(p)[:-4])},{'{}:{}:{}.{}'.format(*t[0]) if len(t) == 1 else ''}\n")


def main(work, part=None):
    d = np.load(os.path.join(work, "frames.npz"))
    ocr = RapidOCR(params={"Global.log_level": "error", "EngineConfig.onnxruntime.intra_op_num_threads": 4})
    bgr = d["bgr"]
    k, m = map(int, part.split("/")) if part else (0, 1)
    c = slice(len(bgr) * k // m, len(bgr) * (k + 1) // m)
    with open(os.path.join(work, f"reader_b.{k}.csv" if part else "reader_b.csv"), "w", newline="\n") as f:
        f.write("frame,V,A,W,raw_W,score_W\n")
        for n, b in zip(d["frame"][c], bgr[c]):
            v = {}
            for q, (y0, y1) in LINE.items():
                im = cv2.resize(b[y0:y1, X[0]:X[1]], None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC)
                r = ocr(im, use_det=False, use_cls=False, use_rec=True)
                raw = (r.txts[0] if r.txts else "").replace(" ", "")
                v[q] = raw if re.fullmatch(FORM[q], raw) else ""
            f.write(f"{n},{v['V']},{v['A']},{v['W']},{re.sub('[^0-9A-Za-z.;:-]', '?', raw.replace(',', ';'))},{(r.scores[0] if r.scores else 0):.3f}\n")


if __name__ == "__main__":
    clock(sys.argv[1]) if sys.argv[2:] == ["clock"] else main(*sys.argv[1:3])
