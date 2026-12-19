"""E4, board side: all 10,000 MNIST test images on the board, bit-exact.

Uses the E3d driver unchanged (e3d_mlp.py: the Fabric class, BoardMLP,
golden_on_board, compare). Nothing on the data path is new here; E4 only
runs the whole test set and counts.

Needs, in the same folder on the board:
  accel.bit, accel.hwh             (overlays/e3b, unchanged)
  e4_data.npz                      (python/e4_export.py: model, 10,000 images,
                                    the golden tensors computed on the PC)
  e3d_mlp.py                       (sw/, the E3d driver)
  golden_model.py, quantize.py, data.py   (python/, the reference)
Run:   sudo python3 e4_mlp.py            (or %run e4_mlp.py in Jupyter)
       sudo python3 e4_mlp.py quick      (first 1,000 images only, both runs)

For every image (all must hold for PASS):
  driver (fabric + ARM)  ==  golden on this ARM  ==  golden on the PC
on xq, acc1 (matmul + bias, before ReLU), a1q, acc2, the integer class scores
and the predicted class. Per job (inside Fabric.tile): STATUS == DONE only, no
DMA error bits, S2MM length 32*M, CYC_ADV == M+14, and (run of record only)
the tile == golden_model.matmul_int8 of that tile. A failed job stops the run.

Runs (same loaded overlay):
  all10k_M100    100 batches of 100, per-tile golden check ON  (run of record)
  all10k_M1000   10 batches of 1000, per-tile check OFF (another tiling;
                 the end-to-end checks are the same)
Accuracy = hardware predictions vs the MNIST labels. It must be 98.01% if the
data are bit-exact, because the golden model scores 98.01%.
Wall times are a hint for E5 only (Python on the ARM dominates).
"""
import hashlib
import os
import sys
import time

import numpy as np
import pynq
from pynq.ps import Clocks

HERE = os.path.dirname(os.path.abspath(globals().get("__file__", "./x")))
sys.path.insert(0, HERE)
from e3d_mlp import (B, INFO, INFO_EXPECTED, N, TENSORS, BoardMLP,  # noqa: E402
                     Fabric, compare, golden_on_board)

EXPECTED_CORRECT = 9801          # golden model on the 10,000 test images
GOLDEN_CHUNK = 1000              # golden on the board in chunks (512 MB RAM)


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def main(argv=()):
    quick = "quick" in argv
    print(f"pynq {pynq.__version__}   numpy {np.__version__}   python "
          f"{sys.version.split()[0]}   start {time.strftime('%Y-%m-%d %H:%M:%S %Z')}")
    for fn in ("accel.bit", "accel.hwh", "e4_data.npz", "e3d_mlp.py", "e4_mlp.py",
               "golden_model.py", "quantize.py", "data.py"):
        print(f"md5 {md5(os.path.join(HERE, fn))}  {fn}")
    d = dict(np.load(os.path.join(HERE, "e4_data.npz")))
    n_img = 1000 if quick else len(d["y_test"])
    fab = Fabric(os.path.join(HERE, "accel.bit"))
    fclk, info = Clocks.fclk0_mhz, fab.acc.read(INFO)
    print(f"FCLK0 = {fclk:.3f} MHz   INFO = {info:#010x}   images = {n_img}")
    if abs(fclk - 100.0) > 1e-3 or info != INFO_EXPECTED:
        print("RESULT: FAIL  wrong clock or wrong design loaded; nothing run")
        return 1
    mlp = BoardMLP(fab, d)
    gold = golden_on_board(d)
    globals().update(fab=fab, mlp=mlp, gold=gold, data=d)

    idx = np.arange(n_img)
    x_all, y_all = d["x_test"][idx], d["y_test"][idx]
    pc = {t: d[f"ref_test_{t}"][idx] for t in TENSORS}

    t0 = time.perf_counter()
    gb = {t: [] for t in TENSORS}
    for s in range(0, n_img, GOLDEN_CHUNK):
        out = gold(x_all[s:s + GOLDEN_CHUNK])
        for t in TENSORS:
            gb[t].append(out[t])
    gb = {t: np.concatenate(v) for t, v in gb.items()}
    print(f"golden on the board: {time.perf_counter() - t0:.1f} s")

    runs = [("all10k_M100", 100, True), ("all10k_M1000", 1000, False)]
    run_rows, n_fail = [], 0
    hdr = ("run,batches,images,M,tile_check,jobs,jobs_clean,in_wait_sum,out_wait_sum,"
           "fabric_cycles,predicted_cycles,mismatch_images,img_bit_exact,top1_agree,"
           "correct,accuracy_pct,scores_sha256_16,wall_s,wall_ms_per_image,"
           "batch_ms_min,batch_ms_median,batch_ms_max,result")
    print("CSV " + hdr)
    for name, M, tile_check in runs:
        fab.check_tiles = tile_check
        fab.jobs = []
        hw = {t: [] for t in TENSORS}
        batch_s = []
        try:
            for s in range(0, n_img, M):
                tb = time.perf_counter()
                out = mlp.forward(x_all[s:s + M])
                batch_s.append(time.perf_counter() - tb)
                for t in TENSORS:
                    hw[t].append(out[t])
                if (s // M) % 10 == 9:
                    print(f"  {name}: {s + M}/{n_img} images, "
                          f"{sum(batch_s):.1f} s", flush=True)
        except (TimeoutError, RuntimeError, OverflowError) as e:
            print(f"STOP  run {name} at image {s}: {e}")
            print("RESULT: FAIL (stopped; no reset/reboot)")
            return 2
        hw = {t: np.concatenate(v) for t, v in hw.items()}
        fails, ok = compare(hw, gb, pc)
        per_tensor = {}
        for t in TENSORS:
            a = np.asarray(hw[t]).astype(np.int64).reshape(n_img, -1)
            g = np.asarray(gb[t]).astype(np.int64).reshape(n_img, -1)
            p = np.asarray(pc[t]).astype(np.int64).reshape(n_img, -1)
            per_tensor[t] = (a == g).all(axis=1) & (g == p).all(axis=1)
        agree = int((hw["pred"] == gb["pred"]).sum())
        correct = int((hw["pred"] == y_all).sum())
        jobs = fab.jobs
        clean = sum(1 for m, c, *_ in jobs if c == 3 * N - 1 + B * m)
        cyc = sum(c for _, c, *_ in jobs)
        pred_cyc = sum(3 * N - 1 + B * m for m, *_ in jobs)
        iw = sum(j[3] for j in jobs)
        ow = sum(j[4] for j in jobs)
        nb = -(-n_img // M)
        sha = hashlib.sha256(np.ascontiguousarray(hw["scores"], np.int64)
                             .tobytes()).hexdigest()[:16]
        want_correct = EXPECTED_CORRECT if not quick else correct
        good = (not fails and ok.all() and agree == n_img
                and len(jobs) == 800 * nb and clean == len(jobs)
                and iw == 0 and ow == 0 and correct == want_correct)
        n_fail += not good
        res = "PASS" if good else "FAIL " + str(fails).replace(",", ";")
        wall = sum(batch_s)
        bms = np.array(batch_s) * 1e3
        row = (f"{name},{nb},{n_img},{M},{int(tile_check)},{len(jobs)},{clean},{iw},{ow},"
               f"{cyc},{pred_cyc},{int((~ok).sum())},{int(ok.sum())}/{n_img},"
               f"{agree}/{n_img},{correct},{correct / n_img * 100:.2f},{sha},"
               f"{wall:.3f},{wall / n_img * 1e3:.3f},{bms.min():.1f},"
               f"{np.median(bms):.1f},{bms.max():.1f},{res}")
        run_rows.append(row)
        print("CSV " + row, flush=True)
        if fails:
            bad = np.flatnonzero(~ok)[:20]
            print(f"  MISMATCH {name}: {fails}; first images {bad.tolist()}")
        globals()[name] = dict(hw=hw, golden=gb, labels=y_all, idx=idx, ok=ok,
                               batch_s=batch_s)
        if name == "all10k_M100":
            s_sorted = np.sort(hw["scores"], axis=1)
            margin = s_sorted[:, -1] - s_sorted[:, -2]
            img_rows = [
                f"{i},{int(y_all[i])},{int(hw['pred'][i])},{int(gb['pred'][i])},"
                f"{int(pc['pred'][i])},{int(hw['pred'][i] == y_all[i])},"
                + ",".join(str(int(per_tensor[t][i])) for t in TENSORS)
                + f",{int(ok[i])},{int(margin[i])},{i // M},{bms[i // M] / M:.3f}"
                for i in range(n_img)]

    with open(os.path.join(HERE, "e4_runs.csv"), "w") as f:
        f.write(hdr + "\n" + "\n".join(run_rows) + "\n")
    with open(os.path.join(HERE, "e4_images.csv"), "w") as f:
        f.write("index,label,hw_pred,golden_board_pred,golden_pc_pred,hw_correct,"
                + ",".join(f"{t}_ok" for t in TENSORS)
                + ",bit_exact_all,score_margin,batch,batch_wall_ms_per_image\n"
                + "\n".join(img_rows) + "\n")
    print(f"runs {len(runs)}, failed {n_fail}   end {time.strftime('%Y-%m-%d %H:%M:%S %Z')}")
    print(f"RESULT: {'PASS' if n_fail == 0 else 'FAIL'}")
    fab.free()
    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    rc = main(sys.argv[1:])
    if "ipykernel" not in sys.modules:
        sys.exit(rc)
