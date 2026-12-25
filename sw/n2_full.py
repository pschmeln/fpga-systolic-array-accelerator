"""N2 addendum (results/n2/addendum_2026-12-25.txt): C host + array, dense and skipping
NEON on ALL 10,000 test images, one core, M = 100 and 1000. Uses n2_run.py's session
(same gates, calls and checks) unchanged.

    python3 n2_full.py            (root, PYNQ venv, in the N2 folder on the board)

Writes n2_calls_FULL.csv ("density" = test block 0..9, images block*1000 ..) and prints
the summary; python python/n2_full_analyze.py repeats it on the PC.
"""
import os
import sys
import time

import numpy as np

import n2_common as c
from n2_run import N, Session, Stop

s = Session("FULL", time.time() + 3600, False)
rc = 0
try:
    s.setup()
    x = np.ascontiguousarray(s.d["x_test"], np.float32)
    gold = c.golden_fn(s.d)
    s.sets = {}
    for b in range(10):
        i = slice(b * N, (b + 1) * N)
        g = gold(x[i])
        if not all(np.array_equal(g[t], s.d["ref_test_" + t][i]) for t in c.TENSORS):
            raise Stop(f"golden(board) != golden(PC), block {b}")
        s.sets[b] = (np.ascontiguousarray(x[i]), g)
    print("golden(board) = golden(PC) on all 10,000 images", flush=True)
    for rnd in range(5):
        for core in ((0, 1) if (rnd // 2) % 2 == 0 else (1, 0)):
            os.sched_setaffinity(0, {core})
            ctx = dict(session="FULL", round=rnd, warmup=int(rnd == 0), core=core, kind="full")
            for M in (100, 1000):
                for b in range(10):
                    for pos, m in enumerate("SDAADS" if rnd % 2 else "ADSSDA"):
                        s.call(ctx, m, M, pos, b)
        print(f"round {rnd} calls {s.calls} all bit-exact", flush=True)
except Stop as e:
    print("STOPPED:", e)
    rc = 3
s.f.close()
print("RESULT: " + ("PASS" if rc == 0 else "FAIL"))
sys.exit(rc)
