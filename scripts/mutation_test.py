#!/usr/bin/env python3
"""
mutation_test.py -- does the testbench actually catch bugs?

Project : FPGA Systolic-Array AI Accelerator

A passing testbench proves nothing on its own: a testbench that checks nothing
also passes. Mutation testing closes that hole. It injects a bug into a COPY of
the RTL, reruns the testbenches, and demands that they FAIL.

    killed    the testbench caught the injected bug            -> good
    SURVIVED  the testbench passed a broken design             -> blind spot
    NOBUILD   the mutant never compiled, so nothing was tested -> harness broken

THREE RULES THAT MAKE THIS HONEST
---------------------------------
1. BASELINE FIRST. Before any mutation, the unmutated design must PASS. Without
   this gate the script happily reports "10/10 killed" on an already-broken
   design, on a missing vector file, or on a testbench that segfaults before
   checking anything -- all three were demonstrated on the earlier version.

2. A KILL REQUIRES EXIT CODE EXACTLY 1, PLUS A REPORTED FAILURE. "Non-zero exit"
   is not good enough: a segfault (139), a missing-file abort (2) and a real
   test failure (1) are completely different events, and only the last one means
   the testbench caught something.

3. THE PATCH MUST ACTUALLY CHANGE THE FILE. A stale search pattern silently
   mutates nothing, and an unmutated design passes -- which would be scored as a
   survivor, or worse, quietly skipped.

Usage:  python3 scripts/mutation_test.py [-v]
"""

from __future__ import annotations

import argparse
import pathlib
import shutil
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[1]

# Build flags mirror tb/Makefile, minus fatality: a mutant that trips a lint
# warning must still RUN, so the testbench gets a chance to catch it. Scoring a
# lint error as a "kill" would credit the testbench for work Verilator did.
VFLAGS = ["--cc", "--trace", "-Wall", "-Wno-fatal", "-Wno-DECLFILENAME",
          "--build", "-j", "4"]

# Each mutation is a real bug someone actually writes.
#
# The optional 5th field is the EXPECTED outcome:
#   "killed"     (default) a testbench must catch it
#   "equivalent" the mutant is provably indistinguishable from the original, so
#                surviving is CORRECT and being killed would mean the
#                equivalence argument is wrong. Equivalent mutants are a normal
#                part of mutation testing; silently deleting them would hide the
#                reasoning, so they are kept and asserted explicitly.
MUTATIONS = [
    # ---- signed arithmetic ----
    ("unsigned weight register (the classic int8 sign bug)", "mac_cell.v",
     "reg signed [DATA_W-1:0] w_reg;",
     "reg [DATA_W-1:0] w_reg;"),
    ("product zero-extended instead of sign-extended", "mac_cell.v",
     "assign product_ext = {{(ACC_W-2*DATA_W){product[2*DATA_W-1]}}, product};",
     "assign product_ext = {{(ACC_W-2*DATA_W){1'b0}}, product};"),
    ("accumulator truncated to 30 bits", "mac_cell.v",
     "psum_out <= psum_in + product_ext;",
     "psum_out <= {{2{{1'b0}}}, {(psum_in + product_ext)}[ACC_W-3:0]};"),

    # ---- datapath ----
    ("MAC drops the product (accumulates nothing)", "mac_cell.v",
     "psum_out <= psum_in + product_ext;",
     "psum_out <= psum_in;"),
    ("activation not forwarded to the right neighbour", "mac_cell.v",
     "a_out    <= a_in;",
     "a_out    <= {DATA_W{1'b0}};"),
    ("weight bypasses its register (shift chain collapses)", "mac_cell.v",
     "assign w_out = w_reg;",
     "assign w_out = w_in;"),

    # ---- control ----
    ("compute enable ignored (array cannot be stalled)", "mac_cell.v",
     "wire step = en & ~w_en;",
     "wire step = 1'b1;"),
    ("w_en/en interlock removed (MACs with the stale weight)", "mac_cell.v",
     "wire step = en & ~w_en;",
     "wire step = en;"),
    ("weight register ignores w_en (weight never sticks)", "mac_cell.v",
     "else if (w_en)\n            w_reg <= w_in;",
     "else\n            w_reg <= w_in;"),
    ("clr ignored (pipeline cannot be flushed)", "mac_cell.v",
     "if (!rst_n || clr) begin",
     "if (!rst_n) begin"),

    # ---- reset ----
    ("reset does not clear psum_out", "mac_cell.v",
     "            a_out    <= {DATA_W{1'b0}};\n            psum_out <= {ACC_W{1'b0}};",
     "            a_out    <= {DATA_W{1'b0}};"),
    ("reset does not clear a_out", "mac_cell.v",
     "            a_out    <= {DATA_W{1'b0}};\n            psum_out <= {ACC_W{1'b0}};",
     "            psum_out <= {ACC_W{1'b0}};"),
    ("weight register never resets", "mac_cell.v",
     "        if (!rst_n)\n            w_reg <= {DATA_W{1'b0}};",
     "        if (1'b0)\n            w_reg <= {DATA_W{1'b0}};"),

    # ---- array wiring ----
    ("timing: extra pipeline stage on the activation input", "systolic_array.v",
     "assign a_bus[i][0] = a_left[i*DATA_W +: DATA_W];",
     "reg signed [DATA_W-1:0] a_dly; always @(posedge clk) a_dly <= "
     "a_left[i*DATA_W +: DATA_W]; assign a_bus[i][0] = a_dly;"),
    ("array transposed: row i fed from the wrong activation lane",
     "systolic_array.v",
     "assign a_bus[i][0] = a_left[i*DATA_W +: DATA_W];",
     "assign a_bus[i][0] = a_left[((i+1)%N)*DATA_W +: DATA_W];"),
    ("partial-sum column does not start from zero", "systolic_array.v",
     "assign p_bus[0][j] = {ACC_W{1'b0}};",
     "assign p_bus[0][j] = {{(ACC_W-1){1'b0}}, 1'b1};"),
    # EQUIVALENT: only differs from zero while w_en is high, and the interlock
    # in mac_cell.v (step = en & ~w_en) means no PE latches psum_in on those
    # cycles. The garbage is therefore unobservable at every output, in every
    # cycle. Before the interlock existed this WAS a real blind spot -- keeping
    # it here documents why it no longer is.
    ("garbage into the psum column while w_en is high [equivalent by interlock]",
     "systolic_array.v",
     "assign p_bus[0][j] = {ACC_W{1'b0}};",
     "assign p_bus[0][j] = w_en ? {{(ACC_W-4){1'b0}}, 4'hD} : {ACC_W{1'b0}};",
     "equivalent"),
    ("weights loaded into the wrong column", "systolic_array.v",
     "assign w_bus[0][j] = w_top[j*DATA_W +: DATA_W];",
     "assign w_bus[0][j] = w_top[((j+1)%N)*DATA_W +: DATA_W];"),
]

TBS = {
    "mac":   dict(top="mac_cell", src=["mac_cell.v"],
                  cpp="tb_mac_cell.cpp", prefix="Vmac_cell"),
    "array": dict(top="systolic_array", src=["systolic_array.v", "mac_cell.v"],
                  cpp="tb_systolic_array.cpp", prefix="Vsystolic_array"),
}


def build_and_run(work: pathlib.Path, which: str, verbose: bool):
    """Build one testbench in `work` and run it. Returns (built, rc, output)."""
    spec = TBS[which]
    tb = work / "tb"
    mdir = f"obj_{which}"
    cmd = (["verilator"] + VFLAGS +
           [f"../rtl/{s}" for s in spec["src"]] +
           ["--exe", spec["cpp"], "--top-module", spec["top"],
            "--Mdir", mdir, "--prefix", spec["prefix"], "-o", "Vmut"])
    b = subprocess.run(cmd, cwd=tb, capture_output=True, text=True)
    exe = tb / mdir / "Vmut"
    if not exe.exists():
        if verbose:
            print(b.stdout[-2000:], b.stderr[-2000:])
        return False, None, (b.stdout + b.stderr)[-2000:]
    r = subprocess.run([f"./{mdir}/Vmut"], cwd=tb, capture_output=True, text=True)
    return True, r.returncode, r.stdout + r.stderr


def fresh_workdir(tmp: pathlib.Path) -> pathlib.Path:
    work = tmp / "w"
    if work.exists():
        shutil.rmtree(work)
    (work / "tb").mkdir(parents=True)
    shutil.copytree(ROOT / "rtl", work / "rtl")
    for f in ("tb_mac_cell.cpp", "tb_systolic_array.cpp"):
        shutil.copy(ROOT / "tb" / f, work / "tb" / f)
    shutil.copytree(ROOT / "tb" / "vectors", work / "tb" / "vectors")
    return work


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args()

    tmp = pathlib.Path(tempfile.mkdtemp(prefix="mutation_"))
    try:
        print("=== mutation testing: can the testbenches actually fail? ===\n")

        # ---- RULE 1: baseline gate --------------------------------------
        print("[baseline] unmutated design must PASS before anything else")
        work = fresh_workdir(tmp)
        for which in TBS:
            built, rc, out = build_and_run(work, which, args.verbose)
            if not built:
                print(f"  ABORT: baseline {which} testbench did not build")
                print(out)
                return 2
            if rc != 0 or "PASS:" not in out:
                print(f"  ABORT: baseline {which} testbench did not pass "
                      f"(exit {rc}). Nothing below would mean anything.")
                print(out[-1500:])
                return 2
            tail = [l for l in out.splitlines() if l.startswith(("PASS:", "FAIL:"))]
            print(f"  ok  {which:<6} {tail[-1] if tail else ''}")
        print()

        killed = survived = nobuild = wrong = 0
        equivalents = 0
        for mut in MUTATIONS:
            name, fname, frm, to = mut[:4]
            expect = mut[4] if len(mut) > 4 else "killed"
            work = fresh_workdir(tmp)
            target = work / "rtl" / fname
            src = target.read_text()

            # ---- RULE 3: the patch must change something -----------------
            if frm not in src:
                print(f"  STALE     {name}\n            (pattern not found in "
                      f"{fname} -- this mutation tests nothing)")
                nobuild += 1
                continue
            target.write_text(src.replace(frm, to, 1))
            assert target.read_text() != src

            caught_by = []
            failed_build = False
            for which in TBS:
                built, rc, out = build_and_run(work, which, args.verbose)
                if not built:
                    failed_build = True
                    continue
                # ---- RULE 2: exit code exactly 1 AND a reported failure --
                if rc == 1 and ("FAIL" in out):
                    caught_by.append(which)
                elif rc not in (0, 1):
                    print(f"            note: {which} exited {rc} "
                          f"(crash/abort, NOT counted as a kill)")

            if failed_build and not caught_by:
                nobuild += 1
                print(f"  NOBUILD   {name}   <-- mutant never ran, proves nothing")
            elif expect == "equivalent":
                equivalents += 1
                if caught_by:
                    wrong += 1
                    print(f"  UNEXPECTED KILL  {name}\n            caught by "
                          f"{', '.join(caught_by)} -- the equivalence argument "
                          f"is WRONG, investigate")
                else:
                    print(f"  equivalent (survived as expected)  {name}")
            elif caught_by:
                killed += 1
                print(f"  killed    {name}\n            caught by: "
                      f"{', '.join(caught_by)}")
            else:
                survived += 1
                print(f"  SURVIVED  {name}   <-- TESTBENCH BLIND SPOT")

        print("\n-----------------------------------------------")
        print(f"killed: {killed}/{len(MUTATIONS)-equivalents} real mutants   "
              f"survived: {survived}   did-not-build: {nobuild}   "
              f"equivalent (expected to survive): {equivalents}")
        if survived:
            print("RESULT: FAIL -- a testbench passed a broken design")
            return 1
        if wrong:
            print("RESULT: FAIL -- a mutant claimed to be equivalent was "
                  "caught; the reasoning behind it is wrong")
            return 1
        if nobuild:
            print("RESULT: FAIL -- some mutants never ran; fix the harness "
                  "before trusting this")
            return 1
        print("RESULT: PASS -- baseline verified, and every injected bug "
              "was caught")
        return 0
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
