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
    # ---- AXI wrapper (E3a): skew and de-skew ----
    ("wrapper: input skew removed (every row fed at once)", "systolic_axi.v",
     "assign a_left[i*DATA_W +: DATA_W] = d[i-1];",
     "assign a_left[i*DATA_W +: DATA_W] = row_in[i*DATA_W +: DATA_W];"),
    ("wrapper: input skew one stage short", "systolic_axi.v",
     "assign a_left[i*DATA_W +: DATA_W] = d[i-1];",
     "assign a_left[i*DATA_W +: DATA_W] = (i > 1) ? d[(i > 1) ? i-2 : 0] "
     ": row_in[i*DATA_W +: DATA_W];"),
    ("wrapper: input skew chain shifts every cycle, not on adv", "systolic_axi.v",
     "if (adv) begin\n                        d[0] <=",
     "if (1'b1) begin\n                        d[0] <="),
    ("wrapper: output de-skew removed", "systolic_axi.v",
     "assign y_row[j*ACC_W +: ACC_W] = q[N-2-j];",
     "assign y_row[j*ACC_W +: ACC_W] = y_bottom[j*ACC_W +: ACC_W];"),
    ("wrapper: first result row emitted one step early", "systolic_axi.v",
     "if (adv && (cnt >= 2*N - 2))",
     "if (adv && (cnt >= 2*N - 3))"),

    # ---- AXI wrapper: stream flow control ----
    ("wrapper: weight load takes one row too many", "systolic_axi.v",
     "if (cnt == N - 1) begin",
     "if (cnt == N) begin"),
    ("wrapper: weights shift in without a valid beat", "systolic_axi.v",
     ".w_en     ((state == S_LOAD) && s_axis_tvalid),",
     ".w_en     (state == S_LOAD),"),
    ("wrapper: array advances without an input beat", "systolic_axi.v",
     "wire adv    = run_ok && (!need_in || s_axis_tvalid);",
     "wire adv    = run_ok;"),
    ("wrapper: array advances over an unsent result row", "systolic_axi.v",
     "wire run_ok = (state == S_RUN) && more_adv && out_free;",
     "wire run_ok = (state == S_RUN) && more_adv;"),
    ("wrapper: input accepted after the last activation row", "systolic_axi.v",
     "assign s_axis_tready = (state == S_LOAD) || (run_ok && need_in);",
     "assign s_axis_tready = (state == S_LOAD) || run_ok;"),
    ("wrapper: output slot freed a cycle late (correct data, lost cycles)",
     "systolic_axi.v",
     "wire out_free  = !out_pending || row_done;",
     "wire out_free  = !out_pending;"),
    ("wrapper: output beats of a row sent in reverse order", "systolic_axi.v",
     "assign m_axis_tdata  = sum_row[beat*OUT_W +: OUT_W];",
     "assign m_axis_tdata  = sum_row[(B-1-beat)*OUT_W +: OUT_W];"),
    ("wrapper: output TLAST on every row", "systolic_axi.v",
     "assign m_axis_tlast  = out_pending && final_q && beat_last && !more_adv;",
     "assign m_axis_tlast  = out_pending && final_q && beat_last;"),

    # ---- AXI wrapper: AXI-Lite and control ----
    ("wrapper: write address not held (taken from the bus)", "systolic_axi.v",
     "wire [5:0]  wr_addr = aw_held ? aw_addr_q : s_axi_awaddr;",
     "wire [5:0]  wr_addr = s_axi_awaddr;"),
    ("wrapper: write data not held (taken from the bus)", "systolic_axi.v",
     "wire [31:0] wr_data = w_held  ? w_data_q  : s_axi_wdata;",
     "wire [31:0] wr_data = s_axi_wdata;"),
    ("wrapper: write completes without waiting for data", "systolic_axi.v",
     "wire        wr_commit = (aw_held || aw_fire) && (w_held || w_fire) && !bvalid_q;",
     "wire        wr_commit = (aw_held || aw_fire) && !bvalid_q;"),
    ("wrapper: byte strobes ignored", "systolic_axi.v",
     "if (wr_strb[1]) m_rows[15: 8] <= wr_data[15: 8];",
     "if (1'b1) m_rows[15: 8] <= wr_data[15: 8];"),
    ("wrapper: M writable while busy", "systolic_axi.v",
     "if (wr_commit && (wr_addr[5:2] == 4'd2) && !busy) begin",
     "if (wr_commit && (wr_addr[5:2] == 4'd2)) begin"),
    ("wrapper: START accepted while busy", "systolic_axi.v",
     "wire start_ok = start && !busy && (m_rows != 32'd0)",
     "wire start_ok = start && (m_rows != 32'd0)"),
    ("wrapper: START accepted with M = 0", "systolic_axi.v",
     "wire start_ok = start && !busy && (m_rows != 32'd0)",
     "wire start_ok = start && !busy"),
    ("wrapper: DONE not cleared by START", "systolic_axi.v",
     "                done_q       <= 1'b0;\n",
     ""),
    ("wrapper: misplaced input TLAST never flagged", "systolic_axi.v",
     "tlast_err_q <= 1'b1;",
     "tlast_err_q <= 1'b0;"),
    ("wrapper: CYC_TOTAL counts while idle", "systolic_axi.v",
     "if (busy) cyc_total <= cyc_total + 1;",
     "cyc_total <= cyc_total + 1;"),
    ("wrapper: CYC_OUT_WAIT misses output stalls", "systolic_axi.v",
     "if (m_axis_tvalid && !m_axis_tready)",
     "if (1'b0)"),
    ("wrapper: register read decode swapped", "systolic_axi.v",
     "4'd3: rd_mux = cyc_total;",
     "4'd3: rd_mux = cyc_adv;"),

    # ---- AXI wrapper, X1b: k-tile accumulation over KT passes ----
    ("x1b: pass 0 adds the stale buffer instead of zero", "systolic_axi.v",
     "(first_q ? {ACC_W{1'b0}} : acc_q[j*ACC_W +: ACC_W]);",
     "acc_q[j*ACC_W +: ACC_W];"),
    ("x1b: final pass sends its own tile only (buffer not added)", "systolic_axi.v",
     "assign m_axis_tdata  = sum_row[beat*OUT_W +: OUT_W];",
     "assign m_axis_tdata  = y_row[beat*OUT_W +: OUT_W];"),
    ("x1b: write-back keeps the old sum (new tile dropped)", "systolic_axi.v",
     "acc_mem[wr_row] <= sum_row;",
     "acc_mem[wr_row] <= acc_q;"),
    ("x1b: accumulator subtracts instead of adds", "systolic_axi.v",
     "assign sum_row[j*ACC_W +: ACC_W] = y_row[j*ACC_W +: ACC_W] +",
     "assign sum_row[j*ACC_W +: ACC_W] = y_row[j*ACC_W +: ACC_W] -"),
    ("x1b: buffer row pointer not reset between passes", "systolic_axi.v",
     "if (start_ok || pass_end)\n            rd_row <=",
     "if (start_ok)\n            rd_row <="),
    ("x1b: buffer written one row off", "systolic_axi.v",
     "wr_row <= rd_row;",
     "wr_row <= rd_row + 1'b1;"),
    ("x1b: final pass flagged one pass early", "systolic_axi.v",
     "final_q     <= (passes_left == 16'd1);",
     "final_q     <= (passes_left == 16'd2);"),
    ("x1b: KT ignored (every job is one pass)", "systolic_axi.v",
     "final_q      <= (kt_total == 16'd1);",
     "final_q      <= 1'b1;"),
    ("x1b: pass 0 flag never cleared", "systolic_axi.v",
     "first_q     <= 1'b0;",
     "first_q     <= 1'b1;"),
    ("x1b: START accepted with KT > 1 and M > M_MAX", "systolic_axi.v",
     "((kt_total == 16'd1) || (m_rows <= M_MAX));",
     "1'b1;"),
    ("x1b: START accepted with KT = 0", "systolic_axi.v",
     "(kt_total != 16'd0) &&",
     "1'b1 &&"),
    ("x1b: KT writable while busy", "systolic_axi.v",
     "if (wr_commit && (wr_addr[5:2] == 4'd8) && !busy) begin",
     "if (wr_commit && (wr_addr[5:2] == 4'd8)) begin"),
    ("x1b: KT byte strobes ignored", "systolic_axi.v",
     "if (wr_strb[1]) kt_total[15:8] <= wr_data[15:8];",
     "if (1'b1) kt_total[15:8] <= wr_data[15:8];"),
    ("x1b: registered pass length one advance short", "systolic_axi.v",
     "always @(posedge aclk) adv_end_q <= m_rows + 2*N - 2;",
     "always @(posedge aclk) adv_end_q <= m_rows + 2*N - 3;"),
    ("x1b: non-final passes also send their rows out", "systolic_axi.v",
     "assign m_axis_tvalid = out_pending && final_q;",
     "assign m_axis_tvalid = out_pending;"),
    ("x1b: a non-final pass never finishes a row", "systolic_axi.v",
     "wire row_done  = wr_fire || last_fire;",
     "wire row_done  = last_fire;"),
    ("x1b: input TLAST expected at the end of every pass", "systolic_axi.v",
     "(state == S_RUN) && final_q && (cnt == m_rows - 1);",
     "(state == S_RUN) && (cnt == m_rows - 1);"),
    ("x1b: KT register reads back the pass counter", "systolic_axi.v",
     "4'd8: rd_mux = {16'd0, kt_total};",
     "4'd8: rd_mux = {16'd0, passes_left};"),
    # EQUIVALENT: tlast only means something while tvalid is high (AXI-Stream
    # rule; the DMA and the testbench sample it only on a transfer), and
    # tvalid is out_pending && final_q, so dropping final_q here changes
    # tlast only in cycles with tvalid low.
    ("x1b: output TLAST not gated by the final pass [equivalent: tvalid low]",
     "systolic_axi.v",
     "assign m_axis_tlast  = out_pending && final_q && beat_last && !more_adv;",
     "assign m_axis_tlast  = out_pending && beat_last && !more_adv;",
     "equivalent"),
]

TBS = {
    "mac":   dict(top="mac_cell", src=["mac_cell.v"],
                  cpp="tb_mac_cell.cpp", prefix="Vmac_cell"),
    "array": dict(top="systolic_array", src=["systolic_array.v", "mac_cell.v"],
                  cpp="tb_systolic_array.cpp", prefix="Vsystolic_array"),
    # The AXI wrapper testbench, in its board configuration (64-bit output).
    # It also exercises mac_cell and systolic_array, so it can catch their
    # mutants too.
    "axi":   dict(top="systolic_axi",
                  src=["systolic_axi.v", "systolic_array.v", "mac_cell.v"],
                  cpp="tb_systolic_axi.cpp", prefix="Vsystolic_axi",
                  extra=["--x-assign", "unique", "--x-initial", "unique",
                         "-GOUT_W=64", "-CFLAGS", "-DOUT_W=64"]),
}


def build_and_run(work: pathlib.Path, which: str, verbose: bool):
    """Build one testbench in `work` and run it. Returns (built, rc, output)."""
    spec = TBS[which]
    tb = work / "tb"
    mdir = f"obj_{which}"
    cmd = (["verilator"] + VFLAGS + spec.get("extra", []) +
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
    for f in ("tb_mac_cell.cpp", "tb_systolic_array.cpp", "tb_systolic_axi.cpp"):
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
