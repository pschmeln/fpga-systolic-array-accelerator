#!/usr/bin/env bash
# =============================================================================
# reproduce_all.sh -- R1: re-run every PC-side step behind the numbers in
# results/ and report whether the committed files come out byte-identical.
#
# Usage (WSL, repo root, clean checkout):
#     bash scripts/reproduce_all.sh             run, report, leave the tree as is
#     bash scripts/reproduce_all.sh --restore   ... then put results/ back with
#                                               `git restore` (after the report)
#
# What it re-runs (PC only; nothing here talks to the board or starts Vivado):
#   A  analysis scripts, from the committed board CSVs in results/:
#      e5, x1a, x1b, e7, e8 (+ figures), x4, x4v, x5, n2, n4, n3, and the second
#      boot of n2, n4 and n3 (results/n4/boot2, results/n3/boot2). Each overwrites its own
#      committed outputs in place; `git status` afterwards is the verdict.
#      Their console output goes to results/r1/raw/ and is diffed against the
#      committed console logs where one exists (informational: those logs
#      carry dates and paths).
#   B  PC-side host-logic checks (sw/pc_sim) for E3d, X1a, X1b, X4, N4, compared
#      against their committed logs (informational, same reason).
#   C  the exporters that make the board data files (python/e3d_export.py,
#      python/e4_export.py): sw/*.npz is not committed, so the new file is
#      compared with the MD5 the READMEs record, and array by array.
#      The original sw/*.npz is put back afterwards; in a fresh clone the new file stays.
#      Runs before B, which needs these files.
#   D  the E3a testbench CSVs (written by `make -C tb axi` into tb/) against
#      results/e3a/.
#   E  the Presenter's paper/figures/build_all.py, if present: it reads only
#      results/ (enforced in _common.py) and writes paper/figures/out/. That
#      folder is snapshotted and EMPTIED first, so a file that no script writes
#      any more shows up as "not rebuilt" and cannot pass as identical. It is
#      compared after the build and always restored, also if the script is stopped.
#   F  regression: `make -C tb test` and ./scripts/run_phase1.sh (the
#      latter is itself a byte-reproducibility gate for python/artifacts and
#      tb/vectors).
#   G  list of the steps that need the board or Vivado (not re-run).
#
# Interpreters: NumPy-only scripts run with the WSL .venv. Scripts that draw
# figures need matplotlib, which the .venv lacks; they run with Windows Python
# (python.exe through WSL interop), the interpreter the READMEs name. If
# python.exe is missing, those figures are listed as not re-run.
#
# Pass criterion: `git status --porcelain -- results tb/vectors python/artifacts`
# (results/r1 excluded) is empty, every step exits 0, and, where paper/ exists,
# build_all.py rebuilds every file of paper/figures/out byte for byte.
# Exit status: 0 = all byte-identical and regressions green; 1 = otherwise.
# =============================================================================
set -u
cd "$(dirname "$0")/.."
REPO="$(pwd)"
RESTORE=0
for a in "$@"; do
    case "$a" in
        --restore) RESTORE=1 ;;
        -h|--help) sed -n '2,44p' "$0"; exit 0 ;;
        *) echo "unknown option: $a" >&2; exit 2 ;;
    esac
done

OUT=results/r1/raw
mkdir -p "$OUT"
PY="$REPO/.venv/bin/python"
WINPY="$(command -v python.exe || true)"
GOLDEN="results tb/vectors python/artifacts"
TMP="$(mktemp -d)"
FAIL=0

hdr () { printf '\n=== %s ===\n' "$1"; }
status_now () { git status --porcelain -- $GOLDEN ':!results/r1'; }

hdr "R1 reproduce_all: environment"
echo "date (UTC): $(date -u '+%Y-%m-%d %H:%M:%S')"
echo "commit:     $(git rev-parse HEAD)"
echo "WSL python: $($PY -c 'import sys,numpy; print(sys.version.split()[0], "numpy", numpy.__version__)')"
if [ -n "$WINPY" ]; then
    echo "Win python: $(python.exe -c 'import sys,numpy,matplotlib; print(sys.version.split()[0], "numpy", numpy.__version__, "matplotlib", matplotlib.__version__)' | tr -d '\r')"
else
    echo "Win python: not found (figures will not be re-run)"
fi
echo "verilator:  $(verilator --version 2>/dev/null)"

hdr "Preflight: the checked files must be clean before anything runs"
if [ -n "$(status_now)" ]; then
    status_now
    echo "ABORT: commit or restore these first, or the verdict means nothing." >&2
    exit 2
fi
echo "clean"

# ---------------------------------------------------------------- A analyses
# run_an <label> <interp: wsl|win> <script, may carry arguments> [committed console log]
run_an () {
    local label="$1" interp="$2" script="$3" ref="${4:-}" log="$OUT/$1.txt" rc
    if [ "$interp" = win ]; then
        if [ -z "$WINPY" ]; then echo "  $label: NOT RE-RUN (needs Windows Python + matplotlib)"; return; fi
        python.exe $script > "$log" 2>&1; rc=$?
        sed -i 's/\r$//' "$log"
    else
        "$PY" $script > "$log" 2>&1; rc=$?
    fi
    printf '  %-16s %-4s exit %d' "$label" "$interp" "$rc"
    [ "$rc" = 0 ] || FAIL=1
    if [ -n "$ref" ] && [ -f "$ref" ]; then
        local n; n=$(diff <(sed 's/\r$//' "$ref") "$log" | grep -c '^[<>]')
        printf '   console vs %s: %s differing lines' "$ref" "$n"
    fi
    echo
}

hdr "A  Analysis scripts (inputs: committed board CSVs)"
run_an e5_analyze   wsl python/e5_analyze.py   results/e5/raw/e5_analyze_2026-12-19.txt
run_an x1a_analyze  win python/x1a_analyze.py
run_an x1b_analyze  win python/x1b_analyze.py  results/x1b/raw/x1b_analyze_2026-12-19.txt
run_an e7_analyze   win python/e7_analyze.py
run_an e8_analyze   wsl python/e8_analyze.py   results/e8/raw/e8_analyze_2026-12-19.txt
run_an e8_plot      win python/e8_plot.py
run_an x4_analyze   wsl python/x4_analyze.py
run_an x4v_analyze  wsl python/x4v_analyze.py  results/x4v/raw/x4v_analyze.txt
run_an x5_analyze   wsl python/x5_analyze.py   results/x5/raw/x5_analyze.txt
run_an n2_analyze   wsl python/n2_analyze.py   results/n2/raw/n2_analyze.txt
run_an n2_full_analyze wsl python/n2_full_analyze.py results/n2/raw/n2_full_analyze.txt
run_an n4_analyze   wsl python/n4_analyze.py   results/n4/raw/n4_analyze.txt
run_an n3_analyze   wsl python/n3_analyze.py   results/n3/raw/n3_analyze.txt
# second boot (one session, tag B2); n2_full_analyze reads what n2_analyze writes, so it comes after it
run_an n4_boot2      wsl "python/n4_analyze.py results/n4/boot2 B2"   results/n4/boot2/raw/n4_analyze.txt
run_an n2_boot2      wsl "python/n2_analyze.py results/n4/boot2 B2"   results/n4/boot2/raw/n2_analyze.txt
run_an n2_full_boot2 wsl "python/n2_full_analyze.py results/n4/boot2" results/n4/boot2/raw/n2_full_analyze.txt
run_an n3_boot2      wsl "python/n3_analyze.py results/n3/boot2 B2"   results/n3/boot2/raw/n3_analyze.txt
# x4_analyze prints the record and the R1 run in one log; the committed logs are split
for t in record r1; do
    ref=results/x4/raw/x4_analyze_record.txt; [ $t = r1 ] && ref=results/x4/raw/r1/x4_analyze_r1.txt
    printf '  x4_analyze %-6s console vs %s: %s lines of it missing from the new log\n' "$t" "$ref" \
        "$(grep -vxFf "$OUT/x4_analyze.txt" <(sed 's/\r$//' "$ref") | wc -l)"
done
echo
echo "git status after A (empty = byte-identical):"
status_now | tee "$OUT/status_after_A.txt"

# ---------------------------------------------------------------- C exporters
hdr "C  Board data files from the exporters (compared with the READMEs' MD5 and array by array)"
exp_chk () {   # <label> <script> <npz> <md5 recorded in results/*/README.md>
    local label="$1" script="$2" npz="$3" want="$4" rc
    [ -f "$npz" ] && cp -p "$npz" "$TMP/orig.npz"
    "$PY" "$script" > "$OUT/$label.txt" 2>&1; rc=$?
    local got; got=$(md5sum "$npz" | cut -d' ' -f1)
    local arr="(no earlier copy to compare arrays with)"
    if [ -f "$TMP/orig.npz" ]; then
        arr=$("$PY" - "$TMP/orig.npz" "$npz" <<'EOF'
import sys, numpy as np
a, b = np.load(sys.argv[1]), np.load(sys.argv[2])
bad = [k for k in sorted(set(a.files) | set(b.files))
       if k not in a.files or k not in b.files or a[k].dtype != b[k].dtype or not np.array_equal(a[k], b[k])]
print(f"{len(a.files)} arrays, {'all identical (values, dtype, shape)' if not bad else 'DIFFER: ' + ', '.join(bad)}")
EOF
)
        cp -p "$TMP/orig.npz" "$npz"; rm -f "$TMP/orig.npz"
    fi
    printf '  %-10s exit %d; md5 new %s, recorded %s (%s); arrays vs existing copy: %s\n' "$label" "$rc" \
        "$got" "$want" "$([ "$got" = "$want" ] && echo same || echo DIFFERENT)" "$arr"
    [ "$rc" = 0 ] || FAIL=1
}
exp_chk e3d_export python/e3d_export.py sw/e3d_data.npz 2bbb734660527b2113c1609fde20363b
exp_chk e4_export  python/e4_export.py  sw/e4_data.npz  a257f2262d5fa19b6528a272e272e4b5
# N2: zero counts and golden hashes, from the data file above
run_an n2_zero_share wsl python/n2_zero_share.py
run_an n2_refs       wsl python/n2_refs.py

# ---------------------------------------------------------------- B pc_sim
hdr "B  PC-side host-logic checks (NumPy/C stand-in for the fabric; not board evidence)"
run_chk () {   # <label> <committed log> <command...>
    local label="$1" ref="$2"; shift 2
    local log="$OUT/$label.txt" rc
    "$@" > "$log" 2>&1; rc=$?
    local pass; pass=$(grep -c '^RESULT: PASS' "$log")
    local n; n=$(diff <(sed 's/\r$//' "$ref" | grep -v '^EXIT\|UTC 20\|^\$ ') <(grep -v 'UTC 20' "$log") | grep -c '^[<>]')
    printf '  %-20s exit %d, RESULT: PASS lines %d, differing lines vs %s: %d\n' "$label" "$rc" "$pass" "$ref" "$n"
    [ "$rc" = 0 ] || FAIL=1
}
if [ -f sw/e3d_data.npz ] && [ -f sw/e4_data.npz ]; then
    run_chk e3d_pc_mutation results/e3d/raw/pc_mutation_check_2026-12-18.txt bash sw/pc_sim/e3d_mutation_check.sh
    run_chk x1a_pc_mutation results/x1a/raw/pc_mutation_check_2026-12-19.txt bash sw/pc_sim/x1a_mutation_check.sh
    run_chk x1b_pc_mutation results/x1b/raw/pc_mutation_check_2026-12-19.txt bash sw/pc_sim/x1b_mutation_check.sh
    run_chk x4_pc_check     results/x4/raw/pc_check_2026-12-22.txt env PYTHONPATH=sw:python "$PY" sw/pc_sim/x4_pc_check.py
    run_chk x4_pc_mutants   results/x4/raw/pc_mutation_check_2026-12-22.txt env PYTHONPATH=sw:python "$PY" sw/pc_sim/x4_pc_check.py --mutants
    run_chk n4_pc_check     results/n4/raw/dev/pc_check.txt "$PY" sw/pc_sim/n4_pc_check.py
else
    echo "  NOT RE-RUN: sw/e3d_data.npz / sw/e4_data.npz missing (section C failed)"
fi

# ---------------------------------------------------------------- F regression
hdr "F  Regression (make -C tb test; scripts/run_phase1.sh)"
make -C tb test > "$OUT/regression_make_test.txt" 2>&1; RC_MAKE=$?
echo "EXIT $RC_MAKE" >> "$OUT/regression_make_test.txt"
echo "  make -C tb test        EXIT $RC_MAKE   ($(grep -o 'killed: [0-9/]* real mutants' "$OUT/regression_make_test.txt" | tail -1))"
./scripts/run_phase1.sh 2>&1 | sed 's/\x1b\[[0-9;]*m//g' > "$OUT/regression_run_phase1.txt"; RC_P1=${PIPESTATUS[0]}
echo "EXIT $RC_P1" >> "$OUT/regression_run_phase1.txt"
echo "  ./scripts/run_phase1.sh EXIT $RC_P1   ($(grep -o 'PASS: every file under.*\|FAIL: regenerated.*' "$OUT/regression_run_phase1.txt" | head -1))"
[ "$RC_MAKE" = 0 ] && [ "$RC_P1" = 0 ] || FAIL=1

# ---------------------------------------------------------------- D e3a csv
hdr "D  E3a testbench CSVs (tb/axi_cycles_w*.csv from the run above vs results/e3a/)"
for w in 64 256; do
    if [ -f tb/axi_cycles_w$w.csv ]; then
        if cmp -s tb/axi_cycles_w$w.csv results/e3a/axi_cycles_w$w.csv; then r="byte-identical"
        else r="DIFFERENT: $(wc -l < results/e3a/axi_cycles_w$w.csv) committed rows vs $(wc -l < tb/axi_cycles_w$w.csv) now; rows of the committed file missing now: $(grep -vxFf tb/axi_cycles_w$w.csv results/e3a/axi_cycles_w$w.csv | wc -l)"; fi
        echo "  axi_cycles_w$w.csv: $r"
    else
        echo "  axi_cycles_w$w.csv: not produced"
    fi
done

# ---------------------------------------------------------------- E paper
hdr "E  paper/figures/build_all.py (Presenter's; reads results/ only, writes paper/figures/out/)"
if [ -f paper/figures/build_all.py ] && [ -n "$WINPY" ]; then
    cp -a paper/figures/out "$TMP/paper_out"
    put_back () { rm -rf "$REPO/paper/figures/out" && cp -a "$TMP/paper_out" "$REPO/paper/figures/out"; }
    trap 'put_back; exit 130' INT TERM HUP
    find paper/figures/out -mindepth 1 -delete
    (cd paper/figures && python.exe build_all.py) > "$OUT/paper_build_all.txt" 2>&1; rc=$?
    sed -i 's/\r$//' "$OUT/paper_build_all.txt"
    echo "  exit $rc"
    same=0; diffl=(); gone=()
    while IFS= read -r f; do
        rel="${f#$TMP/paper_out/}"
        if [ ! -e "paper/figures/out/$rel" ]; then gone+=("$rel")
        elif cmp -s "$f" "paper/figures/out/$rel"; then same=$((same+1)); else diffl+=("$rel"); fi
    done < <(find "$TMP/paper_out" -type f | sort)
    new=$(cd paper/figures/out && find . -type f | sed 's|^\./||' | sort | grep -vxFf <(cd "$TMP/paper_out" && find . -type f | sed 's|^\./||' | sort) | wc -l)
    echo "  files byte-identical: $same; different: ${#diffl[@]}; not rebuilt: ${#gone[@]}; new files: $new"
    for f in ${gone[@]+"${gone[@]}"}; do echo "    $f  (no script wrote it)"; done
    [ "$rc" = 0 ] && [ $((${#diffl[@]} + ${#gone[@]} + new)) = 0 ] || FAIL=1
    for f in "${diffl[@]}"; do
        if [[ "$f" == *.pdf ]] && cmp -s <(grep -av 'CreationDate\|ModDate' "$TMP/paper_out/$f") <(grep -av 'CreationDate\|ModDate' "paper/figures/out/$f"); then
            echo "    $f  (differs only in the PDF CreationDate/ModDate line)"
        else
            echo "    $f"
        fi
    done
    put_back; trap - INT TERM HUP
    diff -r "$TMP/paper_out" paper/figures/out || { echo "  RESTORE FAILED: copy kept in $TMP/paper_out"; exit 1; }
    echo "  paper/figures/out restored to its state before the run (paper/ is the Presenter's)"
else
    echo "  NOT RE-RUN (no paper/figures/build_all.py, or no Windows Python with matplotlib)"
fi

# ---------------------------------------------------------------- G not re-run
hdr "G  Not re-run: needs the board or Vivado"
cat <<'EOF'
  results/b1   board boot + meter reading   board: raw/b1_check.py cells in Jupyter; meter read by hand
  results/b2   overlay load, FCLK0          Vivado: vivado -mode batch -source vivado/e3b_overlay.tcl; board: sw/b2_gpio_test.py, sw/b2_clock_regs.py
  results/e1   synth + impl reports         Vivado: the Tcl named in results/e1/README.md
  results/e3b  block design build           Vivado: vivado -mode batch -source vivado/e3b_overlay.tcl
  results/x1b/vivado  x1b overlay build     Vivado: vivado -mode batch -source vivado/e3b_overlay.tcl -tclargs name x1b
  results/e3c  one tile via DMA             board: python3 e3c_one_tile.py (after sw/e3b_load_check.py)
  results/e3d  both layers                  board: python3 e3d_mlp.py
  results/e4   10,000 images                board: python3 e4_mlp.py
  results/e5   per-stage timing (CSV in)    board: python3 e5_timing.py          (analysis re-run in A)
  results/e7   C/NEON baseline (CSV in)     board: bash e7_cpu/run_e7.sh <log>     (analysis re-run in A)
  results/e8   utilization sweep (CSV in)   board: python3 e8_sweep.py full       (analysis re-run in A)
  results/x1a  lean driver (CSV in)         board: python3 x1a_lean.py; python3 x1a_sync_check.py
  results/x1b  k-accumulation (CSV in)      board: python3 x1b_kacc.py
  results/x4   C host driver (CSV in)       board: bash x4_chost/run_x4.sh <log> [reverse]
  results/x4v  variance study (CSV in)      board: sw/x4_chost/run_x4v.sh (as root, nohup)
  results/x5   per-core re-runs (CSV in)    board: sw/x5_run.sh (as root, nohup; analysis re-run in A)
  results/n2   zero-skipping NEON (CSV in)  board: sw/n2_skip/run_n2.sh (as root, nohup; analysis re-run in A)
  results/n4   overlapped C host (CSV in)   board: sw/n4_overlap/run_n4.sh (as root, nohup; analysis re-run in A)
  results/n3   both cores, both sides (CSV) board: sw/n3_split/run_n3.sh (as root, nohup; analysis re-run in A)
  results/n4/boot2  second boot, N4 + N2    board: sw/n4_overlap/run_boot2.sh, after a restart (analysis re-run in A)
  results/n3/boot2  second boot, N3         board: sw/n3_split/run_n3_boot2.sh, same boot   (analysis re-run in A)
  results/e6   power: dropped, records only  no result to reproduce: both pilots failed the time check, no main
                                            session. The films are not in the repo; nothing in results/e6 is re-run
  Board timing numbers vary run to run by design; "reproduce" for them means
  "the analysis of the committed raw CSVs is byte-identical", tested in A.
EOF

# ---------------------------------------------------------------- verdict
hdr "Verdict: git status --porcelain -- $GOLDEN (results/r1 excluded)"
status_now | tee "$OUT/status_final.txt"
git diff --stat -- $GOLDEN ':!results/r1' | tail -1
git diff --binary -- $GOLDEN ':!results/r1' > "$OUT/final.diff"
if [ -s "$OUT/status_final.txt" ]; then
    echo "What differs, per file:"
    while read -r st f; do
        if [[ "$st" == M && "$f" == *.pdf ]] && cmp -s <(git show "HEAD:$f" | grep -av 'CreationDate\|ModDate') <(grep -av 'CreationDate\|ModDate' "$f"); then
            echo "  $f: only the PDF CreationDate/ModDate line"
        else
            echo "  $f: content ($st)"
        fi
    done < "$OUT/status_final.txt"
    echo "NOT byte-identical: see results/r1/raw/final.diff"
    FAIL=1
else
    echo "byte-identical: every re-run output matches the committed file"
    rm -f "$OUT/final.diff"
fi
if [ "$RESTORE" = 1 ] && [ -s "$OUT/status_final.txt" ]; then
    git restore -- $GOLDEN ':!results/r1'
    echo "restored the committed files (--restore)"
fi
rm -rf "$TMP"
echo
echo "R1 overall: $([ $FAIL = 0 ] && echo PASS || echo FAIL)"
exit $FAIL
