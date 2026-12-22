#!/bin/bash
# X5 (results/x5/prediction_2026-12-22.txt): re-run the unchanged E5, X1a, X1b and
# E7 board scripts pinned to A9 core 0 and to core 1, interleaved in one session.
# usage (as root on the board, detached; this file and x5_manifest.txt in ~/jupyter_notebooks/x5):
#   nohup bash x5_run.sh > x5_session_log.txt 2>&1 &
# Every input file is copied byte for byte from the item's original board folder
# into a new folder per run (old outputs are not touched) and md5-checked against
# x5_manifest.txt (the md5s printed in the committed run-of-record logs).
# Pinning: taskset -c <core>; children inherit it. While a run is going, every 2 s
# the CPU (psr) of every thread of the run's processes is logged.
# Stop rule: a correctness failure stops the session (the PC analysis decides
# correctness; here: a failed md5 gate, a thread off its core, or a script exit
# code other than 0/1); a crash may be re-run once at the end; hard limit 120 min.
source /etc/profile.d/pynq_venv.sh
source /etc/profile.d/xrt_setup.sh
BASE=/home/xilinx/jupyter_notebooks
X5="$BASE/x5"
cd "$X5" || { echo "no $X5"; echo "EXIT 1"; exit 1; }

declare -A SCRIPT FILES
SCRIPT[e5]=e5_timing.py
SCRIPT[x1a]=x1a_lean.py
SCRIPT[x1b]=x1b_kacc.py
SCRIPT[e7]=e7_cpu.py
COMMON="e4_data.npz e3d_mlp.py e5_timing.py golden_model.py quantize.py data.py"
FILES[e5]="accel.bit accel.hwh $COMMON"
FILES[x1a]="accel.bit accel.hwh $COMMON x1a_lean.py"
FILES[x1b]="accel.bit accel.hwh $COMMON x1a_lean.py x1b_kacc.py"
FILES[e7]="$COMMON mlp_float32.npz mlp_int8.npz e7_cpu.py e7_cpu/build.sh e7_cpu/e7_main.c e7_cpu/mlp.h e7_cpu/mlp_plain.c e7_cpu/mlp_neon.c e7_cpu/e7_mlp e7_cpu/build_log.txt"

ORDER="e5:1:0 e5:1:1 x1a:1:0 x1a:1:1 x1b:1:0 x1b:1:1 e7:1:0 e7:1:1 \
e5:2:1 e5:2:0 x1a:2:1 x1a:2:0 x1b:2:1 x1b:2:0 e7:2:1 e7:2:0"

echo "== X5 session start $(date -u '+%Y-%m-%d %H:%M:%S') UTC"
echo "uptime: $(uptime)"
echo "kernel: $(uname -r)  cpus online: $(cat /sys/devices/system/cpu/online)"
deadline=$(( $(date +%s) + 120 * 60 ))
rc_all=0
crashed=""

prepare() {  # item round core -> folder
    local item=$1 dir="$X5/${1}_r${2}_c${3}"
    mkdir -p "$dir/e7_cpu"
    for f in ${FILES[$item]}; do cp -p "$BASE/$item/$f" "$dir/$f" || return 1; done
    # md5 gate: every file listed for this item in the manifest
    local bad=0
    while read -r sum it f; do
        [ "$it" = "$item" ] || continue
        got=$(md5sum "$dir/$f" | cut -d' ' -f1)
        if [ "$got" != "$sum" ]; then echo "MD5 FAIL $item/$f $got != $sum"; bad=1; fi
    done < "$X5/x5_manifest.txt"
    [ $bad -eq 0 ] && echo "md5 gate PASS ($(grep -c " $item " "$X5/x5_manifest.txt") files)"
    return $bad
}

run_one() {  # item round core
    local item=$1 r=$2 c=$3 dir="$X5/${1}_r${2}_c${3}" tag="${1}_r${2}_c${3}"
    echo "== run $tag start $(date -u '+%H:%M:%S') loadavg $(cut -d' ' -f1-3 /proc/loadavg)"
    ps -eo pid,psr,pcpu,comm --sort=-pcpu | head -6 | sed 's/^/   top: /'
    prepare "$item" "$r" "$c" || { echo "STOP: md5 gate failed for $tag"; return 3; }
    cd "$dir"
    taskset -c "$c" python3 "${SCRIPT[$item]}" > "${tag}.txt" 2>&1 &
    local pid=$!
    sleep 1
    echo "   pid $pid, $(taskset -p $pid)"
    : > "psr_${tag}.txt"
    while kill -0 "$pid" 2>/dev/null; do
        # every thread of the python process and of its direct children
        ps -eLo pid=,ppid=,psr=,comm= | awk -v p="$pid" -v t="$(date +%s)" \
            '$1==p || $2==p {print t, $1, $2, $3, $4}' >> "psr_${tag}.txt"
        sleep 2
    done
    wait "$pid"
    local rc=$?
    echo "EXIT $rc" >> "${tag}.txt"
    local n=$(wc -l < "psr_${tag}.txt")
    local off=$(awk -v c="$c" '$4!=c' "psr_${tag}.txt" | wc -l)
    echo "   psr samples $n, off core $c: $off"
    echo "   $(grep -E '^RESULT' "${tag}.txt")  exit $rc  end $(date -u '+%H:%M:%S')"
    cd "$X5"
    if [ "$off" -ne 0 ]; then echo "STOP: thread off its pinned core in $tag"; return 3; fi
    if [ "$rc" -ne 0 ] && [ "$rc" -ne 1 ]; then return 2; fi
    return 0
}

for spec in $ORDER; do
    IFS=: read -r item r c <<< "$spec"
    if [ "$(date +%s)" -ge "$deadline" ]; then echo "STOP: hard limit before $spec"; rc_all=5; break; fi
    run_one "$item" "$r" "$c"; rc=$?
    if [ $rc -eq 3 ]; then rc_all=3; break; fi
    if [ $rc -eq 2 ]; then
        if [ -n "$crashed" ]; then echo "STOP: second crash ($spec)"; rc_all=4; break; fi
        crashed="$spec"; echo "crash in $spec: one re-run allowed at the end"
    fi
    sleep 30
done
if [ -n "$crashed" ] && [ $rc_all -eq 0 ]; then
    IFS=: read -r item r c <<< "$crashed"
    mv "$X5/${item}_r${r}_c${c}" "$X5/${item}_r${r}_c${c}_crashed"
    run_one "$item" "$r" "$c"; rc=$?
    [ $rc -ne 0 ] && rc_all=4
fi
echo "== X5 session end $(date -u '+%Y-%m-%d %H:%M:%S') UTC"
chown -R xilinx:xilinx "$X5" 2>/dev/null
echo "EXIT $rc_all"
exit $rc_all
