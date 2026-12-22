#!/bin/bash
# usage (as root, from the X4v folder on the board, detached):
#   nohup bash x4_chost/run_x4v.sh > x4v_study_log.txt 2>&1 &
# X4v (results/x4v/prediction_2026-12-22.txt): builds libx4.so with the unchanged
# build.sh (its md5 must equal the X4 record's) and x4v_load, then runs exactly 4
# sessions (S1..S4) of x4v_variance.py back to back, 60 s idle between them.
# Stop rule: a correctness failure (exit 3) stops the study; a crash (other non-zero
# exit) may be re-run once as S5, a second crash stops the study; hard limit 75 min.
source /etc/profile.d/pynq_venv.sh
source /etc/profile.d/xrt_setup.sh
cd "$(dirname "$0")/.."
echo "== X4v study start $(date -u '+%Y-%m-%d %H:%M:%S') UTC, uptime: $(uptime)"
(cd x4_chost && ./build.sh > build_log.txt 2>&1) || { echo "BUILD FAILED"; echo "EXIT 1"; exit 1; }
grep -E "^== built|F2 |O1 |BUILD OK" x4_chost/build_log.txt
gcc -O2 -Wall -Wextra -o x4_chost/x4v_load x4_chost/x4v_load.c || { echo "LOAD BUILD FAILED"; echo "EXIT 1"; exit 1; }
echo "== built x4v_load md5 $(md5sum x4_chost/x4v_load | cut -d' ' -f1)"
deadline=$(( $(date +%s) + 75 * 60 ))
rerun=0
rc_all=0
for s in S1 S2 S3 S4 S5; do
    if [ "$s" = S5 ] && [ "$rerun" -ne 1 ]; then break; fi
    if [ "$(date +%s)" -ge "$deadline" ]; then echo "STOP: hard limit before $s"; rc_all=5; break; fi
    echo "== session $s start $(date -u '+%H:%M:%S')"
    python3 x4v_variance.py "$s" "$deadline" > "x4v_$s.txt" 2>&1
    rc=$?
    echo "== session $s EXIT $rc $(date -u '+%H:%M:%S')"
    if [ "$rc" -eq 3 ]; then echo "STOP: correctness failure in $s"; rc_all=3; break; fi
    if [ "$rc" -ne 0 ]; then
        rerun=$((rerun + 1))
        if [ "$rerun" -ge 2 ]; then echo "STOP: second crash"; rc_all=4; break; fi
        echo "crash in $s: one re-run allowed (S5)"
    fi
    if [ "$s" != S4 ] || [ "$rerun" -eq 1 ]; then sleep 60; fi
done
echo "== X4v study end $(date -u '+%Y-%m-%d %H:%M:%S') UTC"
chown -R xilinx:xilinx . 2>/dev/null
echo "EXIT $rc_all"
exit $rc_all
