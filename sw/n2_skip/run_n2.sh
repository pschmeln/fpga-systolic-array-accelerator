#!/bin/bash
# usage (as root, from the N2 folder on the board, detached):
#   nohup bash n2_skip/run_n2.sh > n2_study_log.txt 2>&1 &
# Builds the frozen kernel, runs the gates, then 4 sessions of n2_run.py (S1..S4), 30 s
# apart. A correctness failure (exit 3) stops everything; one crash may be re-run as S5.
source /etc/profile.d/pynq_venv.sh
source /etc/profile.d/xrt_setup.sh
cd "$(dirname "$0")/.."
echo "== N2 start $(date -u '+%Y-%m-%d %H:%M:%S') UTC, uptime: $(uptime)"
echo "== boot id $(cat /proc/sys/kernel/random/boot_id | md5sum | cut -c1-8) (hash)"
echo "== timed jobs:"; systemctl list-timers --no-pager | cut -c1-105
(bash n2_skip/build.sh final > n2_build_log.txt 2>&1) || { echo "BUILD FAILED"; echo "EXIT 1"; exit 1; }
grep -E "^built|BUILD OK|forward_skip" n2_build_log.txt
python3 n2_run.py gates > n2_gates.txt 2>&1; rc=$?
echo "== gates EXIT $rc"; [ $rc -eq 0 ] || { echo "EXIT $rc"; exit $rc; }
deadline=$(( $(date +%s) + 150 * 60 ))
crashes=0; rc_all=0
for s in S1 S2 S3 S4 S5; do
    [ "$s" = S5 ] && [ $crashes -ne 1 ] && break
    sleep 30
    echo "== session $s start $(date -u '+%H:%M:%S')"
    python3 n2_run.py session "$s" "$deadline" > "n2_$s.txt" 2>&1; rc=$?
    echo "== session $s EXIT $rc $(date -u '+%H:%M:%S')"
    [ $rc -eq 3 ] && { echo "STOP: correctness failure"; rc_all=3; break; }
    if [ $rc -ne 0 ]; then
        crashes=$((crashes + 1))
        [ $crashes -ge 2 ] && { echo "STOP: second crash"; rc_all=4; break; }
    fi
done
echo "== jobs that ran meanwhile:"; systemctl list-timers --no-pager | cut -c1-105
echo "== N2 end $(date -u '+%Y-%m-%d %H:%M:%S') UTC"
echo "EXIT $rc_all"
exit $rc_all
