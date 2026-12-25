#!/bin/bash
# usage (as root, from the N4 folder on the board, detached):
#   nohup bash n4_overlap/run_n4.sh > n4_study_log.txt 2>&1 &
# Builds the frozen library, runs the gates, then 4 sessions of n4_run.py (S1..S4), 30 s
# apart. A correctness failure (exit 3) stops everything; one crash may be re-run as S5.
source /etc/profile.d/pynq_venv.sh
source /etc/profile.d/xrt_setup.sh
cd "$(dirname "$0")/.."
echo "== N4 start $(date -u '+%Y-%m-%d %H:%M:%S') UTC, uptime: $(uptime)"
echo "== boot id $(md5sum < /proc/sys/kernel/random/boot_id | cut -c1-8) (hash)"
echo "== timed jobs:"; systemctl list-timers --no-pager | cut -c1-105
bash n4_overlap/build.sh final > n4_build_log.txt 2>&1 || { echo "BUILD FAILED"; echo "EXIT 1"; exit 1; }
grep -E "^built libn4|^G5|BUILD OK" n4_build_log.txt
python3 n4_run.py gates > n4_gates.txt 2>&1; rc=$?
echo "== gates EXIT $rc"; [ $rc -eq 0 ] || { echo "EXIT $rc"; exit $rc; }
deadline=$(( $(date +%s) + 150 * 60 ))
crashes=0; rc_all=0
for s in S1 S2 S3 S4 S5; do
    [ "$s" = S5 ] && [ $crashes -ne 1 ] && break
    sleep 30
    echo "== session $s start $(date -u '+%H:%M:%S')"
    python3 n4_run.py session "$s" "$deadline" > "n4_$s.txt" 2>&1; rc=$?
    echo "== session $s EXIT $rc $(date -u '+%H:%M:%S')"
    [ $rc -eq 3 ] && { echo "STOP: correctness failure"; rc_all=3; break; }
    if [ $rc -ne 0 ]; then
        crashes=$((crashes + 1))
        [ $crashes -ge 2 ] && { echo "STOP: second crash"; rc_all=4; break; }
    fi
done
echo "== jobs that ran meanwhile:"; systemctl list-timers --no-pager | cut -c1-105
echo "== N4 end $(date -u '+%Y-%m-%d %H:%M:%S') UTC"
echo "EXIT $rc_all"
exit $rc_all
