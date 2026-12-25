#!/bin/bash
# N3 in the second boot (results/n3/prediction_2026-12-25.txt, section 6). RUN ONCE, as root,
# detached, in the SAME boot as sw/n4_overlap/run_boot2.sh and only after that has ended:
#   cd ~xilinx/jupyter_notebooks/n3
#   nohup bash n3_split/run_n3_boot2.sh > n3_boot2_log.txt 2>&1 &
# Gates and one session (tag B2) in the new folder ../n3_b2, with the frozen code and the
# first boot's binaries. Nothing existing is changed or deleted; this script never reboots.
# Analysis on the PC:  python python/n3_analyze.py results/n3/boot2 B2
FIRST_BOOT="b2957b84"          # hash of the boot in which N2, N4 and N3 S1-S4 were measured
source /etc/profile.d/pynq_venv.sh
source /etc/profile.d/xrt_setup.sh
cd "$(dirname "$0")/../.." || exit 2
b=$(md5sum < /proc/sys/kernel/random/boot_id | cut -c1-8)
echo "== N3 boot2 start $(date -u '+%Y-%m-%d %H:%M:%S') UTC, boot id $b (hash), $(uptime)"
[ "$b" = "$FIRST_BOOT" ] && { echo "REFUSED: same boot as the first measurement"; exit 2; }
grep -q "^== boot2 start .*boot id $b " n4/n4_boot2_log.txt 2>/dev/null \
    || { echo "REFUSED: run_boot2.sh has not been started in this boot"; exit 2; }
grep -q "^== boot2 end" n4/n4_boot2_log.txt || { echo "REFUSED: run_boot2.sh has not ended"; exit 2; }
[ -e n3_b2 ] && { echo "REFUSED: n3_b2 exists, this was already run"; exit 2; }
echo "== timed jobs:"; systemctl list-timers --no-pager | cut -c1-105
mkdir n3_b2 && cp n3/*.py n3/n?_manifest.txt n3/n2_refs.csv n3/accel.bit n3/accel.hwh n3/e4_data.npz n3/libx4.so n3_b2/ \
    && cp -r n3/n3_split n3/n4_overlap n3/n2_skip n3/x4_chost n3/e7_cpu n3_b2/ || { echo "COPY FAILED"; exit 2; }
cd n3_b2 || exit 2
python3 n3_run.py gates > n3_gates.txt 2>&1; rc=$?
echo "== gates EXIT $rc $(date -u '+%H:%M:%S')"
if [ $rc -eq 0 ]; then
    sleep 30
    python3 n3_run.py session B2 $(( $(date +%s) + 3600 )) > n3_B2.txt 2>&1; rc=$?
    echo "== session B2 EXIT $rc $(date -u '+%H:%M:%S')"
fi
echo "== jobs that ran meanwhile:"; systemctl list-timers --no-pager | cut -c1-105
echo "== N3 boot2 end $(date -u '+%Y-%m-%d %H:%M:%S') UTC"
echo "EXIT $rc"
exit $rc
