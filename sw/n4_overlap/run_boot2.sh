#!/bin/bash
# Second boot (results/n4/prediction_2026-12-25.txt, section 6). RUN ONCE, only after the
# operator has allowed and made a reboot, at least 10 min after it, as root, detached:
#   cd ~xilinx/jupyter_notebooks/n4
#   nohup bash n4_overlap/run_boot2.sh > n4_boot2_log.txt 2>&1 &
# One N4 session and one repeat of N2 (gates, one session, all images), frozen code, in the
# new folders ../n4_b2 and ../n2_b2. Nothing existing is changed or deleted. This script
# never reboots. Analysis on the PC:
#   python python/n4_analyze.py results/n4/boot2 B2
#   python python/n2_analyze.py results/n4/boot2 B2
FIRST_BOOT="b2957b84"          # hash of the boot in which N2 and N4 S1-S4 were measured
source /etc/profile.d/pynq_venv.sh
source /etc/profile.d/xrt_setup.sh
cd "$(dirname "$0")/../.." || exit 2
b=$(md5sum < /proc/sys/kernel/random/boot_id | cut -c1-8)
up=$(cut -d. -f1 /proc/uptime)
echo "== boot2 start $(date -u '+%Y-%m-%d %H:%M:%S') UTC, boot id $b (hash), up $up s"
[ "$b" = "$FIRST_BOOT" ] && { echo "REFUSED: same boot as the first measurement"; exit 2; }
[ "$up" -lt 600 ] && { echo "REFUSED: up less than 10 minutes"; exit 2; }
[ -e n4_b2 ] || [ -e n2_b2 ] && { echo "REFUSED: n4_b2 or n2_b2 exists, the second boot was already run"; exit 2; }
mkdir n4_b2 n4_b2/n2_skip n2_b2 || exit 2
cp n4/*.py n4/accel.bit n4/accel.hwh n4/e4_data.npz n4/libx4.so n4/n2_refs.csv n4/n4_manifest.txt n4_b2/
cp -r n4/e7_cpu n4/x4_chost n4_b2/
cp n4/n2_skip/n2_skip.c n4/n2_skip/lib_n2.so n4_b2/n2_skip/
mkdir n4_b2/n4_overlap; cp n4/n4_overlap/*.c n4/n4_overlap/*.h n4/n4_overlap/*.sh n4/n4_overlap/*.py n4_b2/n4_overlap/
cp n2/*.py n2/accel.bit n2/accel.hwh n2/e4_data.npz n2/libx4.so n2/n2_refs.csv n2/n2_manifest.txt n2_b2/
cp -r n2/e7_cpu n2_b2/; mkdir n2_b2/n2_skip; cp n2/n2_skip/*.c n2/n2_skip/*.sh n2_b2/n2_skip/
rc_all=0
step() {  # folder logfile command...
    local dir=$1 log=$2; shift 2
    (cd "$dir" && "$@" > "$log" 2>&1); local rc=$?
    echo "== $dir $* : EXIT $rc $(date -u '+%H:%M:%S')"
    [ $rc -ne 0 ] && rc_all=$rc
    return $rc
}
step n4_b2 n4_build_log.txt bash n4_overlap/build.sh final \
    && step n4_b2 n4_gates.txt python3 n4_run.py gates && sleep 30 \
    && step n4_b2 n4_B2.txt python3 n4_run.py session B2 $(( $(date +%s) + 3600 ))
sleep 30
step n2_b2 n2_build_log.txt bash n2_skip/build.sh final \
    && step n2_b2 n2_gates.txt python3 n2_run.py gates && sleep 30 \
    && step n2_b2 n2_B2.txt python3 n2_run.py session B2 $(( $(date +%s) + 3600 )) && sleep 30 \
    && step n2_b2 n2_full.txt python3 n2_full.py
echo "== boot2 end $(date -u '+%Y-%m-%d %H:%M:%S') UTC"
echo "EXIT $rc_all"
exit $rc_all
