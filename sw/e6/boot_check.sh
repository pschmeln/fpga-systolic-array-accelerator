#!/bin/bash
# Per-boot check of the core-1 effect found in results/x4v (one boot): the unchanged E7
# program pinned to core 0, core 1, core 1, core 0, and the kernel's cache messages.
# Changes nothing on the board; writes boot_check_<uptime>.txt here and scratch in /tmp.
#   sudo bash ~xilinx/jupyter_notebooks/e6/boot_check.sh      (about 3-4 min)
cd "$(dirname "$0")" || exit 1
E7=../e7
out="boot_check_up$(cut -d. -f1 /proc/uptime)s.txt"
{
    echo "date $(date -u '+%Y-%m-%d %H:%M:%S') UTC   uptime $(uptime)"
    echo "e7_mlp md5 $(md5sum < $E7/e7_cpu/e7_mlp)"
    echo "== dmesg (cache controller, errata, CPU start)"
    dmesg | grep -i -E "l2c|l2x0|errat|smp:|CPU[01]"
    rc_all=0
    for c in 0 1 1 0; do
        mkdir -p /tmp/e6_boot_$c
        echo "== taskset -c $c e7_mlp"
        taskset -c $c $E7/e7_cpu/e7_mlp $E7/e7_data /tmp/e6_boot_$c > /tmp/e6_boot.txt 2>&1
        rc=$?; [ $rc -ne 0 ] && rc_all=$rc
        grep -E "^(REP|CHECK10K) .*neon" /tmp/e6_boot.txt | grep -v neon_timed
        grep -E "^DONE" /tmp/e6_boot.txt; echo "exit $rc"
        grep "^REP 1000,neon," /tmp/e6_boot.txt | awk -F, -v c=$c '$4==0 {print $7}' | sort -n \
            | awk -v c=$c '{v[NR]=$1} END {print "core " c ": NEON M=1000 median " v[int((NR+1)/2)] " ms/image"}'
    done
    echo "EXIT $rc_all"
} > "$out" 2>&1
grep -E "^core|^EXIT" "$out"
chown xilinx:xilinx "$out"
echo "saved: $out"
