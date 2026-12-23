#!/bin/bash
# E6 main session or dry run, as root in the board folder:
#   sudo bash run_e6.sh dry        shortened slots, no meter, correctness only
#   sudo bash run_e6.sh main       the measurement; needs e6_params.json (written from the
#                                  committed method addendum) and the PC display
# Starts in the background. Log: e6_log_<mode>.txt, last line "EXIT <status>".
case "$1" in
    dry|main)
        d="$(cd "$(dirname "$0")" && pwd)"
        [ -e "$d/out_$1" ] && { echo "STOP: $d/out_$1 exists; nothing started."; exit 1; }
        nohup setsid bash "$d/run_e6.sh" --child "$1" > "$d/e6_log_$1.txt" 2>&1 < /dev/null &
        echo "started; log $d/e6_log_$1.txt"; exit 0;;
    --child) ;;
    *) echo "usage: run_e6.sh dry|main"; exit 2;;
esac
. "$(dirname "$0")/build_e6.sh"
echo "== E6 $2 start $(date -u '+%Y-%m-%d %H:%M:%S') UTC  $(uptime)"
python3 e6_power.py "$2"
rc=$?
chown -R xilinx:xilinx . 2>/dev/null
echo "== end $(date -u '+%Y-%m-%d %H:%M:%S') UTC"
echo "EXIT $rc"
exit $rc
