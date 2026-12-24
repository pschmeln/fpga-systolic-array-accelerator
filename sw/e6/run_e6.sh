#!/bin/bash
# E6 main session or dry run. In a terminal on the board (Jupyter: New > Terminal):
#   sudo bash ~xilinx/jupyter_notebooks/e6/run_e6.sh dry     shortened slots, no meter,
#                                                            correctness only
#   sudo bash ~xilinx/jupyter_notebooks/e6/run_e6.sh main    the measurement; needs e6_params.json
#                                  (from the committed method addendum) and the PC display
#   ... run_e6.sh main nowait      does not wait for the image's own timed jobs
# Starts in the background and returns, so the browser tab can be closed.
# Log: e6_log_<mode>.txt, last line "EXIT <status>".
d="$(cd "$(dirname "$0")" && pwd)"
case "$1" in
    dry|main)
        log="$d/e6_log_$1.txt"
        if pgrep -f "e6_pilot.py|e6_power.py|e6_idle.py" > /dev/null; then
            echo "STOP: a pilot, idle test or session is running already. Nothing started."; exit 1
        fi
        if [ -e "$d/out_$1" ]; then
            if [ "$1" = dry ] || grep -q "^RESULT: PASS" "$log" 2>/dev/null; then
                echo "STOP: $d/out_$1 exists from a finished run. Nothing started."; exit 1
            fi
            # An attempt that never got a display, or that was cut off (no EXIT line), may be
            # repeated and is kept under another name. After any other error: not.
            if grep -q "^EXIT" "$log" 2>/dev/null && ! grep -q "no display connected" "$log"; then
                echo "STOP: the last attempt ended with an error. Do not repeat it; report it:"
                grep -E " FAIL |^EXIT" "$log"; exit 1
            fi
            t=$(date +%m%d_%H%M%S)
            mv "$d/out_$1" "$d/out_$1_broken_$t"; mv "$log" "$d/e6_log_$1_broken_$t.txt"
            echo "an earlier attempt that did not finish was kept as out_$1_broken_$t"
        fi
        nohup setsid bash "$d/run_e6.sh" --child "$@" > "$log" 2>&1 < /dev/null &
        if [ "$1" = main ]; then
            echo "loading and checking, about 2 minutes ..."
            for i in $(seq 240); do      # until it waits for the display, or for a job, or stopped
                sleep 1; grep -qE "Start the display|own job|^EXIT" "$log" && break
            done
            grep -E "md5 gate|MD5 FAIL|^parameters|^plan|e6_params|WAIT|FAIL|Error|^EXIT" "$log"
        fi
        echo "--- started in the background; log $log"; exit 0;;
    --child) shift;;
    *) echo "usage: run_e6.sh dry|main [nowait]"; exit 2;;
esac
. "$d/build_e6.sh"
echo "== E6 $* start $(date -u '+%Y-%m-%d %H:%M:%S') UTC  $(uptime)"
[ "$1" = main ] && echo "e6_params.json md5 $(md5sum < e6_params.json)"
python3 e6_power.py "$@"
rc=$?
chown -R xilinx:xilinx . 2>/dev/null
echo "== end $(date -u '+%Y-%m-%d %H:%M:%S') UTC"
echo "EXIT $rc"
exit $rc
