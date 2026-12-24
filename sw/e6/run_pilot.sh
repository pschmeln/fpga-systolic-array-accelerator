#!/bin/bash
# E6 pilot 2. In a terminal on the board (Jupyter: New > Terminal):
#   sudo bash ~xilinx/jupyter_notebooks/e6/run_pilot.sh
# It starts the pilot in the background and returns, so the browser tab can be closed.
# Log: pilot_log.txt, last line "EXIT <status>".
if [ "$1" != "--child" ]; then
    d="$(cd "$(dirname "$0")" && pwd)"
    log="$d/pilot_log${1:+_$1}.txt"
    if pgrep -f "e6_pilot.py|e6_power.py|e6_idle.py" > /dev/null; then
        echo "STOP: a pilot, idle test or session is running already. Nothing started."; exit 1
    fi
    if [ -e "$d/out_pilot" ] && [ "$1" != "short" ]; then
        if grep -q "^RESULT: PASS" "$log" 2>/dev/null; then
            echo "STOP: the pilot has already finished once ($d/out_pilot). Nothing started."; exit 1
        fi
        t=$(date +%H%M%S)                 # an attempt that broke off is kept, renamed
        mv "$d/out_pilot" "$d/out_pilot_broken_$t"; mv "$log" "$d/pilot_log_broken_$t.txt"
        echo "an earlier attempt that did not finish was kept as out_pilot_broken_$t"
    fi
    nohup setsid bash "$d/run_pilot.sh" --child "$@" > "$log" 2>&1 < /dev/null &
    for i in $(seq 60); do                # up to 60 s: until it waits for the display
        sleep 1; grep -qE "Start the display|recording|own job|^EXIT" "$log" && break
    done
    cat "$log"
    echo "--- started in the background; the rest goes to $log"
    exit 0
fi
shift
. "$(dirname "$0")/build_e6.sh"
python3 e6_pilot.py "$@"
rc=$?
chown -R xilinx:xilinx . 2>/dev/null
echo "EXIT $rc"
exit $rc
