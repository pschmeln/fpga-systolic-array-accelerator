#!/bin/bash
# E6 idle test (after pilot 2, its own video). In a terminal on the board (Jupyter: New > Terminal):
#   sudo bash ~xilinx/jupyter_notebooks/e6/run_idle.sh
# It starts the test in the background and returns, so the browser tab can be closed.
# Log: idle_log.txt, last line "EXIT <status>".
if [ "$1" != "--child" ]; then
    d="$(cd "$(dirname "$0")" && pwd)"
    log="$d/idle_log${1:+_$1}.txt"
    if pgrep -f "e6_pilot.py|e6_power.py|e6_idle.py" > /dev/null; then
        echo "STOP: a pilot, idle test or session is running already. Nothing started."; exit 1
    fi
    if [ -e "$d/out_idle" ] && [ "$1" != "short" ]; then
        if grep -q "^RESULT: PASS" "$log" 2>/dev/null; then
            echo "STOP: the idle test has already finished once ($d/out_idle). Nothing started."; exit 1
        fi
        t=$(date +%H%M%S)                 # an attempt that broke off is kept, renamed
        mv "$d/out_idle" "$d/out_idle_broken_$t"; mv "$log" "$d/idle_log_broken_$t.txt"
        echo "an earlier attempt that did not finish was kept as out_idle_broken_$t"
    fi
    nohup setsid bash "$d/run_idle.sh" --child "$@" > "$log" 2>&1 < /dev/null &
    for i in $(seq 60); do                # up to 60 s: until it waits for the display
        sleep 1; grep -qE "Start the display|recording|own job|^EXIT" "$log" && break
    done
    cat "$log"
    echo "--- started in the background; the rest goes to $log"
    exit 0
fi
shift
. "$(dirname "$0")/build_e6.sh"
python3 e6_idle.py "$@"
rc=$?
chown -R xilinx:xilinx . 2>/dev/null
echo "EXIT $rc"
exit $rc
