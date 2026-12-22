#!/bin/bash
# usage (as root, from the X4 folder on the board):
#   bash x4_chost/run_x4.sh <logname> [reverse] [quick]
# Builds the C host driver (x4_chost/build.sh), then runs x4_chost.py, which runs every
# pre-run gate, the standalone E7 binary before and after (addendum E1), the timing run
# and the 10,000-image runs. The log ends with the script's real exit status.
# "reverse" = addendum R1 (mode order reversed; run it from a fresh folder).
source /etc/profile.d/pynq_venv.sh
source /etc/profile.d/xrt_setup.sh
cd "$(dirname "$0")/.."
(cd x4_chost && ./build.sh > build_log.txt 2>&1) || { echo "BUILD FAILED, see x4_chost/build_log.txt" > "$1"; echo "EXIT 1" >> "$1"; exit 1; }
python3 x4_chost.py $2 $3 > "$1" 2>&1
rc=$?
echo "EXIT $rc" >> "$1"
chown -R xilinx:xilinx . 2>/dev/null
exit $rc
