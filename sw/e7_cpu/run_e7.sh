#!/bin/bash
# usage (as root, from the e7 folder on the board): e7_cpu/run_e7.sh <logname> [quick]
# Builds the C baseline, then runs e7_cpu.py; the log ends with the script's real exit status.
source /etc/profile.d/pynq_venv.sh
source /etc/profile.d/xrt_setup.sh
cd /home/xilinx/jupyter_notebooks/e7
(cd e7_cpu && ./build.sh > build_log.txt 2>&1) || { echo "BUILD FAILED, see e7_cpu/build_log.txt" > "$1"; exit 1; }
python3 e7_cpu.py $2 > "$1" 2>&1
rc=$?
echo "EXIT $rc" >> "$1"
chown -R xilinx:xilinx "$1" e7_*.csv e7_env.txt e7_c_stdout.txt e7_out e7_data e7_cpu 2>/dev/null
exit $rc
