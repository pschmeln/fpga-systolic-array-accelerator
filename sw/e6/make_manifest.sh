#!/bin/bash
# PC, WSL or Git Bash: md5 of every source file as it is copied to the board (LF line ends)
cd "$(dirname "$0")/../.." || exit 1
{
  echo "# E6 board folder: md5 file (written by sw/e6/make_manifest.sh)"
  for f in sw/e6/{e6_power.py,e6_plan.py,e6_pilot.py,e6_idle.py,e6_status.py,e6_glue.c,e6_load.c,build_e6.sh,run_e6.sh,run_pilot.sh,run_idle.sh,boot_check.sh} \
      sw/{x4_chost.py,x4_layout.py,x1b_kacc.py,x1a_lean.py,e5_timing.py,e3d_mlp.py} \
      python/{golden_model.py,quantize.py,data.py}; do
    echo "$(tr -d '\r' < "$f" | md5sum | cut -d' ' -f1) $(basename "$f")"
  done
  echo "eddd32fd24a1b5daf4fc7efd78a78448 x4_chost/libx4.so"
  echo "20d93ac98d352da65bd3ee6f1414b4ca accel.bit"
  echo "ff77ea8c1c62defb075803fea6b5e993 accel.hwh"
  echo "a257f2262d5fa19b6528a272e272e4b5 e4_data.npz"
} > sw/e6/e6_manifest.txt
