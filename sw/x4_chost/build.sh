#!/bin/bash
# build.sh -- X4: compile the C host driver ON THE BOARD with the image's own gcc,
# using E7's flags exactly (plus -fPIC -shared: it is a library that Python loads
# with ctypes, so the overlay and the DMA buffers stay managed by PYNQ).
#
#   cd ~/jupyter_notebooks/x4/x4_chost && ./build.sh > build_log.txt 2>&1
#
# Builds
#   libx4.so        x4_run / x4_calib / x4_time_job (the X4 host driver, x4_host.c)
#                   + e7_run: E7's forward_neon (../e7_cpu/mlp_neon.c, unchanged source,
#                   same flags as E7) with E7's batch split and timing, so the E7
#                   control runs in the same process and session
#   libx4_nobar.so  the same driver with both DSB barriers removed (-DX4_NO_BARRIER):
#                   negative control for addendum O2 only, never timed
#   hog             memory-bandwidth hog pinned to core 1 (addendum O2/O3)
# and checks, from the disassembly (results/x4/prediction_addendum_2026-12-22.txt):
#   F2  the X4 functions contain no call to forward_neon / e7_* and no vmull.s8 / vmlal.s8
#   O1  run_layer holds exactly one "dsb st" and one "dsb sy" (libx4.so), none in
#       libx4_nobar.so; the placement is shown in dis_run_layer.txt
set -u
cd "$(dirname "$0")"
CC=${CC:-gcc}
COMMON="-O3 -mcpu=cortex-a9 -mtune=cortex-a9 -mfpu=neon -mfloat-abi=hard -std=gnu11 -Wall -Wextra"
LIB="-fPIC -shared"
fail() { echo "BUILD FAIL: $*"; exit 1; }

echo "== date_utc $(date -u '+%Y-%m-%d %H:%M:%S')  host $(uname -m) $(uname -r)"
echo "== compiler"
$CC --version | head -1
echo "== flags"
echo "COMMON = $COMMON   (identical to sw/e7_cpu/build.sh)"
echo "LIB    = $LIB"
echo "x4_host.c, ../e7_cpu/mlp_neon.c: COMMON LIB -I../e7_cpu; link -lpthread"
echo "== sources (md5, as on the board; CR stripped: tr -d '\\r' | md5sum)"
for f in x4_host.c hog.c build.sh ../e7_cpu/mlp_neon.c ../e7_cpu/mlp.h; do
    echo "$(md5sum < "$f" | cut -d' ' -f1)  $(tr -d '\r' < "$f" | md5sum | cut -d' ' -f1)  $f"
done
rm -f ./*.o libx4.so libx4_nobar.so hog
$CC $COMMON $LIB -I../e7_cpu -c x4_host.c -o x4_host.o || fail x4_host
$CC $COMMON $LIB -I../e7_cpu -DX4_NO_BARRIER -c x4_host.c -o x4_host_nobar.o || fail x4_host_nobar
$CC $COMMON $LIB -I../e7_cpu -c ../e7_cpu/mlp_neon.c -o mlp_neon.o || fail mlp_neon
$CC $COMMON $LIB -o libx4.so x4_host.o mlp_neon.o -lpthread || fail link
$CC $COMMON $LIB -o libx4_nobar.so x4_host_nobar.o mlp_neon.o -lpthread || fail link_nobar
$CC $COMMON -o hog hog.c || fail hog
echo "== built libx4.so  md5 $(md5sum libx4.so | cut -d' ' -f1)"
echo "== built libx4_nobar.so  md5 $(md5sum libx4_nobar.so | cut -d' ' -f1)"
echo "== built hog  md5 $(md5sum hog | cut -d' ' -f1)"
echo "== exported functions"
nm -D --defined-only libx4.so | grep -E ' T (x4_|e7_run|forward_neon|now_ns)' | sed 's/^/  /'

objdump -d --no-show-raw-insn libx4.so > libx4.dis
objdump -d --no-show-raw-insn libx4_nobar.so > libx4_nobar.dis
fn() { awk -v F="<$2>:" '$2 == F {p=1; next} /^$/ {p=0} p' "$1"; }
fn libx4.dis forward_neon > dis_forward_neon.txt
fn libx4.dis run_layer > dis_run_layer.txt
echo "== NEON integer instructions in forward_neon (E7's kernel)"
echo "forward_neon: $(grep -cE '\sv(mull|mlal|mla|mul|addw|padal)\.(s8|s16|s32|i8|i16|i32)\s' dis_forward_neon.txt) NEON multiply/accumulate"

echo "== F2: no CPU matmul on the X4 path"
# every function defined in x4_host.c (nm of the object; static ones too), minus the E7 control
X4FN=$(nm x4_host.o | awk '$2 ~ /^[tT]$/ {print $3}' | grep -vE '^(e7_run|e7_worker|e7_batch)$' | sort)
f2=0
for f in $X4FN; do
    fn libx4.dis "$f" > /tmp/x4_fn.txt
    [ -s /tmp/x4_fn.txt ] || continue
    nb=$(grep -cE 'bl[x]?\s.*<(forward_neon|e7_run|e7_worker|e7_batch)' /tmp/x4_fn.txt)
    nm_=$(grep -cE '\sv(mull|mlal)\.s8\s' /tmp/x4_fn.txt)
    printf '  %-16s calls to forward_neon/e7_*: %d   vmull.s8/vmlal.s8: %d\n' "$f" "$nb" "$nm_"
    f2=$((f2 + nb + nm_))
done
[ "$f2" -eq 0 ] && echo "F2 PASS" || echo "F2 FAIL ($f2)"

echo "== O1: barriers in run_layer"
st=$(grep -cE '\sdsb\s+st' dis_run_layer.txt); sy=$(grep -cE '\sdsb\s+sy' dis_run_layer.txt)
fn libx4_nobar.dis run_layer > dis_run_layer_nobar.txt
nb=$(grep -cE '\sdsb' dis_run_layer_nobar.txt)
echo "  libx4.so run_layer: dsb st $st, dsb sy $sy (want 1 and 1); libx4_nobar.so run_layer: dsb $nb (want 0)"
echo "  every dsb in libx4.so, by function:"
awk '/^[0-9a-f]+ <.*>:$/ {f=$2} /\sdsb\s/ {print "    " f " " $1 " " $2 " " $3}' libx4.dis
grep -qE '^\s*[0-9a-f]+:\s+bl\s+[0-9a-f]+ <run_layer>' libx4.dis \
    && echo "  run_layer is called, not inlined: $(grep -cE 'bl\s+[0-9a-f]+ <run_layer>' libx4.dis) call sites" \
    || echo "  run_layer call sites: none found (inlined?)"
[ "$st" -eq 1 ] && [ "$sy" -eq 1 ] && [ "$nb" -eq 0 ] && echo "O1 PASS (counts; placement: see dis_run_layer.txt)" || echo "O1 FAIL"
echo "BUILD OK"
