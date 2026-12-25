#!/bin/bash
# build.sh -- N4: one library with all four programs, built ON THE BOARD with E7's flags.
#   ./build.sh dev      development: both shared-object versions, both chunk sizes
#   ./build.sh final    the frozen library (FINAL below), its broken copies m1-m5 and m7,
#                       and the build without barriers (recorded only)
# n4_shared.c is compiled ONCE per library; n4_host.c, n4_dense.c and n4_skip.c call it.
set -u
cd "$(dirname "$0")"
CC=${CC:-gcc}
COMMON="-O3 -mcpu=cortex-a9 -mtune=cortex-a9 -mfpu=neon -mfloat-abi=hard -std=gnu11 -Wall -Wextra"
FINAL_SH=1; FINAL_CHUNK=784
lib() {  # name SH_V CHUNK extra-defines-for-the-host
    local t="obj_$1"; mkdir -p "$t"
    $CC $COMMON -fPIC -DSH_V=$2 -c n4_shared.c -o "$t/shared.o" \
    && $CC $COMMON -fPIC -I../e7_cpu -c n4_dense.c -o "$t/dense.o" \
    && $CC $COMMON -fPIC -c n4_skip.c -o "$t/skip.o" \
    && $CC $COMMON -fPIC -I../e7_cpu -DN4_CHUNK=$3 ${4:-} -c n4_host.c -o "$t/host.o" \
    && $CC $COMMON -shared -o "$1.so" "$t/shared.o" "$t/dense.o" "$t/skip.o" "$t/host.o" -lpthread \
    || { echo "BUILD FAIL $1"; exit 1; }
    echo "built $1.so  SH_V=$2 CHUNK=$3 ${4:-}  md5 $(md5sum "$1.so" | cut -d' ' -f1)  shared.o $(md5sum "$t/shared.o" | cut -d' ' -f1)"
}
echo "== $(date -u '+%Y-%m-%d %H:%M:%S') UTC  $($CC --version | head -1)"
echo "== flags: $COMMON -fPIC -shared   (COMMON identical to sw/e7_cpu/build.sh)"
for f in n4_shared.c n4_shared.h n4_host.c n4_dense.c n4_skip.c build.sh callgraph.py ../x4_chost/x4_host.c \
         ../n2_skip/n2_skip.c ../e7_cpu/mlp_neon.c ../e7_cpu/mlp.h; do
    echo "source $(tr -d '\r' < "$f" | md5sum | cut -d' ' -f1)  $f"
done
case ${1:-} in
dev)
    lib dev_sh1 1 784
    lib dev_sh2 2 784
    lib dev_sh1_c112 1 112
    lib dev_sh2_c112 2 112
    for v in 1 2; do
        objdump -d --no-show-raw-insn dev_sh$v.so > dev_sh$v.dis
        awk '$2 == "<sh_quantize>:" {p=1; next} /^$/ {p=0} p' dev_sh$v.dis > dis_quantize_v$v.txt
    done ;;
final)
    lib libn4 $FINAL_SH $FINAL_CHUNK
    for m in 1 2 3 4 5 7; do lib n4_mut$m $FINAL_SH $FINAL_CHUNK -DN4_MUT=$m; done
    lib n4_nobar $FINAL_SH $FINAL_CHUNK -DX4_NO_BARRIER
    objdump -d --no-show-raw-insn libn4.so > libn4.dis
    python3 callgraph.py libn4.dis || { echo "BUILD FAIL G5"; exit 1; } ;;
*) echo "usage: build.sh dev | final"; exit 2 ;;
esac
echo "BUILD OK"
