#!/bin/bash
# build.sh -- N2: compile the zero-skipping NEON library ON THE BOARD, E7's flags.
#   ./build.sh v1v2     development round 1: V1, V2 (each with layer 2 dense / skipping)
#   ./build.sh v3 <W>   development round 2: image blocking on the better W (16 or 32)
#   ./build.sh final    the frozen kernel (FINAL below) and its four broken copies
set -u
cd "$(dirname "$0")"
CC=${CC:-gcc}
COMMON="-O3 -mcpu=cortex-a9 -mtune=cortex-a9 -mfpu=neon -mfloat-abi=hard -std=gnu11 -Wall -Wextra"
FINAL="-DN2_W=32 -DN2_G=1 -DN2_L2SKIP=0"        # frozen Dec 25: V2, chosen by n2_dev.py on training images
one() {  # name defines
    $CC $COMMON -fPIC -shared $2 -o "lib_$1.so" n2_skip.c -lpthread || { echo "BUILD FAIL $1"; exit 1; }
    echo "built lib_$1.so  $2  md5 $(md5sum "lib_$1.so" | cut -d' ' -f1)"
}
echo "== $(date -u '+%Y-%m-%d %H:%M:%S') UTC  $($CC --version | head -1)"
echo "== flags: $COMMON -fPIC -shared   (COMMON identical to sw/e7_cpu/build.sh)"
for f in n2_skip.c build.sh ../e7_cpu/mlp_neon.c ../e7_cpu/mlp.h; do
    echo "source $(tr -d '\r' < "$f" | md5sum | cut -d' ' -f1)  $f"
done
case ${1:-} in
v1v2)
    for s in 0 1; do
        one "v1_l2$s" "-DN2_W=16 -DN2_G=1 -DN2_L2SKIP=$s"
        one "v2_l2$s" "-DN2_W=32 -DN2_G=1 -DN2_L2SKIP=$s"
    done ;;
v3)
    for g in 8 16 32; do for s in 0 1; do
        one "v3g${g}_l2$s" "-DN2_W=$2 -DN2_G=$g -DN2_L2SKIP=$s"
    done; done ;;
final)
    one n2 "$FINAL"
    for m in 1 2 3 4; do one "mut$m" "$FINAL -DN2_MUT=$m"; done
    objdump -d --no-show-raw-insn lib_n2.so > lib_n2.dis
    awk '$2 == "<forward_skip>:" {p=1; next} /^$/ {p=0} p' lib_n2.dis > dis_forward_skip.txt
    echo "forward_skip: $(grep -cE '\sv(mull|mlal|addw)\.(s8|s16)\s' dis_forward_skip.txt) NEON multiply/accumulate instructions" ;;
*) echo "usage: build.sh v1v2 | v3 <W> | final"; exit 2 ;;
esac
echo "BUILD OK"
