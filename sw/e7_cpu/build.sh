#!/bin/bash
# build.sh -- E7: compile the C baseline ON THE BOARD with the image's own gcc and
# record everything a reviewer asks for: compiler version, full flags, the
# vectorizer's report, and NEON instruction counts in each forward function.
#
#   cd ~/jupyter_notebooks/e7/e7_cpu && ./build.sh > build_log.txt 2>&1
#
# Three kernels, one binary (e7_mlp):
#   forward_scalar   mlp_plain.c, -O3, auto-vectorization OFF
#   forward_autovec  mlp_plain.c, -O3, NEON auto-vectorization (the same source)
#   forward_neon     mlp_neon.c,  -O3, hand-written NEON intrinsics
set -u
cd "$(dirname "$0")"
CC=${CC:-gcc}
COMMON="-O3 -mcpu=cortex-a9 -mtune=cortex-a9 -mfpu=neon -mfloat-abi=hard -std=gnu11 -Wall -Wextra"
NOVEC="-fno-tree-vectorize -fno-tree-slp-vectorize"
fail() { echo "BUILD FAIL: $*"; exit 1; }

echo "== date_utc $(date -u '+%Y-%m-%d %H:%M:%S')  host $(uname -m) $(uname -r)"
echo "== compiler"
$CC --version | head -1
$CC -v 2>&1 | grep -E '^(Target|Configured with|Thread model|gcc version)'
echo "== flags"
echo "COMMON  = $COMMON"
echo "scalar  = COMMON $NOVEC -DKNAME=scalar   (mlp_plain.c)"
echo "autovec = COMMON -DKNAME=autovec         (mlp_plain.c)"
echo "neon    = COMMON                         (mlp_neon.c, intrinsics)"
echo "main    = COMMON                         (e7_main.c); link -lm -lpthread"
echo "== target options gcc resolves from COMMON"
$CC $COMMON -Q --help=target 2>/dev/null | grep -E '^\s+-m(arch|cpu|tune|fpu|float-abi|neon|thumb|arm)[= ]' | sed 's/^ */  /'

rm -f *.o e7_mlp vec_*.txt
$CC $COMMON $NOVEC -DKNAME=scalar -fopt-info-vec-all=vec_scalar.txt -c mlp_plain.c -o plain_scalar.o || fail scalar
$CC $COMMON -DKNAME=autovec -fopt-info-vec-all=vec_autovec_all.txt -c mlp_plain.c -o plain_autovec.o \
    || fail autovec
grep 'optimized:' vec_autovec_all.txt > vec_autovec.txt
$CC $COMMON -fopt-info-vec-optimized=vec_neon.txt -c mlp_neon.c -o neon.o || fail neon
$CC $COMMON -c e7_main.c -o main.o || fail main
$CC $COMMON -o e7_mlp main.o plain_scalar.o plain_autovec.o neon.o -lm -lpthread || fail link
echo "== built e7_mlp  md5 $(md5sum e7_mlp | cut -d' ' -f1)"

echo "== vectorizer report, autovec build (-fopt-info-vec-all, 'optimized' lines = loops it vectorized)"
cat vec_autovec.txt
echo "== vectorizer report, scalar build (-fopt-info-vec-all, 'optimized' lines; must be none)"
grep -c 'optimized:' vec_scalar.txt || true
echo "== vectorizer report, neon build (loops gcc vectorized on top of the intrinsics)"
cat vec_neon.txt

echo "== NEON integer instructions in each forward function (objdump -d e7_mlp)"
objdump -d --no-show-raw-insn e7_mlp > e7_mlp.dis
for f in forward_scalar forward_autovec forward_neon; do
    awk -v f="<$f>:" '$2 == f {p=1; next} /^$/ {p=0} p' e7_mlp.dis > "dis_$f.txt"
    tot=$(grep -cE '^\s+[0-9a-f]+:' "dis_$f.txt")
    neon=$(grep -cE '\sv[a-z]+\.(s8|s16|s32|i8|i16|i32|i64|u8|u16|8|16|32|64)\s' "dis_$f.txt")
    mac=$(grep -cE '\sv(mull|mlal|mla|mul|addw|padal)\.(s8|s16|s32|i8|i16|i32)\s' "dis_$f.txt")
    echo "$f: $tot instructions, $neon NEON integer instructions, $mac NEON multiply/accumulate"
    grep -oE '\sv(mull|mlal|mla|mul|addw|padal|movl)\.(s8|s16|s32|i8|i16|i32)\s' "dis_$f.txt" \
        | sort | uniq -c | sed 's/^/    /'
done
echo "BUILD OK"
