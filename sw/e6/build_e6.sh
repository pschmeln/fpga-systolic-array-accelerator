# sourced by run_pilot.sh and run_e6.sh: environment, md5 gate, build of the two small
# C helpers (again if their source is newer). libx4.so is NOT rebuilt: it is the X4 / X4v record's file (md5 checked).
source /etc/profile.d/pynq_venv.sh
source /etc/profile.d/xrt_setup.sh
cd "$(dirname "$0")"
bad=0
while read -r h f; do
    case "$h" in ''|'#'*) continue;; esac
    got=$(md5sum "$f" 2>/dev/null | cut -d' ' -f1)
    [ "$got" = "$h" ] || { echo "MD5 FAIL $f: $got, want $h"; bad=1; }
done < e6_manifest.txt
[ $bad -eq 0 ] && echo "md5 gate PASS ($(grep -vc '^#' e6_manifest.txt) files)" || { echo "EXIT 1"; exit 1; }
FLAGS="-O3 -mcpu=cortex-a9 -mtune=cortex-a9 -mfpu=neon -mfloat-abi=hard -std=gnu11 -Wall -Wextra"
[ libe6.so -nt e6_glue.c ] || gcc $FLAGS -fPIC -shared -o libe6.so e6_glue.c || { echo "BUILD FAIL"; echo "EXIT 1"; exit 1; }
[ e6_load -nt e6_load.c ] || gcc $FLAGS -o e6_load e6_load.c -lpthread || { echo "BUILD FAIL"; echo "EXIT 1"; exit 1; }
echo "helpers: $(md5sum libe6.so e6_load | tr '\n' ' ')"
