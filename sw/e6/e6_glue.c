/*
 * e6_glue.c -- E6: the work done around EVERY timed pass, the same for every path
 * (results/e6/prediction_2026-12-23.txt, check C2):
 *   e6_poison    overwrite the score array before the pass
 *   e6_checksum  one position-weighted integer checksum over the scores after it
 * It is C so that it costs far less than 0.5 % of a pass. Not on the data path.
 *   gcc <E7's flags> -fPIC -shared -o libe6.so e6_glue.c     (run_e6.sh)
 */
#include <stdint.h>

void e6_poison(int32_t *p, int32_t n, int32_t v) {
    for (int32_t i = 0; i < n; i++)
        p[i] = v;
}

/* low 32 bits: sum of v[i]; high 32 bits: sum of v[i] * (2 i + 1), both mod 2^32.
 * The odd weight makes the result depend on the position, so swapped or shifted
 * images change it. python: e6_power.checksum_np() is the reference. */
uint64_t e6_checksum(const int32_t *p, int32_t n) {
    uint32_t a = 0, b = 0;
    for (int32_t i = 0; i < n; i++) {
        uint32_t v = (uint32_t)p[i];
        a += v;
        b += v * (2u * (uint32_t)i + 1u);
    }
    return ((uint64_t)b << 32) | a;
}
