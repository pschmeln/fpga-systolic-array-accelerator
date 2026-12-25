/* n4_shared.h -- N4: the stages that every program has in common. Compiled once
 * (n4_shared.c); the array hosts, the dense and the skipping NEON program all call this
 * one copy. Hidden visibility: direct calls, no jump through the library's PLT. */
#ifndef N4_SHARED_H
#define N4_SHARED_H
#include "../e7_cpu/mlp.h"
#define SH __attribute__((visibility("hidden"), noinline, aligned(64)))

/* n pixels, n % 16 == 0: xq = clip(rint(x / sx), -127, 127) */
SH void sh_quantize(const float *x, long n, float sx, int8_t *xq);
/* M x 64 layer-1 sums (bias included) -> ReLU, requantize, clip to 0..127 */
SH void sh_relu_requant(const int32_t *acc1, int M, const Model *m, int8_t *a1q);
/* M x 10 layer-2 sums -> class rescale and first index of the maximum */
SH void sh_rescale(const int32_t *acc2, int M, const Model *m, int32_t *scores, int32_t *pred);
#endif
