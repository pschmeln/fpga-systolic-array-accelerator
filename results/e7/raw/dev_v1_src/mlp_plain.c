/*
 * mlp_plain.c -- E7: the int8 MLP as plain C loops (no intrinsics, no tricks).
 *
 * Built TWICE from this one file (see build.sh):
 *   -DKNAME=scalar   -O3 with auto-vectorization switched off  -> forward_scalar
 *   -DKNAME=autovec  -O3 with NEON auto-vectorization           -> forward_autovec
 * so the only difference between the two baselines is what the compiler's
 * vectorizer does with the same source. The loop order is the natural one for
 * a row-major W (k outer, output channel j inner), which is also the order gcc
 * can vectorize: 64 (or 10) independent accumulators, contiguous weights.
 *
 * No zero-skipping: ~80 % of MNIST pixels quantize to 0 and skipping them would
 * make the CPU faster, but the array does not skip either; E7_NOTES discusses it.
 */
#include <math.h>
#include "mlp.h"

#define XCAT(a, b) a##_##b
#define CAT(a, b) XCAT(a, b)
#define KN(f) CAT(f, KNAME)

/* acc[0..N) = x[0..K) @ W[K][N]  (int8 x int8 -> int32). Inlined with constant K, N. */
static inline __attribute__((always_inline))
void mm_row(const int8_t *restrict x, const int8_t *restrict W, int K, int N,
            int32_t *restrict acc) {
    for (int j = 0; j < N; j++)
        acc[j] = 0;
    for (int k = 0; k < K; k++) {
        const int32_t a = x[k];
        const int8_t *restrict w = W + k * N;
        for (int j = 0; j < N; j++)
            acc[j] += a * (int32_t)w[j];
    }
}

void KN(forward)(const Model *m, const float *x, int M, Out *o, int64_t *st) {
    if (st) st[0] = now_ns();

    /* quantize: same float32 divide and round-half-to-even as np.rint(x / s_x) */
    const float sx = m->s_x;
    const long nx = (long)M * IN_K;
    for (long i = 0; i < nx; i++) {
        float v = rintf(x[i] / sx);
        if (v > QMAX) v = QMAX;
        if (v < -QMAX) v = -QMAX;
        o->xq[i] = (int8_t)v;
    }
    if (st) st[1] = now_ns();

    /* layer 1: matmul + bias (acc1 kept before ReLU, as the golden tensors) */
    for (int i = 0; i < M; i++) {
        int32_t acc[HID];
        mm_row(o->xq + (long)i * IN_K, m->W1q, IN_K, HID, acc);
        for (int j = 0; j < HID; j++)
            o->acc1[(long)i * HID + j] = acc[j] + m->b1q[j];
    }
    if (st) st[2] = now_ns();

    /* ReLU + requantize to int8 */
    for (int i = 0; i < M; i++)
        for (int j = 0; j < HID; j++) {
            int32_t a = o->acc1[(long)i * HID + j];
            if (a < 0) a = 0;
            int64_t v = requant(a, m->m1_mult[j], m->m1_shift[j]);
            if (v > QMAX) v = QMAX;
            if (v < 0) v = 0;
            o->a1q[(long)i * HID + j] = (int8_t)v;
        }
    if (st) st[3] = now_ns();

    /* layer 2: matmul + bias */
    for (int i = 0; i < M; i++) {
        int32_t acc[NCLS];
        mm_row(o->a1q + (long)i * HID, m->W2q, HID, NCLS, acc);
        for (int j = 0; j < NCLS; j++)
            o->acc2[(long)i * NCLS + j] = acc[j] + m->b2q[j];
    }
    if (st) st[4] = now_ns();

    /* integer class rescale + argmax (first maximum, like numpy) */
    for (int i = 0; i < M; i++) {
        int32_t *s = o->scores + (long)i * NCLS;
        for (int j = 0; j < NCLS; j++)
            s[j] = (int32_t)requant(o->acc2[(long)i * NCLS + j], m->m2_mult[j], m->m2_shift[j]);
        int best = 0;
        for (int j = 1; j < NCLS; j++)
            if (s[j] > s[best]) best = j;
        o->pred[i] = best;
    }
    if (st) st[5] = now_ns();
}
