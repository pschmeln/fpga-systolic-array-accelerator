/*
 * n4_shared.c -- N4: quantize, ReLU + requantize, rescale + argmax, one compiled copy.
 *
 * In N2 these stages had the same C source in every program, but gcc's code for them ran
 * 0.8-1.9 us per image slower in the array's host. Here they are functions of their own,
 * compiled once, so a difference between two N4 programs can only come from the products.
 * The statements are E7's (sw/e7_cpu/mlp_neon.c): one IEEE float32 divide per pixel, zero
 * pixels included. No faster algorithm on purpose (results/n4/prediction_2026-12-25.txt, 1a).
 *
 * SH_V  1 = E7's loop as written
 *       2 = the same arithmetic, two groups of 16 pixels per turn, so that the divided
 *           floats are read back from the stack later after they were stored
 */
#ifdef __ARM_NEON
#include <arm_neon.h>
#endif
#include "n4_shared.h"
#ifndef SH_V
#define SH_V 1
#endif

#ifdef __ARM_NEON
/* E7's q16, unchanged: clip, round half to even, convert, narrow */
static inline __attribute__((always_inline)) int8x16_t q16(const float *v) {
    const float32x4_t hi = vdupq_n_f32((float)QMAX), lo = vdupq_n_f32(-(float)QMAX);
    const float32x4_t magic = vdupq_n_f32(12582912.0f);
    int16x4_t h[4];
    for (int t = 0; t < 4; t++) {
        float32x4_t f = vld1q_f32(v + 4 * t);
        f = vminq_f32(vmaxq_f32(f, lo), hi);
        f = vsubq_f32(vaddq_f32(f, magic), magic);
        h[t] = vmovn_s32(vcvtq_s32_f32(f));
    }
    return vcombine_s8(vmovn_s16(vcombine_s16(h[0], h[1])), vmovn_s16(vcombine_s16(h[2], h[3])));
}
#endif

void sh_quantize(const float *x, long n, float sx, int8_t *xq) {
    long i = 0;
#ifdef __ARM_NEON
#if SH_V == 2
    for (; i + 32 <= n; i += 32) {
        float v[32];
        for (int t = 0; t < 32; t++)
            v[t] = x[i + t] / sx;
        vst1q_s8(xq + i, q16(v));
        vst1q_s8(xq + i + 16, q16(v + 16));
    }
#endif
    for (; i < n; i += 16) {
        float v[16];
        for (int t = 0; t < 16; t++)
            v[t] = x[i + t] / sx;                /* IEEE float32 divide on the VFP */
        vst1q_s8(xq + i, q16(v));
    }
#else
    for (; i < n; i++)
        xq[i] = quant_px(x[i], sx);              /* PC check only; bit-equal (E7) */
#endif
}

void sh_relu_requant(const int32_t *acc1, int M, const Model *m, int8_t *a1q) {
    for (int r = 0; r < M; r++)
        for (int j = 0; j < HID; j++) {
            int32_t a = acc1[(long)r * HID + j];
            if (a < 0) a = 0;
            int64_t v = requant(a, m->m1_mult[j], m->m1_shift[j]);
            if (v > QMAX) v = QMAX;
            if (v < 0) v = 0;
            a1q[(long)r * HID + j] = (int8_t)v;
        }
}

void sh_rescale(const int32_t *acc2, int M, const Model *m, int32_t *scores, int32_t *pred) {
    for (int r = 0; r < M; r++) {
        int32_t *s = scores + (long)r * NCLS;
        for (int j = 0; j < NCLS; j++)
            s[j] = (int32_t)requant(acc2[(long)r * NCLS + j], m->m2_mult[j], m->m2_shift[j]);
        int best = 0;
        for (int j = 1; j < NCLS; j++)
            if (s[j] > s[best]) best = j;
        pred[r] = best;
    }
}
