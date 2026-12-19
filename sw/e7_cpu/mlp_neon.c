/*
 * mlp_neon.c -- E7: the int8 MLP hand-optimized with NEON intrinsics.
 *
 * Same arithmetic as mlp_plain.c (bit-exact, checked on all 10,000 images).
 * What is hand-optimized, and why (development runs in results/e7/raw/dev_*):
 *
 * 1. Matmuls. Inner step, 16 output channels and two input rows k, k+1:
 *      p_lo = vmull.s8(W[k][0..7],  x[k]);  p_lo = vmlal.s8(p_lo, W[k+1][0..7], x[k+1])
 *      acc0 += vaddw.s16(low half of p_lo); acc1 += vaddw.s16(high half)  (same for 8..15)
 *    Two products in int16 cannot overflow: |x|, |w| <= 127 (quantize clips to
 *    +-127, never -128; the loader checks the weights), so |p| <= 2*127*127 = 32,258.
 *    The int32 accumulators stay in registers for the whole K loop.
 * 2. Packed weights (Model.W1k / W2k, built once at load, like any GEMM library's
 *    packing and like the fabric's weight buffers): column block b of 16 is stored
 *    as K contiguous rows of 16 bytes, so one block is one sequential 12.5 KB stream
 *    instead of 784 strided half cache lines.
 * 3. Two images per weight load when the batch has two or more images (each loaded
 *    weight vector feeds 64 MACs instead of 32). A batch of M = 1 cannot pair.
 * 4. Activations: 8 loaded at once and broadcast with vdup_lane (no ARM->NEON moves).
 * 5. Quantize: the float32 divide stays on the VFP (NEON on ARMv7 has no IEEE
 *    divide); clip, round (+-1.5*2^23, exact here: NEON always rounds to nearest even,
 *    and |v| <= 127 after the clip; a denormal flushed to zero rounds to 0 either way),
 *    convert and narrow run on NEON, 16 pixels at a time.
 */
#include <arm_neon.h>
#include "mlp.h"

#define STEP_W(L)                                                               \
    const int8x16_t w0 = vld1q_s8(w + (kk + (L)) * 16);                         \
    const int8x16_t w1 = vld1q_s8(w + (kk + (L) + 1) * 16)

#define STEP_X(xv, L, a0, a1, a2, a3)                                           \
    do {                                                                        \
        const int8x8_t x0 = vdup_lane_s8(xv, (L));                              \
        const int8x8_t x1 = vdup_lane_s8(xv, (L) + 1);                          \
        int16x8_t plo = vmull_s8(vget_low_s8(w0), x0);                          \
        int16x8_t phi = vmull_s8(vget_high_s8(w0), x0);                         \
        plo = vmlal_s8(plo, vget_low_s8(w1), x1);                               \
        phi = vmlal_s8(phi, vget_high_s8(w1), x1);                              \
        a0 = vaddw_s16(a0, vget_low_s16(plo));                                  \
        a1 = vaddw_s16(a1, vget_high_s16(plo));                                 \
        a2 = vaddw_s16(a2, vget_low_s16(phi));                                  \
        a3 = vaddw_s16(a3, vget_high_s16(phi));                                 \
    } while (0)

/* One image: acc[0..16*NB) = x[0..K) @ W, W packed as NB blocks of (K x 16). K % 8 == 0. */
static inline __attribute__((always_inline))
void mm1(const int8_t *x, const int8_t *Wk, int K, int NB, int32_t *acc) {
    for (int b = 0; b < NB; b++) {
        int32x4_t a0 = vdupq_n_s32(0), a1 = a0, a2 = a0, a3 = a0;
        const int8_t *w = Wk + b * K * 16;
        for (int kk = 0; kk < K; kk += 8) {
            const int8x8_t xv = vld1_s8(x + kk);
            { STEP_W(0); STEP_X(xv, 0, a0, a1, a2, a3); }
            { STEP_W(2); STEP_X(xv, 2, a0, a1, a2, a3); }
            { STEP_W(4); STEP_X(xv, 4, a0, a1, a2, a3); }
            { STEP_W(6); STEP_X(xv, 6, a0, a1, a2, a3); }
        }
        vst1q_s32(acc + 16 * b + 0, a0);
        vst1q_s32(acc + 16 * b + 4, a1);
        vst1q_s32(acc + 16 * b + 8, a2);
        vst1q_s32(acc + 16 * b + 12, a3);
    }
}

/* Two images sharing every weight load. */
static inline __attribute__((always_inline))
void mm2(const int8_t *x, const int8_t *y, const int8_t *Wk, int K, int NB,
         int32_t *accx, int32_t *accy) {
    for (int b = 0; b < NB; b++) {
        int32x4_t a0 = vdupq_n_s32(0), a1 = a0, a2 = a0, a3 = a0;
        int32x4_t c0 = a0, c1 = a0, c2 = a0, c3 = a0;
        const int8_t *w = Wk + b * K * 16;
        for (int kk = 0; kk < K; kk += 8) {
            const int8x8_t xv = vld1_s8(x + kk);
            const int8x8_t yv = vld1_s8(y + kk);
            { STEP_W(0); STEP_X(xv, 0, a0, a1, a2, a3); STEP_X(yv, 0, c0, c1, c2, c3); }
            { STEP_W(2); STEP_X(xv, 2, a0, a1, a2, a3); STEP_X(yv, 2, c0, c1, c2, c3); }
            { STEP_W(4); STEP_X(xv, 4, a0, a1, a2, a3); STEP_X(yv, 4, c0, c1, c2, c3); }
            { STEP_W(6); STEP_X(xv, 6, a0, a1, a2, a3); STEP_X(yv, 6, c0, c1, c2, c3); }
        }
        vst1q_s32(accx + 16 * b + 0, a0);
        vst1q_s32(accx + 16 * b + 4, a1);
        vst1q_s32(accx + 16 * b + 8, a2);
        vst1q_s32(accx + 16 * b + 12, a3);
        vst1q_s32(accy + 16 * b + 0, c0);
        vst1q_s32(accy + 16 * b + 4, c1);
        vst1q_s32(accy + 16 * b + 8, c2);
        vst1q_s32(accy + 16 * b + 12, c3);
    }
}

/* clip, round half to even, convert, narrow: 16 divided pixels -> 16 int8 */
static inline int8x16_t q16(const float *v) {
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

void forward_neon(const Model *m, const float *x, int M, Out *o, int64_t *st) {
    if (st) st[0] = now_ns();

    const float sx = m->s_x;
    const long nx = (long)M * IN_K;              /* IN_K = 49 * 16 */
    for (long i = 0; i < nx; i += 16) {
        float v[16];
        for (int t = 0; t < 16; t++)
            v[t] = x[i + t] / sx;                /* IEEE float32 divide on the VFP */
        vst1q_s8(o->xq + i, q16(v));
    }
    if (st) st[1] = now_ns();

    int i = 0;
    for (; i + 1 < M; i += 2) {
        int32_t acc[2][HID];
        mm2(o->xq + (long)i * IN_K, o->xq + (long)(i + 1) * IN_K, m->W1k, IN_K, HID / 16,
            acc[0], acc[1]);
        for (int t = 0; t < 2; t++)
            for (int j = 0; j < HID; j++)
                o->acc1[(long)(i + t) * HID + j] = acc[t][j] + m->b1q[j];
    }
    for (; i < M; i++) {
        int32_t acc[HID];
        mm1(o->xq + (long)i * IN_K, m->W1k, IN_K, HID / 16, acc);
        for (int j = 0; j < HID; j++)
            o->acc1[(long)i * HID + j] = acc[j] + m->b1q[j];
    }
    if (st) st[2] = now_ns();

    for (int r = 0; r < M; r++)
        for (int j = 0; j < HID; j++) {
            int32_t a = o->acc1[(long)r * HID + j];
            if (a < 0) a = 0;
            int64_t v = requant(a, m->m1_mult[j], m->m1_shift[j]);
            if (v > QMAX) v = QMAX;
            if (v < 0) v = 0;
            o->a1q[(long)r * HID + j] = (int8_t)v;
        }
    if (st) st[3] = now_ns();

    for (int r = 0; r < M; r++) {
        int32_t acc[NCLS_P];
        mm1(o->a1q + (long)r * HID, m->W2k, HID, 1, acc);
        for (int j = 0; j < NCLS; j++)
            o->acc2[(long)r * NCLS + j] = acc[j] + m->b2q[j];
    }
    if (st) st[4] = now_ns();

    for (int r = 0; r < M; r++) {
        int32_t *s = o->scores + (long)r * NCLS;
        for (int j = 0; j < NCLS; j++)
            s[j] = (int32_t)requant(o->acc2[(long)r * NCLS + j], m->m2_mult[j], m->m2_shift[j]);
        int best = 0;
        for (int j = 1; j < NCLS; j++)
            if (s[j] > s[best]) best = j;
        o->pred[r] = best;
    }
    if (st) st[5] = now_ns();
}
