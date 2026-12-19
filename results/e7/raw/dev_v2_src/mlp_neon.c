/*
 * mlp_neon.c -- E7: the int8 MLP with hand-written NEON intrinsics for both matmuls.
 *
 * Only the two matmuls differ from mlp_plain.c; quantize, ReLU, requantize and
 * argmax are the same C (they are < 1 % of the MACs; quantize needs an IEEE
 * float32 divide, which NEON on ARMv7 does not have, so it stays on the VFP).
 *
 * Inner step, 16 output channels j0..j0+15 and two input rows k, k+1:
 *   p_lo = vmull.s8 (W[k][j0..j0+7],  x[k])        8 x int16 products
 *   p_lo = vmlal.s8 (p_lo, W[k+1][j0..j0+7], x[k+1]) add the second product
 *   acc0 += vaddw.s16(low 4 of p_lo), acc1 += vaddw.s16(high 4 of p_lo)
 *   (same for j0+8..j0+15 -> acc2, acc3)
 * Two products in int16 cannot overflow: |x|, |w| <= 127 (quantize clips to
 * +-127, never -128), so |p| <= 2 * 127 * 127 = 32,258 < 32,767. The model
 * loader checks that every weight is in [-127, 127]; a1q is in [0, 127].
 * 4 int32x4 accumulators stay in registers for the whole K loop. The 8
 * activations of one k-block are loaded once and broadcast with vdup_lane.
 */
#include <arm_neon.h>
#include <math.h>
#include "mlp.h"

/* One step: rows k = kk+L, kk+L+1 of W (16 columns at w), x taken from lanes L, L+1
 * of xv (8 activations loaded once; vdup_lane stays inside NEON, no ARM->NEON move). */
#define STEP2(L)                                                                \
    do {                                                                        \
        const int8x16_t w0 = vld1q_s8(w + (long)(kk + (L)) * ldw);              \
        const int8x16_t w1 = vld1q_s8(w + (long)(kk + (L) + 1) * ldw);          \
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

/* acc[0..16*NB) = x[0..K) @ W[K][ldw] for the first 16*NB columns; K a multiple of 8. */
static inline __attribute__((always_inline))
void mm_neon(const int8_t *x, const int8_t *W, int K, int ldw, int NB, int32_t *acc) {
    for (int b = 0; b < NB; b++) {
        int32x4_t a0 = vdupq_n_s32(0), a1 = a0, a2 = a0, a3 = a0;
        const int8_t *w = W + 16 * b;
        for (int kk = 0; kk < K; kk += 8) {
            const int8x8_t xv = vld1_s8(x + kk);
            STEP2(0);
            STEP2(2);
            STEP2(4);
            STEP2(6);
        }
        vst1q_s32(acc + 16 * b + 0, a0);
        vst1q_s32(acc + 16 * b + 4, a1);
        vst1q_s32(acc + 16 * b + 8, a2);
        vst1q_s32(acc + 16 * b + 12, a3);
    }
}

void forward_neon(const Model *m, const float *x, int M, Out *o, int64_t *st) {
    if (st) st[0] = now_ns();

    const float sx = m->s_x;
    const long nx = (long)M * IN_K;
    for (long i = 0; i < nx; i++)
        o->xq[i] = quant_px(x[i], sx);
    if (st) st[1] = now_ns();

    for (int i = 0; i < M; i++) {
        int32_t acc[HID];
        mm_neon(o->xq + (long)i * IN_K, m->W1q, IN_K, HID, HID / 16, acc);
        for (int j = 0; j < HID; j++)
            o->acc1[(long)i * HID + j] = acc[j] + m->b1q[j];
    }
    if (st) st[2] = now_ns();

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

    for (int i = 0; i < M; i++) {
        int32_t acc[NCLS_P];
        mm_neon(o->a1q + (long)i * HID, m->W2p, HID, NCLS_P, 1, acc);
        for (int j = 0; j < NCLS; j++)
            o->acc2[(long)i * NCLS + j] = acc[j] + m->b2q[j];
    }
    if (st) st[4] = now_ns();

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
