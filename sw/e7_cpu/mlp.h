/*
 * mlp.h -- E7: the int8 784-64-10 MNIST MLP in C for the Cortex-A9 (CPU baseline).
 *
 * The arithmetic is exactly python/quantize.py QuantMLP.forward_int (fixed point)
 * with python/golden_model.py matmul_int8, i.e. what the FPGA path computes:
 *
 *   xq     = clip(rint(x / s_x), -127, 127)           float32 divide, round half to even
 *   acc1   = xq @ W1q + b1q                           int8 x int8 -> int32 (bias int32)
 *   a1q    = clip(requant(max(acc1, 0), m1), 0, 127)  ReLU, fixed-point multiply + shifts
 *   acc2   = a1q @ W2q + b2q
 *   scores = requant(acc2, m2)                        class rescale, integer only
 *   pred   = first index of max(scores)               = numpy argmax
 *
 * Three implementations of forward() share this header:
 *   forward_scalar   mlp_plain.c built with auto-vectorization OFF
 *   forward_autovec  the same mlp_plain.c built with -O3 NEON auto-vectorization
 *   forward_neon     mlp_neon.c: hand-written NEON intrinsics for both matmuls
 */
#ifndef E7_MLP_H
#define E7_MLP_H

#include <stdint.h>

#define IN_K   784
#define HID    64
#define NCLS   10
#define NCLS_P 16      /* layer 2 padded to 16 columns for the NEON kernel */
#define QMAX   127

typedef struct {
    int8_t  W1q[IN_K * HID];          /* (784, 64) row-major, as W1q in the npz  */
    int8_t  W2q[HID * NCLS];          /* (64, 10)                                */
    /* packed for the NEON kernel (mlp_neon.c): column block b of 16 = K rows x 16 B */
    int8_t  W1k[IN_K * HID];          /* [b][k][16], b = 0..3                     */
    int8_t  W2k[HID * NCLS_P];        /* [k][16]: W2q with 6 zero columns          */
    int32_t b1q[HID], b2q[NCLS];
    int32_t m1_mult[HID], m1_shift[HID];
    int32_t m2_mult[NCLS], m2_shift[NCLS];
    float   s_x;                      /* (float) of the float64 s_x in the npz   */
} Model;

/* Every intermediate tensor, as golden_model/e3d_export.golden() returns them. */
typedef struct {
    int8_t  *xq;      /* M x 784 */
    int32_t *acc1;    /* M x 64, before ReLU (as in the golden tensors) */
    int8_t  *a1q;     /* M x 64 */
    int32_t *acc2;    /* M x 10 */
    int32_t *scores;  /* M x 10 */
    int32_t *pred;    /* M */
} Out;

/* Out view of images [off, off+M) of a bigger Out */
static inline Out out_at(const Out *o, int off) {
    Out r = { o->xq + (long)off * IN_K, o->acc1 + (long)off * HID, o->a1q + (long)off * HID,
              o->acc2 + (long)off * NCLS, o->scores + (long)off * NCLS, o->pred + off };
    return r;
}

/* Stage timestamps (optional): st[0..5] = ns at start, after quantize, after layer-1
 * matmul+bias, after ReLU+requant, after layer-2 matmul+bias, after rescale+argmax. */
typedef void (*forward_fn)(const Model *m, const float *x, int M, Out *o, int64_t *st);

void forward_scalar(const Model *m, const float *x, int M, Out *o, int64_t *st);
void forward_autovec(const Model *m, const float *x, int M, Out *o, int64_t *st);
void forward_neon(const Model *m, const float *x, int M, Out *o, int64_t *st);

int64_t now_ns(void);

/* Quantize one pixel: clip(rint(x / s_x), -127, 127), bit-exact with NumPy.
 * The divide is the IEEE float32 divide NumPy does (float32 array / scalar cast to
 * float32). Clipping before rounding gives the same result as after (the bounds are
 * integers and rint is monotonic). After the clip |v| <= 127 < 2^22, so
 * (v + 1.5*2^23) - 1.5*2^23 is v rounded to an integer in the current IEEE rounding
 * mode (round half to even by default), exactly what np.rint and libm rintf do; it
 * replaces a libm call per pixel (dev run 1: ~80 us/image). Only valid without
 * -ffast-math (gcc must not re-associate the add/subtract); build.sh never uses it. */
static inline int8_t quant_px(float x, float s_x) {
    float v = x / s_x;
    if (v > (float)QMAX) v = (float)QMAX;
    if (v < -(float)QMAX) v = -(float)QMAX;
    v = (v + 12582912.0f) - 12582912.0f;     /* 12582912 = 1.5 * 2^23 */
    return (int8_t)(int32_t)v;
}

/* Requantize one int32 accumulator exactly as quantize.apply_multiplier:
 *   n >= 0: v = (acc*m0 + 2^30) >> 31, then (v + 2^(n-1)) >> n if n > 0
 *   n <  0: ((acc << -n) * m0 + 2^30) >> 31
 * >> on a negative int64 is an arithmetic shift in gcc (documented behaviour), as in
 * NumPy. The n < 0 shift is written as a multiply (left-shifting a negative value is
 * undefined in C); the model loader checks that it cannot overflow int64. */
static inline int64_t requant(int32_t acc, int32_t m0, int32_t n) {
    int64_t v;
    if (n >= 0) {
        v = ((int64_t)acc * m0 + (1LL << 30)) >> 31;
        if (n > 0)
            v = (v + (1LL << (n - 1))) >> n;
    } else {
        v = ((int64_t)acc * (1LL << -n) * m0 + (1LL << 30)) >> 31;
    }
    return v;
}

#endif
