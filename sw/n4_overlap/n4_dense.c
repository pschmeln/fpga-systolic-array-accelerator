/* n4_dense.c -- N4 program D: E7's dense NEON products (sw/e7_cpu/mlp_neon.c, included
 * unchanged for mm1 and mm2) with the shared stages of n4_shared.c. E7's own forward
 * function is compiled too, under another name, and not used. */
#define forward_neon n4_unused_e7_forward
#include "../e7_cpu/mlp_neon.c"
#undef forward_neon
#include "n4_shared.h"

/* E7's layer-1 lines in a function of their own. Written inline in the forward function
 * below, gcc 11 spilled one more register in mm2's inner loop than in E7's build, and the
 * dense baseline took 0.0846 instead of 0.0796 ms per image. Now the loop has E7's
 * instruction mix again (0.0820; found and changed before the freeze, NEON programs only,
 * results/n4/raw/dev). E7's own binary is still 3 % faster, so it is measured next to this
 * one (mode D0) and is the one to use for a statement about dense NEON. */
static __attribute__((noinline)) void dense_l1(const int8_t *xq, int M, const int8_t *W1k,
                                               const int32_t *b1q, int32_t *acc1) {
    int i = 0;
    for (; i + 1 < M; i += 2) {
        int32_t acc[2][HID];
        mm2(xq + (long)i * IN_K, xq + (long)(i + 1) * IN_K, W1k, IN_K, HID / 16,
            acc[0], acc[1]);
        for (int t = 0; t < 2; t++)
            for (int j = 0; j < HID; j++)
                acc1[(long)(i + t) * HID + j] = acc[t][j] + b1q[j];
    }
    for (; i < M; i++) {
        int32_t acc[HID];
        mm1(xq + (long)i * IN_K, W1k, IN_K, HID / 16, acc);
        for (int j = 0; j < HID; j++)
            acc1[(long)i * HID + j] = acc[j] + b1q[j];
    }
}

/* st (optional): st[0..5] = start, quantize, layer 1, post, layer 2, rescale (E7's order) */
void n4_forward_dense(const Model *m, const float *x, int M, Out *o, int64_t *st) {
    if (st) st[0] = now_ns();
    sh_quantize(x, (long)M * IN_K, m->s_x, o->xq);
    if (st) st[1] = now_ns();
    dense_l1(o->xq, M, m->W1k, m->b1q, o->acc1);
    if (st) st[2] = now_ns();
    sh_relu_requant(o->acc1, M, m, o->a1q);
    if (st) st[3] = now_ns();
    for (int r = 0; r < M; r++) {                /* E7's lines */
        int32_t acc[NCLS_P];
        mm1(o->a1q + (long)r * HID, m->W2k, HID, 1, acc);
        for (int j = 0; j < NCLS; j++)
            o->acc2[(long)r * NCLS + j] = acc[j] + m->b2q[j];
    }
    if (st) st[4] = now_ns();
    sh_rescale(o->acc2, M, m, o->scores, o->pred);
    if (st) st[5] = now_ns();
}
