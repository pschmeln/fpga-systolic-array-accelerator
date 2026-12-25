/* n4_skip.c -- N4 program S: N2's frozen zero-skipping NEON kernel (sw/n2_skip/n2_skip.c,
 * included unchanged, frozen parameters W = 32, G = 1, dense layer 2) with the shared
 * stages of n4_shared.c. N2's own forward function is compiled too and not used. */
#define now_ns n4_unused_now_ns
#define n2_info n4_unused_n2_info
#define n2_init n4_skip_init
#define n2_run n4_unused_n2_run
#define forward_skip n4_unused_forward_skip
#include "../n2_skip/n2_skip.c"
#undef now_ns
#undef forward_skip
#if N2_W != 32 || N2_G != 1 || N2_L2SKIP != 0 || N2_MUT != 0
#error "N2's frozen kernel is W 32, G 1, L2SKIP 0"
#endif
#include "n4_shared.h"
int64_t now_ns(void);

/* st as in n4_dense.c; st[2] ends list + products together (one clock read per batch,
 * not two per image as in N2's staged runs) */
void n4_forward_skip(const float *x, int M, Out *o, int64_t *st) {
    const Model *m = &S.m;
    if (st) st[0] = now_ns();
    sh_quantize(x, (long)M * IN_K, m->s_x, o->xq);
    if (st) st[1] = now_ns();
    List l;
    for (int i = 0; i < M; i++) {                /* N2's loop at G = 1 */
        l.n = build_list(o->xq + (long)i * IN_K, IN_K, l.idx, l.val, 0);
        for (int b = 0; b < HID / N2_W; b++)
            RUN_L1(&l, S.W1p + b * IN_K * N2_W, S.b1 + b * N2_W,
                   o->acc1 + (long)i * HID + b * N2_W);
    }
    if (st) st[2] = now_ns();
    sh_relu_requant(o->acc1, M, m, o->a1q);
    if (st) st[3] = now_ns();
    for (int r = 0; r < M; r++) {                /* N2's lines */
        int32_t acc[NCLS_P];
        mm1(o->a1q + (long)r * HID, S.W2p, HID, 1, acc);
        for (int j = 0; j < NCLS; j++)
            o->acc2[(long)r * NCLS + j] = acc[j] + S.b2[j];
    }
    if (st) st[4] = now_ns();
    sh_rescale(o->acc2, M, m, o->scores, o->pred);
    if (st) st[5] = now_ns();
}
