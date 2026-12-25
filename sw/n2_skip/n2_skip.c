/*
 * n2_skip.c -- N2: the int8 MLP on the A9 with NEON, skipping zero inputs.
 *
 * About 81 % of the quantized MNIST pixels are 0, and 0 * w adds nothing. E7's kernel
 * (sw/e7_cpu/mlp_neon.c) multiplies them anyway. Here each image is first turned into
 * a list of its non-zero (index, value) pairs, and only those are multiplied. The
 * result is the same integer, term by term; bit-exact is checked, not assumed.
 *
 *   quantize      E7's code (same flags, same float32 divide per pixel)
 *   list          xq (784) -> idx[], val[] of the non-zero inputs, timed like the rest
 *   layer 1       for each block of columns: walk the list, TWO inputs per step:
 *                   p  = vmull.s8(W[k0], x0);  p = vmlal.s8(p, W[k1], x1)   (int16)
 *                   acc += p                                                (vaddw.s16)
 *                 |p| <= 2*127*127 = 32,258 < 32,768, so int16 cannot overflow (as E7).
 *                 The int32 accumulators start at the bias and stay in registers.
 *   ReLU+requant, rescale, argmax   E7's code
 *   layer 2       E7's dense mm1, or the same list method (N2_L2SKIP)
 *
 * Build parameters (results/n2/prediction_2026-12-25.txt, section 1):
 *   N2_W      columns per block: 16 (E7's packing, V1) or 32 (one weight row = one
 *             whole 32-byte A9 cache line, V2)
 *   N2_G      images per group (V3): one weight block serves all G lists before the
 *             next block, so its rows stay in the 32 KB L1 cache. 1 = no blocking.
 *   N2_L2SKIP 1 = layer 2 also skips zeros
 *   N2_MUT    1..4 = broken on purpose (negative controls C5), never timed
 * The two inner loops are inline assembly: gcc 11 has no intrinsic for the aligned
 * four-register load, and the order (all vmull, all vmlal, then all vaddw) keeps a
 * result away from its use, which matters on the in-order NEON unit of the A9.
 * Weight rows 8 list entries ahead are preloaded (pld), next to the NEON work.
 */
#define _GNU_SOURCE
#include <pthread.h>
#include <string.h>
#include <time.h>
/* E7's source, unchanged, for its static q16() and mm1(); its forward is not used */
#define forward_neon n2_e7_forward_unused
#include "../e7_cpu/mlp_neon.c"
#undef forward_neon

#ifndef N2_W
#define N2_W 32
#endif
#ifndef N2_G
#define N2_G 1
#endif
#ifndef N2_L2SKIP
#define N2_L2SKIP 0
#endif
#ifndef N2_MUT
#define N2_MUT 0
#endif
#define STR_(x) #x
#define STR(x) STR_(x)
#define PAD 16                       /* the pld reads idx this far past the end */

int64_t now_ns(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (int64_t)t.tv_sec * 1000000000LL + t.tv_nsec;
}

static struct {
    int8_t  W1p[IN_K * HID] __attribute__((aligned(64)));      /* [b][k][N2_W] */
    int8_t  W2p[HID * NCLS_P] __attribute__((aligned(64)));    /* [k][16], 6 zero columns */
    int32_t b1[HID] __attribute__((aligned(16)));
    int32_t b2[NCLS_P] __attribute__((aligned(16)));
    Model m;
    int ready;
} S;

typedef struct {
    uint16_t idx[IN_K + PAD + 4];
    int8_t val[IN_K + 4];
    int n;                           /* entries, even (padded with a zero value) */
} List;

const char *n2_info(void) {
    return "W=" STR(N2_W) " G=" STR(N2_G) " L2SKIP=" STR(N2_L2SKIP) " MUT=" STR(N2_MUT);
}

int n2_init(const int8_t *W1q, const int8_t *W2q, const int32_t *b1q, const int32_t *b2q,
            const int32_t *m1_mult, const int32_t *m1_shift, const int32_t *m2_mult,
            const int32_t *m2_shift, double s_x) {
    Model *m = &S.m;
    for (int i = 0; i < IN_K * HID; i++) if (W1q[i] < -QMAX) return -1;
    for (int i = 0; i < HID * NCLS; i++) if (W2q[i] < -QMAX) return -1;
    for (int j = 0; j < HID + NCLS; j++) {
        int n = j < HID ? m1_shift[j] : m2_shift[j - HID];
        if (n < -1 || n > 40 || (j < HID ? m1_mult[j] : m2_mult[j - HID]) < 0) return -2;
    }
    for (int b = 0; b < HID / N2_W; b++)
        for (int k = 0; k < IN_K; k++)
            for (int j = 0; j < N2_W; j++) {
                int src = k;
                if (N2_MUT == 3 && k == 400) src = 401;
                S.W1p[(b * IN_K + k) * N2_W + j] = W1q[src * HID + N2_W * b + j];
            }
    for (int k = 0; k < HID; k++)
        for (int j = 0; j < NCLS_P; j++)
            S.W2p[k * NCLS_P + j] = j < NCLS ? W2q[k * NCLS + j] : 0;
    memcpy(S.b1, b1q, sizeof S.b1);
    memset(S.b2, 0, sizeof S.b2);
    memcpy(S.b2, b2q, NCLS * sizeof(int32_t));
    memcpy(m->m1_mult, m1_mult, sizeof m->m1_mult);
    memcpy(m->m1_shift, m1_shift, sizeof m->m1_shift);
    memcpy(m->m2_mult, m2_mult, sizeof m->m2_mult);
    memcpy(m->m2_shift, m2_shift, sizeof m->m2_shift);
    m->s_x = (float)s_x;
    S.ready = 1;
    return 0;
}

/* E7's quantize loop. In a function of its own because its speed depends on how gcc
 * schedules it: inside forward_skip gcc 11 read the divided floats back from the stack
 * too soon after storing them, 0.030 instead of 0.023 ms per image (development
 * round 1). Same source and arithmetic as E7; NOT improved beyond E7, since the C host
 * of the array has the same stage. */
static __attribute__((noinline)) void quantize(const float *x, long nx, float sx, int8_t *xq) {
    for (long i = 0; i < nx; i += 16) {
        float v[16];
        for (int t = 0; t < 16; t++)
            v[t] = x[i + t] / sx;                /* IEEE float32 divide on the VFP */
        vst1q_s8(xq + i, q16(v));
    }
}

/* The non-zero entries of x[0..K), K % 16 == 0. 16 bytes are tested at once, then 4;
 * inside a word every byte is stored and the count moves only for a non-zero one
 * (no branch per pixel). Appends after `n` entries, returns the new even count. */
static __attribute__((noinline)) int build_list(const int8_t *x, int K, uint16_t *idx,
                                                int8_t *val, int n) {
    const uint32_t *p = (const uint32_t *)(const void *)x;     /* ARMv7: any alignment */
    for (int k = 0; k < K; k += 16, p += 4) {
        const uint32_t w0 = p[0], w1 = p[1], w2 = p[2], w3 = p[3];
        if (!(w0 | w1 | w2 | w3)) continue;
#define BYTE(w, i)                                                              \
        idx[n] = (uint16_t)(k + (i));                                           \
        val[n] = (int8_t)((w) >> (8 * ((i) & 3)));                              \
        n += (N2_MUT == 2) ? val[n] > 0 : ((w) & (0xFFu << (8 * ((i) & 3)))) != 0
#define WORD(w, i) if (w) { BYTE(w, i); BYTE(w, (i) + 1); BYTE(w, (i) + 2); BYTE(w, (i) + 3); }
        WORD(w0, 0) WORD(w1, 4) WORD(w2, 8) WORD(w3, 12)
    }
    if (N2_MUT == 1 && n > 0) n--;
    if (n & 1) { idx[n] = 0; val[n] = 0; n++; }
    vst1q_u16(idx + n, vdupq_n_u16(0));          /* what the preload reads past the end */
    vst1q_u16(idx + n + 8, vdupq_n_u16(0));
    return n;
}

/* acc[0..32) = init[0..32) + sum over the list of val * W[idx][0..32); W: rows of 32 B */
static inline void run32(const List *l, const int8_t *W, const int32_t *init, int32_t *acc) {
    const uint16_t *ip = l->idx;
    const int8_t *vp = l->val;
    int n = l->n;
    __asm__ volatile(
        "vld1.32 {d16-d19}, [%[in]]!            \n"
        "vld1.32 {d20-d23}, [%[in]]!            \n"
        "vld1.32 {d24-d27}, [%[in]]!            \n"
        "vld1.32 {d28-d31}, [%[in]]             \n"
        "cmp     %[n], #0                       \n"
        "beq     2f                             \n"
        "1:                                     \n"
        "ldrh    r1, [%[ip], #16]               \n"
        "ldrh    r2, [%[ip], #18]               \n"
        "add     r1, %[W], r1, lsl #5           \n"
        "add     r2, %[W], r2, lsl #5           \n"
        "pld     [r1]                           \n"
        "pld     [r2]                           \n"
        "ldrh    r1, [%[ip]], #2                \n"
        "ldrh    r2, [%[ip]], #2                \n"
        "add     r1, %[W], r1, lsl #5           \n"
        "add     r2, %[W], r2, lsl #5           \n"
        "vld1.8  {d4[]}, [%[vp]]!               \n"
        "vld1.8  {d5[]}, [%[vp]]!               \n"
        "vld1.8  {d0-d3}, [r1:256]              \n"
        "vmull.s8 q4, d0, d4                    \n"
        "vmull.s8 q5, d1, d4                    \n"
        "vmull.s8 q6, d2, d4                    \n"
        "vmull.s8 q7, d3, d4                    \n"
        "vld1.8  {d0-d3}, [r2:256]              \n"
        "vmlal.s8 q4, d0, d5                    \n"
        "vmlal.s8 q5, d1, d5                    \n"
        "vmlal.s8 q6, d2, d5                    \n"
        "vmlal.s8 q7, d3, d5                    \n"
        "vaddw.s16 q8, q8, d8                   \n"
        "vaddw.s16 q9, q9, d9                   \n"
        "vaddw.s16 q10, q10, d10                \n"
        "vaddw.s16 q11, q11, d11                \n"
        "vaddw.s16 q12, q12, d12                \n"
        "vaddw.s16 q13, q13, d13                \n"
        "vaddw.s16 q14, q14, d14                \n"
        "vaddw.s16 q15, q15, d15                \n"
        "subs    %[n], %[n], #2                 \n"
        "bne     1b                             \n"
        "2:                                     \n"
        "vst1.32 {d16-d19}, [%[out]]!           \n"
        "vst1.32 {d20-d23}, [%[out]]!           \n"
        "vst1.32 {d24-d27}, [%[out]]!           \n"
        "vst1.32 {d28-d31}, [%[out]]            \n"
        : [ip] "+r"(ip), [vp] "+r"(vp), [n] "+r"(n), [in] "+r"(init), [out] "+r"(acc)
        : [W] "r"(W)
        : "r1", "r2", "cc", "memory", "q0", "q1", "q2", "q4", "q5", "q6", "q7", "q8", "q9",
          "q10", "q11", "q12", "q13", "q14", "q15");
}

/* The same for 16 columns, W: rows of 16 B (E7's packing) */
static inline void run16(const List *l, const int8_t *W, const int32_t *init, int32_t *acc) {
    const uint16_t *ip = l->idx;
    const int8_t *vp = l->val;
    int n = l->n;
    __asm__ volatile(
        "vld1.32 {d16-d19}, [%[in]]!            \n"
        "vld1.32 {d20-d23}, [%[in]]             \n"
        "cmp     %[n], #0                       \n"
        "beq     2f                             \n"
        "1:                                     \n"
        "ldrh    r1, [%[ip], #16]               \n"
        "ldrh    r2, [%[ip], #18]               \n"
        "add     r1, %[W], r1, lsl #4           \n"
        "add     r2, %[W], r2, lsl #4           \n"
        "pld     [r1]                           \n"
        "pld     [r2]                           \n"
        "ldrh    r1, [%[ip]], #2                \n"
        "ldrh    r2, [%[ip]], #2                \n"
        "add     r1, %[W], r1, lsl #4           \n"
        "add     r2, %[W], r2, lsl #4           \n"
        "vld1.8  {d4[]}, [%[vp]]!               \n"
        "vld1.8  {d5[]}, [%[vp]]!               \n"
        "vld1.8  {d0-d1}, [r1:128]              \n"
        "vld1.8  {d2-d3}, [r2:128]              \n"
        "vmull.s8 q4, d0, d4                    \n"
        "vmull.s8 q5, d1, d4                    \n"
        "vmlal.s8 q4, d2, d5                    \n"
        "vmlal.s8 q5, d3, d5                    \n"
        "vaddw.s16 q8, q8, d8                   \n"
        "vaddw.s16 q9, q9, d9                   \n"
        "vaddw.s16 q10, q10, d10                \n"
        "vaddw.s16 q11, q11, d11                \n"
        "subs    %[n], %[n], #2                 \n"
        "bne     1b                             \n"
        "2:                                     \n"
        "vst1.32 {d16-d19}, [%[out]]!           \n"
        "vst1.32 {d20-d23}, [%[out]]            \n"
        : [ip] "+r"(ip), [vp] "+r"(vp), [n] "+r"(n), [in] "+r"(init), [out] "+r"(acc)
        : [W] "r"(W)
        : "r1", "r2", "cc", "memory", "q0", "q1", "q2", "q4", "q5", "q8", "q9", "q10", "q11");
}

#if N2_W == 32
#define RUN_L1 run32
#else
#define RUN_L1 run16
#endif

enum { ST_QUANT, ST_LIST, ST_L1, ST_L1_POST, ST_L2, ST_L2_POST, ST_N };

/* One batch, float pixels in, class out. st (optional): ns per stage, added up. */
void forward_skip(const float *x, int M, Out *o, int64_t *st) {
    const Model *m = &S.m;
    int64_t t0 = 0, t1;
#define MARK(s) do { if (st) { t1 = now_ns(); st[s] += t1 - t0; t0 = t1; } } while (0)
    if (st) t0 = now_ns();

    quantize(x, (long)M * IN_K, m->s_x, o->xq);
    MARK(ST_QUANT);

    List l[N2_G];
    int keep = 0;                                /* mutant 4 only */
    if (N2_MUT == 4) memset(l, 0, sizeof l);
    (void)keep;
    for (int i = 0; i < M; i += N2_G) {
        const int g = M - i < N2_G ? M - i : N2_G;
        for (int r = 0; r < g; r++) {
            /* mutant 4: the list still holds the previous image's entries */
            int start = (N2_MUT == 4 && i + r > 0) ? keep : 0;
            l[r].n = build_list(o->xq + (long)(i + r) * IN_K, IN_K, l[r].idx, l[r].val, start);
            if (N2_MUT == 4) keep = l[r].n < 200 ? 2 : 0;
        }
        MARK(ST_LIST);
        for (int b = 0; b < HID / N2_W; b++)
            for (int r = 0; r < g; r++)
                RUN_L1(&l[r], S.W1p + b * IN_K * N2_W, S.b1 + b * N2_W,
                       o->acc1 + (long)(i + r) * HID + b * N2_W);
        MARK(ST_L1);
    }

    for (int r = 0; r < M; r++)                  /* ReLU + requantize: E7's loop */
        for (int j = 0; j < HID; j++) {
            int32_t a = o->acc1[(long)r * HID + j];
            if (a < 0) a = 0;
            int64_t v = requant(a, m->m1_mult[j], m->m1_shift[j]);
            if (v > QMAX) v = QMAX;
            if (v < 0) v = 0;
            o->a1q[(long)r * HID + j] = (int8_t)v;
        }
    MARK(ST_L1_POST);

    for (int r = 0; r < M; r++) {
        int32_t acc[NCLS_P];
#if N2_L2SKIP
        l[0].n = build_list(o->a1q + (long)r * HID, HID, l[0].idx, l[0].val, 0);
        run16(&l[0], S.W2p, S.b2, acc);
        memcpy(o->acc2 + (long)r * NCLS, acc, NCLS * sizeof(int32_t));
#else
        mm1(o->a1q + (long)r * HID, S.W2p, HID, 1, acc);
        for (int j = 0; j < NCLS; j++)
            o->acc2[(long)r * NCLS + j] = acc[j] + S.b2[j];
#endif
    }
    MARK(ST_L2);

    for (int r = 0; r < M; r++) {                /* rescale + argmax: E7's loop */
        int32_t *s = o->scores + (long)r * NCLS;
        for (int j = 0; j < NCLS; j++)
            s[j] = (int32_t)requant(o->acc2[(long)r * NCLS + j], m->m2_mult[j], m->m2_shift[j]);
        int best = 0;
        for (int j = 1; j < NCLS; j++)
            if (s[j] > s[best]) best = j;
        o->pred[r] = best;
    }
    MARK(ST_L2_POST);
}

typedef struct { const float *x; int M; Out o; } Job;

static void *worker(void *p) {
    Job *j = p;
    forward_skip(j->x, j->M, &j->o, NULL);
    return NULL;
}

/* E7's batch split: 2 threads take one half of the batch each (M >= 2) */
static int batch(int threads, const float *x, int M, Out *o, int64_t *st) {
    if (threads == 1 || M < 2) {
        forward_skip(x, M, o, st);
        return 0;
    }
    int h = M / 2;
    Job j = { x + (long)h * IN_K, M - h, out_at(o, h) };
    pthread_t t;
    if (pthread_create(&t, NULL, worker, &j)) return -7;
    forward_skip(x, h, o, NULL);
    pthread_join(t, NULL);
    return 0;
}

/* n images in batches of M; E7's / X4's timing: sum of the time around each batch, ns.
 * timed: per-stage ns are added to stg[ST_N] (the caller zeroes it). */
int64_t n2_run(int threads, int timed, const float *x, int n, int M, int8_t *xq,
               int32_t *acc1, int8_t *a1q, int32_t *acc2, int32_t *scores, int32_t *pred,
               int64_t *stg) {
    if (!S.ready) return -6;
    if (M < 1 || n % M) return -5;
    Out all = { xq, acc1, a1q, acc2, scores, pred };
    int64_t total = 0;
    for (int s = 0; s < n; s += M) {
        Out o = out_at(&all, s);
        int64_t t0 = now_ns();
        int rc = batch(threads, x + (long)s * IN_K, M, &o, timed ? stg : NULL);
        total += now_ns() - t0;
        if (rc < 0) return rc;
    }
    return total;
}
