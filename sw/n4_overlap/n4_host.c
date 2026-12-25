/*
 * n4_host.c -- N4: two C hosts for the unchanged X1b overlay, and the one timing loop
 * that all four N4 programs run in.
 *
 *   P  polling     X4's host (fill, register sequence, read-out: x4_host.c, included
 *                  unchanged) with the shared stages of n4_shared.c. Waits idle.
 *   O  overlapped  the same, but while the array runs a job of batch k the host prepares
 *                  batch k+1: quantize in chunks of N4_CHUNK pixels, then the layer-1 fill
 *                  one k-tile at a time, reading the DMA status between the steps.
 *   D, S           dense / zero-skipping NEON (n4_dense.c, n4_skip.c)
 *
 * TWO BUFFER SETS (O only). Batch b uses set b & 1, for both layers. The fill of batch b+1
 * therefore never touches memory that a job of batch b reads.
 *
 * ORDER, and what guarantees it. The buffers are uncached, so there is no cache to flush
 * (x4_host.c explains why); what counts is that a write has left the CPU before the DMA
 * reads. For each batch b:
 *   1. prep_finish(b): what was not done during batch b-1 is done now
 *   2. DSB at the top of jobs_overlap: every fill of batch b has reached memory
 *   3. the jobs of batch b; meanwhile writes go only to the other set
 *   4. DSB after the last job, then the read-out
 * Batch b+1's jobs start only after all of this, so there is one job at a time and the
 * register sequence is X4's.
 *
 * N4_MUT 1..5, 7: broken on purpose (negative controls, prediction G7); never timed.
 */
#define forward_neon n4_forward_dense            /* only so that x4_host.c links */
#include "../x4_chost/x4_host.c"
#undef forward_neon
#include "n4_shared.h"
#ifndef N4_CHUNK
#define N4_CHUNK 784
#endif
#ifndef N4_MUT
#define N4_MUT 0
#endif
#define STR_(x) #x
#define STR(x) STR_(x)

#ifdef __ARM_NEON
void n4_forward_skip(const float *x, int M, Out *o, int64_t *st);
#endif

const char *n4_info(void) { return "CHUNK=" STR(N4_CHUNK) " MUT=" STR(N4_MUT); }

typedef struct {
    const float *x;      /* pixels of the batch */
    int8_t *xq;          /* its quantized pixels (the caller's result array) */
    const Layer *L;      /* its layer-1 buffers */
    long q;              /* pixels quantized */
    int k;               /* k-tiles filled */
    int64_t t0;          /* when its first pixel was started */
} Prep;

/* One k-tile of x4_host.c's fill(), rep8 layout */
static void fill_tile(const Layer *L, int k, const int8_t *a) {
    const int M = L->M, K = L->Kt * TN;
    const size_t blk = (size_t)M * TN;
    for (int r = 0; r < M; r++)
        memcpy(G.gat + (size_t)r * TN, a + (size_t)r * K + (size_t)k * TN, TN);
    for (int c = 0; c < L->Ct; c++)
        memcpy(L->in + ((size_t)(c * L->Kt + k) * (TN + M) + TN) * TN, G.gat, blk);
}

static void prep_quantize(Prep *p, long upto) {
    if (p->q == 0) p->t0 = now_ns();
    sh_quantize(p->x + p->q, upto - p->q, G.m.s_x, p->xq + p->q);
    p->q = upto;
}

static void prep_fill(Prep *p) {
    if (N4_MUT != 5 || p->k != 50)               /* m5: tile 50 is written after the jobs */
        fill_tile(p->L, p->k, p->xq);
    p->k++;
}

/* One small step of the next batch's preparation. 0 = nothing left to do. */
static int prep_step(Prep *p) {
    long nx = (long)p->L->M * IN_K;
    if (N4_MUT == 4) nx -= 112;                  /* m4: the last pixels come after the fill */
    if (p->q < nx) {
        prep_quantize(p, p->q + N4_CHUNK < nx ? p->q + N4_CHUNK : nx);
        return 1;
    }
    if (p->k < p->L->Kt) {
        prep_fill(p);
        return 1;
    }
    return 0;
}

static void prep_finish(Prep *p) {
    const long nx = (long)p->L->M * IN_K;
    if (N4_MUT == 4) {
        while (prep_step(p)) ;
        prep_quantize(p, nx);
        return;
    }
    if (p->q < nx) prep_quantize(p, nx);
    while (p->k < p->L->Kt) prep_fill(p);
}

/* All jobs of one layer, X4's register sequence (run_layer, rep8), with the wait used for
 * steps of `next` (NULL: nothing to prepare). work (optional): ns spent in those steps. */
static __attribute__((noinline)) int jobs_overlap(const Layer *L, int counted, int layer,
                                                  Prep *next, int64_t *work) {
    const uint32_t M = (uint32_t)L->M, Kt = (uint32_t)L->Kt;
    const uint32_t olen = M * TN * 4;
    const uint32_t ilen = Kt * (TN + M) * TN;
    int rc;
    DSB_W();                                     /* the fill has reached DDR */
    WRW(W_M, M);
    WRW(W_KT, Kt);
    for (uint32_t c = 0; c < (uint32_t)L->Ct; c++) {
        int polls = 0;
        G.mm2s_busy = G.addr_bad = 0;
        if ((rc = clear_ioc(D_S2MM_SR)) < 0) return rc;
        WRD(D_S2MM_DA, L->out_pa + c * olen);
        if (counted) G.addr_bad += RDD(D_S2MM_DA) != L->out_pa + c * olen;
        WRD(D_S2MM_LEN, olen);
        if (counted) G.mm2s_busy += !(RDD(D_MM2S_SR) & SR_IDLE);
        WRD(D_MM2S_SA, L->in_pa + c * ilen);
        if (counted) G.addr_bad += RDD(D_MM2S_SA) != L->in_pa + c * ilen;
        WRD(D_MM2S_LEN, ilen);
        WRW(W_CTRL, 1);
        for (;;) {
            uint32_t s = RDD(D_S2MM_SR);
            if (s & SR_ERR) return fail(-2, "DMASR 0x%02x error bits: 0x%x", D_S2MM_SR, s);
            if (s & SR_IOC) break;
            if (next) {
                int64_t a = work ? now_ns() : 0;
                if (prep_step(next)) {
                    if (work) *work += now_ns() - a;
                    continue;
                }
                next = NULL;                     /* batch k+1 is ready: only wait now */
            }
            if (++polls > POLL_LIMIT)
                return fail(-1, "DMASR 0x%02x: no completion after many polls (last 0x%x)", D_S2MM_SR, s);
        }
        if (counted && (rc = record(L, layer, 1, polls + 1)) < 0) return rc;
    }
    uint32_t err = (RDD(D_MM2S_SR) | RDD(D_S2MM_SR)) & SR_ERR;
    if (err)
        return fail(-2, "DMA error bits 0x%x after layer %u", err, (uint32_t)layer);
    DSB_R();                                     /* output reads after completion */
    return 0;
}

/* Stage times (ns, added up over the batches). For O, prep = what was left to do after the
 * batch before had ended, work = preparation done inside the two job stages. */
enum { N_QUANT, N_FILL, N_PREP, N_L1_JOBS, N_L1_READ, N_L1_POST, N_L2_FILL, N_L2_JOBS, N_L2_READ,
       N_L2_POST, N_WORK, N_L1, N_L2, N_ST };
#define MARK(s) do { if (stg) { int64_t t_ = now_ns(); stg[s] += t_ - t; t = t_; } } while (0)

/* Layer-1 read-out to class: the same for P and O except for the layer-2 jobs */
static int batch_array(int overlap, const Layer *L1, const Layer *L2, const Layer *other,
                       int counted, const float *x, Out *o, Prep *cur, Prep *next, int64_t *stg) {
    const Model *m = &G.m;
    const int M = L1->M;
    int rc;
    int64_t t = stg ? now_ns() : 0, *work = stg ? stg + N_WORK : NULL;
    if (overlap) {
        prep_finish(cur);
        MARK(N_PREP);
        Layer J = *L1;
        if (N4_MUT == 1) { J.in = other->in; J.in_pa = other->in_pa; }    /* m1: stale input */
        rc = jobs_overlap(&J, counted, 1, next, work);
        if (N4_MUT == 5) fill_tile(L1, 50, o->xq);
    } else {
        sh_quantize(x, (long)M * IN_K, m->s_x, o->xq);
        MARK(N_QUANT);
        fill(L1, 0, o->xq);
        MARK(N_FILL);
        rc = run_layer(L1, 0, counted, 1);
    }
    if (rc < 0) return rc;
    MARK(N_L1_JOBS);
    Layer R = *L1;
    if (N4_MUT == 3) R.out = other->out;         /* m3: the other set's output */
    read_out(&R, m->b1q, o->acc1);
    MARK(N_L1_READ);
    sh_relu_requant(o->acc1, M, m, o->a1q);
    MARK(N_L1_POST);
    fill(L2, 0, o->a1q);
    MARK(N_L2_FILL);
    rc = overlap ? jobs_overlap(L2, counted, 2, next, work) : run_layer(L2, 0, counted, 2);
    if (rc < 0) return rc;
    MARK(N_L2_JOBS);
    read_out(L2, m->b2q, o->acc2);
    MARK(N_L2_READ);
    sh_rescale(o->acc2, M, m, o->scores, o->pred);
    MARK(N_L2_POST);
    return 0;
}

int n4_stages(void) { return N_ST; }

/* prog 'P', 'O', 'D' or 'S'; n images in batches of M (n % M == 0), in order.
 * L: {set 0 layer 1, set 0 layer 2, set 1 layer 1, set 1 layer 2}; P uses set 0 only.
 * lat (2 per batch): when the batch's first pixel was started, when its last class was out.
 * stg (optional, zeroed by the caller): stage times. counted: X4's per-job records.
 * Returns the time of the WHOLE call in ns, one interval around the loop, or < 0. */
int64_t n4_run(int prog, int counted, const Layer *L, const float *x, int n, int M, int8_t *xq,
               int32_t *acc1, int8_t *a1q, int32_t *acc2, int32_t *scores, int32_t *pred,
               int64_t *stg, int64_t *lat) {
    int rc = 0;
    G.err[0] = 0;
    G.njobs = 0;
    if (!G.ready) return fail(-6, "x4_init not called %u%u", 0, 0);
    if (M < 1 || n < M || n % M)
        return fail(-5, "n %u not a multiple of M %u", (uint32_t)n, (uint32_t)M);
    const int arr = prog == 'P' || prog == 'O', nb = n / M;
    if (arr)
        for (int s = 0; s < (prog == 'O' ? 2 : 1); s++)
            if ((rc = check_layer(L + 2 * s, IN_K, HID, M)) < 0
                || (rc = check_layer(L + 2 * s + 1, HID, NCLS, M)) < 0)
                return rc;
    Out all = { xq, acc1, a1q, acc2, scores, pred };
    Prep pr[2];
    memset(pr, 0, sizeof pr);
    const int64_t t_start = now_ns();
    for (int b = 0; b < nb; b++) {
        Out o = out_at(&all, b * M);
        const float *xb = x + (long)b * M * IN_K;
        if (arr) {
            const int s = prog == 'O' ? b & 1 : 0;
            Prep *cur = &pr[s], *next = NULL;
            if (prog == 'O') {
                if (b == 0) *cur = (Prep){ xb, o.xq, L, 0, 0, 0 };
                if (b + 1 < nb) {
                    next = &pr[s ^ 1];
                    Prep old = *next;
                    *next = (Prep){ xb + (long)M * IN_K, o.xq + (long)M * IN_K,
                                    N4_MUT == 2 ? L : L + 2 * (s ^ 1), 0, 0, 0 };  /* m2 */
                    if (N4_MUT == 7 && b > 0) { next->q = old.q; next->k = old.k; }  /* m7 */
                }
            } else
                lat[2 * b] = now_ns();
            rc = batch_array(prog == 'O', N4_MUT == 2 ? L : L + 2 * s, L + 2 * s + 1, L + 2 * (s ^ 1),
                             counted, xb, &o, cur, next, stg);
            if (rc < 0) return rc;
            if (prog == 'O') lat[2 * b] = cur->t0;
        }
#ifdef __ARM_NEON
        else {
            int64_t st[6];
            lat[2 * b] = now_ns();
            if (prog == 'D') n4_forward_dense(&G.m, xb, M, &o, stg ? st : NULL);
            else n4_forward_skip(xb, M, &o, stg ? st : NULL);
            if (stg) {
                static const int to[5] = { N_QUANT, N_L1, N_L1_POST, N_L2, N_L2_POST };
                for (int k = 0; k < 5; k++) stg[to[k]] += st[k + 1] - st[k];
            }
        }
#endif
        lat[2 * b + 1] = now_ns();
    }
    return now_ns() - t_start;
}

/* Development only: the shared stages alone, `reps` times over n images. ns in res[3]. */
void n4_time_shared(const float *x, int n, const int32_t *acc1, const int32_t *acc2, int reps,
                    int8_t *xq, int8_t *a1q, int32_t *scores, int32_t *pred, int64_t *res) {
    for (int r = 0; r < reps; r++) {
        int64_t t0 = now_ns();
        sh_quantize(x, (long)n * IN_K, G.m.s_x, xq);
        int64_t t1 = now_ns();
        sh_relu_requant(acc1, n, &G.m, a1q);
        int64_t t2 = now_ns();
        sh_rescale(acc2, n, &G.m, scores, pred);
        res[0] += t1 - t0;
        res[1] += t2 - t1;
        res[2] += now_ns() - t2;
    }
}
