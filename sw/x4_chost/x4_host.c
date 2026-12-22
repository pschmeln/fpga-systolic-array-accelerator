/*
 * x4_host.c -- X4: a C host driver for the X1b overlay.
 *
 * WHAT THIS IS
 * ------------
 * The X1b accelerator system ran its host side in Python/NumPy on the A9
 * (sw/x1b_kacc.py). E7 showed that hand-written NEON C on the same A9 beats that
 * system 3.5x end to end, and that the Python host, not the array, sets the time.
 * X4 replaces the Python host with compiled C around the SAME overlay
 * (overlays/x1b, unchanged RTL), so the comparison with E7 is C against C.
 *
 * One call of x4_run() does, per batch of M images, everything E7's forward()
 * does, with the two matmuls on the fabric:
 *
 *   quantize      float32 pixels -> xq (E7's NEON code, same arithmetic)
 *   l1_fill       xq -> the layer-1 DMA input buffer (layout below)
 *   l1_jobs       8 jobs, KT = 98 passes each (one per 8-column output block)
 *   l1_read       finished int32 sums (Ct, M, 8) -> acc1 (M, 64) + bias
 *   l1_post       ReLU + requantize -> a1q (E7's code)
 *   l2_fill       a1q -> the layer-2 DMA input buffer
 *   l2_jobs       2 jobs, KT = 8
 *   l2_read       -> acc2 (M, 10) + bias
 *   l2_post       class rescale + argmax (E7's code)
 *
 * Python (sw/x4_chost.py) only loads the overlay, allocates the DMA buffers once
 * (pynq allocate(cacheable=False)), writes the weight tiles into them once, and
 * calls x4_run() once per timed repeat. The time is taken here, in C, with
 * clock_gettime(CLOCK_MONOTONIC) around each batch, exactly as E7 does.
 *
 * TWO ACTIVATION LAYOUTS (RV1 R-11)
 * ---------------------------------
 *   rep8   the X1b layout: input buffer (Ct, Kt, 8+M, 8) int8, weight tiles
 *          pre-written; job c = slice c, ONE DMA transfer per job. Every job
 *          streams the same activations, so the A9 writes each image's 784 bytes
 *          8 times (once per column block). Baseline of record.
 *   share  activations written ONCE: (Kt, M, 8); weight tiles in their own buffer
 *          (Ct, Kt, 8, 8). Each pass of a job is fed by two MM2S transfers (64 B
 *          of weights, then 8M B of activations), so 2*KT transfers per job. The
 *          DMA still reads the activations 8 times (the fabric has no on-chip
 *          activation reuse); only the CPU's copy is removed. Every transfer ends
 *          with TLAST, so the wrapper sets STATUS.TLAST_ERR (informational: the
 *          wrapper counts beats; see rtl/systolic_axi.v). Expected STATUS = 0x5.
 *
 * DMA BUFFERS ARE NOT CACHED
 * --------------------------
 * allocate(cacheable=False) maps the buffers non-cacheable, so the CPU's writes go
 * to DDR without any cache flush (user space cannot clean the ARMv7 data cache to
 * the point of coherency anyway). What is needed instead:
 *   - a DSB after the fill and before the register write that starts the DMA,
 *     so the buffered writes have reached memory before the DMA reads them;
 *   - a DSB after the last job, before the output buffer is read.
 * Fill and read-out go through a small CACHED staging buffer and memcpy, so the
 * uncached memory sees long sequential bursts (glibc's memcpy) instead of
 * one 8-byte access at a time.
 *
 * WAITING FOR A DMA TRANSFER (why IOC, not IDLE)
 * ----------------------------------------------
 * The Python drivers poll the DMA's IDLE bit. In C the poll can follow the register
 * write that starts the transfer by a few nanoseconds, and an AXI read can overtake
 * an earlier AXI write (separate channels), so IDLE could still read 1 from the
 * PREVIOUS transfer. This driver therefore clears the IOC (interrupt on complete)
 * status bit (write 1 to clear), reads it back until it reads 0 (proves the clear
 * landed), programs the transfer, and polls until IOC = 1 again. IOC_Irq is set on
 * completion whether or not the interrupt is enabled (PG021, DMASR bit 12).
 *
 * Also in this library (controls for the same session, so that everything is
 * timed by the same code in the same process): e7_run() runs E7's forward_neon
 * (sw/e7_cpu/mlp_neon.c, compiled unchanged with E7's flags) on 1 or 2 cores with
 * E7's batch split and timing.
 *
 * PC build (sw/pc_sim/x4_pc_check.py): -DX4_SIM routes every register access to a
 * software model of the X1b wrapper + DMA (sw/pc_sim/x4_fabric_sim.c). Without
 * __ARM_NEON the quantize uses E7's scalar quant_px (proven bit-equal in E7); all
 * other code is the same on both builds.
 *
 * CHECKS BUILT IN (results/x4/prediction_addendum_2026-12-22.txt)
 *   counted mode   every job's counters (C3), plus N15: MM2S IDLE before every MM2S
 *                  program and read-back of every DMA address; share layout: a K1
 *                  probe job (KT = 1, M = 1, known answer) after every batch
 *   x4_time_job    T1: one job, START write to S2MM IOC, wall time vs CYC_TOTAL
 *   -DX4_NO_BARRIER  O2 negative control only: both DSBs removed (never timed)
 * The X4 path contains no CPU matmul (F2, checked in the disassembly by build.sh);
 * the probe's expected answer is computed by the caller for that reason.
 * No per-image int32 overflow check (RV1 R-17): the bound check B1 on the model
 * shows no int8 input can overflow either layer (sw/pc_sim/x4_pc_check.py).
 */
#define _GNU_SOURCE
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#ifdef __ARM_NEON
#include <arm_neon.h>
#endif
#include "mlp.h"

/* X1b wrapper registers (rtl/systolic_axi.v) */
#define W_CTRL 0x00
#define W_STATUS 0x04
#define W_M 0x08
#define W_CYC_TOTAL 0x0C
#define W_CYC_ADV 0x10
#define W_IN_WAIT 0x14
#define W_OUT_WAIT 0x18
#define W_INFO 0x1C
#define W_KT 0x20
/* AXI DMA, simple (direct register) mode, 32-bit addresses (PG021) */
#define D_MM2S_SR 0x04
#define D_MM2S_SA 0x18
#define D_MM2S_LEN 0x28
#define D_S2MM_SR 0x34
#define D_S2MM_DA 0x48
#define D_S2MM_LEN 0x58
#define SR_IDLE 0x0002u
#define SR_ERR 0x0070u
#define SR_IOC 0x1000u

#define TN 8                  /* array size */
#define POLL_LIMIT 20000000   /* polls per wait before giving up (many seconds) */
#define MAXM 1024             /* M_MAX of the X1b wrapper */
#define MAXJOBS 100000       /* every job of a 10,000-image run at M = 1 (addendum N13) */

#ifdef X4_SIM
uint32_t x4sim_rd(int dev, uint32_t off);
void x4sim_wr(int dev, uint32_t off, uint32_t v);
#define WRW(o, v) x4sim_wr(0, (o), (uint32_t)(v))
#define RDW(o) x4sim_rd(0, (o))
#define WRD(o, v) x4sim_wr(1, (o), (uint32_t)(v))
#define RDD(o) x4sim_rd(1, (o))
#define DSB_W() __sync_synchronize()
#define DSB_R() __sync_synchronize()
#elif defined(X4_NO_BARRIER)
/* negative control only (addendum O2): the same driver with both barriers removed */
#define WRW(o, v) (G.wr[(o) >> 2] = (uint32_t)(v))
#define RDW(o) (G.wr[(o) >> 2])
#define WRD(o, v) (G.dr[(o) >> 2] = (uint32_t)(v))
#define RDD(o) (G.dr[(o) >> 2])
#define DSB_W() __asm__ volatile("" ::: "memory")
#define DSB_R() __asm__ volatile("" ::: "memory")
#else
#define WRW(o, v) (G.wr[(o) >> 2] = (uint32_t)(v))
#define RDW(o) (G.wr[(o) >> 2])
#define WRD(o, v) (G.dr[(o) >> 2] = (uint32_t)(v))
#define RDD(o) (G.dr[(o) >> 2])
#define DSB_W() __asm__ volatile("dsb st" ::: "memory")
#define DSB_R() __asm__ volatile("dsb sy" ::: "memory")
#endif

/* One layer at one batch size. Filled in by Python (ctypes Structure, same order). */
typedef struct {
    int8_t *in;     uint32_t in_pa;    /* rep8: (Ct, Kt, 8+M, 8); share: (Kt, M, 8) activations */
    int8_t *w;      uint32_t w_pa;     /* share: (Ct, Kt, 8, 8) flipped weight tiles; rep8: unused */
    int32_t *out;   uint32_t out_pa;   /* (Ct, M, 8) finished sums */
    int32_t Kt, Ct, M, C;              /* C = real output columns (64, 10) */
} Layer;

/* One record per job in counted mode (int32 each, read by Python as a NumPy array).
 * J_MM2S_BUSY: MM2S transfers of this job programmed while MM2S_SR.IDLE was 0
 * J_ADDR_BAD:  read-backs of S2MM_DA / MM2S_SA that differed from what was written
 * (addendum N15; both must be 0). */
enum { J_LAYER, J_M, J_KT, J_STATUS, J_CYC, J_ADV, J_INW, J_OUTW, J_S2MM_LEN, J_MM2S_SR,
       J_S2MM_SR, J_XFERS, J_POLLS, J_MM2S_BUSY, J_ADDR_BAD, J_NF };

static struct {
    volatile uint32_t *wr, *dr;
    Model m;
    int ready;
    int32_t jobs[MAXJOBS][J_NF];
    int njobs;
    int64_t polls;
    char err[256];
    int8_t gat[MAXM * TN];         /* cached staging for the fill */
    int32_t rd[MAXM * TN];         /* cached staging for the read-out */
    int mm2s_busy, addr_bad;       /* N15 counters of the current job (counted mode) */
    /* K1 probe job (counted share mode): 8 weight rows + 1 activation row, uncached */
    int8_t *pr_in; uint32_t pr_in_pa; int32_t *pr_out; uint32_t pr_out_pa;
    int32_t pr_want[TN];           /* its answer, computed by Python (no matmul in X4 code) */
    int probe_runs, probe_bad;
} G;

int64_t now_ns(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (int64_t)t.tv_sec * 1000000000LL + t.tv_nsec;
}

const char *x4_error(void) { return G.err; }
int x4_njobs(void) { return G.njobs; }
const int32_t *x4_jobs(void) { return &G.jobs[0][0]; }
int64_t x4_polls(void) { return G.polls; }
int x4_job_fields(void) { return J_NF; }
int x4_layer_size(void) { return (int)sizeof(Layer); }
int x4_probe_runs(void) { return G.probe_runs; }
int x4_probe_bad(void) { return G.probe_bad; }
void x4_set_probe(int8_t *in, uint32_t in_pa, int32_t *out, uint32_t out_pa,
                  const int32_t *want) {
    G.pr_in = in; G.pr_in_pa = in_pa; G.pr_out = out; G.pr_out_pa = out_pa;
    memcpy(G.pr_want, want, sizeof G.pr_want);
}

/* ------------------------------------------------------------------ setup */
int x4_init(void *wr, void *dr, const int8_t *W1q, const int8_t *W2q, const int32_t *b1q,
            const int32_t *b2q, const int32_t *m1_mult, const int32_t *m1_shift,
            const int32_t *m2_mult, const int32_t *m2_shift, double s_x) {
    Model *m = &G.m;
    G.wr = wr;
    G.dr = dr;
    memcpy(m->W1q, W1q, sizeof m->W1q);
    memcpy(m->W2q, W2q, sizeof m->W2q);
    /* E7's packing for forward_neon (control only; X4 itself does not use it) */
    for (int b = 0; b < HID / 16; b++)
        for (int k = 0; k < IN_K; k++)
            for (int j = 0; j < 16; j++)
                m->W1k[(b * IN_K + k) * 16 + j] = m->W1q[k * HID + 16 * b + j];
    for (int k = 0; k < HID; k++)
        for (int j = 0; j < NCLS_P; j++)
            m->W2k[k * NCLS_P + j] = j < NCLS ? m->W2q[k * NCLS + j] : 0;
    memcpy(m->b1q, b1q, sizeof m->b1q);
    memcpy(m->b2q, b2q, sizeof m->b2q);
    memcpy(m->m1_mult, m1_mult, sizeof m->m1_mult);
    memcpy(m->m1_shift, m1_shift, sizeof m->m1_shift);
    memcpy(m->m2_mult, m2_mult, sizeof m->m2_mult);
    memcpy(m->m2_shift, m2_shift, sizeof m->m2_shift);
    m->s_x = (float)s_x;
    /* the same preconditions E7 checks (sw/e7_cpu/e7_main.c) */
    for (int i = 0; i < IN_K * HID; i++)
        if (m->W1q[i] < -QMAX) { snprintf(G.err, sizeof G.err, "W1q has -128"); return -1; }
    for (int i = 0; i < HID * NCLS; i++)
        if (m->W2q[i] < -QMAX) { snprintf(G.err, sizeof G.err, "W2q has -128"); return -1; }
    for (int j = 0; j < HID + NCLS; j++) {
        int n = j < HID ? m->m1_shift[j] : m->m2_shift[j - HID];
        int64_t m0 = j < HID ? m->m1_mult[j] : m->m2_mult[j - HID];
        if (n < -1 || n > 40 || m0 < 0) {
            snprintf(G.err, sizeof G.err, "requant constant out of range: j %d", j);
            return -1;
        }
    }
    G.ready = 1;
    return 0;
}

/* ------------------------------------------------------------- quantize */
#ifdef __ARM_NEON
/* E7's q16 (sw/e7_cpu/mlp_neon.c), unchanged: clip, round half to even, convert, narrow */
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
#endif

static void quantize(const float *x, int M, int8_t *xq) {
    const float sx = G.m.s_x;
    const long nx = (long)M * IN_K;
#ifdef __ARM_NEON
    for (long i = 0; i < nx; i += 16) {       /* E7's loop: IN_K = 49 * 16 */
        float v[16];
        for (int t = 0; t < 16; t++)
            v[t] = x[i + t] / sx;             /* IEEE float32 divide on the VFP */
        vst1q_s8(xq + i, q16(v));
    }
#else
    for (long i = 0; i < nx; i++)
        xq[i] = quant_px(x[i], sx);           /* E7's scalar version, same result */
#endif
}

/* ------------------------------------------------------------------ fill */
/* Activations a (M x K, row-major, K = Kt*8) into the DMA input buffer.
 * For each k-tile, the M rows of 8 bytes are gathered into the cached staging
 * buffer once, then copied with memcpy to every place the layout needs them:
 *   rep8:  Ct places, block (c, k) at in + ((c*Kt + k)*(8+M) + 8)*8
 *   share: one place, in + k*M*8                                               */
static void fill(const Layer *L, int share, const int8_t *a) {
    const int M = L->M, Kt = L->Kt, K = L->Kt * TN;
    const size_t blk = (size_t)M * TN;
    for (int k = 0; k < Kt; k++) {
        for (int r = 0; r < M; r++)
            memcpy(G.gat + (size_t)r * TN, a + (size_t)r * K + (size_t)k * TN, TN);
        if (share)
            memcpy(L->in + (size_t)k * blk, G.gat, blk);
        else
            for (int c = 0; c < L->Ct; c++)
                memcpy(L->in + ((size_t)(c * Kt + k) * (TN + M) + TN) * TN, G.gat, blk);
    }
}

/* ------------------------------------------------------------- read-out */
/* Finished sums (Ct, M, 8) int32 -> acc (M, C) int32 + bias. One memcpy per column
 * block from the uncached buffer into cached staging, then the re-order. */
static void read_out(const Layer *L, const int32_t *bias, int32_t *acc) {
    const int M = L->M, C = L->C;
    for (int c = 0; c < L->Ct; c++) {
        memcpy(G.rd, L->out + (size_t)c * M * TN, (size_t)M * TN * 4);
        const int nc = C - c * TN < TN ? C - c * TN : TN;
        const int32_t *b = bias + c * TN;
        for (int r = 0; r < M; r++) {
            int32_t *d = acc + (size_t)r * C + c * TN;
            const int32_t *s = G.rd + (size_t)r * TN;
            for (int j = 0; j < nc; j++)
                d[j] = s[j] + b[j];
        }
    }
}

/* ------------------------------------------------------------------ jobs */
static int fail(int rc, const char *fmt, uint32_t a, uint32_t b) {
    snprintf(G.err, sizeof G.err, fmt, a, b);
    return rc;
}

/* Clear IOC (write 1), read back until it reads 0. */
static int clear_ioc(uint32_t sr) {
    WRD(sr, SR_IOC);
    for (int p = 0; p < 1000; p++)
        if (!(RDD(sr) & SR_IOC))
            return 0;
    return fail(-3, "DMASR 0x%02x: IOC did not clear (%u)", sr, 0);
}

/* Poll until IOC = 1; error bits stop it. Returns polls (> 0) or < 0. */
static int wait_ioc(uint32_t sr) {
    for (int p = 1; p <= POLL_LIMIT; p++) {
        uint32_t s = RDD(sr);
        if (s & SR_ERR)
            return fail(-2, "DMASR 0x%02x error bits: 0x%x", sr, s);
        if (s & SR_IOC)
            return p;
    }
    return fail(-1, "DMASR 0x%02x: no completion after many polls (last 0x%x)", sr, RDD(sr));
}

static int record(const Layer *L, int layer, int xfers, int polls) {
    if (G.njobs >= MAXJOBS)
        return fail(-4, "more than %u counted jobs %u", MAXJOBS, 0);
    int32_t *j = G.jobs[G.njobs++];
    j[J_LAYER] = layer;
    j[J_M] = L->M;
    j[J_KT] = L->Kt;
    j[J_STATUS] = (int32_t)RDW(W_STATUS);
    j[J_CYC] = (int32_t)RDW(W_CYC_TOTAL);
    j[J_ADV] = (int32_t)RDW(W_CYC_ADV);
    j[J_INW] = (int32_t)RDW(W_IN_WAIT);
    j[J_OUTW] = (int32_t)RDW(W_OUT_WAIT);
    j[J_S2MM_LEN] = (int32_t)RDD(D_S2MM_LEN);
    j[J_MM2S_SR] = (int32_t)RDD(D_MM2S_SR);
    j[J_S2MM_SR] = (int32_t)RDD(D_S2MM_SR);
    j[J_XFERS] = xfers;
    j[J_POLLS] = polls;
    j[J_MM2S_BUSY] = G.mm2s_busy;
    j[J_ADDR_BAD] = G.addr_bad;
    return 0;
}

/* All Ct jobs of one layer. */
static int run_layer(const Layer *L, int share, int counted, int layer) {
    const uint32_t M = (uint32_t)L->M, Kt = (uint32_t)L->Kt;
    const uint32_t olen = M * TN * 4;
    const uint32_t ilen = Kt * (TN + M) * TN;      /* rep8: one job's input slice */
    int rc, polls_all = 0;
    DSB_W();                                       /* the fill has reached DDR */
    WRW(W_M, M);                                   /* once per layer per batch */
    WRW(W_KT, Kt);
    for (uint32_t c = 0; c < (uint32_t)L->Ct; c++) {
        int polls = 0, xfers = 0;
        G.mm2s_busy = G.addr_bad = 0;
        if ((rc = clear_ioc(D_S2MM_SR)) < 0) return rc;
        WRD(D_S2MM_DA, L->out_pa + c * olen);      /* arm S2MM (finished sums) */
        if (counted) G.addr_bad += RDD(D_S2MM_DA) != L->out_pa + c * olen;
        WRD(D_S2MM_LEN, olen);
        if (!share) {
            /* X1b order: S2MM, MM2S (all KT passes in one transfer), START */
            if (counted) G.mm2s_busy += !(RDD(D_MM2S_SR) & SR_IDLE);
            WRD(D_MM2S_SA, L->in_pa + c * ilen);
            if (counted) G.addr_bad += RDD(D_MM2S_SA) != L->in_pa + c * ilen;
            WRD(D_MM2S_LEN, ilen);
            WRW(W_CTRL, 1);
            xfers = 1;
        } else {
            WRW(W_CTRL, 1);                        /* START; input arrives pass by pass */
            for (uint32_t k = 0; k < Kt; k++) {
                if ((rc = clear_ioc(D_MM2S_SR)) < 0) return rc;
                if (counted) G.mm2s_busy += !(RDD(D_MM2S_SR) & SR_IDLE);
                WRD(D_MM2S_SA, L->w_pa + (c * Kt + k) * TN * TN);   /* 8 weight rows */
                if (counted) G.addr_bad += RDD(D_MM2S_SA) != L->w_pa + (c * Kt + k) * TN * TN;
                WRD(D_MM2S_LEN, TN * TN);
                if ((rc = wait_ioc(D_MM2S_SR)) < 0) return rc;
                polls += rc;
                if ((rc = clear_ioc(D_MM2S_SR)) < 0) return rc;
                if (counted) G.mm2s_busy += !(RDD(D_MM2S_SR) & SR_IDLE);
                WRD(D_MM2S_SA, L->in_pa + k * M * TN);              /* M activation rows */
                if (counted) G.addr_bad += RDD(D_MM2S_SA) != L->in_pa + k * M * TN;
                WRD(D_MM2S_LEN, M * TN);
                if ((rc = wait_ioc(D_MM2S_SR)) < 0) return rc;
                polls += rc;
                xfers += 2;
            }
        }
        if ((rc = wait_ioc(D_S2MM_SR)) < 0) return rc;
        polls += rc;
        polls_all += polls;
        if (counted && (rc = record(L, layer, xfers, polls)) < 0) return rc;
    }
    uint32_t err = (RDD(D_MM2S_SR) | RDD(D_S2MM_SR)) & SR_ERR;   /* once per layer */
    if (err)
        return fail(-2, "DMA error bits 0x%x after layer %u", err, (uint32_t)layer);
    G.polls += polls_all;
    DSB_R();                                       /* output reads after completion */
    return 0;
}

/* ----------------------------------------------------------------- batch */
enum { ST_QUANT, ST_L1_FILL, ST_L1_JOBS, ST_L1_READ, ST_L1_POST, ST_L2_FILL, ST_L2_JOBS,
       ST_L2_READ, ST_L2_POST, ST_N };

static int batch(const Layer *L1, const Layer *L2, int share, int counted, const float *x,
                 Out *o, int64_t *st) {
    const Model *m = &G.m;
    const int M = L1->M;
    int rc;
    if (st) st[0] = now_ns();
    quantize(x, M, o->xq);
    if (st) st[1] = now_ns();
    fill(L1, share, o->xq);
    if (st) st[2] = now_ns();
    if ((rc = run_layer(L1, share, counted, 1)) < 0) return rc;
    if (st) st[3] = now_ns();
    read_out(L1, m->b1q, o->acc1);
    if (st) st[4] = now_ns();
    for (int r = 0; r < M; r++)                    /* ReLU + requant: E7's loop */
        for (int j = 0; j < HID; j++) {
            int32_t a = o->acc1[(long)r * HID + j];
            if (a < 0) a = 0;
            int64_t v = requant(a, m->m1_mult[j], m->m1_shift[j]);
            if (v > QMAX) v = QMAX;
            if (v < 0) v = 0;
            o->a1q[(long)r * HID + j] = (int8_t)v;
        }
    if (st) st[5] = now_ns();
    fill(L2, share, o->a1q);
    if (st) st[6] = now_ns();
    if ((rc = run_layer(L2, share, counted, 2)) < 0) return rc;
    if (st) st[7] = now_ns();
    read_out(L2, m->b2q, o->acc2);
    if (st) st[8] = now_ns();
    for (int r = 0; r < M; r++) {                  /* rescale + argmax: E7's loop */
        int32_t *s = o->scores + (long)r * NCLS;
        for (int j = 0; j < NCLS; j++)
            s[j] = (int32_t)requant(o->acc2[(long)r * NCLS + j], m->m2_mult[j], m->m2_shift[j]);
        int best = 0;
        for (int j = 1; j < NCLS; j++)
            if (s[j] > s[best]) best = j;
        o->pred[r] = best;
    }
    if (st) st[9] = now_ns();
    return 0;
}

/* K1 probe (counted share mode, after every batch): one KT = 1, M = 1 job with known
 * data. If the share batch left input bytes in the stream, or MM2S is not idle, the
 * probe gets the wrong bytes and its answer is wrong. Not timed (counted mode only). */
static int probe(void) {
    int rc;
    if (!G.pr_in) return fail(-8, "probe buffers not set %u%u", 0, 0);
    G.probe_runs++;
    int bad = !(RDD(D_MM2S_SR) & SR_IDLE);
    memset(G.pr_out, 0x7F, 32);
    DSB_W();
    WRW(W_M, 1);
    WRW(W_KT, 1);
    if ((rc = clear_ioc(D_S2MM_SR)) < 0) return rc;
    WRD(D_S2MM_DA, G.pr_out_pa);
    WRD(D_S2MM_LEN, 32);
    WRD(D_MM2S_SA, G.pr_in_pa);
    WRD(D_MM2S_LEN, 9 * TN);
    WRW(W_CTRL, 1);
    if ((rc = wait_ioc(D_S2MM_SR)) < 0) return rc;
    DSB_R();
    for (int j = 0; j < TN; j++)                   /* rows 0..7 = W[7-r], row 8 = a */
        bad |= G.pr_out[j] != G.pr_want[j];
    bad |= RDW(W_STATUS) != 0x1u;
    G.probe_bad += bad;
    return 0;
}

static int check_layer(const Layer *L, int K, int C, int M) {
    if (L->M != M || L->Kt * TN != K || L->C != C || L->Ct != (C + TN - 1) / TN
        || M < 1 || M > MAXM)
        return fail(-5, "layer shape mismatch (M %u, K %u)", (uint32_t)M, (uint32_t)K);
    return 0;
}

/* mode bit 0: share layout; bit 1: per-stage timestamps; bit 2: counted (read and
 * record every job's counters). n images, batches of M (n % M == 0).
 * stg[ST_N] accumulates per-stage ns. Returns the sum of the per-batch times (ns),
 * or < 0 on an error (x4_error() says which). */
int64_t x4_run(int mode, const Layer *L1, const Layer *L2, const float *x, int n, int M,
               int8_t *xq, int32_t *acc1, int8_t *a1q, int32_t *acc2, int32_t *scores,
               int32_t *pred, int64_t *stg) {
    const int share = mode & 1, timed = (mode >> 1) & 1, counted = (mode >> 2) & 1;
    int rc;
    G.err[0] = 0;
    G.njobs = 0;
    G.polls = 0;
    G.probe_runs = G.probe_bad = 0;
    if (!G.ready) return fail(-6, "x4_init not called %u%u", 0, 0);
    if (M < 1 || n % M) return fail(-5, "n %u not a multiple of M %u", (uint32_t)n, (uint32_t)M);
    if ((rc = check_layer(L1, IN_K, HID, M)) < 0 || (rc = check_layer(L2, HID, NCLS, M)) < 0)
        return rc;
    if (timed)
        for (int k = 0; k < ST_N; k++)
            if (stg[k]) return fail(-9, "stage accumulators not zeroed (stage %u) %u", (uint32_t)k, 0);
    Out all = { xq, acc1, a1q, acc2, scores, pred };
    int64_t total = 0;
    for (int s = 0; s < n; s += M) {
        int64_t st[ST_N + 1];
        Out o = out_at(&all, s);
        int64_t t0 = now_ns();
        rc = batch(L1, L2, share, counted, x + (long)s * IN_K, &o, timed ? st : NULL);
        total += now_ns() - t0;
        if (rc < 0) return rc;
        if (counted && share && (rc = probe()) < 0) return rc;
        if (timed)
            for (int k = 0; k < ST_N; k++) stg[k] += st[k + 1] - st[k];
    }
    return total;
}

/* ------------------------------------------------- E7 control (same process) */
#ifdef __ARM_NEON
typedef struct { const float *x; int M; Out o; } E7Job;

static void *e7_worker(void *p) {
    E7Job *j = p;
    forward_neon(&G.m, j->x, j->M, &j->o, NULL);
    return NULL;
}

/* E7's run(): 2 threads split the batch in two halves, one per core (M >= 2) */
static int e7_batch(int threads, const float *x, int M, Out *o, int64_t *st) {
    if (threads == 1 || M < 2) {
        forward_neon(&G.m, x, M, o, st);
        return 0;
    }
    int h = M / 2;
    E7Job j = { x + (long)h * IN_K, M - h, out_at(o, h) };
    pthread_t t;
    if (pthread_create(&t, NULL, e7_worker, &j)) return fail(-7, "pthread_create %u%u", 0, 0);
    forward_neon(&G.m, x, h, o, NULL);
    pthread_join(t, NULL);
    return 0;
}

/* E7 NEON C on 1 or 2 cores, E7's timing (stg[5]: quantize, l1, l1_post, l2, l2_post) */
int64_t e7_run(int threads, int timed, const float *x, int n, int M, int8_t *xq,
               int32_t *acc1, int8_t *a1q, int32_t *acc2, int32_t *scores, int32_t *pred,
               int64_t *stg) {
    G.err[0] = 0;
    if (!G.ready) return fail(-6, "x4_init not called %u%u", 0, 0);
    if (M < 1 || n % M) return fail(-5, "n %u not a multiple of M %u", (uint32_t)n, (uint32_t)M);
    Out all = { xq, acc1, a1q, acc2, scores, pred };
    int64_t total = 0;
    for (int s = 0; s < n; s += M) {
        int64_t st[6];
        Out o = out_at(&all, s);
        int64_t t0 = now_ns();
        int rc = e7_batch(threads, x + (long)s * IN_K, M, &o, timed ? st : NULL);
        total += now_ns() - t0;
        if (rc < 0) return rc;
        if (timed)
            for (int k = 0; k < 5; k++) stg[k] += st[k + 1] - st[k];
    }
    return total;
}
#endif

/* ----------------------------------------------------------- calibration */
static int cmp64(const void *a, const void *b) {
    int64_t x = *(const int64_t *)a, y = *(const int64_t *)b;
    return (x > y) - (x < y);
}

/* Costs the prediction had to guess (its unknowns a-d), measured here:
 * res[0] timer back-to-back median ns          res[1] DMA status read, ns
 * res[2] wrapper register write, ns            res[3] memcpy cached -> uncached, ps/byte
 * res[4] memcpy uncached -> cached, ps/byte    res[5] memcpy cached -> cached, ps/byte
 * res[6] always 0 (keeps the uncached reads from being optimized away)
 * The buffers used: L->in (activation area of a share layer) and L->out. */
int x4_calib(const Layer *L, int64_t *res) {
    enum { NT = 20001 };
    static int64_t t[NT];
    static int8_t cbuf[2][1 << 20];
    for (int i = 0; i < NT; i++) t[i] = now_ns();
    for (int i = 0; i < NT - 1; i++) t[i] = t[i + 1] - t[i];
    qsort(t, NT - 1, sizeof t[0], cmp64);
    res[0] = t[(NT - 1) / 2];
    volatile uint32_t sink = 0;
    int64_t a = now_ns();
    for (int i = 0; i < 10000; i++) sink += RDD(D_S2MM_SR);
    res[1] = (now_ns() - a) / 10000;
    uint32_t mv = RDW(W_M);
    a = now_ns();
    for (int i = 0; i < 10000; i++) WRW(W_M, mv);
    (void)RDW(W_M);                                /* wait for the posted writes */
    res[2] = (now_ns() - a) / 10000;
    size_t nb = (size_t)L->Kt * L->M * TN;         /* share activation area */
    if (nb > sizeof cbuf[0]) nb = sizeof cbuf[0];
    memset(cbuf[0], 1, nb);
    a = now_ns();
    for (int r = 0; r < 10; r++) memcpy(L->in, cbuf[0], nb);
    DSB_W();
    res[3] = (now_ns() - a) * 1000 / (10 * (int64_t)nb);
    size_t no = (size_t)L->Ct * L->M * TN * 4;
    a = now_ns();
    for (int r = 0; r < 10; r++) { memcpy(cbuf[1], L->out, no); sink += cbuf[1][r]; }
    res[4] = (now_ns() - a) * 1000 / (10 * (int64_t)no);
    a = now_ns();
    for (int r = 0; r < 10; r++) { memcpy(cbuf[1], cbuf[0], nb); sink += cbuf[1][r]; }
    res[5] = (now_ns() - a) * 1000 / (10 * (int64_t)nb);
    res[6] = sink & 0;                             /* keeps the reads */
    memset(L->in, 0, nb);
    DSB_W();
    return 0;
}

/* ------------------------------------------------- T1: one job, wall vs counter */
/* Job c of layer L (rep8 layout, input already filled), reps times: the time from the
 * register write that STARTs the wrapper to S2MM IOC seen by the poll, and the
 * wrapper's CYC_TOTAL for the same job. Nothing else happens in between. */
int x4_time_job(const Layer *L, int c, int reps, int64_t *wall_ns, int32_t *cyc) {
    const uint32_t M = (uint32_t)L->M, Kt = (uint32_t)L->Kt;
    const uint32_t olen = M * TN * 4, ilen = Kt * (TN + M) * TN;
    int rc;
    G.err[0] = 0;
    DSB_W();
    for (int r = 0; r < reps; r++) {
        WRW(W_M, M);
        WRW(W_KT, Kt);
        if ((rc = clear_ioc(D_S2MM_SR)) < 0) return rc;
        WRD(D_S2MM_DA, L->out_pa + c * olen);
        WRD(D_S2MM_LEN, olen);
        WRD(D_MM2S_SA, L->in_pa + c * ilen);
        WRD(D_MM2S_LEN, ilen);
        int64_t t0 = now_ns();
        WRW(W_CTRL, 1);
        if ((rc = wait_ioc(D_S2MM_SR)) < 0) return rc;
        wall_ns[r] = now_ns() - t0;
        cyc[r] = (int32_t)RDW(W_CYC_TOTAL);
    }
    DSB_R();
    return 0;
}
