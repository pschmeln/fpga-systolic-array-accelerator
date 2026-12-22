/*
 * x4_fabric_sim.c -- PC only (not board evidence). A software model of the X1b
 * wrapper + AXI DMA, as seen through their registers, so the X4 C host driver
 * (sw/x4_chost/x4_host.c built with -DX4_SIM) can be run and mutation-checked on
 * the PC against the golden model.
 *
 * What it models (the same contract the RTL testbench checks, tb/tb_systolic_axi.cpp):
 *   - MM2S: writing MM2S_LENGTH appends the bytes [SA, SA+LEN) to the input stream
 *     and marks a TLAST after the last byte; the transfer completes at once
 *     (MM2S_DMASR = IDLE | IOC).
 *   - START (CTRL bit 0) with M >= 1, KT >= 1 (and M <= 1024 if KT > 1) begins a job
 *     at the current stream position; ignored while a job runs.
 *   - A job needs KT*(8+M) beats of 8 bytes: per pass 8 weight rows W[7]..W[0],
 *     then M activation rows. The output (M x 8 int32, the int32-wrapped sum of the
 *     KT tile products) is written at S2MM_DA only on the 3rd read of S2MM_DMASR
 *     after the job's input is complete (so a driver that does not poll reads stale
 *     data), and only if S2MM was armed with LENGTH = 32*M; then S2MM_DMASR =
 *     IDLE | IOC and STATUS = DONE | TLAST_ERR<<2 (TLAST_ERR: a TLAST that is not on
 *     the job's last beat, or none there).
 *   - Counters: CYC_ADV = KT*(M+14), CYC_TOTAL = (KT-1)*(M+23) + 23 + 4M, waits 0.
 *   - DMASR IOC is write-1-to-clear.
 *   - Stale IDLE: the first 2 reads of S2MM_DMASR after S2MM_LENGTH is written still
 *     show IDLE = 1 from the previous transfer (models an AXI read overtaking the
 *     earlier write; the hazard the driver's clear-IOC / poll-IOC handshake avoids).
 *     A driver that polls IDLE instead of IOC therefore reads the output too early.
 * Anything outside the contract (unmapped address, wrong S2MM length, bytes left
 * over at the end of a job, START refused) counts in x4sim_errors.
 */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef struct { uint32_t pa; uint8_t *va; uint32_t len; } Map;
static Map maps[1024];
static int nmaps;

int x4sim_errors, x4sim_jobs, x4sim_xfers, x4sim_refused;
static uint32_t regs_w[16], regs_d[32];
static uint8_t *stream;
static size_t scap, shead, stail;
static size_t *tl;                 /* stream offsets just after a TLAST */
static size_t ntl, tlcap;
static int busy, polls_after, idle_lag;
static uint32_t job_M, job_KT;

void x4sim_reset(void) {
    nmaps = 0;
    x4sim_errors = x4sim_jobs = x4sim_xfers = x4sim_refused = 0;
    memset(regs_w, 0, sizeof regs_w);
    memset(regs_d, 0, sizeof regs_d);
    regs_w[0x20 >> 2] = 1;                       /* KT resets to 1 */
    regs_d[0x04 >> 2] = 0x2;                     /* both channels idle */
    regs_d[0x34 >> 2] = 0x2;
    shead = stail = 0;
    ntl = 0;
    busy = 0;
    idle_lag = 0;
}

void x4sim_map(uint32_t pa, void *va, uint32_t len) {
    if (nmaps < 1024) maps[nmaps++] = (Map){ pa, va, len };
    else x4sim_errors++;                         /* never drop a mapping silently */
}

static uint8_t *v(uint32_t pa, uint32_t len) {
    for (int i = 0; i < nmaps; i++)
        if (pa >= maps[i].pa && (uint64_t)pa + len <= (uint64_t)maps[i].pa + maps[i].len)
            return maps[i].va + (pa - maps[i].pa);
    x4sim_errors++;
    return NULL;
}

static void push(const uint8_t *p, uint32_t len) {
    if (stail + len > scap) {
        scap = (stail + len) * 2;
        stream = realloc(stream, scap);
    }
    memcpy(stream + stail, p, len);
    stail += len;
    if (ntl == tlcap) {
        tlcap = tlcap ? tlcap * 2 : 1024;
        tl = realloc(tl, tlcap * sizeof *tl);
    }
    tl[ntl++] = stail;
}

static void finish(void) {
    const uint32_t M = job_M, KT = job_KT;
    const size_t need = (size_t)KT * (8 + M) * 8;
    int32_t *acc = calloc((size_t)M * 8, 4);
    for (uint32_t k = 0; k < KT; k++) {
        const int8_t *p = (const int8_t *)stream + shead + (size_t)k * (8 + M) * 8;
        for (uint32_t m = 0; m < M; m++)
            for (int j = 0; j < 8; j++) {
                uint32_t s = (uint32_t)acc[m * 8 + j];
                for (int i = 0; i < 8; i++)          /* beat b holds W[7-b] */
                    s += (uint32_t)((int32_t)p[(8 + m) * 8 + i] * (int32_t)p[(7 - i) * 8 + j]);
                acc[m * 8 + j] = (int32_t)s;         /* int32 wrap, as acc_mem */
            }
    }
    int tlerr = 1;                                    /* missing TLAST on the last beat */
    for (size_t i = 0; i < ntl; i++) {
        if (tl[i] <= shead || tl[i] > shead + need) continue;
        if (tl[i] == shead + need) tlerr &= ~1; else tlerr |= 2;
    }
    if (regs_d[0x58 >> 2] != 32 * M) x4sim_errors++;
    uint8_t *dst = v(regs_d[0x48 >> 2], 32 * M);
    if (dst) memcpy(dst, acc, (size_t)32 * M);
    free(acc);
    shead += need;
    if (shead == stail) { shead = stail = 0; ntl = 0; }
    regs_d[0x34 >> 2] = 0x2 | 0x1000;                 /* S2MM idle + IOC */
    regs_w[0x04 >> 2] = 0x1 | (tlerr ? 0x4 : 0);
    regs_w[0x0C >> 2] = (KT - 1) * (M + 23) + 23 + 4 * M;
    regs_w[0x10 >> 2] = KT * (M + 14);
    regs_w[0x14 >> 2] = regs_w[0x18 >> 2] = 0;
    busy = 0;
    x4sim_jobs++;
}

uint32_t x4sim_rd(int dev, uint32_t off) {
    if (dev == 0) {
        if (off == 0x1C) return 0x08200808;
        if (off == 0x24) return 1024;
        return regs_w[(off >> 2) & 15];
    }
    if (off == 0x34 && busy && regs_d[0x58 >> 2] && stail - shead >= (size_t)job_KT * (8 + job_M) * 8)
        if (++polls_after >= 3) finish();
    if (off == 0x34 && idle_lag > 0) {
        idle_lag--;
        return regs_d[0x34 >> 2] | 0x2;               /* stale IDLE from the last transfer */
    }
    return regs_d[(off >> 2) & 31];
}

void x4sim_wr(int dev, uint32_t off, uint32_t val) {
    if (dev == 0) {
        if (off == 0x00) {
            if (!(val & 1)) return;
            uint32_t M = regs_w[0x08 >> 2], KT = regs_w[0x20 >> 2];
            if (busy || M == 0 || KT == 0 || (KT > 1 && M > 1024)) { x4sim_refused++; x4sim_errors++; return; }
            busy = 1;
            polls_after = 0;
            job_M = M;
            job_KT = KT;
            regs_w[0x04 >> 2] = 0x2;                 /* BUSY; bytes already queued belong to it */
            return;
        }
        if (busy && (off == 0x08 || off == 0x20)) return;   /* ignored while busy */
        regs_w[(off >> 2) & 15] = val;
        return;
    }
    switch (off) {
    case 0x04: regs_d[0x04 >> 2] &= ~(val & 0x7000); return;      /* W1C */
    case 0x34: regs_d[0x34 >> 2] &= ~(val & 0x7000); return;
    case 0x28: {
        uint8_t *p = v(regs_d[0x18 >> 2], val);
        if (p) push(p, val);
        x4sim_xfers++;
        regs_d[0x28 >> 2] = val;
        regs_d[0x04 >> 2] |= 0x2 | 0x1000;
        return;
    }
    case 0x58:
        regs_d[0x58 >> 2] = val;
        regs_d[0x34 >> 2] &= ~0x2u;
        idle_lag = 2;
        return;
    default:
        regs_d[(off >> 2) & 31] = val;
    }
}

/* leftover input bytes after the last job: a driver error */
int x4sim_leftover(void) { return (int)(stail - shead); }
