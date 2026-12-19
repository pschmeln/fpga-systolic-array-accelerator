/*
 * e7_main.c -- E7 driver: correctness on all 10,000 images, then timing with the
 * X1a/X1b method, for every C variant, in one process.
 *
 * Usage:  ./e7_mlp <datadir> <outdir> [quick]
 *   datadir: raw little-endian files written by e7_cpu.py from e4_data.npz
 *   outdir : <variant>_M<M>_<tensor>.bin for the 10,000-image runs
 * stdout lines (parsed by e7_cpu.py):
 *   TIMER   back-to-back clock_gettime cost
 *   CHECK10K <variant> <M> <mismatched images> <correct>
 *   REP     M,mode,rep,warmup,n,total_ns,ms_per_image,mismatched,quantize,l1,l1_post,l2,l2_post (ns)
 *
 * Timing method (same as X1a/X1b, sw/x1a_lean.py run_batches): M = 1, 100, 1000 with
 * n = 10, 100, 1000 images per repeat; repeat r uses images r*n .. (r+1)*n-1; 1 warm-up +
 * 7 timed repeats; modes interleaved repeat by repeat; CLOCK_MONOTONIC around each
 * forward() call (float pixels in, class out); ms/image = sum over the repeat / n.
 * Each repeat's outputs are compared with the golden tensors outside the timed region.
 */
#define _GNU_SOURCE
#include <errno.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "mlp.h"

#define NIMG 10000

int64_t now_ns(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (int64_t)t.tv_sec * 1000000000LL + t.tv_nsec;
}

static void die(const char *msg, const char *arg) {
    fprintf(stderr, "e7_mlp: %s %s (%s)\n", msg, arg ? arg : "", strerror(errno));
    exit(2);
}

static void *load(const char *dir, const char *name, size_t bytes) {
    char path[512];
    snprintf(path, sizeof path, "%s/%s", dir, name);
    FILE *f = fopen(path, "rb");
    if (!f) die("cannot open", path);
    void *p = malloc(bytes + 1);
    if (!p) die("out of memory for", path);
    size_t got = fread(p, 1, bytes + 1, f);   /* +1: the file must be exactly `bytes` */
    fclose(f);
    if (got != bytes) {
        fprintf(stderr, "e7_mlp: %s has %zu bytes, expected %zu\n", path, got, bytes);
        exit(2);
    }
    return p;
}

static void save(const char *dir, const char *name, const void *p, size_t bytes) {
    char path[512];
    snprintf(path, sizeof path, "%s/%s", dir, name);
    FILE *f = fopen(path, "wb");
    if (!f || fwrite(p, 1, bytes, f) != bytes) die("cannot write", path);
    fclose(f);
}

static Out out_alloc(int n) {
    Out o = { malloc((size_t)n * IN_K), malloc((size_t)n * HID * 4), malloc((size_t)n * HID),
              malloc((size_t)n * NCLS * 4), malloc((size_t)n * NCLS * 4), malloc((size_t)n * 4) };
    if (!o.xq || !o.acc1 || !o.a1q || !o.acc2 || !o.scores || !o.pred) die("out of memory", "");
    return o;
}

/* number of images [0, n) of `a` that differ from images [off, off+n) of `ref` in any tensor */
static int count_bad(const Out *a, const Out *ref, int off, int n) {
    Out r = out_at(ref, off);
    int bad = 0;
    for (int i = 0; i < n; i++) {
        int ok = !memcmp(a->xq + (long)i * IN_K, r.xq + (long)i * IN_K, IN_K)
              && !memcmp(a->acc1 + (long)i * HID, r.acc1 + (long)i * HID, HID * 4)
              && !memcmp(a->a1q + (long)i * HID, r.a1q + (long)i * HID, HID)
              && !memcmp(a->acc2 + (long)i * NCLS, r.acc2 + (long)i * NCLS, NCLS * 4)
              && !memcmp(a->scores + (long)i * NCLS, r.scores + (long)i * NCLS, NCLS * 4)
              && a->pred[i] == r.pred[i];
        bad += !ok;
    }
    return bad;
}

/* ---------------------------------------------------------------- variants */
typedef struct { const char *name; forward_fn fn; int threads; int stages; } Mode;

static const Mode MODES[] = {
    { "scalar",        forward_scalar,  1, 0 },
    { "autovec",       forward_autovec, 1, 0 },
    { "neon",          forward_neon,    1, 0 },
    { "neon2t",        forward_neon,    2, 0 },
    { "scalar_timed",  forward_scalar,  1, 1 },
    { "autovec_timed", forward_autovec, 1, 1 },
    { "neon_timed",    forward_neon,    1, 1 },
};
#define NMODES (int)(sizeof MODES / sizeof MODES[0])

typedef struct { forward_fn fn; const Model *m; const float *x; int M; Out o; } Job;

static void *worker(void *p) {
    Job *j = p;
    j->fn(j->m, j->x, j->M, &j->o, NULL);
    return NULL;
}

/* one batch of M images; 2 threads: images split in two halves, one per core */
static void run(const Mode *md, const Model *m, const float *x, int M, Out *o, int64_t *st) {
    if (md->threads == 1 || M < 2) {
        md->fn(m, x, M, o, st);
        return;
    }
    int h = M / 2;
    Job j = { md->fn, m, x + (long)h * IN_K, M - h, out_at(o, h) };
    pthread_t t;
    if (pthread_create(&t, NULL, worker, &j)) die("pthread_create", "");
    md->fn(m, x, h, o, NULL);
    pthread_join(t, NULL);
}

static int cmp_i64(const void *a, const void *b) {
    int64_t x = *(const int64_t *)a, y = *(const int64_t *)b;
    return (x > y) - (x < y);
}

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: %s <datadir> <outdir> [quick]\n", argv[0]);
        return 2;
    }
    const char *dd = argv[1], *od = argv[2];
    const int quick = argc > 3 && !strcmp(argv[3], "quick");
    const int REPS = quick ? 2 : 7, WARMUP = 1;

    /* ---- model ---- */
    Model *m = calloc(1, sizeof *m);
    int8_t *w1 = load(dd, "W1q.i8", sizeof m->W1q), *w2 = load(dd, "W2q.i8", sizeof m->W2q);
    memcpy(m->W1q, w1, sizeof m->W1q);
    memcpy(m->W2q, w2, sizeof m->W2q);
    /* packing for the NEON kernel, done once here (not timed, like the fabric's weights) */
    for (int b = 0; b < HID / 16; b++)
        for (int k = 0; k < IN_K; k++)
            for (int j = 0; j < 16; j++)
                m->W1k[(b * IN_K + k) * 16 + j] = m->W1q[k * HID + 16 * b + j];
    for (int k = 0; k < HID; k++)
        for (int j = 0; j < NCLS_P; j++)
            m->W2k[k * NCLS_P + j] = j < NCLS ? m->W2q[k * NCLS + j] : 0;
#define LD(f, n) memcpy(m->f, load(dd, #f ".i32", (n) * 4), (n) * 4)
    LD(b1q, HID); LD(b2q, NCLS); LD(m1_mult, HID); LD(m1_shift, HID);
    LD(m2_mult, NCLS); LD(m2_shift, NCLS);
    double *sx = load(dd, "s_x.f64", 8);
    m->s_x = (float)*sx;
    /* preconditions the kernels rely on (see mlp.h, mlp_neon.c) */
    for (int i = 0; i < IN_K * HID; i++)
        if (m->W1q[i] < -QMAX) { fprintf(stderr, "W1q has -128\n"); return 2; }
    for (int i = 0; i < HID * NCLS; i++)
        if (m->W2q[i] < -QMAX) { fprintf(stderr, "W2q has -128\n"); return 2; }
    for (int j = 0; j < HID + NCLS; j++) {
        int n = j < HID ? m->m1_shift[j] : m->m2_shift[j - HID];
        int64_t m0 = j < HID ? m->m1_mult[j] : m->m2_mult[j - HID];
        if (n < -1 || n > 40 || m0 < 0) {   /* n >= -1 keeps acc * 2^-n * m0 inside int64 */
            fprintf(stderr, "requant constant out of the supported range: j %d m0 %lld n %d\n",
                    j, (long long)m0, n);
            return 2;
        }
    }
    printf("MODEL s_x %.9e (float %.9e)  m1_shift %d..  m2_shift[0] %d\n", *sx, (double)m->s_x,
           m->m1_shift[0], m->m2_shift[0]);

    /* ---- data and golden tensors (PC golden, e4_data.npz ref_test_*) ---- */
    float *x = load(dd, "x_test.f32", (size_t)NIMG * IN_K * 4);
    int32_t *y = load(dd, "y_test.i32", NIMG * 4);
    Out ref = { load(dd, "ref_xq.i8", (size_t)NIMG * IN_K), load(dd, "ref_acc1.i32", (size_t)NIMG * HID * 4),
                load(dd, "ref_a1q.i8", (size_t)NIMG * HID), load(dd, "ref_acc2.i32", (size_t)NIMG * NCLS * 4),
                load(dd, "ref_scores.i32", (size_t)NIMG * NCLS * 4), load(dd, "ref_pred.i32", NIMG * 4) };

    /* ---- timer cost ---- */
    {
        enum { NT = 100000 };
        int64_t *t = malloc(NT * sizeof *t);
        for (int i = 0; i < NT; i++) t[i] = now_ns();
        for (int i = 0; i < NT - 1; i++) t[i] = t[i + 1] - t[i];
        qsort(t, NT - 1, sizeof *t, cmp_i64);
        printf("TIMER clock_gettime(CLOCK_MONOTONIC) back-to-back median %lld ns p5 %lld p95 %lld\n",
               (long long)t[(NT - 1) / 2], (long long)t[(NT - 1) / 20], (long long)t[(NT - 1) * 19 / 20]);
        free(t);
    }
    fflush(stdout);

    /* ---- correctness: all 10,000 images, M = 100 and M = 1000, every variant ---- */
    Out full = out_alloc(NIMG);
    const char *TN[6] = { "xq", "acc1", "a1q", "acc2", "scores", "pred" };
    for (int v = 0; v < 4; v++) {
        for (int Mi = 0; Mi < 2; Mi++) {
            const int M = Mi ? 1000 : 100;
            memset(full.xq, 0x55, (size_t)NIMG * IN_K);   /* stale data cannot pass */
            memset(full.acc1, 0x55, (size_t)NIMG * HID * 4);
            memset(full.a1q, 0x55, (size_t)NIMG * HID);
            memset(full.acc2, 0x55, (size_t)NIMG * NCLS * 4);
            memset(full.scores, 0x55, (size_t)NIMG * NCLS * 4);
            memset(full.pred, 0x55, NIMG * 4);
            int64_t t0 = now_ns();
            for (int s = 0; s < NIMG; s += M) {
                Out o = out_at(&full, s);
                run(&MODES[v], m, x + (long)s * IN_K, M, &o, NULL);
            }
            int64_t dt = now_ns() - t0;
            int bad = count_bad(&full, &ref, 0, NIMG), correct = 0;
            for (int i = 0; i < NIMG; i++) correct += full.pred[i] == y[i];
            printf("CHECK10K %s %d %d %d  (%.1f ms total)\n", MODES[v].name, M, bad, correct, dt / 1e6);
            const size_t sz[6] = { (size_t)NIMG * IN_K, (size_t)NIMG * HID * 4, (size_t)NIMG * HID,
                                   (size_t)NIMG * NCLS * 4, (size_t)NIMG * NCLS * 4, NIMG * 4 };
            const void *pp[6] = { full.xq, full.acc1, full.a1q, full.acc2, full.scores, full.pred };
            for (int t = 0; t < 6; t++) {
                char nm[64];
                snprintf(nm, sizeof nm, "%s_M%d_%s.bin", MODES[v].name, M, TN[t]);
                save(od, nm, pp[t], sz[t]);
            }
            fflush(stdout);
        }
    }

    /* ---- timing ---- */
    static const int CONF[3][2] = { { 1, 10 }, { 100, 100 }, { 1000, 1000 } };
    Out o = out_alloc(1000);
    for (int c = 0; c < 3; c++) {
        const int M = CONF[c][0], n = CONF[c][1];
        for (int r = 0; r < WARMUP + REPS; r++) {
            for (int v = 0; v < NMODES; v++) {
                const Mode *md = &MODES[v];
                if (md->threads > 1 && M < 100) continue;
                const int base = r * n;
                int64_t total = 0, stg[5] = { 0 };
                memset(o.pred, 0x55, (size_t)n * 4);
                for (int s = 0; s < n; s += M) {
                    int64_t st[6];
                    Out ob = out_at(&o, s);
                    const float *xb = x + (long)(base + s) * IN_K;
                    int64_t t0 = now_ns();
                    run(md, m, xb, M, &ob, md->stages ? st : NULL);
                    total += now_ns() - t0;
                    if (md->stages)
                        for (int k = 0; k < 5; k++) stg[k] += st[k + 1] - st[k];
                }
                int bad = count_bad(&o, &ref, base, n);
                printf("REP %d,%s,%d,%d,%d,%lld,%.6f,%d,%lld,%lld,%lld,%lld,%lld\n", M, md->name, r,
                       r < WARMUP, n, (long long)total, total / 1e6 / n, bad, (long long)stg[0],
                       (long long)stg[1], (long long)stg[2], (long long)stg[3], (long long)stg[4]);
            }
            fflush(stdout);
        }
    }
    printf("DONE\n");
    return 0;
}
