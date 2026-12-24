/*
 * e6_load.c -- E6 pilot: synthetic CPU loads with a known duty (no memory traffic,
 * no array, no network code).
 *   ./e6_load spin  <seconds>                 core 0 busy all the time
 *   ./e6_load spin2 <seconds>                 cores 0 and 1 busy all the time
 *   ./e6_load duty  <seconds> <period_ms>     core 0: spin half of each period, sleep half
 *   ./e6_load duty2 <seconds> <period_ms>     cores 0 and 1: the same half of each period, from
 *                                             one shared start time (addendum 3, A17)
 * duty2 also prints the skew: over all periods, the largest (and mean) time between the two
 * cores starting the same busy half.
 * Prints per thread: elapsed time, CPU time and their ratio (the true duty, which
 * the power reading has to reproduce).
 */
#define _GNU_SOURCE
#include <pthread.h>
#include <sched.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef struct {
    int cpu;
    double secs, period, wall, cputime;
    uint32_t x;
    int rc;
    int64_t start;                  /* 0: at once; else this CLOCK_MONOTONIC time, ns */
    int64_t *on;                    /* start of every busy half; NULL: not kept */
    long n;                         /* number of periods run */
} Job;

static int64_t ns(clockid_t c) {
    struct timespec t;
    clock_gettime(c, &t);
    return (int64_t)t.tv_sec * 1000000000LL + t.tv_nsec;
}

static uint32_t spin_until(int64_t end, uint32_t x) {
    while (ns(CLOCK_MONOTONIC) < end)
        for (int i = 0; i < 2000; i++) {
            x = x * 1664525u + 1013904223u;
            __asm__ volatile("" : "+r"(x));      /* stays in a register */
        }
    return x;
}

static void sleep_to(int64_t t) {
    struct timespec w = { t / 1000000000LL, t % 1000000000LL };
    clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &w, NULL);
}

static void *work(void *p) {
    Job *j = p;
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(j->cpu, &set);
    j->rc = sched_setaffinity(0, sizeof set, &set);
    if (j->start)
        sleep_to(j->start);
    int64_t t0 = j->start ? j->start : ns(CLOCK_MONOTONIC), c0 = ns(CLOCK_THREAD_CPUTIME_ID);
    int64_t end = t0 + (int64_t)(j->secs * 1e9);
    j->x = 1;
    if (j->period <= 0) {
        j->x = spin_until(end, j->x);
    } else {
        int64_t per = (int64_t)(j->period * 1e6);
        for (int64_t t = t0; t < end; t += per) {
            if (j->on)
                j->on[j->n] = ns(CLOCK_MONOTONIC);
            j->n++;
            j->x = spin_until(t + per / 2, j->x);
            sleep_to(t + per);
        }
    }
    j->wall = (ns(CLOCK_MONOTONIC) - t0) / 1e9;
    j->cputime = (ns(CLOCK_THREAD_CPUTIME_ID) - c0) / 1e9;
    return NULL;
}

int main(int argc, char **argv) {
    int duty2 = argc == 4 && !strcmp(argv[1], "duty2");
    int duty = duty2 || (argc == 4 && !strcmp(argv[1], "duty"));
    int two = duty2 || (argc == 3 && !strcmp(argv[1], "spin2"));
    if (!duty && !two && !(argc == 3 && !strcmp(argv[1], "spin"))) {
        fprintf(stderr, "usage: %s spin|spin2 <s>  |  duty|duty2 <s> <period_ms>\n", argv[0]);
        return 2;
    }
    Job j[2] = { { .cpu = 0, .secs = atof(argv[2]), .period = duty ? atof(argv[3]) : 0 },
                 { .cpu = 1, .secs = atof(argv[2]), .period = duty2 ? atof(argv[3]) : 0 } };
    if (!(j[0].secs > 0) || (duty && !(j[0].period >= 1))) {
        fprintf(stderr, "seconds must be > 0 and the period at least 1 ms\n");
        return 2;
    }
    if (duty2) {                    /* 20 ms: both threads exist and sleep before the start */
        size_t n = (size_t)(j[0].secs * 1000 / j[0].period) + 2;
        j[0].start = j[1].start = ns(CLOCK_MONOTONIC) + 20000000LL;
        for (int i = 0; i < 2; i++) {
            if (!(j[i].on = malloc(n * sizeof *j[i].on))) return 1;
            memset(j[i].on, 0, n * sizeof *j[i].on);     /* touch the pages now */
        }
    }
    pthread_t t;
    if (two && pthread_create(&t, NULL, work, &j[1])) return 1;
    work(&j[0]);
    if (two) pthread_join(t, NULL);
    for (int i = 0; i <= two; i++)
        printf("cpu %d wall %.4f cpu_s %.4f duty %.5f rc %d x %u\n", j[i].cpu, j[i].wall,
               j[i].cputime, j[i].cputime / j[i].wall, j[i].rc, j[i].x);
    if (duty2) {
        int64_t worst = 0;
        double sum = 0;
        if (j[0].n != j[1].n) {
            fprintf(stderr, "the cores ran %ld and %ld periods\n", j[0].n, j[1].n);
            return 1;
        }
        for (long k = 0; k < j[0].n; k++) {
            int64_t d = llabs((long long)(j[0].on[k] - j[1].on[k]));
            sum += d;
            if (d > worst) worst = d;
        }
        printf("skew_ms %.4f mean %.4f periods %ld\n", worst / 1e6, sum / j[0].n / 1e6, j[0].n);
    }
    return j[0].rc || j[1].rc;
}
