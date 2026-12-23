/*
 * e6_load.c -- E6 pilot: synthetic CPU loads with a known duty (no memory traffic,
 * no array, no network code).
 *   ./e6_load spin  <seconds>                 core 0 busy all the time
 *   ./e6_load spin2 <seconds>                 cores 0 and 1 busy all the time
 *   ./e6_load duty  <seconds> <period_ms>     core 0: spin half of each period, sleep half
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

typedef struct { int cpu; double secs, period; double wall, cputime; uint32_t x; int rc; } Job;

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

static void *work(void *p) {
    Job *j = p;
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(j->cpu, &set);
    j->rc = sched_setaffinity(0, sizeof set, &set);
    int64_t t0 = ns(CLOCK_MONOTONIC), c0 = ns(CLOCK_THREAD_CPUTIME_ID);
    int64_t end = t0 + (int64_t)(j->secs * 1e9);
    j->x = 1;
    if (j->period <= 0) {
        j->x = spin_until(end, j->x);
    } else {
        int64_t per = (int64_t)(j->period * 1e6);
        for (int64_t t = t0; t < end; t += per) {
            j->x = spin_until(t + per / 2, j->x);
            struct timespec w = { (t + per) / 1000000000LL, (t + per) % 1000000000LL };
            clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &w, NULL);
        }
    }
    j->wall = (ns(CLOCK_MONOTONIC) - t0) / 1e9;
    j->cputime = (ns(CLOCK_THREAD_CPUTIME_ID) - c0) / 1e9;
    return NULL;
}

int main(int argc, char **argv) {
    int duty = argc == 4 && !strcmp(argv[1], "duty");
    int two = argc == 3 && !strcmp(argv[1], "spin2");
    if (!duty && !two && !(argc == 3 && !strcmp(argv[1], "spin"))) {
        fprintf(stderr, "usage: %s spin|spin2 <s>  |  duty <s> <period_ms>\n", argv[0]);
        return 2;
    }
    Job j[2] = { { .cpu = 0, .secs = atof(argv[2]), .period = duty ? atof(argv[3]) : 0 },
                 { .cpu = 1, .secs = atof(argv[2]) } };
    pthread_t t;
    if (two && pthread_create(&t, NULL, work, &j[1])) return 1;
    work(&j[0]);
    if (two) pthread_join(t, NULL);
    for (int i = 0; i <= two; i++)
        printf("cpu %d wall %.4f cpu_s %.4f duty %.5f rc %d x %u\n", j[i].cpu, j[i].wall,
               j[i].cputime, j[i].cputime / j[i].wall, j[i].rc, j[i].x);
    return j[0].rc || j[1].rc;
}
