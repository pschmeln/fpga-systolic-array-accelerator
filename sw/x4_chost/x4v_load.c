/*
 * x4v_load.c -- X4v: load on one chosen core (results/x4v/prediction_2026-12-22.txt).
 *   ./x4v_load hog  <cpu>   hog.c's loop exactly (memcpy 8 MB back and forth): DDR + L2 load
 *   ./x4v_load spin <cpu>   integer LCG kept in registers: the core is busy, no memory traffic
 * Pinned to <cpu> with sched_setaffinity; runs until SIGTERM, then prints what it did
 * to stderr. hog.c (X4 O2/O3) is hard-wired to core 1, so it cannot load core 0;
 * that is the only reason this file exists. Not on the data path.
 */
#define _GNU_SOURCE
#include <sched.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define SZ (8u << 20)
static volatile sig_atomic_t stop;
static void on_term(int s) { (void)s; stop = 1; }

int main(int argc, char **argv) {
    if (argc != 3 || (strcmp(argv[1], "hog") && strcmp(argv[1], "spin"))) {
        fprintf(stderr, "usage: %s hog|spin <cpu>\n", argv[0]);
        return 2;
    }
    int cpu = atoi(argv[2]);
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu, &set);
    if (sched_setaffinity(0, sizeof set, &set)) { perror("sched_setaffinity"); return 1; }
    signal(SIGTERM, on_term);
    signal(SIGINT, on_term);
    struct timespec t0, t1;
    uint64_t n = 0;
    if (!strcmp(argv[1], "hog")) {
        char *a = malloc(SZ), *b = malloc(SZ);
        if (!a || !b) return 1;
        memset(a, 1, SZ);
        memset(b, 2, SZ);
        clock_gettime(CLOCK_MONOTONIC, &t0);
        while (!stop) {
            memcpy(b, a, SZ);
            memcpy(a, b, SZ);
            n += 2;
        }
        clock_gettime(CLOCK_MONOTONIC, &t1);
        double s = (t1.tv_sec - t0.tv_sec) + (t1.tv_nsec - t0.tv_nsec) / 1e9;
        fprintf(stderr, "hog cpu %d: %llu copies of 8 MB in %.2f s = %.0f MB/s copied\n", cpu,
                (unsigned long long)n, s, n * 8.0 / s);
    } else {
        uint32_t x = 1;
        clock_gettime(CLOCK_MONOTONIC, &t0);
        while (!stop) {
            for (int i = 0; i < 1000000; i++) {
                x = x * 1664525u + 1013904223u;
                __asm__ volatile("" : "+r"(x));   /* keep it in a register, keep the loop */
            }
            n++;
        }
        clock_gettime(CLOCK_MONOTONIC, &t1);
        double s = (t1.tv_sec - t0.tv_sec) + (t1.tv_nsec - t0.tv_nsec) / 1e9;
        fprintf(stderr, "spin cpu %d: %llu M iterations in %.2f s (x %u)\n", cpu,
                (unsigned long long)n, s, x);
    }
    return 0;
}
