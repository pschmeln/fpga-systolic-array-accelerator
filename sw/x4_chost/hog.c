/*
 * hog.c -- X4 addendum O2/O3: a memory-bandwidth hog pinned to core 1.
 * Copies 8 MB back and forth (memcpy) until killed, so the X4 driver on core 0
 * runs with DDR under load. Prints its copy rate to stderr when it gets SIGTERM.
 *   ./hog &   ... ;  kill %1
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

int main(void) {
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(1, &set);
    if (sched_setaffinity(0, sizeof set, &set)) { perror("sched_setaffinity"); return 1; }
    signal(SIGTERM, on_term);
    signal(SIGINT, on_term);
    char *a = malloc(SZ), *b = malloc(SZ);
    if (!a || !b) return 1;
    memset(a, 1, SZ);
    memset(b, 2, SZ);
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    uint64_t n = 0;
    while (!stop) {
        memcpy(b, a, SZ);
        memcpy(a, b, SZ);
        n += 2;
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);
    double s = (t1.tv_sec - t0.tv_sec) + (t1.tv_nsec - t0.tv_nsec) / 1e9;
    fprintf(stderr, "hog: %llu copies of 8 MB in %.2f s = %.0f MB/s copied (read + write each)\n",
            (unsigned long long)n, s, n * 8.0 / s);
    return 0;
}
