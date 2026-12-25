/* What hipEventElapsedTime returns when the same two finished events are asked again and again.
 *
 *   gcc -O2 hip_event_clock.c -o hip_event_clock -ldl && ./hip_event_clock
 */
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#define GET(name) name = dlsym(lib, #name); if (!name) { puts("no " #name); return 1; }

static int order(const void *a, const void *b) {
    float x = *(const float *)a, y = *(const float *)b;
    return (x > y) - (x < y);
}

int main(void) {
    void *lib = dlopen("/opt/rocm/lib/libamdhip64.so.7", RTLD_NOW);
    if (!lib) { puts(dlerror()); return 1; }
    int (*hipInit)(unsigned), (*hipEventCreateWithFlags)(void **, unsigned), (*hipEventRecord)(void *, void *);
    int (*hipDeviceSynchronize)(void), (*hipEventElapsedTime)(float *, void *, void *);
    GET(hipInit) GET(hipEventCreateWithFlags) GET(hipEventRecord) GET(hipDeviceSynchronize) GET(hipEventElapsedTime)
    hipInit(0);
    void *e[2];
    for (int i = 0; i < 2; i++) { hipEventCreateWithFlags(&e[i], 0); hipEventRecord(e[i], NULL); }
    hipDeviceSynchronize();
    for (int round = 0; round < 4; round++) {
        enum { N = 1000 };
        static float t[N];
        struct timespec a, b;
        clock_gettime(CLOCK_MONOTONIC, &a);
        for (int i = 0; i < N; i++) if (hipEventElapsedTime(&t[i], e[0], e[1])) { puts("failed"); return 1; }
        clock_gettime(CLOCK_MONOTONIC, &b);
        double each = ((b.tv_sec - a.tv_sec) * 1e9 + (b.tv_nsec - a.tv_nsec)) / N / 1e3;
        qsort(t, N, sizeof t[0], order);
        printf("us: min %.2f  10%% %.2f  median %.2f  90%% %.2f  max %.2f   (%.1f us per query)\n",
               t[0] * 1e3, t[N / 10] * 1e3, t[N / 2] * 1e3, t[N * 9 / 10] * 1e3, t[N - 1] * 1e3, each);
        struct timespec s = {0, 300000000};
        nanosleep(&s, NULL);
    }
    return 0;
}
