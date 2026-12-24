// hipInit() unmaps one page twice, so it can unmap memory that another thread got in between.
//
//   gcc -O2 -pthread -o hip_init_race hip_init_race.c -ldl
//   ./hip_init_race [LIBRARY] [THREADS] [WHEN] [PAGES]
//
// WHEN: 0 never calls hipInit, 1 calls it while the threads run, 2 before they start.
//
// The threads only map PAGES pages, write to them for a while and unmap them: nothing in this
// program can fault. It ends with SIGSEGV when hipInit took a page from one of them. One process
// tries once, because hipInit does its work once: run it many times.
#include <dlfcn.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/mman.h>
#include <unistd.h>

static atomic_int stop;
static size_t bytes;

static void *work(void *arg) {
    unsigned x = (unsigned)(size_t)arg + 1;
    while (!atomic_load(&stop)) {
        volatile unsigned *v = mmap(0, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (v == MAP_FAILED) abort();
        // About 50 us, longer than the time between the two calls.
        for (int round = 0; round < 50000; round++) {
            x = x * 1664525u + 1013904223u;
            v[x % (bytes / sizeof *v)] = x;
        }
        munmap((void *)v, bytes);
    }
    return 0;
}

int main(int argc, char **argv) {
    const char *path = argc > 1 ? argv[1] : "/opt/rocm/lib/libamdhip64.so.7";
    int threads = argc > 2 ? atoi(argv[2]) : 8, call = argc > 3 ? atoi(argv[3]) : 1;
    bytes = (argc > 4 ? atoi(argv[4]) : 2) * 4096ul;
    void *lib = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    int (*hip_init)(unsigned) = lib ? (int (*)(unsigned))dlsym(lib, "hipInit") : 0;
    if (!hip_init) {
        fprintf(stderr, "%s\n", dlerror());
        return 2;
    }
    int status = call == 2 ? hip_init(0) : 0;
    pthread_t t[64];
    if (threads > 64) threads = 64;
    for (int i = 0; i < threads; i++) pthread_create(&t[i], 0, work, (void *)(size_t)i);
    usleep(5000);
    if (call == 1) status = hip_init(0);
    else usleep(150000);
    usleep(5000);
    atomic_store(&stop, 1);
    for (int i = 0; i < threads; i++) pthread_join(t[i], 0);
    printf("hipInit %d\n", status);
    fflush(stdout);
    // Without the destructors of the library, which unmap a page twice again.
    _exit(0);
}
