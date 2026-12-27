// hipInit() adds variables to the environment, which frees the list that getenv() reads in other threads.
//
//   gcc -O2 -pthread -o hip_env_race hip_env_race.c -ldl
//   ./hip_env_race [LIBRARY] [THREADS] [WHEN]
//
// WHEN: 0 never calls hipInit, 1 calls it while the threads run, 2 before they start, 3 the same as 1
// with the four variables already there, as forja leaves them (src/backend/native/variables.rs).
//
// The threads only call getenv(): nothing in this program changes the environment. It ends with
// SIGSEGV when hipInit took the list from one of them. One process tries once, because hipInit does
// its work once: run it many times. The one that calls setenv() is librocprofiler-register, fixed in
// https://github.com/ROCm/rocm-systems/pull/11620. getenv() is safe by itself from glibc 2.41 on.
#include <dlfcn.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>

static atomic_int stop;

static void *work(void *arg) {
    while (!atomic_load(&stop))
        if (getenv("NOT_THERE")) abort();
    return arg;
}

int main(int argc, char **argv) {
    const char *path = argc > 1 ? argv[1] : "/opt/rocm/lib/libamdhip64.so.7";
    int threads = argc > 2 ? atoi(argv[2]) : 8, call = argc > 3 ? atoi(argv[3]) : 1;
    if (call == 3) {
        setenv("GLOG_minloglevel", "1", 0);
        setenv("GLOG_logtostderr", "1", 0);
        setenv("GLOG_alsologtostderr", "0", 0);
        setenv("GLOG_stderrthreshold", "1", 0);
    }
    void *lib = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    int (*hip_init)(unsigned) = lib ? (int (*)(unsigned))dlsym(lib, "hipInit") : 0;
    if (!hip_init) {
        fprintf(stderr, "%s\n", dlerror());
        return 2;
    }
    int status = call == 2 ? hip_init(0) : 0;
    pthread_t t[64];
    if (threads > 64) threads = 64;
    for (int i = 0; i < threads; i++) pthread_create(&t[i], 0, work, 0);
    usleep(5000);
    if (call == 1 || call == 3) status = hip_init(0);
    else usleep(150000);
    usleep(5000);
    atomic_store(&stop, 1);
    for (int i = 0; i < threads; i++) pthread_join(t[i], 0);
    printf("hipInit %d\n", status);
    fflush(stdout);
    // Without the destructors of the library, which unmap a page twice.
    _exit(0);
}
