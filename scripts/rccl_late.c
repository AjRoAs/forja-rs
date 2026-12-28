// RCCL opened once HIP is in use ends the process when a group is made, instead of returning an error. Without forja:
//
//   cc -O1 scripts/rccl_late.c -o /tmp/rccl_late -ldl
//   /tmp/rccl_late        # opened first: ncclCommInitRank 0
//   /tmp/rccl_late late   # opened after hipInit and hipMalloc: SIGSEGV in hipFuncGetAttributes
//
// Seen with ROCm 7.14 on a Radeon 880M: 18 of 18 runs opened late, and 0 of 15 opened first. That is why forja
// opens RCCL together with HIP. Run it again after an update of ROCm.
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>

#define ROCM "/opt/rocm/core/lib/"
typedef struct { char bytes[128]; } Id;

static void *library(const char *path) {
    void *lib = dlopen(path, RTLD_NOW);
    if (!lib) {
        printf("%s\n", dlerror());
        exit(2);
    }
    return lib;
}

int main(int count, char **args) {
    (void)args;
    // Those of the same version, as others may be in the default path.
    library(ROCM "libhsa-runtime64.so.1");
    library(ROCM "libamd_comgr.so.3");
    void *hip = library(ROCM "libamdhip64.so.7"), *ccl = 0, *memory, *group = 0;
    if (count == 1) ccl = library(ROCM "librccl.so.1");
    int (*init)(unsigned) = dlsym(hip, "hipInit");
    int (*allocate)(void **, size_t) = dlsym(hip, "hipMalloc");
    printf("hipInit %d, hipMalloc %d\n", init(0), allocate(&memory, 4096));
    if (!ccl) ccl = library(ROCM "librccl.so.1");
    int (*new_id)(Id *) = dlsym(ccl, "ncclGetUniqueId");
    int (*join)(void **, int, Id, int) = dlsym(ccl, "ncclCommInitRank");
    Id id;
    printf("ncclGetUniqueId %d\n", new_id(&id));
    fflush(stdout);
    printf("ncclCommInitRank %d\n", join(&group, 1, id, 0));
    return 0;
}
