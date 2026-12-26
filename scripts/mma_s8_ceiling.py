"""Ceiling of `mma.sync` s8 on an NVIDIA card for activations of 3, 2 and 1 byte (card t_f835a662).

    python3 scripts/mma_s8_ceiling.py [--loops N] [--chip]

Each kernel repeats, for every warp, the inner step of the prompt products in `src/backend/native/stream.c`
(`tiles`): weights of J tiles of 16 rows and E = 4 eights of activations, k = 32 per step. Only the arithmetic
of a step stays; what it reads comes from registers or from the memory of the group, as in `tiles`. It prints
clocks of one SM for one output tile of 16 x 8 x 32 (4096 multiplications), which do not depend on the clock rate,
and with --chip the multiplications per second of the whole card with every SM busy, plus the clock it ran at.

Variants (what a step costs, per tile):
  mma xN         N products alone, chained: the tensor cores and nothing else.
  3 bytes        `tiles` today with large codes: 3 mma, shift-add to one int, one conversion, one fma.
  3 bytes chain  `tiles` with small codes: 3 chained mma, one conversion, one fma.
  2 bytes        2 chained mma, one conversion, one fma (16-bit activations, scale per row).
  1 byte         1 mma, one conversion, one fma (8-bit activations, scale per row).
  1 byte ggml    1 mma, conversion, multiply and fma: llama.cpp b13548 `vec_dot_q8_0_q8_1_mma`, whose activations
                 have a scale for each 32 (q8_1), read from the memory of the group.
  cvt+fma        the sum of a step without any mma: conversion and fma alone.
  mma k16 x2     two m16n8k16 per tile (the shape of types with a scale for each 16 weights), alone.
  N bytes /16    as N bytes, with a scale for each 16 weights (Q6_K, `tiles` with D = 2): two m16n8k16 per byte,
                 and twice the conversions and fma.

NVRTC 12: FORJA_NVRTC_LIB, else the copy of the t_1b8355c6 workspace.
"""
import argparse
import ctypes as C
import os

NV = os.environ.get("FORJA_NVRTC_LIB", "/home/ajroas/.hermes/kanban/boards/forja/workspaces/t_1b8355c6/tools/nvrtc/nvidia/cuda_nvrtc/lib/libnvrtc.so.12")
cu = C.CDLL("libcuda.so.1")


def ck(r, what=""):
    if r:
        raise SystemExit(f"cuda error {r} {what}")


def compile_ptx(src, arch):
    rtc = C.CDLL(NV)
    p = C.c_void_p()
    ck(rtc.nvrtcCreateProgram(C.byref(p), src.encode(), b"k.cu", 0, None, None), "create")
    opts = [b"--gpu-architecture=" + arch.encode()]
    r = rtc.nvrtcCompileProgram(p, len(opts), (C.c_char_p * len(opts))(*opts))
    n = C.c_size_t()
    if r:
        rtc.nvrtcGetProgramLogSize(p, C.byref(n))
        b = C.create_string_buffer(n.value)
        rtc.nvrtcGetProgramLog(p, b)
        raise SystemExit(b.value.decode()[:4000])
    rtc.nvrtcGetPTXSize(p, C.byref(n))
    b = C.create_string_buffer(n.value)
    rtc.nvrtcGetPTX(p, b)
    return b.raw


HEAD = r'''
#define U _Pragma("unroll")
#define MF(y, c, a, b0, b1) asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%10,%11,%12,%13};" \
  : "=r"((y)[0]), "=r"((y)[1]), "=r"((y)[2]), "=r"((y)[3]) : "r"((a)[0]), "r"((a)[1]), "r"((a)[2]), "r"((a)[3]), "r"(b0), "r"(b1), "r"((c)[0]), "r"((c)[1]), "r"((c)[2]), "r"((c)[3]))
#define MH(y, c, a, b) asm("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5},{%6},{%7,%8,%9,%10};" \
  : "=r"((y)[0]), "=r"((y)[1]), "=r"((y)[2]), "=r"((y)[3]) : "r"((a)[0]), "r"((a)[1]), "r"(b), "r"((c)[0]), "r"((c)[1]), "r"((c)[2]), "r"((c)[3]))
// Two halves of 16 with a scale each (Q6_K and others with 16 weights per scale): y[0] from a[0..1] and b0, y[1] from a[2..3] and b1.
#define M2(y, c0, c1, a, b0, b1) { MH((y)[0], c0, (a), b0); MH((y)[1], c1, (a) + 2, b1); }
#define F4 U for (int f=0;f<4;f++)
#define Q2 U for (int q=0;q<2;q++)
#define JJ U for (int j=0;j<J;j++)
#define EE U for (int e=0;e<E;e++)
#define DATA __device__ __forceinline__
DATA unsigned long long now() { unsigned long long g; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(g)); return g; }
'''
REG = '''
#undef LX
#undef LW
#define LX(e) uint4 X = make_uint4(t+l+e, t-l+e, t*5+e+l, t*7+l); uint2 Y = make_uint2(t*3+l+e, t*11-l+e);
#define LW U for (int j=0;j<J;j++) w[j][0]+=l;
'''
SMEM = '''
#undef LX
#undef LW
#define LX(e) uint4 X = sx[(l%2*4+e)*32+t%32]; uint2 Y = sy[(l%2*4+e)*32+t%32];
#define LW U for (int j=0;j<J;j++) F4 w[j][f]=sw[((l%2)*16+j*4+f)*32+t%32];
'''
ADD = "acc[j][e][f]=fmaf((float)({v}), d[j][f/2], acc[j][e][f]);"
ADD2 = "acc[j][e][f]=fmaf((float)({v}), d[j][(f+q)%2], acc[j][e][f]);"
BODIES = {
    "mma x1": "LW EE { LX(e) JJ MF(sum[j][e],sum[j][e],w[j],X.x,X.y); }",
    "mma x2": "LW EE { LX(e) JJ MF(sum[j][e],sum[j][e],w[j],X.x,X.y); JJ MF(sum[j][e],sum[j][e],w[j],X.z,X.w); }",
    "mma x3": "LW EE { LX(e) JJ MF(sum[j][e],sum[j][e],w[j],X.x,X.y); JJ MF(sum[j][e],sum[j][e],w[j],X.z,X.w); JJ MF(sum[j][e],sum[j][e],w[j],Y.x,Y.y); }",
    "mma k16 x2": "LW EE { LX(e) JJ { MH(sum[j][e],sum[j][e],w[j],X.x); MH(sum[j][e],sum[j][e],w[j]+2,X.y); } }",
    "3 bytes": "LW EE { LX(e) int lo[J][4], hi[J][4]; JJ MF(lo[j],half,w[j],Y.x,Y.y); JJ MF(hi[j],none,w[j],X.x,X.y); JJ F4 hi[j][f]*=256; JJ MF(hi[j],hi[j],w[j],X.z,X.w);"
               " JJ F4 hi[j][f]=hi[j][f]*32+(lo[j][f]>>3); JJ F4 " + ADD.format(v="hi[j][f]") + " }",
    "3 bytes chain": "LW EE { LX(e) int hi[J][4]; JJ MF(hi[j],none,w[j],X.x,X.y); JJ F4 hi[j][f]*=256; JJ MF(hi[j],hi[j],w[j],X.z,X.w); JJ F4 hi[j][f]*=256;"
                     " JJ MF(hi[j],hi[j],w[j],Y.x,Y.y); JJ F4 " + ADD.format(v="hi[j][f]") + " }",
    "2 bytes": "LW EE { LX(e) int hi[J][4]; JJ MF(hi[j],none,w[j],X.x,X.y); JJ F4 hi[j][f]*=256; JJ MF(hi[j],hi[j],w[j],X.z,X.w); JJ F4 " + ADD.format(v="hi[j][f]") + " }",
    "1 byte": "LW EE { LX(e) int c[J][4]; JJ MF(c[j],none,w[j],X.x,X.y); JJ F4 " + ADD.format(v="c[j][f]") + " }",
    "1 byte ggml": "LW EE { LX(e) float db = sdb[(l%2*4+e)*32+t%32]; int c[J][4]; JJ MF(c[j],none,w[j],X.x,X.y);"
                   " JJ F4 acc[j][e][f]=fmaf((float)c[j][f]*d[j][f/2], db, acc[j][e][f]); }",
    "cvt+fma": "LW EE { LX(e) JJ F4 { int v=(int)(X.x^w[j][f]); " + ADD.format(v="v") + " } }",
    # A scale for each 16 weights: twice the conversions and fma per tile (`tiles` with D = 2).
    "3 bytes /16": "LW EE { LX(e) int lo[J][2][4], hi[J][2][4]; JJ M2(lo[j],half,half,w[j],Y.x,Y.y); JJ M2(hi[j],none,none,w[j],X.x,X.y); JJ Q2 F4 hi[j][q][f]*=256;"
                   " JJ M2(hi[j],hi[j][0],hi[j][1],w[j],X.z,X.w); JJ Q2 F4 hi[j][q][f]=hi[j][q][f]*32+(lo[j][q][f]>>3); JJ Q2 F4 " + ADD2.format(v="hi[j][q][f]") + " }",
    "2 bytes /16": "LW EE { LX(e) int hi[J][2][4]; JJ M2(hi[j],none,none,w[j],X.x,X.y); JJ Q2 F4 hi[j][q][f]*=256; JJ M2(hi[j],hi[j][0],hi[j][1],w[j],X.z,X.w);"
                   " JJ Q2 F4 " + ADD2.format(v="hi[j][q][f]") + " }",
    "1 byte /16": "LW EE { LX(e) int c[J][2][4]; JJ M2(c[j],none,none,w[j],X.x,X.y); JJ Q2 F4 " + ADD2.format(v="c[j][q][f]") + " }",
}


def kernels():
    src = HEAD
    todo = []
    for mem, defs in (("registers", REG), ("group", SMEM)):
        src += defs
        for J in (2, 4):
            for n, (name, body) in enumerate(BODIES.items()):
                f = f"k_{mem}_{J}_{n}"
                src += (f"#undef J\n#undef E\n#define J {J}\n#define E 4\n"
                        f'extern "C" __global__ void {f}(unsigned long long* o, int loops) {{'
                        " __shared__ uint4 sx[8*32]; __shared__ uint2 sy[8*32]; __shared__ unsigned sw[32*32]; __shared__ float sdb[8*32]; int t=threadIdx.x;"
                        " for (int i=t;i<256;i+=blockDim.x) { sx[i]=make_uint4(i,i*3,i*5,i*7); sy[i]=make_uint2(i*9,i); sdb[i]=i*0.01f; }"
                        " for (int i=t;i<1024;i+=blockDim.x) sw[i]=i*77;"
                        " unsigned w[J][4]; float d[J][2], acc[J][E][4]; int sum[J][E][4]; const int none[4]={0,0,0,0}, half[4]={4,4,4,4};"
                        " JJ F4 w[j][f]=t*77+j*4+f; JJ { d[j][0]=t*0.5f+j; d[j][1]=t*0.25f+j; } JJ EE F4 { acc[j][e][f]=0; sum[j][e][f]=0; }"
                        " __syncthreads(); long long c0=clock64(); unsigned long long g0=now();"
                        f" for (int l=0;l<loops;l++) {{ {body} }}"
                        " __syncthreads(); long long c1=clock64(); unsigned long long g1=now();"
                        " float s=0; int si=0; JJ EE F4 { s+=acc[j][e][f]; si^=sum[j][e][f]; }"
                        " if (s==1.2345f || si==12345) o[2*gridDim.x]=1;"
                        " if (t==0) { o[2*blockIdx.x]=(unsigned long long)(c1-c0); o[2*blockIdx.x+1]=g1-g0; } }\n")
                todo.append((f, mem, J, name))
    return src, todo


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--loops", type=int, default=2000)
    a.add_argument("--chip", action="store_true", help="also fill every SM and report multiplications per second")
    args = a.parse_args()
    dev, ctx = C.c_int(), C.c_void_p()
    ck(cu.cuInit(0))
    ck(cu.cuDeviceGet(C.byref(dev), 0))
    name = C.create_string_buffer(100)
    cu.cuDeviceGetName(name, 100, dev)
    sms, major, minor = C.c_int(), C.c_int(), C.c_int()
    cu.cuDeviceGetAttribute(C.byref(sms), 16, dev)
    cu.cuDeviceGetAttribute(C.byref(major), 75, dev)
    cu.cuDeviceGetAttribute(C.byref(minor), 76, dev)
    print(f"{name.value.decode()}, sm_{major.value}{minor.value}, {sms.value} SMs")
    ck(cu.cuCtxCreate_v2(C.byref(ctx), 0, dev))
    src, todo = kernels()
    mod = C.c_void_p()
    ck(cu.cuModuleLoadData(C.byref(mod), compile_ptx(src, "compute_80")), "load")
    blocks_max = sms.value * 16
    d = C.c_uint64()
    ck(cu.cuMemAlloc_v2(C.byref(d), C.c_size_t(8 * (2 * blocks_max + 1))))
    loops = C.c_int(args.loops)
    kargs = (C.c_void_p * 2)(*[C.cast(C.byref(v), C.c_void_p) for v in (d, loops)])

    def run(fn, blocks, warps, reps=3):
        best = None
        for _ in range(reps):
            if cu.cuLaunchKernel(fn, blocks, 1, 1, 32 * warps, 1, 1, 0, None, kargs, None):
                return None
            ck(cu.cuCtxSynchronize())
            v = (C.c_uint64 * (2 * blocks))()
            ck(cu.cuMemcpyDtoH_v2(v, d, C.c_size_t(16 * blocks)))
            clocks, ns = max(v[0::2]), max(v[1::2])
            if best is None or ns < best[1]:
                best = (clocks, ns)
        return best

    print("\nClocks of one SM per output tile 16x8x32 (4096 multiplications), one group of 4/8/12/16 warps:")
    results = {}
    for f, mem, J, vname in todo:
        fn, regs = C.c_void_p(), C.c_int()
        ck(cu.cuModuleGetFunction(C.byref(fn), mod, f.encode()))
        cu.cuFuncGetAttribute(C.byref(regs), 4, fn)
        line, per = "", []
        for w in (4, 8, 12, 16):
            r = run(fn, 1, w)
            if r is None:
                line += "      -"
                continue
            c = r[0] / (args.loops * 4 * J * w)
            per.append((c, w))
            line += f" {c:6.2f}"
        results[(mem, J, vname)] = (min(per), fn)
        print(f"  {mem:9} J={J} {vname:14} {line}   {regs.value} registers", flush=True)

    print("\nBest per variant (clocks per tile, and useful multiplications per clock and SM):")
    best = {}
    for (mem, J, vname), ((c, w), fn) in results.items():
        k = (mem, vname)
        if k not in best or c < best[k][0]:
            best[k] = (c, w, J, fn)
    for (mem, vname), (c, w, J, fn) in best.items():
        print(f"  {mem:9} {vname:14} {c:6.2f} clocks   {4096 / c:7.1f} MAC/clock/SM   (J={J}, {w} warps)")

    if args.chip:
        print("\nWhole card: every SM busy (best configuration of each variant, groups of the memory of the group):")
        for (mem, vname), (c, w, J, fn) in best.items():
            if mem != "group":
                continue
            blocks = sms.value * max(1, 16 // w)
            r = run(fn, blocks, w)
            if r is None:
                continue
            clocks, ns = r
            macs = blocks * w * args.loops * 4 * J * 4096
            ghz = clocks / ns
            print(f"  {vname:14} {macs / ns / 1e3:6.1f} TMAC/s   clock {ghz:.2f} GHz   {clocks / (args.loops * 4 * J * w * max(1, 16 // w)):6.2f} clocks/tile")


main()
