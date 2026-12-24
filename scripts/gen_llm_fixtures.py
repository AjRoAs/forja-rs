"""Writes tests/data/types.gguf and tests/data/llm.safetensors, the fixtures of tests/llm.rs.

Usage: python scripts/gen_llm_fixtures.py DIR   (needs numpy, safetensors and gguf)

DIR is an unpacked llama.cpp release. ggml quantizes the tensors stored in the GGUF file and
computes their values and the rotary embeddings, so the tests compare forja with ggml itself.
The GGUF file is written by gguf-py, llama.cpp's own writer.
"""

import ctypes as C
import sys
from pathlib import Path

import gguf
import numpy as np
from safetensors.numpy import save_file

lib_dir = Path(sys.argv[1])
base = C.CDLL(str(lib_dir / "libggml-base.so"), mode=C.RTLD_GLOBAL)
cpu = C.CDLL(str(next(p for n in ("zen4", "haswell", "") if (p := lib_dir / f"libggml-cpu{'-' * bool(n)}{n}.so").exists())))


class Init(C.Structure):
    _fields_ = [("mem_size", C.c_size_t), ("mem_buffer", C.c_void_p), ("no_alloc", C.c_bool)]


P, I64, F = C.c_void_p, C.c_int64, C.c_float


def declare(lib, name, res, *args):
    f = getattr(lib, name)
    f.restype, f.argtypes = res, list(args)
    return f


init = declare(base, "ggml_init", P, Init)
free = declare(base, "ggml_free", None, P)
new_1d = declare(base, "ggml_new_tensor_1d", P, P, C.c_int, I64)
new_2d = declare(base, "ggml_new_tensor_2d", P, P, C.c_int, I64, I64)
new_3d = declare(base, "ggml_new_tensor_3d", P, P, C.c_int, I64, I64, I64)
data = declare(base, "ggml_get_data", P, P)
nbytes = declare(base, "ggml_nbytes", C.c_size_t, P)
new_graph = declare(base, "ggml_new_graph", P, P)
expand = declare(base, "ggml_build_forward_expand", None, P, P)
quantize = declare(base, "ggml_quantize_chunk", C.c_size_t, C.c_int, P, P, I64, I64, I64, P)
get_rows = declare(base, "ggml_get_rows", P, P, P, P)
rope_ext = declare(base, "ggml_rope_ext", P, P, P, P, P, C.c_int, C.c_int, C.c_int, F, F, F, F, F, F)
compute = declare(cpu, "ggml_graph_compute_with_ctx", C.c_int, P, P, C.c_int)
declare(cpu, "ggml_cpu_init", None)()

F32, I32 = 0, 26
ROWS, WIDTH = 3, 512
rng = np.random.default_rng(1)
w = (rng.standard_normal((ROWS, WIDTH), dtype=np.float32) * np.exp(rng.standard_normal((ROWS, WIDTH // 32, 1), dtype=np.float32)).repeat(32, 2).reshape(ROWS, WIDTH))
out = {}


def array(t, shape, dtype=np.float32):
    return np.frombuffer(C.string_at(data(t), nbytes(t)), dtype).reshape(shape).copy()


def run(ctx, *results):
    graph = new_graph(ctx)
    for r in results:
        expand(graph, r)
    assert compute(ctx, graph, 1) == 0


writer = gguf.GGUFWriter(str(Path(__file__).parent.parent / "tests/data/types.gguf"), "test")
# One key of every value type.
writer.add_uint8("v.u8", 200)
writer.add_int8("v.i8", -100)
writer.add_uint16("v.u16", 60000)
writer.add_int16("v.i16", -30000)
writer.add_uint32("v.u32", 4000000000)
writer.add_int32("v.i32", -2000000000)
writer.add_uint64("v.u64", 1 << 60)
writer.add_int64("v.i64", -(1 << 60))
writer.add_float32("v.f32", 0.1)
writer.add_float64("v.f64", 0.1)
writer.add_bool("v.bool", True)
writer.add_string("v.string", "forja ⚒")
writer.add_array("v.strings", ["a", "", "ñandú"])
writer.add_array("v.ints", [1, -2, 3])

# Quantized and half types: bytes from ggml, values from ggml's get_rows.
TYPES = dict(q8_0=8, q4_0=2, q4_1=3, q5_0=6, q5_1=7, q2_k=10, q3_k=11, q4_k=12, q5_k=13, q6_k=14, iq4_nl=20,
             iq4_xs=23, tq1_0=34, tq2_0=35, mxfp4=39, f16=1, bf16=30, iq1_s=19, iq1_m=29, iq2_xxs=16, iq2_xs=17, iq2_s=22,
             iq3_xxs=18, iq3_s=21)
ones = np.ones(WIDTH, np.float32)  # an importance matrix, which some of the IQ types need
for name, kind in TYPES.items():
    ctx = init(Init(16 << 20, None, False))
    t, rows = new_2d(ctx, kind, WIDTH, ROWS), new_1d(ctx, I32, ROWS)
    quantize(kind, w.ctypes.data, data(t), 0, ROWS, WIDTH, ones.ctypes.data if name[:3] in ("iq1", "iq2", "iq3") else None)
    C.memmove(data(rows), np.arange(ROWS, dtype=np.int32).ctypes.data, 4 * ROWS)
    values = get_rows(ctx, t, rows)
    run(ctx, values)
    raw = array(t, -1, np.uint8)
    writer.add_tensor(name, raw.reshape(ROWS, -1), raw_dtype=gguf.GGMLQuantizationType(kind))
    out[f"{name}.values"] = array(values, (ROWS, WIDTH))
    free(ctx)
# A type forja does not have: reading it must fail. Blocks of 256 take 292 bytes.
writer.add_tensor("q8_k", np.zeros((ROWS, WIDTH // 256 * 292), np.uint8), raw_dtype=gguf.GGMLQuantizationType.Q8_K)

# Plain types, with a rank-3 tensor to check the order of axes.
plain = {
    "f32": rng.standard_normal((2, 3, 4), dtype=np.float32),
    "f64": rng.standard_normal((5,)),
    "i8": rng.integers(-128, 128, (2, 5), dtype=np.int8),
    "i16": rng.integers(-30000, 30000, (7,), dtype=np.int16),
    "i32": rng.integers(-2**31, 2**31, (2, 2), dtype=np.int32),
    "i64": rng.integers(-2**31, 2**31, (3,), dtype=np.int64),
}
for name, a in plain.items():
    writer.add_tensor(name, a)
    out[f"{name}.values"] = a.astype(np.float32) if a.dtype.kind == "f" else a.astype(np.int32)

writer.write_header_to_file()
writer.write_kv_data_to_file()
writer.write_tensors_to_file()
writer.close()

# Rotary embeddings of [tokens, heads, head] at scattered positions, large ones included.
pos = np.array([0, 1, 2, 7, 100, 4095, 32767, 500000], dtype=np.int32)
HEADS, HEAD = 3, 64
x = rng.standard_normal((len(pos), HEADS, HEAD), dtype=np.float32)
out["rope.x"], out["rope.positions"] = x, pos
factors = np.exp(rng.uniform(0, 2, HEAD // 2)).astype(np.float32)
out["rope.factors"] = factors
cases = {
    # name: (rotated dims, ggml mode (0 normal, 2 NeoX), base, scale, frequency factors, YaRN)
    "neox": (HEAD, 2, 1000000.0, 1.0, False, None),
    "normal": (HEAD, 0, 10000.0, 1.0, False, None),
    "neox_partial": (32, 2, 10000.0, 0.25, False, None),
    "normal_factors": (HEAD, 0, 500000.0, 1.0, True, None),
    # YaRN: trained positions, ramp, magnitude, fast and slow turns.
    "yarn": (HEAD, 2, 1000000.0, 1 / 4, False, (32768, 1.0, 1 + 0.1 * np.log(4), 32.0, 1.0)),
    "yarn_normal": (HEAD, 0, 1000000.0, 1 / 16, True, (16384, 0.75, 1.25, 24.0, 2.0)),
}
for name, (dims, mode, base_, scale, with_factors, yarn) in cases.items():
    ctx = init(Init(16 << 20, None, False))
    tx, tp = new_3d(ctx, F32, HEAD, HEADS, len(pos)), new_1d(ctx, I32, len(pos))
    C.memmove(data(tx), x.ctypes.data, x.nbytes)
    C.memmove(data(tp), pos.ctypes.data, pos.nbytes)
    tf = None
    if with_factors:
        tf = new_1d(ctx, F32, HEAD // 2)
        C.memmove(data(tf), factors.ctypes.data, factors.nbytes)
    trained, ramp, magnitude, fast, slow = yarn or (0, 0.0, 1.0, 32.0, 1.0)
    if ramp:
        magnitude /= 1 + 0.1 * np.log(1 / scale)  # ggml multiplies by this itself
    y = rope_ext(ctx, tx, tp, tf, dims, mode, trained, base_, scale, ramp, magnitude, fast, slow)
    run(ctx, y)
    out[f"rope.{name}"] = array(y, x.shape)
    free(ctx)

save_file(out, str(Path(__file__).parent.parent / "tests/data/llm.safetensors"))
print("written", len(out), "arrays")
