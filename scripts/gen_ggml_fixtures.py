"""Writes tests/data/ggml.safetensors: weights quantized by ggml, their values, and ggml's CPU products.

Usage: python scripts/gen_ggml_fixtures.py DIR   (needs numpy and safetensors)

DIR is an unpacked llama.cpp release. Its shared libraries are called directly.
"""
import ctypes as C
import sys
from pathlib import Path

import numpy as np
from safetensors.numpy import save_file

lib_dir = Path(sys.argv[1])
base = C.CDLL(str(lib_dir / "libggml-base.so"), mode=C.RTLD_GLOBAL)
cpu = C.CDLL(str(next(p for n in ("zen4", "haswell", "") if (p := lib_dir / f"libggml-cpu{'-' * bool(n)}{n}.so").exists())))

P, I64 = C.c_void_p, C.c_int64


class Init(C.Structure):
    _fields_ = [("size", C.c_size_t), ("buffer", P), ("no_alloc", C.c_bool)]


def declare(lib, name, result, *args):
    f = getattr(lib, name)
    f.restype, f.argtypes = result, args
    return f


init = declare(base, "ggml_init", P, Init)
free = declare(base, "ggml_free", None, P)
new_2d = declare(base, "ggml_new_tensor_2d", P, P, C.c_int, I64, I64)
data = declare(base, "ggml_get_data", P, P)
row_size = declare(base, "ggml_row_size", C.c_size_t, C.c_int, I64)
nbytes = declare(base, "ggml_nbytes", C.c_size_t, P)
mul_mat = declare(base, "ggml_mul_mat", P, P, P, P)
new_graph = declare(base, "ggml_new_graph", P, P)
expand = declare(base, "ggml_build_forward_expand", None, P, P)
quantize = declare(base, "ggml_quantize_chunk", C.c_size_t, C.c_int, P, P, I64, I64, I64, P)
get_rows = declare(base, "ggml_get_rows", P, P, P, P)
compute = declare(cpu, "ggml_graph_compute_with_ctx", C.c_int, P, P, C.c_int)
declare(cpu, "ggml_cpu_init", None)()

TYPES = dict(
    q4_0=2, q4_1=3, q5_0=6, q5_1=7, q8_0=8, q2_k=10, q3_k=11, q4_k=12, q5_k=13, q6_k=14,
    iq4_nl=20, iq4_xs=23, tq1_0=34, tq2_0=35, mxfp4=39, f16=1, bf16=30,
    iq1_s=19, iq1_m=29, iq2_xxs=16, iq2_xs=17, iq2_s=22, iq3_xxs=18, iq3_s=21,
)
# The formats of `bytes` and `edge` with an importance matrix. ggml refuses to quantize to NEEDED
# without one, and FREE give the same bytes with one or without.
GRID = [n for n in TYPES if n[:3] in ("iq1", "iq2", "iq3")]
NEEDED = ["iq1_s", "iq2_xxs", "iq2_xs"]
FREE = ["q8_0", "mxfp4", "tq1_0", "tq2_0", "f16", "bf16"]
F32, I32 = 0, 26
M, K, N = 17, 512, 12

rng = np.random.default_rng(0)
# Weights whose size and mean change along each row, as real ones do.
w = rng.standard_normal((N, K), dtype=np.float32) * np.exp(rng.standard_normal((N, K // 32, 1), dtype=np.float32)).repeat(32, 2).reshape(N, K)
w += rng.standard_normal((N, K // 32, 1), dtype=np.float32).repeat(32, 2).reshape(N, K) * 0.5
x = rng.standard_normal((M, K), dtype=np.float32)
# Cases the quantizers branch on: zeros, constant runs, scales that round to 0 next to large ones,
# single values, powers of two and halfway points.
edge = rng.standard_normal((8, K), dtype=np.float32)
edge[0] = 0
edge[1, :256] = 0.75
edge[1, 256:] = -3
edge[2] *= np.repeat(10.0 ** rng.integers(-6, 3, K // 16), 16).astype(np.float32)
edge[3] = 0
edge[3, ::37] = rng.standard_normal(len(edge[3, ::37]), dtype=np.float32) * 5
edge[4] = 2.0 ** rng.integers(-8, 8, K).astype(np.float32) * rng.choice([-1, 1], K)
edge[5] = rng.integers(-16, 17, K).astype(np.float32) / 4
edge[6] *= np.repeat(10.0 ** rng.integers(-20, 1, K // 32), 32).astype(np.float32)
edge[7, ::2] = 0
# Importance matrices: mean squares of random activations of uneven size. The one for `edge` also
# has elements, and a whole run of 32, that do not matter.
inputs = rng.standard_normal((64, K), dtype=np.float32) * np.exp(rng.standard_normal(K, dtype=np.float32))
importance = (inputs**2).mean(0)
edge_importance = importance[::-1].copy()
edge_importance[5::29] = 0
edge_importance[288:320] = 0
out = {"w": w, "x": x, "edge": edge, "importance": importance, "edge_importance": edge_importance}


def encode(kind, values, weights):
    """The bytes of ggml for these rows, with an importance matrix or None."""
    result = np.zeros(int(row_size(kind, K)) * len(values), np.uint8)
    weights = None if weights is None else weights.ctypes.data
    quantize(kind, values.ctypes.data, result.ctypes.data, 0, len(values), K, weights)
    return result


def array(t, shape, dtype=np.float32):
    return np.frombuffer(C.string_at(data(t), nbytes(t)), dtype).reshape(shape).copy()


for name, kind in TYPES.items():
    ctx = init(Init(64 << 20, None, False))
    tw, tx, rows = new_2d(ctx, kind, K, N), new_2d(ctx, F32, K, M), new_2d(ctx, I32, N, 1)
    coded = encode(kind, w, importance if name in GRID else None)
    C.memmove(data(tw), coded.ctypes.data, coded.nbytes)
    C.memmove(data(tx), x.ctypes.data, x.nbytes)
    index = np.arange(N, dtype=np.int32)
    C.memmove(data(rows), index.ctypes.data, index.nbytes)
    product, values = mul_mat(ctx, tw, tx), get_rows(ctx, tw, rows)
    graph = new_graph(ctx)
    expand(graph, product)
    expand(graph, values)
    assert compute(ctx, graph, 1) == 0
    out[f"{name}.bytes"] = coded
    out[f"{name}.edge"] = encode(kind, edge, edge_importance if name in GRID else None)
    if name in GRID and name not in NEEDED:
        out[f"{name}.plain"] = encode(kind, np.concatenate([w, edge]), None)
    if name in FREE:
        assert (encode(kind, w, importance) == coded).all()
    elif name not in GRID:
        out[f"{name}.weighted"] = encode(kind, w, importance)
        out[f"{name}.weighted_edge"] = encode(kind, edge, edge_importance)
    out[f"{name}.values"] = array(values, (N, K))
    out[f"{name}.product"] = array(product, (M, N))
    exact = x @ out[f"{name}.values"].T
    print(name, "product against exact:", np.abs(out[f"{name}.product"] - exact).max() / np.abs(exact).max())
    free(ctx)

path = Path(__file__).parent.parent / "tests/data/ggml.safetensors"
save_file(out, path)
print(f"{len(out)} tensors, {path.stat().st_size} bytes")
