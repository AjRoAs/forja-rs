"""Writes tests/data/blocks.safetensors: weights in block formats from outside GGUF, their values and
their products, from the reference library of each one.

Usage: python scripts/gen_block_fixtures.py MICROXCALING GPTQ_MODEL AWQ_MODEL

Needs torch, torchao, bitsandbytes, transformers, gptqmodel, optimum, compressed-tensors, onnx and
safetensors. MICROXCALING is a clone of github.com/microsoft/microxcaling, and the models are local
copies of Qwen/Qwen2.5-0.5B-Instruct-GPTQ-Int4 and -AWQ. Parts of three more models are read from
the Hub.
"""
import json
import struct
import sys
import types
import urllib.request
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file

MICROXCALING, GPTQ_MODEL, AWQ_MODEL = sys.argv[1:4]
rng = np.random.default_rng(0)
out = {}


def normal(*shape):
    return torch.from_numpy(rng.standard_normal(shape, dtype=np.float32))


def product(x, w):
    """In double precision, so that only forja's rounding counts."""
    return (x.double() @ w.double().T).float()


# ---- a weight with blocks of very different size, and the cases quantizers branch on ----
# 36 rows: more than the 32 a GPU stores side by side.
N, K, M = 36, 96, 9
w = normal(N, K) * torch.exp(normal(N, K // 16, 1) * 1.5).expand(-1, -1, 16).reshape(N, K)
w[30] = 0
w[31, :32] = 0.75
w[31, 32:64] = 2.0 ** torch.from_numpy(rng.integers(-8, 8, 32)).float()
w[31, 64:] = torch.from_numpy(rng.integers(-16, 17, 32)).float() / 4
w[32] *= 1e-20
w[33] *= 1e15
w[34] = torch.nextafter(torch.tensor(4.0), torch.tensor(0.0))
w[35, ::2] = 0
x = normal(M, K)
out |= {"w": w, "x": x}

# ---- Microscaling: codes from torchao, values also from microxcaling ----
sys.path.insert(0, MICROXCALING)
from mx.mx_ops import _quantize_mx  # noqa: E402
from mx.formats import ElemFormat  # noqa: E402
from torchao.prototype.mx_formats import mx_tensor  # noqa: E402
from torchao.prototype.mx_formats import nvfp4_tensor as nv  # noqa: E402

MX = {
    "mxfp8_e4m3": (torch.float8_e4m3fn, "fp8_e4m3"), "mxfp8_e5m2": (torch.float8_e5m2, "fp8_e5m2"),
    "mxfp6_e3m2": ("fp6_e3m2", "fp6_e3m2"), "mxfp6_e2m3": ("fp6_e2m3", "fp6_e2m3"),
    "mxint8": (None, "int8"),
}
for name, (elem, theirs) in MX.items():
    values = _quantize_mx(w.clone(), 8, ElemFormat.from_str(theirs), axes=[-1], block_size=32, round="even")
    if elem is not None:
        scale, codes = mx_tensor.to_mx(w, elem, 32)
        ao = mx_tensor.to_dtype(codes, scale, elem, 32, torch.float32)
        assert torch.equal(ao, values), f"{name}: torchao and microxcaling differ"
        out[f"{name}.codes"] = codes.view(torch.uint8).clone()
        out[f"{name}.scales"] = scale.view(torch.uint8).clone()
    out[f"{name}.values"] = values
    out[f"{name}.product"] = product(x, values)

# ---- NVFP4: torchao ----
g = nv.per_tensor_amax_to_scale(w[:33].abs().max())
scale, packed = nv.nvfp4_quantize(w[:33].contiguous(), 16, g)
t = nv.NVFP4Tensor(packed, scale, 16, torch.float32, g)
values = t.dequantize(torch.float32)
out |= {"nvfp4.packed": packed, "nvfp4.scales": scale.view(torch.uint8).clone(), "nvfp4.global": g.reshape(1),
        "nvfp4.values": values, "nvfp4.product": product(x, values)}

# ---- bitsandbytes ----
import bitsandbytes.functional as bnb  # noqa: E402

for kind in ("nf4", "fp4"):
    # 96 inputs: blocks of 64 run across rows. 50: they do not even start at multiples of 16.
    for shape in ((36, 96), (8, 128), (6, 50)):
        for double in (False, True):
            a = w.reshape(-1)[: shape[0] * shape[1]].reshape(shape).contiguous()
            q, state = bnb.quantize_4bit(a, blocksize=64, compress_statistics=double, quant_type=kind)
            values = bnb.dequantize_4bit(q, state).float().reshape(shape)
            p = f"{kind}.{shape[0]}x{shape[1]}{'.double' if double else ''}"
            out[f"{p}.weight"] = q
            for key, v in state.as_dict(packed=True).items():
                out[f"{p}.weight.{key}"] = v
            out[f"{p}.values"] = values
            out[f"{p}.product"] = product(x[:, : shape[1]] if shape[1] <= K else x.repeat(1, 2)[:, : shape[1]], values)


# ---- real layers from the Hub, whole or their first rows ----
def ranged(url, a, b):
    r = urllib.request.Request(url, headers={"Range": f"bytes={a}-{b}"})
    return urllib.request.urlopen(r).read()


TORCH = {"F32": torch.float32, "U8": torch.uint8, "BF16": torch.bfloat16, "F8_E4M3": torch.uint8}


def remote(repo, file, prefix, rows=None):
    """Tensors of a layer; with `rows`, the first ones of every matrix."""
    url = f"https://huggingface.co/{repo}/resolve/main/{file}"
    size = struct.unpack("<Q", ranged(url, 0, 7))[0]
    header = json.loads(ranged(url, 8, 7 + size))
    found = {}
    for name, info in header.items():
        if name.startswith(prefix + "."):
            shape, (a, b) = info["shape"], info["data_offsets"]
            if rows and len(shape) == 2:
                b = a + (b - a) // shape[0] * rows
                shape = [rows, shape[1]]
            data = bytearray(ranged(url, 8 + size + a, 7 + size + b))
            t = torch.frombuffer(data, dtype=TORCH[info["dtype"]]).reshape(shape).clone()
            found[name[len(prefix) + 1:]] = (t, info["dtype"])
    return found


LAYER = "model.layers.0.self_attn.k_proj"
layer = remote("unsloth/Qwen2.5-0.5B-Instruct-bnb-4bit", "model.safetensors", LAYER)
state = {k.removeprefix("weight."): v for k, (v, _) in layer.items() if k.startswith("weight.")}
state = bnb.QuantState.from_dict(state, device="cpu")
# The file asks for bf16, which would round the opened weights.
state.dtype = torch.float32
values = bnb.dequantize_4bit(layer["weight"][0], state).float().reshape(state.shape)
x896 = normal(5, 896)
out |= {f"real.bnb.{k}": v for k, (v, _) in layer.items()}
out |= {"x896": x896, "real.bnb.product": product(x896, values) + layer["bias"][0].float()}

from compressed_tensors.compressors import BaseCompressor  # noqa: E402,F401
from compressed_tensors.compressors.nvfp4 import unpack_fp4_from_uint8  # noqa: E402
from compressed_tensors.quantization import QuantizationArgs  # noqa: E402
from compressed_tensors.quantization.lifecycle.forward import dequantize  # noqa: E402

ROWS = 6
file = "model-00001-of-00002.safetensors"
x4096 = normal(3, 4096)
out["x4096"] = x4096
QWEN3 = ("Qwen/Qwen3-8B", "model-00001-of-00005.safetensors")
original = remote(*QWEN3, LAYER, ROWS)["weight"][0].float()
NORM = "model.layers.0.input_layernorm"
for name, repo in (("modelopt", "nvidia/Qwen3-8B-NVFP4"), ("compressed", "RedHatAI/Qwen3-8B-NVFP4")):
    layer = {k: v for k, v in remote(repo, file, LAYER, ROWS).items() if k.startswith("weight")}
    scale = layer["weight_scale"][0].view(torch.float8_e4m3fn).float()
    if name == "modelopt":
        t = nv.NVFP4Tensor(layer["weight"][0], layer["weight_scale"][0].view(torch.float8_e4m3fn), 16,
                           torch.float32, layer["weight_scale_2"][0])
        values = t.dequantize(torch.float32)
    else:
        codes = unpack_fp4_from_uint8(layer["weight_packed"][0], ROWS, 4096, torch.float32)
        args = QuantizationArgs(num_bits=4, type="float", strategy="tensor_group", group_size=16, symmetric=True)
        values = dequantize(codes, scale=scale, args=args, global_scale=layer["weight_global_scale"][0])
    # RedHatAI moved a factor per input from the weight to the normalization before it.
    moved = remote(repo, file, NORM)["weight"][0].float() / remote(*QWEN3, NORM)["weight"][0].float()
    error = (values * moved - original).norm() / original.norm()
    print(f"{repo}: {error:.3f} from the original weight")
    assert error < 0.2, "the global scale is not applied as the producer means"
    for k, (v, dtype) in layer.items():
        out[f"real.{name}.{k}"] = v.view(torch.float8_e4m3fn) if dtype == "F8_E4M3" else v
    out[f"real.{name}.product"] = product(x4096, values)

# ---- MXFP8 and MXFP6 as compressed-tensors stores them ----
from compressed_tensors.compressors.mxfp6 import MXFP6PackedCompressor  # noqa: E402
from compressed_tensors.compressors.mxfp8 import MXFP8QuantizationCompressor  # noqa: E402
from compressed_tensors.quantization import QuantizationScheme  # noqa: E402

a = w[:30].contiguous()
for name, compressor, bits, elem in (("mxfp8", MXFP8QuantizationCompressor, 8, torch.float8_e4m3fn),
                                     ("mxfp6", MXFP6PackedCompressor, 6, "fp6_e2m3")):
    args = QuantizationArgs(num_bits=bits, type="float", strategy="group", group_size=32, symmetric=True,
                            scale_dtype=torch.uint8)
    scheme = QuantizationScheme(targets=["Linear"], weights=args)
    scale = mx_tensor.get_fp_scale(mx_tensor.to_mx(a, elem, 32)[0])
    stored = compressor.compress({"weight": a, "weight_scale": scale}, scheme)
    values = compressor.decompress(stored, scheme)["weight"].float()
    print(name, "stored as", {k: (tuple(v.shape), v.dtype) for k, v in stored.items()})
    # Their values are bf16, which holds these exactly.
    out |= {f"stored.{name}.{k}": v for k, v in stored.items()}
    out[f"stored.{name}.values"] = values

# ---- GPTQ and AWQ: a layer of a real model, run by transformers ----
from transformers import AutoModelForCausalLM  # noqa: E402

for name, path in (("gptq", GPTQ_MODEL), ("awq", AWQ_MODEL)):
    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32, device_map="cpu")
    module = model.get_submodule(LAYER)
    print(name, "runs in transformers as", type(module).__name__)
    with torch.no_grad():
        out[f"real.{name}.output"] = module(x896).float().clone()
    del model
    with safe_open(f"{path}/model.safetensors", "pt") as f:
        for k in f.keys():
            if k.startswith(LAYER + "."):
                out[f"real.{name}.{k[len(LAYER) + 1:]}"] = f.get_tensor(k)

# What that layer lacks: columns grouped out of order, zeros that vary, a short last group, 2 and
# 8 bits, and the v1 zeros that wrap around. Packed and opened by gptqmodel.
from gptqmodel.nn_modules.qlinear.torch import TorchLinear  # noqa: E402
from gptqmodel.utils.model import convert_gptq_v2_to_v1_format_module  # noqa: E402

for bits, inputs, group, order in ((4, 128, 32, True), (4, 160, 64, True), (8, 128, 32, False), (2, 128, 64, True)):
    outputs, groups = 64, -(-inputs // group)
    linear = TorchLinear(bits=bits, group_size=group, sym=False, desc_act=order, in_features=inputs,
                         out_features=outputs, bias=False, pack_dtype=torch.int32, register_buffers=True)
    top = 2**bits - 1
    # Files keep them in half precision.
    scales = (normal(outputs, groups).abs() * 0.01 + 1e-4).half().float()
    zeros = torch.from_numpy(rng.integers(0, top + 1, (outputs, groups)))
    zeros[0], zeros[1] = 0, top
    g_idx = torch.arange(inputs) // group
    if order:
        g_idx = g_idx[torch.from_numpy(rng.permutation(inputs))]
    codes = torch.from_numpy(rng.integers(0, top + 1, (outputs, inputs)))
    weight = (codes - zeros[:, g_idx]).float() * scales[:, g_idx]
    p = f"gptq.{bits}bit.{inputs}"
    dense = torch.nn.Linear(inputs, outputs, bias=False)
    dense.weight.data = weight
    linear.pack(dense, scales, zeros, g_idx)
    linear.post_init()
    linear.eval()
    values = linear.dequantize_weight(dtype=torch.float32).T.float()
    assert torch.equal(values, weight), p
    for key in ("qweight", "qzeros", "scales", "g_idx"):
        out[f"{p}.{key}"] = getattr(linear, key).detach().clone().contiguous()
    out[f"{p}.values"] = values.contiguous()
    convert_gptq_v2_to_v1_format_module(linear, quantize_config=types.SimpleNamespace(bits=bits, pack_dtype=torch.int32))
    out[f"{p}.qzeros_v1"] = linear.qzeros.detach().clone().contiguous()

# ---- QuantizeLinear and DequantizeLinear by blocks ----
import ml_dtypes as md  # noqa: E402
from onnx import TensorProto, helper  # noqa: E402
from onnx.reference import ReferenceEvaluator  # noqa: E402

ONNX = {"int4": TensorProto.INT4, "uint4": TensorProto.UINT4, "int8": TensorProto.INT8, "uint8": TensorProto.UINT8,
        "int16": TensorProto.INT16, "uint16": TensorProto.UINT16}
data = (rng.standard_normal((3, 10, 7)) * 40).astype(np.float32)
out["onnx.x"] = torch.from_numpy(data)
for name, kind in ONNX.items():
    bits = int(name.strip("uint"))
    lo, hi = (0, 2**bits - 1) if name[0] == "u" else (-(2 ** (bits - 1)), 2 ** (bits - 1) - 1)
    # 10 in blocks of 4: the last one is short.
    for axis, block in ((1, 4), (2, 7), (0, 1)):
        shape = list(data.shape)
        shape[axis] = -(-shape[axis] // block)
        scale = (rng.uniform(0.6, 1.4, shape) * 160 / 2**bits).astype(np.float32)
        zero = rng.integers(lo, hi + 1, shape)
        dtype = helper.tensor_dtype_to_np_dtype(kind)
        nodes = [helper.make_node("QuantizeLinear", ["x", "s", "z"], ["q"], axis=axis, block_size=block),
                 helper.make_node("DequantizeLinear", ["q", "s", "z"], ["y"], axis=axis, block_size=block)]
        value = helper.make_tensor_value_info
        graph = helper.make_graph(
            nodes, "blocks",
            [value("x", 1, None), value("s", 1, None), value("z", kind, None)],
            [value("q", kind, None), value("y", 1, None)])
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 23)])
        q, y = ReferenceEvaluator(model).run(None, {"x": data, "s": scale, "z": zero.astype(dtype)})
        p = f"onnx.{name}.{axis}.{block}"
        out |= {f"{p}.scale": torch.from_numpy(scale), f"{p}.zero": torch.from_numpy(zero.astype(np.int32)),
                f"{p}.q": torch.from_numpy(np.asarray(q).astype(np.int32)), f"{p}.y": torch.from_numpy(np.asarray(y))}

path = Path(__file__).parent.parent / "tests/data/blocks.safetensors"
save_file({k: v.contiguous().clone() for k, v in out.items()}, path)
print(f"{len(out)} tensors, {path.stat().st_size} bytes")
