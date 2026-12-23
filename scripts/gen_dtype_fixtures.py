"""Writes tests/data/dtypes.safetensors: conversions of the element types, from ml_dtypes, numpy
and the ONNX reference, for tests/dtypes.rs.

Usage: python scripts/gen_dtype_fixtures.py   (needs numpy, ml_dtypes, onnx, safetensors and torch 2.16)

For each type NAME of 8 bits or fewer:
  NAME.codes    every code (not for the 16-bit integers), stored as forja stores the type (sub-byte types packed, first element
                in the lowest bits, as ONNX does)
  NAME.decoded  their values: float32, or int32 for the integers
  NAME.encoded  the codes of `x` (floats) or `ints` (integers), packed the same way
  NAME.saturated  for the floats, the codes of `x` by ONNX Cast with saturate=1
  NAME.from_float for the 4- and 2-bit integers, the codes of `quarters`
And `f64.x` (float64), `f64.rounded` (float32), plus `wide.*` for U32, I64 and U64.
"""
from pathlib import Path

import ml_dtypes as md
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
from onnx.reference import ReferenceEvaluator
from safetensors.numpy import save_file

OUT = Path(__file__).resolve().parent.parent / "tests" / "data" / "dtypes.safetensors"

FLOATS = {
    "f8e4m3fn": (md.float8_e4m3fn, TensorProto.FLOAT8E4M3FN),
    "f8e4m3fnuz": (md.float8_e4m3fnuz, TensorProto.FLOAT8E4M3FNUZ),
    "f8e5m2": (md.float8_e5m2, TensorProto.FLOAT8E5M2),
    "f8e5m2fnuz": (md.float8_e5m2fnuz, TensorProto.FLOAT8E5M2FNUZ),
    "f4e2m1": (md.float4_e2m1fn, TensorProto.FLOAT4E2M1),
}
INTS = {
    "i8": (np.int8, 8, TensorProto.INT8),
    "i16": (np.int16, 16, TensorProto.INT16),
    "u16": (np.uint16, 16, TensorProto.UINT16),
    "i4": (md.int4, 4, TensorProto.INT4),
    "u4": (md.uint4, 4, TensorProto.UINT4),
    "i2": (md.int2, 2, TensorProto.INT2),
    "u2": (md.uint2, 2, TensorProto.UINT2),
}
BITS = {name: 4 if name == "f4e2m1" else 8 for name in FLOATS} | {n: v[1] for n, v in INTS.items()}


def pack(codes, bits):
    """Codes (unsigned, one per element) as bytes, the first element in the lowest bits."""
    codes = np.asarray(codes, np.uint64)
    if bits >= 8:
        return codes.astype({8: np.uint8, 16: np.uint16}[bits]).view(np.uint8)
    per = 8 // bits
    padded = np.zeros(-(-len(codes) // per) * per, np.uint64)
    padded[: len(codes)] = codes
    shifts = np.arange(per, dtype=np.uint64) * bits
    return (padded.reshape(-1, per) << shifts).sum(axis=1).astype(np.uint8)


def raw_codes(values, bits):
    """The codes of an ml_dtypes or numpy array, one per element."""
    if bits >= 8:
        return values.view({8: np.uint8, 16: np.uint16}[bits]).astype(np.uint64)
    return values.view(np.uint8).astype(np.uint64) & ((1 << bits) - 1)


def onnx_cast(x, to, saturate):
    node = helper.make_node("Cast", ["x"], ["y"], to=to, saturate=saturate)
    graph = helper.make_graph(
        [node], "g",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [len(x)])],
        [helper.make_tensor_value_info("y", to, [len(x)])])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 25)])
    return ReferenceEvaluator(model).run(None, {"x": x})[0]


def float_inputs():
    """Every value of every small float, the midpoints between neighbours, one ulp either side,
    the specials and random values over a wide range."""
    xs = [np.array([0.0, -0.0, np.inf, -np.inf, np.nan, 1e-30, -1e-30, 3e38, -3e38,
                    1.4e-45, -1.4e-45], np.float32)]
    xs.append(np.array([0x7FC00000, 0xFFC00000, 0x7F800001, 0xFFA00000, 0x7FB00000],
                       np.uint32).view(np.float32))
    for ty, _ in FLOATS.values():
        n = 16 if ty == md.float4_e2m1fn else 256
        v = np.arange(n, dtype=np.uint8).view(ty).astype(np.float32)
        v = np.unique(v[np.isfinite(v)])
        mids = ((v[:-1].astype(np.float64) + v[1:]) / 2).astype(np.float32)
        top = v[-1] * 1.0625
        for w in (v, mids, np.array([top, -top, v[-1] * 2], np.float32)):
            xs += [w, np.nextafter(w, np.float32(np.inf)), np.nextafter(w, np.float32(-np.inf))]
    rng = np.random.default_rng(7)
    xs.append((rng.standard_normal(4000) * np.exp2(rng.integers(-30, 20, 4000))).astype(np.float32))
    return np.concatenate(xs).astype(np.float32)


def main():
    out = {}
    x = float_inputs()
    out["x"] = x
    ints = np.concatenate([np.arange(-70000, 70000, 37), np.arange(-300, 300),
                           [2**31 - 1, -2**31, 65535, 65536, -32769, 32768, 255, 256, -129]])
    ints = ints.astype(np.int32)
    out["ints"] = ints
    quarters = (np.arange(-80, 81) / 4).astype(np.float32)
    out["quarters"] = quarters
    for name, (ty, onnx_type) in FLOATS.items():
        bits = BITS[name]
        codes = np.arange(1 << bits, dtype=np.uint64)
        out[f"{name}.codes"] = pack(codes, bits)
        out[f"{name}.decoded"] = codes.astype(np.uint8).view(ty).astype(np.float32)
        out[f"{name}.encoded"] = pack(raw_codes(x.astype(ty), bits), bits)
        sat = onnx_cast(x, onnx_type, 1)
        out[f"{name}.saturated"] = pack(raw_codes(sat, bits), bits)
        # The ONNX reference packs sub-byte types the same way.
        if bits < 8:
            ref = numpy_helper.from_array(sat).raw_data
            assert ref == out[f"{name}.saturated"].tobytes(), name
    for name, (ty, bits, onnx_type) in INTS.items():
        codes = np.arange(1 << bits, dtype=np.uint64)
        decoded = codes.astype(np.int64)
        if name[0] == "i":
            decoded = (decoded + 2 ** (bits - 1)) % 2**bits - 2 ** (bits - 1)
        # ml_dtypes agrees: the value of each code read back from the type.
        assert (decoded.astype(ty).astype(np.int64) == decoded).all(), name
        # The 16-bit ones are checked by the same formula in the test, without 400 KB of data.
        if bits < 16:
            out[f"{name}.codes"] = pack(codes, bits)
            out[f"{name}.decoded"] = decoded.astype(np.int32)
        out[f"{name}.encoded"] = pack(raw_codes(ints.astype(ty), bits), bits)
        if bits < 8:
            # From floats ml_dtypes truncates and gives 0 out of range; from integers it wraps.
            out[f"{name}.from_float"] = pack(raw_codes(quarters.astype(ty), bits), bits)
        if bits < 8:
            small = np.array([-2, 1, -1, 0, 1], np.int32) if name[0] == "i" else np.array([1, 2, 3, 0, 1])
            ref = numpy_helper.from_array(small.astype(ty)).raw_data
            assert ref == pack(raw_codes(small.astype(ty), bits), bits).tobytes(), name
    rng = np.random.default_rng(8)
    f64 = np.concatenate([
        np.array([0.0, -0.0, np.inf, -np.inf, np.nan, 1.0, np.finfo(np.float64).max,
                  np.finfo(np.float32).max * (1 + 2.0**-25), np.finfo(np.float32).max * (1 + 2.0**-24),
                  2.0**-149, 2.0**-150, 3 * 2.0**-150, 2.0**-151, 1e-300, 1 + 2.0**-24,
                  1 + 2.0**-24 + 2.0**-50]),
        rng.standard_normal(3000) * np.exp2(rng.integers(-160, 140, 3000))])
    out["f64.x"] = f64
    with np.errstate(over="ignore"):
        out["f64.rounded"] = f64.astype(np.float32)
    wide = {
        "u32": np.array([0, 1, 2**31 - 1, 2**31, 2**32 - 1], np.uint32),
        "i64": np.array([0, -1, 2**31 - 1, 2**31, -2**31, -2**31 - 1, 2**62, -2**63, 2**63 - 1], np.int64),
        "u64": np.array([0, 1, 2**31 - 1, 2**31, 2**32, 2**64 - 1], np.uint64),
    }
    for name, v in wide.items():
        out[f"wide.{name}"] = v
        out[f"wide.{name}.lane"] = np.clip(v.astype(object), -2**31, 2**31 - 1).astype(np.int32)
    # PyTorch 2.16 CPU saturates E4M3FN; the other formats use the normal cast.
    # NaN payloads differ between the two libraries; test class, not payload, there.
    import torch
    for name, (ty, _) in FLOATS.items():
        if BITS[name] != 8:
            continue
        dtype = getattr(torch, ty.__name__)
        codes = torch.from_numpy(out[f"{name}.codes"]).view(dtype)
        actual = codes.float().numpy()
        expected = out[f"{name}.decoded"]
        np.testing.assert_array_equal(np.isnan(actual), np.isnan(expected))
        finite_or_inf = ~np.isnan(expected)
        np.testing.assert_array_equal(actual.view(np.uint32)[finite_or_inf],
                                      expected.view(np.uint32)[finite_or_inf])
        mode = "saturated" if name == "f8e4m3fn" else "encoded"
        encoded = torch.from_numpy(x).to(dtype)
        want = out[f"{name}.{mode}"]
        nan = np.isnan(want.view(ty).astype(np.float32))
        np.testing.assert_array_equal(encoded.float().isnan().numpy(), nan)
        np.testing.assert_array_equal(encoded.view(torch.uint8).numpy()[~nan], want[~nan])
    save_file(out, str(OUT))
    print(f"{OUT}: {len(out)} tensors, {len(x)} floats, onnx {onnx.__version__}, ml_dtypes {md.__version__}")


if __name__ == "__main__":
    main()
