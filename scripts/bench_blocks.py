"""Times products with block weights in the library of each format, at the sizes of
`examples/bench -- --blocks`: 4096x4096 weights by 1, 4, 16 and 256 rows.

Usage: python scripts/bench_blocks.py [cpu|cuda]...   (needs torch, torchao, bitsandbytes, gptqmodel)

Best of 7 in milliseconds after two warm-up runs, reading one element back as examples/bench does.
"""
import sys
import time

import torch

SIZE, ROWS = 4096, (1, 4, 16, 256)


def ms(f):
    def run():
        start = time.perf_counter()
        f().reshape(-1)[0].item()
        return (time.perf_counter() - start) * 1e3

    for _ in range(2):
        run()
    return min(run() for _ in range(7))


def report(name, dev, layer):
    with torch.no_grad():
        times = [ms(lambda x=torch.randn(m, SIZE, device=dev): layer(x)) for m in ROWS]
    print(f"  {name} by {', '.join(map(str, ROWS))} rows: {', '.join(f'{t:.2f}' for t in times)} ms", flush=True)


def gptq(w, dev, bits=4, group=128):
    """The kernel GPTQModel, and transformers through it, would pick on this device."""
    from gptqmodel.nn_modules.qlinear.torch import TorchLinear
    linear = TorchLinear(bits=bits, group_size=group, sym=True, desc_act=False, in_features=SIZE,
                         out_features=SIZE, bias=False, pack_dtype=torch.int32, register_buffers=True)
    groups = SIZE // group
    zero = 2 ** (bits - 1)
    scales = w.reshape(SIZE, groups, group).abs().amax(2) / (zero - 1)
    dense = torch.nn.Linear(SIZE, SIZE, bias=False)
    dense.weight.data = w
    linear.pack(dense, scales, torch.full((SIZE, groups), zero), torch.arange(SIZE) // group)
    linear.to(dev)
    linear.post_init()
    return linear.eval()


for dev in sys.argv[1:] or ["cpu"]:
    print(dev, torch.__version__, f"{torch.get_num_threads()} threads")
    torch.manual_seed(0)
    w = torch.randn(SIZE, SIZE)
    dense = w.to(dev)
    report("F32", dev, lambda x: torch.nn.functional.linear(x, dense))

    import bitsandbytes as bnb
    for kind in ("nf4", "fp4"):
        layer = bnb.nn.Linear4bit(SIZE, SIZE, bias=False, quant_type=kind, compute_dtype=torch.float32)
        layer.weight = bnb.nn.Params4bit(w, requires_grad=False, quant_type=kind)
        report(kind.upper() + " bitsandbytes", dev, layer.to(dev))

    report("GPTQ 4 bits GPTQModel", dev, gptq(w, dev))

    # torchao has no weight-only product for these: it opens the weight, as its emulated path does.
    from torchao.prototype.mx_formats.mx_tensor import MXTensor
    from torchao.prototype.mx_formats.nvfp4_tensor import NVFP4Tensor, per_tensor_amax_to_scale
    for name, elem in (("MXFP8_E4M3", torch.float8_e4m3fn), ("MXFP8_E5M2", torch.float8_e5m2),
                       ("MXFP6_E3M2", "fp6_e3m2"), ("MXFP6_E2M3", "fp6_e2m3")):
        t = MXTensor.to_mx(dense, elem)
        report(name + " torchao", dev, lambda x: torch.nn.functional.linear(x, t.dequantize(torch.float32)))
    t = NVFP4Tensor.to_nvfp4(dense, per_tensor_scale=per_tensor_amax_to_scale(dense.abs().max()))
    report("NVFP4 torchao", dev, lambda x: torch.nn.functional.linear(x, t.dequantize(torch.float32)))
