"""A layer in the 8 bits of bitsandbytes (LLM.int8), as transformers saves it, and what it multiplies to.

Needs torch, bitsandbytes and safetensors; runs on the CPU. Writes tests/data/bnb8.safetensors.
"""
import pathlib

import bitsandbytes as bnb
import torch
from safetensors.torch import save_file

OUT = pathlib.Path(__file__).resolve().parent.parent / "tests/data/bnb8.safetensors"

g = torch.Generator().manual_seed(0)
# Rows of very different size, and one of zeros. Without a divisor in common with the 32 bits of a word.
w = torch.randn(9, 70, generator=g) * torch.exp(torch.randn(9, 1, generator=g) * 2)
w[4] = 0
dense = torch.nn.Linear(70, 9)
dense.weight.data = w.clone()
dense.bias.data = torch.randn(9, generator=g)

layer = bnb.nn.Linear8bitLt(70, 9, has_fp16_weights=False)
layer.load_state_dict(dense.state_dict())
layer = layer.to("cpu")
x = torch.randn(5, 70, generator=g)
layer(x)  # Quantizes it if moving it did not.
out = {f"m.proj.{k}": v.contiguous().clone() for k, v in layer.state_dict().items()}
print({k: (v.dtype, tuple(v.shape)) for k, v in out.items()})
assert out["m.proj.weight"].dtype == torch.int8
values = bnb.functional.int8_vectorwise_dequant(out["m.proj.weight"], out["m.proj.SCB"])
assert (values - w).abs().max() <= w.abs().max() / 127
# In double precision, so that only the rounding of forja counts.
out |= {"x": x, "values": values, "product": (x.double() @ values.double().T + dense.bias.double()).float()}
save_file(out, OUT)
