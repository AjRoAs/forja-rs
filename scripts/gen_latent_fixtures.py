"""Writes tests/data/latent.safetensors: the attention of DeepSeek V2 and V3 of transformers, with its gradients, for
tests/latent.rs. In single precision, the one that transformers normalizes and rotates in.

Usage: python scripts/gen_latent_fixtures.py   (needs torch, transformers and safetensors)
"""
from pathlib import Path
import sys

import torch
from safetensors.torch import save_file
from transformers import DeepseekV2Config, DeepseekV3Config
from transformers.models.deepseek_v2 import modeling_deepseek_v2 as v2
from transformers.models.deepseek_v3 import modeling_deepseek_v3 as v3

torch.manual_seed(0)
out = {}
SIZE, TIME = 12, 7
shape = dict(hidden_size=SIZE, num_attention_heads=3, num_key_value_heads=3, kv_lora_rank=8, qk_nope_head_dim=4,
             qk_rope_head_dim=4, v_head_dim=5, attn_implementation="eager")
yarn = dict(rope_type="yarn", rope_theta=10000.0, factor=4.0, original_max_position_embeddings=16, beta_fast=32,
            beta_slow=1, mscale=1.0, mscale_all_dim=0.707)
plain = dict(rope_type="default", rope_theta=10000.0)
positions = torch.arange(TIME)[None]
mask = torch.full((TIME, TIME), float("-inf")).triu(1)[None, None]

cases = [
    ("v2", v2.DeepseekV2Attention, v2.DeepseekV2RotaryEmbedding,
     DeepseekV2Config(**shape, q_lora_rank=None, rope_parameters=yarn)),
    ("v3", v3.DeepseekV3Attention, v3.DeepseekV3RotaryEmbedding,
     DeepseekV3Config(**shape, q_lora_rank=6, attention_bias=True, rope_parameters=plain)),
    ("halves", v3.DeepseekV3Attention, v3.DeepseekV3RotaryEmbedding,
     DeepseekV3Config(**shape, q_lora_rank=6, rope_interleave=False, rope_parameters=plain)),
]
for name, attention, rotary, config in cases:
    layer = attention(config, layer_idx=0)
    for p in layer.parameters():
        p.data = torch.randn_like(p) * 0.5
    x = torch.randn(2, TIME, SIZE, requires_grad=True)
    angles = rotary(config)(x, positions)
    y = layer(x, position_embeddings=angles, attention_mask=mask)[0]
    w = torch.randn_like(y)
    (y * w).sum().backward()
    out |= {f"{name}.x": x.detach(), f"{name}.x.grad": x.grad, f"{name}.y": y.detach(), f"{name}.w": w,
            f"{name}.scale": torch.tensor([layer.scaling])}
    for key, p in layer.named_parameters():
        out |= {f"{name}.{key}": p.detach(), f"{name}.{key}.grad": p.grad}

dest = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent.parent / "tests/data/latent.safetensors"
save_file({k: v.contiguous() for k, v in out.items()}, str(dest))
print("written", len(out), "tensors to", dest)
