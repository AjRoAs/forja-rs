"""LoRA adapters as PEFT and llama.cpp save them, for `forja::io::Adapter`.

Needs torch, transformers, peft, safetensors and gguf (`pip install gguf`). Writes tests/data/lora: a model, its
adapters, and what PEFT makes of them, merged and not.

    python scripts/gen_lora_fixtures.py
"""

import shutil
from pathlib import Path

import gguf
import torch
from peft import LoraConfig, get_peft_model
from safetensors.torch import load_file, save_file
from transformers.pytorch_utils import Conv1D

OUT = Path(__file__).resolve().parent.parent / "tests/data/lora"


class Net(torch.nn.Module):
    """A layer of each kind that takes adapters."""

    def __init__(self):
        super().__init__()
        self.embed = torch.nn.Embedding(9, 8)
        self.up = torch.nn.Linear(8, 32)
        self.down = torch.nn.Linear(32, 8, bias=False)
        self.gpt = Conv1D(6, 8)
        self.image = torch.nn.Conv2d(2, 4, (3, 2), padding=1)
        self.sound = torch.nn.Conv1d(3, 5, 3)
        self.head = torch.nn.Linear(6, 3)

    def forward(self, ids, image, sound):
        x = self.embed(ids)
        x = x + self.down(self.up(x).sin())
        return self.head(self.gpt(x)), self.image(image), self.sound(sound)


def make(name, config, **more):
    """An adapter with random values over the same model, and that model merged by PEFT."""
    net = Net()
    net.load_state_dict(load_file(OUT / "base.safetensors"))
    peft = get_peft_model(net, LoraConfig(**config))
    with torch.no_grad():
        for p in peft.parameters():
            if p.requires_grad:
                p += torch.randn_like(p) * 0.3
    peft.save_pretrained(OUT / name)
    (OUT / name / "README.md").unlink()
    apart = {}
    for layer in more.get("products", []):
        x = torch.randn(3, peft.base_model.model.get_submodule(layer).in_features)
        with torch.no_grad():
            apart[f"{layer}.x"], apart[f"{layer}.y"] = x, peft.base_model.model.get_submodule(layer)(x)
    merged = peft.merge_and_unload().state_dict()
    save_file({**merged, **apart}, OUT / name / "merged.safetensors")


def llama_cpp():
    """The layout of `convert_lora_to_gguf.py`, over the same matrices as the PEFT adapter `linear`."""
    t = load_file(OUT / "linear/adapter_model.safetensors")
    writer = gguf.GGUFWriter(OUT / "adapter.gguf", "llama")
    writer.add_type(gguf.GGUFType.ADAPTER)
    writer.add_string(gguf.Keys.Adapter.TYPE, "lora")
    writer.add_float32(gguf.Keys.Adapter.LORA_ALPHA, 6.0)
    for layer in ["up", "down"]:
        for half, name in [("a", "lora_A"), ("b", "lora_B")]:
            values = t[f"base_model.model.{layer}.{name}.weight"].contiguous().numpy()
            writer.add_tensor(f"{layer}.weight.lora_{half}", values)
    # The table of tokens has its halves the other way around.
    writer.add_tensor("token_embd.weight.lora_a", torch.randn(9, 2).numpy())
    writer.add_tensor("token_embd.weight.lora_b", torch.randn(8, 2).numpy())
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


if __name__ == "__main__":
    torch.manual_seed(11)
    shutil.rmtree(OUT, ignore_errors=True)
    OUT.mkdir(parents=True)
    save_file(Net().state_dict(), OUT / "base.safetensors")
    make("linear", dict(r=2, lora_alpha=6, target_modules=["up", "down"]), products=["up", "down"])
    make("patterns", dict(r=4, lora_alpha=6, use_rslora=True, target_modules=["up", "down", "head"],
                          rank_pattern={"up": 3}, alpha_pattern={"down": 5, "he.d": 2}))
    make("transposed", dict(r=2, lora_alpha=3, target_modules=["gpt"], fan_in_fan_out=True))
    make("kernels", dict(r=2, lora_alpha=3, target_modules=["image", "sound", "embed"]))
    make("whole", dict(r=2, lora_alpha=3, target_modules=["up"], modules_to_save=["head"], bias="all"))
    llama_cpp()
    for path in sorted(OUT.rglob("*")):
        print(path.relative_to(OUT), path.stat().st_size if path.is_file() else "")
