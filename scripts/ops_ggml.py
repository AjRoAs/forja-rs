"""Products with stored weights against ggml, for docs/operaciones: `examples/ggml` type by type in turns of `bench_quiet.py`.

Usage: python scripts/ops_ggml.py LLAMA_DIR BIN DEVICE NAME [--rounds N] [--types Q8_0,Q4K]
`BIN` is target/release/examples/ggml, `DEVICE` cpu, cuda:0 or gpu:N, and `NAME` that of the files: forja-ggml-NAME.txt and
ggml-NAME.txt, with rows like `Q8_0, 16 rows`. The weights are of 4096x4096, and the rows of activations 1, 16 and 256; on
a GPU, 8 layers one after the other, so that the product is timed and not the wait. The best time of all rounds counts,
those already in the files included. On NVIDIA forja goes once in exact `f32` and once with TF32, which ggml always uses.
A product whose result is not that of ggml, or that ggml does not have, is written as such.
"""
import argparse
import os
import pathlib
import re
import subprocess
import sys

QUIET = os.path.expanduser("~/proyectos/forja-rs/scripts/bench_quiet.py")
DOCS = pathlib.Path(__file__).resolve().parent.parent / "docs" / "operaciones"
TYPES = ("F32 F16 BF16 Q8_0 Q4_0 Q4_1 Q5_0 Q5_1 Q4K Q5K Q6K Q2K Q3K IQ4_NL IQ4_XS MXFP4 TQ1_0 TQ2_0 IQ1_S IQ1_M IQ2_XXS IQ2_XS IQ2_S "
         "IQ3_XXS IQ3_S").split()
ROW = re.compile(r"(\d+) rows: (?:([\d.]+) / ([\d.]+) = [\d.]+ \(.*?\), differ (\S+)|not in ggml)")
# ggml rounds the activations to 8 bits for quantized weights, on the CPU and on CUDA; forja's GPUs do not.
APART = 0.05


def main():
    p = argparse.ArgumentParser()
    p.add_argument("dir")
    p.add_argument("bin")
    p.add_argument("device")
    p.add_argument("name")
    p.add_argument("--rounds", type=int, default=2)
    p.add_argument("--types", default=",".join(TYPES))
    a = p.parse_args()
    files = [DOCS / f"{who}-{a.name}.txt" for who in ("forja-ggml", "ggml")]
    best = [dict(line.split("\t") for line in f.read_text().splitlines()) if f.exists() else {} for f in files]
    known = [f"{t}, {m} rows" for t in TYPES for m in (1, 16, 256)]

    def keep(side, row, ms):
        old = best[side].get(row, "")
        if not old.replace(".", "", 1).isdigit() or ms < float(old):
            best[side][row] = f"{ms:.4f}"

    def run(kind, *more):
        gpu = ["--layers", "8", "--chain"] if a.device != "cpu" else ["--threads", "10"]
        order = [sys.executable, QUIET, "--final", "--all", a.bin, a.dir, "--device", a.device, "--types", kind, "--rounds", "4", *gpu, *more]
        out = subprocess.run(order, stdout=subprocess.PIPE, text=True).stdout
        found = False
        for line in out.splitlines():
            if line.split() and line.split()[0] == kind:
                for m, ours, theirs, gap in ROW.findall(line):
                    found, row = True, f"{kind}, {m} rows"
                    if not ours:
                        best[1][row] = "no existe"
                        continue
                    keep(0, row, float(ours))
                    if float(gap) > APART:
                        best[1][row] = "distinto"
                        print(f"{row}: differs by {gap}", file=sys.stderr)
                    else:
                        keep(1, row, float(theirs))
            elif " on " in line:
                print(line, file=sys.stderr)
        print(kind, *more, "" if found else "NOTHING: " + out[-200:], file=sys.stderr, flush=True)

    for _ in range(a.rounds):
        for kind in a.types.split(","):
            run(kind)
            if a.name in ("cuda", "vulkan-rtx"):
                run(kind, "--tf32")
            for f, rows in zip(files, best):
                f.write_text("".join(f"{r}\t{rows[r]}\n" for r in known if r in rows))


if __name__ == "__main__":
    main()
