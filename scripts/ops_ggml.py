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

    def run(kinds, *more):
        """One turn. Gives the types that came out of it before its time was over."""
        gpu = ["--layers", "8", "--chain"] if a.device != "cpu" else ["--threads", "10"]
        order = [sys.executable, QUIET, "--final", "--all", a.bin, a.dir, "--device", a.device, "--types", ",".join(kinds), "--rounds", "4", *gpu, *more]
        out, found = subprocess.run(order, stdout=subprocess.PIPE, text=True).stdout, set()
        for line in out.splitlines():
            kind = (line.split() or [""])[0]
            if kind not in kinds:
                if " on " in line:
                    print(line, file=sys.stderr)
                continue
            for m, ours, theirs, gap in ROW.findall(line):
                found.add(kind)
                row = f"{kind}, {m} rows"
                if not ours:
                    best[1][row] = "no existe"
                    continue
                keep(0, row, float(ours))
                if float(gap) > APART:
                    best[1][row] = "distinto"
                    print(f"{row}: differs by {gap}", file=sys.stderr)
                else:
                    keep(1, row, float(theirs))
        print(*kinds, *more, "gave", len(found), file=sys.stderr, flush=True)
        for f, rows in zip(files, best):
            f.write_text("".join(f"{r}\t{rows[r]}\n" for r in known if r in rows))
        return found

    for _ in range(a.rounds):
        for more in [(), ("--tf32",)] if a.name in ("cuda", "vulkan-rtx") else [()]:
            left, per = a.types.split(","), 8
            while left:
                found = run(left[:per], *more)
                if not found:
                    if per == 1:
                        print("does not fit in a turn:", left.pop(0), file=sys.stderr)
                    per = 1
                    continue
                left, per = [k for k in left if k not in found], max(len(found), 1)


if __name__ == "__main__":
    main()
