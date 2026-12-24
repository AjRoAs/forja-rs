"""Writes docs/OPERACIONES.md from the times in docs/operaciones/*.txt.

Usage: python scripts/ops_table.py [--check]   `--check` lists the operations behind their reference and fails if any.
Each file holds `name<TAB>milliseconds`, as `examples/ops` and `scripts/bench_every_op.py` print them.
"""
import pathlib
import sys

DOCS = pathlib.Path(__file__).resolve().parent.parent / "docs"
LIMIT = 1.05  # noise between two runs of the same program

# Column, files of forja, files of the reference; the fastest of each side counts.
CUDA = ["torch-cuda", "torch-cuda-tf32"]
PAIRS = [
    ("CUDA", ["forja-cuda", "forja-cuda-fusion"], CUDA),
    ("Vulkan (RTX)", ["forja-vulkan-rtx"], CUDA),
    ("HIP (880M)", ["forja-hip-880m"], ["torch-hip-880m"]),
    ("Vulkan (880M)", ["forja-vulkan-880m"], ["torch-hip-880m"]),
    ("CPU", ["forja-cpu"], ["torch-cpu"]),
]


def best(files):
    out = {}
    for name in files:
        path = DOCS / "operaciones" / f"{name}.txt"
        for line in path.read_text().splitlines() if path.exists() else []:
            op, ms = line.split("\t")
            if float(ms) == float(ms):  # nan is an operation that failed
                out[op] = min(float(ms), out.get(op, float(ms)))
    return out


sides = [(device, best(ours), best(theirs)) for device, ours, theirs in PAIRS]
names = [n for n in sides[0][1] if not n.startswith("0 ")]
behind, rows = [], []
for n in names:
    cells = []
    for device, ours, theirs in sides:
        a, b = ours.get(n), theirs.get(n)
        text = " / ".join(f"{v:.3g}" if v else "–" for v in (a, b))
        if a and b and a / b > LIMIT:
            behind.append((device, a / b, n))
            text += f" (**{a / b:.2f}×**)"
        cells.append(text)
    rows.append(f"| {n} | {' | '.join(cells)} |\n")

if "--check" in sys.argv:
    for device, ratio, n in sorted(behind, key=lambda b: (b[0], -b[1])):
        print(f"{device}\t{ratio:.2f}\t{n}")
    sys.exit(bool(behind))

summary = "".join(
    f"| {device} | {sum(b[0] == device for b in behind)} | {sum(n in ours and n in theirs for n in names)} |\n"
    for device, ours, theirs in sides
)
(DOCS / "OPERACIONES.md").write_text(f"""# Cada operación contra su referencia

<!-- Lo escribe scripts/ops_table.py: no editar a mano. -->

Milisegundos, forja / referencia. En negrita, cuántas veces más tarda forja donde pasa de {LIMIT}. La referencia es PyTorch
en el mismo chip y en su modo más rápido (con TF32); para Vulkan, PyTorch con CUDA en la misma tarjeta. «–» es sin medir.

Se mide con `examples/ops` y `scripts/bench_every_op.py`, cada uno con `scripts/bench_quiet.py` delante.

| Dispositivo | Por detrás | Medidas en los dos |
|---|---|---|
{summary}
| Operación | {' | '.join(device for device, _, _ in sides)} |
|---|{'---|' * len(sides)}
{''.join(rows)}""")
print(summary)
