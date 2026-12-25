"""Writes docs/OPERACIONES.md and docs/OPERACIONES-PRIMERA.md from the times in docs/operaciones/*.txt.

Usage: python scripts/ops_table.py [--check [first] [device or name]...]
`--check` lists the operations behind their reference and fails if any, of the first call with `first`. The other
arguments keep the devices and the names that start with them.
Each file holds `name<TAB>milliseconds`, as `examples/ops` and `scripts/bench_every_op.py` print them.
"""
import pathlib
import sys

DOCS = pathlib.Path(__file__).resolve().parent.parent / "docs"
LIMIT = 1.05  # noise between two runs of the same program

# Column, files of forja, files of the reference; the fastest of each side counts.
CUDA = ["torch-cuda", "torch-cuda-tf32", "torch-cuda-tuned"]
HIP = ["torch-hip-880m", "torch-hip-880m-tuned"]
PAIRS = [
    ("CUDA", ["forja-cuda", "forja-cuda-fusion"], CUDA),
    ("Vulkan (RTX)", ["forja-vulkan-rtx", "forja-vulkan-rtx-fusion"], CUDA),
    ("OpenCL (RTX)", ["forja-opencl-rtx", "forja-opencl-rtx-fusion"], CUDA),
    ("HIP (880M)", ["forja-hip-880m", "forja-hip-880m-fusion"], HIP),
    ("Vulkan (880M)", ["forja-vulkan-880m", "forja-vulkan-880m-fusion"], HIP),
    ("CPU", ["forja-cpu"], ["torch-cpu"]),
]
FIRST = [
    ("CUDA", ["first-forja-cuda"], ["first-torch-cuda"]),
    ("Vulkan (RTX)", ["first-forja-vulkan-rtx"], ["first-torch-cuda"]),
    ("HIP (880M)", ["first-forja-hip-880m"], ["first-torch-hip-880m"]),
    ("Vulkan (880M)", ["first-forja-vulkan-880m"], ["first-torch-hip-880m"]),
    ("CPU", ["first-forja-cpu"], ["first-torch-cpu"]),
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


def compare(pairs):
    """The operations behind, the summary and the table."""
    sides = [(device, best(ours), best(theirs)) for device, ours, theirs in pairs]
    names = [n for n in dict.fromkeys(n for _, ours, _ in sides for n in ours) if not n.startswith("0 ")]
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
    summary = "| Dispositivo | Por detrás | Medidas en los dos |\n|---|---|---|\n" + "".join(
        f"| {device} | {sum(b[0] == device for b in behind)} | {sum(n in ours and n in theirs for n in names)} |\n"
        for device, ours, theirs in sides
    )
    head = f"| Operación | {' | '.join(device for device, _, _ in sides)} |\n|---|{'---|' * len(sides)}\n"
    return behind, summary, head + "".join(rows)


def check(args):
    first = args[:1] == ["first"]
    keep = args[1:] if first else args
    pairs = FIRST if first else PAIRS
    devices = [d for d, _, _ in pairs if any(d.startswith(k) for k in keep)]
    names = tuple(k for k in keep if not any(d.startswith(k) for d in devices))
    behind = [
        (device, ratio, n)
        for device, ratio, n in compare(pairs)[0]
        if (not devices or device in devices) and (not names or n.startswith(names))
    ]
    for device, ratio, n in sorted(behind, key=lambda b: (b[0], -b[1])):
        print(f"{device}\t{ratio:.2f}\t{n}")
    return bool(behind)


def write():
    _, summary, table = compare(PAIRS)
    (DOCS / "OPERACIONES.md").write_text(f"""# Cada operación contra su referencia

<!-- Lo escribe scripts/ops_table.py: no editar a mano. -->

Milisegundos, forja / referencia. En negrita, cuántas veces más tarda forja donde pasa de {LIMIT}. La referencia es PyTorch
en el mismo chip y en su modo más rápido (con TF32, y dejando que cuDNN o MIOpen prueben sus algoritmos); para Vulkan y
OpenCL, PyTorch con CUDA o con ROCm en la misma tarjeta. «–» es sin medir. Las filas `small 100 …` son 100 operaciones
seguidas sobre un tensor pequeño, donde manda el coste de lanzarlas. La primera llamada de cada operación está en
[OPERACIONES-PRIMERA.md](OPERACIONES-PRIMERA.md); cómo se mide y qué se comprobó de las referencias, en
[operaciones/LEEME.md](operaciones/LEEME.md).

{summary}
{table}""")
    print(summary)
    _, summary, table = compare(FIRST)
    (DOCS / "OPERACIONES-PRIMERA.md").write_text(f"""# La primera llamada de cada operación

<!-- Lo escribe scripts/ops_table.py: no editar a mano. -->

Milisegundos, forja / PyTorch, de la primera vez que un proceso hace cada operación (`--first`), con los kernels ya en la
caché de disco de cada uno. Las filas comparten kernels: la primera que usa uno paga por las siguientes. Es una sola
medida por fila, así que el ruido es mayor que en [OPERACIONES.md](OPERACIONES.md).

{summary}
{table}""")
    print(summary)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--check"]:
        sys.exit(check(sys.argv[2:]))
    write()
