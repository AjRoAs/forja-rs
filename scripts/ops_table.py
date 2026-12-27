"""Writes docs/OPERACIONES.md, docs/OPERACIONES-LIBRERIAS.md and docs/OPERACIONES-PRIMERA.md from the times in
docs/operaciones/*.txt.

Usage: python scripts/ops_table.py [--check [first] [device or name]...]
`--check` lists the operations behind their reference and fails if any, of the first call with `first`. The other
arguments keep the devices and the names that start with them. The reference is PyTorch; the other libraries only inform.
Each file holds `name<TAB>milliseconds`, as `examples/ops` and `scripts/bench_every_op.py` print them. Instead of a time,
those of the other libraries may say why there is none (`scripts/ops_turns.py`).
"""
import math
import pathlib
import sys

DOCS = pathlib.Path(__file__).resolve().parent.parent / "docs"
LIMIT = 1.05  # noise between two runs of the same program

# Column, files of forja, files of the reference; the fastest of each side counts.
CUDA = ["torch-cuda", "torch-cuda-tf32", "torch-cuda-tuned"]
HIP = ["torch-hip-880m", "torch-hip-880m-tuned"]
PAIRS = [
    ("CUDA", ["forja-cuda", "forja-cuda-fusion", "forja-cuda-tf32"], CUDA),
    ("Vulkan (RTX)", ["forja-vulkan-rtx", "forja-vulkan-rtx-fusion", "forja-vulkan-rtx-tf32"], CUDA),
    ("OpenCL (RTX)", ["forja-opencl-rtx", "forja-opencl-rtx-fusion", "forja-opencl-rtx-tf32"], CUDA),
    ("HIP (880M)", ["forja-hip-880m", "forja-hip-880m-fusion", "forja-hip-880m-tf32"], HIP),
    ("Vulkan (880M)", ["forja-vulkan-880m", "forja-vulkan-880m-fusion", "forja-vulkan-880m-tf32"], HIP),
    ("CPU", ["forja-cpu"], ["torch-cpu"]),
]
FIRST = [
    ("CUDA", ["first-forja-cuda"], ["first-torch-cuda"]),
    ("Vulkan (RTX)", ["first-forja-vulkan-rtx"], ["first-torch-cuda"]),
    ("HIP (880M)", ["first-forja-hip-880m"], ["first-torch-hip-880m"]),
    ("Vulkan (880M)", ["first-forja-vulkan-880m"], ["first-torch-hip-880m"]),
    ("CPU", ["first-forja-cpu"], ["first-torch-cpu"]),
]
# The other libraries that run on each device.
LIBRARIES = {
    "CUDA": [("JAX", ["jax-cuda", "jax-cuda-tf32"]), ("ONNX Runtime", ["ort-cuda", "ort-cuda-tf32"]), ("Burn", ["burn-cuda"]), ("CuPy", ["cupy-cuda"])],
    "Vulkan (RTX)": [("Burn", ["burn-vulkan-rtx"])],
    "Vulkan (880M)": [("Burn", ["burn-vulkan-880m"])],
    "CPU": [("JAX", ["jax-cpu"]), ("ONNX Runtime", ["ort-cpu"]), ("Burn", ["burn-cpu"]), ("SciPy/NumPy", ["scipy-cpu"])],
}
# Quantized products: device, times of forja and of ggml by `examples/ggml`.
GGML = [("CPU", "cpu"), ("CUDA", "cuda"), ("Vulkan (RTX)", "vulkan-rtx"), ("Vulkan (880M)", "vulkan-880m")]


def read(files):
    """The best time of each row, and what is said of those without any."""
    times, said = {}, {}
    for name in files:
        path = DOCS / "operaciones" / f"{name}.txt"
        for line in path.read_text().splitlines() if path.exists() else []:
            op, ms = line.split("\t")
            try:
                ms = float(ms)
            except ValueError:
                said[op] = ms
                continue
            if ms == ms:
                times[op] = min(ms, times.get(op, ms))
            else:  # it failed
                said.setdefault(op, "falla")
    return times, said


def best(files):
    return read(files)[0]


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


def against(ours, theirs):
    """`(forja faster, equal, forja slower, geometric mean of forja / library)` over the rows that both have."""
    ratios = [ours[n] / theirs[n] for n in ours if n in theirs and ours[n] and theirs[n] and not n.startswith("0 ")]
    ahead, back = sum(r < 1 / LIMIT for r in ratios), sum(r > LIMIT for r in ratios)
    mean = math.exp(sum(map(math.log, ratios)) / len(ratios)) if ratios else float("nan")
    return ahead, len(ratios) - ahead - back, back, mean


def libraries():
    """The summary, and a table for each device with a column for each library."""
    summary = "| Dispositivo | Librería | Filas | forja más rápida | Igual (±5 %) | forja más lenta | forja / librería, media geométrica |\n|---|---|---|---|---|---|---|\n"
    tables = ""
    for device, ours, torch in PAIRS:
        columns = [(name, *read(files)) for name, files in LIBRARIES.get(device, [])]
        columns = [c for c in columns if c[1]]
        if not columns:
            continue
        mine = best(ours)
        # PyTorch has no Vulkan: that of the same card, with CUDA or ROCm.
        columns.insert(0, ("PyTorch" if device in ("CUDA", "CPU") else f"PyTorch ({'CUDA' if 'RTX' in device else 'ROCm'})", *read(torch)))
        for name, times, _ in columns:
            ahead, same, back, mean = against(mine, times)
            summary += f"| {device} | {name} | {ahead + same + back} | {ahead} | {same} | {back} | {mean:.2f} |\n"
        tables += f"\n## {device}\n\n| Operación | forja | {' | '.join(name for name, _, _ in columns)} |\n|---|---|{'---|' * len(columns)}\n"
        for n in mine:
            if n.startswith("0 "):
                continue
            row = [(mine[n], "–")] + [(times.get(n), said.get(n, "–")) for _, times, said in columns]
            least = min(t for t, _ in row if t)
            cells = [why if not t else f"**{t:.3g}**" if t == least else f"{t:.3g}" for t, why in row]
            tables += f"| {n} | {' | '.join(cells)} |\n"
    return summary, tables


def quantized():
    out = ""
    sides = [(device, best([f"forja-ggml-{file}"]), best([f"ggml-{file}"])) for device, file in GGML]
    sides = [s for s in sides if s[2]]
    if not sides:
        return out
    out += "| Dispositivo | Filas | forja más rápida | Igual (±5 %) | forja más lenta | forja / ggml, media geométrica |\n|---|---|---|---|---|---|\n"
    for device, ours, theirs in sides:
        ahead, same, back, mean = against(ours, theirs)
        out += f"| {device} | {ahead + same + back} | {ahead} | {same} | {back} | {mean:.2f} |\n"
    out += f"\n| Producto | {' | '.join(device for device, _, _ in sides)} |\n|---|{'---|' * len(sides)}\n"
    for n in dict.fromkeys(n for _, ours, _ in sides for n in ours):
        cells = []
        for _, ours, theirs in sides:
            a, b = ours.get(n), theirs.get(n)
            text = [f"{v:.3g}" if v else "–" for v in (a, b)]
            if a and b:
                text[a > b] = f"**{text[a > b]}**"
            cells.append(" / ".join(text))
        out += f"| {n} | {' | '.join(cells)} |\n"
    return out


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
[OPERACIONES-PRIMERA.md](OPERACIONES-PRIMERA.md); JAX, ONNX Runtime, Burn, CuPy, SciPy y ggml, en
[OPERACIONES-LIBRERIAS.md](OPERACIONES-LIBRERIAS.md); cómo se mide y qué se comprobó de las referencias, en
[operaciones/LEEME.md](operaciones/LEEME.md).

{summary}
{table}""")
    print(summary)
    summary, tables = libraries()
    stored = quantized()
    if stored:
        stored = f"\n## Productos con pesos cuantizados, contra ggml\n\nMilisegundos, forja / ggml b13548.\n\n{stored}"
    (DOCS / "OPERACIONES-LIBRERIAS.md").write_text(f"""# Cada operación contra las demás librerías

<!-- Lo escribe scripts/ops_table.py: no editar a mano. -->

Milisegundos, y en negrita la más rápida de cada fila. Cada librería, en su modo más rápido. La meta de forja se cuenta contra
PyTorch, en [OPERACIONES.md](OPERACIONES.md); las demás informan. Versiones, cómo se mide y qué se comprobó, en
[operaciones/LEEME.md](operaciones/LEEME.md).

- «no existe»: la librería no tiene esa operación en ese dispositivo. «distinto»: la tiene, pero da otro resultado que forja, y
  no se midió. «falla»: da error. «–»: sin medir.

{summary}{stored}{tables}""")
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
