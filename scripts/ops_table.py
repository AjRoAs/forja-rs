"""Writes docs/OPERACIONES.md, docs/OPERACIONES-LIBRERIAS.md and docs/OPERACIONES-PRIMERA.md from the times in
docs/operaciones/*.txt, and the same in English in docs/en.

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
# What the tables say in Spanish, for docs/en.
ENGLISH = {
    "| Dispositivo |": "| Device |",
    "| Por detrás | Medidas en los dos |": "| Behind | Measured in both |",
    "| Operación |": "| Operation |",
    "| Producto |": "| Product |",
    "| Librería |": "| Library |",
    "| Filas | forja más rápida | Igual (±5 %) | forja más lenta |": "| Rows | forja faster | Equal (±5%) | forja slower |",
    "librería, media geométrica |": "library, geometric mean |",
    "ggml, media geométrica |": "ggml, geometric mean |",
    "| no existe |": "| absent |",
    "| distinto |": "| different |",
    "| falla |": "| fails |",
    "| sin medir |": "| not measured |",
}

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


STORED = [
    "## Productos con pesos cuantizados, contra ggml\n\nMilisegundos, forja / ggml b13548.",
    "## Products with quantized weights, against ggml\n\nMilliseconds, forja / ggml b13548.",
]
ENGLISH[STORED[0]] = STORED[1]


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


def put(name, spanish, english, body):
    """Writes the document in both languages: `body` is tables, in Spanish."""
    note = "<!-- Lo escribe scripts/ops_table.py: no editar a mano. -->"
    title, text = spanish.split("\n\n", 1)
    (DOCS / name).write_text(f"{title}\n\n{note}\n\n[English](en/{name})\n\n{text}\n\n{body}")
    # Neighbouring cells share a bar, so a second pass finds those that the first one skips.
    for es, en in [*ENGLISH.items()] * 2:
        body = body.replace(es, en)
    note = "<!-- Written by scripts/ops_table.py: do not edit by hand. -->"
    title, text = english.split("\n\n", 1)
    (DOCS / "en" / name).write_text(f"{title}\n\n{note}\n\n[Español](../{name})\n\n{text}\n\n{body}")


def write():
    _, summary, table = compare(PAIRS)
    put("OPERACIONES.md", f"""# Cada operación contra su referencia

Milisegundos, forja / referencia. En negrita, cuántas veces más tarda forja donde pasa de {LIMIT}. La referencia es PyTorch
en el mismo chip y en su modo más rápido (con TF32, y dejando que cuDNN o MIOpen prueben sus algoritmos); para Vulkan y
OpenCL, PyTorch con CUDA o con ROCm en la misma tarjeta. «–» es sin medir. Las filas `small 100 …` son 100 operaciones
seguidas sobre un tensor pequeño, donde manda el coste de lanzarlas. La primera llamada de cada operación está en
[OPERACIONES-PRIMERA.md](OPERACIONES-PRIMERA.md); JAX, ONNX Runtime, Burn, CuPy, SciPy y ggml, en
[OPERACIONES-LIBRERIAS.md](OPERACIONES-LIBRERIAS.md); cómo se mide y qué se comprobó de las referencias, en
[operaciones/LEEME.md](operaciones/LEEME.md).""", f"""# Every operation against its reference

Milliseconds, forja / reference. In bold, how many times longer forja takes where it exceeds {LIMIT}. The reference is PyTorch
on the same chip and in its fastest mode (with TF32, and letting cuDNN or MIOpen try their algorithms); for Vulkan and
OpenCL, PyTorch with CUDA or with ROCm on the same card. "–" is not measured. The rows `small 100 …` are 100 operations
in a row on a small tensor, where the cost of launching them dominates. The first call of each operation is in
[OPERACIONES-PRIMERA.md](OPERACIONES-PRIMERA.md); JAX, ONNX Runtime, Burn, CuPy, SciPy and ggml, in
[OPERACIONES-LIBRERIAS.md](OPERACIONES-LIBRERIAS.md); how it is measured and what was checked of the references, in
[operaciones/LEEME.md](../operaciones/LEEME.md), in Spanish.""", f"{summary}\n{table}")
    print(summary)
    summary, tables = libraries()
    stored = quantized()
    if stored:
        stored = f"\n{STORED[0]}\n\n{stored}"
    put("OPERACIONES-LIBRERIAS.md", """# Cada operación contra las demás librerías

Milisegundos, y en negrita la más rápida de cada fila. Cada librería, en su modo más rápido. La meta de forja se cuenta contra
PyTorch, en [OPERACIONES.md](OPERACIONES.md); las demás informan. Versiones, cómo se mide y qué se comprobó, en
[operaciones/LEEME.md](operaciones/LEEME.md).

- «no existe»: la librería no tiene esa operación en ese dispositivo. «distinto»: la tiene, pero da otro resultado que forja, y
  no se midió. «falla»: da error. «–»: sin medir.""", """# Every operation against the other libraries

Milliseconds, and in bold the fastest of each row. Each library, in its fastest mode. The goal of forja is counted against
PyTorch, in [OPERACIONES.md](OPERACIONES.md); the others inform. Versions, how it is measured and what was checked, in
[operaciones/LEEME.md](../operaciones/LEEME.md), in Spanish.

- "absent": the library does not have that operation on that device. "different": it has it, but gives another result than
  forja, and was not measured. "fails": it gives an error. "–": not measured.""", f"{summary}{stored}{tables}")
    print(summary)
    _, summary, table = compare(FIRST)
    put("OPERACIONES-PRIMERA.md", """# La primera llamada de cada operación

Milisegundos, forja / PyTorch, de la primera vez que un proceso hace cada operación (`--first`), con los kernels ya en la
caché de disco de cada uno. Las filas comparten kernels: la primera que usa uno paga por las siguientes. Es una sola
medida por fila, así que el ruido es mayor que en [OPERACIONES.md](OPERACIONES.md).""", """# The first call of each operation

Milliseconds, forja / PyTorch, of the first time that a process does each operation (`--first`), with the kernels already in
the disk cache of each one. The rows share kernels: the first that uses one pays for the next. It is a single measurement
per row, so there is more noise than in [OPERACIONES.md](OPERACIONES.md).""", f"{summary}\n{table}")
    print(summary)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--check"]:
        sys.exit(check(sys.argv[2:]))
    write()
