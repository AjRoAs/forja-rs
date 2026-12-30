"""Write docs/PARIDAD-BURN.md, and docs/en/PARIDAD-BURN.md in English: the state in forja-rs of every entry of Burn's public API.

    python scripts/burn_parity.py            # writes the document
    python scripts/burn_parity.py --check    # fails if the document is out of date
    python scripts/burn_parity.py --card ID  # the gaps of one Kanban card

`scripts/burn_api.tsv` is the list of entries (see burn_api.py) and `scripts/burn_parity.txt` the
states, written by hand; its head explains the format. The script fails if an entry has no state, a
rule matches nothing, a gap has no card, or a rule names something that forja-rs does not define.
`scripts/burn_parity.en.tsv` holds each text of the rules, a tab and the same in English: one that is
missing, or that no rule uses any more, is an error too.
"""

import re
import sys
import tomllib
from collections import Counter, defaultdict
from fnmatch import fnmatchcase
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
API, RULES, OUT = ROOT / "scripts/burn_api.tsv", ROOT / "scripts/burn_parity.txt", ROOT / "docs/PARIDAD-BURN.md"
STATES = {
    "falta": "falta",
    "medias": "a medias",
    "equiv": "equivalente",
    "igual": "igual",
    "no": "no aplica",
}
STATES_EN = {
    "falta": "missing",
    "medias": "partial",
    "equiv": "equivalent",
    "igual": "same",
    "no": "not applicable",
}
ENGLISH, OUT_EN = ROOT / "scripts/burn_parity.en.tsv", ROOT / "docs/en/PARIDAD-BURN.md"
GAPS = ("falta", "medias")
# Types whose methods are functions of their own: each one needs a rule.
EXPLICIT = ("Tensor", "Device")
# Names in backticks that are not from forja-rs: Rust, crates, device names and what a gap lacks.
NOT_FORJA = """panic Debug derive struct f32 i32 Vec x no_std half gemm safetensors burn linalg pt pth DepthToSpace LRN
    cuda:N hip:N opencl:N gpu:N tan arange""".split()
# ONNX operators that the table of burn-onnx names in its own way.
ONNX_NAMES = {"Linear": "Gemm", "ReduceL": "ReduceL1"}


def expand(pattern):
    """`A::{b,c}` as `A::b` and `A::c`."""
    m = re.search(r"\{([^{}]*)\}", pattern)
    if not m:
        return [pattern]
    return [p for part in m[1].split(",") for p in expand(pattern[: m.start()] + part.strip() + pattern[m.end():])]


class Rule:
    def __init__(self, line, state, card, patterns, text):
        self.line, self.state, self.card, self.patterns, self.text = line, state, card, patterns, text
        self.items, self.members = [], []


def read_rules():
    cards, sections, intro, current, logical = {}, defaultdict(list), {}, None, []
    for number, line in enumerate(RULES.read_text().splitlines(), 1):
        if line.startswith((" ", "\t")) and line.strip() and logical:
            logical[-1][1] += " " + line.strip()
        elif line.strip() and not line.startswith("#"):
            logical.append([number, line.strip()])
    for number, line in logical:
        if line.startswith("@"):
            name, card, title = line[1:].split(None, 2)
            cards[name] = (card, title)
        elif line.startswith("["):
            current, _, about = line[1:].partition("]")
            intro[current] = about.strip()
        else:
            head, _, text = line.partition("|")
            head, _, names = head.partition(":")
            state, _, card = head.strip().partition(" ")
            if state not in STATES or (state in GAPS) != bool(card) or (card and card not in cards):
                sys.exit(f"{RULES.name}:{number}: bad state or card: {head!r}")
            if state != "igual" and not text.strip():
                sys.exit(f"{RULES.name}:{number}: say what forja-rs has, or why it does not apply")
            # Braces may hold spaces.
            names = re.sub(r"\{[^{}]*\}", lambda m: m[0].replace(" ", ""), names)
            patterns = [p for n in names.split() for p in expand(n)]
            sections[current].append(Rule(number, state, card, patterns, text.strip()))
    return cards, sections, intro


def match(rules, names, member):
    """The rule of every name. An exact name wins over a pattern, and the last pattern over others."""
    exact, globs = {}, []
    for r in rules:
        for p in r.patterns:
            if ("::" in p) != member and p not in names:
                continue
            if "*" in p and p not in names:
                globs.append((p, r))
            elif p in exact:
                sys.exit(f"{RULES.name}:{r.line}: {p} already has a state in line {exact[p].line}")
            else:
                exact[p] = r
    found = {}
    for n in names:
        found[n] = exact.get(n) or next((r for p, r in reversed(globs) if fnmatchcase(n, p)), None)
    return found


def onnx_rules(operators):
    """States of the ONNX operators, from the names that the importer matches on."""
    known = {"TfIdfVectorizer", "ImageScaler"}
    for f in (ROOT / "src/graph/ops").glob("*.rs"):
        for arm in re.findall(r'^ {8}((?:\| )?"[A-Z].*)$', f.read_text(), re.M):
            known |= set(re.findall(r'"([A-Z]\w+)"', arm.split("=>")[0]))
    # Those on sequences and subgraphs are a list.
    control = re.search(r"const OPS: .*?\];", (ROOT / "src/graph/control.rs").read_text(), re.S)
    known |= set(re.findall(r'"(\w+)"', control[0]))
    rules = {
        "igual": Rule(0, "igual", "", [], "`graph::Graph` lo importa y ejecuta; lo que falla de cada uno está en [ONNX.md](ONNX.md)"),
        "falta": Rule(0, "falta", "onnx", [], "el importador no lo tiene"),
        "ambos": Rule(0, "no", "", [], "burn-onnx no lo importa; forja-rs tampoco"),
        "ventaja": Rule(0, "no", "", [], "burn-onnx no lo importa; forja-rs sí"),
    }
    for op, state in operators:
        name = ONNX_NAMES.get(op, op)
        name = name if name in known else re.sub(r"[123]d$", "", name)
        if state == "import":
            rule = "igual" if name in known else "falta"
        else:
            rule = "ventaja" if name in known else "ambos"
        rules[rule].items.append(op)
    return [r for r in rules.values() if r.items]


def forja_names():
    """What the sources define in public: functions, types, fields, variants, modules and trait methods."""
    names = set(NOT_FORJA)
    for f in [*(ROOT / "src").rglob("*.rs"), *ROOT.glob("crates/*/src/**/*.rs")]:
        text = f.read_text()
        names |= set(re.findall(r"^\s*pub (?:const |unsafe |async )*(?:fn|struct|enum|trait|type|mod|const|static) (\w+)", text, re.M))
        names |= set(re.findall(r"^\s*pub (\w+):", text, re.M))
        for body in re.findall(r"^pub enum \w+ \{\n(.*?)^\}", text, re.M | re.S):
            names |= set(re.findall(r"^    ([A-Z]\w*)", body, re.M))
        for body in re.findall(r"^pub trait \w+[^{]*\{\n(.*?)^\}", text, re.M | re.S):
            names |= set(re.findall(r"^    fn (\w+)", body, re.M))
        names |= set(re.findall(r"^#\[macro_export\]\nmacro_rules! (\w+)", text, re.M))
        names |= {f.stem}
    names |= {p.stem for p in (ROOT / "examples").iterdir()} | {"examples"}
    for manifest in [ROOT / "Cargo.toml", *ROOT.glob("crates/*/Cargo.toml")]:
        names |= set(tomllib.loads(manifest.read_text()).get("features", {}))
    names |= {p.name.replace("-", "_") for p in (ROOT / "crates").iterdir()}
    tensor = "\n".join(f.read_text() for f in [ROOT / "src/tensor.rs", ROOT / "src/scheme.rs", ROOT / "src/shard.rs", *(ROOT / "src/tensor").rglob("*.rs")])
    methods = set(re.findall(r"^    pub (?:async )?fn (\w+)", tensor, re.M))
    return names, methods


def check_names(sections, api):
    """The names in backticks of what forja-rs has must exist in its sources."""
    (known, methods), bad = forja_names(), []

    def defined(path):
        owner, _, name = path.rpartition("::")
        return path in known or name in (methods if owner == "Tensor" else known)

    for section, rules in sections.items():
        for r in rules:
            if r.state == "no" or section == "onnx":
                continue
            # After «falta» comes what is missing.
            for code in re.findall(r"`([^`]+)`", r.text.split("falta")[0]):
                for path in re.findall(r"[A-Za-z_][\w:]*", re.sub(r"\([^)]*\)", "", code)):
                    if not defined(path):
                        bad.append(f"{RULES.name}:{r.line}: forja-rs does not define `{path}`")
            if r.state == "igual" and not r.text:
                bad += [
                    f"{RULES.name}:{r.line}: forja-rs does not define `{p}`"
                    for p in r.patterns if not defined(p)
                ]
    if bad:
        sys.exit("\n".join(bad))


def names_of(rule):
    """The entries of a rule, members grouped under their item."""
    by_owner = defaultdict(list)
    for m in rule.members:
        owner, _, name = m.rpartition("::")
        by_owner[owner].append(name)
    out = [f"`{i}`" for i in rule.items]
    out += [f"`{o}::{names[0]}`" if len(names) == 1 else f"`{o}::{{{', '.join(names)}}}`" for o, names in by_owner.items()]
    return ", ".join(out)


def load():
    head, api = [], defaultdict(list)
    for line in API.read_text().splitlines():
        if line.startswith("#"):
            head.append(line[2:])
            continue
        section, item, kind, members = line.split("\t")
        api[section].append((item, kind, members))
    cards, sections, intro = read_rules()
    errors, totals = [], {}
    for section, entries in api.items():
        if section == "onnx":
            sections[section] = onnx_rules([(i, m) for i, _, m in entries])
            totals[section] = (Counter({r.state: len(r.items) for r in sections[section]}),) * 2
            for state in STATES:
                totals[section][0][state] = sum(len(r.items) for r in sections[section] if r.state == state)
            continue
        rules = sections[section]
        items = [i for i, _, _ in entries]
        of_item = match(rules, items, False)
        members = [f"{i}::{m}" for i, _, ms in entries for m in ms.split()]
        of_member = match(rules, members, True)
        by_item, by_entry = Counter(), Counter()
        for i in items:
            rule = of_item[i]
            if not rule:
                errors.append(f"{section}: {i} has no state")
                continue
            rule.items.append(i)
            by_item[rule.state] += 1
            by_entry[rule.state] += 1
        for m in members:
            rule = of_member[m]
            if rule:
                rule.members.append(m)
            elif section == "burn-tensor" and m.rpartition("::")[0] in EXPLICIT:
                errors.append(f"{section}: {m} has no state")
            # A member without a rule of its own takes the state of its item.
            rule = rule or of_item[m.rpartition("::")[0]]
            if rule:
                by_entry[rule.state] += 1
        for r in rules:
            for p in r.patterns:
                names = members if "::" in p and p not in items else items
                if not any(n == p or fnmatchcase(n, p) for n in names):
                    errors.append(f"{RULES.name}:{r.line}: {p} matches nothing in {section}")
        totals[section] = (by_item, by_entry)
    errors += [f"{RULES.name}: section {s} is not in {API.name}" for s in sections if s not in api]
    if errors:
        sys.exit("\n".join(errors))
    check_names(sections, api)
    return head, cards, sections, intro, totals


def cell(text):
    return text.replace("|", "\\|")


def gaps(sections, card):
    for section, rules in sections.items():
        for r in rules:
            if r.card == card and (r.items or r.members):
                yield section, r


def translations(cards, sections, intro):
    """Every text of the rules, in English."""
    lines = [line.split("\t") for line in ENGLISH.read_text(encoding="utf-8").splitlines()]
    english = {es: en for es, en in lines}
    used = {title for _, title in cards.values()} | {i for i in intro.values() if i}
    used |= {r.text for rules in sections.values() for r in rules if r.text}
    if used != english.keys():
        sys.exit("\n".join([f"{ENGLISH.name}: no English for: {x}" for x in sorted(used - english.keys())]
                           + [f"{ENGLISH.name}: no rule says: {x}" for x in sorted(english.keys() - used)]))
    return english


def document(loaded, english=None):
    """The document in Spanish, or in English with `english`, the translation of each text."""
    head, cards, sections, intro, totals = loaded
    tr = english.__getitem__ if english else str
    say = lambda es, en: en if english else es  # noqa: E731
    states = STATES_EN if english else STATES
    order = list(STATES)
    row = lambda name, c: f"| {name} | " + " | ".join(str(c[s]) for s in order) + f" | {sum(c.values())} |"  # noqa: E731
    items, entries = Counter(), Counter()
    for i, e in totals.values():
        items += i
        entries += e
    out = [
        say("# Paridad con Burn", "# Parity with Burn"),
        "",
        say("[English](en/PARIDAD-BURN.md)", "[Español](../PARIDAD-BURN.md)"),
        "",
        say("Generado por `scripts/burn_parity.py`; no editar a mano.", "Written by `scripts/burn_parity.py`; do not edit by hand."),
        "",
        say("Referencia: ", "Reference: ") + say(" y ", " and ").join(h for h in head if h.startswith("burn")) + say(" (versión y commit).", " (version and commit)."),
        "",
        say("## Resumen", "## Summary"),
        "",
        say("| Sección | ", "| Section | ") + " | ".join(states[s].capitalize() for s in order) + " | Total |",
        "|---" * (len(order) + 2) + "|",
        *(row(f"[{s}](#{s})", totals[s][0]) for s in sections),
        row(say("**Elementos**", "**Items**"), items),
        row(say("**Con métodos, campos y variantes**", "**With methods, fields and variants**"), entries),
        "",
        say("- **Igual:** forja-rs lo tiene con el mismo nombre o el del operador de Rust.", "- **Same:** forja-rs has it with the same name, or that of the Rust operator."),
        say("- **Equivalente:** una sola llamada, operador o tipo de forja-rs hace lo mismo con otro nombre.", "- **Equivalent:** a single call, operator or type of forja-rs does the same under another name."),
        say("- **A medias:** forja-rs cubre parte; la fila dice qué falta.", "- **Partial:** forja-rs covers part of it; the row says what is missing."),
        say("- **Falta:** no hay una función que lo haga, aunque se pueda componer con varias.", "- **Missing:** no function does it, although several may compose it."),
        say("- **No aplica:** pieza interna de Burn o decisión de diseño distinta; la fila da el motivo.", "- **Not applicable:** an internal piece of Burn, or a different design decision; the row gives the reason."),
        "",
        say("Un **elemento** es un tipo, trait, función o macro. Sus métodos, campos y variantes toman su estado salvo que tengan fila propia (`Tipo::método`). "
        "«Igual» y «equivalente» salen de leer el código de los dos; quien los comprueba es la tarjeta de cada área y, al final, la auditoría.", "An **item** is a type, trait, function or macro. Its methods, fields and variants take its state unless they have a row of their own (`Type::method`). "
        "\"Same\" and \"equivalent\" come from reading the code of both; the card of each area checks them and, at the end, the audit."),
        "",
        say("## Huecos por tarjeta", "## Gaps by card"),
        "",
        say("| Tarjeta | | Filas | Elementos | Métodos y opciones sueltos |", "| Card | | Rows | Items | Loose methods and options |"),
        "|---|---|---|---|---|",
    ]
    for name, (card, title) in cards.items():
        rules = [r for _, r in gaps(sections, name)]
        if rules:
            out.append(f"| `{card}` | {tr(title)} | {len(rules)} | {sum(len(r.items) for r in rules)} | {sum(len(r.members) for r in rules)} |")
    out += [
        "",
        say("Los de una tarjeta: `python scripts/burn_parity.py --card ID`.", "Those of one card: `python scripts/burn_parity.py --card ID`."),
        "",
        say("## Cómo se actualiza", "## How to update it"),
        "",
        say("- **Al cerrar un hueco:** mover sus nombres en `scripts/burn_parity.txt` de `falta` o `medias` a `igual` o `equiv` y ejecutar `python scripts/burn_parity.py`. "
        "Falla si algo se queda sin estado, si un hueco no tiene tarjeta o si se cita un nombre que forja-rs no define.", "- **When a gap closes:** move its names in `scripts/burn_parity.txt` from `falta` or `medias` to `igual` or `equiv`, put its text in English in `scripts/burn_parity.en.tsv` and run `python scripts/burn_parity.py`. "
        "It fails if something is left without a state, if a gap has no card or if a name that forja-rs does not define is cited."),
        say("- **Con otra versión de Burn:** `scripts/burn_api.py` vuelve a sacar la lista del JSON de rustdoc (`build` y luego `list`), y el comparador señala lo que cambió.", "- **With another version of Burn:** `scripts/burn_api.py` takes the list again from the JSON of rustdoc (`build` and then `list`), and the comparison points at what changed."),
        say("- **No salen en la lista:** los métodos de traits de Rust implementados (`Add`, `Clone`, `From`), lo marcado `doc(hidden)` y lo que depende de features que no se compilan aquí "
        "(`rocm`, `metal`, `wgpu-msl`, `cpu`, `x86-v4`, `apple-amx`), que están en la sección [feature](#feature).", "- **Not in the list:** the methods of implemented Rust traits (`Add`, `Clone`, `From`), what is marked `doc(hidden)` and what depends on features that are not compiled here "
        "(`rocm`, `metal`, `wgpu-msl`, `cpu`, `x86-v4`, `apple-amx`), which are in the section [feature](#feature)."),
    ]
    for section, rules in sections.items():
        out += ["", f"## {section}", ""]
        if intro.get(section):
            out += [tr(intro[section]), ""]
        out += [say("| Estado | En Burn | En forja-rs | Tarjeta |", "| State | In Burn | In forja-rs | Card |"), "|---|---|---|---|"]
        for state in order:
            for r in rules:
                if r.state == state and (r.items or r.members):
                    card = f"`{cards[r.card][0]}`" if r.card else ""
                    out.append(f"| {states[state]} | {names_of(r)} | {cell(tr(r.text)) if r.text else say('mismo nombre', 'same name')} | {card} |")
    return "\n".join(out) + "\n"


def main():
    if "--card" in sys.argv:
        _, cards, sections, _, _ = load()
        wanted = sys.argv[sys.argv.index("--card") + 1]
        name = next((n for n, (c, _) in cards.items() if wanted in (n, c)), None) or sys.exit(f"unknown card {wanted}")
        for section, r in gaps(sections, name):
            print(f"- **{section}**, {STATES[r.state]}: {names_of(r)}" + (f" — {r.text}" if r.text else ""))
        return
    loaded = load()
    english = translations(*loaded[1:4])
    text = document(loaded)
    for out, content in ((OUT, text), (OUT_EN, document(loaded, english))):
        if "--check" not in sys.argv:
            out.write_text(content)
        elif out.read_text() != content:
            sys.exit(f"{out.relative_to(ROOT)} is out of date: run scripts/burn_parity.py")
    if "--check" in sys.argv:
        return
    print(next(line for line in text.splitlines() if line.startswith("| **Elementos**")))


main()
