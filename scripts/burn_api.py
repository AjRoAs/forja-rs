"""List the public API of Burn from the JSON that rustdoc writes.

    python -I scripts/burn_api.py build BURN_CHECKOUT TARGET_DIR   # compiles Burn, about 2 minutes
    python -I scripts/burn_api.py list BURN_CHECKOUT TARGET_DIR BURN_ONNX_CHECKOUT > scripts/burn_api.tsv

Tab-separated columns: section, item, kind and members (public methods, fields and variants). With
`--signatures`, one line per member with its signature. An item reached through several re-exports
appears once, under the crate that defines it. Methods of implemented traits (`Clone`, the arithmetic
operators) are not listed. `scripts/burn_parity.py` compares the list with forja.
"""

import json
import os
import re
import subprocess
import sys
import tomllib
from collections import Counter
from pathlib import Path

# The crates whose public API is walked from the root.
ROOTS = [
    "burn", "burn-core", "burn-tensor", "burn-nn", "burn-optim", "burn-train", "burn-dataset", "burn-store",
    "burn-vision", "burn-signal", "burn-linalg", "burn-rl", "burn-shard", "burn-remote", "burn-router",
    "burn-fusion", "burn-capture",
]
# Crates that the ones above re-export: only what is reached from a root is listed.
SUPPORT = [
    "burn-backend", "burn-std", "burn-derive", "burn-instrument", "burn-pack", "burn-ir", "burn-dispatch",
    "burn-autodiff", "burn-communication", "burn-einsum", "burn-backend-extension", "pytorch-reader",
]
FEATURES = [
    *("burn/" + f for f in (
        "train rl tui metrics vision signal linalg store pytorch safetensors dataset audio sqlite network flex "
        "capture shard remote remote-server remote-websocket external extension ir fusion autodiff instrument "
        "wgpu vulkan webgpu cuda cubecl autotune persistence template"
    ).split()),
    "burn-train/vision", "burn-vision/loss", "burn-dataset/builtin-sources", "burn-dataset/dataframe",
    "burn-dataset/fake",
]
KINDS = {
    "function", "struct", "enum", "union", "trait", "trait_alias", "type_alias", "constant", "static", "macro",
    "proc_macro",
}


def build(burn, target):
    packages = [a for c in ROOTS + SUPPORT for a in ("-p", c)]
    env = os.environ | {
        "CARGO_TARGET_DIR": str(Path(target).resolve()),
        # The JSON output of rustdoc is unstable; this lets the stable toolchain write it.
        "RUSTC_BOOTSTRAP": "1",
        "RUSTDOCFLAGS": "-Z unstable-options --output-format json --cap-lints allow",
    }
    subprocess.run(["cargo", "doc", "--no-deps", *packages, "--features", ",".join(FEATURES)], cwd=burn, env=env, check=True)


def kind_of(item):
    return next(iter(item["inner"]))


def show(t):
    """A type as Rust writes it, without paths."""
    if t is None:
        return "_"
    (k, v), = t.items() if isinstance(t, dict) else ((t, None),)
    if k == "resolved_path":
        return v["path"].split("::")[-1] + generics(v.get("args"))
    if k in ("generic", "primitive"):
        return v
    if k == "borrowed_ref":
        return "&" + ("mut " if v["is_mutable"] else "") + show(v["type"])
    if k == "raw_pointer":
        return "*" + ("mut " if v["is_mutable"] else "const ") + show(v["type"])
    if k == "tuple":
        return "(" + ", ".join(map(show, v)) + ")"
    if k == "slice":
        return f"[{show(v)}]"
    if k == "array":
        return f"[{show(v['type'])}; {v['len']}]"
    if k == "impl_trait":
        return "impl " + bounds(v)
    if k == "dyn_trait":
        return "dyn " + " + ".join(b["trait"]["path"].split("::")[-1] + generics(b["trait"].get("args")) for b in v["traits"])
    if k == "qualified_path":
        return f"{show(v['self_type'])}::{v['name']}"
    if k == "function_pointer":
        return "fn" + signature(v["sig"])
    return k


def bounds(bs):
    return " + ".join(
        b["trait_bound"]["trait"]["path"].split("::")[-1] + generics(b["trait_bound"]["trait"].get("args"))
        for b in bs if "trait_bound" in b
    )


def generics(args):
    if not args:
        return ""
    if "parenthesized" in args:
        p = args["parenthesized"]
        out = f" -> {show(p['output'])}" if p["output"] else ""
        return "(" + ", ".join(map(show, p["inputs"])) + ")" + out
    parts = []
    for a in args.get("angle_bracketed", {}).get("args", []):
        if "type" in a:
            parts.append(show(a["type"]))
        elif "const" in a:
            parts.append(a["const"]["expr"])
    for c in args.get("angle_bracketed", {}).get("constraints", []):
        eq = c["binding"].get("equality", {})
        parts.append(f"{c['name']} = {show(eq['type'])}" if "type" in eq else c["name"])
    return f"<{', '.join(parts)}>" if parts else ""


def signature(sig):
    args = ", ".join("self" if n == "self" else f"{n}: {show(t)}" for n, t in sig["inputs"])
    return f"({args})" + (f" -> {show(sig['output'])}" if sig["output"] else "")


class Api:
    def __init__(self, target):
        self.docs = {}
        for c in ROOTS + SUPPORT:
            name = c.replace("-", "_")
            doc = json.loads((Path(target) / "doc" / f"{name}.json").read_text())
            # Canonical path to id, for the re-exports of other crates.
            doc["by_path"] = {tuple(p["path"]): i for i, p in doc["paths"].items() if p["crate_id"] == 0}
            self.docs[name] = doc
        self.seen = set()
        self.external = set()
        self.entries = {}

    def find(self, crate, item_id):
        """The crate and id that define an item, or None if it is outside Burn."""
        doc = self.docs[crate]
        item_id = str(item_id)
        if item_id in doc["index"]:
            return crate, item_id
        path = doc["paths"].get(item_id)
        if not path or path["path"][0] not in self.docs:
            return None
        owner = path["path"][0]
        found = self.docs[owner]["by_path"].get(tuple(path["path"]))
        return (owner, found) if found and found in self.docs[owner]["index"] else None

    def add(self, crate, key, kind, text=""):
        self.entries.setdefault((crate, key), (kind, " ".join(text.split())))

    def walk(self, crate, item_id, path):
        if (crate, item_id) in self.seen:
            return
        item = self.docs[crate]["index"][item_id]
        kind = kind_of(item)
        if "#[doc(hidden)]" in str(item["attrs"]) or "doc(hidden)" in str(item["attrs"]):
            return
        inner = item["inner"][kind]
        if kind == "use":
            found = inner["id"] is not None and self.find(crate, inner["id"])
            if not found:
                # From another project, such as CubeCL or serde: one entry, without its members. Several
                # crates may re-export the same one; `crate::` is the derive macro of a listed trait.
                name = inner["source"].split("::")[-1] + "/*" if inner["is_glob"] else inner["name"]
                if not inner["source"].startswith("crate::") and name not in self.external:
                    self.external.add(name)
                    self.add(crate, "::".join(path + [name]), "re-export", inner["source"])
                return
            target = self.docs[found[0]]["index"][found[1]]
            if inner["is_glob"] and kind_of(target) == "enum":
                return
            self.walk(*found, path if inner["is_glob"] or kind_of(target) != "module" else path + [inner["name"]])
            return
        self.seen.add((crate, item_id))
        if kind == "module":
            for child in inner["items"]:
                if str(child) in self.docs[crate]["index"]:
                    self.walk(crate, str(child), path if item["name"] == crate else path + [item["name"]])
            return
        if kind not in KINDS:
            return
        # The path where the item is defined, with the private modules, as the source tree shows it.
        where = self.docs[crate]["paths"].get(item_id, {}).get("path") or [crate, item["name"]]
        key = "::".join(where[1:])
        if kind == "function":
            return self.add(crate, key, "fn", signature(inner["sig"]))
        self.add(crate, key, {"proc_macro": "macro", "type_alias": "type", "constant": "const"}.get(kind, kind))
        if kind == "trait":
            for child in inner["items"]:
                child = self.docs[crate]["index"].get(str(child))
                if child and kind_of(child) == "function" and "doc(hidden)" not in str(child["attrs"]):
                    self.add(crate, f"{key}::{child['name']}", "method", signature(child["inner"]["function"]["sig"]))
        for impl in inner.get("impls", []) if isinstance(inner, dict) else []:
            impl = self.docs[crate]["index"].get(str(impl))
            if not impl or impl["inner"]["impl"]["trait"]:
                continue
            for child in impl["inner"]["impl"]["items"]:
                child = self.docs[crate]["index"].get(str(child))
                if child and child["visibility"] == "public" and kind_of(child) == "function" and "doc(hidden)" not in str(child["attrs"]):
                    self.add(crate, f"{key}::{child['name']}", "method", signature(child["inner"]["function"]["sig"]))
        if kind == "enum":
            for v in inner["variants"]:
                self.add(crate, f"{key}::{self.docs[crate]['index'][str(v)]['name']}", "variant")
        if kind == "struct" and isinstance(inner["kind"], dict) and "plain" in inner["kind"]:
            for f in inner["kind"]["plain"]["fields"]:
                f = self.docs[crate]["index"].get(str(f))
                if f and f["visibility"] == "public":
                    self.add(crate, f"{key}::{f['name']}", "field", show(f["inner"]["struct_field"]))

    def run(self):
        for c in reversed(ROOTS):
            c = c.replace("-", "_")
            self.walk(c, str(self.docs[c]["root"]), [])
        return self.entries


def features(burn):
    manifest = tomllib.loads((Path(burn) / "crates/burn/Cargo.toml").read_text())
    return sorted(manifest["features"])


def onnx(checkout):
    """The operators of the support table of burn-onnx, with whether it imports them."""
    text = (Path(checkout) / "SUPPORTED-ONNX-OPS.md").read_text()
    rows = re.findall(r"^\| \[?(\w+)\]?(?:\[\d+\])?\s*\| (✅|❌)", text, re.M)
    return [(op, "import" if ok == "✅" else "not imported") for op, ok in rows]


def short_names(keys):
    """The shortest path that names each item within its crate."""
    count = Counter("::".join(k.split("::")[-n:]) for k in keys for n in range(1, k.count("::") + 2))
    return {
        k: next((s for n in range(1, k.count("::") + 2) if count[s := "::".join(k.split("::")[-n:])] == 1), k)
        for k in keys
    }


def rows(entries, signatures):
    """Members joined to their item."""
    crates = {}
    for (crate, key), (kind, text) in sorted(entries.items()):
        crates.setdefault(crate.replace("_", "-"), {})[key] = (kind, text)
    for crate, found in crates.items():
        members = {}
        for key, (kind, text) in found.items():
            if kind in ("method", "variant", "field"):
                owner, _, name = key.rpartition("::")
                members.setdefault(owner, []).append((name, kind, text))
        for key, name in short_names([k for k, (kind, _) in found.items() if kind not in ("method", "variant", "field")]).items():
            kind, text = found[key]
            if signatures:
                yield crate, name, kind, text
                yield from ((crate, f"{name}::{m}", k, t) for m, k, t in members.get(key, []))
            else:
                yield crate, name, kind, " ".join(m for m, _, _ in members.get(key, []))


def main():
    signatures = "--signatures" in sys.argv
    command, burn, target, *rest = [a for a in sys.argv[1:] if a != "--signatures"]
    if command == "build":
        return build(burn, target)
    print("# Generated by scripts/burn_api.py; do not edit.")
    for name, checkout in [("burn", burn), ("burn-onnx", rest[0])]:
        commit = subprocess.run(["git", "-C", checkout, "log", "-1", "--format=%h"], capture_output=True, text=True, check=True)
        version = re.search(r'^version = "(.+)"', (Path(checkout) / "Cargo.toml").read_text(), re.M)
        print(f"# {name} {version[1] if version else ''} {commit.stdout.strip()}")
    for row in rows(Api(target).run(), signatures):
        print(*row, sep="\t")
    for f in features(burn):
        print("feature", f, "feature", "", sep="\t")
    for op, state in onnx(rest[0]):
        print("onnx", op, "operator", state, sep="\t")


main()
