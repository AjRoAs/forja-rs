"""Checks the documentation: relative links and their anchors, and that both languages say the same.

    python scripts/check_docs.py

A document and its translation must have the same headings, table rows and list items, and the same
numbers in each heading and row: whoever changes one has to change the other.
"""

import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def pairs():
    """Each document in Spanish with the one in English."""
    for en in sorted((ROOT / "docs/en").glob("*.md")):
        yield ROOT / "docs" / en.name, en
    for es in [ROOT / "README.es.md", *sorted(ROOT.glob("crates/*/README.es.md"))]:
        yield es, es.with_name("README.md")


def prose(path):
    """The lines outside code blocks, with their numbers."""
    fence = False
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if line.lstrip().startswith("```"):
            fence = not fence
        elif not fence:
            yield number, line


def anchors(path):
    """The anchors that GitHub gives to the headings, in order."""
    out, seen = [], {}
    for _, line in prose(path):
        if m := re.match(r"#{1,6} +(.*?)[ #]*$", line):
            text = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", m[1]).lower()
            slug = re.sub(r"[^\w\- ]", "", text).replace(" ", "-")
            n = seen[slug] = seen.get(slug, -1) + 1
            out.append(f"{slug}-{n}" if n else slug)
    return out


def links(line):
    """The targets of the links of a line, without those inside `code`."""
    return re.findall(r"\]\(([^()\s]+)\)", re.sub(r"`[^`]*`", "", line))


def broken(path):
    for number, line in prose(path):
        for target in links(line):
            if re.match(r"[a-z]+:", target):
                continue
            file, _, anchor = target.partition("#")
            to = (path.parent / file).resolve() if file else path
            if not to.exists():
                yield f"{path.relative_to(ROOT)}:{number}: no file {target}"
            elif anchor and to.suffix == ".md" and anchor not in anchors(to):
                yield f"{path.relative_to(ROOT)}:{number}: no section {target}"


def shape(path):
    """Kind and set of numbers of each heading, table row and list item."""
    for number, line in prose(path):
        if m := re.match(r"(#{1,6} |\||\s*(?:[-*]|\d+\.) )", line):
            text = re.sub(r"\]\([^()\s]*\)", "]", line)
            numbers = re.findall(r"\d+", re.sub(r"(?<=\d)[.,](?=\d)", " ", text))
            yield number, m[1], set(numbers)


def different(es, en):
    a, b = list(shape(es)), list(shape(en))
    name = en.relative_to(ROOT)
    if len(a) != len(b):
        yield f"{name}: {len(b)} headings, rows and items, and {len(a)} in {es.relative_to(ROOT)}"
    for (i, *x), (j, *y) in zip(a, b):
        if x != y:
            yield f"{name}:{j}: differs from line {i} of {es.relative_to(ROOT)}"


def main():
    listed = subprocess.run(["git", "ls-files", "-co", "--exclude-standard", "*.md"], cwd=ROOT, capture_output=True, text=True, check=True)
    bad = [b for f in listed.stdout.split() if (ROOT / f).exists() for b in broken(ROOT / f)]
    bad += [d for es, en in pairs() for d in different(es, en)]
    if bad:
        sys.exit("\n".join(bad))
    print(f"{len(listed.stdout.split())} documents, {len(list(pairs()))} of them in both languages")


main()
