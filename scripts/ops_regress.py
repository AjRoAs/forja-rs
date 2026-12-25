"""Fails when an operation got slower than its saved time in docs/operaciones.

Usage:
  python scripts/ops_regress.py SAVED DEVICE [filter]...   measures and compares: ops_regress.py forja-cuda cuda:0 elem act
  python scripts/ops_regress.py SAVED --with FILE [filter]...   compares times already taken
Options: --bin PATH (default target/release/examples/ops), --limit PERCENT (default 10), --save (writes the new times).

Rows that look slower are measured again, up to twice, and their best time counts: one run on a shared machine proves
nothing. A run lasts a minute at most, so filter by family. A row that is missing from the new times, or that failed, counts as worse; one that was never saved does not.
"""
import argparse
import os
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
# Rows that end sooner say how long reading a number takes, not the operation: this much more is no difference.
FLOOR = 0.01


def parse(text):
    rows = (line.rsplit("\t", 1) for line in text.splitlines() if "\t" in line)
    return {name: float(ms) for name, ms in rows}


def best(a, b):
    """The faster of two times per row; NaN, a failure, only where both failed."""
    return a | {n: min((v for v in (t, a.get(n, t)) if v == v), default=t) for n, t in b.items()}


def worse(saved, new, limit):
    """`(name, before, now)` of the rows over the limit. Now is NaN if the row failed or is missing."""
    out = []
    for name, before in saved.items():
        now = new.get(name, float("nan"))
        if before == before and not now <= max(before * (1 + limit / 100), before + FLOOR):
            out.append((name, before, now))
    return out


def measure(args, filters):
    quiet = [sys.executable, str(ROOT / "scripts/bench_quiet.py"), "--final", "--all"]
    env = {k: v for k, v in os.environ.items() if k != "VK_ICD_FILENAMES"} | {"FORJA_FUSION": os.environ.get("FORJA_FUSION", "off")}
    run = subprocess.run([*quiet, args.bin, args.device, *filters], env=env, stdout=subprocess.PIPE, text=True)
    if run.returncode:
        print(f"the benchmark ended with code {run.returncode}", file=sys.stderr)
    return parse(run.stdout)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("saved")
    p.add_argument("device", nargs="?")
    p.add_argument("filters", nargs="*")
    p.add_argument("--with", dest="file")
    p.add_argument("--bin", default=str(ROOT / "target/release/examples/ops"))
    p.add_argument("--limit", type=float, default=10)
    p.add_argument("--save", action="store_true")
    args = p.parse_intermixed_args()
    filters = args.filters
    if args.file and args.device:
        filters = [args.device, *filters]
    if not args.file and not args.device:
        p.error("a device, or --with FILE")

    path = ROOT / "docs/operaciones" / f"{args.saved}.txt"
    everything = parse(path.read_text())
    wanted = {n: v for n, v in everything.items() if not n.startswith("0 ") and (not filters or any(n.startswith(f) for f in filters))}
    if not wanted:
        sys.exit(f"no saved row of {path.name} starts with {filters}")
    new = parse(pathlib.Path(args.file).read_text()) if args.file else measure(args, filters)
    for _ in range(0 if args.file else 2):
        again = [n for n, _, _ in worse(wanted, new, args.limit)]
        if not again:
            break
        new = best(new, measure(args, again))

    bad = worse(wanted, new, args.limit)
    for name, before, now in sorted(bad, key=lambda b: -(b[2] / b[1]) if b[2] == b[2] else float("-inf")):
        print(f"{'failed' if now != now else f'{now / before:.2f}x'}\t{before:.4g} -> {now:.4g} ms\t{name}")
    print(f"{len(bad)} of {len(wanted)} rows are more than {args.limit:g} % slower than {path.name}")
    if args.save:
        good = {n: v for n, v in new.items() if v == v}
        path.write_text("".join(f"{n}\t{v:.4f}\n" for n, v in (everything | good).items()))
    sys.exit(bool(bad))


if __name__ == "__main__":
    main()
