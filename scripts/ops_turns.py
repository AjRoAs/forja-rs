"""Times the rows of a program in turns of `bench_quiet.py --final`, as many as it takes, and keeps the best of each row.

Usage: python scripts/ops_turns.py OUT CHECKS [--rounds N] [--all] [--per N] [--only PREFIX,PREFIX] -- COMMAND...
`COMMAND` takes filters after it and prints `name<TAB>milliseconds`, like `bench_ops_jax.py cuda`. `CHECKS` is what the
same program says of its results (`name<TAB>ok`): a row that is not `ok` there gets no time, and one that is `no existe`
is written as such, one with another result than forja's as `distinto` and one that failed as `falla`. A run that is
cut loses only the row it was at; one that does not fit alone in a turn is `> 60 s`.
Running it again adds rounds: the best time counts. Each round ends with how many rows got over 5 % faster than before;
while they are many, the machine was not quiet and another round is due.
"""
import argparse
import os
import pathlib
import subprocess
import sys

QUIET = os.path.expanduser("~/proyectos/forja-rs/scripts/bench_quiet.py")
LONG = "> 60 s"


def read(path):
    path = pathlib.Path(path)
    rows = (line.split("\t", 1) for line in path.read_text().splitlines() if "\t" in line) if path.exists() else ()
    return {name: value.strip() for name, value in rows}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out")
    p.add_argument("checks")
    p.add_argument("--rounds", type=int, default=2)
    p.add_argument("--per", type=int, default=60, help="rows per turn at most")
    p.add_argument("--all", action="store_true")
    p.add_argument("--only", default="", help="only rows that start so")
    p.add_argument("command", nargs="+")
    a = p.parse_args()
    checks, only = read(a.checks), tuple(a.only.split(","))
    best = {name: ms for name, ms in read(a.out).items() if ms == LONG or ms.replace(".", "", 1).isdigit()}

    def save():
        lines = []
        for name, said in checks.items():
            if said == "ok":
                said = best.get(name)
            elif said not in ("no existe", LONG):
                said = "distinto" if said.startswith(("VALUES", "SIZE")) else "falla"
            lines += [f"{name}\t{said}\n"] if said else []
        pathlib.Path(a.out).write_text("".join(lines))

    for turn in range(a.rounds):
        left = [n for n, said in checks.items() if said == "ok" and n.startswith(only) and best.get(n) != LONG]
        per, faster, again = a.per, 0, 0
        while left:
            now = left[:per]
            order = [sys.executable, QUIET, "--final", *(["--all"] if a.all else []), *a.command, *(n + "$" for n in now)]
            run = subprocess.run(order, stdout=subprocess.PIPE, text=True)
            got = {k: v for k, v in (line.split("\t") for line in run.stdout.splitlines() if line.count("\t") == 1) if k in now}
            for name, ms in got.items():
                old = float(best.get(name, "nan"))
                again += old == old
                faster += float(ms) < old / 1.05
                best[name] = ms if old != old or float(ms) < old else best[name]
            left = [n for n in left if n not in got]
            print(f"round {turn + 1}: {len(got)} of {len(now)} rows, exit {run.returncode}, {len(left)} left", file=sys.stderr, flush=True)
            if len(got) == len(now):
                per = a.per
            elif got:
                per = len(got)
            elif per > 1:  # the first one takes too long, or the program does to start
                per = 1
            else:
                best.setdefault(left.pop(0), LONG)
                per = a.per
            save()
        print(f"round {turn + 1}: {faster} of {again} rows over 5 % faster than before", file=sys.stderr, flush=True)
    save()


if __name__ == "__main__":
    main()
