"""Runs forja without `std` on the Cortex-M4F board that QEMU emulates, and compares it with this machine.

    python scripts/embedded.py [--qemu PATH]

Needs `rustup target add thumbv7em-none-eabihf` and `qemu-system-arm`. It checks that

- the library compiles for the other microcontrollers whose target is installed,
- the network of examples/embedded gives PyTorch's classes on the board, and bit for bit the outputs
  of this machine without `std`,
- the PyTorch cases of tests/cases, with their gradients, pass on the board.
"""

import argparse
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BOARD = "thumbv7em-none-eabihf"
OTHERS = ["thumbv7m-none-eabi", "thumbv8m.main-none-eabihf", "riscv32imac-unknown-none-elf"]


def run(command, cwd=ROOT, env=None):
    print("$", " ".join(command), flush=True)
    r = subprocess.run(command, cwd=cwd, env=env, capture_output=True, text=True, timeout=1800)
    if r.returncode != 0:
        sys.exit(f"{r.stdout[-3000:]}\n{r.stderr[-3000:]}\nexit code {r.returncode}")
    return r.stdout


def outcome(text):
    found = re.search(r"Outcome \{.*?\}", text)
    if not found:
        sys.exit(f"no outcome in:\n{text}")
    return found[0]


args = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
args.add_argument("--qemu", default=shutil.which("qemu-system-arm"))
qemu = args.parse_args().qemu
if not qemu:
    sys.exit("qemu-system-arm is not in PATH: give it with --qemu")

installed = run(["rustup", "target", "list", "--installed"]).split()
if BOARD not in installed:
    sys.exit(f"rustup target add {BOARD}")
for target in OTHERS:
    if target in installed:
        run(["cargo", "check", "--no-default-features", "--lib", "--target", target])
    else:
        print(f"{target} is not installed: not checked")

env = {**os.environ, "PATH": f"{Path(qemu).resolve().parent}{os.pathsep}{os.environ['PATH']}"}
example = ROOT / "examples/embedded"
board = run(["cargo", "run", "--release", "--bin", "forja-embedded"], example, env)
print(board.strip())
print(run(["cargo", "run", "--release", "--bin", "cases"], example, env).strip())

test = ["cargo", "test", "--profile", "quick", "--no-default-features", "--test", "embedded"]
here = outcome(run([*test, "--", "--nocapture"]))
print("this machine, without std:", here)
if here != outcome(board):
    sys.exit("the board and this machine differ")
print("this machine, with std:   ", outcome(run([*test, "--features", "std", "--", "--nocapture"])))
print("the board gives the bits of this machine without std")
