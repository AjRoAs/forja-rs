"""Runs a timing program alone: one at a time on this machine, with the heavy programs of other cards paused.

Without `--final` a run is only a hint: it waits for its own processor (RTX, Radeon or CPU) and pauses nobody. The times
of the tables, and what `--all` and the rest say below, need `--final`.

Usage: python scripts/bench_quiet.py [--final] [--limit SECONDS] [--all] COMMAND...   (output goes through; default and longest limit 60)
Compilers go on during a run on a GPU; `--all`, or `cpu` among the arguments, pauses them too, and
then the machine is left to them for as long as the run took. Keep each run short: everybody else waits. A helper process resumes the others even if this one is killed.
"""
import fcntl
import os
import signal
import subprocess
import sys
import time

BOARDS = os.path.expanduser("~/.hermes/kanban/boards/")
# Not `forja-bench.lock`: older copies of this script, which paused the agents themselves, fail on that name.
LOCK = os.path.expanduser("~/.cache/forja-bench-turn.lock")
LONGEST = 60.0  # seconds; a dozen cards wait in line
# The interpreter of the agents. One that stands still for 20 s is taken for dead and its card starts again.
AGENTS = os.path.expanduser("~/.hermes/tools/")
# Never paused: agents, shells and what they talk through.
KEEP = ("hermes", "claude", "codex", "node", "bash", "sh", "git", "ssh", "timeout", "systemd-run", "cargo")
COMPILERS = ("rustc", "cc", "ld", "lld", "rust-lld", "clippy-driver", "collect2", "gcc", "clang", "rustdoc", "as", "cc1")


def text(path):
    try:
        with open(path) as f:
            return f.read()
    except OSError:
        return ""


def fields(pid):
    stat = text(f"/proc/{pid}/stat")
    return stat.rsplit(")", 1)[1].split() if stat else None


def descends(pid, root):
    while pid > 1:
        if pid == root:
            return True
        f = fields(pid)
        pid = int(f[1]) if f else 0
    return False


def busy():
    """Processes that hold the NVIDIA GPU or used over 20 % of a core just now."""
    def ticks():
        found = ((int(p), fields(p)) for p in os.listdir("/proc") if p.isdigit())
        return {p: int(f[11]) + int(f[12]) for p, f in found if f}
    before, start = ticks(), time.time()
    time.sleep(0.25)
    after, took = ticks(), (time.time() - start) * os.sysconf("SC_CLK_TCK")
    smi = subprocess.run(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], capture_output=True, text=True)
    return {p for p, t in after.items() if t - before.get(p, t) > 0.2 * took} | {int(p) for p in smi.stdout.split() if p.isdigit()}


def foreign(pid, root, everything):
    """Whether this is a program of some kanban workspace that is neither an agent nor part of this run."""
    command = text(f"/proc/{pid}/cmdline").split("\0")
    try:
        where = os.readlink(f"/proc/{pid}/cwd")
    except OSError:
        return False
    modules = ("hermes", "agent.", "gateway", "tui_gateway")
    agent = (os.path.basename(command[0]) in KEEP or command[0].startswith(AGENTS) or any("hermes-agent" in c for c in command[:4])
             or any(flag == "-m" and name.startswith(modules) for flag, name in zip(command, command[1:])))
    if not everything and os.path.basename(command[0]) in COMPILERS:
        return False
    return BOARDS in where + "/ " + " ".join(command) and not agent and not descends(pid, root)


def watch(root, everything):
    """Pauses until its standard input closes, which happens however the main process ends."""
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    os.set_blocking(0, False)
    paused, ready = set(), False
    try:
        while True:
            for p in busy() - paused:
                if foreign(p, root, everything):
                    try:
                        os.kill(p, signal.SIGSTOP)
                        paused.add(p)
                    except OSError:
                        pass
            if not ready:
                print("ready", flush=True)
                ready = True
            try:
                if os.read(0, 1) == b"":
                    break
            except BlockingIOError:
                pass
    finally:
        for p in paused:
            try:
                os.kill(p, signal.SIGCONT)
            except OSError:
                pass


def line(args):
    """The processor a command measures, from its arguments; the RTX when they do not say."""
    if "cpu" in args:
        return "cpu"
    return "radeon" if any(a in ("gpu:1", "hip:0", "hip") or "vrocm" in a for a in args) else "rtx"


def hint(args, limit):
    with open(f"{LOCK}-{line(args)}", "a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        print("bench_quiet: a hint, other programs are running (--final for the tables)", file=sys.stderr)
        try:
            return subprocess.run(args, timeout=limit).returncode
        except subprocess.TimeoutExpired:
            print(f"bench_quiet: stopped after {limit:.0f} s", file=sys.stderr)
            return 124


def main():
    args, limit, everything, final = sys.argv[1:], LONGEST, False, False
    if args[:1] == ["--watch"]:
        return watch(int(args[1]), args[2] == "all")
    while args and args[0] in ("--limit", "--all", "--final"):
        option = args.pop(0)
        if option == "--all":
            everything = True
        elif option == "--final":
            final = True
        else:
            limit = min(float(args.pop(0)), LONGEST)
    if not final:
        return hint(args, limit)
    everything = everything or "cpu" in args
    with open(LOCK, "a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        # The rest that the last run owes to the others: until when, in seconds since 1970.
        lock.seek(0)
        owed = lock.read().strip()
        rest = float(owed) - time.time() if owed.replace(".", "", 1).isdigit() else 0
        time.sleep(min(max(rest, 0), LONGEST))
        start = time.time()
        helper = subprocess.Popen([sys.executable, os.path.abspath(__file__), "--watch", str(os.getpid()), "all" if everything else "gpu"],
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE, start_new_session=True)
        helper.stdout.readline()
        try:
            return subprocess.run(args, timeout=limit).returncode
        except subprocess.TimeoutExpired:
            print(f"bench_quiet: stopped after {limit:.0f} s", file=sys.stderr)
            return 124
        finally:
            helper.stdin.close()
            helper.wait()
            lock.truncate(0)
            lock.write(f"{2 * time.time() - start if everything else time.time():.1f}")
            lock.flush()


if __name__ == "__main__":
    sys.exit(main())
