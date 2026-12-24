"""Runs a timing program alone: one at a time on this machine, with the heavy programs of other cards paused.

Usage: python scripts/bench_quiet.py [--limit SECONDS] COMMAND...   (output goes through; default limit 180)
Keep each run short: everybody else waits. A helper process resumes the others even if this one is killed.
"""
import fcntl
import os
import signal
import subprocess
import sys
import time

BOARDS = os.path.expanduser("~/.hermes/kanban/boards/")
LOCK = os.path.expanduser("~/.cache/forja-bench.lock")
# Never paused: agents, shells and what they talk through.
KEEP = ("hermes", "claude", "codex", "node", "bash", "sh", "git", "ssh", "timeout", "systemd-run", "cargo")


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
    """Processes that hold the NVIDIA GPU or used over 40 % of a core just now."""
    def ticks():
        found = ((int(p), fields(p)) for p in os.listdir("/proc") if p.isdigit())
        return {p: int(f[11]) + int(f[12]) for p, f in found if f}
    before, start = ticks(), time.time()
    time.sleep(0.25)
    after, took = ticks(), (time.time() - start) * os.sysconf("SC_CLK_TCK")
    smi = subprocess.run(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], capture_output=True, text=True)
    return {p for p, t in after.items() if t - before.get(p, t) > 0.4 * took} | {int(p) for p in smi.stdout.split() if p.isdigit()}


def foreign(pid, root):
    """Whether this is a program of some kanban workspace that is neither an agent nor part of this run."""
    command = text(f"/proc/{pid}/cmdline").split("\0")
    try:
        where = os.readlink(f"/proc/{pid}/cwd")
    except OSError:
        return False
    agent = os.path.basename(command[0]) in KEEP or any("hermes_cli" in c or "hermes-agent" in c for c in command[:4])
    return BOARDS in where + "/ " + " ".join(command) and not agent and not descends(pid, root)


def watch(root):
    """Pauses until its standard input closes, which happens however the main process ends."""
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    os.set_blocking(0, False)
    paused, ready = set(), False
    try:
        while True:
            for p in busy() - paused:
                if foreign(p, root):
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


def main():
    args, limit = sys.argv[1:], 180.0
    if args[:1] == ["--watch"]:
        return watch(int(args[1]))
    if args[:1] == ["--limit"]:
        limit, args = float(args[1]), args[2:]
    with open(LOCK, "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        helper = subprocess.Popen([sys.executable, os.path.abspath(__file__), "--watch", str(os.getpid())],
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


if __name__ == "__main__":
    sys.exit(main())
