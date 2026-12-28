"""Builds examples/web, serves it, and tests it in real browsers. Only the standard library.

    python scripts/web.py serve
    python scripts/web.py test --chrome PATH --firefox PATH [--run ops@gpu:0,mnist@gpu:0]

`ops@remote:cuda:0` runs on that device of this machine, through a server of forja-remote.

Needs `rustup target add wasm32-unknown-unknown`, the `wasm-bindgen` program in the version of
Cargo.lock (in PATH or WASM_BINDGEN) and the MNIST files in data/mnist (or --data). Without
--reference, the native run that browsers are compared with is made first, on the CPU.
"""

import argparse
import functools
import http.server
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TARGET = Path(os.environ.get("CARGO_TARGET_DIR", ROOT / "target"))
SITE = TARGET / "web"
# What browsers say when the device is gone, whoever used it.
LOST = r"Not enough memory left|Out of Memory|readback failed|[Dd]evice (is )?lost"
ALL = "ops@gpu:0,ops@cpu,mnist@gpu:0,mnist@cpu"


def build():
    lock = (ROOT / "Cargo.lock").read_text()
    want = re.search(r'name = "wasm-bindgen"\nversion = "(.*)"', lock)[1]
    tool = os.environ.get("WASM_BINDGEN") or shutil.which("wasm-bindgen")
    if not tool:
        sys.exit(f"install it with: cargo install wasm-bindgen-cli --version {want}")
    have = subprocess.check_output([tool, "--version"], text=True).split()[1]
    if have != want:
        sys.exit(f"wasm-bindgen is {have}, and Cargo.lock has {want}")
    # Every browser with WebGPU has simd128. gemm uses it anyway; this is for the other loops.
    env = dict(os.environ, RUSTFLAGS="-C target-feature=+simd128")
    wasm = "wasm32-unknown-unknown"
    features = ["--no-default-features", "--features", "gpu"]
    cargo = ["cargo", "build", "--release", "--example", "web", "--target", wasm, *features]
    subprocess.run(cargo, cwd=ROOT, env=env, check=True)
    SITE.mkdir(parents=True, exist_ok=True)
    module = TARGET / wasm / "release/examples/web.wasm"
    subprocess.run([tool, "--target", "web", "--no-typescript", "--out-dir", SITE, module], check=True)
    for name in ["index.html", "worker.js"]:
        shutil.copy(ROOT / "examples/web" / name, SITE)
    size = (SITE / "web_bg.wasm").stat().st_size
    print(f"web_bg.wasm: {size / 1e6:.1f} MB", flush=True)


def reference(data):
    file = SITE / "reference.safetensors"
    if not file.exists():
        command = ["cargo", "run", "--release", "--example", "web", "--", "reference", "cpu", file, data]
        subprocess.run(command, cwd=ROOT, check=True)
    return file


class Handler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *args, files, **kwargs):
        self.files = files
        super().__init__(*args, directory=SITE, **kwargs)

    def translate_path(self, path):
        for prefix, target in self.files.items():
            if path.startswith(prefix):
                name = Path(path).name if prefix.endswith("/") else ""
                return str(Path(target) / name)
        return super().translate_path(path)

    def end_headers(self):
        self.send_header("Cache-Control", "no-cache")
        super().end_headers()

    def do_POST(self):
        self.server.report = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.send_response(204)
        self.end_headers()
        self.server.done.set()

    def log_message(self, *args):
        pass


def serve(args, port):
    files = {
        "/data/": args.data.resolve(),
        "/fixtures/": ROOT / "tests/data",
        "/reference.safetensors": (args.reference or reference(args.data.resolve())).resolve(),
    }
    server = http.server.ThreadingHTTPServer(("127.0.0.1", port), functools.partial(Handler, files=files))
    server.done = threading.Event()
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"http://127.0.0.1:{server.server_port}/"


def lend(run, origin):
    """Starts a server for each `remote:DEVICE` in `run`, and puts its address there."""
    servers = []
    devices = dict.fromkeys(re.findall(r"@remote:([^,]+)", run))
    if devices:
        cargo = ["cargo", "build", "--release", "-p", "forja-remote", "--bin", "forja-serve"]
        subprocess.run(cargo, cwd=ROOT, check=True)
    for device in devices:
        options = ["--listen", "127.0.0.1:0", "--devices", device, "--origin", origin]
        env = {k: v for k, v in os.environ.items() if k != "FORJA_REMOTE_TOKEN"}
        server = subprocess.Popen([TARGET / "release/forja-serve", *options], cwd=ROOT, env=env, stdout=subprocess.PIPE, text=True)
        servers.append(server)
        address = server.stdout.readline().strip().rpartition(" ")[2]
        if not address:
            sys.exit(f"forja-serve did not start for {device}")
        threading.Thread(target=server.stdout.read, daemon=True).start()
        run = re.sub(rf"@remote:{re.escape(device)}(?=,|$)", f"@ws://{address}", run)
    return servers, run


def command(browser, path, profile):
    if browser == "firefox":
        # On Linux, Firefox 162 has WebGPU off, and also blocks it unless told not to.
        prefs = ["dom.webgpu.enabled", "gfx.webgpu.ignore-blocklist"]
        Path(profile, "user.js").write_text("".join(f'user_pref("{p}", true);\n' for p in prefs))
        return [path, "--headless", "--no-remote", "--profile", profile]
    # On Linux, Chrome offers WebGPU only on some GPUs unless told so. The sandbox needs user
    # namespaces, which some distributions restrict.
    flags = ["--enable-unsafe-webgpu", "--enable-features=Vulkan", "--use-angle=vulkan", "--no-sandbox"]
    return [path, "--headless=new", "--no-first-run", f"--user-data-dir={profile}", *flags]


def test(args):
    server, url = serve(args, 0)
    lent, run = lend(args.run, url.rstrip("/"))
    ok = True
    for browser in ["chrome", "firefox"]:
        path = getattr(args, browser)
        if not path:
            continue
        server.done.clear()
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as profile:
            with open(Path(profile, "log"), "w+") as log:
                page = f"{url}?run={run}"
                process = subprocess.Popen([*command(browser, path, profile), page], stdout=log, stderr=log)
                finished = server.done.wait(args.timeout)
                process.terminate()
                process.wait()
                if not finished:
                    log.seek(0)
                    print(f"{browser}: no answer in {args.timeout} s\n{log.read()[-3000:]}")
                    ok = False
                    continue
        print(f"\n{server.report['agent']}")
        for r in server.report["reports"]:
            result = r["result"]
            good = result is not None and not r["failed"] and result.get("ok", True)
            ok &= good
            print(f"{'ok  ' if good else 'FAIL'} {r['task']} on {r['name'] or r['device']}")
            if r["task"] == "ops":
                blocking = r["blocking"]
                print(f"     {len(r['passed'])} passed; {len(blocking)} need the CPU there: {' '.join(blocking)}")
            else:
                print(f"     {json.dumps(result)}")
            for f in r["failed"]:
                print(f"     {f}")
            if any(re.search(LOST, str(f)) for f in [*r["failed"], result]):
                print("     The browser had no memory or lost the device, so this says little of forja: run it again.")
                print("     Firefox 162 on an NVIDIA card fails by itself after 25 devices, see docs/BACKENDS.md.")
    for s in lent:
        s.terminate()
    sys.exit(not ok)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("action", choices=["build", "serve", "test"])
    parser.add_argument("--data", type=Path, default=ROOT / "data/mnist")
    parser.add_argument("--reference", type=Path, help="file from `web -- reference`")
    parser.add_argument("--chrome")
    parser.add_argument("--firefox")
    parser.add_argument("--run", default=ALL, help=f"task@device,... (default {ALL})")
    parser.add_argument("--timeout", type=float, default=900, help="seconds per browser")
    args = parser.parse_args()
    build()
    if args.action == "serve":
        _, url = serve(args, 8000)
        print(url, flush=True)
        threading.Event().wait()
    elif args.action == "test":
        test(args)


main()
