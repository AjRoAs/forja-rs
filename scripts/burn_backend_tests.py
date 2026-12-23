"""Runs Burn's own backend tests on forja: burn_backend_tests.py BURN DEVICE...

BURN is a clean clone of https://github.com/tracel-ai/burn at the version that crates/burn-forja
asks for. The script edits it: the tests take `Device::default()`, which never is a backend from
outside, so the clone gets a variable that says which one is. A second run finds the edits done.

    git clone --branch v0.23.0-pre.4 https://github.com/tracel-ai/burn /tmp/burn
    python3 scripts/burn_backend_tests.py /tmp/burn cpu cuda:0 gpu:0
"""

import os
import re
import subprocess
import sys
from pathlib import Path

CRATE = Path(__file__).resolve().parent.parent / "crates/burn-forja"
TESTS = "crates/burn-backend-tests"

SET_DEFAULT = """    #[cfg(feature = "forja")]
    {
        let id = std::env::var("FORJA_DEVICE").expect("FORJA_DEVICE");
        let device = burn_dispatch::devices::ExternalDevice::new::<burn_forja::Forja>(id.parse().unwrap());
        let _ = burn_dispatch::devices::DEFAULT_EXTERNAL.set(device.unwrap());
    }
"""


def edit(path, *pairs):
    text = path.read_text()
    for old, new in pairs:
        assert text.count(old) == 1, f"{path}: {text.count(old)} times {old!r}"
        text = text.replace(old, new)
    path.write_text(text)


def hook(burn):
    dispatch, tests = burn / "crates/burn-dispatch/src", burn / TESTS
    default = "impl Default for DispatchDevice {"
    chosen = "        // BURN_DEVICE selects one compiled backend or reports a configuration error.\n"
    edit(
        dispatch / "device.rs",
        (
            default,
            "/// What `DispatchDevice::default` returns, once set.\n"
            '#[cfg(feature = "external")]\n'
            "pub static DEFAULT_EXTERNAL: std::sync::OnceLock<ExternalDevice> =\n"
            "    std::sync::OnceLock::new();\n\n" + default,
        ),
        (
            chosen,
            '        #[cfg(feature = "external")]\n'
            "        if let Some(device) = DEFAULT_EXTERNAL.get() {\n"
            "            return Self::External(device.clone());\n"
            "        }\n" + chosen,
        ),
    )
    module = "pub mod devices {\n"
    reexport = '    #[cfg(feature = "external")]\n    pub use crate::device::DEFAULT_EXTERNAL;\n'
    edit(dispatch / "lib.rs", (module, module + reexport))
    configs, traits = "# Test configs\n", "num-traits = { workspace = true }\n"
    edit(
        tests / "Cargo.toml",
        (configs, 'forja = ["burn-tensor/external", "quantization", "dep:burn-forja"]\n' + configs),
        (traits, f'burn-forja = {{ path = "{CRATE}", optional = true }}\n' + traits),
    )
    device = "    let mut device = burn_tensor::Device::default();\n"
    edit(tests / "tests/common/backend.rs", (device, SET_DEFAULT + device))
    narrow = "    if let Some(mut device) = narrow_index_device() {\n"
    edit(tests / "tests/reduction_index_dtype.rs", (narrow, SET_DEFAULT + narrow))
    for name in ["tensor_f16", "autodiff_f16"]:
        backends = "#![cfg(any(\n"
        edit(tests / f"tests/{name}.rs", (backends, backends + '    feature = "forja",\n'))
    with open(burn / "Cargo.toml", "a") as f:
        f.write("\n# So that burn-forja implements the traits of this copy.\n[patch.crates-io]\n")
        for name in ["burn-backend", "burn-ir", "burn-std", "burn-flex"]:
            f.write(f'{name} = {{ path = "crates/{name}" }}\n')


def main():
    burn, devices = Path(sys.argv[1]).resolve(), sys.argv[2:]
    if "DEFAULT_EXTERNAL" not in (burn / "crates/burn-dispatch/src/lib.rs").read_text():
        hook(burn)
    broken = False
    for device in devices:
        command = ["cargo", "test", "--release", "--no-default-features", "--no-fail-fast"]
        command += ["--features", "std,forja", "--", "--test-threads", "8"]
        env = {**os.environ, "FORJA_DEVICE": device}
        run = subprocess.run(command, cwd=burn / TESTS, env=env, capture_output=True, text=True)
        results = re.findall(r"^test result: .*?(\d+) passed; (\d+) failed", run.stdout, re.M)
        passed, failed = (sum(int(r[i]) for r in results) for i in (0, 1))
        print(f"{device}: {passed} passed, {failed} failed", flush=True)
        for name in sorted(set(re.findall(r"^test (\S+) .*FAILED$", run.stdout, re.M))):
            print("   ", name)
        # A binary that does not compile, or that dies, leaves no result of its own.
        ran = run.stderr.count("     Running tests/")
        if not results or len(results) < ran:
            print(run.stderr[-3000:])
            broken = True
    sys.exit(broken)


main()
