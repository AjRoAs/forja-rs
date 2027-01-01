//! The tests of forja itself on devices behind a server: PyTorch's results, gradients, layers,
//! optimizers and types, with every operation going over a connection.
//!
//! `FORJA_TEST_DEVICES` says which devices to serve (the CPU by default). The server is this same
//! process; `tests/remote.rs` has one apart.
#![cfg(target_os = "linux")]

use forja::Device;
use forja_remote::Server;

/// Runs before the tests, which take the devices from the environment.
#[used]
#[unsafe(link_section = ".init_array")]
static BEFORE: extern "C" fn() = {
    extern "C" fn before() {
        let ids = std::env::var("FORJA_TEST_DEVICES").unwrap_or("cpu".into());
        let ids: Vec<&str> = ids.split(',').collect();
        let devices = ids
            .iter()
            .map(|id| Device::open(id).expect("a device to serve"));
        let server = Server::new(devices).expect("devices");
        let serving = server.listen("127.0.0.1:0").expect("a free port");
        let port = serving.address().port();
        // Until the program ends.
        std::mem::forget(serving);
        let remote = |i: usize| format!("remote:127.0.0.1:{port}:{i}");
        let remote: Vec<String> = (0..ids.len()).map(remote).collect();
        // SAFETY: no test has begun, and the thread that listens does not look at the environment.
        unsafe { std::env::set_var("FORJA_TEST_DEVICES", remote.join(",")) };
        forja_remote::enable();
    }
    before
};

macro_rules! suite {
    ($($name:ident $file:literal)*) => {$(
        #[path = $file]
        mod $name;
    )*};
}
suite! {
    aggregate "../../../tests/aggregate.rs"
    arg_extreme "../../../tests/arg_extreme.rs"
    behavior "../../../tests/behavior.rs"
    blocks "../../../tests/blocks.rs"
    curves "../../../tests/curves.rs"
    custom_ops "../../../tests/custom_ops.rs"
    decoder "../../../tests/decoder.rs"
    dtypes "../../../tests/dtypes.rs"
    gpu_agreement "../../../tests/gpu_agreement.rs"
    in_place "../../../tests/in_place.rs"
    half "../../../tests/half.rs"
    linalg "../../../tests/linalg.rs"
    losses "../../../tests/losses.rs"
    movement "../../../tests/movement.rs"
    nms "../../../tests/nms.rs"
    narrow_norms "../../../tests/narrow_norms.rs"
    nn_layers "../../../tests/nn_layers.rs"
    optim "../../../tests/optim.rs"
    paired "../../../tests/paired.rs"
    random "../../../tests/random.rs"
    recurrent "../../../tests/recurrent.rs"
    scan_sort "../../../tests/scan_sort.rs"
    signal "../../../tests/signal.rs"
    ssm "../../../tests/ssm.rs"
    tensor_ops "../../../tests/tensor_ops.rs"
    torch_ops "../../../tests/torch_ops.rs"
    torch_parity "../../../tests/torch_parity.rs"
    training "../../../tests/training.rs"
    views "../../../tests/views.rs"
}
