//! forja in a browser: the CNN of examples/mnist and the operator checks, on WebGPU (`gpu:0`) or
//! on the CPU in WebAssembly, or on a device of a server (`ws://HOST:PORT`, see the crate
//! `forja-remote`). `scripts/web.py` builds it, serves it and tests it in browsers.
//!
//! The same code runs natively, where it writes the results a browser has to match:
//!
//! cargo run --release --example web -- reference DEVICE FILE [data dir]
//! cargo run --release --example web -- mnist DEVICE FILE [data dir]
//! cargo run --release --example web -- ops DEVICE

mod checks;
mod mnist;

#[cfg(not(target_arch = "wasm32"))]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use forja::Device;
    use pollster::block_on;

    let args: Vec<String> = std::env::args().skip(1).collect();
    let arg = |i: usize| args.get(i).map(String::as_str);
    let (Some(task), Some(device)) = (arg(0), arg(1)) else {
        return Err("usage: web reference|mnist|ops DEVICE [FILE [data dir]]".into());
    };
    let device = block_on(Device::open_async(device))?;
    if task == "ops" {
        let read = |f: &str| std::fs::read(format!("{}/tests/data/{f}", env!("CARGO_MANIFEST_DIR")));
        let fixtures = [
            read("torch.safetensors")?,
            read("torch_ops.safetensors")?,
            read("torch_tensor.safetensors")?,
            read("torch_loss.safetensors")?,
            read("ggml.safetensors")?,
        ];
        let mut failed = 0;
        let end = |name: &str, result: Result<(), String>| {
            if let Err(e) = result {
                failed += 1;
                println!("{name}: {e}");
            }
        };
        block_on(checks::run(&device, &fixtures, 0, |_| (), end))?;
        println!("{failed} failed on {device:?}");
        return Ok(());
    }
    let file = arg(2).ok_or("which reference file?")?;
    let dir = arg(3).unwrap_or("data/mnist");
    let read = |f: &str| std::fs::read(format!("{dir}/{f}-ubyte")).map_err(|e| format!("{dir}/{f}-ubyte: {e}"));
    let data = mnist::Data::new(
        [&read("train-images-idx3")?, &read("train-labels-idx1")?],
        [&read("t10k-images-idx3")?, &read("t10k-labels-idx1")?],
    )?;
    let say = |line: &str| println!("{line}");
    if task == "reference" {
        std::fs::write(file, block_on(mnist::reference(&device, &data, say))?)?;
    } else {
        println!("{}", block_on(mnist::compare(&device, &data, &std::fs::read(file)?, say))?);
    }
    Ok(())
}

#[cfg(target_arch = "wasm32")]
fn main() {
    // A panic ends the module without settling its promises, so the page has to be told.
    std::panic::set_hook(Box::new(|info| web::post("panic", &info.to_string())));
}

#[cfg(target_arch = "wasm32")]
mod web {
    use super::{checks, mnist};
    use forja::Device;
    use wasm_bindgen::prelude::*;

    #[wasm_bindgen]
    extern "C" {
        /// Defined by worker.js: sends a message to the page.
        #[wasm_bindgen(js_name = forjaPost)]
        pub fn post(kind: &str, text: &str);
    }

    fn js_error(e: impl std::fmt::Display) -> JsValue {
        JsError::new(&e.to_string()).into()
    }

    async fn open(id: &str) -> Result<Device, JsValue> {
        let device = if id.starts_with("ws") {
            let host = forja_remote::Host::connect(id, &forja_remote::Options::new()).await;
            host.map_err(js_error)?.devices()[0].clone()
        } else {
            Device::open_async(id).await.map_err(js_error)?
        };
        post("device", &device.name());
        Ok(device)
    }

    /// Trains and infers, and returns the comparison with the native run as JSON.
    #[wasm_bindgen(js_name = mnist)]
    pub async fn run_mnist(
        device: String,
        train_images: Vec<u8>,
        train_labels: Vec<u8>,
        test_images: Vec<u8>,
        test_labels: Vec<u8>,
        reference: Vec<u8>,
    ) -> Result<String, JsValue> {
        let device = open(&device).await?;
        let data = mnist::Data::new([&train_images, &train_labels], [&test_images, &test_labels]).map_err(js_error)?;
        let say = |line: &str| post("log", line);
        mnist::compare(&device, &data, &reference, say).await.map_err(js_error)
    }

    /// Runs the operator checks from number `first` on, posting `start` and then `pass` or `fail`.
    #[wasm_bindgen]
    pub async fn ops(
        device: String,
        parity: Vec<u8>,
        operations: Vec<u8>,
        tensor: Vec<u8>,
        loss: Vec<u8>,
        ggml: Vec<u8>,
        first: usize,
    ) -> Result<(), JsValue> {
        let device = open(&device).await?;
        let start = |name: &str| post("start", name);
        let end = |name: &str, result: Result<(), String>| match result {
            Ok(()) => post("pass", name),
            Err(e) => post("fail", &format!("{name}: {e}")),
        };
        checks::run(&device, &[parity, operations, tensor, loss, ggml], first, start, end).await.map_err(js_error)
    }
}
