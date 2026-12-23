//! Classifies an image with ResNet-18 or MobileNetV2, natively or in a browser.
//!
//! cargo run --release --example classify -- weights.safetensors image.rgb [device] [logits file]
//!
//! The weights are those of timm (`timm/resnet18.tv_in1k`, `timm/mobilenetv2_100.ra_in1k`), and the
//! image 224x224 pixels of 3 bytes. `scripts/browser_classify.mjs` builds this example for
//! browsers, runs it in one and compares its devices with this program.

mod model;

#[cfg(not(target_arch = "wasm32"))]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use forja::{Device, no_grad};
    use std::time::Instant;

    let args: Vec<String> = std::env::args().skip(1).collect();
    let [weights, image, rest @ ..] = &args[..] else {
        return Err("usage: classify weights.safetensors image.rgb [device] [logits file]".into());
    };
    let device = Device::open(rest.first().map_or("cpu", String::as_str))?;
    let model = model::Model::new(&std::fs::read(weights)?, &device)?;
    let image = std::fs::read(image)?;
    let mut best = f64::INFINITY;
    let mut logits = Vec::new();
    for _ in 0..20 {
        let start = Instant::now();
        logits = no_grad(|| model.run(&image).to_vec());
        best = best.min(start.elapsed().as_secs_f64());
    }
    println!("{device:?}: {:.1} ms", best * 1e3);
    let mut order: Vec<usize> = (0..logits.len()).collect();
    order.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]));
    for &class in &order[..5] {
        println!("class {class}: {:.4}", logits[class]);
    }
    if let Some(path) = rest.get(1) {
        std::fs::write(path, logits.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())?;
    }
    Ok(())
}

#[cfg(target_arch = "wasm32")]
fn main() {}

/// What the page calls.
#[cfg(target_arch = "wasm32")]
mod web {
    use forja::{Device, no_grad};
    use wasm_bindgen::prelude::*;

    #[wasm_bindgen]
    pub struct Classifier {
        model: super::model::Model,
        device: Device,
    }

    #[wasm_bindgen]
    impl Classifier {
        #[wasm_bindgen(constructor)]
        pub fn new(weights: &[u8], device: &str) -> Result<Classifier, JsError> {
            let device = Device::open(device)?;
            let model = super::model::Model::new(weights, &device)?;
            Ok(Classifier { model, device })
        }
        pub fn device(&self) -> String {
            self.device.name()
        }
        pub fn run(&self, rgb: &[u8]) -> Vec<f32> {
            no_grad(|| self.model.run(rgb).to_vec())
        }
    }
}
