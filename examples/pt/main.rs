//! Runs real models from their PyTorch checkpoints: ResNet-18 of torchvision and BERT of
//! Hugging Face (all-MiniLM-L6-v2, bert-tiny...). `scripts/check_pt_models.py` compares the
//! outputs with PyTorch's.
//!
//! cargo run --release --example pt -- resnet18 resnet18.pth image.rgb DEVICE OUT
//! cargo run --release --example pt -- bert pytorch_model.bin ids.txt HEADS DEVICE OUT
//!
//! `image.rgb` is 224x224 pixels of 3 bytes, `ids.txt` token ids separated by spaces, and `OUT`
//! receives the output as little-endian `f32`.

#[cfg(not(target_arch = "wasm32"))]
mod bert;
#[cfg(not(target_arch = "wasm32"))]
#[path = "../classify/model.rs"]
mod resnet;

#[cfg(not(target_arch = "wasm32"))]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use forja::io::{self, PtFile};
    use forja::{Device, no_grad};

    let args: Vec<String> = std::env::args().skip(1).collect();
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    let (output, path) = match args[..] {
        ["resnet18", weights, image, device, out] => {
            let device = Device::open(device)?;
            let pt = PtFile::open(weights)?;
            println!("{:?}: {} tensors", pt.format(), pt.names().count());
            // The model reads safetensors, and torchvision's names are those it expects.
            let file = io::to_bytes(&pt.load(&Device::cpu())?)?;
            let model = resnet::Model::new(&file, &device)?;
            let image = std::fs::read(image)?;
            (no_grad(|| model.run(&image).to_vec()), out)
        }
        ["bert", weights, ids, heads, device, out] => {
            let device = Device::open(device)?;
            let pt = PtFile::open(weights)?;
            println!("{:?}: {} tensors", pt.format(), pt.names().count());
            let ids: Vec<u32> = std::fs::read_to_string(ids)?
                .split_whitespace()
                .map(str::parse)
                .collect::<Result<_, _>>()?;
            let (model, report) = bert::Bert::load(&pt, heads.parse()?, &device)?;
            println!(
                "{} parameters loaded, unused {:?}",
                report.loaded.len(),
                report.unused
            );
            (no_grad(|| model.run(&ids).to_vec()), out)
        }
        _ => return Err("see the top of examples/pt/main.rs".into()),
    };
    let bytes: Vec<u8> = output.iter().flat_map(|v| v.to_le_bytes()).collect();
    std::fs::write(path, bytes)?;
    Ok(())
}

#[cfg(target_arch = "wasm32")]
fn main() {}
