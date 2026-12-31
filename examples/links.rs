//! How fast data moves between devices, in their memory and from a file:
//! `cargo run --release --example links -- cuda:0,gpu:1 --file model.safetensors`.
//! Without devices, those that forja finds.

use forja::links::{Link, Links};
use forja::{Device, Result, Status};

fn main() -> Result<()> {
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    let file = args.iter().position(|a| a == "--file").map(|at| {
        args.remove(at);
        assert!(at < args.len(), "--file needs a path");
        args.remove(at)
    });
    let ids: Vec<String> = match args.first() {
        Some(list) => list.split(',').map(String::from).collect(),
        None => {
            let usable = |d: &forja::DeviceInfo| d.status != Status::DetectedOnly;
            Device::list().into_iter().filter(usable).map(|d| d.id).collect()
        }
    };
    let mut devices = vec![Device::cpu()];
    for id in ids {
        let device = Device::open(&id)?;
        if !devices.contains(&device) {
            devices.push(device);
        }
    }
    println!("{}", Links::measure(&devices)?);
    for (i, d) in devices.iter().enumerate() {
        println!("{i}       {}", Link::memory(d)?);
    }
    if let Some(file) = file {
        println!("{file}: {}", Link::disk(&file)?);
    }
    Ok(())
}
