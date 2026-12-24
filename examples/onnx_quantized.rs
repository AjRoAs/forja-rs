//! Quantizes an ONNX image classifier to 8 bits with [`Graph::quantize`] and compares its accuracy
//! and its speed with those of the original.
//!
//! ```text
//! python scripts/bench_quantized.py photos IMAGENETTE PHOTOS.safetensors
//! cargo run --release --example onnx_quantized -- MODEL.onnx PHOTOS.safetensors [--device ID]
//!     [--outliers SHARE] [--ready]
//! ```
//!
//! PHOTOS has `x`, `labels` and `samples`, those to calibrate with. `--outliers` leaves out a share
//! of the values of each sample. `--ready` is for a model that is in 8 bits already.
//! `RAYON_NUM_THREADS=1` gives the times to compare with `scripts/bench_quantized.py run`.

use forja::graph::{Graph, Session};
use forja::{Calibration, Device, Tensor, io};
use std::time::Instant;

fn main() -> forja::Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let flag = |name: &str| {
        args.iter()
            .position(|a| a == name)
            .map(|i| args[i + 1].clone())
    };
    let [model, photos] = &args[..2] else {
        unreachable!()
    };
    let device = Device::open(&flag("--device").unwrap_or("cpu".into()))?;
    let data = io::load(photos, &Device::cpu())?;
    let labels = data["labels"].to_vec_i32();
    let images = |name: &str| -> Vec<Tensor> {
        let all = &data[name];
        (0..all.shape()[0]).map(|i| all.narrow(0, i, 1)).collect()
    };
    let x = images("x");

    let mut g = Graph::load_onnx(model)?.specialize(&[x[0].shape()])?;
    g.optimize();
    let measure = |what: &str, g: &Graph| -> forja::Result<Vec<usize>> {
        let s = Session::new(g, &device)?;
        let mut picks = Vec::new();
        for x in &x {
            let y = s.run(std::slice::from_ref(x))?[0].to_vec();
            // The first of the largest, as NumPy does: in 8 bits there are ties.
            let most = y.iter().copied().fold(f32::MIN, f32::max);
            picks.push(y.iter().position(|&v| v == most).unwrap());
        }
        let mut times = Vec::new();
        for _ in 0..60 {
            let t = Instant::now();
            s.run(&x[..1])?[0].to_vec();
            times.push(t.elapsed().as_secs_f64() * 1e3);
        }
        times.sort_by(f64::total_cmp);
        let right = picks
            .iter()
            .zip(&labels)
            .filter(|(p, l)| **p == **l as usize)
            .count();
        println!(
            "{what} on {}: {:.1} % right, {:.2} ms least, {:.2} median",
            device.name(),
            100.0 * right as f64 / x.len() as f64,
            times[0],
            times[times.len() / 2]
        );
        Ok(picks)
    };
    if args.iter().any(|a| a == "--ready") {
        measure("as it is", &g)?;
        return Ok(());
    }
    let float = measure("F32", &g)?;
    let how = match flag("--outliers") {
        Some(share) => Calibration::Outliers(share.parse().expect("a share such as 1e-4")),
        None => Calibration::MinMax,
    };
    let t = Instant::now();
    let samples: Vec<Vec<Tensor>> = images("samples").into_iter().map(|x| vec![x]).collect();
    g.calibrate_by(&samples, how)?;
    let q = g.quantize(|_| false)?;
    println!(
        "calibrated with {} samples and quantized in {:.1} s",
        samples.len(),
        t.elapsed().as_secs_f64()
    );
    let picks = measure("8 bits", &q)?;
    let same = float.iter().zip(&picks).filter(|(a, b)| a == b).count();
    println!("same class: {:.1} %", 100.0 * same as f64 / x.len() as f64);
    Ok(())
}
