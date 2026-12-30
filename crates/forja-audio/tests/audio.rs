//! Against librosa, torchaudio and the extractors of transformers, on the CPU and on every GPU. Fixtures come from
//! scripts/gen_audio_fixtures.py.

use forja::{DType, Device, Rng, Status, Tensor, Tolerance, io};
use forja_audio::*;
use std::collections::BTreeMap;

fn devices() -> Vec<Device> {
    // FORJA_TEST_DEVICES=cuda:0,gpu:0 limits a run to some devices, which must then exist.
    let ids: Vec<String> = match std::env::var("FORJA_TEST_DEVICES") {
        Ok(only) => only.split(',').map(String::from).collect(),
        Err(_) => {
            let usable = Device::list().into_iter().filter(|d| d.status != Status::DetectedOnly);
            usable.map(|d| d.id).collect()
        }
    };
    ids.iter().map(|id| Device::open(id).unwrap()).collect()
}

fn fixtures() -> BTreeMap<String, Tensor> {
    io::from_bytes(include_bytes!("data/audio.safetensors"), &Device::cpu()).unwrap().into_iter().collect()
}

#[track_caller]
fn close(what: &str, got: &Tensor, want: &Tensor, tolerance: f64) {
    let got = got.to_device(&Device::cpu()).to_dtype(DType::F64);
    if let Err(e) = got.check_close(&want.to_dtype(DType::F64), Tolerance::absolute(tolerance)) {
        panic!("{what}: {e}");
    }
}

#[test]
fn banks() {
    let fx = fixtures();
    // librosa keeps the filters in 64 bits but not their heights exactly: a few roundings.
    close("slaney", &MelBank::new(16000.0, 400, 80).weights(), &fx["bank.slaney"], 1e-12);
    close("slaney128", &MelBank::new(16000.0, 512, 128).weights(), &fx["bank.slaney128"], 1e-12);
    let limits = MelBank { low: 80.0, high: 7600.0, scale: MelScale::Htk, area: false, ..MelBank::new(22050.0, 1024, 40) };
    close("limits", &limits.weights(), &fx["bank.limits"], 1e-10);
    for scale in [MelScale::Slaney, MelScale::Htk] {
        for hz in [0.0, 440.0, 1000.0, 7999.0] {
            assert!((scale.hz(scale.mels(hz)) - hz).abs() < 1e-9);
        }
    }
}

/// `a - (1 - a) cos(..)`: those of forja are in 32 bits, and hide how exact the rest is.
fn window(a: f64, periodic: bool) -> Tensor {
    let span = if periodic { 400.0 } else { 399.0 };
    let at = |i: usize| a - (1.0 - a) * (std::f64::consts::TAU * i as f64 / span).cos();
    Tensor::from_f64((0..400).map(at).collect(), &[400], &Device::cpu())
}

/// Every kind, with the name of its fixture.
fn kinds() -> Vec<(&'static str, LogMel)> {
    let whisper = LogMel::whisper(80);
    let decibels = LogMel {
        window: window(0.54, true),
        ends: Ends::Zeros,
        log: Log::Decibels,
        last: Last::Kept,
        normalize: Normalize::Mean(30.0),
        ..whisper.clone()
    };
    let inside = LogMel {
        window: window(0.5, false),
        ends: Ends::Inside,
        pre_emphasis: 0.0,
        floor: Floor::AtLeast(1e-5),
        normalize: Normalize::No,
        ..LogMel::nemo(128)
    };
    let fixed = LogMel {
        window: window(0.5, true),
        last: Last::Kept,
        normalize: Normalize::Whisper(Some(1.5)),
        ..whisper.clone()
    };
    vec![
        ("whisper80", whisper),
        ("whisper128", LogMel::whisper(128)),
        ("nemo", LogMel::nemo(80)),
        ("decibels", decibels),
        ("inside", inside),
        ("fixed", fixed),
    ]
}

fn fbanks() -> Vec<(&'static str, Fbank)> {
    let povey = Fbank { gain: 32768.0, window: window(0.5, false).powf(0.85), ..Fbank::new(16000.0, 80) };
    let hamming = Fbank { window: window(0.54, false), ..povey.clone() };
    let bank = MelBank { low: 0.0, high: 7600.0, ..MelBank::kaldi(16000.0, 512, 23) };
    let low = Fbank { bank: bank.weights(), pre_emphasis: 0.0, ..povey.clone() };
    vec![("povey", povey), ("hamming", hamming), ("low", low)]
}

#[test]
fn features() {
    let fx = fixtures();
    let mut inputs: Vec<(Device, DType)> = devices().into_iter().map(|d| (d, DType::F32)).collect();
    inputs.push((Device::cpu(), DType::F64));
    for (dev, ty) in inputs {
        // In 32 bits, a transform is off by a few times 2^-24 of the loudest frequency of its frame. The weakest filters
        // here have a thousandth of that amplitude, so their power is off by 2 * 2^-24 * 1000 = 1.2e-4 for each of those
        // times, and its natural logarithm by the same. In 64 bits only the fixture is rounded, 2^-24 of values below
        // 32, unless it was computed in 32.
        let wide = ty == DType::F64;
        for n in [4800, 5003] {
            let x = fx[&format!("{n}.x")].to_device(&dev).to_dtype(ty);
            for (name, kind) in kinds() {
                let narrow = name.starts_with("whisper") || name == "nemo";
                let tolerance = if wide && !narrow { 2e-6 } else { 5e-4 };
                close(&format!("{name} of {n} on {dev:?}"), &kind.run(&x), &fx[&format!("{n}.{name}")], tolerance);
            }
            for (name, kind) in fbanks() {
                let tolerance = if wide { 2e-6 } else { 5e-4 };
                close(&format!("{name} of {n} on {dev:?}"), &kind.run(&x), &fx[&format!("{n}.kaldi.{name}")], tolerance);
            }
            let stacked = stack_frames(&fx[&format!("{n}.stack.x")].to_device(&dev), 7, 6);
            close("stack", &stacked, &fx[&format!("{n}.stack.y")], 0.0);
        }
    }
}

/// The derivative along a direction, against the difference of two values.
#[test]
fn gradients() {
    let mut rng = Rng::new(1);
    let mut noise = || Tensor::randn(&[1, 900], &mut rng, &Device::cpu()).to_dtype(DType::F64);
    let (x, step) = (noise(), noise());
    let run = |x: &Tensor| &LogMel::nemo(20).run(x).square().sum() + &Fbank::new(16000.0, 23).run(x).sum();
    let tracked = x.clone().requires_grad();
    let grads = run(&tracked).backward();
    let slope = |t: Tensor| t.to_dtype(DType::F64).to_vec_f64()[0];
    let got = slope((grads.get(&tracked).unwrap() * &step).sum());
    let h = 1e-5;
    let want = slope(&run(&(&x + &step.mul_f64(h))) - &run(&(&x - &step.mul_f64(h)))) / (2.0 * h);
    assert!((got - want).abs() < 1e-5 * want.abs().max(1.0), "{got}, expected {want}");
}

#[test]
#[should_panic(expected = "too few")]
fn too_short() {
    Fbank::new(16000.0, 80).run(&Tensor::zeros(&[1, 399], &Device::cpu()));
}
