//! One model on several devices: where its blocks go, that it computes the same there, and networks
//! that work at the same time.
#![cfg(not(target_arch = "wasm32"))]

use forja::io::{self, Weight, Weights};
use forja::parallel::stage;
use forja::placement::{Block, Blocks, Devices, Placement};
use forja::{DType, Device, Result, Rng, Setup, Status, Tensor, autocast, no_grad};
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Barrier;
use std::sync::atomic::{AtomicUsize, Ordering};

const WIDTH: usize = 256;
const BLOCKS: usize = 5;

/// The ids of the devices under test other than the CPU.
fn others() -> Vec<String> {
    // FORJA_TEST_DEVICES=cuda:0,xdna limits a run to some devices, which must then exist.
    let ids: Vec<String> = match std::env::var("FORJA_TEST_DEVICES") {
        Ok(only) => only.split(',').map(String::from).collect(),
        Err(_) => {
            let usable = Device::list()
                .into_iter()
                .filter(|d| d.status != Status::DetectedOnly);
            usable.map(|d| d.id).collect()
        }
    };
    ids.into_iter().filter(|id| id != "cpu").collect()
}

/// A file of weights that disappears at the end.
struct File(PathBuf);

impl Drop for File {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

/// A table that is also the output matrix, and blocks `x + tanh(w x)`.
fn file(name: &str) -> File {
    let (mut rng, cpu) = (Rng::new(3), Device::cpu());
    let mut tensors = BTreeMap::new();
    let mut add = |name: String, shape: &[usize]| {
        tensors.insert(name, Tensor::randn(shape, &mut rng, &cpu) * 0.05);
    };
    add("table.weight".into(), &[32, WIDTH]);
    add("head.scale".into(), &[WIDTH]);
    (0..BLOCKS).for_each(|i| add(format!("h.{i}.weight"), &[WIDTH, WIDTH]));
    let path = std::env::temp_dir().join(format!(
        "forja-placement-{name}-{}.safetensors",
        std::process::id()
    ));
    io::save(&path, &tensors).unwrap();
    File(path)
}

fn blocks() -> Blocks {
    Blocks::new("h.")
        .output(["head."])
        .tied("table.weight")
        .work(1 << 20)
}

fn block(w: &Weight, x: &Tensor) -> Tensor {
    x + &w.product(x).tanh()
}

fn setup(device: &str) -> Result<Setup> {
    Setup::from_args(&mut vec!["--device".into(), device.into()])
}

fn place(setup: &Setup, file: &File, blocks: &Blocks) -> Result<(Weights, Placement)> {
    setup.place(setup.open(&file.0)?, blocks, &[1, WIDTH], |w| {
        let first = w.weight("h.0.weight")?;
        Ok(Box::new(move |x: &Tensor| block(&first, x)) as Block)
    })
}

/// The model on the devices that the placement gives.
fn run(weights: &Weights, placement: &Placement) -> Vec<f32> {
    no_grad(|| {
        let table = weights.tensor("table.weight").unwrap();
        assert_eq!(table.device(), placement.input());
        let mut x = table.select(&[3, 1, 30]);
        for i in 0..placement.len() {
            let name = format!("h.{i}.weight");
            assert_eq!(weights.device_of(&name), placement.block(i));
            let w = weights.weight(&name).unwrap();
            assert_eq!(w.tensor().device(), placement.block(i));
            x = block(&w, &x.to_device(placement.block(i)));
        }
        let scale = weights.tensor("head.scale").unwrap();
        assert_eq!(scale.device(), placement.output());
        let head = weights
            .weight_on("table.weight", placement.output())
            .unwrap();
        head.product(&(x.to_device(placement.output()) * scale))
            .to_vec()
    })
}

fn close(a: &[f32], b: &[f32], what: &str) {
    assert_eq!(a.len(), b.len(), "{what}");
    let worst = a.iter().zip(b).map(|(x, y)| (x - y).abs());
    assert!(
        worst.clone().all(|d| d < 1e-5),
        "{what}: {:?}",
        worst.fold(0.0, f32::max)
    );
}

fn alone(file: &File) -> Vec<f32> {
    let (weights, placement) = place(&setup("cpu").unwrap(), file, &blocks()).unwrap();
    assert!(placement.is_single());
    assert_eq!((placement.len(), placement.runs().len()), (BLOCKS, 1));
    run(&weights, &placement)
}

#[test]
fn a_cut_model_computes_the_same() {
    let file = file("cut");
    let right = alone(&file);
    for id in others() {
        let (device, cpu) = (Device::open(&id).unwrap(), Device::cpu());
        let (weights, p) =
            place(&setup(&format!("2@{id}+cpu")).unwrap(), &file, &blocks()).unwrap();
        assert_eq!((p.input(), p.output()), (&cpu, &device));
        assert_eq!(p.runs(), [(cpu.clone(), 0..3), (device.clone(), 3..5)]);
        close(&run(&weights, &p), &right, &format!("2@{id}+cpu"));
        // The other way round.
        let (weights, p) =
            place(&setup(&format!("1@cpu+{id}")).unwrap(), &file, &blocks()).unwrap();
        assert_eq!(p.runs(), [(device.clone(), 0..4), (cpu.clone(), 4..5)]);
        close(&run(&weights, &p), &right, &format!("1@cpu+{id}"));
    }
    if let [a, b, ..] = &others()[..] {
        let text = format!("1@{a}+2@{b}+cpu");
        let (weights, p) = place(&setup(&text).unwrap(), &file, &blocks()).unwrap();
        assert_eq!(
            p.runs().iter().map(|(_, r)| r.clone()).collect::<Vec<_>>(),
            [0..2, 2..4, 4..5]
        );
        close(&run(&weights, &p), &right, &text);
    }
}

#[test]
fn what_does_not_fit_goes_to_the_next() {
    let file = file("fill");
    let right = alone(&file);
    for id in others() {
        let device = Device::open(&id).unwrap();
        // Nothing has room for this much work, but the CPU reads the weights from their file.
        let huge = blocks().work(1 << 60);
        let error = place(&setup(&format!("cpu+{id}")).unwrap(), &file, &huge)
            .map(|_| ())
            .unwrap_err();
        assert!(error.to_string().contains("free"), "{id}: {error}");
        if device.free_memory().is_some() {
            let (_, p) = place(&setup(&format!("{id}+cpu")).unwrap(), &file, &huge).unwrap();
            assert!(p.is_single() && *p.output() == Device::cpu(), "{id}: {p}");
        }
        if device.free_memory().is_none() {
            continue;
        }
        let (_, p) = place(&setup(&format!("{id}+cpu")).unwrap(), &file, &blocks()).unwrap();
        assert!(p.is_single() && *p.output() == device, "{id}: {p}");
        // Room for the output, its table and some blocks of 256 KiB.
        let used = device.memory_usage().unwrap_or_default().used;
        if !device.limit_memory(Some(used + (1 << 20) + (900 << 10))) {
            continue;
        }
        let placed = place(&setup(&format!("{id}+cpu")).unwrap(), &file, &blocks());
        device.limit_memory(None);
        let (weights, p) = placed.unwrap();
        assert_eq!(
            (p.input(), p.output()),
            (&Device::cpu(), &device),
            "{id}: {p}"
        );
        assert!(
            p.block(0) != &device && p.block(BLOCKS - 1) == &device,
            "{id}: {p}"
        );
        close(&run(&weights, &p), &right, &format!("{id}: {p}"));
    }
}

#[test]
fn some_weights_stay_apart_on_the_cpu() {
    let file = file("apart");
    let cpu = Device::cpu();
    let wide = |name: &str| name == "weight";
    for id in others() {
        let device = Device::open(&id).unwrap();
        let on_cpu = |w: &Weights| (0..BLOCKS).filter(|i| w.device_of(&format!("h.{i}.weight")) == &cpu).collect::<Vec<_>>();
        // As many as told, also with a single device.
        for text in [id.clone(), format!("{id}+cpu")] {
            if text != id && device.free_memory().is_none() {
                continue;
            }
            let (weights, p) = place(&setup(&text).unwrap(), &file, &blocks().apart(wide, Some(2))).unwrap();
            assert_eq!((p.apart(), on_cpu(&weights)), (2, vec![0, 1]), "{text}: {p}");
            assert!((0..BLOCKS).all(|i| p.block(i) == &device), "{text}: {p}");
            assert!(p.to_string().contains("part of blocks 0-1"), "{p}");
        }
        // As few as needed: none here, and some with room for the rest and three of 256 KiB.
        if device.free_memory().is_none() {
            continue;
        }
        let model = blocks().apart(wide, None);
        let (_, p) = place(&setup(&format!("{id}+cpu")).unwrap(), &file, &model).unwrap();
        assert!(p.is_single() && p.apart() == 0, "{id}: {p}");
        let used = device.memory_usage().unwrap_or_default().used;
        if !device.limit_memory(Some(used + (1 << 20) + (900 << 10))) {
            continue;
        }
        let placed = place(&setup(&format!("{id}+cpu")).unwrap(), &file, &model);
        device.limit_memory(None);
        let (weights, p) = placed.unwrap();
        assert!(p.is_single() && *p.output() == device, "{id}: {p}");
        assert!((1..BLOCKS).contains(&p.apart()) && on_cpu(&weights) == (0..p.apart()).collect::<Vec<_>>(), "{id}: {p}");
    }
}

#[test]
fn auto_measures_and_computes_the_same() {
    let file = file("auto");
    let setup = setup("auto").unwrap();
    assert!(setup.devices.is_auto());
    let (weights, p) = place(&setup, &file, &blocks()).unwrap();
    // With a single device there is nothing to choose.
    let chosen = p.measured().iter().any(|m| m.device == *p.output());
    assert_eq!(chosen, setup.devices.is_split());
    assert!(
        p.measured()
            .iter()
            .all(|m| !m.block.is_zero() && !m.copy.is_zero())
    );
    // A model this small is never faster in parts.
    assert!(p.is_single(), "{p}");
    close(&run(&weights, &p), &alone(&file), &p.to_string());
}

#[test]
fn options_for_several_devices() {
    let cpu = Device::cpu();
    let s = setup("cpu,vae=cpu").unwrap();
    assert_eq!((&s.device, s.parts.len()), (&cpu, 1));
    assert!(s.check_parts(&["text", "vae"]).is_ok());
    assert!(
        s.check_parts(&["text"])
            .unwrap_err()
            .to_string()
            .contains("vae")
    );
    assert!(s.check_parts(&[]).is_err());
    assert_eq!(s.part("vae").device, cpu);
    assert!(s.part("text").whole().is_ok());
    for wrong in ["cpu+cpu", "x@cpu", "cpu,cpu", "cpu+", "nothing:0"] {
        assert!(setup(wrong).is_err(), "{wrong}");
    }
    for id in others() {
        let device = Device::open(&id).unwrap();
        let s = setup(&format!("cpu,vae={id},text={id}+cpu")).unwrap();
        assert_eq!(
            (&s.part("vae").device, &s.part("other").device),
            (&device, &cpu)
        );
        assert!(s.part("text").whole().is_err());
        assert_eq!(s.part("vae").whole().unwrap().device, device);
        assert!(Devices::parse(&format!("{id}+cpu")).unwrap().is_split());
        // Two blocks of five are left without a device.
        let file = file("few");
        assert!(place(&setup(&format!("1@{id}+2@cpu")).unwrap(), &file, &blocks()).is_err());
    }
}

#[test]
fn stages_keep_the_order_and_work_at_the_same_time() {
    // Each step waits for the other to be busy with the next item: one after the other would hang.
    let both = Barrier::new(2);
    let out: Vec<usize> = std::thread::scope(|s| {
        let first = stage(s, 0..6, |i| {
            if i > 0 {
                both.wait();
            }
            i * 10
        });
        let second = stage(s, first, |i| {
            if i < 50 {
                both.wait();
            }
            i + 1
        });
        second.collect()
    });
    assert_eq!(out, [1, 11, 21, 31, 41, 51]);
}

#[test]
fn a_stage_does_not_run_ahead() {
    let made = AtomicUsize::new(0);
    std::thread::scope(|s| {
        let mut out = stage(s, 0..20, |i| {
            made.fetch_add(1, Ordering::SeqCst);
            i
        });
        assert_eq!(out.next(), Some(0));
        std::thread::sleep(std::time::Duration::from_millis(100));
        // The one taken and the one that waits.
        assert!(made.load(Ordering::SeqCst) <= 2);
    });
}

#[test]
fn stages_have_the_modes_of_their_caller() {
    let tracks = || {
        std::thread::scope(|s| {
            let xs = (0..2).map(|_| Tensor::ones(&[2], &Device::cpu()));
            let doubled = stage(s, xs, |x| (x.requires_grad() * 2.0).is_tracked());
            doubled.collect::<Vec<bool>>()
        })
    };
    assert_eq!(tracks(), [true; 2]);
    assert_eq!(no_grad(tracks), [false; 2]);
    for id in others() {
        let device = Device::open(&id).unwrap();
        if !device.half_products(DType::F16) {
            continue;
        }
        let x = Tensor::randn(&[256, 256], &mut Rng::new(5), &device);
        let here = || x.matmul(&x).to_vec();
        let there = || std::thread::scope(|s| stage(s, 0..1, |_| here()).next().unwrap());
        let half = autocast(DType::F16, here);
        assert!(here() != half);
        assert!(autocast(DType::F16, there) == half, "{id}");
    }
}

#[test]
fn a_stage_that_fails_or_is_left_ends() {
    let taken = std::thread::scope(|s| stage(s, 0..usize::MAX, |i| i).take(3).collect::<Vec<_>>());
    assert_eq!(taken, [0, 1, 2]);
    let failed = std::panic::catch_unwind(|| {
        std::thread::scope(|s| {
            let out = stage(s, 0..5, |i| if i == 2 { panic!("no") } else { i });
            assert_eq!(out.collect::<Vec<_>>(), [0, 1]);
        })
    });
    assert!(failed.is_err());
}

#[test]
fn stages_cross_devices() {
    let cpu = Device::cpu();
    for id in others() {
        let device = Device::open(&id).unwrap();
        let sums: Vec<f32> = std::thread::scope(|s| {
            let xs = (0..8).map(|i| Tensor::full(i as f32, &[64, 64], &cpu).to_device(&device));
            let first = stage(s, xs, |x| x.matmul(&x).to_device(&cpu));
            stage(s, first, |x| (x * (1.0 / 64.0)).to_device(&device))
                .map(|x| x.mean().item())
                .collect()
        });
        let right: Vec<f32> = (0..8).map(|i| (i * i) as f32).collect();
        assert_eq!(sums, right, "{id}");
    }
}
