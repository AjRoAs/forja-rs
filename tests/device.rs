//! What a device tells and does besides computing: times, memory, failures and compiled kernels.
#![cfg(not(target_arch = "wasm32"))]

use forja::backend::cache;
use forja::nn::{Linear, Module, ModuleExt, TransformerConfig, TransformerEncoder};
use forja::profile::{self, Peaks, Phase, Profile, Report};
use forja::{Device, DeviceKind, Error, Rng, Status, Tensor, attempt};
use std::collections::BTreeMap;
use std::process::Command;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, MutexGuard};
use std::time::Duration;

/// Devices with their ids.
fn devices() -> Vec<(String, Device)> {
    let ids: Vec<String> = match std::env::var("FORJA_TEST_DEVICES") {
        Ok(only) => only.split(',').map(String::from).collect(),
        Err(_) => {
            let usable = Device::list()
                .into_iter()
                .filter(|d| d.status != Status::DetectedOnly);
            usable.map(|d| d.id).collect()
        }
    };
    let open = |id: String| {
        let d = Device::open(&id).unwrap();
        (id, d)
    };
    ids.into_iter().map(open).collect()
}

/// These tests change limits and look at counters of devices that all of them share.
fn alone() -> MutexGuard<'static, ()> {
    static ONE: Mutex<()> = Mutex::new(());
    ONE.lock().unwrap_or_else(|e| e.into_inner())
}

fn close(a: f64, b: f64) -> bool {
    (a - b).abs() <= 1e-9 + 1e-6 * a.abs().max(b.abs())
}

/// The sums that a report promises.
fn check_sums(r: &Report, id: &str) {
    let kernels: f64 = r.kernels.iter().map(|k| k.seconds).sum();
    let own: f64 = r.layers.iter().map(|l| l.own).sum();
    assert!(
        close(kernels, r.busy) && close(own, r.busy),
        "{id}: {kernels} {own} {}",
        r.busy
    );
    assert!(close(r.layers[0].seconds(), r.busy), "{id}");
    // Two clocks: that of the device and that of the host.
    assert!(
        r.busy <= r.wall * 1.02 + 1e-4,
        "{id}: busy {} of {}",
        r.busy,
        r.wall
    );
    assert!(r.busy > 0.0, "{id}: no kernel was timed");
}

/// Work that nobody holds is never computed, and a clock around it sees no time at all.
#[test]
fn peaks_are_of_work_that_was_done() {
    let _alone = alone();
    for (id, dev) in devices() {
        let p = Peaks::measure(&dev).unwrap();
        // The fastest memory of a card in 2026 gives a few 1e12 B/s.
        assert!(p.bandwidth > 0.0 && p.bandwidth < 1e13, "{id}: {p}");
    }
}

/// One kernel on the device for each random tensor, and none for sending numbers of the host.
#[test]
fn random_numbers_are_drawn_where_they_are_used() {
    let _alone = alone();
    for (id, dev) in devices() {
        // The others leave them to the CPU: see docs/BACKENDS.md.
        let gpu = ["cuda", "hip", "opencl", "gpu"].contains(&id.split(':').next().unwrap());
        if id != "cpu" && !gpu || format!("{dev:?}").contains("llvmpipe") {
            continue;
        }
        let x = Tensor::ones(&[64, 1000], &dev);
        let run = || {
            let (shape, rng) = (x.shape(), &mut Rng::new(1));
            vec![
                Tensor::randn(shape, rng, &dev),
                Tensor::uniform(shape, 0.0, 2.0, rng, &dev),
                Tensor::bernoulli(shape, 0.5, rng, &dev),
                forja::nn::dropout(&x, 0.5, rng),
                x.categorical(1, rng),
            ]
        };
        let (_, r) = Profile::new(&dev).run(run).unwrap();
        for name in ["normal", "uniform", "bernoulli", "dropout", "pick"] {
            // The CPU times every kernel launched by name as one.
            let name = match (name, id.as_str()) {
                ("pick", "cpu") => "custom".into(),
                ("pick", id) if id.starts_with("gpu") => "random_lines".into(),
                _ => format!("random_{name}"),
            };
            let ours = r.kernels.iter().filter(|k| k.kernel.contains(&name));
            let launches: u64 = ours.map(|k| k.launches).sum();
            assert!(
                (1..=3).contains(&launches),
                "{launches} of {name} on {id}\n{r}"
            );
        }
        // `categorical` reads its result, to refuse wrong weights.
        let others = r.kernels.iter().filter(|k| k.kernel != "download");
        assert_eq!(others.count(), 5, "{id}\n{r}");
    }
}

#[test]
fn a_transformer_adds_up_and_keeps_its_names() {
    let _alone = alone();
    let config = TransformerConfig::new(32, 4, 2, 64);
    for (id, dev) in devices() {
        let model = TransformerEncoder::new(&config, &mut Rng::new(0), &dev);
        let x = Tensor::randn(&[2, 8, 32], &mut Rng::new(1), &dev);
        let step = || {
            let loss = model.forward(&x).square().mean();
            let grads = loss.backward();
            let first = model.params()[0].1.get();
            (loss.item(), grads.get(&first).unwrap().to_vec())
        };
        let want = step();
        let (got, r) = Profile::new(&dev).model(&model).run(step).unwrap();
        assert_eq!(got, want, "{id}: a profile changed the result");
        check_sums(&r, &id);
        let mut paths = Vec::new();
        // The feed-forward has no name of its own.
        model.visit(&mut |path, _| paths.push(path.replace("..", ".")));
        paths.retain(|p| p.ends_with("linear1"));
        assert_eq!(paths.len(), 2, "{id}");
        for path in paths {
            let l = r
                .layer(&path)
                .unwrap_or_else(|| panic!("{id}: no layer {path} in\n{r}"));
            assert_eq!((l.kind.as_str(), l.calls), ("Linear", 1), "{id}: {path}");
            assert!(l.forward > 0.0 && l.backward > 0.0, "{id}: {path} in\n{r}");
            assert_eq!(
                l.flops,
                3 * 2 * 16 * 32 * 64,
                "{id}: a product and its two gradients"
            );
        }
        // A saved report is the same report.
        assert_eq!(Report::from_json(&r.to_json()).unwrap(), r, "{id}");
        assert!(
            r.compare(&r)
                .lines()
                .skip(1)
                .all(|l| l.ends_with("1.00") || l.ends_with('-')),
            "{id}"
        );
    }
}

#[test]
fn scopes_name_what_is_not_a_layer() {
    let _alone = alone();
    for (id, dev) in devices() {
        let fc = Linear::new(16, 16, true, &mut Rng::new(0), &dev);
        let x = Tensor::ones(&[4, 16], &dev);
        // Outside a profile a mark does nothing.
        profile::scope("before", || fc.forward(&x));
        let ((), r) = Profile::new(&dev)
            .run(|| {
                for _ in 0..3 {
                    profile::scope("part", || fc.forward(&fc.forward(&x)).to_vec());
                }
                x.exp().to_vec();
            })
            .unwrap();
        check_sums(&r, &id);
        let calls = |path: &str| r.layer(path).map(|l| l.calls);
        assert_eq!(
            (calls("part"), calls("part.Linear"), calls("before")),
            (Some(3), Some(6), None),
            "{id}\n{r}"
        );
        assert!(
            r.layers[0].own > 0.0 && r.layer("part").unwrap().forward > 0.0,
            "{id}\n{r}"
        );
        assert!(r.kernels.iter().all(|k| k.phase == Phase::Forward), "{id}");
    }
}

/// Ends the program if `f` hangs, which a test cannot do with a thread that never comes back. Only
/// turns of its own count, so that a machine that pauses the program does not end it.
fn within_a_minute<T: Send>(what: &str, f: impl FnOnce() -> T + Send) -> T {
    let done = AtomicBool::new(false);
    std::thread::scope(|s| {
        s.spawn(|| {
            for _ in 0..600 {
                std::thread::sleep(Duration::from_millis(100));
                if done.load(Ordering::Relaxed) {
                    return;
                }
            }
            eprintln!("{what}: no end in a minute");
            std::process::exit(1);
        });
        let out = std::panic::catch_unwind(std::panic::AssertUnwindSafe(f));
        done.store(true, Ordering::Relaxed);
        out.unwrap_or_else(|e| std::panic::resume_unwind(e))
    })
}

/// Sets it when dropped, also by a panic.
struct Tell<'a>(&'a AtomicBool);

impl Drop for Tell<'_> {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Relaxed);
    }
}

/// A profile holds launches back on CUDA and HIP. One thread that waits for the GPU, or fills its
/// queue, must not wait for them for ever.
#[test]
fn a_profile_does_not_stop_other_threads() {
    let _alone = alone();
    for (id, dev) in devices() {
        within_a_minute(&id, || {
            let x = Tensor::randn(&[64, 64], &mut Rng::new(0), &dev);
            let want = x.matmul(&x).relu().sum().item();
            // The clock of CUDA is about 1 us off, whatever the kernel lasts: as much as a product of 64x64.
            // This one lasts 6 us on an RTX 5060 Ti.
            let long = Tensor::randn(&[256, 256], &mut Rng::new(0), &dev);
            let profile = || {
                let run = || {
                    let mut y = long.clone();
                    for i in 0..50 {
                        y = profile::scope(&i.to_string(), || long.matmul(&y)).tanh();
                    }
                    y.sum().item()
                };
                let (_, r) = Profile::new(&dev).run(run).unwrap();
                check_sums(&r, &id);
                let products = (0..50).map(|i| r.layer(&i.to_string()).unwrap().forward);
                (products.fold(f64::MAX, f64::min), r)
            };
            let own_clock = id.starts_with("cuda") || id.starts_with("hip");
            let alone = (0..10).map(|_| profile().0).fold(f64::MAX, f64::min);
            let done = AtomicBool::new(false);
            std::thread::scope(|s| {
                let work = |read: usize| {
                    let (x, dev, done) = (&x, &dev, &done);
                    move || {
                        let mut i = 0;
                        while !done.load(Ordering::Relaxed) {
                            i += 1;
                            let y = x.matmul(x).relu().sum();
                            if i % read == 0 {
                                assert_eq!(y.item(), want);
                                // Memory that is asked for and given back waits for the GPU too.
                                let _new = Tensor::from_vec(
                                    vec![1.0; 1 << (i % 20)],
                                    &[1 << (i % 20)],
                                    dev,
                                );
                            }
                        }
                    }
                };
                s.spawn(work(1));
                s.spawn(work(1000));
                // The others end also when something here fails.
                let _tell = Tell(&done);
                for _ in 0..20 {
                    let (shortest, r) = profile();
                    let ours = r.kernels.iter().filter(|k| k.kernel != "download");
                    assert!(ours.map(|k| k.launches).sum::<u64>() >= 50, "{id}\n{r}");
                    // Their kernels make ours longer, never shorter.
                    if own_clock {
                        assert!(
                            shortest > 0.5 * alone,
                            "{id}: {shortest} s, and {alone} s alone"
                        );
                    }
                }
            });
        });
    }
}

/// The events of HIP gave some of these kernels less than no time, and others milliseconds.
#[test]
fn a_short_kernel_takes_some_time() {
    let _alone = alone();
    for (id, dev) in devices() {
        // The others have a clock that is not ours, or time the host.
        if !id.starts_with("cuda") && !id.starts_with("hip") {
            continue;
        }
        let x = Tensor::randn(&[128, 128], &mut Rng::new(0), &dev);
        let run = || {
            let work = || {
                for i in 0..200 {
                    profile::scope(&i.to_string(), || x.matmul(&x));
                }
            };
            let (_, r) = Profile::new(&dev).run(work).unwrap();
            let times = (0..200).map(|i| r.layer(&i.to_string()).unwrap().forward);
            let mut times: Vec<f64> = times.collect();
            times.sort_by(f64::total_cmp);
            times
        };
        run();
        let times = run();
        // Other programs on the GPU make some of them longer, and none shorter.
        assert!(
            times[0] > 0.0 && times[20] < 4.0 * times[0],
            "{id}: {times:?}"
        );
    }
}

#[test]
fn a_device_without_room_gives_an_error() {
    let _alone = alone();
    for (id, dev) in devices() {
        if dev.memory_usage().is_none() {
            assert!(!dev.limit_memory(Some(1)), "{id}");
            continue;
        }
        let x = Tensor::ones(&[1024], &dev);
        // As many bytes as indices reach, 16 GiB, where the device has no more than that.
        if dev.free_memory().is_some_and(|m| m.total <= 16 << 30) {
            let huge = attempt(|| Tensor::ones(&[1], &dev).expand(&[(1 << 32) - 1024]));
            assert!(
                matches!(huge, Err(Error::OutOfMemory(_))),
                "{id}: {:?}",
                huge.err()
            );
            assert_eq!(x.sum().item(), 1024.0, "{id} after a failure");
        }

        dev.release_memory().unwrap();
        let before = dev.memory_usage().unwrap();
        // CUDA and HIP keep the segments that `x` and the constants are in.
        let shared = id.starts_with("cuda") || id.starts_with("hip");
        let most = if shared { 4 << 20 } else { 0 };
        assert!(before.idle <= most, "{id}: {before:?}");
        let limit = before.used + before.idle + (8 << 20);
        assert!(dev.limit_memory(Some(limit)));
        let run = |mb: usize| attempt(|| Tensor::ones(&[mb << 18], &dev).exp().sum().item());
        let small = run(1);
        let large = run(64);
        let again = run(1);
        assert!(dev.limit_memory(None));
        assert!(small.is_ok() && again.is_ok(), "{id}: {small:?} {again:?}");
        assert!(
            matches!(large, Err(Error::OutOfMemory(_))),
            "{id}: {large:?}"
        );
        assert!(run(64).is_ok(), "{id} without the limit");
        let after = dev.memory_usage().unwrap();
        assert!(
            after.peak >= after.used && after.peak >= 64 << 20,
            "{id}: {after:?}"
        );
        assert_eq!(after.used, before.used, "{id}: a failure kept a buffer");
        dev.release_memory().unwrap();
        assert!(dev.memory_usage().unwrap().idle <= most, "{id}");
    }
}

#[test]
fn shapes_that_do_not_match_still_panic() {
    let dev = Device::cpu();
    let (a, b) = (Tensor::ones(&[2], &dev), Tensor::ones(&[3], &dev));
    let out = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| attempt(|| &a + &b)));
    assert!(out.is_err());
}

#[test]
fn reads_have_a_form_that_returns_an_error() {
    let _alone = alone();
    for (id, dev) in devices() {
        let x = Tensor::from_vec(vec![1.0, 2.0], &[2], &dev);
        assert_eq!(
            pollster::block_on(x.try_to_vec_async()).unwrap(),
            [1.0, 2.0],
            "{id}"
        );
        dev.flush().unwrap();
        dev.sync().unwrap();
    }
}

/// What the next test runs in a process of its own: a device opens, and then the cards are listed.
#[cfg(feature = "gpu")]
#[test]
fn child_of_the_order_test() {
    let Ok(first) = std::env::var("FORJA_ORDER_CHILD") else {
        return;
    };
    Device::open(&first).unwrap();
    for d in Device::list().iter().filter(|d| d.id.starts_with("gpu:")) {
        println!("card {} {} {:?}", d.id, d.name, d.pci);
    }
}

/// Windows gives the cards of Vulkan in another order once CUDA or OpenCL is loaded.
#[cfg(feature = "gpu")]
#[test]
fn an_id_is_the_same_card_whatever_opened_before() {
    let _alone = alone();
    let cards = |first: &str| -> Vec<String> {
        let mut child = Command::new(std::env::current_exe().unwrap());
        child.args(["child_of_the_order_test", "--exact", "--nocapture"]);
        let out = child.env("FORJA_ORDER_CHILD", first).output().unwrap();
        let said = String::from_utf8_lossy(&out.stderr);
        assert!(out.status.success(), "{first}: {} {said}", out.status);
        let text = String::from_utf8_lossy(&out.stdout);
        // The first line comes after what the test harness says.
        text.lines().filter_map(|l| l.find("card gpu:").map(|at| l[at..].to_string())).collect()
    };
    let alone = cards("cpu");
    for (id, _) in devices() {
        assert_eq!(cards(&id), alone, "after {id}");
    }
}

#[test]
fn one_card_is_listed_once() {
    let all = Device::list();
    let cards = Device::physical();
    assert_eq!(
        cards.iter().map(|c| c.devices.len()).sum::<usize>(),
        all.len()
    );
    let mut seen: Vec<&String> = cards.iter().filter_map(|c| c.pci.as_ref()).collect();
    let count = seen.len();
    seen.sort();
    seen.dedup();
    assert_eq!(seen.len(), count, "a card twice");
    let cpu = cards.iter().find(|c| c.devices[0].id == "cpu").unwrap();
    assert!(cpu.devices.iter().all(|d| d.kind == DeviceKind::Cpu));
    for d in all {
        let t = Device::telemetry(&d.id);
        assert!(
            t.usage.is_none_or(|u| (0.0..=1.0).contains(&u)),
            "{}: {t:?}",
            d.id
        );
        assert!(
            t.temperature.is_none_or(|c| (1.0..150.0).contains(&c)),
            "{}: {t:?}",
            d.id
        );
        assert!(
            t.power.is_none_or(|w| (0.0..2000.0).contains(&w)),
            "{}: {t:?}",
            d.id
        );
    }
}

#[test]
fn a_backend_from_outside_is_a_device() {
    let dev = Device::external(forja::backend::cpu::Cpu);
    assert_ne!(dev, Device::cpu());
    assert_eq!(dev.id(), "");
    let x = Tensor::ones(&[2, 2], &dev);
    assert_eq!(x.matmul(&x).to_vec(), [2.0; 4]);
}

/// The program opens the GPU, forja computes on it, and a copy recorded by the program reads the
/// result without passing through the host.
#[cfg(feature = "gpu")]
#[test]
fn a_program_shares_its_wgpu_device() {
    use forja::backend::gpu::{Gpu, Options};
    use forja::wgpu;
    // The driver of NVIDIA hangs if it is unloaded, with the last instance, while a thread ends. forja keeps the
    // one that this makes. It may also lose a device while it opens. See `scripts/vulkan_open_race.c`.
    let _one = alone();
    Device::list();
    let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
    desc.backends = wgpu::Backends::PRIMARY;
    let instance = wgpu::Instance::new(desc);
    for adapter in pollster::block_on(instance.enumerate_adapters(wgpu::Backends::PRIMARY)) {
        let info = adapter.get_info();
        let desc = wgpu::DeviceDescriptor {
            required_limits: adapter.limits(),
            required_features: adapter.features() & Gpu::FEATURES,
            ..Default::default()
        };
        let open = || pollster::block_on(adapter.request_device(&desc));
        let (device, queue) = open().or_else(|_| open()).or_else(|_| open()).unwrap();
        let options = Options {
            batch: 4,
            idle_bytes: 0,
            cache: false,
        };
        let dev = Device::external(Gpu::from_wgpu(
            &info,
            device.clone(),
            queue.clone(),
            options,
        ));
        let y = Tensor::from_vec((0..64).map(|i| i as f32).collect(), &[64], &dev).square();
        assert!(Tensor::ones(&[1], &Device::cpu()).wgpu_buffer().is_none());
        let from = y.wgpu_buffer().unwrap();
        dev.flush().unwrap();
        let to = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: 256,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut enc = device.create_command_encoder(&Default::default());
        enc.copy_buffer_to_buffer(&from, 0, &to, 0, 256);
        queue.submit([enc.finish()]);
        to.map_async(wgpu::MapMode::Read, .., |r| r.unwrap());
        device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        let bytes = to.get_mapped_range(..).unwrap().to_vec();
        let got: Vec<f32> = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&b| f32::from_le_bytes(b))
            .collect();
        assert_eq!(got, y.to_vec(), "{}", info.name);
        drop(y);
        assert_eq!(dev.memory_usage().unwrap().idle, 0, "{}", info.name);
    }
}

/// Not a test by itself: the program that the next one starts, with how many kernels to use besides a
/// product. It prints how many bytes it wrote.
#[test]
fn child_of_the_cache_test() {
    let Ok(id) = std::env::var("FORJA_CACHE_CHILD") else {
        return;
    };
    let more: usize = std::env::var("FORJA_CACHE_MORE").unwrap().parse().unwrap();
    let dev = Device::open(&id).unwrap();
    if dev.fusion_counts().is_some() {
        dev.set_fusion(forja::Fusion::Off);
    }
    let x = Tensor::ones(&[8, 8], &dev);
    // Only the product: reductions are programs of their own, and the next test counts one file.
    assert_eq!(x.matmul(&x).to_vec(), [8.0; 64]);
    let others: [fn(&Tensor) -> Tensor; 6] = [
        Tensor::exp,
        Tensor::sin,
        Tensor::cos,
        Tensor::tanh,
        Tensor::sqrt,
        Tensor::square,
    ];
    for f in &others[..more] {
        // A profile waits for the device after each kernel, which once wrote all of them again.
        f(&x).to_vec();
        dev.sync().unwrap();
        cache::settle();
    }
    cache::settle();
    println!("wrote {}", cache::written());
}

#[test]
fn compiled_kernels_come_from_the_disk() {
    let _alone = alone();
    let dir = std::env::temp_dir().join(format!("forja-kernels-{}", std::process::id()));
    // Each with what is in it, but for the mark of the last look at the directory.
    let files = || {
        let list = std::fs::read_dir(&dir).into_iter().flatten().flatten();
        let all = list.map(|e| e.path()).filter(|p| !p.ends_with("tidied"));
        all.map(|p| (std::fs::read(&p).unwrap(), p))
            .map(|(data, p)| (p, data))
            .collect::<BTreeMap<_, _>>()
    };
    for (id, dev) in devices() {
        let api = id.split(':').next().unwrap().to_string();
        let software = format!("{dev:?}").contains("llvmpipe");
        if software || !["hip", "opencl", "gpu"].contains(&api.as_str()) {
            continue;
        }
        let run = |cache: &str, more: usize| {
            let out = Command::new(std::env::current_exe().unwrap())
                .args(["child_of_the_cache_test", "--exact", "--nocapture"])
                .env("FORJA_CACHE_CHILD", &id)
                .env("FORJA_CACHE_MORE", more.to_string())
                .env("FORJA_CACHE_DIR", &dir)
                .env("FORJA_CACHE", cache)
                .output()
                .unwrap();
            assert!(
                out.status.success(),
                "{id}: {}",
                String::from_utf8_lossy(&out.stderr)
            );
            let text = String::from_utf8(out.stdout).unwrap();
            let wrote = text
                .split("wrote ")
                .nth(1)
                .unwrap()
                .split_whitespace()
                .next();
            wrote.unwrap().parse::<usize>().unwrap()
        };
        assert_eq!(run("0", 0), 0);
        assert!(files().is_empty(), "{id}: FORJA_CACHE=0 wrote");
        run("1", 0);
        let made = files();
        assert_eq!(made.len(), 1, "{id}: {:?}", made.keys());
        assert_eq!(run("1", 0), 0, "{id}: a second program compiled again");
        assert!(files() == made, "{id}");
        // One that is damaged is made again.
        let (path, good) = made.first_key_value().unwrap();
        std::fs::write(path, &good[..good.len() / 2]).unwrap();
        assert!(run("1", 0) > good.len() / 2, "{id}");
        assert!(
            std::fs::metadata(path).unwrap().len() as usize > good.len() / 2,
            "{id}"
        );

        // Each kernel is written once and alone, however many there are.
        run("1", 5);
        let before = files();
        let wrote = run("1", 6);
        let after = files();
        assert!(
            before.iter().all(|(p, data)| after.get(p) == Some(data)),
            "{id}: an old file changed"
        );
        let new = after.iter().filter(|(p, _)| !before.contains_key(*p));
        let new: Vec<usize> = new.map(|(_, data)| data.len()).collect();
        assert_eq!(wrote, new.iter().sum::<usize>(), "{id}: {new:?}");
        // The others have those functions in the program of the product.
        if api == "gpu" {
            assert_eq!((before.len(), new.len()), (6, 1), "{id}");
        }
        // One that the driver does not recognize, like those of another wgpu, is kept again. For DX12 the files have
        // no code of the driver.
        if api == "gpu" && !format!("{dev:?}").contains("(Dx12)") {
            let [(a, x), (b, y)] = [0, 1].map(|i| after.iter().nth(i).unwrap());
            std::fs::write(a, y).unwrap();
            std::fs::write(b, x).unwrap();
            assert!(run("1", 6) > x.len() + y.len(), "{id}");
            assert_eq!(run("1", 6), 0, "{id}: compiled again each time");
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }
    // Nothing of the user's is this old.
    cache::prune(Duration::from_secs(100 * 365 * 86400)).unwrap();
}

/// What the next test runs in a process of its own: a device opens while other threads read the environment.
#[cfg(target_os = "linux")]
#[test]
fn child_of_the_environment_test() {
    let Ok(id) = std::env::var("FORJA_ENVIRONMENT_CHILD") else {
        return;
    };
    // That of C, as drivers use it: Rust's takes a lock that they know nothing about.
    unsafe extern "C" {
        fn getenv(name: *const std::ffi::c_char) -> *const std::ffi::c_char;
    }
    let done = AtomicBool::new(false);
    std::thread::scope(|s| {
        for _ in 0..4 {
            s.spawn(|| {
                while !done.load(Ordering::Relaxed) {
                    // SAFETY: a text, and no code of forja changes the environment.
                    assert!(unsafe { getenv(c"FORJA_NOT_THERE".as_ptr()) }.is_null());
                }
            });
        }
        std::thread::sleep(Duration::from_millis(5));
        let opened = std::panic::catch_unwind(|| Device::open(&id).map(|d| Tensor::ones(&[4], &d).to_vec()));
        done.store(true, Ordering::Relaxed);
        assert_eq!(opened.unwrap().unwrap(), [1.0; 4]);
    });
}

/// ROCm adds variables in its first call, which freed the list that `getenv` was reading in other threads.
#[cfg(target_os = "linux")]
#[test]
fn devices_open_while_others_read_the_environment() {
    let _alone = alone();
    for (id, _) in devices() {
        for round in 0..3 {
            let mut child = Command::new(std::env::current_exe().unwrap());
            child.args(["child_of_the_environment_test", "--exact", "--nocapture"]);
            child.env("FORJA_ENVIRONMENT_CHILD", &id);
            // This process has them once it opened HIP, and then the child could not fail.
            for name in ["minloglevel", "logtostderr", "alsologtostderr", "stderrthreshold"] {
                child.env_remove(format!("GLOG_{name}"));
            }
            let out = child.output().unwrap();
            let said = String::from_utf8_lossy(&out.stderr);
            assert!(out.status.success(), "{id}, round {round}: {} {said}", out.status);
        }
    }
}

/// Data goes to a GPU in one of several ways by its size. Each length is one side or the other of a change, and kernels
/// wait in the queue meanwhile.
#[test]
fn uploads_of_every_size_arrive_whole() {
    let _alone = alone();
    for (_, dev) in devices() {
        let mut sum = Tensor::zeros(&[1], &dev);
        for bytes in [
            4, 8, 252, 256, 260, 65_532, 65_536, 65_540, 131_076, 2_097_148, 2_097_152, 4_194_308,
        ] {
            let n = bytes / 4;
            let v: Vec<f32> = (0..n).map(|i| (i % 8191) as f32 - 4000.0).collect();
            let x = Tensor::from_vec(v.clone(), &[n], &dev);
            // Before anything has used it, and after a kernel.
            let twice = &x + &x;
            sum = &sum + &x.narrow(0, n - 1, 1);
            assert_eq!(x.to_vec(), v, "{bytes} bytes on {}", dev.name());
            let want: Vec<f32> = v.iter().map(|v| 2.0 * v).collect();
            assert_eq!(twice.to_vec(), want, "{bytes} bytes on {}", dev.name());
        }
        assert!(sum.to_vec()[0].is_finite());
    }
}

/// Threads that share a device upload, compute and read at once, with buffers that go from one to another.
#[test]
fn threads_share_a_device() {
    let _alone = alone();
    for (_, dev) in devices() {
        std::thread::scope(|s| {
            for t in 0..6usize {
                let dev = &dev;
                s.spawn(move || {
                    for round in 0..40usize {
                        // Small and large uploads take different ways.
                        let n = [16, 1000, 20_000, 600_000][(t + round) % 4];
                        let v: Vec<f32> = (0..n)
                            .map(|i| ((i * 7 + t * 31 + round) % 1000) as f32)
                            .collect();
                        let mut x = Tensor::from_vec(v.clone(), &[n], dev);
                        for _ in 0..5 {
                            x = &x + 1.0;
                        }
                        let want: Vec<f32> = v.iter().map(|v| v + 5.0).collect();
                        assert!(
                            x.to_vec() == want,
                            "thread {t}, round {round}, {n} on {}",
                            dev.name()
                        );
                    }
                });
            }
        });
    }
}
