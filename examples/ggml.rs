//! Products with stored weights against ggml's, in one process and by turns, so that whatever else
//! the machine does falls on both.
//!
//! `cargo run --release --example ggml -- DIR [--types Q8_0,BF16] [--rows 1,16,256] [--k 4096]
//! [--n 4096] [--threads 10] [--rounds 5] [--layers 1]
//! [--ggml-device gpu:1] [--quiet CORES] [--patience 300] [--cpu] [--device cpu] [--chain] [--tf32]`
//!
//! Use `--list` to see Forja devices. Windows supports wall time only. Use `--ggml-device` if the two libraries enumerate GPUs differently.
//! `DIR` is an unpacked llama.cpp release. `--threads` is for both sides. `--cpu` takes the time the
//! process computes instead of the time that passes: with one thread, a loaded machine then changes
//! little. `--layers` multiplies by that many copies of the weights in turn, as a model does with its
//! layers: a single one may stay in the caches from one product to the next. `--quiet` repeats the
//! measures during which other processes used more cores than that, for up to `--patience` seconds
//! per product.
//!
//! `--device cuda:0` or `gpu:0` compares with ggml on that device instead, which takes a release of
//! llama.cpp for CUDA or for Vulkan. ggml waits for the device after each graph and forja is made to
//! do the same, so use `--layers 8` or so to time the products and not the waiting. `--chain` gives
//! each layer the result of the one before, as in a model: ggml runs products that do not depend on
//! each other at the same time. `--tf32` lets forja round to TF32, as ggml does with many rows.

#[cfg(all(any(target_os = "linux", windows), target_arch = "x86_64"))]
mod compare {
    use forja::{DType, Device, Rng, Tensor};
    #[cfg(windows)]
    use libloading::Library;
    #[cfg(unix)]
    use libloading::os::unix::{Library, RTLD_GLOBAL, RTLD_NOW};
    use std::ffi::{CStr, c_char, c_int, c_void};
    use std::path::Path;
    use std::time::{Duration, Instant};

    /// # Safety
    /// The caller must supply a trusted llama.cpp release compatible with the bindings.
    unsafe fn load(dir: &Path, stem: &str) -> Result<Library, libloading::Error> {
        #[cfg(windows)]
        unsafe { Library::new(dir.join(format!("{stem}.dll"))) }
        #[cfg(unix)]
        unsafe {
            let flags = if stem == "ggml-base" { RTLD_NOW | RTLD_GLOBAL } else { RTLD_NOW };
            Library::open(Some(dir.join(format!("lib{stem}.so"))), flags)
        }
    }

    type P = *mut c_void;

    #[repr(C)]
    struct Init {
        size: usize,
        buffer: P,
        no_alloc: bool,
    }

    /// `ggml_cplan`. Its last fields change between versions and stay as ggml writes them.
    #[repr(C)]
    struct Plan {
        work_size: usize,
        work: *mut u8,
        threads: c_int,
        others: [usize; 13],
    }

    /// The functions of ggml this needs. The libraries stay loaded.
    struct Ggml {
        init: unsafe extern "C" fn(Init) -> P,
        free: unsafe extern "C" fn(P),
        new_2d: unsafe extern "C" fn(P, c_int, i64, i64) -> P,
        data: unsafe extern "C" fn(P) -> P,
        mul_mat: unsafe extern "C" fn(P, P, P) -> P,
        new_graph: unsafe extern "C" fn(P) -> P,
        expand: unsafe extern "C" fn(P, P),
        plan: unsafe extern "C" fn(P, c_int, P) -> Plan,
        compute: unsafe extern "C" fn(P, *mut Plan) -> c_int,
        device_count: unsafe extern "C" fn(P) -> usize,
        get_device: unsafe extern "C" fn(P, usize) -> P,
        describe: unsafe extern "C" fn(P) -> *const c_char,
        supports: unsafe extern "C" fn(P, P) -> bool,
        open_device: unsafe extern "C" fn(P, *const c_char) -> P,
        allocate: unsafe extern "C" fn(P, P) -> P,
        release: unsafe extern "C" fn(P),
        set: unsafe extern "C" fn(P, *const c_void, usize, usize),
        get: unsafe extern "C" fn(P, P, usize, usize),
        run: unsafe extern "C" fn(P, P) -> c_int,
        _libraries: [Library; 2],
    }

    impl Ggml {
        fn open(dir: &Path) -> Result<Ggml, Box<dyn std::error::Error>> {
            // SAFETY: the signatures are those of ggml.h and ggml-cpu.h.
            unsafe {
                let base = load(dir, "ggml-base")?;
                let cpu = load(dir, if std::arch::is_x86_feature_detected!("avx512bf16") {
                    "ggml-cpu-zen4"
                } else {
                    "ggml-cpu-haswell"
                })?;
                cpu.get::<unsafe extern "C" fn()>(b"ggml_cpu_init")?();
                Ok(Ggml {
                    init: *base.get(b"ggml_init")?,
                    free: *base.get(b"ggml_free")?,
                    new_2d: *base.get(b"ggml_new_tensor_2d")?,
                    data: *base.get(b"ggml_get_data")?,
                    mul_mat: *base.get(b"ggml_mul_mat")?,
                    new_graph: *base.get(b"ggml_new_graph")?,
                    expand: *base.get(b"ggml_build_forward_expand")?,
                    plan: *cpu.get(b"ggml_graph_plan")?,
                    compute: *cpu.get(b"ggml_graph_compute")?,
                    device_count: *base.get(b"ggml_backend_reg_dev_count")?,
                    get_device: *base.get(b"ggml_backend_reg_dev_get")?,
                    describe: *base.get(b"ggml_backend_dev_description")?,
                    supports: *base.get(b"ggml_backend_dev_supports_op")?,
                    open_device: *base.get(b"ggml_backend_dev_init")?,
                    allocate: *base.get(b"ggml_backend_alloc_ctx_tensors")?,
                    release: *base.get(b"ggml_backend_buffer_free")?,
                    set: *base.get(b"ggml_backend_tensor_set")?,
                    get: *base.get(b"ggml_backend_tensor_get")?,
                    run: *base.get(b"ggml_backend_graph_compute")?,
                    _libraries: [base, cpu],
                })
            }
        }
    }

    /// A GPU opened by ggml.
    struct Gpu {
        device: P,
        backend: P,
        _library: Library,
    }

    impl Gpu {
        /// `id` as in forja: `cuda:0` or `gpu:1`.
        fn open(ggml: &Ggml, dir: &Path, id: &str) -> Result<Gpu, Box<dyn std::error::Error>> {
            let (kind, index) = id.split_once(':').ok_or("the device needs a number")?;
            let name = match kind {
                "cuda" => "ggml-cuda",
                "gpu" => "ggml-vulkan",
                "hip" => "ggml-hip",
                _ => return Err("ggml is compared on cpu, cuda:N, gpu:N and hip:N".into()),
            };
            // SAFETY: the signatures are those of ggml-backend.h.
            unsafe {
                let library = load(dir, name)?;
                let registry = library.get::<unsafe extern "C" fn() -> P>(b"ggml_backend_init")?();
                let index: usize = index.parse()?;
                if registry.is_null() || index >= (ggml.device_count)(registry) {
                    return Err(format!("no device {index} in {name}").into());
                }
                let device = (ggml.get_device)(registry, index);
                let about = CStr::from_ptr((ggml.describe)(device)).to_string_lossy().into_owned();
                println!("ggml on {about}");
                let backend = (ggml.open_device)(device, std::ptr::null());
                if backend.is_null() {
                    return Err("ggml failed to open device".into());
                }
                Ok(Gpu {
                    device,
                    backend,
                    _library: library,
                })
            }
        }
    }

    /// Each type with its number in ggml.
    const TYPES: [(DType, c_int); 25] = [
        (DType::F32, 0),
        (DType::F16, 1),
        (DType::BF16, 30),
        (DType::Q8_0, 8),
        (DType::Q4_0, 2),
        (DType::Q4_1, 3),
        (DType::Q5_0, 6),
        (DType::Q5_1, 7),
        (DType::Q4K, 12),
        (DType::Q5K, 13),
        (DType::Q6K, 14),
        (DType::Q2K, 10),
        (DType::Q3K, 11),
        (DType::IQ4_NL, 20),
        (DType::IQ4_XS, 23),
        (DType::MXFP4, 39),
        (DType::TQ1_0, 34),
        (DType::TQ2_0, 35),
        (DType::IQ1_S, 19),
        (DType::IQ1_M, 29),
        (DType::IQ2_XXS, 16),
        (DType::IQ2_XS, 17),
        (DType::IQ2_S, 22),
        (DType::IQ3_XXS, 18),
        (DType::IQ3_S, 21),
    ];

    /// Seconds the process has computed, on all its threads.
    #[cfg(unix)]
    fn cpu_seconds() -> f64 {
        let mut t = libc::timespec {
            tv_sec: 0,
            tv_nsec: 0,
        };
        // SAFETY: `t` is valid.
        unsafe { libc::clock_gettime(libc::CLOCK_PROCESS_CPUTIME_ID, &mut t) };
        t.tv_sec as f64 + t.tv_nsec as f64 * 1e-9
    }

    /// Seconds of all processors in use, since the machine started.
    #[cfg(unix)]
    fn busy_seconds() -> f64 {
        let stat = std::fs::read_to_string("/proc/stat").unwrap_or_default();
        let line = stat.lines().next().unwrap_or_default();
        let ticks = line
            .split_whitespace()
            .skip(1)
            .map(|v| v.parse::<f64>().unwrap_or(0.0));
        let used = ticks
            .enumerate()
            .filter(|(i, _)| matches!(i, 0 | 1 | 2 | 5 | 6 | 7));
        used.map(|(_, v)| v).sum::<f64>() / 100.0
    }

    /// Runs `f` until others use fewer than `quiet` cores while it runs, or `patience` ends.
    #[cfg(unix)]
    fn undisturbed(
        quiet: f64,
        patience: Instant,
        times: &mut Vec<f64>,
        f: &mut dyn FnMut(&mut Vec<f64>),
    ) {
        loop {
            let (start, all, own) = (Instant::now(), busy_seconds(), cpu_seconds());
            let mut now = Vec::new();
            f(&mut now);
            let others = busy_seconds() - all - (cpu_seconds() - own);
            if others / start.elapsed().as_secs_f64() <= quiet || Instant::now() > patience {
                return times.append(&mut now);
            }
            std::thread::sleep(Duration::from_millis(200));
        }
    }

    #[cfg(windows)]
    fn undisturbed(_: f64, _: Instant, times: &mut Vec<f64>, f: &mut dyn FnMut(&mut Vec<f64>)) {
        f(times);
    }

    /// Milliseconds of each of the calls that fit in 60 ms, 3 at least, after 3 that do not count.
    fn burst(cpu: bool, times: &mut Vec<f64>, mut f: impl FnMut()) {
        // The idle threads of the other side may still be looking for work.
        std::thread::sleep(Duration::from_millis(20));
        (0..3).for_each(|_| f());
        let start = Instant::now();
        let mut runs = 0;
        while runs < 3 || start.elapsed() < Duration::from_millis(60) {
            let wall = Instant::now();
            #[cfg(unix)]
            let cycles = cpu_seconds();
            f();
            let passed = wall.elapsed().as_secs_f64();
            #[cfg(unix)]
            let passed = if cpu { cpu_seconds() - cycles } else { passed };
            #[cfg(windows)]
            debug_assert!(!cpu);
            times.push(1e3 * passed);
            runs += 1;
        }
    }

    pub fn main() -> Result<(), Box<dyn std::error::Error>> {
        let args: Vec<String> = std::env::args().skip(1).collect();
        if args.iter().any(|a| a == "--list") {
            for device in Device::list() {
                println!("{} {}", device.id, device.name);
            }
            return Ok(());
        }
        let dir = args
            .first()
            .ok_or("the folder of a llama.cpp release is missing")?;
        let option = |name: &str, default: &str| {
            let at = args.iter().position(|a| a == name);
            at.and_then(|i| args.get(i + 1))
                .map_or(default.to_string(), |v| v.clone())
        };
        let number = |name: &str, default: &str| option(name, default).parse::<usize>();
        let (k, n) = (number("--k", "4096")?, number("--n", "4096")?);
        let (threads, rounds) = (number("--threads", "10")?, number("--rounds", "5")?);
        let layers = number("--layers", "1")?;
        let patience = number("--patience", "300")? as u64;
        if cfg!(windows) && args.iter().any(|a| a == "--quiet" || a == "--cpu") {
            return Err("--quiet and --cpu require Linux".into());
        }
        let quiet: f64 = option("--quiet", "1000").parse()?;
        let cpu = args.iter().any(|a| a == "--cpu");
        let chain = args.iter().any(|a| a == "--chain");
        if chain && n != k {
            return Err("a chain needs square weights".into());
        }
        let rows: Vec<usize> = option("--rows", "1,16,256")
            .split(',')
            .map(str::parse)
            .collect::<Result<_, _>>()?;
        let types = option("--types", "");
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build_global()?;

        let ggml = Ggml::open(Path::new(dir))?;
        let id = option("--device", "cpu");
        let d = Device::open(&id)?;
        let ggml_id = option("--ggml-device", &id);
        if id.split(':').next() != ggml_id.split(':').next() {
            return Err("--ggml-device must use the same backend as --device".into());
        }
        let gpu = match &*ggml_id {
            "cpu" => None,
            id => Some(Gpu::open(&ggml, Path::new(dir), id)?),
        };
        let tf32 = args.iter().any(|a| a == "--tf32");
        if tf32 && !d.set_tf32(true) {
            return Err("this device has no TF32".into());
        }
        println!("forja on {}{}", d.name(), if tf32 { ", TF32" } else { "" });
        let mut rng = Rng::new(0);
        // Of this size, a chain neither grows nor vanishes.
        let w = Tensor::randn(&[n, k], &mut rng, &d) * (k as f32).sqrt().recip();
        println!("{n}x{k} weights, {threads} threads: ms of forja / ggml, best (and median)");
        for (dtype, number) in TYPES {
            if !types.is_empty() && !types.split(',').any(|t| t == format!("{dtype:?}")) {
                continue;
            }
            let w = if dtype.is_grid() {
                w.quantize(dtype, Some(&vec![1.0; k]))
            } else {
                w.to_dtype(dtype)
            };
            let bytes = w.to_bytes();
            let copy = |_| Tensor::from_bytes(&bytes, &[n, k], dtype, &d);
            let ws: Vec<Tensor> = (0..layers).map(copy).collect();
            let forward = |x: &Tensor| {
                let mut y = x.clone();
                for w in &ws {
                    y = if chain { y.matmul_t(w) } else { x.matmul_t(w) };
                }
                y
            };
            let mut line = format!("{:8}", format!("{dtype:?}"));
            for &m in &rows {
                let x = Tensor::randn(&[m, k], &mut rng, &d);
                let values = x.to_vec();
                let (mut ours, mut theirs) = (Vec::new(), Vec::new());
                let mut result = vec![0.0f32; m * n];
                // SAFETY: the tensors have the sizes of what is copied into and out of them.
                unsafe {
                    let size = layers * (bytes.len() + 4 * m * n + 4096) + 4 * m * k + (16 << 20);
                    let c = (ggml.init)(Init {
                        size,
                        buffer: std::ptr::null_mut(),
                        no_alloc: gpu.is_some(),
                    });
                    let tx = (ggml.new_2d)(c, 0, k as i64, m as i64);
                    let graph = (ggml.new_graph)(c);
                    let mut y = tx;
                    let mut inputs = vec![(tx, bytemuck::cast_slice(&values))];
                    for _ in 0..layers {
                        let tw = (ggml.new_2d)(c, number, k as i64, n as i64);
                        inputs.push((tw, &bytes[..]));
                        y = (ggml.mul_mat)(c, tw, if chain { y } else { tx });
                        (ggml.expand)(graph, y);
                    }
                    if let Some(gpu) = &gpu
                        && !(ggml.supports)(gpu.device, y)
                    {
                        (ggml.free)(c);
                        line += &format!(" | {m} rows: not in ggml");
                        continue;
                    }
                    let memory = gpu.as_ref().map(|gpu| (ggml.allocate)(c, gpu.backend));
                    for (to, from) in inputs {
                        match gpu {
                            Some(_) => (ggml.set)(to, from.as_ptr().cast(), 0, from.len()),
                            None => std::ptr::copy_nonoverlapping(from.as_ptr(), (ggml.data)(to).cast(), from.len()),
                        }
                    }
                    let mut plan = (ggml.plan)(graph, threads as c_int, std::ptr::null_mut());
                    let mut work = vec![0u64; plan.work_size.div_ceil(8) + 8];
                    plan.work = work.as_mut_ptr().cast();
                    let patience = Instant::now() + Duration::from_secs(patience);
                    for _ in 0..rounds {
                        undisturbed(quiet, patience, &mut ours, &mut |times| {
                            burst(cpu, times, || {
                                std::hint::black_box(forward(&x));
                                if gpu.is_some() {
                                    d.sync().unwrap();
                                }
                            })
                        });
                        undisturbed(quiet, patience, &mut theirs, &mut |times| {
                            burst(cpu, times, || {
                                let failed = match &gpu {
                                    Some(gpu) => (ggml.run)(gpu.backend, graph),
                                    None => (ggml.compute)(graph, &mut plan),
                                };
                                assert_eq!(failed, 0);
                            })
                        });
                    }
                    let late = if Instant::now() > patience {
                        " (disturbed)"
                    } else {
                        ""
                    };
                    line += late;
                    match memory {
                        Some(memory) => {
                            (ggml.get)(y, result.as_mut_ptr().cast(), 0, 4 * m * n);
                            (ggml.release)(memory);
                        }
                        None => {
                            let y = (ggml.data)(y).cast::<f32>();
                            result.copy_from_slice(std::slice::from_raw_parts(y, m * n));
                        }
                    }
                    (ggml.free)(c);
                }
                let got = forward(&x).to_vec();
                let max = result.iter().fold(0.0f32, |m, v| m.max(v.abs()));
                let error = got
                    .iter()
                    .zip(&result)
                    .fold(0.0f32, |m, (a, b)| m.max((a - b).abs()))
                    / max;
                let best = |t: &mut Vec<f64>| {
                    t.sort_by(f64::total_cmp);
                    (t[0] / layers as f64, t[t.len() / 2] / layers as f64)
                };
                let ((a, am), (b, bm)) = (best(&mut ours), best(&mut theirs));
                line += &format!(
                    " | {m} rows: {a:.3} / {b:.3} = {:.2} ({am:.3} / {bm:.3} = {:.2}), differ {error:.0e}",
                    a / b,
                    am / bm
                );
            }
            println!("{line}");
        }
        Ok(())
    }
}

#[cfg(all(any(target_os = "linux", windows), target_arch = "x86_64"))]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    compare::main()
}

#[cfg(not(all(any(target_os = "linux", windows), target_arch = "x86_64")))]
fn main() {
    eprintln!("this example loads the libraries of llama.cpp for Linux or Windows on x86-64");
}
