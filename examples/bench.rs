//! Times single operations. Usage: cargo run --release --example bench -- [device]...

use forja::nn::{Checkpoint, Module, QuantLinear};
use forja::loss::{Ctc, Rnnt};
use forja::{BlockFormat, BlockWeight, ConvOptions, DType, Device, Rng, Tensor, nn};
use std::time::Instant;

/// Best of 7 in milliseconds after two warm-up runs. Reading one element back waits for the device.
fn time(f: impl Fn() -> Tensor) -> f64 {
    let run = || {
        let start = Instant::now();
        let y = f();
        y.reshape(&[y.len()]).narrow(0, 0, 1).item();
        start.elapsed().as_secs_f64() * 1e3
    };
    (0..2).for_each(|_| {
        run();
    });
    (0..7).map(|_| run()).fold(f64::MAX, f64::min)
}

/// Positions of extremes, the same shapes as `scripts/bench_ops.py --argmax`: the 10th percentile
/// of 200 runs, in microseconds, since single short runs say little.
fn argmax(d: &Device, rng: &mut Rng) {
    let short = |f: &dyn Fn() -> Tensor| {
        let mut all: Vec<f64> = (0..220)
            .map(|_| {
                let start = Instant::now();
                let y = f();
                y.reshape(&[y.len()]).narrow(0, 0, 1).item();
                start.elapsed().as_secs_f64() * 1e6
            })
            .skip(20)
            .collect();
        all.sort_by(f64::total_cmp);
        all[all.len() / 10]
    };
    let cases: [(&[usize], isize); 5] = [
        (&[128, 10], 1),
        (&[64, 1000], 1),
        (&[8, 32000], 1),
        (&[1, 4_000_000], 1),
        (&[1000, 256], 0),
    ];
    for (shape, axis) in cases {
        let x = Tensor::randn(shape, rng, d);
        let (best, position) = (short(&|| x.max_axis(axis)), short(&|| x.argmax_axis(axis)));
        println!("  argmax {shape:?} axis {axis}: {position:.1} us (max_axis {best:.1} us)");
    }
    let x = (Tensor::randn(&[128, 10], rng, d) * 100.0).to_dtype(DType::I32);
    let (best, position) = (short(&|| x.max_axis(1)), short(&|| x.argmax_axis(1)));
    println!("  argmax I32 [128, 10]: {position:.1} us (max_axis {best:.1} us)");
}

/// The phase-2 operations of speech models, at the sizes transcribe-rs runs them; the same shapes
/// as `scripts/bench_ops.py` for PyTorch.
fn speech(d: &Device, rng: &mut Rng) {
    let conv = |x: &[usize], w: &[usize], o: ConvOptions, rng: &mut Rng| {
        let (x, w) = (Tensor::randn(x, rng, d), Tensor::randn(w, rng, d));
        let fwd = time(|| x.conv(&w, &o));
        let (x, w) = (x.requires_grad(), w.requires_grad());
        let bwd = time(|| x.conv(&w, &o).sum().backward().get(&x).unwrap().clone());
        (fwd, bwd)
    };
    let cases = [
        ("depthwise 1024x1000, k 9 (Conformer)", [1, 1024, 1000], [1024, 1, 9], ConvOptions::default().padding(&[4]).groups(1024)),
        ("512x1000, k 3, dilation 3 (ECAPA)", [1, 512, 1000], [512, 512, 3], ConvOptions::default().padding(&[3]).dilation(&[3])),
        ("768x500, k 128, 16 groups (wav2vec2)", [1, 768, 500], [768, 48, 128], ConvOptions::default().padding(&[64]).groups(16)),
    ];
    for (name, x, w, o) in cases {
        let (fwd, bwd) = conv(&x, &w, o, rng);
        println!("  conv1d {name}: {fwd:.2} ms, with gradients {bwd:.2} ms");
    }
    for (shape, groups) in [([1, 512, 3200], 512), ([8, 256, 1000], 32)] {
        let x = Tensor::randn(&shape, rng, d);
        let (w, b) = (Tensor::randn(&[shape[1]], rng, d), Tensor::randn(&[shape[1]], rng, d));
        let ms = time(|| nn::group_norm_scaled(&x, groups, 1e-5, &w, &b));
        println!("  group_norm {shape:?}, {groups} groups: {ms:.2} ms");
    }
    let lstm = nn::Lstm::new(60, 128, 4, true, rng, d);
    let x = Tensor::randn(&[1, 589, 60], rng, d);
    // Inference, as PyTorch's side runs it: without gradients the cell may be fused.
    let ms = time(|| forja::no_grad(|| lstm.run(&x).0));
    println!("  LSTM 4 bidirectional layers of 128, 589 steps (pyannote): {ms:.2} ms");
    let audio = Tensor::randn(&[1, 480_000], rng, d);
    let window = Tensor::hann_window(400, true, d);
    let ms = time(|| audio.stft(400, 160, Some(&window), true));
    println!("  STFT of 30 s at 16 kHz, 400/160 (Whisper): {ms:.2} ms");
}

/// Layers of image models and softmax, the same shapes as `scripts/bench_ops.py --layers`.
fn layers(d: &Device, rng: &mut Rng) {
    let gradient = |x: &Tensor, y: Tensor| y.sum().backward().get(x).unwrap().clone();
    for n in [1024, 2048] {
        let (a, b) = (Tensor::randn(&[n, n], rng, d), Tensor::randn(&[n, n], rng, d));
        println!("  matmul {n}x{n}: {:.3} ms", time(|| a.matmul(&b)));
    }
    let convs = [([16, 32, 56, 56], 64, 3, 1, 1), ([2, 320, 64, 64], 320, 3, 1, 1), ([2, 320, 64, 64], 320, 3, 2, 1), ([2, 640, 32, 32], 1280, 1, 1, 0), ([1, 128, 512, 512], 128, 3, 1, 1), ([1, 512, 256, 256], 512, 3, 1, 1), ([2, 1280, 16, 16], 1280, 3, 1, 1)];
    for (shape, out, k, stride, padding) in convs {
        let (x, w) = (Tensor::randn(&shape, rng, d), Tensor::randn(&[out, shape[1], k, k], rng, d));
        let forward = time(|| x.conv2d(&w, stride, padding));
        let (x, w) = (x.requires_grad(), w.requires_grad());
        let both = time(|| gradient(&x, x.conv2d(&w, stride, padding)));
        println!("  conv2d {shape:?}, {out} {k}x{k}, stride {stride}: {forward:.3} ms, with gradients {both:.3} ms");
    }
    let x = Tensor::randn(&[16, 32, 56, 56], rng, d);
    for (k, s) in [(2, 2), (3, 2)] {
        let forward = time(|| x.max_pool2d(k, s));
        let x = x.detach().requires_grad();
        println!("  max_pool2d {k}x{k}, stride {s}: {forward:.3} ms, with gradient {:.3} ms", time(|| gradient(&x, x.max_pool2d(k, s))));
    }
    for (shape, groups) in [(vec![1, 512, 3200], 512), (vec![8, 256, 1000], 32), (vec![2, 320, 64, 64], 32), (vec![1, 128, 512, 512], 32)] {
        let x = Tensor::randn(&shape, rng, d);
        let (w, b) = (Tensor::randn(&[shape[1]], rng, d), Tensor::randn(&[shape[1]], rng, d));
        println!("  group_norm {shape:?}, {groups} groups: {:.3} ms", time(|| nn::group_norm_scaled(&x, groups, 1e-5, &w, &b)));
    }
    let (x, layer) = (Tensor::randn(&[2, 4096, 320], rng, d), nn::LayerNorm::new(320, d));
    println!("  layer_norm 2x4096x320: {:.3} ms", time(|| forja::no_grad(|| layer.forward(&x))));
    for shape in [vec![64, 256, 256], vec![16, 1024, 1024], vec![100_000, 10]] {
        let x = Tensor::randn(&shape, rng, d);
        println!("  softmax {shape:?}: {:.3} ms", time(|| x.softmax(-1)));
    }
    let x = Tensor::randn(&[4_000_000], rng, d);
    println!("  sum of 4M: {:.3} ms", time(|| &x + &x));
}

/// CTC and RNN-T from logits, with the gradient of these; the same shapes as `scripts/bench_ops.py`.
fn losses(d: &Device, rng: &mut Rng) {
    let labels = |batch: usize, count: usize, classes: usize| -> Vec<Vec<u32>> {
        let label = |i: usize| 1 + (i * 7919 % (classes - 1)) as u32;
        (0..batch).map(|b| (0..count).map(|k| label(b * count + k)).collect()).collect()
    };
    for [time_steps, batch, classes, count] in [[500, 16, 32, 100], [1500, 1, 32, 200], [250, 16, 5000, 50]] {
        let x = Tensor::randn(&[time_steps, batch, classes], rng, d).requires_grad();
        let (lengths, labels) = (vec![time_steps; batch], labels(batch, count, classes));
        let loss = || Ctc::default().forward(&x.log_softmax(2), &lengths, &labels);
        let ms = time(|| loss().backward().get(&x).unwrap().clone());
        println!("  CTC, {time_steps} steps, batch {batch}, {classes} classes, {count} labels: {ms:.2} ms");
    }
    for [batch, time_steps, count, classes] in [[8, 200, 40, 512], [4, 100, 20, 4096]] {
        let x = Tensor::randn(&[batch, time_steps, count + 1, classes], rng, d).requires_grad();
        let (lengths, labels) = (vec![time_steps; batch], labels(batch, count, classes));
        let ms = time(|| Rnnt::default().forward(&x, &lengths, &labels).backward().get(&x).unwrap().clone());
        println!("  RNN-T, {time_steps} steps, batch {batch}, {classes} classes, {count} labels: {ms:.2} ms");
    }
}

/// Fourier transforms, at the sizes of `scripts/bench_fft.py` for PyTorch.
fn fft(d: &Device, rng: &mut Rng) {
    for (count, n) in [(3000, 400), (3000, 512), (1, 1024), (1, 1 << 16), (1, 1 << 20), (1, 1_000_000), (1, 100_003)] {
        let (z, x) = (Tensor::randn(&[count, n, 2], rng, d), Tensor::randn(&[count, n, 1], rng, d));
        let half = x.dft(1, None, false, true);
        let c = time(|| z.dft(1, None, false, false));
        let r = time(|| x.dft(1, None, false, true));
        let i = time(|| half.dft(1, Some(n), true, true));
        println!("  {count} of {n}: fft {c:.3} rfft {r:.3} irfft {i:.3} ms");
    }
    let (audio, w) = (Tensor::randn(&[1, 480_000], rng, d), Tensor::hann_window(400, true, d));
    let s = forja::Stft { step: 160, ..forja::Stft::new(400) };
    let y = audio.stft_with(Some(&w), &s);
    let there = time(|| audio.stft_with(Some(&w), &s));
    let back = time(|| y.istft(Some(&w), &s, None));
    println!("  30 s at 16 kHz, 400/160 (Whisper): stft {there:.3} istft {back:.3} ms");
}

/// Factorizations and systems, at the sizes of `scripts/bench_linalg.py` for PyTorch.
fn linalg(d: &Device, rng: &mut Rng) {
    for (batch, n) in [(10_000, 4), (256, 64), (1, 512), (1, 1024), (1, 2048), (1, 4096)] {
        let a = Tensor::randn(&[batch, n, n], rng, d);
        let spd = &a.matmul(&a.transpose(-1, -2)) + &(Tensor::eye(n, d) * n as f32);
        let b = Tensor::randn(&[batch, n, 1], rng, d);
        let both = |(x, _): (Tensor, Tensor)| x;
        let mut line = format!("  {batch} of {n}x{n}:");
        let mut add = |name: &str, f: &dyn Fn() -> Tensor| line += &format!(" {name} {:.2}", time(f));
        add("lu", &|| a.lu().2);
        add("cholesky", &|| spd.cholesky(false).unwrap());
        add("solve", &|| spd.solve(&b).unwrap());
        add("det", &|| spd.det());
        if batch * n * n * n <= 1 << 33 {
            add("qr", &|| both(a.qr(true)));
        }
        if batch * n * n * n <= 1 << 30 {
            add("svd", &|| a.svd().1);
        }
        println!("{line} ms");
    }
}

/// Weights in block formats, at the sizes of `scripts/bench_blocks.py` for the libraries of each.
fn blocks(d: &Device, rng: &mut Rng) -> Result<(), forja::Error> {
    const SIZE: usize = 4096;
    let cpu = Device::cpu();
    let w = Tensor::randn(&[SIZE, SIZE], rng, &cpu);
    let report = |name: &str, mib: f64, f: &dyn Fn(&Tensor) -> Tensor, rng: &mut Rng| {
        let ms = [1, 4, 16, 256].map(|m| {
            let x = Tensor::randn(&[m, SIZE], rng, d);
            format!("{:.2}", time(|| f(&x)))
        });
        println!("  {name} ({mib:.1} MiB) by 1, 4, 16, 256 rows: {} ms", ms.join(", "));
    };
    let wide = w.to_device(d);
    report("F32", 64.0, &|x| x.matmul_t(&wide), rng);
    use BlockFormat::*;
    for format in [MXFP8_E4M3, MXFP8_E5M2, MXFP6_E3M2, MXFP6_E2M3, MXINT8, NVFP4, NF4, FP4] {
        let w = BlockWeight::quantize(&w, format)?.to_device(d);
        report(&format!("{format:?}"), w.bytes() as f64 / 1048576.0, &|x| w.product(x), rng);
    }
    // Random codes in groups of 128 with varying zeros, as a GPTQ file has them.
    let word = |rng: &mut Rng| (rng.uniform() * 65536.0) as i32 | ((rng.uniform() * 65536.0) as i32) << 16;
    let mut words = |n: usize| (0..n).map(|_| word(rng)).collect::<Vec<i32>>();
    let (codes, zeros) = (words(SIZE / 8 * SIZE), words(32 * SIZE / 8));
    let file = [
        ("w.qweight", Tensor::from_i32(codes, &[SIZE / 8, SIZE], &cpu)),
        ("w.qzeros", Tensor::from_i32(zeros, &[32, SIZE / 8], &cpu)),
        ("w.scales", Tensor::full(0.01, &[32, SIZE], &cpu)),
    ];
    let file = file.map(|(n, t)| (n.to_string(), t)).into();
    let layer = QuantLinear::load(&file, "w", Checkpoint::Gptq, d)?;
    report("GPTQ 4 bits", layer.weight.bytes() as f64 / 1048576.0, &|x| layer.forward(x), rng);
    Ok(())
}

fn main() -> Result<(), forja::Error> {
    // `--speech` times only the operations of speech models, `--blocks` only block weights,
    // `--losses` only CTC and RNN-T, `--layers` only layers of image models and softmax, and
    // `--linalg` and `--fft` only those.
    let args: Vec<String> = std::env::args().skip(1).collect();
    let only_speech = args.iter().any(|a| a == "--speech");
    let only_blocks = args.iter().any(|a| a == "--blocks");
    let only_losses = args.iter().any(|a| a == "--losses");
    let only_linalg = args.iter().any(|a| a == "--linalg");
    let only_fft = args.iter().any(|a| a == "--fft");
    let only_argmax = args.iter().any(|a| a == "--argmax");
    let only_layers = args.iter().any(|a| a == "--layers");
    let mut names: Vec<String> = args.into_iter().filter(|a| !a.starts_with("--")).collect();
    if names.is_empty() {
        names.push("cpu".into());
    }
    for name in names {
        let d = Device::open(&name)?;
        let mut rng = Rng::new(0);
        println!("{d:?}");
        if only_speech {
            speech(&d, &mut rng);
            continue;
        }
        if only_layers {
            layers(&d, &mut rng);
            continue;
        }
        if only_losses {
            losses(&d, &mut rng);
            continue;
        }
        if only_blocks {
            blocks(&d, &mut rng)?;
            continue;
        }
        if only_fft {
            fft(&d, &mut rng);
            continue;
        }
        if only_linalg {
            linalg(&d, &mut rng);
            continue;
        }
        if only_argmax {
            argmax(&d, &mut rng);
            continue;
        }
        for n in [256, 1024, 2048] {
            let (a, b) = (
                Tensor::randn(&[n, n], &mut rng, &d),
                Tensor::randn(&[n, n], &mut rng, &d),
            );
            let ms = time(|| a.matmul(&b));
            println!(
                "  matmul {n}x{n}: {ms:.2} ms, {:.0} GFLOP/s",
                2.0 * (n as f64).powi(3) / ms / 1e6
            );
        }
        let (a, b) = (
            Tensor::randn(&[25, 73728], &mut rng, &d),
            Tensor::randn(&[73728, 16], &mut rng, &d),
        );
        println!("  matmul 25x73728x16: {:.2} ms", time(|| a.matmul(&b)));
        let (a, b) = (
            Tensor::randn(&[4_000_000], &mut rng, &d),
            Tensor::randn(&[4_000_000], &mut rng, &d),
        );
        println!("  add 4M: {:.2} ms", time(|| &a + &b));
        println!("  exp 4M: {:.2} ms", time(|| a.exp()));
        let (x, w) = (
            Tensor::randn(&[16, 32, 56, 56], &mut rng, &d),
            Tensor::randn(&[64, 32, 3, 3], &mut rng, &d),
        );
        println!(
            "  conv2d 16x32x56x56, 64 3x3 filters: {:.2} ms",
            time(|| x.conv2d(&w, 1, 1))
        );
        let (x, w) = (x.requires_grad(), w.requires_grad());
        println!(
            "  conv2d with both gradients: {:.2} ms",
            time(|| x.conv2d(&w, 1, 1).sum().backward().get(&x).unwrap().clone())
        );
        println!(
            "  max_pool2d 2x2 with gradient: {:.2} ms",
            time(|| x.max_pool2d(2, 2).sum().backward().get(&x).unwrap().clone())
        );
        let x = Tensor::randn(&[64, 256, 256], &mut rng, &d);
        println!("  softmax 64x256x256: {:.2} ms", time(|| x.softmax(-1)));
        speech(&d, &mut rng);
        // A layer of a large model: one token at a time, and a prompt of 256.
        let w = Tensor::randn(&[4096, 4096], &mut rng, &d);
        for dtype in [
            DType::F32,
            DType::F16,
            DType::BF16,
            DType::Q8_0,
            DType::Q4_0,
            DType::Q4K,
            DType::Q5K,
            DType::Q6K,
            DType::Q2K,
            DType::Q3K,
            DType::IQ4_NL,
            DType::IQ4_XS,
            DType::MXFP4,
            DType::TQ1_0,
            DType::TQ2_0,
            DType::IQ1_S,
            DType::IQ1_M,
            DType::IQ2_XXS,
            DType::IQ2_XS,
            DType::IQ2_S,
            DType::IQ3_XXS,
            DType::IQ3_S,
        ] {
            let w = if dtype.is_grid() {
                w.quantize(dtype, Some(&[1.0; 4096]))
            } else {
                w.to_dtype(dtype)
            };
            let ms = [1, 4, 16, 32, 64, 256].map(|m| {
                let x = Tensor::randn(&[m, 4096], &mut rng, &d);
                format!("{:.2}", time(|| x.matmul_t(&w)))
            });
            let ms = ms.join(", ");
            println!("  4096x4096 {dtype:?} weights by 1, 4, 16, 32, 64, 256 rows: {ms} ms");
        }
    }
    Ok(())
}
