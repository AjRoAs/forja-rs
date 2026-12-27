//! Times every operation by itself at the sizes of an ordinary network; `scripts/bench_every_op.py` is the
//! same for PyTorch. Usage: FORJA_FUSION=off cargo run --release --example ops -- <device> [--tf32] [--first] [filter]...
//! Prints `name<TAB>milliseconds`, the best of up to 15 runs, or with `--first` the first one, which also compiles.
//! `--rest=SECONDS` waits before the runs that count: an integrated GPU slows down when it is hot, so two programs
//! only compare after the same rest.
//! `--sizes` prints how many elements each result has instead, to compare with the other program, and
//! `--values` also some of them, for the scripts that check other libraries (`scripts/ops_common.py`). Those draw the
//! same inputs, so a tensor added here changes the ones after it with the same generator.

use forja::{ConvOptions, DType, Device, PoolOptions, Rng, ScatterReduce, Tensor, nn, no_grad};
use std::time::Instant;

#[path = "ops/more.rs"]
mod more;

struct Bench {
    filter: Vec<String>,
    first: bool,
    sizes: bool,
    values: bool,
    rest: f64,
}

impl Bench {
    fn wants(&self, name: &str) -> bool {
        self.filter.is_empty() || self.filter.iter().any(|f| name.starts_with(f.as_str()))
    }
    /// Whether some row that starts with one of these may be wanted.
    fn family(&self, names: &[&str]) -> bool {
        self.filter.is_empty()
            || (self.filter.iter()).any(|f| {
                names
                    .iter()
                    .any(|n| f.starts_with(n) || n.starts_with(f.as_str()))
            })
    }
    fn run(&self, name: &str, f: impl Fn() -> Tensor) {
        if !self.wants(name) {
            return;
        }
        if self.values {
            let shown = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| values(&f())));
            return println!("{name}\t{}", shown.unwrap_or("nan".into()));
        }
        let once = || {
            let start = Instant::now();
            let y = f();
            y.reshape(&[y.len()])
                .narrow(0, 0, 1)
                .to_dtype(DType::F32)
                .item();
            start.elapsed().as_secs_f64() * 1e3
        };
        let work = || {
            if self.sizes {
                return f().len() as f64;
            }
            let first = once();
            if self.first {
                return first;
            }
            once();
            std::thread::sleep(std::time::Duration::from_secs_f64(self.rest));
            let (begin, mut best) = (Instant::now(), f64::MAX);
            for i in 0..15 {
                best = best.min(once());
                if i >= 2 && begin.elapsed().as_secs_f64() > 1.5 {
                    break;
                }
            }
            best
        };
        match std::panic::catch_unwind(std::panic::AssertUnwindSafe(work)) {
            Ok(ms) => println!("{name}\t{ms:.4}"),
            Err(_) => println!("{name}\tnan"),
        }
    }
}

/// The number of elements, the mean, the mean without signs, and 64 elements spread over all of them.
fn values(y: &Tensor) -> String {
    let v = y.to_dtype(DType::F32).to_vec();
    let mean = |f: fn(f64) -> f64| v.iter().map(|&a| f(a as f64)).sum::<f64>() / v.len() as f64;
    let mut out = format!("{} {:e} {:e}", v.len(), mean(|a| a), mean(f64::abs));
    for k in 0..64.min(v.len()) {
        out += &format!(" {:e}", v[k * 2_654_435_761 % v.len()]);
    }
    out
}

fn main() -> Result<(), forja::Error> {
    let (flags, args): (Vec<String>, Vec<String>) =
        std::env::args().skip(1).partition(|a| a.starts_with("--"));
    let mut args = args.into_iter();
    let d = Device::open(&args.next().unwrap_or("cpu".into()))?;
    let flag = |name: &str| flags.iter().any(|f| f == name);
    if flag("--tf32") && !d.set_tf32(true) {
        eprintln!("{} has no TF32", d.name());
    }
    let b = Bench {
        filter: args.collect(),
        first: flag("--first"),
        sizes: flag("--sizes"),
        values: flag("--values"),
        rest: (flags.iter().find_map(|f| f.strip_prefix("--rest=")))
            .map_or(0.0, |s| s.parse().expect("--rest=SECONDS")),
    };
    eprintln!("{}", d.name());
    let r = |shape: &[usize], rng: &mut Rng| Tensor::randn(shape, rng, &d);
    let ids = |n: usize, m: usize, shape: &[usize]| {
        Tensor::from_i32((0..n).map(|i| (i * 7919 % m) as i32).collect(), shape, &d)
    };
    let gradient = |x: &Tensor, y: Tensor| y.sum().backward_to(&[x]).get(x).unwrap().clone();

    // A family makes its tensors only when the filter wants one of its rows.
    no_grad(|| {
        if !b.family(&[
            "0", "elem", "act", "type", "reduce", "scan", "norm", "move", "index", "sort", "random",
        ]) {
            return;
        }
        let rng = &mut Rng::new(11);
        let one = r(&[1], rng);
        b.run("0 read back only", || one.clone());

        // 16.8 million elements: the activations of 16 sequences of 1024 by 1024 channels.
        let (x, y) = (r(&[16, 1024, 1024], rng), r(&[16, 1024, 1024], rng));
        let (pos, row) = (x.abs() + 0.1, r(&[1024], rng));
        b.run("elem add", || &x + &y);
        b.run("elem mul", || &x * &y);
        b.run("elem div", || &x / &pos);
        b.run("elem add broadcast row", || &x + &row);
        b.run("elem add scalar", || &x + 1.5);
        b.run("elem maximum", || x.maximum(&y));
        b.run("elem pow tensor", || pos.pow(&y));
        b.run("elem greater", || x.gt(&y));
        let mask = x.gt(0.0);
        b.run("elem where", || Tensor::where_(&mask, &x, &y));
        b.run("elem masked_fill", || x.masked_fill(&mask, 0.0));
        b.run("elem clamp", || x.clamp(-1.0, 1.0));
        b.run("elem exp", || x.exp());
        b.run("elem log", || pos.ln());
        b.run("elem sqrt", || pos.sqrt());
        b.run("elem reciprocal", || pos.recip());
        b.run("elem sin", || x.sin());
        b.run("elem erf", || x.erf());
        b.run("elem powf 2.5", || pos.powf(2.5));
        b.run("act relu", || x.relu());
        b.run("act gelu", || x.gelu_erf());
        b.run("act gelu tanh", || x.gelu());
        b.run("act silu", || x.silu());
        b.run("act sigmoid", || x.sigmoid());
        b.run("act tanh", || x.tanh());
        b.run("act softplus", || x.softplus());
        b.run("act leaky_relu", || x.leaky_relu(0.1));
        b.run("act elu", || x.elu(1.0));
        b.run("act mish", || x.mish());
        b.run("act hard_swish", || x.hard_swish());
        b.run("type f32 to f16", || x.to_dtype(DType::F16));
        let half = x.to_dtype(DType::F16);
        b.run("type f16 to f32", || half.to_dtype(DType::F32));
        b.run("type f32 to i32", || x.to_dtype(DType::I32));

        b.run("reduce sum all", || x.sum());
        b.run("reduce sum last axis", || x.sum_axis(-1));
        b.run("reduce sum first axis", || x.sum_axis(0));
        b.run("reduce mean middle axis", || x.mean_axis(1));
        b.run("reduce max last axis", || x.max_axis(-1));
        b.run("reduce argmax last axis", || x.argmax_axis(-1));
        b.run("reduce var last axis", || x.var(-1, 1));
        b.run("reduce prod last axis", || x.prod_axis(-1));
        b.run("reduce norm L2 last axis", || x.vector_norm(2.0, &[-1]));
        b.run("reduce logsumexp last axis", || x.logsumexp_axis(-1));
        b.run("scan cumsum last axis", || x.cumsum(-1, false, false));
        let line = x.reshape(&[1 << 24]);
        b.run("scan cumsum 16.8M", || line.cumsum(0, false, false));

        b.run("norm softmax", || x.softmax(-1));
        b.run("norm log_softmax", || x.log_softmax(-1));
        let (w, s) = (r(&[1024], rng), r(&[1024], rng));
        b.run("norm layer_norm", || {
            nn::layer_norm_scaled(&x, 1e-5, &w, Some(&s))
        });
        b.run("norm rms_norm", || x.rms_norm(&w, 1e-6));

        b.run("move transpose", || x.transpose(1, 2) + 0.0);
        b.run("move concat", || Tensor::cat(&[&x, &y], 1));
        b.run("move pad", || x.pad(&[(0, 0), (8, 8), (8, 8)]));
        b.run("move roll", || x.roll(&[3], &[1]));
        b.run("move flip", || x.flip(&[1]));
        b.run("move triu", || x.triu(0));
        b.run("move repeat", || x.repeat(&[2, 1, 1]));
        let at = ids(1 << 24, 1024, &[16, 1024, 1024]);
        b.run("index gather", || x.take_along_axis(1, &at));
        b.run("index scatter_add", || {
            x.scatter_along_axis(1, &at, &y, true)
        });
        b.run("index scatter amax", || {
            x.scatter_reduce(1, &at, &y, ScatterReduce::Max, true)
        });
        let table = r(&[32000, 1024], rng);
        let tokens = ids(16384, 32000, &[16, 1024]);
        b.run("index embedding", || table.take_axis(0, &tokens));
        b.run("index nonzero", || mask.nonzero()[0].clone());
        b.run("sort sort last axis", || x.sort(-1, false).0);
        b.run("sort topk 50", || x.topk(50, -1, true).0);
        let flat = r(&[4_000_000], rng);
        b.run("sort sort 4M", || flat.sort(0, false).0);
        b.run("random normal", || {
            Tensor::randn(&[16, 1024, 1024], &mut Rng::new(1), &d)
        });
        b.run("random seeded uniform", || {
            Tensor::uniform_seeded(&[16, 1024, 1024], 1, &d)
        });
        b.run("random seeded normal", || {
            Tensor::normal_seeded(&[16, 1024, 1024], 1, &d)
        });
        b.run("random uniform", || {
            Tensor::uniform(&[16, 1024, 1024], 0.0, 1.0, &mut Rng::new(1), &d)
        });
        b.run("random bernoulli", || {
            Tensor::bernoulli(&[16, 1024, 1024], 0.5, &mut Rng::new(1), &d)
        });
    });

    no_grad(|| {
        if !b.family(&["matmul", "attention"]) {
            return;
        }
        let rng = &mut Rng::new(12);
        for n in [1024, 2048, 4096] {
            if !b.family(&[&format!("matmul {n}"), &format!("matmul f16 {n}")]) {
                continue;
            }
            let (p, q) = (r(&[n, n], rng), r(&[n, n], rng));
            b.run(&format!("matmul {n}"), || p.matmul(&q));
            if n < 4096 {
                let (p, q) = (p.to_dtype(DType::F16), q.to_dtype(DType::F16));
                b.run(&format!("matmul f16 {n}"), || p.matmul(&q));
            }
        }
        if b.family(&["matmul linear", "matmul f16 linear"]) {
            let (x, w) = (r(&[16, 1024, 1024], rng), r(&[1024, 4096], rng));
            b.run("matmul linear 16x1024, 1024 to 4096", || x.matmul(&w));
            let (xh, wh) = (x.to_dtype(DType::F16), w.to_dtype(DType::F16));
            b.run("matmul f16 linear 16x1024, 1024 to 4096", || xh.matmul(&wh));
        }
        if b.family(&["matmul matrix"]) {
            let (p, q) = (r(&[4096, 4096], rng), r(&[4096, 1], rng));
            b.run("matmul matrix by vector 4096", || p.matmul(&q));
        }
        if b.family(&["matmul batch"]) {
            let (p, q) = (r(&[4096, 64, 64], rng), r(&[4096, 64, 64], rng));
            b.run("matmul batch 4096 of 64", || p.matmul(&q));
        }
        if b.family(&["matmul scores", "attention"]) {
            let q = r(&[8, 16, 1024, 64], rng);
            let (k, v) = (r(&[8, 16, 1024, 64], rng), r(&[8, 16, 1024, 64], rng));
            let kt = k.transpose(-1, -2) + 0.0;
            b.run("matmul scores 8x16 heads, 1024", || q.matmul(&kt));
            b.run("attention 8x16 heads, 1024", || {
                nn::attention(&q, &k, &v, None, false, None)
            });
            b.run("attention causal 8x16 heads, 1024", || {
                nn::attention(&q, &k, &v, None, true, None)
            });
        }
        if b.family(&["matmul dot"]) {
            let (a, c) = (r(&[1 << 24], rng), r(&[1 << 24], rng));
            b.run("matmul dot 16.8M", || a.dot(&c));
        }
    });

    let o = ConvOptions::default;
    let conv = [
        (
            "conv2d 3x3 2x320x64x64",
            vec![2, 320, 64, 64],
            vec![320, 320, 3, 3],
            o().padding(&[1, 1]),
        ),
        (
            "conv2d 3x3 1x512x128x128",
            vec![1, 512, 128, 128],
            vec![512, 512, 3, 3],
            o().padding(&[1, 1]),
        ),
        (
            "conv2d 3x3 stride 2 2x320x64x64",
            vec![2, 320, 64, 64],
            vec![320, 320, 3, 3],
            o().padding(&[1, 1]).stride(&[2, 2]),
        ),
        (
            "conv2d 1x1 16x256x56x56",
            vec![16, 256, 56, 56],
            vec![512, 256, 1, 1],
            o(),
        ),
        (
            "conv2d 7x7 stride 2 32x3x224x224",
            vec![32, 3, 224, 224],
            vec![64, 3, 7, 7],
            o().padding(&[3, 3]).stride(&[2, 2]),
        ),
        (
            "conv2d depthwise 7x7 16x384x56x56",
            vec![16, 384, 56, 56],
            vec![384, 1, 7, 7],
            o().padding(&[3, 3]).groups(384),
        ),
        (
            "conv2d dilated 3x3 8x256x64x64",
            vec![8, 256, 64, 64],
            vec![256, 256, 3, 3],
            o().padding(&[2, 2]).dilation(&[2, 2]),
        ),
        (
            "conv1d 3 8x512x3000",
            vec![8, 512, 3000],
            vec![512, 512, 3],
            o().padding(&[1]),
        ),
        (
            "conv3d 3x3x3 1x64x32x64x64",
            vec![1, 64, 32, 64, 64],
            vec![64, 64, 3, 3, 3],
            o().padding(&[1, 1, 1]),
        ),
    ];
    for (i, (name, x, w, o)) in conv.iter().enumerate() {
        if !b.family(&["conv", &format!("grad {name}")]) {
            continue;
        }
        let rng = &mut Rng::new(20 + i as u64);
        let (x, w) = (r(x, rng), r(w, rng));
        no_grad(|| {
            b.run(name, || x.conv(&w, o));
            let (x, w) = (x.to_dtype(DType::F16), w.to_dtype(DType::F16));
            b.run(&name.replacen(' ', " f16 ", 1), || x.conv(&w, o));
        });
        let (x, w) = (x.requires_grad(), w.requires_grad());
        b.run(&format!("grad {name}"), || {
            let g = x.conv(&w, o).sum().backward();
            // Both gradients have to be there, whatever is read.
            g.get(&w).unwrap().reshape(&[w.len()]).narrow(0, 0, 1)
                + g.get(&x).unwrap().reshape(&[x.len()]).narrow(0, 0, 1)
        });
    }
    no_grad(|| {
        if !b.family(&[
            "conv2d transposed",
            "pool",
            "norm",
            "resize",
            "move",
            "recurrent",
            "fft",
            "linalg",
        ]) {
            return;
        }
        let rng = &mut Rng::new(13);
        if b.family(&["conv2d transposed"]) {
            let (x, w) = (r(&[4, 256, 64, 64], rng), r(&[256, 128, 4, 4], rng));
            b.run("conv2d transposed 4x4 stride 2", || {
                x.conv_transpose(&w, &o().padding(&[1, 1]).stride(&[2, 2]))
            });
        }
        if b.family(&["pool", "norm", "resize", "move"]) {
            let x = r(&[16, 64, 224, 224], rng);
            let pool = |k: usize| PoolOptions {
                stride: vec![2, 2],
                ..PoolOptions::new(&[k, k])
            };
            b.run("pool max 2x2", || x.max_pool(&pool(2)));
            b.run("pool max 3x3 stride 2", || x.max_pool(&pool(3)));
            b.run("pool avg 2x2", || x.avg_pool(&pool(2)));
            b.run("pool global average", || x.adaptive_avg_pool(&[1, 1]));
            let (s, t) = (r(&[64], rng), r(&[64], rng));
            b.run("norm group_norm 32", || {
                nn::group_norm_scaled(&x, 32, 1e-5, &s, &t)
            });
            use forja::{Coordinates, Interpolation, Nearest, Resize};
            let twice = |m: Interpolation, c: Coordinates| {
                let o = Resize::new(m, c);
                x.resize_axes(&[(2, 448, None), (3, 448, None)], &o)
            };
            b.run("resize nearest x2", || {
                twice(
                    Interpolation::Nearest(Nearest::Floor),
                    Coordinates::Asymmetric,
                )
            });
            b.run("resize bilinear x2", || {
                twice(Interpolation::Linear, Coordinates::HalfPixel)
            });
            b.run("resize bicubic x2", || {
                twice(Interpolation::Cubic(-0.75), Coordinates::HalfPixel)
            });
            b.run("move pixel_shuffle", || x.pixel_shuffle(2) + 0.0);
            b.run("move permute NCHW to NHWC", || {
                x.permute(&[0, 2, 3, 1]) + 0.0
            });
        }

        if b.family(&["recurrent LSTM 2x512"]) {
            let lstm = nn::Lstm::new(512, 512, 2, true, rng, &d);
            let x = r(&[16, 256, 512], rng);
            b.run("recurrent LSTM 2x512 bidirectional", || lstm.run(&x).0);
        }
        if b.family(&["fft STFT"]) {
            let audio = r(&[8, 480_000], rng);
            let w = Tensor::hann_window(400, true, &d);
            b.run("fft STFT 8x30 s", || audio.stft(400, 160, Some(&w), true));
        }
        if b.family(&["fft complex 4096"]) {
            let z = r(&[4096, 1024, 2], rng);
            b.run("fft complex 4096x1024", || z.dft(1, None, false, false));
        }
        let a = r(&[1024, 1024], rng);
        let spd = &a.matmul(&a.transpose(-1, -2)) + &(Tensor::eye(1024, &d) * 1024.0);
        let v = r(&[1024, 1], rng);
        b.run("linalg cholesky 1024", || spd.cholesky(false).unwrap());
        b.run("linalg solve 1024", || spd.solve(&v).unwrap());
        b.run("linalg lu 1024", || a.lu().2);
        b.run("linalg qr 1024", || a.qr(true).0);
        let a = r(&[512, 512], rng);
        b.run("linalg svd 512", || a.svd().1);
    });

    no_grad(|| {
        for n in [64, 512, 1024, 2048, 4096] {
            let batch = if n == 64 { vec![256] } else { vec![] };
            let size = if n == 64 {
                "256x64".into()
            } else {
                n.to_string()
            };
            let wants = |op| b.wants(&format!("linalg {op} {size}"));
            // The original five cases above keep their inputs and position.
            let systems = n != 1024 && (wants("cholesky") || wants("solve"));
            if !(systems
                || wants("inverse")
                || wants("det")
                || (n != 1024 && (wants("lu") || wants("qr")))
                || (n != 512 && wants("svd")))
            {
                continue;
            }
            let rng = &mut Rng::new(n as u64);
            let a = r(&[&batch[..], &[n, n]].concat(), rng);
            if systems || wants("inverse") || wants("det") {
                let spd = &a.matmul(&a.transpose(-1, -2)) + &(Tensor::eye(n, &d) * n as f32);
                if systems {
                    let v = r(&[&batch[..], &[n, 1]].concat(), rng);
                    b.run(&format!("linalg cholesky {size}"), || {
                        spd.cholesky(false).unwrap()
                    });
                    b.run(&format!("linalg solve {size}"), || spd.solve(&v).unwrap());
                }
                b.run(&format!("linalg inverse {size}"), || spd.inverse().unwrap());
                if wants("det") {
                    // Center near identity to keep the determinant representable.
                    let near = &Tensor::eye(n, &d) + &(&a * (0.5 / n as f32));
                    b.run(&format!("linalg det {size}"), || near.det());
                }
            }
            if n != 1024 {
                b.run(&format!("linalg lu {size}"), || a.lu().2);
                b.run(&format!("linalg qr {size}"), || a.qr(true).0);
            }
            if n != 512 {
                b.run(&format!("linalg svd {size}"), || a.svd().1);
            }
        }
    });
    more::run(&b, &d);
    if !b.family(&["grad"]) {
        return Ok(());
    }
    let rng = &mut Rng::new(14);
    let x = r(&[16, 1024, 1024], rng).requires_grad();
    let w = r(&[1024, 1024], rng).requires_grad();
    b.run("grad linear 1024", || {
        let g = x.matmul(&w).sum().backward();
        g.get(&w).unwrap().reshape(&[w.len()]).narrow(0, 0, 1)
            + g.get(&x).unwrap().reshape(&[x.len()]).narrow(0, 0, 1)
    });
    b.run("grad gelu", || gradient(&x, x.gelu_erf()));
    b.run("grad softmax", || gradient(&x, x.softmax(-1).square()));
    let (s, t) = (r(&[1024], rng), r(&[1024], rng));
    b.run("grad layer_norm", || {
        gradient(&x, nn::layer_norm_scaled(&x, 1e-5, &s, Some(&t)).square())
    });
    if b.family(&["grad cross_entropy", "grad max_pool"]) {
        let logits = r(&[2048, 32000], rng).requires_grad();
        let y: Vec<u32> = (0..2048).map(|i| i * 7919 % 32000).collect();
        b.run("grad cross_entropy 2048x32000", || {
            logits
                .cross_entropy(&y)
                .backward()
                .get(&logits)
                .unwrap()
                .clone()
        });
        let img = r(&[16, 64, 112, 112], rng).requires_grad();
        b.run("grad max_pool 2x2", || gradient(&img, img.max_pool2d(2, 2)));
    }
    Ok(())
}
