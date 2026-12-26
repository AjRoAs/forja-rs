//! Operator checks that never block: the PyTorch cases of tests/, the ggml formats, and the
//! kernels those leave out, against the CPU.

use forja::nn::{Module, Param};
use forja::optim::clip_grad_norm_async;
use forja::{ConvOptions, DType, Device, Fusion, Rng, ScatterReduce, Tensor, io, nn, no_grad};
use std::collections::BTreeMap;

#[path = "../../tests/cases/loss.rs"]
mod loss;
#[path = "../../tests/cases/ops.rs"]
mod ops;
#[path = "../../tests/cases/parity.rs"]
mod parity;
#[path = "../../tests/cases/tensor.rs"]
mod tensor;
#[allow(dead_code)]
#[path = "../custom_kernel/swish.rs"]
mod swish;

const FORMATS: [(&str, DType); 24] = [
    ("q8_0", DType::Q8_0),
    ("q4_0", DType::Q4_0),
    ("q4_1", DType::Q4_1),
    ("q5_0", DType::Q5_0),
    ("q5_1", DType::Q5_1),
    ("q4_k", DType::Q4K),
    ("q5_k", DType::Q5K),
    ("q6_k", DType::Q6K),
    ("q2_k", DType::Q2K),
    ("q3_k", DType::Q3K),
    ("iq4_nl", DType::IQ4_NL),
    ("iq4_xs", DType::IQ4_XS),
    ("mxfp4", DType::MXFP4),
    ("tq1_0", DType::TQ1_0),
    ("tq2_0", DType::TQ2_0),
    ("iq1_s", DType::IQ1_S),
    ("iq1_m", DType::IQ1_M),
    ("iq2_xxs", DType::IQ2_XXS),
    ("iq2_xs", DType::IQ2_XS),
    ("iq2_s", DType::IQ2_S),
    ("iq3_xxs", DType::IQ3_XXS),
    ("iq3_s", DType::IQ3_S),
    ("f16", DType::F16),
    ("bf16", DType::BF16),
];

type Fixtures = BTreeMap<String, Tensor>;

/// Runs the checks from number `first` on. Calls `start` before each, since one that panics ends
/// the program, and `end` after it.
pub async fn run(
    dev: &Device,
    files: &[Vec<u8>; 5],
    first: usize,
    start: impl Fn(&str),
    mut end: impl FnMut(&str, Result<(), String>),
) -> forja::Result<()> {
    // So that every case also tests the shaders that fusion generates.
    dev.set_fusion(Fusion::Wait);
    let mut number = 0;
    let mut wanted = |name: &str| {
        number += 1;
        if number > first {
            start(name);
        }
        number > first
    };
    let sets = [("parity", parity::CASES), ("ops", ops::CASES), ("tensor", tensor::CASES), ("loss", loss::CASES)];
    for ((set, cases), file) in sets.into_iter().zip(files) {
        // Those of the losses are in `F64`.
        let narrow = |(n, t): (String, Tensor)| (n, if t.dtype() == DType::F64 { t.to_dtype(DType::F32) } else { t });
        let fx = io::from_bytes(file, dev)?.into_iter().map(narrow).collect();
        for (case, f) in cases {
            let name = format!("{set}/{case}");
            if wanted(&name) {
                end(&name, torch(&fx, case, f).await);
            }
        }
    }
    let fx = io::from_bytes(&files[4], &Device::cpu())?;
    for (format, dtype) in FORMATS {
        let name = format!("format/{format}");
        if wanted(&name) {
            end(&name, packed(&fx, format, dtype, dev).await);
        }
    }
    for (kernel, tolerance, f) in KERNELS {
        let name = format!("kernel/{kernel}");
        if wanted(&name) {
            end(&name, like_cpu(*tolerance, *f, dev).await);
        }
    }
    if wanted("operations that wait") {
        end("operations that wait", waiting(dev).await);
    }
    Ok(())
}

/// The `_async` operations that no PyTorch case covers, against the CPU.
async fn waiting(dev: &Device) -> Result<(), String> {
    let mut results = Vec::new();
    for d in [dev, &Device::cpu()] {
        let x = (&Tensor::randn(&[6, 32], &mut Rng::new(41), d) * 2.0).floor();
        let u = x.unique_async(true, None).await;
        let quantized = x.quantize_async(DType::Q4_0, None).await;
        let p = Param::new(&x);
        let mut grads = p.get().square().sum().backward();
        let params = [("p".to_string(), p.clone())];
        let norm = clip_grad_norm_async(&params, &mut grads, 0.5).await;
        let clipped = grads.get(&p.get()).unwrap().clone();
        let norm = Tensor::full(norm, &[1], d);
        results.push([u.values, u.inverse, u.counts, quantized.to_dtype(DType::F32), norm, clipped]);
    }
    for (i, (got, want)) in results[0].iter().zip(&results[1]).enumerate() {
        let got = got.to_device_async(&Device::cpu()).await;
        close(&format!("result {i}"), &got, want, 1e-6).await?;
    }
    Ok(())
}

/// Both NaN, or within `tolerance` of each other.
fn near(g: f32, w: f32, tolerance: f32) -> bool {
    g == w || (g.is_nan() && w.is_nan()) || (g - w).abs() <= tolerance
}

/// `tolerance` is relative to the largest finite value of `want`, or to 1.
async fn close(what: &str, got: &Tensor, want: &Tensor, tolerance: f32) -> Result<(), String> {
    if (got.shape(), got.dtype()) != (want.shape(), want.dtype()) {
        return Err(format!("{what} is {got:?}, not {want:?}"));
    }
    if !want.dtype().is_float() {
        let (g, w) = (got.to_vec_i32_async().await, want.to_vec_i32_async().await);
        return match g.iter().zip(&w).position(|(g, w)| g != w) {
            Some(i) => Err(format!("{what}[{i}] is {}, not {}", g[i], w[i])),
            None => Ok(()),
        };
    }
    let (g, w) = (got.to_vec_async().await, want.to_vec_async().await);
    let finite = w.iter().filter(|v| v.is_finite());
    let scale = finite.fold(1.0f32, |m, v| m.max(v.abs()));
    match g.iter().zip(&w).position(|(&g, &w)| !near(g, w, tolerance * scale)) {
        Some(i) => Err(format!("{what}[{i}] is {}, not {}", g[i], w[i])),
        None => Ok(()),
    }
}

/// A case with its gradients, to the tolerances of tests/torch_ops.rs.
async fn torch(fx: &Fixtures, name: &str, f: &fn(&[Tensor]) -> Tensor) -> Result<(), String> {
    let inputs = (0..).map_while(|i| fx.get(&format!("{name}.x{i}")));
    let xs: Vec<Tensor> = inputs.map(Tensor::requires_grad).collect();
    if xs.is_empty() {
        return Err("no fixture".into());
    }
    // What reads values to know how much to compute has a version that waits for them.
    let y = match name {
        "roi_align" | "roi_align_adaptive" => {
            let o = ops::roi(name == "roi_align_adaptive");
            xs[0].roi_align_async(&xs[1], &[1, 0, 1], &o).await
        }
        "mask_select" => xs[0].mask_select_async(&tensor::mask(xs[0].device())).await,
        "mask_scatter" => {
            let mask = tensor::mask(xs[0].device());
            xs[0].mask_scatter_async(&mask, &xs[1]).await
        }
        _ => match loss::Alignments::of(name, &xs[0]) {
            Some(alignments) => alignments.run_async().await,
            None => f(&xs),
        },
    };
    close("output", &y, &fx[&format!("{name}.y")], 1e-5).await?;
    let grads = (&y * &fx[&format!("{name}.w")]).sum().backward();
    for (i, x) in xs.iter().enumerate() {
        let zeros = Tensor::zeros(x.shape(), x.device());
        let got = grads.get(x).unwrap_or(&zeros);
        close(&format!("gradient {i}"), got, &fx[&format!("{name}.g{i}")], 2e-5).await?;
    }
    Ok(())
}

/// The values of ggml's bytes, exactly, and products with them.
async fn packed(fx: &Fixtures, name: &str, dtype: DType, dev: &Device) -> Result<(), String> {
    let cpu = Device::cpu();
    let (w, x) = (&fx["w"], &fx["x"]);
    let packed = Tensor::from_bytes(&fx[&format!("{name}.bytes")].to_bytes(), w.shape(), dtype, dev);
    let values = Tensor::from_vec(fx[&format!("{name}.values")].to_vec(), w.shape(), &cpu);
    close("values", &packed.to_dtype(DType::F32), &values.to_device(dev), 0.0).await?;
    // The CPU rounds the activations to 8 bits, as ggml does. GPUs do not.
    let tolerance = if *dev == cpu && dtype.is_quantized() { 1.5e-2 } else { 2e-6 };
    for rows in [1, 3, 17] {
        let x = x.narrow(0, 0, rows);
        let got = x.to_device(dev).matmul_t(&packed);
        let want = x.matmul_t(&values).to_device(dev);
        close(&format!("product of {rows} rows"), &got, &want, tolerance).await?;
    }
    Ok(())
}

async fn like_cpu(tolerance: f32, f: fn(&Device) -> Vec<Tensor>, dev: &Device) -> Result<(), String> {
    let cpu = Device::cpu();
    for (i, (got, want)) in f(dev).iter().zip(f(&cpu)).enumerate() {
        close(&format!("result {i}"), &got.to_device_async(&cpu).await, &want, tolerance).await?;
    }
    Ok(())
}

/// Every kind of number, exact in no type but `F32`.
fn floats(d: &Device) -> Tensor {
    let mut v = vec![0.0, -0.0, 1.0, -1.0, 65504.0, 65519.99, 65520.0, 3e9, -3e9, 1e-7, -6e-8, 1e38];
    v.extend([f32::INFINITY, f32::NEG_INFINITY, f32::NAN, 1.000_061, 1.000_183, 2049.0]);
    let mut rng = Rng::new(31);
    v.extend((0..301).map(|_| rng.normal() * 10f32.powi(rng.below(12) as i32 - 6)));
    let n = v.len();
    Tensor::from_vec(v, &[n], d)
}

fn integers(shape: &[usize], seed: u64, d: &Device) -> Tensor {
    let mut rng = Rng::new(seed);
    let n = shape.iter().product();
    let v = (0..n).map(|_| rng.next_u64() as i32 >> rng.below(31)).collect();
    Tensor::from_i32(v, shape, d)
}

type Kernel = (&'static str, f32, fn(&Device) -> Vec<Tensor>);

const KERNELS: &[Kernel] = &[
    ("casts from f32", 0.0, |d| {
        let x = floats(d);
        // WGSL leaves the integer of a NaN open.
        let number = Tensor::where_(&x.eq(&x), &x, &Tensor::zeros(&[1], d));
        let half = [DType::F16, DType::BF16, DType::Bool].map(|t| x.to_dtype(t));
        [&half[..], &[number.to_dtype(DType::I32)]].concat()
    }),
    ("casts from i32", 0.0, |d| {
        let x = integers(&[333], 32, d);
        [DType::U8, DType::Bool, DType::F32, DType::F16].map(|t| x.to_dtype(t)).into()
    }),
    // Both ways, for every type stored element by element.
    ("element types", 0.0, |d| {
        let (x, i) = (floats(d), integers(&[333], 36, d));
        let mut out = Vec::new();
        for t in DType::ALL.into_iter().filter(|t| !t.is_quantized()) {
            let (from, wide) = if t.is_float() || t.is_small_float() { (&x, DType::F32) } else { (&i, DType::I32) };
            let stored = from.to_dtype(t);
            out.extend([stored.to_dtype(wide), stored]);
            if t.is_small_float() {
                out.push(x.to_dtype_saturated(t));
            }
        }
        out
    }),
    ("integer arithmetic", 0.0, |d| {
        let (a, b) = (integers(&[7, 50], 33, d), integers(&[7, 50], 34, d));
        let column = b.narrow(1, 0, 1);
        let mut out = vec![a.neg(), a.abs(), a.maximum(&b), a.minimum(&column)];
        for b in [&b, &column] {
            out.extend([&a + b, &a - b, &a * b]);
            out.extend([a.eq(b), a.lt(b), a.le(b)]);
        }
        out.push(Tensor::where_(&a.lt(&b), &a, &b));
        out
    }),
    ("integer reductions", 0.0, |d| {
        let x = integers(&[3, 300, 2], 35, d);
        vec![x.sum_axis(1), x.max_axis(1), x.min_axis(1), x.prod_axis(1)]
    }),
    ("float comparisons", 0.0, |d| {
        let x = floats(d);
        let (y, zero) = (x.flip(&[0]), Tensor::zeros(&[1], d));
        vec![x.eq(&y), x.ne(&x), x.lt(&y), x.le(&y), x.lt(&zero), x.eq(&zero)]
    }),
    ("powers", 2e-6, |d| {
        let x = Tensor::from_vec(vec![-2.0, -2.0, -2.0, -1.5, 0.0, 0.0, 2.0, 3.0], &[8], d);
        let y = Tensor::from_vec(vec![2.0, 3.0, 0.5, -1.0, 0.0, 2.0, 0.5, -2.0], &[8], d);
        vec![x.pow(&y), x.pow(&y.narrow(0, 1, 1))]
    }),
    ("long softmax", 1e-5, |d| {
        let mut rng = Rng::new(13);
        let x = &Tensor::randn(&[5, 1001], &mut rng, d) * 4.0;
        let z = &Tensor::randn(&[4, 300, 3], &mut rng, d) * 4.0;
        vec![x.softmax(-1), x.log_softmax(1), z.softmax(1), z.log_softmax(1)]
    }),
    // Cut along the inner axis, transposed first, and batched.
    ("products", 1e-5, |d| {
        let mut rng = Rng::new(14);
        let mut randn = |shape: &[usize]| Tensor::randn(shape, &mut rng, d);
        vec![
            randn(&[9, 3001]).matmul(&randn(&[3001, 5])),
            randn(&[130, 800]).matmul_t(&randn(&[700, 800])),
            randn(&[5, 33, 65]).matmul(&randn(&[5, 65, 34])),
        ]
    }),
    ("convolutions", 1e-5, |d| {
        let mut rng = Rng::new(11);
        let cases = [
            ([3, 30, 37, 29], [7, 30, 3, 3], 1, 1),
            ([2, 5, 41, 33], [70, 5, 4, 2], 2, 0),
            ([1, 3, 20, 20], [130, 3, 5, 5], 3, 2),
            // Work items that share the rows of windows in the gradient of the kernel.
            ([2, 94, 49, 61], [254, 94, 3, 3], 2, 1),
        ];
        let mut out = Vec::new();
        for (xs, ws, stride, padding) in cases {
            let x = Tensor::randn(&xs, &mut rng, d).requires_grad();
            let w = Tensor::randn(&ws, &mut rng, d).requires_grad();
            let y = x.conv2d(&w, stride, padding);
            let grads = (&y * &Tensor::randn(y.shape(), &mut rng, d)).sum().backward();
            out.extend([y, grads.get(&x).unwrap().clone(), grads.get(&w).unwrap().clone()]);
        }
        out
    }),
    // One, a few and many filters in each group; strides of 2 on some axes; one kernel per channel.
    ("grouped convolutions", 1e-5, |d| {
        let mut rng = Rng::new(18);
        let cases: [(&[usize], &[usize], ConvOptions); 5] = [
            (&[2, 6, 122, 121], &[3, 2, 3, 3], ConvOptions::default().groups(3)),
            (&[2, 1, 250, 251], &[3, 1, 2, 2], ConvOptions::default()),
            (&[2, 18, 61, 58], &[27, 6, 3, 4], ConvOptions::default().groups(3).stride(&[2, 1]).padding(&[1, 2])),
            (&[2, 21, 900], &[13, 21, 3], ConvOptions::default().dilation(&[3])),
            (&[2, 40, 301], &[40, 1, 9], ConvOptions::default().groups(40).padding(&[4])),
        ];
        let mut out = Vec::new();
        for (xs, ws, o) in cases {
            let x = Tensor::randn(xs, &mut rng, d).requires_grad();
            let w = Tensor::randn(ws, &mut rng, d).requires_grad();
            let y = x.conv(&w, &o);
            let grads = (&y * &Tensor::randn(y.shape(), &mut rng, d)).sum().backward();
            out.extend([y, grads.get(&x).unwrap().clone(), grads.get(&w).unwrap().clone()]);
        }
        out
    }),
    ("pooling", 1e-6, |d| {
        let x = (&Tensor::randn(&[3, 5, 19, 22], &mut Rng::new(19), d) * 2.0).floor().requires_grad();
        let mut out = Vec::new();
        for (size, stride) in [(2, 2), (3, 1), (2, 3)] {
            let y = x.max_pool2d(size, stride);
            let grads = (&y * &Tensor::randn(y.shape(), &mut Rng::new(20), d)).sum().backward();
            out.extend([y, grads.get(&x).unwrap().clone()]);
        }
        out
    }),
    // Rows normalized by a work item, a workgroup and several, with and without scale and shift.
    ("normalization", 2e-5, |d| {
        let mut rng = Rng::new(21);
        let mut out = Vec::new();
        for n in [20, 300, 9000] {
            let x = &Tensor::randn(&[4, n], &mut rng, d) + 5.0;
            let [w, b] = [(); 2].map(|_| Tensor::randn(&[4], &mut rng, d));
            out.push(nn::group_norm(&x, 2, 1e-5));
            out.push(nn::group_norm_scaled(&x.reshape(&[1, 4, n]), 2, 1e-5, &w, &b));
            out.push(no_grad(|| nn::LayerNorm::without_bias(n, d).forward(&x)));
        }
        out
    }),
    // A workgroup for the whole sequence, and a dispatch per step.
    ("recurrent layers", 2e-5, |d| {
        let mut out = Vec::new();
        for hidden in [21, 90] {
            let mut rng = Rng::new(22);
            let layer = nn::Lstm::new(11, hidden, 1, true, &mut rng, d);
            let x = Tensor::randn(&[2, 9, 11], &mut rng, d);
            let (y, h, c) = no_grad(|| layer.run(&x));
            out.extend([y, h, c]);
            let mut randn = |shape: &[usize]| &Tensor::randn(shape, &mut rng, d) * 0.2;
            let (h, c) = (randn(&[2, hidden]), randn(&[2, hidden]));
            let (wi, wh, p) = (randn(&[4 * hidden, 11]), randn(&[4 * hidden, hidden]), randn(&[3 * hidden]));
            let (y, h, c) = nn::lstm_peephole(&x, (&h, &c), &wi, &wh, None, &p, true);
            out.extend([y, h, c]);
        }
        out
    }),
    ("packed products of many rows", 5e-6, |d| {
        let mut rng = Rng::new(15);
        let x = Tensor::randn(&[150, 777], &mut rng, d);
        let w = Tensor::randn(&[131, 777], &mut rng, d);
        [DType::F16, DType::BF16].map(|t| x.matmul_t(&w.to_dtype(t))).into()
    }),
    // Attention with few queries and with many, over a cache that is written in place.
    ("decoder operations", 1e-5, |d| {
        let mut rng = Rng::new(17);
        let mut out = Vec::new();
        for (dtype, tq) in [(DType::F32, 1), (DType::F16, 3), (DType::F32, 40), (DType::F16, 40)] {
            let mut randn = |shape: &[usize]| Tensor::randn(shape, &mut rng, d);
            let mut cache = nn::KvCache::with_dtype(dtype);
            cache.append(&randn(&[2, 2, 150, 64]), &randn(&[2, 2, 150, 64]));
            let (q, k, v) = (randn(&[2, 6, tq, 64]), randn(&[2, 2, tq, 64]), randn(&[2, 2, tq, 64]));
            out.push(cache.attention(&q, &k, &v, true, None));
        }
        let x = Tensor::randn(&[2, 3, 5, 100], &mut rng, d);
        out.push(x.rms_norm(&Tensor::randn(&[100], &mut rng, d), 1e-6));
        out.push(x.swiglu(&Tensor::randn(&[2, 3, 5, 100], &mut rng, d)));
        for interleaved in [false, true] {
            let mut rope = nn::Rope::new(64, 1e4);
            rope.interleaved = interleaved;
            let (cos, sin) = rope.tables(&[0, 1, 2, 70, 900], d);
            out.push(rope.rotate(&x, &cos, &sin));
        }
        out
    }),
    ("sorting", 0.0, |d| {
        // Many ties, both zeros, infinities and NaN.
        let x = Tensor::cat(&[&floats(d), &(&floats(d) * 4.0).floor().clamp(-9.0, 9.0)], 0);
        let n = x.len();
        let lines = Tensor::cat(&[&x, &x.flip(&[0]), &x], 0).reshape(&[3, n]);
        let mut out = Vec::new();
        for descending in [false, true] {
            out.push(x.sort(0, descending).1);
            out.push(lines.transpose(0, 1).sort(0, descending).1);
        }
        out.push(integers(&[5, 100], 37, d).sort(1, false).1);
        out
    }),
    ("scattering", 1e-5, |d| {
        let mut rng = Rng::new(38);
        let x = Tensor::randn(&[900], &mut rng, d).requires_grad();
        let s = Tensor::randn(&[5000], &mut rng, d).requires_grad();
        let w = Tensor::randn(&[900], &mut rng, d);
        let to = (0..5000).map(|_| rng.below(800) as i32).collect();
        let to = Tensor::from_i32(to, &[5000], d);
        let mut out = vec![x.scatter_along_axis(0, &to, &s, false)];
        for op in [ScatterReduce::Sum, ScatterReduce::Mean, ScatterReduce::Max, ScatterReduce::Min] {
            out.push(x.scatter_reduce(0, &to, &s, op, false));
        }
        let near_one = &(&s * 0.1) + 1.0;
        out.push(x.scatter_reduce(0, &to, &near_one, ScatterReduce::Prod, true));
        for y in out.clone() {
            let grads = (&y * &w).sum().backward();
            out.extend([&x, &s].map(|t| grads.get(t).unwrap().clone()));
        }
        out
    }),
    ("custom kernel", 1e-5, |d| {
        let x = Tensor::randn(&[10, 100], &mut Rng::new(16), d);
        let swish = std::sync::Arc::new(swish::Swish::new(1.702));
        let beta = [1.702f32.to_bits()];
        let ran = no_grad(|| Tensor::launch(&swish.kernel, &[&x], &beta, x.shape(), DType::F32));
        let own = Tensor::custom(swish, &[&x]);
        // A server only runs the kernels that it knows, and the composition takes its place.
        let served = d.name().contains(" at ws");
        assert!(ran.is_some() != served, "a kernel for this device");
        vec![ran.unwrap_or_else(|| own.clone()), own]
    }),
];
