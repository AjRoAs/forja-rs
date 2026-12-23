//! Weights in block formats from outside GGUF, on the CPU and on every GPU, against the reference
//! library of each one. Fixtures from scripts/gen_block_fixtures.py.
#![cfg_attr(target_arch = "wasm32", allow(unused_imports))]

use forja::nn::{Checkpoint, Linear, Module, QuantLinear};
use forja::{BlockFormat, BlockWeight, DType, Device, Rng, Status, Tensor, io};
use std::collections::BTreeMap;
use std::sync::OnceLock;
#[cfg(target_arch = "wasm32")]
use wasm_bindgen_test::wasm_bindgen_test as test;

const FIXTURES: &[u8] = include_bytes!("data/blocks.safetensors");
const MX: [(&str, BlockFormat); 5] = [
    ("mxfp8_e4m3", BlockFormat::MXFP8_E4M3),
    ("mxfp8_e5m2", BlockFormat::MXFP8_E5M2),
    ("mxfp6_e3m2", BlockFormat::MXFP6_E3M2),
    ("mxfp6_e2m3", BlockFormat::MXFP6_E2M3),
    ("mxint8", BlockFormat::MXINT8),
];

type Tensors = BTreeMap<String, Tensor>;

fn fixtures() -> &'static Tensors {
    static ALL: OnceLock<Tensors> = OnceLock::new();
    ALL.get_or_init(|| io::from_bytes(FIXTURES, &Device::cpu()).unwrap())
}

/// A browser has no environment, so there the variable is read when the test is compiled.
fn test_devices() -> Option<String> {
    let fixed = option_env!("FORJA_TEST_DEVICES").filter(|_| cfg!(target_arch = "wasm32"));
    std::env::var("FORJA_TEST_DEVICES")
        .ok()
        .or(fixed.map(String::from))
}

fn devices() -> Vec<Device> {
    // FORJA_TEST_DEVICES=cuda:0,xdna limits a run to some devices, which must then exist.
    let ids: Vec<String> = match test_devices() {
        Some(only) => only.split(',').map(String::from).collect(),
        None => {
            let usable = Device::list()
                .into_iter()
                .filter(|d| d.status != Status::DetectedOnly);
            usable.map(|d| d.id).collect()
        }
    };
    let others = ids
        .iter()
        .filter(|id| *id != "cpu")
        .map(|id| Device::open(id).unwrap());
    std::iter::once(Device::cpu()).chain(others).collect()
}

/// NPUs round what they multiply to 16 bits.
fn limit(dev: &Device) -> f64 {
    if dev.name().contains("matrix products") {
        6e-3
    } else {
        1e-6
    }
}

/// Checks `got = x W^T + bias`, given as `want`, relative to the sum of the magnitudes added up for
/// each value: rows of `W` differ by 35 orders of magnitude.
fn check_product(what: &str, x: &Tensor, w: &[f32], got: &Tensor, want: &[f32], limit: f64) {
    let k = x.shape()[1];
    let (x, got) = (x.to_vec(), got.to_vec());
    let n = w.len() / k;
    assert_eq!(
        (got.len(), want.len()),
        (x.len() / k * n, x.len() / k * n),
        "{what}"
    );
    for (i, (g, t)) in got.iter().zip(want).enumerate() {
        let (x, w) = (&x[i / n * k..][..k], &w[i % n * k..][..k]);
        let size: f64 = x
            .iter()
            .zip(w)
            .map(|(x, w)| (*x as f64 * *w as f64).abs())
            .sum();
        let diff = (*g as f64 - *t as f64).abs();
        assert!(
            diff <= limit * (size + t.abs() as f64),
            "{what}, value {i}: {g}, not {t}"
        );
    }
}

/// Values equal to the reference's and products with every number of rows that takes its own path.
fn check(what: &str, on_cpu: &BlockWeight, x: &Tensor, values: &[f32], product: &[f32]) {
    let n = on_cpu.shape()[0];
    for dev in devices() {
        let what = format!("{what} on {dev:?}");
        let w = on_cpu.to_device(&dev);
        assert_eq!(w.dequantize().to_vec(), values, "{what}");
        assert_eq!(w.codes(), on_cpu.codes(), "{what}");
        assert_eq!(w.scale_bytes(), on_cpu.scale_bytes(), "{what}");
        for m in [1, 3, x.shape()[0]] {
            let x = x.narrow(0, 0, m);
            let y = w.product(&x.to_device(&dev));
            assert_eq!((y.shape(), y.dtype()), (&[m, n][..], DType::F32));
            check_product(
                &format!("{what} x{m}"),
                &x,
                values,
                &y,
                &product[..m * n],
                limit(&dev),
            );
        }
    }
}

#[test]
fn microscaling_matches_torchao_and_microxcaling() {
    let fx = fixtures();
    for (name, format) in MX {
        let w = BlockWeight::quantize(&fx["w"], format).unwrap();
        let values = fx[&format!("{name}.values")].to_vec();
        // torchao has no MXINT8.
        if let Some(codes) = fx.get(&format!("{name}.codes")) {
            let scales = fx[&format!("{name}.scales")].to_bytes();
            assert_eq!(w.scale_bytes().unwrap(), scales, "{name} scales");
            assert_eq!(w.codes(), codes.to_bytes(), "{name} codes");
            let read = BlockWeight::mx(
                format,
                w.shape(),
                &codes.to_bytes(),
                &scales,
                &Device::cpu(),
            );
            assert_eq!(read.unwrap().dequantize().to_vec(), values, "{name} read");
        }
        check(
            name,
            &w,
            &fx["x"],
            &values,
            &fx[&format!("{name}.product")].to_vec(),
        );
    }
}

#[test]
fn nvfp4_matches_torchao() {
    let fx = fixtures();
    let [packed, scales] = ["nvfp4.packed", "nvfp4.scales"].map(|n| fx[n].to_bytes());
    let (values, product) = (fx["nvfp4.values"].to_vec(), fx["nvfp4.product"].to_vec());
    let w = BlockWeight::quantize(&fx["w"].narrow(0, 0, 33), BlockFormat::NVFP4).unwrap();
    assert_eq!(w.scale_bytes().unwrap(), scales);
    let codes: Vec<u8> = packed.iter().flat_map(|b| [b & 15, b >> 4]).collect();
    assert_eq!(w.codes(), codes);
    check("nvfp4", &w, &fx["x"], &values, &product);
    let global = fx["nvfp4.global"].item();
    let read =
        BlockWeight::nvfp4_packed([33, 96], &packed, &scales, global, &Device::cpu()).unwrap();
    assert_eq!(read.dequantize().to_vec(), values);
}

#[test]
fn nf4_and_fp4_match_bitsandbytes() {
    let fx = fixtures();
    for (name, format) in [("nf4", BlockFormat::NF4), ("fp4", BlockFormat::FP4)] {
        for (n, k) in [(36, 96), (8, 128), (6, 50)] {
            // The rows of the fixtures' activations are reused for other lengths.
            let x = if k <= 96 {
                fx["x"].narrow(1, 0, k)
            } else {
                Tensor::cat(&[&fx["x"]; 2], 1).narrow(1, 0, k)
            };
            for double in ["", ".double"] {
                let p = format!("{name}.{n}x{k}{double}");
                let w = QuantLinear::load(fx, &p, Checkpoint::BitsAndBytes, &Device::cpu())
                    .unwrap()
                    .weight;
                assert_eq!((w.format(), w.shape()), (format, [n, k]));
                let values = fx[&format!("{p}.values")].to_vec();
                check(&p, &w, &x, &values, &fx[&format!("{p}.product")].to_vec());
                if double.is_empty() {
                    let a = Tensor::from_vec(
                        fx["w"].to_vec()[..n * k].to_vec(),
                        &[n, k],
                        &Device::cpu(),
                    );
                    let ours = BlockWeight::quantize(&a, format).unwrap();
                    assert_eq!(ours.dequantize().to_vec(), values, "{p} quantized here");
                }
            }
        }
    }
}

/// Columns out of order, zeros that vary and wrap around in v1 files, a short last group, and 2
/// and 8 bits.
#[test]
fn gptq_matches_gptqmodel() {
    let fx = fixtures();
    for (bits, k) in [(4, 128), (4, 160), (8, 128), (2, 128)] {
        let p = format!("gptq.{bits}bit.{k}");
        let values = fx[&format!("{p}.values")].to_vec();
        let mut rng = Rng::new(5);
        let x = Tensor::randn(&[9, k], &mut rng, &Device::cpu());
        let (xs, n) = (x.to_vec(), values.len() / k);
        let exact = |i: usize| -> f32 {
            let (x, w) = (&xs[i / n * k..][..k], &values[i % n * k..][..k]);
            x.iter()
                .zip(w)
                .map(|(x, w)| *x as f64 * *w as f64)
                .sum::<f64>() as f32
        };
        let product: Vec<f32> = (0..9 * n).map(exact).collect();
        let v2 = QuantLinear::load(fx, &p, Checkpoint::GptqV2, &Device::cpu())
            .unwrap()
            .weight;
        assert_eq!(v2.format(), BlockFormat::Grouped { bits });
        check(&p, &v2, &x, &values, &product);
        let mut v1 = fx.clone();
        v1.insert(format!("{p}.qzeros"), fx[&format!("{p}.qzeros_v1")].clone());
        let v1 = QuantLinear::load(&v1, &p, Checkpoint::Gptq, &Device::cpu())
            .unwrap()
            .weight;
        assert_eq!(v1.dequantize().to_vec(), values, "{p} from v1");
    }
}

/// Rows that do not end in a full run of 16 codes, with one group (`group_size` -1) or several.
/// Few outputs make a GPU cut the rows into parts, and many do not.
#[test]
fn rows_of_any_length() {
    let cpu = Device::cpu();
    let mut rng = Rng::new(9);
    for (n, k, group) in [(40, 88, 88), (40, 88, 32), (1040, 72, 32)] {
        let groups = usize::div_ceil(k, group);
        let mut words = |len: usize| -> Vec<i32> {
            let mut half = || (rng.uniform() * 65536.0) as i32;
            (0..len).map(|_| half() | half() << 16).collect()
        };
        let (codes, zeros) = (words(k / 8 * n), words(groups * n / 8));
        let nibble = |w: i32, at: usize| ((w as u32 >> (4 * at)) & 15) as f32;
        let scale = |g: usize, o: usize| 0.25 + (g * 7 + o % 64) as f32 / 64.0;
        let value = |i: usize| {
            let (o, l) = (i / k, i % k);
            let g = l / group;
            let zero = nibble(zeros[g * n / 8 + o / 8], o % 8);
            scale(g, o) * (nibble(codes[l / 8 * n + o], l % 8) - zero)
        };
        let values: Vec<f32> = (0..n * k).map(value).collect();
        let scales = (0..groups * n).map(|i| scale(i / n, i % n)).collect();
        let g_idx = (0..k).map(|l| (l / group) as i32).collect();
        let file: Tensors = [
            ("qweight", Tensor::from_i32(codes, &[k / 8, n], &cpu)),
            ("qzeros", Tensor::from_i32(zeros, &[groups, n / 8], &cpu)),
            ("scales", Tensor::from_vec(scales, &[groups, n], &cpu)),
            ("g_idx", Tensor::from_i32(g_idx, &[k], &cpu)),
        ]
        .map(|(name, t)| (format!("w.{name}"), t))
        .into();
        let layer = QuantLinear::load(&file, "w", Checkpoint::GptqV2, &cpu).unwrap();
        let x = Tensor::randn(&[16, k], &mut rng, &cpu);
        let wide = Tensor::from_vec(values.clone(), &[n, k], &cpu);
        let product = x.matmul_t(&wide).to_vec();
        let what = format!("[{n}, {k}] in groups of {group}");
        check(&what, &layer.weight, &x, &values, &product);
    }
}

/// A layer of a model on the Hub gives the output of the library that made it.
#[test]
fn layers_of_real_models_match() {
    let fx = fixtures();
    let cases = [
        ("gptq", Checkpoint::Gptq, "x896", "output"),
        ("awq", Checkpoint::Awq, "x896", "output"),
        ("bnb", Checkpoint::BitsAndBytes, "x896", "product"),
        ("modelopt", Checkpoint::NvFp4, "x4096", "product"),
        ("compressed", Checkpoint::NvFp4, "x4096", "product"),
    ];
    for (name, checkpoint, x, y) in cases {
        for dev in devices() {
            let layer = QuantLinear::load(fx, &format!("real.{name}"), checkpoint, &dev).unwrap();
            let values = layer.weight.dequantize().to_vec();
            let y = fx[&format!("real.{name}.{y}")].to_vec();
            let got = layer.forward(&fx[x].to_device(&dev));
            // transformers rounds the opened AWQ weights to half precision before its product.
            let half = name == "awq";
            let near = limit(&dev).max(if half { 5e-5 } else { 0.0 });
            check_product(
                &format!("{name} on {dev:?}"),
                &fx[x],
                &values,
                &got,
                &y,
                near,
            );
            if half {
                let w = layer
                    .weight
                    .dequantize()
                    .to_dtype(DType::F16)
                    .to_dtype(DType::F32);
                let bias = layer.bias.as_ref().unwrap().get();
                let got = &fx[x].to_device(&dev).matmul_t(&w) + &bias;
                check_product(
                    &format!("{name} in f16 on {dev:?}"),
                    &fx[x],
                    &values,
                    &got,
                    &y,
                    limit(&dev),
                );
            }
        }
    }
    for (name, checkpoint) in [("mxfp8", Checkpoint::MxFp8), ("mxfp6", Checkpoint::MxFp6)] {
        let p = format!("stored.{name}");
        let w = QuantLinear::load(fx, &p, checkpoint, &Device::cpu())
            .unwrap()
            .weight;
        assert_eq!(
            w.dequantize().to_vec(),
            fx[&format!("{p}.values")].to_vec(),
            "{name}"
        );
    }
}

#[test]
fn blocked_quantize_linear_matches_onnx() {
    let fx = fixtures();
    let types = [
        ("int4", DType::I4),
        ("uint4", DType::U4),
        ("int8", DType::I8),
        ("uint8", DType::U8),
        ("int16", DType::I16),
        ("uint16", DType::U16),
    ];
    for dev in devices() {
        let x = fx["onnx.x"].to_device(&dev);
        for (name, dtype) in types {
            for (axis, block) in [(1, 4), (2, 7), (0, 1)] {
                let p = format!("onnx.{name}.{axis}.{block}");
                let get = |k: &str| fx[&format!("{p}.{k}")].to_device(&dev);
                let (scale, zero) = (get("scale"), get("zero").to_dtype(dtype));
                let q = x.quantize_linear(&scale, Some(&zero), axis, block, dtype);
                assert_eq!(q.dtype(), dtype);
                assert_eq!(q.to_vec_i32(), get("q").to_vec_i32(), "{p} on {dev:?}");
                let y = q.dequantize_linear(&scale, Some(&zero), axis, block);
                assert_eq!(y.to_vec(), get("y").to_vec(), "{p} back on {dev:?}");
            }
        }
        // Per axis and per tensor.
        let scale = Tensor::from_vec((1..=10).map(|i| i as f32).collect(), &[10], &dev);
        let q = x
            .quantize_linear(&scale, None, 1, 0, DType::I8)
            .to_vec_i32();
        let want = |(i, v): (usize, &f32)| {
            (v / (i / 7 % 10 + 1) as f32)
                .round_ties_even()
                .clamp(-128.0, 127.0) as i32
        };
        assert_eq!(
            q,
            x.to_vec().iter().enumerate().map(want).collect::<Vec<_>>()
        );
        let two = Tensor::full(2.0, &[], &dev);
        let q = x.quantize_linear(&two, None, 1, 0, DType::I8).to_vec_i32();
        let want = x
            .to_vec()
            .iter()
            .map(|v| (v / 2.0).round_ties_even() as i32)
            .collect::<Vec<_>>();
        assert_eq!(q, want);
    }
}

/// Sizes that need several tasks and dispatches, and an input with more axes.
#[test]
fn large_products_agree_with_wide_weights() {
    let cpu = Device::cpu();
    let mut rng = Rng::new(8);
    let (n, k) = (331, 1056);
    let w = Tensor::randn(&[n, k], &mut rng, &cpu);
    let x = Tensor::randn(&[2, 10, k], &mut rng, &cpu);
    let formats = MX.map(|(_, f)| f).into_iter();
    for format in formats.chain([BlockFormat::NVFP4, BlockFormat::NF4, BlockFormat::FP4]) {
        let w = BlockWeight::quantize(&w, format).unwrap();
        let wide = w.dequantize();
        let want = x.matmul_t(&wide).to_vec();
        for dev in devices() {
            let w = w.to_device(&dev);
            let y = w.product(&x.to_device(&dev));
            assert_eq!(y.shape(), [2, 10, n]);
            let flat = x.reshape(&[20, k]);
            // Two roundings are compared here, and long sums.
            let limit = limit(&dev).max(2e-6);
            check_product(
                &format!("{format:?} on {dev:?}"),
                &flat,
                &wide.to_vec(),
                &y,
                &want,
                limit,
            );
            let y = w.product(&x.to_device(&dev).narrow(1, 4, 1).narrow(0, 1, 1));
            let row = x.narrow(1, 4, 1).narrow(0, 1, 1).reshape(&[1, k]);
            check_product(
                &format!("{format:?} x1 on {dev:?}"),
                &row,
                &wide.to_vec(),
                &y,
                &want[14 * n..15 * n],
                limit,
            );
        }
    }
}

/// Gradients cross the frozen weight, with columns in and out of order.
#[test]
fn gradients_reach_the_input() {
    let fx = fixtures();
    for dev in devices() {
        for (p, k) in [("gptq.4bit.128", 128), ("gptq.8bit.128", 128)] {
            let layer = QuantLinear::load(fx, p, Checkpoint::GptqV2, &dev).unwrap();
            let mut rng = Rng::new(2);
            let x = Tensor::randn(&[3, k], &mut rng, &dev).requires_grad();
            let c = Tensor::randn(&[3, 64], &mut rng, &dev);
            let grads = (&layer.forward(&x) * &c).sum().backward();
            let want = c.matmul(&layer.weight.dequantize());
            let (got, want) = (grads.get(&x).unwrap().to_vec(), want.to_vec());
            let top = want.iter().fold(0.0f32, |m, v| m.max(v.abs()));
            let worst = got
                .iter()
                .zip(&want)
                .fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));
            assert!(
                worst <= limit(&dev) as f32 * 2.0 * top,
                "{p} on {dev:?}: {worst} of {top}"
            );
        }
    }
}

/// QLoRA: an adapter next to a frozen NF4 layer learns what quantizing lost.
#[test]
fn a_quantized_layer_trains_an_adapter() {
    for dev in devices() {
        let mut rng = Rng::new(4);
        let dense = Linear::new(64, 32, true, &mut rng, &dev);
        let bias = dense.bias.as_ref().unwrap().get();
        let quant =
            QuantLinear::quantize(&dense.weight.get(), Some(&bias), BlockFormat::NF4).unwrap();
        assert_eq!(quant.params().len(), 1);
        let mut adapter = Linear::new(64, 32, false, &mut rng, &dev);
        adapter.add_lora(32, 32.0, &mut rng);
        adapter.weight.set(&Tensor::zeros(&[32, 64], &dev));
        let lora = forja::nn::lora_params(adapter.params());
        let mut opt = forja::optim::AdamW::new(lora, 1e-2, 0.0);
        let x = Tensor::randn(&[128, 64], &mut rng, &dev);
        let y = dense.forward(&x).detach();
        let mut losses = Vec::new();
        for _ in 0..60 {
            let error = &(&quant.forward(&x) + &adapter.forward(&x)) - &y;
            let loss = error.square().sum();
            losses.push(loss.item());
            opt.step(&loss.backward());
        }
        assert!(
            losses[59] < 0.1 * losses[0],
            "{dev:?}: {} to {}",
            losses[0],
            losses[59]
        );
    }
}

#[test]
fn special_values_and_bad_input() {
    let cpu = Device::cpu();
    // A NaN spoils its block and no other.
    let mut v = vec![1.0f32; 64];
    v[3] = f32::NAN;
    let w = Tensor::from_vec(v, &[1, 64], &cpu);
    for (name, format) in MX {
        let y = BlockWeight::quantize(&w, format)
            .unwrap()
            .dequantize()
            .to_vec();
        assert!(
            y[..32].iter().all(|v| v.is_nan()) && y[32..] == [1.0; 32],
            "{name}"
        );
    }
    // The largest values saturate instead of overflowing, and zeros stay zero.
    let mut v = vec![0.0f32; 64];
    v[0] = f32::MAX;
    v[1] = -f32::MAX;
    let w = Tensor::from_vec(v, &[1, 64], &cpu);
    for (name, format) in MX {
        let y = BlockWeight::quantize(&w, format)
            .unwrap()
            .dequantize()
            .to_vec();
        assert!(
            y[0].is_finite() && y[0] > 0.8 * f32::MAX && y[1] == -y[0],
            "{name}: {}",
            y[0]
        );
        assert_eq!(y[2..], [0.0; 62], "{name}");
    }
    for format in [BlockFormat::NVFP4, BlockFormat::NF4, BlockFormat::FP4] {
        let zero = BlockWeight::quantize(&Tensor::zeros(&[2, 64], &cpu), format).unwrap();
        assert_eq!(zero.dequantize().to_vec(), [0.0; 128], "{format:?}");
    }

    // The smallest scale, 2^-127, is below the normal f32. 64 is the code of 1.
    let least = BlockWeight::mx(BlockFormat::MXINT8, [1, 32], &[64; 32], &[0], &cpu).unwrap();
    assert_eq!(least.dequantize().to_vec(), [2f32.powi(-126) / 2.0; 32]);

    let odd = Tensor::zeros(&[2, 40], &cpu);
    assert!(BlockWeight::quantize(&odd, BlockFormat::MXINT8).is_err());
    assert!(BlockWeight::quantize(&odd, BlockFormat::Grouped { bits: 4 }).is_err());
    assert!(BlockWeight::quantize(&Tensor::zeros(&[64], &cpu), BlockFormat::NF4).is_err());
    assert!(BlockWeight::mx(BlockFormat::MXFP6_E2M3, [1, 32], &[64; 32], &[127], &cpu).is_err());
    assert!(BlockWeight::mx(BlockFormat::MXFP6_E2M3, [1, 32], &[1; 32], &[127; 2], &cpu).is_err());
    let fx = fixtures();
    let missing = QuantLinear::load(fx, "nothing", Checkpoint::Gptq, &cpu).map(|_| ());
    assert!(
        missing
            .unwrap_err()
            .to_string()
            .contains("nothing: missing tensor qweight")
    );
    // One format read as another.
    for (p, checkpoint) in [
        ("real.gptq", Checkpoint::Awq),
        ("real.awq", Checkpoint::Gptq),
        ("real.bnb", Checkpoint::NvFp4),
        ("real.modelopt", Checkpoint::BitsAndBytes),
        ("real.modelopt", Checkpoint::MxFp8),
    ] {
        assert!(
            QuantLinear::load(fx, p, checkpoint, &cpu).is_err(),
            "{p} as {checkpoint:?}"
        );
    }
    // A group index out of range, and groups of different sizes.
    for bad in [9, 0] {
        let mut broken = fx.clone();
        let mut g = fx["gptq.8bit.128.g_idx"].to_vec_i32();
        g[127] = bad;
        broken.insert(
            "gptq.8bit.128.g_idx".into(),
            Tensor::from_i32(g, &[128], &cpu),
        );
        assert!(QuantLinear::load(&broken, "gptq.8bit.128", Checkpoint::GptqV2, &cpu).is_err());
    }
}
