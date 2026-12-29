//! Quantization schemes against torchao, 8-bit graphs against onnxruntime and whole models by
//! [`Quantizer`], on every device. Fixtures from scripts/gen_quant_fixtures.py.
#![cfg_attr(target_arch = "wasm32", allow(unused_imports, dead_code))]

use forja::graph::{Const, Graph, Session};
use forja::nn::{Conv2d, Embedding, Linear, Module, ModuleExt, ParamGroup, Quantizer};
use forja::scheme::Inputs;
use forja::{
    BlockFormat, Calibration, ConvOptions, DType, Device, QuantParams, QuantScheme, Quantized,
};
use forja::{Rng, Status, Tensor, io};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
#[cfg(target_arch = "wasm32")]
use wasm_bindgen_test::wasm_bindgen_test as test;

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
fn is_npu(d: &Device) -> bool {
    d.name().contains("matrix products")
}

/// Largest difference relative to the largest expected value. NaN if there is one.
fn error(got: &[f32], want: &[f32]) -> f32 {
    assert_eq!(got.len(), want.len());
    let keep = |m: f32, v: f32| {
        if m.is_nan() || v.is_nan() {
            f32::NAN
        } else {
            m.max(v)
        }
    };
    let size = want.iter().fold(0f32, |m, v| keep(m, v.abs()));
    got.iter()
        .zip(want)
        .fold(0f32, |m, (a, b)| keep(m, (a - b).abs()))
        / size
}

/// One value per block, repeated over it.
fn wide(v: &Tensor, shape: &[usize]) -> Tensor {
    let (values, grid) = (v.to_vec(), v.shape());
    let at = |mut i: usize| {
        let (mut from, mut step) = (0, 1);
        for d in (0..shape.len()).rev() {
            from += i % shape[d] * grid[d] / shape[d] * step;
            step *= grid[d];
            i /= shape[d];
        }
        values[from]
    };
    Tensor::from_vec(
        (0..shape.iter().product()).map(at).collect(),
        shape,
        &Device::cpu(),
    )
}

#[test]
fn schemes_match_torchao() {
    let all: BTreeMap<String, Tensor> =
        io::from_bytes(include_bytes!("data/quant.safetensors"), &Device::cpu()).unwrap();
    type With = fn(QuantScheme) -> QuantScheme;
    let grains: [(&str, With); 6] = [
        ("tensor", |s| s),
        ("axis0", |s| s.per_axis(0)),
        ("axis2", |s| s.per_axis(-1)),
        ("row", |s| s.per_block(&[0])),
        ("block8", |s| s.per_block(&[8])),
        ("tiles", |s| s.per_block(&[4, 3, 8])),
    ];
    let kinds = [
        ("sym_i8", QuantScheme::symmetric(DType::I8)),
        ("full_i8", QuantScheme::symmetric(DType::I8).full_range()),
        ("sym_i4", QuantScheme::symmetric(DType::I4)),
        ("sym_i2", QuantScheme::symmetric(DType::I2)),
        ("sym_i16", QuantScheme::symmetric(DType::I16)),
        ("aff_u8", QuantScheme::affine(DType::U8)),
        ("aff_i8", QuantScheme::affine(DType::I8)),
        ("aff_u4", QuantScheme::affine(DType::U4)),
    ];
    for d in devices() {
        let x = all["x"].to_device(&d);
        for (grain, with) in &grains {
            for (kind, scheme) in &kinds {
                let what = format!("{grain}.{kind} on {}", d.name());
                let get = |part: &str| &all[&format!("{grain}.{kind}.{part}")];
                let scheme = with(scheme.clone());
                let q = x.quantize_dynamic(&scheme);
                let p = q.params();
                assert_eq!(p.scale.shape(), get("scale").shape(), "{what}");
                // A division on a GPU may round to a neighbor, which also moves ties.
                for (g, w) in p.scale.to_vec().iter().zip(get("scale").to_vec()) {
                    assert!((g - w).abs() <= 3e-7 * w, "{what}: scale {g}, not {w}");
                }
                match &p.zero {
                    Some(z) => assert_eq!(z.to_vec_i32(), get("zero").to_vec_i32(), "{what}"),
                    None => assert!(get("zero").to_vec_i32().iter().all(|&z| z == 0), "{what}"),
                }
                let (got, want) = (q.codes().to_vec_i32(), get("codes").to_vec_i32());
                // Codes before rounding, to tell the ties: torchao multiplies by the inverse of the
                // scale instead of dividing, which moves them.
                let steps = &x.to_device(&Device::cpu()) / &wide(get("scale"), x.shape());
                let steps = steps.to_vec();
                let mut off = 0;
                for ((g, w), s) in got.iter().zip(&want).zip(&steps) {
                    if g != w {
                        off += 1;
                        let from_tie = (s.abs().fract() - 0.5).abs();
                        assert!(
                            (g - w).abs() == 1 && from_tie < 1e-6 * s.abs().max(1.0),
                            "{what}: {g}, not {w}, for {s}"
                        );
                    }
                }
                // In the full range the largest value of each block is one: 127.5 steps.
                let most = got.len() / 100 + if scheme.full_range { p.scale.len() } else { 0 };
                assert!(off <= most, "{what}: {off} codes differ");
                if off == 0 {
                    let e = error(&q.dequantize().to_vec(), &get("values").to_vec());
                    assert!(e < 1e-6, "{what}: values differ by {e}");
                }
            }
        }
    }
}

#[test]
fn unsigned_symmetric_codes_have_their_zero_in_the_middle() {
    for d in devices() {
        let x = Tensor::from_vec(vec![-2.0, -1.0, 0.0, 2.0], &[4], &d);
        let q = x.quantize_dynamic(&QuantScheme::symmetric(DType::U8));
        assert_eq!(q.codes().to_vec_i32(), [1, 64, 128, 255], "{}", d.name());
        assert_eq!(q.dequantize().to_vec()[2], 0.0);
        // Small floats have no codes to count: the largest value takes the largest one.
        let q = x.quantize_dynamic(&QuantScheme::symmetric(DType::F8E4M3FN));
        assert_eq!(
            q.dequantize().to_vec(),
            [-2.0, -1.0, 0.0, 2.0],
            "{}",
            d.name()
        );
    }
}

#[test]
fn narrow_scales_round_up() {
    let mut rng = Rng::new(8);
    for d in devices() {
        // Scales well above the subnormal numbers of the narrowest type.
        let x = &Tensor::randn(&[16, 32], &mut rng, &d) * 20.0;
        let exact = x.quantize_dynamic(&QuantScheme::symmetric(DType::I8).per_axis(0));
        for to in [DType::F16, DType::BF16, DType::F8E4M3FN] {
            let q =
                x.quantize_dynamic(&QuantScheme::symmetric(DType::I8).per_axis(0).scale_type(to));
            assert_eq!(q.params().scale.dtype(), to);
            let step = match to {
                DType::F16 => 1e-3,
                DType::BF16 => 8e-3,
                _ => 0.13,
            };
            for (n, e) in q
                .params()
                .scale
                .to_vec()
                .iter()
                .zip(exact.params().scale.to_vec())
            {
                assert!(*n >= e && *n <= e * (1.0 + step), "{to:?}: {n} for {e}");
            }
            let worst = (&q.dequantize() - &x).abs().max().item();
            let half = q.params().scale.to_dtype(DType::F32).max().item() / 2.0;
            assert!(
                worst <= half * 1.0001,
                "{to:?} on {}: {worst} against {half}",
                d.name()
            );
        }
    }
}

#[test]
fn calibrations_choose_the_range() {
    for d in devices() {
        // 0 to 999 and an outlier.
        let mut v: Vec<f32> = (0..1000).map(|i| i as f32).collect();
        v.push(1e6);
        let x = Tensor::from_vec(v, &[1001], &d);
        let affine = QuantScheme::affine(DType::U8);
        let all = affine.range(&x, Calibration::MinMax);
        assert_eq!((all.min.item(), all.max.item()), (0.0, 1e6));
        // NumPy: quantile(x, [0.001, 0.999]) = [1, 999].
        let most = affine.range(&x, Calibration::Outliers(0.002));
        assert!((most.min.item() - 1.0).abs() < 1e-3 && (most.max.item() - 999.0).abs() < 1e-3);
        let r = QuantScheme::symmetric(DType::I8).range(&x, Calibration::Outliers(0.001));
        assert!((r.max.item() - 999.0).abs() < 1e-3 && r.min.item() == -r.max.item());
        let t = Tensor::from_vec(vec![1.0, -3.0, 0.0, 4.0], &[2, 2], &d);
        let rows = QuantScheme::symmetric(DType::I2).per_axis(0);
        assert_eq!(
            rows.range(&t, Calibration::AbsMean).max.to_vec(),
            [2.0, 2.0]
        );
        let q = t.quantize_with(&rows, &rows.params(&rows.range(&t, Calibration::AbsMean)));
        assert_eq!(q.codes().to_vec_i32(), [0, -1, 0, 1]);
        // Joining samples.
        let both =
            all.merge(&affine.range(&Tensor::from_vec(vec![-5.0], &[1], &d), Calibration::MinMax));
        assert_eq!(
            (both.min.to_vec(), both.max.to_vec()),
            (vec![-5.0], vec![1e6])
        );
    }
}

#[test]
fn schemes_that_make_no_sense_are_errors() {
    let shape = [4, 6];
    let i8 = || QuantScheme::symmetric(DType::I8);
    assert!(i8().per_block(&[3]).check(&shape).is_ok());
    for bad in [
        i8().per_block(&[4]),
        i8().per_block(&[2, 2, 2]),
        i8().per_axis(2),
        i8().per_axis(-3),
        i8().scale_type(DType::I8),
        QuantScheme::affine(DType::F8E4M3FN),
        QuantScheme::symmetric(DType::F32),
        QuantScheme::symmetric(DType::Q4_0),
    ] {
        assert!(bad.check(&shape).is_err(), "{bad:?}");
    }
    let x = Tensor::ones(&shape, &Device::cpu());
    let q = x.quantize_dynamic(&i8().per_axis(0));
    assert!(Quantized::from_parts(q.scheme(), q.codes(), q.params()).is_ok());
    let other = QuantParams {
        scale: Tensor::ones(&[4], &Device::cpu()),
        zero: None,
    };
    assert!(Quantized::from_parts(q.scheme(), q.codes(), &other).is_err());
    assert!(Quantized::from_parts(&i8(), q.codes(), q.params()).is_err());
}

/// The product and the convolution in integers against the same in floats, for every way to round
/// the input.
#[test]
fn quantized_products_match_the_float_path() {
    let mut rng = Rng::new(21);
    let u8 = QuantScheme::affine(DType::U8);
    for d in devices() {
        let limit = if is_npu(&d) { 2e-2 } else { 2e-6 };
        let w = Tensor::randn(&[37, 50], &mut rng, &d);
        let k = Tensor::randn(&[12, 3, 3, 3], &mut rng, &d);
        for m in [1, 5, 70] {
            let x = &Tensor::randn(&[2, m, 50], &mut rng, &d) + 0.7;
            let image = &Tensor::randn(&[2, 6, 9 + m, 11], &mut rng, &d) + 0.4;
            let options = ConvOptions::default()
                .groups(2)
                .padding(&[1, 1])
                .stride(&[2, 1]);
            for weights in [
                QuantScheme::symmetric(DType::I8).per_axis(0),
                QuantScheme::affine(DType::U8),
                QuantScheme::affine(DType::I8).per_axis(0),
                QuantScheme::symmetric(DType::I4).per_axis(0),
                QuantScheme::symmetric(DType::I8).per_axis(1),
            ] {
                let (qw, qk) = (w.quantize_dynamic(&weights), k.quantize_dynamic(&weights));
                let fixed = |x: &Tensor| {
                    Inputs::Static(u8.clone(), u8.params(&u8.range(x, Calibration::MinMax)))
                };
                let ways = |x: &Tensor| {
                    let signed = QuantScheme::symmetric(DType::I8);
                    [
                        Inputs::Float,
                        Inputs::Dynamic(u8.clone()),
                        Inputs::Dynamic(signed),
                        fixed(x),
                    ]
                };
                let rows = Inputs::Dynamic(u8.clone().per_block(&[0]));
                for input in ways(&x).iter().chain([&rows]) {
                    let what = format!(
                        "{weights:?}, input {:?}, {m} rows on {}",
                        input.scheme(),
                        d.name()
                    );
                    let y = qw.product(&x, input);
                    assert_eq!(y.shape(), [2, m, 37]);
                    let want = input.apply(&x).matmul_t(&qw.dequantize());
                    let e = error(&y.to_vec(), &want.to_vec());
                    assert!(e < limit, "product by {what}: {e}");
                }
                for input in &ways(&image) {
                    let y = qk.convolve(&image, input, &options);
                    let want = input.apply(&image).conv(&qk.dequantize(), &options);
                    assert_eq!(y.shape(), want.shape());
                    let e = error(&y.to_vec(), &want.to_vec());
                    assert!(
                        e < limit,
                        "convolution by {weights:?}, input {:?} on {}: {e}",
                        input.scheme(),
                        d.name()
                    );
                }
            }
        }
    }
}

#[test]
fn fake_quantization_passes_the_gradient_unchanged() {
    let dev = Device::cpu();
    let x = Tensor::from_vec(vec![1.3, -0.7, 0.0, 2.1], &[4], &dev).requires_grad();
    let scheme = QuantScheme::symmetric(DType::I8);
    let y = x.fake_quantize(&scheme);
    assert!(
        y.to_vec()
            .iter()
            .zip([1.306, -0.694, 0.0, 2.1])
            .all(|(got, want)| (got - want).abs() < 0.02)
    );
    let grads = y.sum().backward();
    let grad = grads.get(&x).unwrap().to_vec();
    assert!(grad.iter().all(|g| (*g - 1.0).abs() < 1e-5), "{grad:?}");
}

#[test]
fn fake_quantization_preserves_forward_values_at_saturation() {
    let dev = Device::cpu();
    let x = Tensor::from_vec(vec![200.0, -200.0, -0.0, 0.3], &[4], &dev).requires_grad();
    let scheme = QuantScheme::symmetric(DType::I8);
    let params = QuantParams { scale: Tensor::ones(&[1], &dev), zero: None };
    let expected = x.quantize_with(&scheme, &params).dequantize().to_vec();
    let result = x.fake_quantize_with(&scheme, &params);
    assert_eq!(result.to_vec().iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
               expected.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
    assert_eq!(result.sum().backward().get(&x).unwrap().to_vec(), [1.0; 4]);
}

#[test]
fn an_input_that_is_not_finite_stays_so() {
    let w = Tensor::ones(&[8, 4], &Device::cpu())
        .quantize_dynamic(&QuantScheme::symmetric(DType::I8).per_axis(0));
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let x = Tensor::from_vec(
            vec![1.0, 1.0, 1.0, 1.0, 1.0, bad, 1.0, 1.0],
            &[2, 4],
            &Device::cpu(),
        );
        let rows = Inputs::Dynamic(QuantScheme::affine(DType::U8).per_block(&[0]));
        let y = w.product(&x, &rows).to_vec();
        assert!(
            y[..8].iter().all(|v| (v - 4.0).abs() < 1e-5),
            "{bad}: {y:?}"
        );
        assert!(y[8..].iter().all(|v| !v.is_finite()), "{bad}: {y:?}");
    }
}

struct Net {
    a: Linear,
    b: Linear,
    c: Linear,
}

impl Module for Net {
    fn forward(&self, x: &Tensor) -> Tensor {
        self.c
            .forward(&self.b.forward(&self.a.forward(x).relu()).relu())
    }
    forja::submodules!(a, b, c);
}

fn model(rng: &mut Rng, d: &Device) -> Net {
    Net {
        a: Linear::new(32, 64, true, rng, d),
        b: Linear::new(64, 96, true, rng, d),
        c: Linear::new(96, 10, true, rng, d),
    }
}

fn trainable(m: &Net) -> usize {
    m.params().iter().filter(|(_, p)| p.requires_grad()).count()
}

#[test]
fn whole_models_are_quantized_by_name() {
    let i8 = || QuantScheme::symmetric(DType::I8).per_axis(0);
    let u8 = || QuantScheme::affine(DType::U8);
    for d in devices() {
        let mut rng = Rng::new(5);
        let x = Tensor::randn(&[40, 32], &mut rng, &d);
        let fresh = || model(&mut Rng::new(6), &d);
        let want = fresh().forward(&x).to_vec();
        let names = ["a.weight", "b.weight", "c.weight"];
        let check = |q: Quantizer, limit: f32, what: &str| {
            let m = fresh();
            assert_eq!(q.quantize(&m).unwrap(), names, "{what}");
            let e = error(&m.forward(&x).to_vec(), &want);
            assert!(e > 1e-6 && e < limit, "{what} on {}: error {e}", d.name());
            // Quantized weights do not train, and biases still do.
            assert_eq!(trainable(&m), 3, "{what}");
            m
        };
        let m = check(Quantizer::new(i8()), 0.02, "weights");
        check(
            Quantizer::new(i8()).inputs(u8()),
            0.03,
            "weights and inputs",
        );
        check(
            Quantizer::new(QuantScheme::symmetric(DType::I4).per_block(&[16])),
            0.25,
            "4 bits in blocks",
        );
        check(Quantizer::stored(DType::Q8_0), 0.02, "Q8_0");
        check(BlockFormat::NVFP4.into(), 0.3, "NVFP4");

        // Memory, and the same model on another device.
        let p = m.params()[0].1.quantized().unwrap();
        assert_eq!(p.bytes(), 64 * 32 + 64 * 4);
        let before = m.forward(&x).to_vec();
        m.to_device(&Device::cpu());
        let after = m.forward(&x.to_device(&Device::cpu())).to_vec();
        assert!(error(&after, &before) < if is_npu(&d) { 2e-2 } else { 1e-5 });

        // Only some layers.
        let m = fresh();
        let q = Quantizer::new(i8()).group(ParamGroup::names(&["b.weight"]));
        assert_eq!(q.quantize(&m).unwrap(), ["b.weight"]);
        assert!(m.params()[0].1.quantized().is_none());

        // Fixed scales from samples, which later inputs do not change.
        let m = fresh();
        let q = Quantizer::new(i8()).inputs(u8());
        assert_eq!(q.calibrate(&m, || drop(m.forward(&x))).unwrap(), names);
        assert!(error(&m.forward(&x).to_vec(), &want) < 0.03);
        for (name, p) in m.params().iter().filter(|(n, _)| n.ends_with("weight")) {
            let w = p.quantized().unwrap();
            assert!(matches!(w.inputs, Inputs::Static(..)), "{name}");
        }
        let far = m.forward(&(&x * 100.0));
        let saturated = far.abs().max().item() / m.forward(&x).abs().max().item();
        assert!(
            saturated < 10.0,
            "a static range does not grow: {saturated}"
        );
    }
}

#[test]
fn a_refused_quantization_leaves_the_model_alone() {
    let d = Device::cpu();
    let m = model(&mut Rng::new(6), &d);
    let x = Tensor::randn(&[4, 32], &mut Rng::new(1), &d);
    let want = m.forward(&x).to_vec();
    let i8 = || QuantScheme::symmetric(DType::I8).per_axis(0);
    let u8 = || QuantScheme::affine(DType::U8);
    // 64 divides neither 96 nor 32; the group is empty; nothing to calibrate; no sample; a sample
    // with a NaN.
    assert!(Quantizer::new(i8().per_block(&[64])).quantize(&m).is_err());
    assert!(
        Quantizer::new(i8())
            .group(ParamGroup::names(&["no"]))
            .quantize(&m)
            .is_err()
    );
    assert!(Quantizer::new(i8()).calibrate(&m, || ()).is_err());
    assert!(
        Quantizer::new(i8())
            .inputs(u8())
            .calibrate(&m, || ())
            .is_err()
    );
    let bad = Tensor::full(f32::NAN, &[1, 32], &d);
    assert!(
        Quantizer::new(i8())
            .inputs(u8())
            .calibrate(&m, || drop(m.forward(&bad)))
            .is_err()
    );
    assert_eq!(m.forward(&x).to_vec(), want);
    assert_eq!(trainable(&m), 6);
}

#[test]
fn convolutions_and_embeddings_read_quantized_weights() {
    for d in devices() {
        let mut rng = Rng::new(9);
        let conv = Conv2d::new(3, 8, 3, true, &mut rng, &d);
        let x = Tensor::randn(&[2, 3, 12, 12], &mut rng, &d);
        let want = conv.forward(&x).to_vec();
        let q = Quantizer::new(QuantScheme::symmetric(DType::I8).per_axis(0))
            .inputs(QuantScheme::affine(DType::U8));
        q.quantize(&conv).unwrap();
        let e = error(&conv.forward(&x).to_vec(), &want);
        assert!(e > 1e-6 && e < 0.03, "convolution on {}: {e}", d.name());

        for scheme in [
            QuantScheme::symmetric(DType::I8).per_axis(0),
            QuantScheme::affine(DType::U4).per_block(&[8]),
            QuantScheme::symmetric(DType::I8),
            QuantScheme::symmetric(DType::I8).per_axis(1),
        ] {
            let e = Embedding::new(20, 16, &mut rng, &d);
            Quantizer::new(scheme.clone()).quantize(&e).unwrap();
            let all = e.weight.get().to_vec();
            let got = e.forward(&[3, 19, 3]).to_vec();
            let want = [&all[48..64], &all[304..320], &all[48..64]].concat();
            assert_eq!(got, want, "{scheme:?} on {}", d.name());
        }
    }
}

/// The gradient that reaches an input is that of the product without rounding the input.
#[test]
fn gradients_pass_through_quantized_layers() {
    for d in devices() {
        let mut rng = Rng::new(2);
        let layer = Linear::new(16, 4, true, &mut rng, &d);
        let q = Quantizer::new(QuantScheme::symmetric(DType::I8).per_axis(0))
            .inputs(QuantScheme::affine(DType::U8));
        q.quantize(&layer).unwrap();
        let x = Tensor::randn(&[3, 16], &mut rng, &d).requires_grad();
        let grads = layer.forward(&x).sum().backward();
        let w = layer.weight.get();
        let want = Tensor::ones(&[3, 4], &d).matmul(&w);
        let e = error(&grads.get(&x).unwrap().to_vec(), &want.to_vec());
        assert!(
            e < if is_npu(&d) { 2e-2 } else { 1e-5 },
            "{}: {e}",
            d.name()
        );
    }
}

fn data() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data")
}

#[cfg(not(target_arch = "wasm32"))]
fn stored(dir: &str, prefix: &str) -> Vec<Const> {
    let files =
        (0..).map_while(|i| std::fs::read(data().join(dir).join(format!("{prefix}_{i}.pb"))).ok());
    files.map(|b| Graph::load_tensor(&b).unwrap().1).collect()
}

/// Every quantized operator, fused and not. Codes may differ by one: onnxruntime rounds ties of
/// some operators in fixed point.
#[test]
#[cfg(not(target_arch = "wasm32"))]
fn quantized_operators_match_onnxruntime() {
    let g = Graph::load_onnx(data().join("quant_ops.onnx")).unwrap();
    let (inputs, want) = (stored("quant_ops", "input"), stored("quant_ops", "output"));
    let shapes: Vec<&[usize]> = inputs.iter().map(|c| c.shape.as_slice()).collect();
    let g = g.specialize(&shapes).unwrap();
    for d in devices() {
        let x: Vec<Tensor> = inputs.iter().map(|c| c.to_tensor().to_device(&d)).collect();
        for (how, s) in [
            ("whole", Session::new(&g, &d)),
            ("node by node", Session::node_by_node(&g, &d)),
        ] {
            let out = s.unwrap().run(&x).unwrap();
            assert_eq!(out.len(), want.len());
            for ((got, want), v) in out.iter().zip(&want).zip(&g.outputs) {
                let what = format!("{} {how} on {}", g.values[*v].name, d.name());
                assert_eq!(got.shape(), want.shape, "{what}");
                let (a, b) = (got.to_vec(), want.floats());
                if want.dtype == DType::F32 {
                    assert!(
                        error(&a, &b) < if is_npu(&d) { 2e-2 } else { 1e-5 },
                        "{what}"
                    );
                    continue;
                }
                let worst = a
                    .iter()
                    .zip(&b)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0, f32::max);
                let off = a.iter().zip(&b).filter(|(a, b)| a != b).count();
                let sums = want.dtype == DType::I32;
                // NPUs multiply in 16 bits what is not computed in integers.
                let (most, share) = match (is_npu(&d), sums) {
                    (true, true) => continue,
                    (true, false) => (3.0, 1),
                    (false, true) => (0.0, 1),
                    (false, false) => (1.0, 50),
                };
                assert!(
                    worst <= most && off * share <= a.len(),
                    "{what}: {off} of {} differ, by up to {worst}",
                    a.len()
                );
            }
        }
    }
}

/// Networks that onnxruntime quantized, against its results without and with fused operators.
#[test]
#[cfg(not(target_arch = "wasm32"))]
fn quantized_networks_match_onnxruntime() {
    let x = &stored("quant_net", "input")[0];
    for name in ["quant_net_u8", "quant_net_s8"] {
        let want = stored(name, "output");
        let raw = Graph::load_onnx(data().join(format!("{name}.onnx"))).unwrap();
        let raw = raw.specialize(&[&x.shape]).unwrap();
        let mut g = raw.clone();
        g.optimize();
        for d in devices() {
            let x = x.to_tensor().to_device(&d);
            let nodes = Session::node_by_node(&raw, &d).unwrap();
            let fused = Session::new(&g, &d).unwrap();
            for (s, want) in [(&nodes, &want[0]), (&fused, &want[1])] {
                let e = error(
                    &s.run(std::slice::from_ref(&x)).unwrap()[0].to_vec(),
                    &want.floats(),
                );
                // A step of the last layer is about 0.01.
                assert!(e < 0.02, "{name} on {}: {e}", d.name());
            }
            if fused.programs() == 0 && Tensor::zeros(&[], &d).as_slice().is_some() {
                let left = fused.host_ops();
                let float = [
                    "Conv",
                    "Gemm",
                    "MatMul",
                    "Add",
                    "HardSwish",
                    "Tanh",
                    "GlobalAveragePool",
                ];
                assert!(
                    !left.iter().any(|op| float.contains(&op.as_str())),
                    "{name}: {left:?}"
                );
            }
        }
    }
}

/// Changes the only constant of `g` with this name.
#[cfg(not(target_arch = "wasm32"))]
fn change(g: &mut Graph, name: &str, f: impl Fn(f32) -> f32) {
    use forja::graph::Data;
    let mut found = g.values.iter_mut().filter(|v| v.name == name);
    let v = found.next().unwrap_or_else(|| panic!("no {name}"));
    let mut c = (**v.data.as_ref().unwrap()).clone();
    c.data = Data::F32(c.floats().into_iter().map(f).collect());
    v.data = Some(std::sync::Arc::new(c));
    assert!(found.next().is_none());
}

/// Three things that look like what integer operations do and are not: a `Clip` narrower than the
/// codes, a pooling whose result has other steps than its input, and a bias whose scale is not that
/// of the sums.
#[test]
#[cfg(not(target_arch = "wasm32"))]
fn fusing_keeps_what_integers_would_change() {
    let d = Device::cpu();
    let all = stored("quant_net", "input");
    let x = [all[0].to_tensor()];
    let run = |s: Session| s.run(&x).unwrap()[0].to_vec();
    let both = |g: &Graph| {
        let fused = run(Session::new(g, &d).unwrap());
        (fused, run(Session::node_by_node(g, &d).unwrap()))
    };

    let g = Graph::load_onnx(data().join("quant_net.onnx")).unwrap();
    let mut g = g.specialize(&[&all[0].shape]).unwrap();
    g.optimize();
    let samples: Vec<Vec<Tensor>> = all[1..].iter().map(|c| vec![c.to_tensor()]).collect();
    g.calibrate(&samples).unwrap();
    let mut q = g.quantize(|_| false).unwrap();
    let before = both(&q).1;

    let mut other = q.clone();
    let pool = other.nodes.iter().find(|n| n.op == "MaxPool").unwrap();
    let pooled = Some(pool.outputs[0]);
    let to = other
        .nodes
        .iter()
        .position(|n| n.op == "QuantizeLinear" && n.inputs[0] == pooled);
    let codes = Some(other.nodes[to.unwrap()].outputs[0]);
    let scale = other.nodes[to.unwrap()].inputs[1].unwrap();
    let finer = Const {
        data: forja::graph::Data::F32(vec![
            other.values[scale].data.as_ref().unwrap().floats()[0] * 0.1,
        ]),
        ..(**other.values[scale].data.as_ref().unwrap()).clone()
    };
    let finer = other.add_const("finer".into(), finer);
    for n in &mut other.nodes {
        if n.inputs[0] == pooled || n.inputs[0] == codes {
            n.inputs[1] = Some(finer);
        }
    }
    let (fused, nodes) = both(&other);
    assert!(error(&nodes, &before) > 0.03, "the steps have to matter");
    assert!(
        error(&fused, &nodes) < 0.02,
        "other steps were ignored: {}",
        error(&fused, &nodes)
    );

    change(&mut q, "hi", |_| 0.2);
    let (fused, nodes) = both(&q);
    assert!(error(&nodes, &before) > 0.05, "the limit has to matter");
    assert!(
        error(&fused, &nodes) < 0.02,
        "a clip was lost: {}",
        error(&fused, &nodes)
    );

    let mut raw = Graph::load_onnx(data().join("quant_net_u8.onnx")).unwrap();
    let before = both(&raw.specialize(&[&all[0].shape]).unwrap()).1;
    change(&mut raw, "b1_quantized_scale", |s| s * 3.0);
    let (fused, nodes) = both(&raw.specialize(&[&all[0].shape]).unwrap());
    assert!(error(&nodes, &before) > 0.05, "the bias has to matter");
    assert!(
        error(&fused, &nodes) < 0.02,
        "a bias in other steps: {}",
        error(&fused, &nodes)
    );
}

/// [`Graph::quantize`] against `quantize_static` of onnxruntime with the same samples.
#[test]
#[cfg(not(target_arch = "wasm32"))]
fn quantizing_a_graph_is_as_good_as_onnxruntime() {
    let all = stored("quant_net", "input");
    let float = stored("quant_net", "output")[0].floats();
    let theirs = error(&stored("quant_net_u8", "output")[1].floats(), &float);
    let g = Graph::load_onnx(data().join("quant_net.onnx")).unwrap();
    let mut g = g.specialize(&[&all[0].shape]).unwrap();
    g.optimize();
    assert!(g.quantize(|_| false).is_err(), "without ranges");
    let samples: Vec<Vec<Tensor>> = all[1..].iter().map(|c| vec![c.to_tensor()]).collect();
    let mut trimmed = g.clone();
    g.calibrate(&samples).unwrap();
    trimmed
        .calibrate_by(&samples, Calibration::Outliers(1e-3))
        .unwrap();
    for d in devices() {
        let x = [all[0].to_tensor().to_device(&d)];
        for (what, g) in [("all", &g), ("without outliers", &trimmed)] {
            let q = g.quantize(|_| false).unwrap();
            let mut results = Vec::new();
            for s in [
                Session::new(&q, &d).unwrap(),
                Session::node_by_node(&q, &d).unwrap(),
            ] {
                let y = s.run(&x).unwrap()[0].to_vec();
                let e = error(&y, &float);
                assert!(
                    e > 1e-6 && e < 2.5 * theirs,
                    "{what} on {}: {e}, onnxruntime {theirs}",
                    d.name()
                );
                results.push(y);
            }
            let e = error(&results[0], &results[1]);
            assert!(e < 0.02, "{what} on {}: fusing changes it by {e}", d.name());
        }
    }
    // A layer left in float.
    let some = g.quantize(|n| n.op == "Gemm").unwrap();
    let count = |g: &Graph| g.nodes.iter().filter(|n| n.op == "QuantizeLinear").count();
    assert!(count(&some) < count(&g.quantize(|_| false).unwrap()));
    assert!(g.quantize(|_| true).is_err(), "nothing to quantize");
}
