//! `F64`, `I64` and `U64` against PyTorch and NumPy where operations compute in them, the CPU and
//! the NPUs, and what GPUs do with them. Fixtures come from scripts/gen_f64_fixtures.py.
#![cfg_attr(target_arch = "wasm32", allow(unused_imports, dead_code))]

use forja::nn::{KvCache, LayerNorm, Linear, Module, Param, Rope, attention};
use forja::optim::Sgd;
use forja::{DType, Device, Rng, ScatterReduce, Status, Tensor, Tolerance, io, s};
use std::collections::BTreeMap;
#[cfg(target_arch = "wasm32")]
use wasm_bindgen_test::wasm_bindgen_test as test;

#[path = "cases/ops.rs"]
mod ops;
#[path = "cases/parity.rs"]
mod parity;
#[path = "cases/tensor.rs"]
mod tensor;

const FIXTURES: &[u8] = include_bytes!("data/torch_wide.safetensors");

/// Cases whose arguments are `f32` numbers that `f64` holds with 7 digits, with their tolerance.
const F32_ARGUMENTS: &[(&str, f64)] = &[
    ("parity.powf", 1e-7),
    ("ops.leaky_relu", 1e-8),
    ("ops.elu", 1e-7),
    ("ops.attention_mask", 1e-7),
    // Its window is `F32`, as every one that forja makes.
    ("ops.stft", 1e-6),
    // The weights of its samples are computed in `f32`.
    ("ops.roi_align", 1e-6),
    ("ops.roi_align_adaptive", 1e-6),
];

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

/// The devices that compute in 64 bits, and the others.
fn wide_and_narrow() -> (Vec<Device>, Vec<Device>) {
    let (wide, narrow) = devices().into_iter().partition(|d| d.computes(DType::F64));
    (wide, narrow)
}

fn fixtures(dev: &Device) -> impl Fn(&str) -> Tensor {
    let fx: BTreeMap<String, Tensor> = io::from_bytes(FIXTURES, dev).unwrap();
    move |name| {
        fx.get(name)
            .unwrap_or_else(|| panic!("no fixture {name}"))
            .clone()
    }
}

#[track_caller]
fn close(what: &str, got: &Tensor, want: &Tensor, tol: f64) {
    assert_eq!(got.dtype(), want.dtype(), "{what} on {:?}", got.device());
    let scale = want.to_vec_f64().iter().fold(1.0f64, |m, v| m.max(v.abs()));
    if let Err(e) = got.check_close(want, Tolerance::absolute(tol * scale)) {
        panic!("{what} on {:?}: {e}", got.device());
    }
}

/// Every case of the `F32` fixtures, but the largest, again in `F64`.
#[test]
fn cases_and_gradients_in_double_precision() {
    let all = [
        ("parity", parity::CASES),
        ("ops", ops::CASES),
        ("tensor", tensor::CASES),
    ];
    for dev in wide_and_narrow().0 {
        let fx = io::from_bytes(FIXTURES, &dev).unwrap();
        let mut run = 0;
        for (file, cases) in all {
            for (name, f) in cases {
                let name = format!("{file}.{name}");
                let inputs = (0..).map_while(|i| fx.get(&format!("{name}.x{i}")));
                let xs: Vec<Tensor> = inputs.map(Tensor::requires_grad).collect();
                if xs.is_empty() {
                    continue;
                }
                run += 1;
                let loose = F32_ARGUMENTS.iter().find(|(n, _)| *n == name);
                let tol = loose.map_or(1e-12, |(_, tol)| *tol);
                let y = f(&xs);
                close(&name, &y, &fx[&format!("{name}.y")], tol);
                let grads = (&y * &fx[&format!("{name}.w")]).sum().backward();
                for (i, x) in xs.iter().enumerate() {
                    let zeros = Tensor::zeros(x.shape(), &dev).to_dtype(DType::F64);
                    let got = grads.get(x).unwrap_or(&zeros);
                    let want = &fx[&format!("{name}.g{i}")];
                    close(&format!("{name} grad {i}"), got, want, 4.0 * tol);
                }
            }
        }
        let stored = fx.keys().filter(|k| k.ends_with(".x0")).count();
        assert_eq!(run, stored, "cases with a fixture that no test runs");
        assert!(run > 180, "only {run} cases");
    }
}

/// The digits of every function, relative to each value, which the cases above do not see where
/// it is small.
#[test]
fn functions_keep_their_digits() {
    type Function = (&'static str, fn(&Tensor) -> Tensor);
    let functions: &[Function] = &[
        ("exp", Tensor::exp),
        ("tanh", Tensor::tanh),
        ("log", Tensor::ln),
        ("log1p", Tensor::log1p),
        ("expm1", Tensor::expm1),
        ("sinh", Tensor::sinh),
        ("cosh", Tensor::cosh),
        ("asinh", Tensor::asinh),
        ("atan", Tensor::atan),
        ("asin", Tensor::asin),
        ("acos", Tensor::acos),
        ("atanh", Tensor::atanh),
        ("acosh", Tensor::acosh),
        ("erf", Tensor::erf),
        ("erfc", Tensor::erfc),
        ("sin", Tensor::sin),
        ("cos", Tensor::cos),
    ];
    for dev in wide_and_narrow().0 {
        let fx = fixtures(&dev);
        for (name, f) in functions {
            let got = f(&fx(&format!("digits.{name}.x")));
            let want = fx(&format!("digits.{name}.y"));
            if let Err(e) = got.check_close(&want, Tolerance::relative(4e-15)) {
                panic!("{name} on {dev:?}: {e}");
            }
        }
    }
}

/// What the float64 tests of ONNX ask of `Log1p` and `LogSoftmax`. Written out as ONNX expands it
/// (exponentials, their sum and a logarithm) the second fails in `float64` too, where 1 + 8.5e-18
/// is 1: only the operation can be right.
#[test]
fn tiny_logarithms() {
    for dev in wide_and_narrow().0 {
        let x = Tensor::from_f64(vec![0.0, -40.0, -39.5], &[1, 3], &dev);
        let rest = (-40f64).exp() + (-39.5f64).exp();
        let y = x.log_softmax(-1);
        let got = y.to_vec_f64();
        assert!((got[0] + rest).abs() < 1e-15 * rest, "{got:?} on {dev:?}");
        assert_eq!(1.0 + rest, 1.0, "the case that a plain sum cannot tell");
        let near = Tensor::from_f64(vec![-1.0 + 2f64.powi(-50)], &[1], &dev);
        assert_eq!(near.log1p().to_vec_f64(), [-50.0 * 2f64.ln()], "{dev:?}");
    }
}

#[test]
fn numbers_keep_their_digits() {
    for dev in wide_and_narrow().0 {
        let x = Tensor::from_f64(vec![1.0, 3.0], &[2], &dev);
        let x = x.requires_grad();
        assert_eq!(x.mul_f64(0.1).to_vec_f64(), [0.1, 3.0 * 0.1]);
        assert_eq!(x.add_f64(0.1).to_vec_f64(), [1.1, 3.1]);
        assert_eq!(x.maximum(1.1).to_vec_f64(), [1.1, 3.0]);
        assert_eq!((&x / 3.0).to_vec_f64(), [1.0 / 3.0, 1.0]);
        assert_eq!(
            (&x * 0.1).to_vec_f64()[0],
            0.1f32 as f64,
            "operators take f32"
        );
        assert_eq!(x.mean().item_f64(), 2.0);
        let g = x.mul_f64(0.1).sum().backward();
        assert_eq!(g.get(&x).unwrap().to_vec_f64(), [0.1, 0.1]);

        // Beyond what `F32` can hold, or tell apart.
        let far = Tensor::from_f64(vec![1e300, -1e300, f64::INFINITY, f64::NAN], &[4], &dev);
        assert_eq!(far.is_finite().to_vec_i32(), [1, 1, 0, 0]);
        assert_eq!(far.is_inf().to_vec_i32(), [0, 0, 1, 0]);
        assert_eq!(far.is_nan().to_vec_i32(), [0, 0, 0, 1]);
        let tiny = Tensor::from_f64(vec![1e-300, 0.0], &[2], &dev);
        assert_eq!(tiny.to_dtype(DType::Bool).to_vec_i32(), [1, 0]);
        let near = Tensor::from_f64(vec![1.0, 1.0 + 1e-12, 1.0 + 1e-13], &[3], &dev);
        assert_eq!(near.argmax(), [1]);
        assert_eq!(near.argmax_axis(0).to_vec_i32(), [1]);
        assert_eq!(near.sort(0, true).1.to_vec_i32(), [1, 2, 0]);
        assert_eq!(near.unique(true, None).counts.to_vec_i32(), [1, 1, 1]);
        assert!(near.to_string().contains("1.000000000001"), "{near}");
        assert_eq!(near.to_dtype(DType::I32).to_vec_i32(), [1, 1, 1]);
        let odd = Tensor::from_f64(vec![16777217.0, -16777217.9], &[2], &dev);
        assert_eq!(odd.to_vec_i32(), [16777217, -16777217]);
    }
}

#[test]
fn types_of_results() {
    use DType::*;
    for dev in devices() {
        let wide = dev.computes(F64);
        assert_eq!((dev.computes(I64), dev.computes(U64)), (wide, wide));
        assert!(dev.computes(F32) && dev.computes(I32) && !dev.computes(F16));
        let of = |t: DType| Tensor::from_vec(vec![1.0, 2.0], &[2], &dev).to_dtype(t);
        let pick = |a, b| if wide { a } else { b };
        for (a, b, want) in [
            (F64, F64, F64),
            (F64, I64, F64),
            (F64, F32, pick(F64, F32)),
            (F16, F64, pick(F64, F32)),
            (F32, I64, F32),
            (F16, U64, F16),
            (I64, I64, pick(I64, I32)),
            (I64, I32, pick(I64, I32)),
            (U8, I64, pick(I64, I32)),
            (U64, U64, pick(U64, I32)),
            (U64, I32, pick(U64, I32)),
            (U64, I64, pick(I64, I32)),
            (Bool, Bool, I32),
        ] {
            for (a, b) in [(a, b), (b, a)] {
                let y = &of(a) + &of(b);
                assert_eq!(y.dtype(), want, "{a:?} + {b:?} on {dev:?}");
                let two = |t| if t == Bool { 1.0 } else { 2.0 };
                assert_eq!(
                    y.to_vec(),
                    [2.0, two(a) + two(b)],
                    "{a:?} + {b:?} on {dev:?}"
                );
                assert_eq!(Tensor::cat(&[&of(a), &of(b)], 0).to_vec().len(), 4);
            }
        }
        // Operations that only move elements keep the type and the values everywhere, except that
        // joining tensors promotes them, as arithmetic does.
        const CAT: usize = 6;
        for t in [F64, I64, U64] {
            let joined = if t == F64 { F64 } else { pick(t, I32) };
            let x = Tensor::from_vec((0..24).map(|v| v as f32).collect(), &[2, 3, 4], &dev);
            let (x, y) = (&x, &x.to_dtype(t));
            let moves: [fn(&Tensor) -> Tensor; 8] = [
                |x| x.permute(&[2, 0, 1]),
                |x| x.transpose(1, 2),
                |x| x.slice(&s![.., 1..;2, ..;-3]),
                |x| x.pad(&[(1, 0), (0, 2), (1, 1)]),
                |x| x.reshape(&[2, 1, 12]).expand(&[2, 3, 12]),
                |x| x.index_select(1, &[2, 0]),
                |x| Tensor::cat(&[x, x, x], 1),
                |x| x.take_axis(0, &Tensor::from_i32(vec![1, 0, 1], &[3], x.device())),
            ];
            for (i, f) in moves.iter().enumerate() {
                let (got, want) = (f(y), f(x));
                let ty = if i == CAT { joined } else { t };
                assert_eq!(
                    (got.dtype(), got.shape()),
                    (ty, want.shape()),
                    "move {i} on {dev:?}"
                );
                assert_eq!(got.to_vec(), want.to_vec(), "move {i} of {t:?} on {dev:?}");
            }
        }
    }
}

/// GPUs still compute in 32 bits, and say so in the type of integers.
#[test]
fn devices_of_32_bits_round() {
    for dev in wide_and_narrow().1 {
        let x = Tensor::from_f64(vec![0.1, 1.0], &[2], &dev);
        assert_eq!(x.to_vec_f64(), [0.1, 1.0], "stored whole on {dev:?}");
        let y = &x + &x;
        assert_eq!(y.dtype(), DType::F64);
        assert_eq!(y.to_vec_f64(), [0.2f32 as f64, 2.0], "{dev:?}");
        assert_eq!(
            x.mul_f64(0.5).to_vec_f64(),
            [0.05f32 as f64, 0.5],
            "{dev:?}"
        );
        let i = Tensor::from_i64(vec![1 << 40, 5], &[2], &dev);
        assert_eq!(i.to_vec_i64(), [1 << 40, 5], "stored whole on {dev:?}");
        let sum = &i + 0.0;
        assert_eq!(
            (sum.dtype(), sum.to_vec_i64()),
            (DType::I32, vec![i32::MAX as i64, 5])
        );
    }
}

#[track_caller]
fn same(what: &str, got: &Tensor, want: &Tensor) {
    assert_eq!(got.shape(), want.shape(), "{what} on {:?}", got.device());
    assert_eq!(
        got.to_vec_i64(),
        want.to_vec_i64(),
        "{what} on {:?}",
        got.device()
    );
}

#[test]
fn integers_use_all_their_bits() {
    for dev in wide_and_narrow().0 {
        let all = fixtures(&dev);
        let v = |name: &str| all(&format!("int.{name}"));
        let (a, b, shift) = (&v("a"), &v("b"), &v("s"));
        for (name, got) in [
            ("add", a + b),
            ("sub", a - b),
            ("mul", a * b),
            ("neg", a.neg()),
            ("abs", a.abs()),
            ("fmod", a.fmod(b)),
            ("remainder", a.remainder(b)),
            ("pow", a.pow(shift)),
            ("shl", a << shift),
            ("shr", a >> shift),
            ("xor", a ^ b),
            ("max", a.maximum(b)),
            ("min", a.minimum(b)),
            ("sign", a.sign()),
        ] {
            assert_eq!(got.dtype(), DType::I64, "{name}");
            same(name, &got, &v(name));
        }
        same("lt", &a.lt(b), &v("lt"));
        same("le", &a.le(b), &v("le"));
        let mixed = Tensor::where_(&shift.remainder(3).eq(0), a, b);
        same("eq", &a.eq(&mixed), &v("eq"));
        let m = a.reshape(&[4, 8, 2]);
        for d in 0..3 {
            let axis = d as isize;
            same("sum", &m.sum_axis(axis), &v(&format!("sum{d}")));
            same("prod", &m.prod_axis(axis), &v(&format!("prod{d}")));
            same("max", &m.max_axis(axis), &v(&format!("max{d}")));
            same("min", &m.min_axis(axis), &v(&format!("min{d}")));
            let cumsum = m.cumsum(axis, false, false);
            same("cumsum", &cumsum, &v(&format!("cumsum{d}")));
        }

        // Neighbours that `f64` cannot tell apart.
        let c = &v("close");
        let (sorted, order) = c.sort(0, false);
        same("sort", &sorted, &v("close_sorted"));
        same("sort order", &order, &v("close_order"));
        same("unique", &c.unique(true, None).values, &v("close_unique"));
        assert_eq!(c.argmax()[0] as i64, v("close_argmax").to_vec_i64()[0]);
        same(
            "argmax_axis",
            &c.argmax_axis(0).reshape(&[]),
            &v("close_argmax"),
        );
        let idx = Tensor::from_i32(vec![3, 0, 3, 1], &[4], &dev);
        let src = a.narrow(0, 8, 4);
        for (name, op) in [
            ("sum", ScatterReduce::Sum),
            ("prod", ScatterReduce::Prod),
            ("amax", ScatterReduce::Max),
            ("amin", ScatterReduce::Min),
        ] {
            let got = c.scatter_reduce(0, &idx, &src, op, true);
            assert_eq!(got.dtype(), DType::I64, "{name}");
            same(name, &got, &v(&format!("scatter_{name}")));
        }
        let few = Tensor::from_i64(vec![-3, 10, 1 << 50], &[3], &dev);
        let mean = few.scatter_reduce(
            0,
            &Tensor::from_i32(vec![0, 1], &[2], &dev),
            &Tensor::from_i64(vec![-4, 1], &[2], &dev),
            ScatterReduce::Mean,
            true,
        );
        assert_eq!(mean.to_vec_i64(), [-4, 5, 1 << 50], "means round down");
        assert!(
            c.to_string().contains(&((1i64 << 60) + 7).to_string()),
            "{c}"
        );
        let more = few.add_f64((1i64 << 40) as f64);
        assert_eq!(more.to_vec_i64(), [(1 << 40) - 3, (1 << 40) + 10, (1 << 50) + (1 << 40)]);
        assert_eq!(few.add_f64(0.5).dtype(), DType::F32);
        assert_eq!(
            few.maximum(1i64 << 45).to_vec_i64(),
            [1 << 45, 1 << 45, 1 << 50]
        );

        // Conversions.
        same(
            "from floats",
            &v("floats").to_dtype(DType::I64),
            &v("trunc"),
        );
        assert_eq!(
            b.to_dtype(DType::F64).to_vec_f64(),
            v("as_f64").to_vec_f64()
        );
        same("to I8", &a.to_dtype(DType::I8), &v("low8"));
        same("to U8", &a.to_dtype(DType::U8), &v("low8u"));
        assert_eq!(a.to_dtype(DType::U32).to_bytes(), v("low32").to_bytes());
        same("U32 to I64", &v("low32").to_dtype(DType::I64), &v("low32"));
        assert_eq!(a.to_dtype(DType::U64).to_bytes(), a.to_bytes());
        let clamped: Vec<i32> = a
            .to_vec_i64()
            .iter()
            .map(|v| (*v).clamp(i32::MIN as i64, i32::MAX as i64) as i32)
            .collect();
        assert_eq!(a.to_vec_i32(), clamped, "I32 saturates");
    }
}

#[test]
fn unsigned_integers() {
    for dev in wide_and_narrow().0 {
        let all = fixtures(&dev);
        let v = |name: &str| all(&format!("int.u.{name}"));
        let (a, b) = (&v("a"), &v("b"));
        let shift = &all("int.s").to_dtype(DType::I32);
        let square = a.reshape(&[8, 8]);
        for (name, got) in [
            ("add", a + b),
            ("mul", a * b),
            ("rem", a.fmod(b)),
            ("shr", a >> shift),
            ("lt", a.lt(b).to_dtype(DType::U64)),
            ("max", square.max_axis(1).reshape(&[8])),
            ("min", square.min_axis(0).reshape(&[8])),
            ("sum", square.sum_axis(1).reshape(&[8])),
            ("sorted", a.sort(0, false).0),
        ] {
            assert_eq!(got.dtype(), DType::U64, "{name}");
            assert_eq!(got.to_bytes(), v(name).to_bytes(), "{name} on {dev:?}");
        }
        let top = Tensor::from_bytes(&u64::MAX.to_le_bytes(), &[1], DType::U64, &dev);
        assert!(top.to_string().contains("18446744073709551615"), "{top}");
        assert_eq!((&top >> 63).to_vec_i64(), [1]);
        assert_eq!((!&top).to_vec_i64(), [0]);
        assert_eq!(top.to_vec_f64(), [2f64.powi(64)]);
    }
}

/// Large enough to split among threads, on one and on several, against plain loops.
#[cfg(not(target_arch = "wasm32"))] // Browsers have no threads.
#[test]
fn kernels_at_size() {
    let mut rng = Rng::new(3);
    let mut random = |n: usize| -> Vec<f64> {
        (0..n)
            .map(|_| rng.normal() as f64 + rng.normal() as f64 * 1e-9)
            .collect()
    };
    let (m, k, n) = (70, 130, 90);
    let (a, b) = (random(m * k), random(k * n));
    let mut want = vec![0.0; m * n];
    for (i, row) in want.chunks_mut(n).enumerate() {
        for (j, v) in row.iter_mut().enumerate() {
            *v = (0..k).map(|l| a[i * k + l] * b[l * n + j]).sum();
        }
    }
    let big = random(3 * 40 * 1000);
    let dev = Device::cpu();
    for threads in [1, 3] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        pool.install(|| {
            let of = |v: &[f64], shape: &[usize]| Tensor::from_f64(v.to_vec(), shape, &dev);
            let want = of(&want, &[m, n]);
            let (a, b) = (of(&a, &[m, k]), of(&b, &[k, n]));
            close("matmul", &a.matmul(&b), &want, 1e-13);
            let bt = b.transpose(0, 1);
            close("matmul_t", &a.matmul_t(&bt), &want, 1e-13);
            let batch = |t: &Tensor| {
                let shape = [&[5], t.shape()].concat();
                t.expand(&shape)
            };
            close(
                "batches",
                &batch(&a).matmul(&batch(&b)),
                &batch(&want),
                1e-13,
            );

            let x = of(&big, &[3, 40, 1000]);
            let at = |i: usize, j: usize, l: usize| big[(i * 40 + j) * 1000 + l];
            type Fold = (
                &'static str,
                f64,
                fn(f64, f64) -> f64,
                fn(&Tensor, isize) -> Tensor,
            );
            let folds: [Fold; 3] = [
                ("sum", 0.0, |x, y| x + y, |t, d| t.sum_axis(d)),
                ("max", f64::MIN, f64::max, |t, d| t.max_axis(d)),
                ("min", f64::MAX, f64::min, |t, d| t.min_axis(d)),
            ];
            for (name, first, f, reduce) in folds {
                let one = |d: usize| -> Vec<f64> {
                    let [x, y, z] = [3, 40, 1000];
                    match d {
                        0 => (0..y * z)
                            .map(|p| (0..x).fold(first, |s, i| f(s, at(i, p / z, p % z))))
                            .collect(),
                        1 => (0..x * z)
                            .map(|p| (0..y).fold(first, |s, j| f(s, at(p / z, j, p % z))))
                            .collect(),
                        _ => (0..x * y)
                            .map(|p| (0..z).fold(first, |s, l| f(s, at(p / y, p % y, l))))
                            .collect(),
                    }
                };
                for d in 0..3 {
                    let got = reduce(&x, d as isize);
                    close(name, &got, &of(&one(d), got.shape()), 1e-13);
                }
            }
            let moved = x.permute(&[2, 0, 1]).to_vec_f64();
            let right = moved
                .iter()
                .enumerate()
                .all(|(p, v)| *v == at(p / 40 % 3, p % 40, p / 120));
            assert!(right, "permute");
            let broadcast = &x * &x.narrow(1, 3, 1);
            let right = broadcast.to_vec_f64().iter().enumerate().all(|(p, v)| {
                let (i, j, l) = (p / 40_000, p / 1000 % 40, p % 1000);
                *v == at(i, j, l) * at(i, 3, l)
            });
            assert!(right, "broadcast");
        });
    }
}

/// A model of `F64` parameters trains in `F64`: 20 steps against PyTorch.
#[test]
fn training_in_double_precision() {
    for dev in wide_and_narrow().0 {
        let v = fixtures(&dev);
        let mut layer = Linear::new(4, 3, true, &mut Rng::new(1), &dev);
        layer.weight = Param::new(&v("train.w"));
        layer.bias = Some(Param::new(&v("train.b")));
        let mut opt = Sgd::new(layer.params(), 0.0625, 0.875);
        for want in v("train.losses").to_vec_f64() {
            let loss = layer.forward(&v("train.x")).tanh().mse(&v("train.y"));
            let got = loss.item_f64();
            assert!(
                (got - want).abs() < 1e-13,
                "loss {got}, not {want}, on {dev:?}"
            );
            opt.step(&loss.backward());
        }
        close("weight", &layer.weight.get(), &v("train.final_w"), 1e-13);
        close(
            "bias",
            &layer.bias.unwrap().get(),
            &v("train.final_b"),
            1e-13,
        );

        // A layer with parameters in `F32` gives the type of the wider side.
        let norm = LayerNorm::new(4, &dev);
        let y = norm.forward(&v("train.x"));
        assert_eq!(y.dtype(), DType::F64);
        let row: f64 = y.to_vec_f64()[..4].iter().sum();
        assert!(row.abs() < 1e-14, "{row}");
    }
}

/// Decoder operations have fast paths for `F32` that must leave `F64` alone, and the cache writes
/// rows of two words per element in place.
#[test]
fn decoders_in_double_precision() {
    for dev in wide_and_narrow().0 {
        let (heads, time, d) = (2, 7, 4);
        let make = |seed: f64| {
            let n = heads * time * d;
            let v = (0..n).map(|i| (i as f64 * 0.37 + seed).sin()).collect();
            Tensor::from_f64(v, &[1, heads, time, d], &dev)
        };
        let (q, k, v) = (make(0.1), make(1.2), make(2.3));
        let (qs, ks, vs) = (q.to_vec_f64(), k.to_vec_f64(), v.to_vec_f64());
        let mut want = vec![0.0; qs.len()];
        for (h, i) in (0..heads).flat_map(|h| (0..time).map(move |i| (h, i))) {
            let row = |t: usize| (h * time + t) * d;
            let score = |t: usize| -> f64 {
                let dot: f64 = (0..d).map(|c| qs[row(i) + c] * ks[row(t) + c]).sum();
                (dot / (d as f64).sqrt()).exp()
            };
            let total: f64 = (0..=i).map(score).sum();
            for c in 0..d {
                want[row(i) + c] = (0..=i).map(|t| score(t) / total * vs[row(t) + c]).sum();
            }
        }
        let want = Tensor::from_f64(want, &[1, heads, time, d], &dev);
        close(
            "attention",
            &attention(&q, &k, &v, None, true, None),
            &want,
            1e-14,
        );
        let mut cache = KvCache::new();
        let steps: Vec<Tensor> = (0..time)
            .map(|t| {
                let at = |x: &Tensor| x.narrow(2, t, 1);
                cache.attention(&at(&q), &at(&k), &at(&v), true, None)
            })
            .collect();
        let steps = Tensor::cat(&steps.iter().collect::<Vec<_>>(), 2);
        close("cached attention", &steps, &want, 1e-14);
        let (kept, _) = cache.get().unwrap();
        assert_eq!(kept.to_bytes(), k.to_bytes(), "the cache on {dev:?}");

        let scale = Tensor::from_f64(vec![0.1, 0.2, 0.3, 0.4], &[d], &dev);
        let norm: Vec<f64> = qs
            .chunks(d)
            .flat_map(|r| {
                let mean = r.iter().map(|v| v * v).sum::<f64>() / d as f64;
                let by = (mean + 0.5).sqrt();
                (0..d).map(move |c| r[c] / by * [0.1, 0.2, 0.3, 0.4][c])
            })
            .collect();
        let norm = Tensor::from_f64(norm, q.shape(), &dev);
        close("rms_norm", &q.rms_norm(&scale, 0.5), &norm, 1e-15);
        let gated = qs.iter().zip(&ks).map(|(x, y)| x / (1.0 + (-x).exp()) * y);
        let gated = Tensor::from_f64(gated.collect(), q.shape(), &dev);
        close("swiglu", &q.swiglu(&k), &gated, 1e-15);
        // Its tables are `F32`: the type is what matters here.
        assert_eq!(Rope::new(d, 1e4).apply(&q, 3).dtype(), DType::F64);
    }
}

/// Finite differences of a composition, which `F32` could not check to this precision.
#[test]
fn gradients_match_differences() {
    let dev = Device::cpu();
    let x: Vec<f64> = (0..12).map(|i| (i as f64 * 0.7).sin()).collect();
    let f = |x: &Tensor| {
        let y = x.softmax(-1).matmul(&x.transpose(0, 1)).gelu_erf();
        (&y.logsumexp_axis(1) * &x.normalize(&[1], 1e-5).narrow(1, 0, 1)).sum()
    };
    let at = |v: &[f64]| Tensor::from_f64(v.to_vec(), &[3, 4], &dev);
    let leaf = at(&x).requires_grad();
    let grad = f(&leaf).backward().get(&leaf).unwrap().to_vec_f64();
    for (i, g) in grad.iter().enumerate() {
        let moved = |h: f64| {
            let mut x = x.clone();
            x[i] += h;
            f(&at(&x)).item_f64()
        };
        let h = 1e-5;
        let slope = (moved(h) - moved(-h)) / (2.0 * h);
        assert!((g - slope).abs() < 1e-9, "{i}: {g}, not {slope}");
    }
}
