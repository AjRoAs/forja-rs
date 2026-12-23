//! Slices, selections, statistics, bits, remainders and trigonometric functions against PyTorch, on
//! the CPU and on every GPU. Fixtures come from scripts/gen_tensor_fixtures.py.
#![cfg_attr(target_arch = "wasm32", allow(unused_imports))]

use forja::nn::Embedding;
use forja::{
    DType, Device, PadMode, PrintOptions, Rng, ScatterReduce, Slice, Status, Tensor, Tolerance, io,
    s,
};
use std::collections::BTreeMap;
#[cfg(target_arch = "wasm32")]
use wasm_bindgen_test::wasm_bindgen_test as test;

#[path = "cases/tensor.rs"]
mod cases;
use cases::CASES;

const FIXTURES: &[u8] = include_bytes!("data/torch_tensor.safetensors");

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

#[track_caller]
fn close(what: &str, got: &Tensor, want: &Tensor, tol: f32) {
    let scale = want.to_vec().iter().fold(1.0f32, |m, v| m.max(v.abs()));
    if let Err(e) = got.check_close(want, Tolerance::absolute((tol * scale) as f64)) {
        panic!("{what} on {:?}: {e}", got.device());
    }
}

/// The fixtures without gradients on `dev`, by the name after `values.`.
fn values(dev: &Device) -> impl Fn(&str) -> Tensor {
    let fx: BTreeMap<String, Tensor> = io::from_bytes(FIXTURES, dev).unwrap();
    move |name| fx[&format!("values.{name}")].clone()
}

#[track_caller]
fn same(what: &str, got: &Tensor, want: &Tensor) {
    if let Err(e) = got.check_close(want, Tolerance::EXACT) {
        panic!("{what} on {:?}: {e}", got.device());
    }
}

#[test]
fn cases_and_gradients() {
    for dev in devices() {
        let fx = io::from_bytes(FIXTURES, &dev).unwrap();
        for (name, f) in CASES {
            let inputs = (0..).map_while(|i| fx.get(&format!("{name}.x{i}")));
            let xs: Vec<Tensor> = inputs.map(Tensor::requires_grad).collect();
            assert!(!xs.is_empty(), "no fixture for {name}");
            let y = f(&xs);
            close(name, &y, &fx[&format!("{name}.y")], 1e-5);
            let grads = (&y * &fx[&format!("{name}.w")]).sum().backward();
            for (i, x) in xs.iter().enumerate() {
                let zeros = Tensor::zeros(x.shape(), x.device());
                let got = grads.get(x).unwrap_or(&zeros);
                close(
                    &format!("{name} grad {i}"),
                    got,
                    &fx[&format!("{name}.g{i}")],
                    2e-5,
                );
            }
        }
    }
}

#[test]
fn every_fixture_is_tested() {
    let fx = io::from_bytes(FIXTURES, &Device::cpu()).unwrap();
    for name in fx.keys().filter_map(|k| k.strip_suffix(".x0")) {
        assert!(
            CASES.iter().any(|c| c.0 == name),
            "fixture {name} is unused"
        );
    }
}

#[test]
fn integers_use_all_their_bits() {
    for dev in devices() {
        let v = values(&dev);
        let (a, b, shift) = (&v("int.a"), &v("int.b"), &v("int.s"));
        same("and", &(a & b), &v("int.and"));
        same("or", &(a | b), &v("int.or"));
        same("xor", &(a ^ b), &v("int.xor"));
        same("not", &!a, &v("int.not"));
        same("shl", &(a << shift), &v("int.shl"));
        same("shr", &(a >> shift), &v("int.shr"));
        same("fmod", &a.fmod(b), &v("int.fmod"));
        same("remainder", &a.remainder(b), &v("int.remainder"));
        same("pow", &a.pow(shift), &v("int.pow"));
        same("pow by a number", &v("int.p").pow(3), &v("int.p3"));
        // Sorting and medians of integers that `f32` cannot tell apart.
        assert_eq!(
            v("int.big").sort(0, false).1.to_vec_i32(),
            [1, 0, 3, 2],
            "{dev:?}"
        );

        let few = Tensor::from_i32(vec![1, -1, 2, 0, -2, 5], &[6], &dev);
        assert_eq!(few.pow(-1).to_vec_i32(), [1, -1, 0, 0, 0, 0], "{dev:?}");
        assert_eq!(few.pow(-2).to_vec_i32(), [1, 1, 0, 0, 0, 0], "{dev:?}");
        assert_eq!(few.fmod(0).to_vec_i32(), [0; 6], "{dev:?}");
        assert_eq!((&few >> -1).to_vec_i32(), [0, -1, 0, 0, -1, 0], "{dev:?}");
        assert_eq!((&few << -1).to_vec_i32(), [0; 6], "{dev:?}");
    }
}

#[test]
fn bits_keep_narrow_and_unsigned_types() {
    for dev in devices() {
        let bytes = Tensor::from_bytes(&[0, 1, 0x80, 0xff, 0x5a, 7, 9, 200], &[8], DType::U8, &dev);
        let not = !&bytes;
        assert_eq!(
            (not.dtype(), not.to_bytes()),
            (DType::U8, vec![255, 254, 127, 0, 165, 248, 246, 55])
        );
        let low = &bytes & 0x0f;
        assert_eq!(
            (low.dtype(), low.to_bytes()),
            (DType::U8, vec![0, 1, 0, 15, 10, 7, 9, 8])
        );
        assert_eq!(
            (&bytes << 1).to_vec_i32(),
            [0, 2, 256, 510, 180, 14, 18, 400],
            "{dev:?}"
        );

        // Values beyond `I32`, which arithmetic would saturate.
        let words = [0u32, 1, 0x8000_0000, 0xffff_ffff, 0xdead_beef];
        let u = Tensor::from_bytes(bytemuck::cast_slice(&words), &[5], DType::U32, &dev);
        let read = |t: Tensor| -> Vec<u32> {
            assert_eq!(t.dtype(), DType::U32);
            bytemuck::pod_collect_to_vec(&t.to_bytes())
        };
        let each = |f: fn(u32) -> u32| words.map(f).to_vec();
        assert_eq!(read(&u ^ -1), each(|w| !w), "{dev:?}");
        assert_eq!(read(&u & 0x7fff_ffff), each(|w| w & 0x7fff_ffff), "{dev:?}");
        for k in [0, 1, 4, 31, 32, 40] {
            let by = |f: fn(u32, u32) -> Option<u32>| {
                words.map(|w| f(w, k as u32).unwrap_or(0)).to_vec()
            };
            assert_eq!(read(&u >> k), by(u32::checked_shr), "u32 >> {k} on {dev:?}");
            assert_eq!(read(&u << k), by(u32::checked_shl), "u32 << {k} on {dev:?}");
        }
    }
}

#[test]
fn numbers_compare_and_logic_combines() {
    for dev in devices() {
        let x = Tensor::from_vec(vec![-1.0, 0.0, 0.5, 2.0, f32::NAN], &[5], &dev);
        let bools = |t: Tensor| {
            assert_eq!(t.dtype(), DType::Bool);
            t.to_vec_i32()
        };
        assert_eq!(bools(x.gt(0.0)), [0, 0, 1, 1, 0], "{dev:?}");
        assert_eq!(bools(x.ge(0)), [0, 1, 1, 1, 0], "{dev:?}");
        assert_eq!(bools(x.lt(0.5)), [1, 1, 0, 0, 0], "{dev:?}");
        assert_eq!(bools(x.le(0.5)), [1, 1, 1, 0, 0], "{dev:?}");
        assert_eq!(bools(x.eq(2)), [0, 0, 0, 1, 0], "{dev:?}");
        assert_eq!(bools(x.ne(2)), [1, 1, 1, 0, 1], "{dev:?}");
        let i = Tensor::from_i32(vec![1, 2, i32::MAX, i32::MAX - 1], &[4], &dev);
        assert_eq!(bools(i.gt(1.5)), [0, 1, 1, 1], "{dev:?}");
        assert_eq!(bools(i.eq(i32::MAX)), [0, 0, 1, 0], "{dev:?}");
        assert_eq!(i.minimum(2).to_vec_i32(), [1, 2, 2, 2], "{dev:?}");

        let a = Tensor::from_i32(vec![1, 1, 0, 0], &[2, 2], &dev).to_dtype(DType::Bool);
        let b = Tensor::from_i32(vec![1, 0, 1, 0], &[2, 2], &dev).to_dtype(DType::Bool);
        assert_eq!(bools(&a & &b), [1, 0, 0, 0], "{dev:?}");
        assert_eq!(bools(&a | &b), [1, 1, 1, 0], "{dev:?}");
        assert_eq!(bools(&a ^ &b), [0, 1, 1, 0], "{dev:?}");
        assert_eq!(bools(!&a), [0, 0, 1, 1], "{dev:?}");
        assert_eq!(bools(a.any_axis(1)), [1, 0], "{dev:?}");
        assert_eq!(bools(a.all_axis(0)), [0, 0], "{dev:?}");
        assert_eq!(
            (bools(a.any()), bools(a.all())),
            (vec![1], vec![0]),
            "{dev:?}"
        );
        assert_eq!(
            (bools(x.any()), bools(x.all())),
            (vec![1], vec![0]),
            "{dev:?}"
        );
        let empty = Tensor::zeros(&[0], &dev);
        assert_eq!(
            (bools(empty.any()), bools(empty.all())),
            (vec![0], vec![1]),
            "{dev:?}"
        );
    }
}

#[test]
fn nan_infinities_and_zeros() {
    for dev in devices() {
        let v = values(&dev);
        let (x, y) = (&v("pair.x"), &v("pair.y"));
        for (name, got) in [
            ("atan2", x.atan2(y)),
            ("hypot", x.hypot(y)),
            ("fmod", x.fmod(y)),
            ("remainder", x.remainder(y)),
            ("maximum", x.maximum(y)),
            ("minimum", x.minimum(y)),
        ] {
            let want = v(&format!("pair.{name}"));
            if let Err(e) = got.check_close(&want, Tolerance::relative(3e-7)) {
                panic!(
                    "{name} of {:?} and {:?} on {dev:?}: {e}",
                    x.to_vec(),
                    y.to_vec()
                );
            }
        }
        let n = &v("nan.x");
        let (max, min) = (n.max_with_indices(1), n.min_with_indices(1));
        let (cummax, cummin, median) = (n.cummax(1), n.cummin(1), n.median(1));
        for (name, (got, at)) in [
            ("max", max),
            ("min", min),
            ("cummax", cummax),
            ("cummin", cummin),
            ("median", median),
        ] {
            same(name, &got, &v(&format!("nan.{name}")));
            same(
                &format!("{name} index"),
                &at,
                &v(&format!("nan.{name}_index")),
            );
        }
        assert!(
            n.max().item().is_nan() && n.min().item().is_nan(),
            "{dev:?}"
        );
        assert!(!n.nan_max().item().is_nan(), "{dev:?}");
        let ties = &v("ties.x");
        same("cummax index", &ties.cummax(1).1, &v("ties.cummax_index"));
        same("cummin index", &ties.cummin(1).1, &v("ties.cummin_index"));

        let odd = Tensor::from_vec(
            vec![
                1.0,
                f32::NAN,
                f32::INFINITY,
                f32::NEG_INFINITY,
                -f32::NAN,
                0.0,
            ],
            &[6],
            &dev,
        );
        assert_eq!(odd.is_nan().to_vec_i32(), [0, 1, 0, 0, 1, 0], "{dev:?}");
        assert_eq!(odd.is_inf().to_vec_i32(), [0, 0, 1, 1, 0, 0], "{dev:?}");
        assert_eq!(odd.is_finite().to_vec_i32(), [1, 0, 0, 0, 0, 1], "{dev:?}");
        assert_eq!(
            odd.is_close(&odd, 1e-5, 1e-8).to_vec_i32(),
            [1, 0, 1, 1, 0, 1],
            "{dev:?}"
        );
        assert_eq!(
            odd.is_close(1.000001, 1e-5, 0.0).to_vec_i32(),
            [1, 0, 0, 0, 0, 0],
            "{dev:?}"
        );
        assert_eq!(
            odd.is_close(f32::INFINITY, 1e-5, 0.0).to_vec_i32(),
            [0, 0, 1, 0, 0, 0],
            "{dev:?}"
        );
        let all_nan = Tensor::full(f32::NAN, &[2, 3], &dev);
        assert!(
            all_nan.nan_max_axis(1).to_vec().iter().all(|v| v.is_nan()),
            "{dev:?}"
        );
        assert!(
            odd.narrow(0, 2, 1).all_close(f32::INFINITY, 0.0, 0.0)
                && !odd.all_close(&odd, 1.0, 1.0)
        );
    }
}

#[test]
fn functions_keep_their_digits() {
    for dev in devices() {
        let v = values(&dev);
        for (name, f) in [
            ("log1p", Tensor::log1p as fn(&Tensor) -> Tensor),
            ("sinh", Tensor::sinh),
            ("cosh", Tensor::cosh),
            ("asinh", Tensor::asinh),
            ("acosh", Tensor::acosh),
            ("atanh", Tensor::atanh),
            ("asin", Tensor::asin),
            ("acos", Tensor::acos),
            ("atan", Tensor::atan),
        ] {
            let (x, want) = (
                v(&format!("digits.{name}.x")),
                v(&format!("digits.{name}.y")),
            );
            // Shaders may compute `exp` with an error of 3 + 2|x| ulp, 5e-6 for the largest x here
            // and doubled by the square.
            if let Err(e) = f(&x).check_close(&want, Tolerance::relative(1e-5)) {
                panic!("{name} on {dev:?}: {e}");
            }
        }
        let (a, b) = (&v("digits2.a"), &v("digits2.b"));
        a.atan2(b)
            .assert_close(&v("digits2.atan2"), Tolerance::relative(5e-7));
        a.hypot(b)
            .assert_close(&v("digits2.hypot"), Tolerance::relative(5e-7));
        // Exact, also when the quotient has more digits than an `f32`.
        same("fmod", &a.fmod(b), &v("digits2.fmod"));
    }
}

#[test]
fn slices_reach_what_python_reaches() {
    for dev in devices() {
        let x = Tensor::arange(0, 10, 1, &dev);
        let cut = |slice: Slice| x.slice(&[slice]).to_vec_i32();
        assert_eq!(cut(s![2..5][0]), [2, 3, 4]);
        assert_eq!(cut(s![-3..][0]), [7, 8, 9]);
        assert_eq!(cut(s![..-7][0]), [0, 1, 2]);
        assert_eq!(cut(s![7..=-1][0]), [7, 8, 9]);
        assert_eq!(cut(s![1..=3][0]), [1, 2, 3]);
        assert_eq!(cut(s![-1][0]), [9]);
        assert_eq!(cut(s![0..100;4][0]), [0, 4, 8]);
        // Backwards from the end of the range.
        assert_eq!(cut(s![..;-1][0]), [9, 8, 7, 6, 5, 4, 3, 2, 1, 0]);
        assert_eq!(cut(s![0..8;-3][0]), [7, 4, 1]);
        assert_eq!(cut(s![5..5][0]), [0; 0]);
        assert_eq!(cut(s![8..2][0]), [0; 0]);
        assert_eq!(cut(s![20..][0]), [0; 0]);
        let n = 4usize;
        assert_eq!(cut(s![n - 1..n + 1][0]), [3, 4]);

        // Integers move without rounding, and narrow types stay.
        let big = Tensor::from_i32(vec![i32::MAX, -7, i32::MIN + 1, 5], &[2, 2], &dev);
        assert_eq!(
            big.slice(&s![.., 0]).to_vec_i32(),
            [i32::MAX, i32::MIN + 1],
            "{dev:?}"
        );
        let put = big.slice_assign(&s![0], &Tensor::from_i32(vec![i32::MAX - 2], &[1], &dev));
        assert_eq!(
            put.to_vec_i32(),
            [i32::MAX - 2, i32::MAX - 2, i32::MIN + 1, 5],
            "{dev:?}"
        );
        let half = Tensor::from_vec(vec![0.5, 1.5, 2.5], &[3], &dev)
            .to_dtype(DType::F16)
            .requires_grad();
        let part = half.slice(&s![..;2]);
        assert_eq!(
            (part.dtype(), part.to_vec()),
            (DType::F16, vec![0.5, 2.5]),
            "{dev:?}"
        );
        let g = part.sum().backward();
        assert_eq!(g.get(&half).unwrap().to_vec(), [1.0, 0.0, 1.0], "{dev:?}");
        assert_eq!(half.slice_fill(&s![1], 9.0).dtype(), DType::F16);
        assert_eq!(half.slice_assign(&s![4..], &half).to_vec(), half.to_vec());
    }
}

#[test]
fn axes_are_walked_and_joined() {
    for dev in devices() {
        let x = Tensor::arange(0, 6, 1, &dev).reshape(&[2, 3]);
        let columns: Vec<Vec<i32>> = x.iter_axis(1).map(|c| c.to_vec_i32()).collect();
        assert_eq!(columns, [[0, 3], [1, 4], [2, 5]]);
        assert_eq!(
            (
                x.iter_axis(-1).len(),
                x.iter_axis(0).next_back().unwrap().to_vec_i32()
            ),
            (3, vec![3, 4, 5])
        );
        assert_eq!(x.iter_axis(0).next().unwrap().shape(), [1, 3]);
        assert_eq!(x.unsqueeze(-1).shape(), [2, 3, 1]);
        assert_eq!(
            x.unsqueeze(0).unsqueeze(2).squeeze(&[0, -2]).shape(),
            [2, 3]
        );
        assert_eq!(x.sum_axes(&[1]).squeeze(&[1]).to_vec_i32(), [3, 12]);
        assert_eq!(x.roll(&[1], &[1]).to_vec_i32(), [2, 0, 1, 5, 3, 4]);
        // As PyTorch, fewer chunks than asked for when they do not come out.
        let sizes = |parts: Vec<Tensor>| parts.iter().map(|p| p.len()).collect::<Vec<_>>();
        assert_eq!(sizes(Tensor::arange(0, 6, 1, &dev).chunk(4, 0)), [2, 2, 2]);
        assert_eq!(sizes(Tensor::arange(0, 2, 1, &dev).chunk(5, 0)), [1, 1]);
        assert_eq!(
            x.pad_mode(&[(0, 0), (1, 0)], PadMode::Constant(7.0))
                .to_vec_i32(),
            [7, 0, 1, 2, 7, 3, 4, 5]
        );
    }
}

#[test]
fn ranges_grids_and_masks() {
    for dev in devices() {
        assert_eq!(Tensor::arange(-2, 7, 3, &dev).to_vec_i32(), [-2, 1, 4]);
        assert_eq!(Tensor::arange(5, 0, -2, &dev).to_vec_i32(), [5, 3, 1]);
        assert_eq!(Tensor::arange(3, 3, 1, &dev).shape(), [0]);
        assert_eq!(
            Tensor::arange(i32::MAX - 1, i32::MAX, 5, &dev).to_vec_i32(),
            [i32::MAX - 1]
        );
        assert_eq!(Tensor::eye(2, &dev).to_vec(), [1.0, 0.0, 0.0, 1.0]);
        assert_eq!(
            Tensor::tril_mask(2, 3, 0, &dev).to_vec_i32(),
            [1, 0, 0, 1, 1, 0]
        );
        assert_eq!(
            Tensor::triu_mask(2, 3, 1, &dev).to_vec_i32(),
            [0, 1, 1, 0, 0, 1]
        );
        assert_eq!(
            Tensor::diag_mask(2, 3, 1, &dev).to_vec_i32(),
            [0, 1, 0, 0, 0, 1]
        );
        let grid = Tensor::cartesian_grid(&[2, 2], &dev);
        assert_eq!(
            (grid.shape(), grid.to_vec_i32()),
            (&[2, 2, 2][..], vec![0, 0, 0, 1, 1, 0, 1, 1])
        );

        let class = Tensor::from_vec(vec![0.0, 2.9, -1.0, 3.0, -4.0, f32::NAN], &[6], &dev);
        let hot = class.one_hot_fill(3, 5.0, -1.0, 0);
        assert_eq!(hot.shape(), [3, 6]);
        let rows: Vec<Vec<f32>> = hot.to_vec().chunks(6).map(<[f32]>::to_vec).collect();
        assert_eq!(rows[0], [5.0, -1.0, -1.0, -1.0, -1.0, -1.0], "{dev:?}");
        assert_eq!(rows[1], [-1.0; 6], "{dev:?}");
        assert_eq!(rows[2], [-1.0, 5.0, 5.0, -1.0, -1.0, -1.0], "{dev:?}");
    }
}

#[test]
fn indices_stay_on_the_device() {
    for dev in devices() {
        let mut rng = Rng::new(3);
        let e = Embedding::new(10, 8, &mut rng, &dev);
        let idx = Tensor::from_i32(vec![9, 0, 3, 3], &[2, 2], &dev);
        let y = e.lookup(&idx);
        assert_eq!(y.shape(), [2, 2, 8]);
        same("lookup", &y.reshape(&[4, 8]), &e.forward(&[9, 0, 3, 3]));
        // Rows of quantized and narrow types, whole words or not.
        let table = Tensor::randn(&[10, 32], &mut rng, &dev);
        for (dtype, width) in [
            (DType::F16, 32),
            (DType::F16, 7),
            (DType::Q8_0, 32),
            (DType::Q4_0, 32),
            (DType::U8, 5),
        ] {
            let t = table.narrow(1, 0, width).to_dtype(dtype);
            same(
                &format!("{dtype:?} rows"),
                &t.take_axis(0, &idx.reshape(&[4])),
                &t.select(&[9, 0, 3, 3]),
            );
        }
        same(
            "other index types",
            &table.take_axis(0, &idx.to_dtype(DType::U8)),
            &table.take_axis(0, &idx),
        );
        assert_eq!(
            table.take_axis(1, &Tensor::arange(0, 0, 1, &dev)).shape(),
            [10, 0]
        );
        // A bad index panics where checking is free, and never reads outside elsewhere.
        let bad = Tensor::from_i32(vec![10, -1], &[2], &dev);
        if dev.name() != Device::cpu().name() && table.as_slice().is_none() {
            same("clamped", &table.take_axis(0, &bad), &table.select(&[9, 0]));
        }
    }
}

#[test]
#[should_panic(expected = "index -1 out of range for axis 0 of [3]")]
fn a_bad_index_panics_on_the_cpu() {
    let dev = Device::cpu();
    Tensor::zeros(&[3], &dev).take_axis(0, &Tensor::from_i32(vec![1, -1], &[2], &dev));
}

#[test]
fn integers_are_written_exactly() {
    for dev in devices() {
        let big = (1 << 24) + 1;
        let x = Tensor::from_i32(vec![big, i32::MIN, 3, -big], &[4], &dev);
        let v = Tensor::from_i32(vec![i32::MAX, big, big], &[3], &dev);
        assert_eq!(
            x.index_put(0, &[2, 0, 0], &v, None).to_vec_i32(),
            [big, i32::MIN, i32::MAX, -big],
            "{dev:?}"
        );
        let sum = x.index_put(0, &[2, 0, 0], &v, Some(ScatterReduce::Sum));
        assert_eq!(
            sum.to_vec_i32(),
            [3 * big, i32::MIN, i32::MAX.wrapping_add(3), -big],
            "{dev:?}"
        );
        let at = Tensor::from_i32(vec![1], &[1, 1], &dev);
        assert_eq!(x.gather_nd(&at).to_vec_i32(), [i32::MIN], "{dev:?}");
        // Without arithmetic, -0 and NaN arrive as they were.
        let f = Tensor::from_vec(vec![-0.0, 1.0], &[2], &dev).put(
            &[1],
            &Tensor::full(f32::NAN, &[1], &dev),
            false,
        );
        assert!(
            f.to_vec()[0].is_sign_negative() && f.to_vec()[1].is_nan(),
            "{dev:?}"
        );
    }
}

#[test]
fn masks_give_positions() {
    for dev in devices() {
        let x = Tensor::from_vec(vec![0.0, 2.0, 0.0, 0.1, 0.0, f32::NAN], &[2, 3], &dev);
        let found = x.argwhere();
        assert_eq!(
            (found.shape(), found.to_vec_i32()),
            (&[3, 2][..], vec![0, 1, 1, 0, 1, 2]),
            "{dev:?}"
        );
        let axes: Vec<Vec<i32>> = x.nonzero().iter().map(Tensor::to_vec_i32).collect();
        assert_eq!(axes, [[0, 1, 1], [1, 0, 2]], "{dev:?}");
        let none = Tensor::zeros(&[2, 3], &dev);
        assert_eq!(
            (none.argwhere().shape(), none.nonzero().len()),
            (&[0, 2][..], 2)
        );
        assert_eq!(x.mask_select(&none).shape(), [0]);
        same(
            "nothing to scatter",
            &none.mask_scatter(&none, &Tensor::zeros(&[0], &dev)),
            &none,
        );
    }
}

#[cfg(not(target_arch = "wasm32"))] // Tests cannot block on a future there.
#[test]
fn asynchronous_reads_match() {
    for dev in devices() {
        let x = Tensor::randn(&[4, 5], &mut Rng::new(1), &dev);
        let mask = x.gt(0.0);
        let count = mask.to_dtype(DType::I32).sum().item() as usize;
        let src = Tensor::arange(0, count as i32, 1, &dev).to_dtype(DType::F32);
        pollster::block_on(async {
            same("argwhere", &mask.argwhere_async().await, &mask.argwhere());
            same(
                "nonzero",
                &mask.nonzero_async().await[1],
                &mask.nonzero()[1],
            );
            same(
                "select",
                &x.mask_select_async(&mask).await,
                &x.mask_select(&mask),
            );
            same(
                "scatter",
                &x.mask_scatter_async(&mask, &src).await,
                &x.mask_scatter(&mask, &src),
            );
            same(
                "read",
                &Tensor::read_all_async(&[&x, &mask]).await[1],
                &mask,
            );
        });
    }
}

#[test]
fn several_tensors_are_read_at_once() {
    for dev in devices() {
        let x = Tensor::randn(&[300, 7], &mut Rng::new(1), &dev);
        let (loss, hits) = (x.square().mean(), x.gt(0.0));
        let half = x.to_dtype(DType::F16);
        let empty = Tensor::zeros(&[0], &dev);
        let read = Tensor::read_all(&[&loss, &x, &empty, &hits, &half]);
        for (got, want) in read.iter().zip([&loss, &x, &empty, &hits, &half]) {
            assert_eq!(
                (got.device(), got.dtype(), got.shape()),
                (&Device::cpu(), want.dtype(), want.shape())
            );
            assert_eq!(got.to_bytes(), want.to_bytes(), "{dev:?}");
        }
        // Twice in a row, for the memory that copies reuse.
        assert_eq!(
            Tensor::read_all(&[&x, &loss])[1].item(),
            loss.item(),
            "{dev:?}"
        );
        assert_eq!(
            Tensor::read_all(&[&x, &loss.to_device(&Device::cpu())]).len(),
            2
        );
        assert!(Tensor::read_all(&[&empty])[0].is_empty() && Tensor::read_all(&[]).is_empty());
    }
}

#[test]
fn random_draws_follow_their_distribution() {
    let (dev, rng) = (Device::cpu(), &mut Rng::new(5));
    let x = Tensor::normal(&[100_000], 3.0, 0.5, rng, &dev);
    let (var, mean) = x.var_mean(0, 1);
    assert!(
        (mean.item() - 3.0).abs() < 0.01 && (var.item() - 0.25).abs() < 0.01,
        "{mean} {var}"
    );
    let b = Tensor::bernoulli(&[100_000], 0.3, rng, &dev);
    assert!(
        (b.mean().item() - 0.3).abs() < 0.01
            && b.is_close(0.0, 0.0, 0.0).to_dtype(DType::F32).sum().item() > 0.0
    );
    assert_eq!(
        Tensor::bernoulli(&[1000], 1.0, rng, &dev).sum().item(),
        1000.0
    );
    let weights = Tensor::from_vec(vec![0.0, 1.0, 0.0, 3.0, 0.0, 0.0, 7.0, 0.0], &[2, 4], &dev);
    let drawn = weights.categorical(20_000, rng);
    assert_eq!(
        (drawn.shape(), drawn.dtype()),
        (&[2, 20_000][..], DType::I32)
    );
    let drawn = drawn.to_vec_i32();
    let share = |row: usize, class: i32| {
        drawn[row * 20_000..][..20_000]
            .iter()
            .filter(|&&c| c == class)
            .count() as f32
            / 20_000.0
    };
    assert_eq!((share(0, 0), share(0, 2), share(1, 2)), (0.0, 0.0, 1.0));
    assert!((share(0, 3) - 0.75).abs() < 0.02, "{}", share(0, 3));
}

#[test]
fn tensors_know_whether_they_are_tracked() {
    let x = Tensor::ones(&[2], &Device::cpu());
    let leaf = x.requires_grad();
    let y = &leaf * 2.0;
    assert_eq!(
        (x.is_tracked(), leaf.is_tracked(), y.is_tracked()),
        (false, true, true)
    );
    assert_eq!(
        (x.is_leaf(), leaf.is_leaf(), y.is_leaf()),
        (false, true, false)
    );
    assert!(!forja::no_grad(|| &leaf * 2.0).is_tracked());
}

#[test]
fn differences_are_explained() {
    let dev = Device::cpu();
    let x = Tensor::from_vec(vec![1.0, 2.0, f32::NAN, f32::INFINITY], &[2, 2], &dev);
    x.assert_close(&x, Tolerance::EXACT);
    let y = Tensor::from_vec(vec![1.004, 2.5, f32::NAN, 1.0], &[2, 2], &dev);
    let e = x.check_close(&y, Tolerance::default()).unwrap_err();
    assert!(
        e.starts_with("2 of 4 values differ") && e.contains("[0, 1]: 2, expected 2.5"),
        "{e}"
    );
    assert!(
        x.check_close(&x.reshape(&[4]), Tolerance::EXACT)
            .unwrap_err()
            .contains("shape")
    );
    // An infinite difference is over any tolerance.
    assert!(
        x.narrow(0, 1, 1)
            .check_close(&y.narrow(0, 1, 1), Tolerance::relative(1.0))
            .is_err()
    );
    let z = Tensor::from_vec(vec![0.0, 1.0], &[2], &dev);
    z.assert_within(0.0..=1.0);
    let report = z.closeness(&Tensor::from_vec(vec![0.0, 1.0001], &[2], &dev));
    assert!(
        report.contains("1e-4: 2/2 (100.00 %)") && report.contains("1e-5: 1/2 (50.00 %)"),
        "{report}"
    );
}

#[test]
#[should_panic(expected = "[1] is 1, out of 0.0..1.0")]
fn values_out_of_range_panic() {
    Tensor::from_vec(vec![0.0, 1.0], &[2], &Device::cpu()).assert_within(0.0..1.0);
}

#[test]
fn values_are_printed() {
    let dev = Device::cpu();
    let x = Tensor::from_vec(vec![1.0, -2.5, 0.125, 10.0], &[2, 2], &dev);
    let end = format!("\n{x:?}");
    assert_eq!(
        x.to_string(),
        format!("[[  1.0,  -2.5],\n [0.125,  10.0]]{end}")
    );
    assert_eq!(
        format!("{x:.1}"),
        format!("[[ 1.0, -2.5],\n [ 0.1, 10.0]]{end}")
    );
    assert!(
        Tensor::full(3.0, &[], &dev)
            .to_string()
            .starts_with("3.0\n")
    );
    assert!(x.gt(0.0).to_string().starts_with("[[ true, false],\n"));
    let cube = Tensor::arange(0, 8, 1, &dev).reshape(&[2, 2, 2]);
    assert!(
        cube.to_string()
            .starts_with("[[[0, 1],\n  [2, 3]],\n\n [[4, 5],\n  [6, 7]]]\n"),
        "{cube}"
    );
    assert!(Tensor::zeros(&[0, 3], &dev).to_string().starts_with("[]\n"));
    let long = Tensor::arange(0, 2000, 1, &dev);
    assert!(
        long.to_string()
            .starts_with("[   0,    1,    2, ..., 1997, 1998, 1999]\n"),
        "{long}"
    );
    // Global, so only what no other test prints: more than 1500 elements.
    forja::set_print_options(PrintOptions {
        threshold: 1500,
        edge_items: 1,
        precision: None,
    });
    assert!(
        long.to_string().starts_with("[   0, ..., 1999]\n"),
        "{long}"
    );
    let table = long.reshape(&[40, 50]);
    assert!(
        table
            .to_string()
            .starts_with("[[   0, ...,   49],\n ...,\n [1950, ..., 1999]]\n"),
        "{table}"
    );
    forja::set_print_options(PrintOptions::default());
}
