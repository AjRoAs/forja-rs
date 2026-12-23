//! The operations that another library's graph needs from forja: gradients on their own, indices and
//! random numbers that stay on the device. Checked against forja's own graph, which is checked
//! against PyTorch elsewhere, and against the host.
#![cfg_attr(target_arch = "wasm32", allow(unused_imports))]

use forja::{ConvOptions, DType, Device, PoolOptions, Rng, Status, Tensor};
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
    // FORJA_TEST_DEVICES=cuda:0 limits a run to some devices, which must then exist.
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
fn close(what: &str, got: &Tensor, want: &Tensor) {
    assert_eq!(got.shape(), want.shape(), "{what} on {:?}", got.device());
    let (got_values, want) = (got.to_vec(), want.to_vec());
    let scale = want.iter().fold(1.0f32, |m, v| m.max(v.abs()));
    for (i, (a, b)) in got_values.iter().zip(&want).enumerate() {
        let error = (a - b).abs();
        assert!(
            error <= 2e-5 * scale,
            "{what} on {:?}, element {i}: {a} instead of {b}",
            got.device()
        );
    }
}

#[test]
fn convolution_gradients_match_the_graph() {
    // Input, kernel and options, for every path: fused, depthwise, groups, dilation and 3-D.
    let o = ConvOptions::default;
    let uneven = ConvOptions {
        padding: vec![(1, 2), (0, 1)],
        ..o()
    };
    let cases: Vec<(&[usize], &[usize], ConvOptions)> = vec![
        (&[2, 3, 9, 8], &[4, 3, 3, 3], o().padding(&[1])),
        (&[2, 3, 9, 8], &[4, 3, 3, 2], o().stride(&[2])),
        (&[2, 3, 9, 8], &[4, 3, 3, 2], o().stride(&[2, 1])),
        (&[2, 3, 9, 8], &[4, 3, 3, 3], uneven),
        (&[2, 4, 9, 8], &[6, 2, 3, 3], o().groups(2).stride(&[2])),
        (&[2, 4, 9, 8], &[4, 1, 3, 3], o().groups(4).padding(&[1])),
        (&[2, 3, 9, 8], &[4, 3, 3, 3], o().dilation(&[2])),
        (&[2, 3, 11], &[4, 3, 4], o().stride(&[3]).padding(&[1])),
        (&[2, 4, 11], &[4, 1, 3], o().groups(4).dilation(&[2])),
        (&[1, 2, 6, 5, 7], &[3, 2, 2, 3, 2], o().stride(&[2, 1, 2])),
    ];
    for dev in devices() {
        let mut rng = Rng::new(3);
        for (shape, kernel, o) in &cases {
            let x = Tensor::randn(shape, &mut rng, &dev).requires_grad();
            let w = Tensor::randn(kernel, &mut rng, &dev).requires_grad();
            let y = x.conv(&w, o);
            let g = Tensor::randn(y.shape(), &mut rng, &dev);
            let grads = y.backward_with(&g);
            let what = format!("{shape:?} by {kernel:?}, {o:?}");
            let gx = g.conv_input_grad(&w, &shape[2..], o);
            close(&format!("input, {what}"), &gx, grads.get(&x).unwrap());
            let gw = x.conv_weight_grad(&g, &kernel[2..], o);
            close(&format!("kernel, {what}"), &gw, grads.get(&w).unwrap());
        }
    }
}

#[test]
fn output_padding_uncovers_what_the_padding_cut() {
    let o = ConvOptions::default;
    // Stride, dilation, padding and output padding, also from the stride up.
    let cases = [
        (2, 1, 1, 1),
        (1, 2, 1, 1),
        (1, 1, 0, 1),
        (2, 3, 2, 4),
        (3, 1, 0, 2),
    ];
    for dev in devices() {
        let mut rng = Rng::new(6);
        for (s, d, p, extra) in cases {
            let x = Tensor::randn(&[2, 3, 4, 5], &mut rng, &dev).requires_grad();
            let w = Tensor::randn(&[3, 2, 3, 3], &mut rng, &dev);
            let whole = x.conv_transpose(&w, &o().stride(&[s]).dilation(&[d]));
            let cut = o().stride(&[s]).dilation(&[d]).padding(&[p]);
            let y = x.conv_transpose(&w, &cut.output_padding(&[extra]));
            let (h, l) = (whole.shape()[2], whole.shape()[3]);
            let want = whole.pad(&[(0, 0), (0, 0), (0, extra), (0, extra)]);
            let want = want.narrow(2, p, h + extra - 2 * p);
            let want = want.narrow(3, p, l + extra - 2 * p);
            let what = format!("stride {s}, dilation {d}, padding {p}, extra {extra}");
            close(&what, &y, &want);
            let g = Tensor::randn(y.shape(), &mut rng, &dev);
            let grad = |y: &Tensor| y.backward_with(&g).get(&x).unwrap().clone();
            close(&what, &grad(&y), &grad(&want));
        }
        // The padding cuts more than the convolution gives.
        let one = Tensor::ones(&[1, 1, 1], &dev);
        let y = one.conv_transpose(&one, &o().padding(&[2]).output_padding(&[4]));
        assert_eq!((y.shape(), y.to_vec()), (&[1, 1, 1][..], vec![0.0]));
    }
}

#[test]
fn choosing_keeps_every_bit() {
    for dev in devices() {
        let a = [-0.0, 0.0, 1.5, f32::INFINITY, -0.0, 2.0];
        let b = [3.0, 4.0, f32::NAN, -1.0, -0.0, f32::NEG_INFINITY];
        let mask = [1, 0, 1, 1, 0, 0];
        let (ta, tb) = (
            Tensor::from_vec(a.to_vec(), &[6], &dev),
            Tensor::from_vec(b.to_vec(), &[6], &dev),
        );
        let (ta, tb) = (ta.requires_grad(), tb.requires_grad());
        let y = Tensor::where_(&Tensor::from_i32(mask.to_vec(), &[6], &dev), &ta, &tb);
        for (i, got) in y.to_vec().iter().enumerate() {
            let want = if mask[i] == 1 { a[i] } else { b[i] };
            assert_eq!(got.to_bits(), want.to_bits(), "element {i} on {dev:?}");
        }
        let grads = y.backward_with(&Tensor::arange(1, 7, 1, &dev).to_dtype(DType::F32));
        assert_eq!(
            grads.get(&ta).unwrap().to_vec(),
            [1.0, 0.0, 3.0, 4.0, 0.0, 0.0]
        );
        assert_eq!(
            grads.get(&tb).unwrap().to_vec(),
            [0.0, 2.0, 0.0, 0.0, 5.0, 6.0]
        );
    }
}

#[test]
fn max_pooling_gradients_go_to_the_index() {
    let o = PoolOptions::new;
    let cases: Vec<(&[usize], PoolOptions)> = vec![
        (&[2, 3, 8, 6], o(&[2])),
        // Overlapping windows, which may pick the same element.
        (&[2, 3, 9, 8], o(&[3]).stride(&[1])),
        (&[2, 3, 9, 8], o(&[3, 2]).stride(&[2, 1]).padding(&[1, 0])),
        (&[1, 2, 10, 9], o(&[2]).stride(&[2]).dilation(&[3])),
        (&[1, 2, 9, 9], o(&[2]).stride(&[2]).ceil_mode(true)),
        (&[2, 3, 11], o(&[3]).stride(&[2]).padding(&[1])),
        (&[1, 2, 5, 6, 7], o(&[2]).stride(&[1, 2, 2])),
    ];
    for dev in devices() {
        for (shape, o) in &cases {
            let len: usize = shape.iter().product();
            // Few different values, so that windows have ties.
            let mut rng = Rng::new(5);
            let values = (0..len).map(|_| rng.below(6) as f32).collect();
            let x = Tensor::from_vec(values, shape, &dev).requires_grad();
            let (y, idx) = x.max_pool_with_indices(o);
            let g = Tensor::randn(y.shape(), &mut rng, &dev);
            let what = format!("max pool of {shape:?}, {o:?}");
            // The index is that of the value, and the first of its window among equals.
            let plane: usize = shape[2..].iter().product();
            let (all, per_plane) = (x.to_vec(), y.len() / (shape[0] * shape[1]));
            for (i, (v, k)) in y.to_vec().iter().zip(idx.to_vec_i32()).enumerate() {
                let at = i / per_plane * plane + k as usize;
                assert_eq!(all[at], *v, "{what} on {dev:?}, index {i}");
            }
            let mut want = vec![0.0; len];
            for (i, (g, k)) in g.to_vec().iter().zip(idx.to_vec_i32()).enumerate() {
                want[i / per_plane * plane + k as usize] += g;
            }
            let want = Tensor::from_vec(want, shape, &dev);
            close(&what, &g.max_pool_input_grad(&idx, &shape[2..], o), &want);
            close(&what, y.backward_with(&g).get(&x).unwrap(), &want);
        }
    }
}

#[test]
fn indices_give_the_same_on_every_device() {
    let cpu = Device::cpu();
    let mut rng = Rng::new(8);
    for (shape, axis, picks) in [
        (vec![6, 5], 1, vec![6, 1]),
        (vec![6, 5], 0, vec![3, 5]),
        (vec![4, 7, 3], 1, vec![4, 9, 3]),
        // An index smaller than the tensor along the other axes.
        (vec![4, 7, 3], 1, vec![2, 2, 3]),
        (vec![4, 7, 3], 2, vec![3, 5, 2]),
        (vec![9], 0, vec![4]),
    ] {
        let n = shape[axis];
        let count = picks.iter().product();
        // Negative ones count from the end.
        let idx: Vec<i32> = (0..count)
            .map(|_| rng.below(2 * n) as i32 - n as i32)
            .collect();
        // `scatter` without adding keeps any of the values that repeat, so there is one for each.
        let line: usize = picks[axis + 1..].iter().product();
        let apart = |i: usize| ((i / line) % picks[axis] % n) as i32;
        let apart: Vec<i32> = (0..count).map(apart).collect();
        let once = picks[axis] <= n;
        let x = Tensor::randn(&shape, &mut rng, &cpu);
        let src = Tensor::randn(&picks, &mut rng, &cpu);
        for ty in [DType::F32, DType::F16, DType::I32] {
            let (x, src) = ((&x * 100.0).to_dtype(ty), (&src * 100.0).to_dtype(ty));
            let run = |dev: &Device| {
                let (x, src) = (x.to_device(dev), src.to_device(dev));
                let idx = Tensor::from_i32(idx.clone(), &picks, dev);
                let apart = Tensor::from_i32(apart.clone(), &picks, dev);
                let axis = axis as isize;
                let put = if once {
                    x.scatter_along_axis(axis, &apart, &src, false)
                } else {
                    x.clone()
                };
                [
                    x.take_along_axis(axis, &idx),
                    x.scatter_along_axis(axis, &idx, &src, true),
                    put,
                ]
            };
            let want = run(&cpu);
            for dev in devices() {
                for (what, (got, want)) in ["take", "add", "put"]
                    .iter()
                    .zip(run(&dev).iter().zip(&want))
                {
                    assert_eq!(got.dtype(), want.dtype());
                    let what = format!("{what} {ty:?} {picks:?} along {axis} of {shape:?}");
                    // Half precision rounds after every value added, or once at the end.
                    if ty == DType::F16 {
                        let error = got.to_device(&cpu).to_dtype(DType::F32);
                        let error = &error - &want.to_dtype(DType::F32);
                        assert!(error.abs().max().item() < 0.5, "{what} on {dev:?}");
                    } else {
                        close(&what, got, want);
                    }
                }
            }
        }
    }
}

#[test]
fn adding_at_an_index_keeps_infinities_in_their_place() {
    for dev in devices() {
        let x = Tensor::zeros(&[2, 3], &dev);
        let idx = Tensor::from_i32(vec![1, 2], &[2, 1], &dev);
        let src = Tensor::from_vec(vec![f32::INFINITY, 5.0], &[2, 1], &dev);
        let got = x.scatter_along_axis(1, &idx, &src, true).to_vec();
        assert_eq!(got, [0.0, f32::INFINITY, 0.0, 0.0, 0.0, 5.0], "{dev:?}");
    }
}

#[test]
fn whole_division_is_exact() {
    let mut rng = Rng::new(4);
    let edges = [
        i32::MAX,
        i32::MIN,
        i32::MIN + 1,
        1 << 24,
        (1 << 24) + 1,
        7,
        1,
        -1,
        0,
    ];
    let mut pairs = Vec::new();
    for &a in &edges {
        for &b in &edges {
            if b != 0 && (a, b) != (i32::MIN, -1) {
                pairs.push((a, b));
            }
        }
    }
    for i in 0..4000 {
        let (a, b) = (rng.next_u64() as i32, rng.next_u64() as i32 >> (i % 31));
        if b != 0 && (a, b) != (i32::MIN, -1) {
            pairs.push((a, b));
        }
    }
    let (a, b): (Vec<i32>, Vec<i32>) = pairs.into_iter().unzip();
    let want: Vec<i32> = a.iter().zip(&b).map(|(a, b)| a / b).collect();
    for dev in devices() {
        let n = a.len();
        let (x, y) = (
            Tensor::from_i32(a.clone(), &[n], &dev),
            Tensor::from_i32(b.clone(), &[n], &dev),
        );
        let got = x.div_trunc(&y).to_vec_i32();
        for i in 0..n {
            assert_eq!(got[i], want[i], "{} / {} on {dev:?}", a[i], b[i]);
        }
        let halves = Tensor::from_vec(vec![7.0, -7.0], &[2], &dev);
        assert_eq!(halves.div_trunc(2.0).to_vec(), [3.0, -3.0]);
    }
}

#[test]
fn types_of_64_bits_keep_their_digits() {
    let dev = Device::cpu();
    let mut rng = Rng::new(12);
    let mut pairs = vec![(i64::MAX, 1), (i64::MIN, 1), (i64::MIN, 3), (i64::MAX, -1)];
    for i in 0..4000 {
        let (a, b) = (rng.next_u64() as i64, rng.next_u64() as i64 >> (i % 63));
        if b != 0 && (a, b) != (i64::MIN, -1) {
            pairs.push((a, b));
        }
    }
    let n = pairs.len();
    let (a, b): (Vec<i64>, Vec<i64>) = pairs.into_iter().unzip();
    let make = |v: &[i64], t| Tensor::from_bytes(bytemuck::cast_slice(v), &[n], t, &dev);
    let signed = make(&a, DType::I64).div_trunc(&make(&b, DType::I64));
    let unsigned = make(&a, DType::U64).div_trunc(&make(&b, DType::U64));
    let bits = |t: &Tensor| -> Vec<i64> { bytemuck::pod_collect_to_vec(&t.to_bytes()) };
    for (i, (s, u)) in bits(&signed).into_iter().zip(bits(&unsigned)).enumerate() {
        assert_eq!(s, a[i] / b[i], "{} / {}", a[i], b[i]);
        assert_eq!(
            u as u64,
            a[i] as u64 / b[i] as u64,
            "{} / {} unsigned",
            a[i],
            b[i]
        );
    }

    let x = Tensor::from_f64(vec![-0.0, 0.1, 0.2], &[3], &dev);
    let mask = Tensor::from_i32(vec![1, 1, 0], &[3], &dev);
    let y = Tensor::where_(&mask, &x, &(&x + 1.0)).to_vec_f64();
    assert_eq!(
        (y[0].to_bits(), y[1], y[2]),
        ((-0.0f64).to_bits(), 0.1, 1.2)
    );

    for o in [
        ConvOptions::default().padding(&[1]),
        ConvOptions::default().groups(4).stride(&[2]),
        ConvOptions::default().dilation(&[2]),
    ] {
        let mut draw = |s: &[usize]| {
            let len = s.iter().product();
            let v = (0..len).map(|_| rng.next_u64() as f64 / u64::MAX as f64 - 0.5);
            Tensor::from_f64(v.collect(), s, &dev)
        };
        let x = draw(&[2, 4, 7, 6]).requires_grad();
        let w = draw(&[4, 4 / o.groups.max(1), 3, 3]).requires_grad();
        let y = x.conv(&w, &o);
        let g = draw(y.shape());
        let grads = y.backward_with(&g);
        let same = |got: Tensor, want: &Tensor| {
            assert_eq!(got.dtype(), DType::F64);
            for (a, b) in got.to_vec_f64().iter().zip(want.to_vec_f64()) {
                assert!((a - b).abs() < 1e-13, "{a} instead of {b}, {o:?}");
            }
        };
        same(g.conv_input_grad(&w, &[7, 6], &o), grads.get(&x).unwrap());
        same(x.conv_weight_grad(&g, &[3, 3], &o), grads.get(&w).unwrap());
    }
}

#[test]
fn transposed_products_match_transposing() {
    for dev in devices() {
        let mut rng = Rng::new(2);
        let mut draw = |s: &[usize]| Tensor::randn(s, &mut rng, &dev);
        let (a, b) = (draw(&[2, 5, 4]), draw(&[2, 4, 3]));
        let want = a.matmul(&b);
        let (at, bt) = (a.transpose(-1, -2), b.transpose(-1, -2));
        close("plain", &a.matmul_transposed(&b, false, false), &want);
        close("first", &at.matmul_transposed(&b, true, false), &want);
        close("second", &a.matmul_transposed(&bt, false, true), &want);
        close("both", &at.matmul_transposed(&bt, true, true), &want);
    }
}

#[test]
fn seeded_numbers_are_the_same_everywhere() {
    let cpu = Device::cpu();
    for shape in [
        vec![],
        vec![1],
        vec![7],
        vec![30, 41],
        vec![3, 1, 129, 5],
        vec![0, 4],
    ] {
        let want = Tensor::uniform_seeded(&shape, 77, &cpu);
        for dev in devices() {
            let got = Tensor::uniform_seeded(&shape, 77, &dev);
            assert_eq!(got.shape(), want.shape());
            assert_eq!(got.to_vec(), want.to_vec(), "{shape:?} on {dev:?}");
        }
    }
}

#[test]
fn seeded_numbers_look_random() {
    const N: usize = 1 << 18;
    let cpu = Device::cpu();
    // A correlation or a mean of N samples stays within 5 deviations of what is expected.
    let bound = 5.0 / (N as f64).sqrt();
    let centred =
        |v: Vec<f32>| -> Vec<f64> { v.iter().map(|&x| (x as f64 - 0.5) * 12f64.sqrt()).collect() };
    let corr =
        |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>() / a.len() as f64;
    let draws: Vec<Vec<f64>> = (0..6u64)
        .map(|s| centred(Tensor::uniform_seeded(&[N], s, &cpu).to_vec()))
        .collect();
    for (i, a) in draws.iter().enumerate() {
        assert!(
            (a.iter().sum::<f64>() / N as f64).abs() < bound,
            "mean of seed {i}"
        );
        assert!((corr(a, a) - 1.0).abs() < bound, "variance of seed {i}");
        for lag in [1, 2, 3, 64, 512, 4096] {
            assert!(
                corr(&a[lag..], a).abs() < 1.1 * bound,
                "seed {i} against itself {lag} later"
            );
        }
        for (j, b) in draws.iter().enumerate().skip(i + 1) {
            assert!(corr(a, b).abs() < bound, "seeds {i} and {j}");
        }
        // Chi squared over 256 bins has mean 255 and deviation 22.6.
        let mut bins = [0u32; 256];
        a.iter()
            .for_each(|x| bins[((x / 12f64.sqrt() + 0.5) * 256.0) as usize] += 1);
        let want = N as f64 / 256.0;
        let chi: f64 = bins.iter().map(|&n| (n as f64 - want).powi(2) / want).sum();
        assert!((140.0..370.0).contains(&chi), "seed {i}: chi squared {chi}");
    }
    for dev in devices() {
        let x = Tensor::normal_seeded(&[N], 9, &dev).to_vec();
        let mean = x.iter().map(|&v| v as f64).sum::<f64>() / N as f64;
        let moment = |p: i32| x.iter().map(|&v| (v as f64).powi(p)).sum::<f64>() / N as f64;
        assert!(x.iter().all(|v| v.is_finite()), "{dev:?}");
        assert!(mean.abs() < bound, "{dev:?}: mean {mean}");
        assert!(
            (moment(2) - 1.0).abs() < 2.0 * bound,
            "{dev:?}: variance {}",
            moment(2)
        );
        assert!(
            (moment(4) - 3.0).abs() < 12.0 * bound,
            "{dev:?}: fourth moment {}",
            moment(4)
        );
    }
}
