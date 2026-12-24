//! `argmax_axis` and `argmin_axis` against a plain loop: the first of the ties wins, and a NaN
//! beats everything.

#[cfg(not(target_arch = "wasm32"))]
use forja::Status;
use forja::{DType, Device, Tensor};
#[cfg(target_arch = "wasm32")]
use wasm_bindgen_test::wasm_bindgen_test as test;

fn devices() -> Vec<Device> {
    // FORJA_TEST_DEVICES=cuda:0,xdna limits a run to some devices, which must then exist.
    #[cfg(target_arch = "wasm32")]
    let ids: Vec<String> = option_env!("FORJA_TEST_DEVICES")
        .unwrap_or("cpu")
        .split(',')
        .map(String::from)
        .collect();
    #[cfg(not(target_arch = "wasm32"))]
    let ids: Vec<String> = match std::env::var("FORJA_TEST_DEVICES") {
        Ok(only) => only.split(',').map(String::from).collect(),
        Err(_) => {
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

/// Shapes and axes: short and long rows, one value, several passes of the reduction, the middle and
/// the first axis, and sizes that are split among threads in both ways.
const SHAPES: &[(&[usize], isize)] = &[
    (&[128, 10], -1),
    (&[3, 8], 1),
    (&[5, 30], -1),
    (&[7, 1], 1),
    (&[2, 17], 1),
    (&[2, 1000], -1),
    (&[1, 70_000], 1),
    (&[70_000], 0),
    (&[9000, 5], 1),
    (&[8, 30], 0),
    (&[3, 50, 7], 1),
    (&[3, 50, 7], 0),
    (&[4, 300, 130], -2),
    (&[40, 2000], 0),
    (&[2, 3, 4, 5], 2),
];

/// The expected positions, from the values in row-major order.
fn expected<T: PartialOrd + Copy>(x: &[T], shape: &[usize], axis: isize, min: bool) -> Vec<i32> {
    let d = if axis < 0 {
        shape.len() as isize + axis
    } else {
        axis
    } as usize;
    let outer: usize = shape[..d].iter().product();
    let (n, inner) = (shape[d], shape[d + 1..].iter().product::<usize>());
    let mut out = Vec::with_capacity(outer * inner);
    #[allow(clippy::eq_op)]
    for o in 0..outer {
        for i in 0..inner {
            let at = |j: usize| x[(o * n + j) * inner + i];
            let best = (1..n).fold(0, |best, j| {
                let (v, b) = (at(j), at(best));
                let further = if min { v < b } else { v > b };
                if b == b && (v != v || further) {
                    j
                } else {
                    best
                }
            });
            out.push(best as i32);
        }
    }
    out
}

/// Small numbers, so that there are many ties.
fn numbers(len: usize, seed: u64) -> Vec<i32> {
    let mut s = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    (0..len)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s % 23) as i32 - 11
        })
        .collect()
}

#[track_caller]
fn check<T: PartialOrd + Copy>(t: &Tensor, values: &[T], axis: isize, what: &str) {
    let shape = t.shape().to_vec();
    for min in [false, true] {
        let got = if min {
            t.argmin_axis(axis)
        } else {
            t.argmax_axis(axis)
        };
        let want = expected(values, &shape, axis, min);
        let mut kept = shape.clone();
        kept[if axis < 0 {
            shape.len() as isize + axis
        } else {
            axis
        } as usize] = 1;
        assert_eq!(got.shape(), kept);
        assert_eq!(got.dtype(), DType::I32);
        let got = got.to_vec_i32();
        let wrong = got.iter().zip(&want).position(|(a, b)| a != b);
        assert!(
            wrong.is_none(),
            "{what} {shape:?} axis {axis} min {min} on {:?}: at {wrong:?} got {:?}, want {:?}",
            t.device(),
            wrong.map(|i| got[i]),
            wrong.map(|i| want[i]),
        );
    }
}

/// Floats with ties, both zeros, both infinities and NaNs of either sign.
fn specials(len: usize, seed: u64, every: usize) -> Vec<f32> {
    let odd = [
        f32::NAN,
        -f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        0.0,
        -0.0,
        f32::MAX,
        f32::MIN,
    ];
    let pick = numbers(len, seed + 1);
    let mut x: Vec<f32> = numbers(len, seed).iter().map(|&v| v as f32 * 0.5).collect();
    for (i, v) in x.iter_mut().enumerate() {
        if pick[i] == 0 && i % every == 0 {
            *v = odd[(i / every) % odd.len()];
        }
    }
    x
}

#[test]
fn floats_with_ties_nans_and_infinities() {
    for dev in devices() {
        for (i, &(shape, axis)) in SHAPES.iter().enumerate() {
            let len = shape.iter().product();
            // Plain, with a few odd values and with many of them.
            for every in [usize::MAX, 7, 1] {
                let x = specials(len, i as u64, every);
                let t = Tensor::from_vec(x.clone(), shape, &dev);
                check(&t, &x, axis, "F32");
            }
        }
    }
}

#[test]
fn rows_of_one_value_and_extremes_at_the_end() {
    for dev in devices() {
        for n in [1, 8, 30, 33, 64, 65, 1000, 5000] {
            for fill in [0.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
                let x = vec![fill; 3 * n];
                let t = Tensor::from_vec(x.clone(), &[3, n], &dev);
                check(&t, &x, 1, "constant");
                check(&t, &x, 0, "constant");
            }
            // The only different value is the last one, whatever it is.
            for last in [2.0, -2.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
                let mut x = vec![1.0; n];
                x[n - 1] = last;
                let t = Tensor::from_vec(x.clone(), &[n], &dev);
                check(&t, &x, 0, "last");
            }
        }
    }
}

#[test]
fn every_element_type() {
    use DType::*;
    for dev in devices() {
        for (i, &(shape, axis)) in SHAPES.iter().enumerate() {
            let len = shape.iter().product();
            let signed = numbers(len, i as u64);
            for dtype in [F32, F16, BF16, I32, I8, I16, I64] {
                let t = Tensor::from_i32(signed.clone(), shape, &dev).to_dtype(dtype);
                check(&t, &signed, axis, &format!("{dtype:?}"));
            }
            let unsigned: Vec<i32> = signed.iter().map(|&v| v + 11).collect();
            for dtype in [U8, U16, U32, U64] {
                let t = Tensor::from_i32(unsigned.clone(), shape, &dev).to_dtype(dtype);
                check(&t, &unsigned, axis, &format!("{dtype:?}"));
            }
            let bools: Vec<i32> = signed.iter().map(|&v| (v > 8) as i32).collect();
            let t = Tensor::from_i32(bools.clone(), shape, &dev).to_dtype(Bool);
            check(&t, &bools, axis, "Bool");
        }
        // The ends of I32, where a sign mistake shows.
        let x = vec![0, i32::MIN, i32::MAX, -1, i32::MAX, i32::MIN];
        check(&Tensor::from_i32(x.clone(), &[6], &dev), &x, 0, "I32 ends");
    }
}

#[test]
fn types_of_64_bits_keep_their_digits() {
    for dev in devices() {
        for (i, &(shape, axis)) in SHAPES.iter().enumerate() {
            let len: usize = shape.iter().product();
            let x = numbers(len, i as u64);
            if dev.computes(DType::F64) {
                // Apart only beyond the digits of `f32`, with a NaN here and there.
                let mut v: Vec<f64> = x.iter().map(|&v| 1.0 + f64::from(v) * 1e-12).collect();
                v.iter_mut().step_by(97).skip(1).for_each(|v| *v = f64::NAN);
                check(&Tensor::from_f64(v.clone(), shape, &dev), &v, axis, "F64");
            }
            if dev.computes(DType::I64) {
                let v: Vec<i64> = x.iter().map(|&v| i64::from(v) << 40).collect();
                check(
                    &Tensor::from_i64(v.clone(), shape, &dev),
                    &v,
                    axis,
                    "I64 wide",
                );
            }
            if dev.computes(DType::U64) {
                let v: Vec<u64> = x.iter().map(|&v| u64::MAX - (v + 11) as u64).collect();
                let words = v.iter().map(|&v| v as i64).collect();
                let t = Tensor::from_i64(words, shape, &dev).to_dtype(DType::U64);
                check(&t, &v, axis, "U64 wide");
            }
        }
    }
}

/// Operands that are still pending on backends that fuse, and views.
#[test]
fn operands_computed_just_before() {
    for dev in devices() {
        let x = specials(20 * 300, 5, 11);
        let t = Tensor::from_vec(x.clone(), &[20, 300], &dev);
        let doubled: Vec<f32> = x.iter().map(|v| v * 2.0).collect();
        check(&(&t * 2.0), &doubled, -1, "pending");
        let across: Vec<f32> = (0..300)
            .flat_map(|c| (0..20).map(move |r| (r, c)))
            .map(|(r, c)| x[r * 300 + c])
            .collect();
        check(&t.transpose(0, 1), &across, -1, "transposed");
    }
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
#[should_panic(expected = "empty axis")]
fn an_empty_axis_panics() {
    Tensor::zeros(&[3, 0], &Device::cpu()).argmax_axis(1);
}
