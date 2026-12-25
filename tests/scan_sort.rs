//! Running totals, running extremes and sorting against plain loops, on every device: lengths around
//! what a group of a GPU takes, along every axis, empty, and with NaN, infinities and both zeros.

#[cfg(not(target_arch = "wasm32"))]
use forja::Status;
use forja::{DType, Device, Rng, Tensor, no_grad};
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

/// `[outer, n, inner]`, scanned along the middle: rows shorter than an item of a group takes, around
/// a part (1024 and 4096), of several and of more than a crew of them; few columns and many.
const SHAPES: &[[usize; 3]] = &[
    [1, 1, 1],
    [7, 1, 1],
    [300, 3, 1],
    [5, 16, 1],
    [9, 17, 1],
    [4, 300, 1],
    [3, 1024, 1],
    [3, 1025, 1],
    [3, 4095, 1],
    [2, 4096, 1],
    [2, 4097, 1],
    [1, 300_001, 1],
    [2, 140_000, 1],
    [3, 5, 7],
    [2, 1030, 3],
    [2, 20, 2100],
    [1, 9, 4500],
];

/// Calls `f(line, at)` with the positions of every line of a shape, in the order of the scan.
fn lines([outer, n, inner]: [usize; 3], reverse: bool, mut f: impl FnMut(&[usize])) {
    for o in 0..outer {
        for i in 0..inner {
            let mut at: Vec<usize> = (0..n).map(|j| (o * n + j) * inner + i).collect();
            if reverse {
                at.reverse();
            }
            f(&at);
        }
    }
}

/// What a scan gives, computed one element after another.
fn scanned<T: Copy, S: Copy>(
    x: &[T],
    shape: [usize; 3],
    (exclusive, reverse): (bool, bool),
    zero: S,
    join: impl Fn(S, T) -> S,
) -> Vec<S> {
    let mut out = vec![zero; x.len()];
    lines(shape, reverse, |at| {
        let mut sum = zero;
        for &i in at {
            let next = join(sum, x[i]);
            out[i] = if exclusive { sum } else { next };
            sum = next;
        }
    });
    out
}

const WAYS: [(bool, bool); 4] = [(false, false), (true, false), (false, true), (true, true)];

#[test]
fn integers_accumulate_exactly_and_wrap_around() {
    let mut rng = Rng::new(31);
    for &shape in SHAPES {
        let len = shape.iter().product();
        let any: Vec<i32> = (0..len)
            .map(|_| rng.below(1 << 30) as i32 - (1 << 29))
            .collect();
        // Odd factors, or the product would soon be 0.
        let odd: Vec<i32> = any.iter().map(|v| v | 1).collect();
        for dev in devices() {
            let [x, y] = [&any, &odd].map(|v| Tensor::from_i32(v.clone(), &shape, &dev));
            for way in WAYS {
                let what = format!("{shape:?}, {way:?} on {dev:?}");
                let want = scanned(&any, shape, way, 0i32, |s, x| s.wrapping_add(x));
                assert!(
                    x.cumsum(1, way.0, way.1).to_vec_i32() == want,
                    "cumsum {what}"
                );
                let want = scanned(&odd, shape, way, 1i32, |s, x| s.wrapping_mul(x));
                assert!(
                    y.cumprod(1, way.0, way.1).to_vec_i32() == want,
                    "cumprod {what}"
                );
            }
        }
    }
}

/// Largest difference, as a part of 1 or of the value if that is larger. Infinities and NaN must be
/// the same.
fn off(got: &[f32], want: &[f64]) -> f64 {
    assert_eq!(got.len(), want.len());
    let one = |(&g, &w): (&f32, &f64)| {
        let g = f64::from(g);
        if g == w || g.is_nan() && w.is_nan() {
            return 0.0;
        }
        let d = (g - w).abs() / w.abs().max(1.0);
        if d.is_finite() { d } else { f64::INFINITY }
    };
    got.iter().zip(want).map(one).fold(0.0, f64::max)
}

fn log_add(s: f64, x: f64) -> f64 {
    let (low, high) = if s < x { (s, x) } else { (x, s) };
    if s == x {
        s + 2f64.ln()
    } else {
        high + (low - high).exp().ln_1p()
    }
}

#[test]
fn floats_accumulate_to_their_digits() {
    let mut rng = Rng::new(32);
    for &shape in SHAPES {
        let len: usize = shape.iter().product();
        let x: Vec<f32> = (0..len).map(|_| rng.normal()).collect();
        // Close to 1, so that the product of many does not overflow.
        let near: Vec<f32> = x.iter().map(|v| 1.0 + v / 1000.0).collect();
        let wide: Vec<f32> = x.iter().map(|v| v * 20.0).collect();
        // PyTorch in CUDA is 1.0e-4 off with 300001 of them.
        let most = if shape[1] > 100_000 { 3e-4 } else { 3e-5 };
        for dev in devices() {
            let [x, near, wide] = [&x, &near, &wide].map(|v| {
                let t = Tensor::from_vec(v.clone(), &shape, &dev);
                (t, v)
            });
            for way in WAYS {
                let what = format!("{shape:?}, {way:?} on {dev:?}");
                let want = scanned(x.1, shape, way, 0.0, |s, x| s + f64::from(x));
                let e = off(&x.0.cumsum(1, way.0, way.1).to_vec(), &want);
                assert!(e < most, "cumsum {what}: {e}");
                let want = scanned(near.1, shape, way, 1.0, |s, x| s * f64::from(x));
                let e = off(&near.0.cumprod(1, way.0, way.1).to_vec(), &want);
                assert!(e < most, "cumprod {what}: {e}");
                let want = scanned(wide.1, shape, way, f64::NEG_INFINITY, |s, x| {
                    log_add(s, f64::from(x))
                });
                let e = off(&wide.0.logcumsumexp(1, way.0, way.1).to_vec(), &want);
                assert!(e < most, "logcumsumexp {what}: {e}");
            }
        }
    }
}

#[test]
fn infinities_and_nan_go_on_to_the_end() {
    const INF: f32 = f32::INFINITY;
    let row = |v: &[(usize, f32)]| {
        let mut row = vec![0.5; 5000];
        v.iter().for_each(|&(i, v)| row[i] = v);
        row
    };
    let rows = [
        row(&[(3, INF), (4999, 1.0)]),
        row(&[(0, -INF), (1, -INF), (2, -INF)]),
        row(&[(2000, f32::NAN)]),
        row(&[(10, INF), (4500, -INF)]),
        vec![-INF; 5000],
    ];
    let x = rows.concat();
    let shape = [rows.len(), 5000, 1];
    for dev in devices() {
        let t = Tensor::from_vec(x.clone(), &shape, &dev);
        for way in WAYS {
            let sum = scanned(&x, shape, way, 0.0, |s, x| s + f64::from(x));
            assert!(
                off(&t.cumsum(1, way.0, way.1).to_vec(), &sum) < 1e-6,
                "cumsum {way:?} on {dev:?}"
            );
            let log = scanned(&x, shape, way, f64::NEG_INFINITY, |s, x| {
                let x = f64::from(x);
                if s.is_nan() || x.is_nan() {
                    f64::NAN
                } else if s == f64::INFINITY || x == f64::INFINITY {
                    f64::INFINITY
                } else if s == f64::NEG_INFINITY {
                    x
                } else if x == f64::NEG_INFINITY {
                    s
                } else {
                    log_add(s, x)
                }
            });
            let got = t.logcumsumexp(1, way.0, way.1).to_vec();
            assert!(off(&got, &log) < 1e-5, "logcumsumexp {way:?} on {dev:?}");
        }
    }
}

/// Numbers with many ties, and one in four of them special.
fn awkward(len: usize, rng: &mut Rng) -> Vec<f32> {
    let special = [
        0.0,
        -0.0,
        f32::NAN,
        -f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        1e-40,
        -1e-40,
    ];
    (0..len)
        .map(|_| match rng.below(32) {
            k if k < special.len() => special[k],
            _ => (rng.normal() * 8.0).round() / 4.0,
        })
        .collect()
}

/// Equal, with the same sign of zero, or both NaN.
fn same(got: &[f32], want: &[f32]) -> bool {
    let equal = |(g, w): (&f32, &f32)| g.to_bits() == w.to_bits() || g.is_nan() && w.is_nan();
    got.len() == want.len() && got.iter().zip(want).all(equal)
}

#[test]
fn running_extremes_match_a_loop() {
    let mut rng = Rng::new(33);
    for &shape in SHAPES {
        let len: usize = shape.iter().product();
        let mut x = awkward(len, &mut rng);
        // Without NaN in the first half, as nothing changes after one.
        x[..len / 2]
            .iter_mut()
            .filter(|v| v.is_nan())
            .for_each(|v| *v = -1.0);
        let whole: Vec<i32> = (0..len)
            .map(|_| [i32::MIN, i32::MAX, 0, -7, 7][rng.below(5)])
            .collect();
        for min in [false, true] {
            let (mut values, mut places) = (vec![0.0; len], vec![0; len]);
            let (mut ints, mut int_places) = (vec![0; len], vec![0; len]);
            lines(shape, false, |at| {
                let (mut best, mut int) = (0, 0);
                for (j, &i) in at.iter().enumerate() {
                    let (v, top) = (x[i], x[at[best]]);
                    if v.is_nan() || if min { v <= top } else { v >= top } {
                        best = j;
                    }
                    let (v, top) = (whole[i], whole[at[int]]);
                    if if min { v <= top } else { v >= top } {
                        int = j;
                    }
                    (values[i], places[i]) = (x[at[best]], best as i32);
                    (ints[i], int_places[i]) = (whole[at[int]], int as i32);
                }
            });
            for dev in devices() {
                let run = |t: Tensor| if min { t.cummin(1) } else { t.cummax(1) };
                let what = format!("{shape:?}, min {min}, on {dev:?}");
                let (v, i) = run(Tensor::from_vec(x.clone(), &shape, &dev));
                assert!(i.to_vec_i32() == places, "positions of {what}");
                assert!(same(&v.to_vec(), &values), "values of {what}");
                let (v, i) = run(Tensor::from_i32(whole.clone(), &shape, &dev));
                assert!(
                    i.to_vec_i32() == int_places,
                    "positions of integers of {what}"
                );
                assert!(v.to_vec_i32() == ints, "integers of {what}");
            }
        }
    }
}

/// The positions that sort a line, by comparing.
fn order(line: &[f32], descending: bool) -> Vec<usize> {
    let mut at: Vec<usize> = (0..line.len()).collect();
    at.sort_by(|&a, &b| {
        let (a, b) = (line[a], line[b]);
        let c = a.partial_cmp(&b).unwrap_or(a.is_nan().cmp(&b.is_nan()));
        if descending { c.reverse() } else { c }
    });
    at
}

#[test]
fn sorting_and_its_parts_match_the_host() {
    let mut rng = Rng::new(34);
    let sizes = [
        (1, 1),
        (600, 2),
        (9, 5),
        (3, 100),
        (5, 1023),
        (4, 1024),
        (3, 1025),
        (2, 2049),
        (3, 4096),
        (2, 7001),
        (3, 9000),
        (1, 150_000),
    ];
    for (rows, n) in sizes {
        let x = awkward(rows * n, &mut rng);
        for descending in [false, true] {
            let whole: Vec<Vec<usize>> = x.chunks(n).map(|l| order(l, descending)).collect();
            for dev in devices() {
                let t = Tensor::from_vec(x.clone(), &[rows, n], &dev);
                // Everything, what a selection takes, and what it does not.
                for k in [n, 1, n.min(3), n.min(200), n.min(500), n.div_ceil(2)] {
                    let what =
                        format!("top {k} of {rows} x {n}, descending {descending}, on {dev:?}");
                    let (values, at) = t.topk(k, 1, descending);
                    let places: Vec<i32> = whole
                        .iter()
                        .flat_map(|l| l[..k].iter().map(|&i| i as i32))
                        .collect();
                    assert!(at.to_vec_i32() == places, "positions of the {what}");
                    let want: Vec<f32> = whole
                        .iter()
                        .zip(x.chunks(n))
                        .flat_map(|(l, x)| l[..k].iter().map(|&i| x[i]))
                        .collect();
                    assert!(same(&values.to_vec(), &want), "values of the {what}");
                }
            }
        }
    }
}

#[test]
fn integers_and_small_types_sort_by_value() {
    let mut rng = Rng::new(35);
    for n in [40, 1500, 5000] {
        let bits: Vec<u32> = (0..n)
            .map(|_| match rng.below(8) {
                0 => u32::MAX,
                1 => 0,
                2 => 1 << 31,
                3 => (1 << 31) - 1,
                _ => rng.below(1 << 30) as u32 * 4 + 1,
            })
            .collect();
        let bytes: Vec<u8> = bits.iter().flat_map(|b| b.to_le_bytes()).collect();
        for dev in devices() {
            for descending in [false, true] {
                let sorted = |mut at: Vec<usize>, key: &dyn Fn(usize) -> i64| {
                    at.sort_by_key(|&i| if descending { -key(i) } else { key(i) });
                    at.into_iter().map(|i| i as i32).collect::<Vec<_>>()
                };
                let all = || (0..n).collect::<Vec<usize>>();
                let what = format!("{n}, descending {descending}, on {dev:?}");
                let ints = Tensor::from_bytes(&bytes, &[n], DType::I32, &dev).sort(0, descending);
                let want = sorted(all(), &|i| i64::from(bits[i] as i32));
                assert!(ints.1.to_vec_i32() == want, "I32: {what}");
                let values: Vec<i32> = want.iter().map(|&i| bits[i as usize] as i32).collect();
                assert!(ints.0.to_vec_i32() == values, "values of I32: {what}");
                #[cfg(not(target_arch = "wasm32"))]
                {
                    let whole =
                        Tensor::from_bytes(&bytes, &[n], DType::U32, &dev).sort(0, descending);
                    let want = sorted(all(), &|i| i64::from(bits[i]));
                    assert!(whole.1.to_vec_i32() == want, "U32: {what}");
                    assert_eq!(whole.0.dtype(), DType::U32);
                }
                let half: Vec<f32> = bits
                    .iter()
                    .map(|b| (b % 2048) as f32 / 64.0 - 16.0)
                    .collect();
                for ty in [DType::F16, DType::BF16] {
                    let t = Tensor::from_vec(half.clone(), &[n], &dev).to_dtype(ty);
                    let stored = t.to_dtype(DType::F32).to_vec();
                    let (values, at) = t.sort(0, descending);
                    let want = order(&stored, descending);
                    assert_eq!(values.dtype(), ty);
                    assert!(
                        at.to_vec_i32()
                            .iter()
                            .zip(&want)
                            .all(|(&a, &b)| a as usize == b),
                        "{ty:?}: {what}"
                    );
                    let want: Vec<f32> = want.iter().map(|&i| stored[i]).collect();
                    assert!(
                        values.to_dtype(DType::F32).to_vec() == want,
                        "values of {ty:?}: {what}"
                    );
                }
            }
        }
    }
}

#[test]
fn medians_take_the_lower_one_and_the_first_nan() {
    let mut rng = Rng::new(36);
    for (rows, n) in [
        (5, 1),
        (5, 2),
        (40, 7),
        (20, 100),
        (9, 1024),
        (4, 1500),
        (2, 5000),
    ] {
        let mut x: Vec<f32> = awkward(rows * n, &mut rng);
        // NaN only in every other row.
        for (r, row) in x.chunks_mut(n).enumerate() {
            row.iter_mut()
                .filter(|v| r % 2 == 0 && v.is_nan())
                .for_each(|v| *v = 0.25);
        }
        let place = |row: &[f32]| {
            row.iter()
                .position(|v| v.is_nan())
                .unwrap_or_else(|| order(row, false)[(n - 1) / 2])
        };
        let want: Vec<i32> = x.chunks(n).map(|r| place(r) as i32).collect();
        for dev in devices() {
            let t = Tensor::from_vec(x.clone(), &[rows, n], &dev);
            let (values, at) = t.median(1);
            assert_eq!(at.to_vec_i32(), want, "{rows} x {n} on {dev:?}");
            let values_of: Vec<f32> = want
                .iter()
                .zip(x.chunks(n))
                .map(|(&i, r)| r[i as usize])
                .collect();
            assert!(
                same(&values.to_vec(), &values_of),
                "{rows} x {n} on {dev:?}"
            );
            let across = t.transpose(0, 1).median(0).1;
            assert_eq!(
                across.to_vec_i32(),
                want,
                "{rows} x {n}, first axis, on {dev:?}"
            );
        }
    }
}

#[test]
fn nothing_gives_nothing() {
    for dev in devices() {
        for shape in [[0, 3], [3, 0]] {
            let x = Tensor::zeros(&shape, &dev);
            assert_eq!(x.cumsum(1, false, false).shape(), shape);
            assert_eq!(x.logcumsumexp(1, true, true).shape(), shape);
            assert_eq!(x.cummax(1).1.shape(), shape);
            assert_eq!(x.sort(1, true).0.shape(), shape);
        }
        let x = Tensor::ones(&[2, 3], &dev);
        let (values, at) = x.topk(0, 1, true);
        assert_eq!((values.shape(), at.shape()), (&[2, 0][..], &[2, 0][..]));
    }
}

/// The gradients of what is computed in one operation against those of the same thing written with
/// sums and products.
#[test]
fn gradients_go_back_to_where_values_came_from() {
    let mut rng = Rng::new(37);
    for dev in devices() {
        let x = Tensor::randn(&[3, 40, 5], &mut rng, &dev).requires_grad();
        let r = Tensor::randn(&[3, 40, 5], &mut rng, &dev);
        for (exclusive, reverse) in WAYS {
            let got = (&x.cumsum(1, exclusive, reverse) * &r).sum().backward();
            // Element i is in every sum from its own on.
            let want = no_grad(|| r.cumsum(1, exclusive, !reverse));
            assert_eq!(
                got.get(&x).unwrap().to_vec(),
                want.to_vec(),
                "{exclusive} {reverse} on {dev:?}"
            );
        }
        for (y, at) in [
            x.cummax(1),
            x.cummin(1),
            x.sort(1, true),
            x.topk(7, 1, false),
            x.median(1),
        ] {
            let r = r.narrow(1, 0, y.shape()[1]);
            let got = (&y * &r).sum().backward();
            let mut want = vec![0.0f32; 3 * 40 * 5];
            let (at, r, k) = (at.to_vec_i32(), r.to_vec(), y.shape()[1]);
            for i in 0..at.len() {
                let (outer, inner) = (i / (k * 5), i % 5);
                want[(outer * 40 + at[i] as usize) * 5 + inner] += r[i];
            }
            let got = got.get(&x).unwrap().to_vec();
            let e = got
                .iter()
                .zip(&want)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0, f32::max);
            assert!(e < 1e-5, "{e} with {k} results on {dev:?}");
        }
    }
}

/// Types that compute in 64 bits keep all their digits.
#[test]
fn wide_types_accumulate_in_themselves() {
    let cpu = Device::cpu();
    let big = (1i64 << 60) + 1;
    let x = Tensor::from_i64(vec![big, 2, -5, big], &[4], &cpu);
    assert_eq!(
        x.cumsum(0, false, false).to_vec_i64(),
        [big, big + 2, big - 3, big.wrapping_add(big - 3)]
    );
    assert_eq!(x.cummax(0).0.to_vec_i64(), [big; 4]);
    assert_eq!(x.cummax(0).1.to_vec_i32(), [0, 0, 0, 3]);
    let x = Tensor::from_f64(vec![1.0, 1e-12, 1e-12], &[3], &cpu);
    assert_eq!(
        x.cumsum(0, false, false).to_vec_f64(),
        [1.0, 1.0 + 1e-12, 1.0 + 1e-12 + 1e-12]
    );
    assert_eq!(x.sort(0, true).1.to_vec_i32(), [0, 1, 2]);
}

#[test]
fn distinct_floats_have_one_zero_and_one_nan() {
    let mut rng = Rng::new(39);
    for n in [60, 50_000] {
        let x = awkward(n, &mut rng);
        let class = |v: f32| {
            if v.is_nan() {
                u32::MAX
            } else {
                (v + 0.0).to_bits()
            }
        };
        let mut firsts: Vec<usize> = Vec::new();
        let mut known = std::collections::HashSet::new();
        (0..n)
            .filter(|&i| known.insert(class(x[i])))
            .for_each(|i| firsts.push(i));
        for dev in devices() {
            let u = Tensor::from_vec(x.clone(), &[n], &dev).unique(false, None);
            let at: Vec<usize> = u.indices.to_vec_i32().iter().map(|&i| i as usize).collect();
            assert_eq!(at, firsts, "{n} on {dev:?}");
            let want: Vec<f32> = at.iter().map(|&i| x[i]).collect();
            assert!(same(&u.values.to_vec(), &want), "values of {n} on {dev:?}");
            let inverse = u.inverse.to_vec_i32();
            assert!(
                inverse
                    .iter()
                    .zip(&x)
                    .all(|(&r, &v)| class(x[at[r as usize]]) == class(v)),
                "{n} on {dev:?}"
            );
            assert_eq!(
                u.counts.to_vec_i32().iter().sum::<i32>(),
                n as i32,
                "{n} on {dev:?}"
            );
        }
    }
}

/// Runs around a value that appears once, many times or everywhere.
#[test]
fn distinct_values_with_their_places() {
    let mut rng = Rng::new(38);
    for (n, kinds) in [
        (1, 1),
        (50, 7),
        (3000, 1),
        (3000, 900),
        (20_001, 1),
        (70_000, 60_000),
        (200_000, 1000),
    ] {
        let x: Vec<i32> = (0..n).map(|_| rng.below(kinds) as i32 * 3 - 30).collect();
        let mut firsts: Vec<(i32, usize)> = Vec::new();
        let mut known = std::collections::HashMap::new();
        for (i, &v) in x.iter().enumerate() {
            known.entry(v).or_insert_with(|| firsts.push((v, i)));
        }
        for dev in devices() {
            for sorted in [false, true] {
                let mut want = firsts.clone();
                if sorted {
                    want.sort();
                }
                let u = Tensor::from_i32(x.clone(), &[n], &dev).unique(sorted, None);
                let what = format!("{n} of {kinds}, sorted {sorted}, on {dev:?}");
                let values = u.values.to_vec_i32();
                assert!(
                    values.iter().eq(want.iter().map(|w| &w.0)),
                    "values: {what}"
                );
                assert!(
                    u.indices.to_vec_i32().iter().eq(want
                        .iter()
                        .map(|w| w.1 as i32)
                        .collect::<Vec<_>>()
                        .iter()),
                    "{what}"
                );
                let inverse = u.inverse.to_vec_i32();
                assert!(
                    inverse
                        .iter()
                        .zip(&x)
                        .all(|(&r, v)| values[r as usize] == *v),
                    "inverse: {what}"
                );
                let mut counts = vec![0; want.len()];
                inverse.iter().for_each(|&r| counts[r as usize] += 1);
                assert_eq!(u.counts.to_vec_i32(), counts, "{what}");
            }
        }
    }
}
