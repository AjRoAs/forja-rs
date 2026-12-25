//! Activations, hyperbolic functions, roundings and the like on every device: near the exact value and
//! derivative, also far from 0 and for what is no number, and each in one pass from its first call.

#[cfg(not(target_arch = "wasm32"))]
use forja::Fusion;
#[cfg(not(target_arch = "wasm32"))]
use forja::profile::Profile;
use forja::{DType, Device, Status, Tensor};
use std::f64::consts::{FRAC_1_SQRT_2, FRAC_2_SQRT_PI, LN_2, PI};
#[cfg(target_arch = "wasm32")]
use wasm_bindgen_test::wasm_bindgen_test as test;

/// A browser has no environment, so there the variable is read when the test is compiled.
fn test_devices() -> Option<String> {
    let fixed = option_env!("FORJA_TEST_DEVICES").filter(|_| cfg!(target_arch = "wasm32"));
    std::env::var("FORJA_TEST_DEVICES")
        .ok()
        .or(fixed.map(String::from))
}

/// A profile also sees what other tests launch, and on CUDA it holds launches back: another thread that
/// waits for the GPU meanwhile never ends.
fn one_at_a_time() -> std::sync::MutexGuard<'static, ()> {
    static ONE: std::sync::Mutex<()> = std::sync::Mutex::new(());
    ONE.lock().unwrap_or_else(|e| e.into_inner())
}

fn devices() -> Vec<Device> {
    let ids: Vec<String> = match test_devices() {
        Some(only) => only.split(',').map(String::from).collect(),
        None => Device::list()
            .into_iter()
            .filter(|d| d.status != Status::DetectedOnly)
            .map(|d| d.id)
            .collect(),
    };
    ids.iter().map(|id| Device::open(id).unwrap()).collect()
}

type Exact = fn(f64) -> f64;

struct Case {
    name: &'static str,
    f: fn(&Tensor) -> Tensor,
    exact: Exact,
    slope: Exact,
    /// The arguments go from minus this to this.
    reach: f64,
    /// Error allowed for the value, relative to it.
    value: f64,
    /// The same for the derivative, and besides what its terms lose where they cancel.
    derivative: f64,
}

fn case(name: &'static str, f: fn(&Tensor) -> Tensor, exact: Exact, slope: Exact) -> Case {
    Case {
        name,
        f,
        exact,
        slope,
        reach: 100.0,
        value: 4e-6,
        derivative: 6e-6,
    }
}

fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}
fn softplus(x: f64) -> f64 {
    x.max(0.0) + (-x.abs()).exp().ln_1p()
}
fn normal_cdf(x: f64) -> f64 {
    0.5 * libm::erfc(-x * FRAC_1_SQRT_2)
}
fn normal_pdf(x: f64) -> f64 {
    0.5 * FRAC_2_SQRT_PI * FRAC_1_SQRT_2 * (-0.5 * x * x).exp()
}
fn elu(x: f64, [low, high, inner]: [f64; 3]) -> f64 {
    if x > 0.0 {
        high * x
    } else {
        low * (inner * x).exp_m1()
    }
}
fn elu_slope(x: f64, [low, high, inner]: [f64; 3]) -> f64 {
    if x > 0.0 {
        high
    } else {
        low * inner * (inner * x).exp()
    }
}
const SELU: [f64; 3] = [
    1.673_263_242_354_377_2 * 1.050_700_987_355_480_5,
    1.050_700_987_355_480_5,
    1.0,
];
fn between(x: f64, lo: f64, hi: f64) -> f64 {
    if x < lo {
        lo
    } else if x > hi {
        hi
    } else {
        x
    }
}
fn inside(yes: bool) -> f64 {
    if yes { 1.0 } else { 0.0 }
}
fn gelu_tanh_inner(x: f64) -> f64 {
    ((2.0 / PI).sqrt() * (x + 0.044715 * x * x * x)).tanh()
}

fn cases() -> Vec<Case> {
    let near = |reach: f64, c: Case| Case { reach, ..c };
    vec![
        case("softplus", |x| x.softplus(), softplus, sigmoid),
        case(
            "mish",
            |x| x.mish(),
            |x| x * softplus(x).tanh(),
            |x| {
                let t = softplus(x).tanh();
                t + x * (1.0 - t * t) * sigmoid(x)
            },
        ),
        case(
            "log_sigmoid",
            |x| x.log_sigmoid(),
            |x| -softplus(-x),
            |x| sigmoid(-x),
        ),
        case(
            "elu",
            |x| x.elu(0.7),
            |x| elu(x, [0.7, 1.0, 1.0]),
            |x| elu_slope(x, [0.7, 1.0, 1.0]),
        ),
        case(
            "celu",
            |x| x.celu(1.5),
            |x| elu(x, [1.5, 1.0, 1.0 / 1.5]),
            |x| elu_slope(x, [1.5, 1.0, 1.0 / 1.5]),
        ),
        case(
            "selu",
            |x| x.selu(),
            |x| elu(x, SELU),
            |x| elu_slope(x, SELU),
        ),
        case(
            "leaky_relu",
            |x| x.leaky_relu(0.1),
            |x| if x > 0.0 { x } else { 0.1 * x },
            |x| if x > 0.0 { 1.0 } else { 0.1 },
        ),
        case(
            "hard_sigmoid",
            |x| x.hard_sigmoid(0.25, 0.5),
            |x| between(0.25 * x + 0.5, 0.0, 1.0),
            |x| 0.25 * inside(x > -2.0 && x < 2.0),
        ),
        case(
            "clamp",
            |x| x.clamp(-1.5, 2.5),
            |x| between(x, -1.5, 2.5),
            |x| inside(x > -1.5 && x < 2.5),
        ),
        case(
            "threshold",
            |x| x.threshold(0.3, 2.0),
            |x| if x > f64::from(0.3f32) { x } else { 2.0 },
            |x| inside(x > f64::from(0.3f32)),
        ),
        case(
            "soft_shrink",
            |x| x.soft_shrink(0.5),
            |x| {
                if x.abs() <= 0.5 {
                    0.0
                } else {
                    x - 0.5f64.copysign(x)
                }
            },
            |x| inside(x.is_nan() || x.abs() > 0.5),
        ),
        case(
            "hard_shrink",
            |x| x.hard_shrink(0.5),
            |x| if x.abs() <= 0.5 { 0.0 } else { x },
            |x| inside(x.is_nan() || x.abs() > 0.5),
        ),
        case(
            "softsign",
            |x| x.softsign(),
            |x| x / (1.0 + x.abs()),
            |x| (1.0 + x.abs()).powi(-2),
        ),
        case(
            "silu",
            |x| x.silu(),
            |x| x * sigmoid(x),
            |x| sigmoid(x) + x * sigmoid(x) * sigmoid(-x),
        ),
        // The square in the tail of GELU loses digits as it grows.
        Case {
            value: 2e-5,
            derivative: 2e-5,
            ..case(
                "gelu",
                |x| x.gelu_erf(),
                |x| x * normal_cdf(x),
                |x| normal_cdf(x) + x * normal_pdf(x),
            )
        },
        // `1 + tanh` keeps no digits for negative arguments, nor does the reference.
        near(
            2.0,
            Case {
                value: 2e-5,
                ..case(
                    "gelu with tanh",
                    |x| x.gelu(),
                    |x| 0.5 * x * (1.0 + gelu_tanh_inner(x)),
                    |x| {
                        let t = gelu_tanh_inner(x);
                        let inner = (2.0 / PI).sqrt() * (1.0 + 3.0 * 0.044715 * x * x);
                        0.5 * (1.0 + t) + 0.5 * x * (1.0 - t * t) * inner
                    },
                )
            },
        ),
        case(
            "sigmoid",
            |x| x.sigmoid(),
            sigmoid,
            |x| sigmoid(x) * sigmoid(-x),
        ),
        case(
            "tanh",
            |x| x.tanh(),
            f64::tanh,
            |x| {
                if x.is_infinite() {
                    0.0
                } else {
                    x.cosh().powi(-2)
                }
            },
        ),
        near(8.0, case("sin", |x| x.sin(), f64::sin, f64::cos)),
        near(8.0, case("cos", |x| x.cos(), f64::cos, |x| -x.sin())),
        case("round", |x| x.round(), f64::round_ties_even, |_| 0.0),
        case("trunc", |x| x.trunc(), f64::trunc, |_| 0.0),
        case("ceil", |x| x.ceil(), f64::ceil, |_| 0.0),
        case("log1p", |x| x.log1p(), f64::ln_1p, |x| 1.0 / (1.0 + x)),
        case("expm1", |x| x.expm1(), f64::exp_m1, f64::exp),
        near(
            1.5,
            case("tan", |x| x.tan(), f64::tan, |x| 1.0 + x.tan().powi(2)),
        ),
        near(
            1.1,
            case(
                "asin",
                |x| x.asin(),
                f64::asin,
                |x| (1.0 - x * x).sqrt().recip(),
            ),
        ),
        near(
            1.1,
            case(
                "acos",
                |x| x.acos(),
                f64::acos,
                |x| -(1.0 - x * x).sqrt().recip(),
            ),
        ),
        case("atan", |x| x.atan(), f64::atan, |x| (1.0 + x * x).recip()),
        case("sinh", |x| x.sinh(), f64::sinh, f64::cosh),
        case("cosh", |x| x.cosh(), f64::cosh, f64::sinh),
        case(
            "asinh",
            |x| x.asinh(),
            libm::asinh,
            |x| x.hypot(1.0).recip(),
        ),
        case(
            "acosh",
            |x| x.acosh(),
            |x| if x < 1.0 { f64::NAN } else { libm::acosh(x) },
            |x| ((x - 1.0).sqrt() * (x + 1.0).sqrt()).recip(),
        ),
        near(
            1.1,
            case(
                "atanh",
                |x| x.atanh(),
                libm::atanh,
                |x| (1.0 - x * x).recip(),
            ),
        ),
    ]
}

/// What is special and `n` numbers within `reach`, in no order.
fn arguments(n: usize, reach: f64) -> Vec<f32> {
    let special = [
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        0.0,
        -0.0,
        1e-30,
        -1e-30,
        1e-4,
        -1e-4,
        1e10,
        -1e10,
        0.5,
        -0.5,
        1.5,
        -1.5,
        2.5,
    ];
    let within = (0..n).map(|i| ((i * 7919 % 2003) as f64 / 1001.0 - 1.0) * reach);
    let all = special.into_iter().chain(within.map(|x| x as f32));
    all.take(n).collect()
}

/// `Ok` if `got` is as near to `want` as the tolerances ask, or what `F32` makes of it.
fn near(got: f32, want: f64, relative: f64, absolute: f64) -> bool {
    let single = want as f32;
    got == single
        || got.is_nan() && want.is_nan()
        || single.is_finite() && (f64::from(got) - want).abs() <= relative * want.abs() + absolute
}

#[test]
fn every_function_is_near_the_exact_one() {
    let _one = one_at_a_time();
    for d in devices() {
        for c in cases() {
            for n in [0, 1, 257, 65_539] {
                let data = arguments(n, c.reach);
                let x = Tensor::from_vec(data.clone(), &[n], &d).requires_grad();
                let y = (c.f)(&x);
                assert_eq!((y.shape(), y.dtype()), (&[n][..], DType::F32), "{}", c.name);
                if n == 0 {
                    assert!(y.detach().to_vec().is_empty());
                    continue;
                }
                let dx = (&y * -2.0).sum().backward().get(&x).unwrap().to_vec();
                for ((&x, y), dx) in data.iter().zip(y.to_vec()).zip(dx) {
                    let at = f64::from(x);
                    // WGSL promises the sine between -pi and pi, and some drivers give 0 far away.
                    let shader = ["(Vulkan)", "WebG"].iter().any(|s| d.name().contains(s));
                    let wave = shader && ["sin", "cos", "tan"].contains(&c.name);
                    if wave && at.abs() > 1e5 {
                        continue;
                    }
                    // Nor does it promise digits next to a zero of the sine.
                    let least = 200.0 * f64::from(f32::MIN_POSITIVE);
                    let least = if wave { 1e-6 } else { least };
                    let want = (c.exact)(at);
                    // Shaders may take a subnormal exponential for 0, and `x` multiplies it.
                    assert!(
                        near(y, want, c.value, least),
                        "{} of {x:e} on {d:?}: {y:e}, not {want:e}",
                        c.name
                    );
                    // Where the function has no value or none that is finite, neither do the
                    // devices agree on a slope, nor PyTorch.
                    if !at.is_finite() || !want.is_finite() || !(want as f32).is_finite() {
                        continue;
                    }
                    let want = -2.0 * (c.slope)(at);
                    assert!(
                        near(dx, want, c.derivative, if wave { 4e-6 } else { 1e-6 }),
                        "slope of {} at {x:e} on {d:?}: {dx:e}, not {want:e}",
                        c.name
                    );
                }
            }
        }
    }
}

type ExactPair = fn(f64, f64) -> f64;
type PairCase = (
    &'static str,
    fn(&Tensor, &Tensor) -> Tensor,
    ExactPair,
    [ExactPair; 2],
);

fn pairs() -> [PairCase; 5] {
    [
        (
            "hypot",
            |x, y| x.hypot(y),
            f64::hypot,
            [|x, y| x / x.hypot(y), |x, y| y / x.hypot(y)],
        ),
        (
            "remainder",
            |x, y| x.remainder(y),
            |x, y| {
                let r = x % y;
                if r != 0.0 && (r < 0.0) != (y < 0.0) {
                    r + y
                } else {
                    r
                }
            },
            [|_, _| 1.0, |x, y| -(x / y).floor()],
        ),
        (
            "logaddexp",
            |x, y| x.logaddexp(y),
            |x, y| {
                if x == y {
                    x + LN_2
                } else {
                    x.max(y) + (-(x - y).abs()).exp().ln_1p()
                }
            },
            [|x, y| sigmoid(x - y), |x, y| sigmoid(y - x)],
        ),
        (
            "prelu",
            |x, y| x.prelu(y),
            |x, y| if x > 0.0 { x } else { y * x },
            [
                |x, y| if x > 0.0 { 1.0 } else { y },
                |x, _| if x > 0.0 { 0.0 } else { x },
            ],
        ),
        (
            "div_trunc",
            |x, y| x.div_trunc(y),
            |x, y| f64::from((x as f32 / y as f32).trunc()),
            [|_, _| 0.0, |_, _| 0.0],
        ),
    ]
}

#[test]
fn functions_of_two_tensors_broadcast_and_are_near_the_exact_ones() {
    let _one = one_at_a_time();
    for d in devices() {
        for (name, f, exact, slopes) in pairs() {
            for (sx, sy) in [([1, 71], [1, 71]), ([33, 70], [1, 70]), ([33, 70], [1, 1])] {
                // PReLU takes a weight for each entry of axis 1, without the first one.
                let weights = name == "prelu";
                let ny: usize = sy.iter().product();
                let mut vx = arguments(sx[0] * sx[1], 9.0);
                let mut vy: Vec<f32> = arguments(ny + 16, 3.0)[16..].to_vec();
                vy.iter_mut().for_each(|y| *y += 0.001);
                if name == "remainder" || name == "div_trunc" {
                    vx.iter_mut().for_each(|x| *x = x.clamp(-1e5, 1e5));
                }
                let shape_y: &[usize] = if weights { &sy[1..] } else { &sy };
                let x = Tensor::from_vec(vx.clone(), &sx, &d).requires_grad();
                let y = Tensor::from_vec(vy.clone(), shape_y, &d).requires_grad();
                let z = f(&x, &y);
                assert_eq!(z.shape(), sx, "{name}");
                let grads = (name != "div_trunc").then(|| z.sum().backward());
                let z = z.to_vec();
                let mut dy = vec![0.0; ny];
                let mut whole = vec![true; ny];
                for (i, &a) in vx.iter().enumerate() {
                    let j = i % sx[1] % ny;
                    let (a, b) = (f64::from(a), f64::from(vy[j]));
                    let want = exact(a, b);
                    // The logarithm of a sum near 1 is near 0.
                    assert!(
                        near(z[i], want, 4e-6, 1e-6),
                        "{name} of {a:e} and {b:e} on {d:?}: {:e}, not {want:e}",
                        z[i]
                    );
                    dy[j] += slopes[1](a, b);
                    whole[j] &= a.is_finite() && want.is_finite();
                }
                let Some(grads) = grads else { continue };
                let (gx, gy) = (
                    grads.get(&x).unwrap().to_vec(),
                    grads.get(&y).unwrap().to_vec(),
                );
                for (i, &a) in vx.iter().enumerate().filter(|a| a.1.is_finite()) {
                    let (a, b) = (f64::from(a), f64::from(vy[i % sx[1] % ny]));
                    let want = slopes[0](a, b);
                    let ok = near(gx[i], want, 1e-5, 1e-6);
                    assert!(
                        ok,
                        "slope of {name} at {a:e} and {b:e} on {d:?}: {:e}, not {want:e}",
                        gx[i]
                    );
                }
                for j in (0..ny).filter(|&j| whole[j]) {
                    let ok = near(gy[j], dy[j], 1e-4, 1e-4);
                    assert!(
                        ok,
                        "slope {j} of {name} in the second on {d:?}: {}, not {}",
                        gy[j], dy[j]
                    );
                }
            }
        }
        // Infinite even next to NaN, as in C.
        let special = [f32::INFINITY, f32::NEG_INFINITY, f32::NAN, 0.0];
        let x = Tensor::from_vec(special.to_vec(), &[4, 1], &d);
        let y = Tensor::from_vec(special.to_vec(), &[1, 4], &d);
        for (i, h) in x.hypot(&y).to_vec().into_iter().enumerate() {
            let want = special[i / 4].hypot(special[i % 4]);
            assert!(
                h == want || h.is_nan() && want.is_nan(),
                "hypot {i} on {d:?}: {h}, not {want}"
            );
        }
    }
}

#[test]
fn half_of_an_axis_gates_the_other() {
    let _one = one_at_a_time();
    for d in devices() {
        for shape in [vec![6, 5, 4], vec![2, 1000], vec![70, 1026]] {
            let n: usize = shape.iter().product();
            let v = arguments(n + 16, 5.0)[16..].to_vec();
            let x = Tensor::from_vec(v, &shape, &d);
            for axis in 0..shape.len() as isize {
                let len = shape[axis as usize];
                if len % 2 == 1 {
                    continue;
                }
                let parts = [0, len / 2].map(|at| x.narrow(axis, at, len / 2).to_vec());
                let got = x.glu(axis).to_vec();
                assert_eq!(got.len(), n / 2);
                for ((&a, &b), got) in parts[0].iter().zip(&parts[1]).zip(got) {
                    let want = f64::from(a) * sigmoid(f64::from(b));
                    assert!(
                        near(got, want, 4e-6, 1e-30),
                        "{a} gated by {b} on {d:?}: {got}, not {want}"
                    );
                }
            }
        }
    }
}

type Compare = (
    &'static str,
    fn(&Tensor, &Tensor) -> Tensor,
    fn(f32, f32) -> bool,
);

/// Four conditions share a word, so the lengths are not multiples of 4.
#[test]
fn comparisons_and_choices_broadcast() {
    let relations: [Compare; 6] = [
        ("eq", |x, y| x.eq(y), |x, y| x == y),
        ("ne", |x, y| x.ne(y), |x, y| x != y),
        ("lt", |x, y| x.lt(y), |x, y| x < y),
        ("le", |x, y| x.le(y), |x, y| x <= y),
        ("gt", |x, y| x.gt(y), |x, y| x > y),
        ("ge", |x, y| x.ge(y), |x, y| x >= y),
    ];
    let shapes: [[&[usize]; 3]; 8] = [
        [&[0], &[0], &[0]],
        [&[1], &[1], &[1]],
        [&[70_003], &[70_003], &[70_003]],
        [&[70_003], &[], &[70_003]],
        [&[], &[70_003], &[70_003]],
        [&[37, 111], &[111], &[37, 111]],
        [&[5, 1, 7], &[5, 3, 1], &[5, 3, 7]],
        [&[3, 1], &[1, 2049], &[3, 2049]],
    ];
    let words = |t: &Tensor| t.to_vec().into_iter().map(f32::to_bits).collect::<Vec<_>>();
    let _one = one_at_a_time();
    for d in devices() {
        for [sx, sy, all] in shapes {
            let make = |shape: &[usize], skip: usize| {
                let n: usize = shape.iter().product();
                // Few values, so that some are equal.
                let v = arguments(n + skip, 2.0).split_off(skip);
                let v = v
                    .into_iter()
                    .map(|x| if x.abs() < 1e9 { (x * 4.0).round() } else { x });
                Tensor::from_vec(v.collect(), shape, &d)
            };
            let (x, y) = (make(sx, 0), make(sy, 1));
            let wide = |t: &Tensor| t.expand(all).to_vec();
            let (vx, vy) = (wide(&x), wide(&y));
            for (name, f, holds) in relations {
                let got = f(&x, &y);
                assert_eq!((got.dtype(), got.shape()), (DType::Bool, all), "{name}");
                let want: Vec<i32> = vx
                    .iter()
                    .zip(&vy)
                    .map(|(&x, &y)| holds(x, y) as i32)
                    .collect();
                assert_eq!(
                    got.to_dtype(DType::I32).to_vec_i32(),
                    want,
                    "{name} of {sx:?} and {sy:?} on {d:?}"
                );
                // Integers that `F32` does not tell apart.
                if all.iter().product::<usize>() > 0 {
                    let big = Tensor::from_i32(vec![1_000_000_000], &[], &d);
                    let near =
                        |t: &Tensor| &t.keep(&t.eq(t)).clamp(-9.0, 9.0).to_dtype(DType::I32) + &big;
                    let (i, j) = (near(&x), near(&y));
                    let ints = |t: &Tensor| t.expand(all).to_vec_i32();
                    let (vi, vj) = (ints(&i), ints(&j));
                    let base = 1_000_000_000;
                    let want: Vec<i32> = (vi.iter().zip(&vj))
                        .map(|(&i, &j)| holds((i - base) as f32, (j - base) as f32) as i32)
                        .collect();
                    assert_eq!(
                        f(&i, &j).to_dtype(DType::I32).to_vec_i32(),
                        want,
                        "{name} of integers on {d:?}"
                    );
                }
            }
            // Each operand may be the one that is repeated.
            let c = x.lt(&y);
            let conditions = c.to_dtype(DType::I32).to_vec_i32();
            for (a, b) in [(&x, &y), (&y, &x)] {
                let (a, b) = (a.requires_grad(), b.requires_grad());
                let got = Tensor::where_(&c, &a, &b);
                let pick: Vec<f32> = (conditions
                    .iter()
                    .zip(wide(&a.detach()).iter().zip(wide(&b.detach()))))
                .map(|(&c, (&a, b))| if c != 0 { a } else { b })
                .collect();
                let pick = Tensor::from_vec(pick, all, &Device::cpu());
                assert_eq!(
                    words(&got.detach()),
                    words(&pick),
                    "{sx:?} and {sy:?} on {d:?}"
                );
                if conditions.is_empty() {
                    continue;
                }
                let grads = got.sum().backward();
                for (side, taken) in [(&a, true), (&b, false)] {
                    // How often each element was taken, by its position.
                    let n = side.len();
                    let places: Vec<i32> = (0..n as i32).collect();
                    let places = Tensor::from_i32(places, side.shape(), &d)
                        .expand(all)
                        .to_vec_i32();
                    let mut want = vec![0.0; n];
                    for (&at, _) in places
                        .iter()
                        .zip(&conditions)
                        .filter(|(_, c)| (**c != 0) == taken)
                    {
                        want[at as usize] += 1.0;
                    }
                    assert_eq!(
                        grads.get(side).unwrap().to_vec(),
                        want,
                        "{sx:?} and {sy:?} on {d:?}"
                    );
                }
            }
            // A condition with fewer elements than the sides.
            if sx.len() == 2 && sx[1] == 1 {
                let (c, zero) = (x.lt(0.0), Tensor::zeros(&[], &d));
                let got = Tensor::where_(&c, &y, &zero).to_vec();
                for (i, g) in got.iter().enumerate() {
                    let want = if x.to_vec()[i / all[1]] < 0.0 {
                        vy[i]
                    } else {
                        0.0
                    };
                    assert!(
                        *g == want || g.is_nan() && want.is_nan(),
                        "{i} on {d:?}: {g}, not {want}"
                    );
                }
            }
        }
        let x = Tensor::from_vec(vec![-0.0, f32::NAN, 1.0], &[3], &d);
        let mask = Tensor::from_i32(vec![0, 0, 1], &[3], &d);
        let y = x.masked_fill(&mask, -0.0);
        assert_eq!(words(&y)[0], 0x8000_0000, "{d:?}");
        assert_eq!(words(&y)[2], 0x8000_0000, "{d:?}");
        assert!(y.to_vec()[1].is_nan(), "{d:?}");
    }
}

/// The same bits as the two operations, whose gradients it has.
#[test]
fn adding_a_multiple_is_a_product_and_a_sum() {
    let _one = one_at_a_time();
    for d in devices() {
        for (sa, sb) in [
            (vec![0], vec![0]),
            (vec![7], vec![7]),
            (vec![100, 513], vec![100, 513]),
            (vec![2100, 3001], vec![2100, 3001]),
            (vec![5, 33], vec![33]),
        ] {
            let make = |shape: &[usize], skip: usize| {
                let n: usize = shape.iter().product();
                Tensor::from_vec(arguments(n + skip, 3.0).split_off(skip), shape, &d)
                    .requires_grad()
            };
            let (a, b) = (make(&sa, 0), make(&sb, 5));
            for s in [0.5, 1.0, -0.3] {
                let (got, want) = (a.add_scaled(&b, s), &a + &(&b * s));
                assert_eq!(got.shape(), want.shape());
                let near = |x: f32, y: f32| x == y || x.is_nan() && y.is_nan();
                assert!(
                    got.to_vec()
                        .iter()
                        .zip(want.to_vec())
                        .all(|(&x, y)| near(x, y)),
                    "{sa:?} on {d:?}"
                );
                if !got.is_empty() {
                    let (g, w) = (got.sum().backward(), want.sum().backward());
                    for t in [&a, &b] {
                        assert_eq!(
                            g.get(t).unwrap().to_vec(),
                            w.get(t).unwrap().to_vec(),
                            "{sa:?} on {d:?}"
                        );
                    }
                }
            }
        }
    }
}

/// Bounds that are tensors or no numbers take another path, and integers another one.
#[test]
fn clamping_takes_any_kind_of_bound() {
    let _one = one_at_a_time();
    for d in devices() {
        let x = Tensor::from_vec(vec![-3.0, -1.0, 0.0, 1.0, 3.0, f32::NAN], &[6], &d);
        let want = [-1.0, -1.0, 0.0, 1.0, 2.0];
        let bound = |v: f32| Tensor::full(v, &[], &d);
        for y in [
            x.clamp(-1.0, 2.0),
            x.clamp(-1, 2i64),
            x.clamp(&bound(-1.0), &bound(2.0)),
        ] {
            let y = y.to_vec();
            assert_eq!(y[..5], want, "{d:?}");
            assert!(y[5].is_nan(), "{d:?}");
        }
        assert!(
            x.clamp(f32::NAN, 1.0).to_vec().iter().all(|v| v.is_nan()),
            "{d:?}"
        );
        // The upper bound wins, as in PyTorch.
        assert_eq!(x.clamp(2.0, 1.0).to_vec()[..5], [1.0; 5], "{d:?}");
        let i = Tensor::from_i32(vec![-5, 0, 16_777_217], &[3], &d).clamp(-2, 16_777_216);
        assert_eq!(
            (i.dtype(), i.to_vec_i32()),
            (DType::I32, vec![-2, 0, 16_777_216]),
            "{d:?}"
        );
        let signs = Tensor::from_i32(vec![-5, 0, 7], &[3], &d).sign();
        assert_eq!(
            (signs.dtype(), signs.to_vec_i32()),
            (DType::I32, vec![-1, 0, 1]),
            "{d:?}"
        );
    }
}

/// A part of a tensor whose elements are smaller than a word, against the same part of its values.
#[test]
fn parts_of_small_types_are_the_same_as_of_wide_ones() {
    let (rows, columns) = (31, 1003);
    let _one = one_at_a_time();
    for d in devices() {
        let v: Vec<f32> = (0..rows * columns)
            .map(|i| (i * 7919 % 251) as f32 - 100.0)
            .collect();
        let x = Tensor::from_vec(v, &[rows, columns], &d);
        for dtype in [
            DType::F16,
            DType::BF16,
            DType::U8,
            DType::I8,
            DType::Bool,
            DType::I4,
        ] {
            let small = x.to_dtype(dtype);
            let wide = small.to_dtype(DType::F32);
            let same = |a: Tensor, b: Tensor, what: &str| {
                assert_eq!((a.dtype(), a.shape()), (dtype, b.shape()), "{what}");
                assert_eq!(a.to_vec(), b.to_vec(), "{what} of {dtype:?} on {d:?}");
            };
            for (start, len) in [
                (0, 1),
                (0, 2),
                (1, 1),
                (3, 1),
                (5, 4),
                (30, 1),
                (7, 24),
                (0, 31),
            ] {
                let what = format!("rows {start}+{len}");
                same(
                    small.narrow(0, start, len),
                    wide.narrow(0, start, len),
                    &what,
                );
                let what = format!("columns {start}+{len}");
                same(
                    small.narrow(1, start, len),
                    wide.narrow(1, start, len),
                    &what,
                );
                let turn = |t: &Tensor| t.narrow(0, start, len).narrow(1, 2, 5).transpose(0, 1);
                same(turn(&small), turn(&wide), "a corner, transposed");
            }
            let last = |t: &Tensor| {
                t.reshape(&[rows * columns])
                    .narrow(0, rows * columns - 1, 1)
            };
            same(last(&small), last(&wide), "the last element");
        }
        // The gradient has the shape of the whole.
        let x = Tensor::ones(&[9, 5], &d)
            .to_dtype(DType::F16)
            .requires_grad();
        let y = &x.narrow(0, 1, 1).to_dtype(DType::F32) * 3.0;
        let g = y.sum().backward().get(&x).unwrap().to_vec();
        let want: Vec<f32> = (0..45)
            .map(|i| if (5..10).contains(&i) { 3.0 } else { 0.0 })
            .collect();
        assert_eq!(g, want, "{d:?}");
    }
}

/// A number for each index of one axis, on either side, against the same tensor written in full.
#[test]
fn one_number_per_channel() {
    for d in devices() {
        // Rows of elements after the axis that lie in fours, and others.
        for shape in [
            [2, 3, 4, 4],
            [3, 5, 2, 2],
            [2, 3, 5, 3],
            [1, 7, 1, 1],
            [4, 1, 3, 8],
        ] {
            for axis in 0..4 {
                let len = shape.iter().product();
                let x = Tensor::from_vec(arguments(len, 3.0), &shape, &d);
                let mut one = [1; 4];
                one[axis] = shape[axis];
                let y: Vec<f32> = (0..shape[axis]).map(|i| 0.5 - i as f32).collect();
                let after: usize = shape[axis + 1..].iter().product();
                let full = (0..len).map(|i| y[i / after % shape[axis]]).collect();
                let (y, full) = (
                    Tensor::from_vec(y, &one, &d),
                    Tensor::from_vec(full, &shape, &d),
                );
                let same = |got: Tensor, want: Tensor, what: &str| {
                    for (i, (g, w)) in got.to_vec().iter().zip(want.to_vec()).enumerate() {
                        assert!(
                            *g == w || (g.is_nan() && w.is_nan()),
                            "{what}, axis {axis} of {shape:?}, number {i} on {d:?}: {g}, not {w}"
                        );
                    }
                };
                same(&x - &y, &x - &full, "sub");
                same(&y - &x, &full - &x, "sub from it");
                same(x.maximum(&y), x.maximum(&full), "maximum");
                same(x.remainder(&y), x.remainder(&full), "remainder");
                same(y.remainder(&x), full.remainder(&x), "remainder of it");
                let greater = |a: &Tensor, b: &Tensor| a.gt(b).to_dtype(DType::F32);
                same(greater(&x, &y), greater(&x, &full), "greater");
                same(greater(&y, &x), greater(&full, &x), "greater than");
            }
        }
    }
}

/// A row for every line, and the two halves of each line, of lengths in fours and others.
#[test]
fn rows_and_halves_of_lines() {
    for d in devices() {
        for (lines, n) in [(3, 8), (5, 6), (4, 16), (2, 3), (1, 8), (7, 1)] {
            let values = |len: usize| {
                (0..len)
                    .map(|i| (i * 7 % 23) as f32 * 0.25 - 2.0)
                    .collect::<Vec<_>>()
            };
            let (v, r) = (values(lines * n), values(n));
            let x = Tensor::from_vec(v.clone(), &[lines, n], &d);
            let row = Tensor::from_vec(r.clone(), &[n], &d);
            let want: Vec<f32> = v.iter().enumerate().map(|(i, v)| v - r[i % n]).collect();
            assert_eq!((&x - &row).to_vec(), want, "{lines} lines of {n} on {d:?}");
            let want: Vec<f32> = want.iter().map(|v| -v).collect();
            assert_eq!(
                (&row - &x).to_vec(),
                want,
                "a row minus {lines} lines of {n} on {d:?}"
            );
            let over = x.gt(&row).to_dtype(DType::F32).to_vec();
            assert!(
                over.iter()
                    .zip(&want)
                    .all(|(o, w)| *o == f32::from(*w < 0.0)),
                "{lines} {n} on {d:?}"
            );
            // Halves of `2 n`: the second one starts at `n`.
            let v = values(2 * lines * n);
            let got = Tensor::from_vec(v.clone(), &[lines, 2 * n], &d)
                .glu(-1)
                .to_vec();
            for (i, got) in got.into_iter().enumerate() {
                let at = i / n * 2 * n + i % n;
                let want = f64::from(v[at]) / (1.0 + (-f64::from(v[at + n])).exp());
                assert!(
                    (f64::from(got) - want).abs() < 1e-6,
                    "glu {i} of {lines} lines of {n} on {d:?}"
                );
            }
        }
    }
}

/// Quotients and remainders of integers, against those in 64 bits.
#[test]
fn integers_divide_exactly() {
    let edges = [
        i32::MIN,
        i32::MIN + 1,
        -16_777_217,
        -3,
        -2,
        -1,
        0,
        1,
        2,
        3,
        16_777_217,
        i32::MAX - 1,
        i32::MAX,
    ];
    let mut pairs: Vec<(i32, i32)> = edges.iter().flat_map(|&a| edges.map(|b| (a, b))).collect();
    // Quotients of all sizes, among them those that a float of 24 bits rounds to the next one.
    let mut seed = 1u32;
    for i in 0..5000 {
        let mut next = || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            seed as i32
        };
        let (a, b) = (next(), next() >> (i % 31));
        pairs.extend([
            (a, b),
            (a / b.max(1) * b.max(1), b),
            (a / b.max(1) * b.max(1) - 1, b),
        ]);
    }
    let n = pairs.len();
    let (a, b): (Vec<i32>, Vec<i32>) = pairs.into_iter().unzip();
    let of = |f: fn(i64, i64) -> i64| -> Vec<i32> {
        (a.iter().zip(&b))
            .map(|(&a, &b)| {
                if b == 0 {
                    0
                } else {
                    f(a.into(), b.into()) as i32
                }
            })
            .collect()
    };
    let floored = |a: i64, b: i64| (a % b + b) % b;
    for d in devices() {
        let make = |v: &[i32]| Tensor::from_i32(v.to_vec(), &[n], &d);
        let (x, y) = (make(&a), make(&b));
        assert_eq!(
            x.div_trunc(&y).to_vec_i32(),
            of(|a, b| a / b),
            "quotient on {d:?}"
        );
        assert_eq!(x.fmod(&y).to_vec_i32(), of(|a, b| a % b), "fmod on {d:?}");
        assert_eq!(
            x.remainder(&y).to_vec_i32(),
            of(floored),
            "remainder on {d:?}"
        );
        // A column by a row, and a number.
        let (column, row) = (
            Tensor::from_i32(a[..60].to_vec(), &[60, 1], &d),
            Tensor::from_i32(b[200..207].to_vec(), &[7], &d),
        );
        let want: Vec<i32> = a[..60]
            .iter()
            .flat_map(|&a| b[200..207].iter().map(move |&b| (a, b)))
            .map(|(a, b)| {
                if b == 0 {
                    0
                } else {
                    floored(a.into(), b.into()) as i32
                }
            })
            .collect();
        assert_eq!(
            column.remainder(&row).to_vec_i32(),
            want,
            "remainder of a table on {d:?}"
        );
        let seven = Tensor::from_i32(vec![-7], &[], &d);
        let want: Vec<i32> = a.iter().map(|&a| (i64::from(a) / -7) as i32).collect();
        assert_eq!(
            x.div_trunc(&seven).to_vec_i32(),
            want,
            "by a number on {d:?}"
        );
    }
}

/// Operations on `F16` and `BF16` against converting, computing in `F32` and converting back, over
/// every number that the type has.
#[test]
fn half_precision_has_the_bits_of_three_passes() {
    type Two = fn(&Tensor, &Tensor) -> Tensor;
    let two: [(&str, Two); 6] = [
        ("add", |a, b| a + b),
        ("sub", |a, b| a - b),
        ("mul", |a, b| a * b),
        ("div", |a, b| a / b),
        ("maximum", |a, b| a.maximum(b)),
        ("minimum", |a, b| a.minimum(b)),
    ];
    type One = fn(&Tensor) -> Tensor;
    let one: [(&str, One); 14] = [
        ("neg", |x| x.neg()),
        ("abs", |x| x.abs()),
        ("exp", |x| x.exp()),
        ("ln", |x| x.ln()),
        ("sqrt", |x| x.sqrt()),
        ("relu", |x| x.relu()),
        ("sigmoid", |x| x.sigmoid()),
        ("tanh", |x| x.tanh()),
        ("gelu tanh", |x| x.gelu()),
        ("erf", |x| x.erf()),
        ("erfc", |x| x.erfc()),
        ("floor", |x| x.floor()),
        ("add scalar", |x| x + 1.5),
        ("mul scalar", |x| x * -0.3),
    ];
    let _one = one_at_a_time();
    for d in devices() {
        for ty in [DType::F16, DType::BF16] {
            let bits = |i: u32| match ty {
                DType::F16 => half::f16::from_bits(i as u16).to_f32(),
                _ => half::bf16::from_bits(i as u16).to_f32(),
            };
            let same = |got: Tensor, want: Tensor, what: &str| {
                assert_eq!((got.dtype(), got.shape()), (ty, want.shape()), "{what}");
                for (i, (g, w)) in got.to_vec().iter().zip(want.to_vec()).enumerate() {
                    let equal = g.to_bits() == w.to_bits() || (g.is_nan() && w.is_nan());
                    assert!(
                        equal,
                        "{what} of {ty:?} number {i} on {d:?}: {g:e}, not {w:e}"
                    );
                }
            };
            // The last length leaves half a word, and the first ones less than a vector.
            for n in [1, 2, 3, 5, 4097, 65535] {
                let of = |step: u32| {
                    let v = (0..n).map(|i| bits((i * step + 0x3c01) & 0xffff)).collect();
                    Tensor::from_vec(v, &[n as usize], &d).to_dtype(ty)
                };
                let (x, y) = (of(1), of(40503));
                let (wx, wy) = (x.to_dtype(DType::F32), y.to_dtype(DType::F32));
                for (name, f) in one {
                    same(f(&x), f(&wx).to_dtype(ty), name);
                }
                for c in cases() {
                    same((c.f)(&x), (c.f)(&wx).to_dtype(ty), c.name);
                }
                for (name, f) in two {
                    same(f(&x, &y), f(&wx, &wy).to_dtype(ty), name);
                }
                // What follows the last element in its word is not a number that somebody can read
                // by joining tensors.
                let joined = Tensor::cat(&[&x.exp(), &x.exp()], 0);
                let wide = wx.exp().to_dtype(ty).to_dtype(DType::F32);
                same(
                    joined,
                    Tensor::cat(&[&wide, &wide], 0).to_dtype(ty),
                    "joined",
                );
            }
            let none = Tensor::from_vec(vec![], &[0], &d).to_dtype(ty);
            assert_eq!((none.exp().len(), none.silu().dtype()), (0, ty));
            // Other shapes and types still work, and so do gradients.
            let x = Tensor::from_vec(arguments(12, 2.0), &[3, 4], &d).to_dtype(ty);
            let wide = x.to_dtype(DType::F32);
            let row = |t: &Tensor| t + &t.narrow(0, 1, 1);
            same(row(&x), row(&wide).to_dtype(ty), "a row");
            assert_eq!((&x * &wide).dtype(), DType::F32);
            let x = x.requires_grad();
            let g = x.silu().sum().backward().get(&x).unwrap().clone();
            let wide = wide.requires_grad();
            let want = wide.silu().sum().backward().get(&wide).unwrap().clone();
            same(g, want.to_dtype(ty), "the gradient");
        }
    }
}

/// Composed of basic operations they took up to 25 passes over the tensor.
#[cfg(not(target_arch = "wasm32"))]
#[test]
fn each_takes_one_pass_from_the_first_call() {
    let _one = one_at_a_time();
    for d in devices() {
        let old = d.fusion_counts().map(|_| d.set_fusion(Fusion::Off));
        let x = Tensor::from_vec(arguments(1000, 0.9), &[10, 100], &d);
        let one = Tensor::full(1.0, &[10, 100], &d);
        // The device keeps constants of one number: the first time, this one is copied there.
        let _zero = Tensor::from_vec(vec![0.0], &[], &d);
        let launches = |f: &dyn Fn() -> Tensor| -> u64 {
            let (_, report) = Profile::new(&d).run(f).unwrap();
            report.kernels.iter().map(|k| k.launches).sum::<u64>()
        };
        // Nothing is counted on a device without a clock.
        let counts = launches(&|| x.relu()) == 1;
        for c in cases().into_iter().filter(|_| counts) {
            assert_eq!(launches(&|| (c.f)(&x)), 1, "{} on {d:?}", c.name);
            let x = x.requires_grad();
            let y = (c.f)(&x);
            let back = launches(&|| y.backward_with(&one).get(&x).unwrap().clone());
            assert!(back <= 2, "gradient of {} on {d:?}: {back} passes", c.name);
        }
        for (name, f, ..) in pairs().into_iter().filter(|p| counts && p.0 != "prelu") {
            assert_eq!(launches(&|| f(&x, &one)), 1, "{name} on {d:?}");
        }
        for ty in [DType::F16, DType::BF16] {
            let x = x.to_dtype(ty);
            for (name, f) in [
                ("gelu", (|x| x.gelu_erf()) as fn(&Tensor) -> Tensor),
                ("exp", |x| x.exp()),
                ("add scalar", |x| x + 1.5),
                ("mul", |x| x * x),
            ] {
                if counts {
                    assert_eq!(launches(&|| f(&x)), 1, "{name} of {ty:?} on {d:?}");
                }
            }
        }
        let (whole, ten) = (
            (&x * 1e4).to_dtype(DType::I32),
            Tensor::from_i32(vec![10; 1000], &[10, 100], &d),
        );
        if counts {
            assert_eq!(
                launches(&|| whole.div_trunc(&ten)),
                1,
                "whole quotient on {d:?}"
            );
            assert_eq!(
                launches(&|| whole.remainder(&ten)),
                1,
                "whole remainder on {d:?}"
            );
            assert_eq!(launches(&|| x.glu(-1)), 1, "glu on {d:?}");
            assert_eq!(launches(&|| x.gt(&one)), 1, "greater on {d:?}");
            assert_eq!(launches(&|| x.ne(&one)), 1, "not equal on {d:?}");
            let mask = x.gt(&one);
            assert_eq!(
                launches(&|| Tensor::where_(&mask, &x, &one)),
                1,
                "where on {d:?}"
            );
            // The first time that a device sees a number it is sent there, and it stays.
            x.masked_fill(&mask, 0.0);
            assert_eq!(
                launches(&|| x.masked_fill(&mask, 0.0)),
                1,
                "masked_fill on {d:?}"
            );
        }
        if let Some(old) = old {
            d.set_fusion(old);
        }
    }
}
