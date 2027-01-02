//! The operations of transformer decoders that backends have in one pass, against plain loops in
//! `f64`, and the key/value cache that writes in place.

#[cfg(not(target_arch = "wasm32"))]
use forja::Status;
use forja::nn::{AttentionOptions, KvCache, KvPool, Projected, Rope, attention, rotary};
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

/// Largest difference relative to the largest value of `want`; NaN if there is one.
fn error(got: &[f32], want: &[f32]) -> f32 {
    assert_eq!(got.len(), want.len());
    let scale = want.iter().fold(1e-6f32, |m, v| m.max(v.abs()));
    let diff = got.iter().zip(want).map(|(g, w)| (g - w).abs() / scale);
    diff.fold(0.0, |m, d| if d <= m { m } else { d })
}

#[derive(Clone, Copy, Debug)]
struct Case {
    batch: usize,
    heads: usize,
    kv: usize,
    tq: usize,
    tk: usize,
    d: usize,
    causal: bool,
    scale: Option<f32>,
}

/// Attention with loops.
fn reference(q: &[f32], k: &[f32], v: &[f32], c: Case) -> Vec<f32> {
    let Case {
        batch,
        heads,
        kv,
        tq,
        tk,
        d,
        ..
    } = c;
    let scale = c.scale.map_or(1.0 / (d as f64).sqrt(), |s| s as f64);
    let mut out = Vec::new();
    for line in 0..batch * heads * tq {
        let (head, i) = (line / tq, line % tq);
        let from = (head / heads * kv + head % heads / (heads / kv)) * tk * d;
        let seen = if c.causal { tk - tq + i + 1 } else { tk };
        let q = &q[line * d..][..d];
        let row = |x: &[f32], j: usize, e: usize| x[from + j * d + e] as f64;
        let scores: Vec<f64> = (0..seen)
            .map(|j| scale * (0..d).map(|e| q[e] as f64 * row(k, j, e)).sum::<f64>())
            .collect();
        let top = scores.iter().fold(f64::MIN, |m, &s| m.max(s));
        let p: Vec<f64> = scores.iter().map(|s| (s - top).exp()).collect();
        let total: f64 = p.iter().sum();
        for e in 0..d {
            let y: f64 = p.iter().enumerate().map(|(j, p)| p * row(v, j, e)).sum();
            out.push((y / total) as f32);
        }
    }
    out
}

/// That of a picture of 1024 pixels in Stable Diffusion: the scores take 5 GiB, more than a buffer of many GPUs.
#[cfg(not(target_arch = "wasm32"))]
#[test]
fn attention_with_scores_that_do_not_fit() {
    let (mut rng, cpu) = (Rng::new(3), Device::cpu());
    let [q, k, v] = [0, 1, 2].map(|_| Tensor::randn(&[1, 5, 16384, 8], &mut rng, &cpu));
    let on = |dev: &Device| {
        let [q, k, v] = [&q, &k, &v].map(|t| t.to_device(dev));
        no_grad(|| attention(&q, &k, &v, None, false, None)).to_vec()
    };
    let want = on(&cpu);
    for dev in devices() {
        let far = want.iter().zip(on(&dev)).map(|(a, b)| (a - b).abs()).fold(0., |a: f32, b| if b > a || b.is_nan() { b } else { a });
        assert!(far < 1e-4, "{}: {far}", dev.name());
    }
}

/// The same in half precision, where whole heads go together, and where a single head is too large: 2 and 1.6 GiB of them.
#[cfg(not(target_arch = "wasm32"))]
#[test]
fn half_attention_with_scores_that_do_not_fit() {
    let (mut rng, cpu) = (Rng::new(4), Device::cpu());
    for (shape, causal) in [([4, 8, 4096, 40], false), ([4, 8, 4096, 40], true), ([1, 1, 20480, 40], false)] {
        let [q, k, v] = [0, 1, 2].map(|_| Tensor::randn(&shape, &mut rng, &cpu));
        let on = |dev: &Device| {
            let [q, k, v] = [&q, &k, &v].map(|t| t.to_device(dev));
            no_grad(|| attention(&q, &k, &v, None, causal, None)).to_vec()
        };
        let want = on(&cpu);
        for dev in devices().into_iter().filter(|d| *d != cpu) {
            let got = forja::autocast(DType::F16, || on(&dev));
            let far = want.iter().zip(got).map(|(a, b)| (a - b).abs()).fold(0., |a: f32, b| if b > a || b.is_nan() { b } else { a });
            assert!(far < 1e-2, "{} {shape:?} {causal}: {far}", dev.name());
        }
    }
}

#[test]
fn attention_matches_plain_loops() {
    let base = Case {
        batch: 1,
        heads: 4,
        kv: 2,
        tq: 1,
        tk: 1,
        d: 64,
        causal: true,
        scale: None,
    };
    let cases = [
        base,
        Case { tk: 37, ..base },
        // More keys than a workgroup has items, by one and by several times.
        Case { tk: 257, ..base },
        Case {
            tk: 700,
            d: 128,
            ..base
        },
        Case {
            tk: 300,
            tq: 3,
            batch: 2,
            ..base
        },
        Case {
            tk: 70,
            tq: 7,
            d: 24,
            heads: 6,
            kv: 3,
            ..base
        },
        // Not a multiple of 4 or 16 values, nor of 4 keys.
        Case {
            tk: 35,
            tq: 2,
            d: 30,
            heads: 3,
            kv: 3,
            ..base
        },
        // Enough queries for matrix products; blocks of them that end in the middle.
        Case {
            tk: 8,
            tq: 8,
            ..base
        },
        Case {
            tk: 75,
            tq: 45,
            batch: 2,
            d: 40,
            ..base
        },
        Case {
            tk: 300,
            tq: 131,
            heads: 8,
            kv: 1,
            ..base
        },
        Case {
            tk: 50,
            tq: 20,
            causal: false,
            scale: Some(0.7),
            ..base
        },
        // More queries than keys only make sense without causality.
        Case {
            tk: 5,
            tq: 33,
            causal: false,
            ..base
        },
        Case {
            tk: 270,
            tq: 2,
            causal: false,
            scale: Some(-0.3),
            ..base
        },
        Case {
            tk: 40,
            tq: 12,
            causal: false,
            scale: Some(-0.3),
            ..base
        },
    ];
    let mut rng = Rng::new(11);
    let cpu = Device::cpu();
    no_grad(|| {
        for c in cases {
            let q = Tensor::randn(&[c.batch, c.heads, c.tq, c.d], &mut rng, &cpu);
            let shape = [c.batch, c.kv, c.tk, c.d];
            let (k, v) = (
                Tensor::randn(&shape, &mut rng, &cpu),
                Tensor::randn(&shape, &mut rng, &cpu),
            );
            for dtype in [DType::F32, DType::F16] {
                let (k, v) = (k.to_dtype(dtype), v.to_dtype(dtype));
                let stored = |t: &Tensor| t.to_dtype(DType::F32).to_vec();
                let want = reference(&q.to_vec(), &stored(&k), &stored(&v), c);
                for dev in devices() {
                    let (q, k, v) = (q.to_device(&dev), k.to_device(&dev), v.to_device(&dev));
                    let got = attention(&q, &k, &v, None, c.causal, c.scale);
                    assert_eq!(got.shape(), q.shape());
                    let e = error(&got.to_vec(), &want);
                    assert!(e < 3e-6, "{c:?} {dtype:?} on {}: {e}", dev.name());
                    // The same from a cache with room to spare, filled in two steps.
                    if c.tk > 1 {
                        let mut cache = KvCache::with_dtype(dtype);
                        cache.reserve(c.tk + 9);
                        let part = |t: &Tensor, at: usize, n: usize| t.narrow(2, at, n);
                        cache.append(&part(&k, 0, c.tk - 1), &part(&v, 0, c.tk - 1));
                        let (k, v) = (part(&k, c.tk - 1, 1), part(&v, c.tk - 1, 1));
                        let got = cache.attention(&q, &k, &v, c.causal, c.scale);
                        let e = error(&got.to_vec(), &want);
                        assert!(e < 3e-6, "{c:?} {dtype:?} cached on {}: {e}", dev.name());
                    }
                }
            }
        }
    });
}

/// Scores so far apart that only one key counts, the largest first, last and in between.
#[test]
fn attention_with_extreme_scores() {
    let (tk, d) = (600, 64);
    for dev in devices() {
        for peak in [0, 255, 256, 599] {
            let k = (0..tk * d)
                .map(|i| if i / d == peak { 30.0 } else { -30.0 })
                .collect();
            let v = (0..tk * d).map(|i| (i / d) as f32).collect();
            let (k, v) = (
                Tensor::from_vec(k, &[1, 1, tk, d], &dev),
                Tensor::from_vec(v, &[1, 1, tk, d], &dev),
            );
            for tq in [1, 9] {
                let q = Tensor::full(5.0, &[1, 1, tq, d], &dev);
                let got = attention(&q, &k, &v, None, false, None).to_vec();
                assert!(
                    got.iter().all(|&x| x == peak as f32),
                    "peak {peak} on {}: {got:?}",
                    dev.name()
                );
            }
        }
    }
}

#[test]
fn rms_norm_and_swiglu_match_plain_loops() {
    let mut rng = Rng::new(12);
    let cpu = Device::cpu();
    // One row, rows shorter than a register or a workgroup, and many.
    for (rows, n) in [(1, 1024), (16, 128), (3, 7), (70, 1000), (1, 1)] {
        let x = Tensor::randn(&[rows, n], &mut rng, &cpu) * 3.0;
        let y = Tensor::randn(&[rows, n], &mut rng, &cpu) * 40.0;
        let w = Tensor::randn(&[n], &mut rng, &cpu);
        let (xs, ys, ws) = (x.to_vec(), y.to_vec(), w.to_vec());
        let eps = 1e-3;
        let norm: Vec<f32> = xs
            .chunks(n)
            .flat_map(|r| {
                let mean = r.iter().map(|&v| v as f64 * v as f64).sum::<f64>() / n as f64;
                let s = (mean + eps as f64).sqrt();
                r.iter()
                    .zip(&ws)
                    .map(move |(&v, &w)| (v as f64 / s * w as f64) as f32)
            })
            .collect();
        let gated = ys.iter().zip(&xs).map(|(&g, &u)| {
            let g = g as f64;
            (g / (1.0 + (-g).exp()) * u as f64) as f32
        });
        let gated: Vec<f32> = gated.collect();
        for dev in devices() {
            let (x, y, w) = (x.to_device(&dev), y.to_device(&dev), w.to_device(&dev));
            // With gradients the operations are composed: both ways are checked.
            for x in [x.clone(), x.requires_grad()] {
                let e = error(&x.rms_norm(&w, eps).to_vec(), &norm);
                assert!(e < 1e-6, "rms_norm {rows} x {n} on {}: {e}", dev.name());
                let e = error(&y.swiglu(&x).to_vec(), &gated);
                assert!(e < 1e-6, "swiglu {rows} x {n} on {}: {e}", dev.name());
            }
        }
    }
    for dev in devices() {
        let at = |v: &[f32]| Tensor::from_vec(v.to_vec(), &[v.len()], &dev);
        let far = at(&[-1000.0, 1000.0, 0.0, -100.0])
            .swiglu(&at(&[1.0, 1.0, 1.0, 1.0]))
            .to_vec();
        assert!(
            far[0] == 0.0 && far[1] == 1000.0 && far[2] == 0.0 && far[3].abs() < 1e-30,
            "{far:?}"
        );
    }
}

#[test]
fn silu_and_gelu_keep_their_digits_with_and_without_gradients() {
    let silu = |x: f64| x / (1.0 + (-x).exp());
    let gelu = |x: f64| x / 2.0 * libm::erfc(-x * std::f64::consts::FRAC_1_SQRT_2);
    // The square in the tail of GELU loses digits as it grows.
    keeps_its_digits(Tensor::silu, silu, 4e-6);
    keeps_its_digits(Tensor::gelu_erf, gelu, 2e-5);
}

fn keeps_its_digits(f: fn(&Tensor) -> Tensor, exact: fn(f64) -> f64, tolerance: f32) {
    let mut x: Vec<f32> = (-4000..4000).map(|i| i as f32 * 0.025).collect();
    x.extend([-0.0, 1e-30, -1e-30, 1e30, f32::MAX, f32::INFINITY, -1e-3, 1e-3, 3.0]);
    let want: Vec<f32> = x.iter().map(|&v| exact(v as f64) as f32).collect();
    for dev in devices() {
        // More than a register, less than one and a task per thread.
        for copies in [1, 40] {
            let all = x.repeat(copies);
            let t = Tensor::from_vec(all.clone(), &[all.len()], &dev);
            for t in [t.clone(), t.requires_grad()] {
                for ((x, y), want) in all.iter().zip(f(&t).to_vec()).zip(want.iter().cycle()) {
                    // Below, shaders may flush to 0.
                    let near = (y - want).abs() <= tolerance * want.abs() + 1e-30;
                    assert!(near || y == *want, "{x}: {y} instead of {want} on {}", dev.name());
                }
            }
        }
        let nan = f(&Tensor::from_vec(vec![f32::NAN; 20], &[20], &dev)).to_vec();
        assert!(nan.iter().all(|v| v.is_nan()), "{}", dev.name());
    }
}

#[test]
fn rope_in_one_pass_equals_the_composition() {
    let mut rng = Rng::new(13);
    for dev in devices() {
        for (dims, d, interleaved) in [
            (64, 64, false),
            (64, 64, true),
            (32, 50, false),
            (32, 50, true),
        ] {
            let mut rope = Rope::new(dims, 1e4);
            rope.interleaved = interleaved;
            let x = Tensor::randn(&[2, 3, 5, d], &mut rng, &dev);
            let (cos, sin) = rope.tables(&[0, 3, 4, 90, 1000], &dev);
            let head = rotary(&x.narrow(-1, 0, dims), &cos, &sin, interleaved);
            let want = if dims < d {
                Tensor::cat(&[&head, &x.narrow(-1, dims, d - dims)], -1)
            } else {
                head
            };
            let e = error(&rope.rotate(&x, &cos, &sin).to_vec(), &want.to_vec());
            assert!(
                e < 1e-6,
                "{dims} of {d}, {interleaved}, on {}: {e}",
                dev.name()
            );
        }
    }
}

/// Writing in place must never show in what was read before, nor in a clone of the cache.
#[test]
fn caches_do_not_share_what_they_write() {
    for dev in devices() {
        for dtype in [DType::F32, DType::F16] {
            let row = |v: f32| Tensor::full(v, &[1, 2, 1, 8], &dev);
            let first = |c: &KvCache| -> Vec<f32> {
                let (k, v) = c.get().unwrap();
                assert_eq!(
                    k.to_dtype(DType::F32).to_vec(),
                    v.to_dtype(DType::F32).to_vec()
                );
                k.to_dtype(DType::F32)
                    .narrow(1, 1, 1)
                    .narrow(3, 7, 1)
                    .to_vec()
            };
            let mut a = KvCache::with_dtype(dtype);
            a.append(&row(1.0), &row(1.0));
            a.append(&row(2.0), &row(2.0));
            let (before, _) = a.get().unwrap();
            let mut b = a.clone();
            a.append(&row(3.0), &row(3.0));
            b.append(&row(4.0), &row(4.0));
            assert_eq!(first(&a), [1.0, 2.0, 3.0], "{}", dev.name());
            assert_eq!(first(&b), [1.0, 2.0, 4.0], "{}", dev.name());
            // Going back and writing over what was there.
            let kept = a.get().unwrap().0;
            a.truncate(1);
            a.append(&row(5.0), &row(5.0));
            assert_eq!(first(&a), [1.0, 5.0]);
            assert_eq!(
                kept.to_dtype(DType::F32).narrow(3, 0, 1).to_vec(),
                [1.0, 2.0, 3.0, 1.0, 2.0, 3.0]
            );
            assert_eq!(before.shape(), [1, 2, 2, 8]);
            // Past the room it has, many times.
            for i in 2..200 {
                a.append(&row(i as f32), &row(i as f32));
            }
            let want: Vec<f32> = [1.0, 5.0]
                .into_iter()
                .chain((2..200).map(|i| i as f32))
                .collect();
            assert_eq!(first(&a), want, "{}", dev.name());
            a.clear();
            // Another shape is fine once empty.
            a.append(
                &Tensor::ones(&[3, 1, 2, 4], &dev),
                &Tensor::ones(&[3, 1, 2, 4], &dev),
            );
            assert_eq!(a.len(), 2);
        }
    }
}

/// The gated delta rule with loops: outputs and last state.
fn delta_reference(x: &[Vec<f32>; 6], [heads, time, dk, dv]: [usize; 4]) -> [Vec<f32>; 2] {
    let [q, k, v, decay, gain, state] = x;
    let mut s: Vec<f64> = state.iter().map(|&x| x as f64).collect();
    let mut y = Vec::new();
    for h in 0..heads {
        let s = &mut s[h * dk * dv..][..dk * dv];
        for t in h * time..(h + 1) * time {
            s.iter_mut().for_each(|s| *s *= decay[t] as f64);
            for j in 0..dv {
                let old: f64 = (0..dk).map(|e| k[t * dk + e] as f64 * s[e * dv + j]).sum();
                let change = (v[t * dv + j] as f64 - old) * gain[t] as f64;
                (0..dk).for_each(|e| s[e * dv + j] += k[t * dk + e] as f64 * change);
                y.push((0..dk).map(|e| q[t * dk + e] as f64 * s[e * dv + j]).sum::<f64>() as f32);
            }
        }
    }
    [y, s.into_iter().map(|x| x as f32).collect()]
}

fn delta_inputs(rng: &mut Rng, [heads, time, dk, dv]: [usize; 4]) -> [Tensor; 6] {
    let cpu = Device::cpu();
    // Keys of length one, as models make them: longer ones would make the memory grow.
    let mut unit = || {
        let x = Tensor::randn(&[heads, time, dk], rng, &cpu);
        let length = x.square().sum_axis(-1).sqrt();
        &x / &length
    };
    let (q, k) = (unit(), unit());
    let v = Tensor::randn(&[heads, time, dv], rng, &cpu);
    let decay = &(&Tensor::randn(&[heads, time], rng, &cpu).sigmoid() * 0.2) + 0.8;
    let gain = Tensor::randn(&[heads, time], rng, &cpu).sigmoid();
    [q, k, v, decay, gain, Tensor::randn(&[heads, dk, dv], rng, &cpu)]
}

#[test]
fn gated_delta_matches_plain_loops() {
    let mut rng = Rng::new(31);
    for dev in devices() {
        // Lengths that fill neither the lanes nor the unrolled loops, and those of Qwen3.5.
        for size in [[1, 1, 1, 1], [2, 1, 8, 4], [3, 5, 7, 3], [2, 9, 13, 33], [16, 40, 128, 128], [5, 1, 128, 128]] {
            let [heads, time, dk, dv] = size;
            let x = delta_inputs(&mut rng, size);
            let want = delta_reference(&x.each_ref().map(|t| t.to_vec()), size);
            let x = x.map(|t| t.to_device(&dev));
            let [q, k, v, decay, gain, state] = &x;
            let run = |from: usize, len: usize, state: &Tensor| {
                let [q, k, v, decay, gain] = [q, k, v, decay, gain].map(|t| t.narrow(1, from, len));
                Tensor::gated_delta([&q, &k, &v], [&decay, &gain], Some(state))
            };
            let check = |got: [Tensor; 2], what: &str| {
                assert_eq!((got[0].shape(), got[1].shape()), (&[heads, time, dv][..], &[heads, dk, dv][..]));
                for (got, want) in got.iter().zip(&want) {
                    let e = error(&got.to_vec(), want);
                    assert!(e < 3e-6, "{size:?} {what} on {}: {e}", dev.name());
                }
            };
            check(run(0, time, state), "whole");
            if time > 1 {
                let [y0, s] = run(0, time / 2, state);
                let [y1, s] = run(time / 2, time - time / 2, &s);
                check([Tensor::cat(&[&y0, &y1], 1), s], "in parts");
            }
            // Without gradients the operations of the composition are not used: here they are.
            let q = q.requires_grad();
            let [y, s] = Tensor::gated_delta([&q, k, v], [decay, gain], Some(state));
            assert!(y.is_tracked());
            check([y.detach(), s.detach()], "composed");
        }
        // Without a state it starts from zeros.
        let [q, k, v, decay, gain, state] = delta_inputs(&mut rng, [2, 3, 4, 5]).map(|t| t.to_device(&dev));
        let zeros = state.mul_f64(0.0);
        let [a, b] = [None, Some(&zeros)].map(|s| Tensor::gated_delta([&q, &k, &v], [&decay, &gain], s));
        assert!(a.iter().zip(&b).all(|(a, b)| a.to_vec() == b.to_vec()));
    }
}

/// A cache that goes to the host and comes back goes on as one that stayed, from the pool as well.
#[test]
fn a_cache_goes_to_the_host_and_back() {
    let cpu = Device::cpu();
    let o = AttentionOptions::causal();
    for (dtype, dev) in [DType::F32, DType::F16].into_iter().flat_map(|t| devices().into_iter().map(move |d| (t, d))) {
        let mut rng = Rng::new(3);
        let mut rows = |n: usize| Tensor::randn(&[1, 2, n, 16], &mut rng, &cpu).to_device(&dev);
        let mut stays = KvCache::with_dtype(dtype);
        stays.append(&rows(70), &rows(70));
        // Another one first, so that its rows do not start the pool.
        let mut pool = KvPool::new();
        pool.insert(&[stays.clone()]);
        let id = pool.insert(&[stays.clone()]);
        let bytes = 2 * 2 * 16 * dtype.bytes(1);
        assert_eq!((stays.bytes(), pool.bytes(id), KvCache::new().bytes()), (70 * bytes, 70 * bytes, 0));
        assert!(KvCache::new().to_device(&cpu).is_empty());
        stays.truncate(65);
        let hosted = [stays.to_device(&cpu), pool.get_on(id, 65, &cpu).remove(0)];
        let (q, k, v) = (rows(3), rows(3), rows(3));
        let bits = |c: &KvCache| {
            let (k, v) = c.get().unwrap();
            [k, v].map(|t| t.to_dtype(DType::F32).to_vec())
        };
        let mut back = hosted.each_ref().map(|c| c.to_device(&dev));
        let want = stays.attention_with(&q, &k, &v, &o).to_vec();
        for (hosted, back) in hosted.iter().zip(&mut back) {
            assert_eq!((hosted.len(), hosted.bytes()), (65, 65 * bytes));
            assert_eq!(hosted.get().unwrap().0.device(), &cpu);
            assert!(back.attention_with(&q, &k, &v, &o).to_vec() == want, "{dtype:?} on {}", dev.name());
            assert!(bits(back) == bits(&stays));
            // What is on the host is still what it was.
            assert_eq!(hosted.len(), 65);
            assert!(bits(hosted)[0] == stays.get().unwrap().0.narrow(2, 0, 65).to_dtype(DType::F32).to_vec());
        }
    }
}

/// A cache in `Q8_0` gives the attention over the rounded keys and values, alone and in a pool, and is cut and joined
/// without rounding again.
#[test]
fn a_cache_in_blocks_of_8_bits() {
    let cpu = Device::cpu();
    let causal = AttentionOptions::causal();
    let all = [causal, AttentionOptions { window: Some(20), ..causal }, AttentionOptions { softcap: Some(5.0), ..causal }];
    for (o, dev) in all.into_iter().flat_map(|o| devices().into_iter().map(move |d| (o, d))) {
        let mut rng = Rng::new(8);
        let mut rows = |heads: usize, n: usize| Tensor::randn(&[1, heads, n, 64], &mut rng, &cpu).to_device(&dev);
        // As the device rounds them.
        let rounded = |t: &Tensor| {
            let stored = KvCache::with_dtype(DType::Q8_0).append(t, t).0;
            Tensor::from_vec(stored.to_vec(), t.shape(), &dev)
        };
        let (mut blocks, mut open) = (KvCache::with_dtype(DType::Q8_0), KvCache::new());
        let bits = |c: &KvCache| c.get().map(|(k, v)| [k.to_vec(), v.to_vec()]).unwrap();
        for n in [90, 1, 2, 1, 40, 1] {
            let (q, k, v) = (rows(4, n), rows(2, n), rows(2, n));
            let got = blocks.attention_with(&q, &k, &v, &o);
            let want = open.attention_with(&q, &rounded(&k), &rounded(&v), &o);
            let e = error(&got.to_vec(), &want.to_vec());
            assert!(e < 3e-6, "{o:?} on {}, {n}: {e}", dev.name());
            assert!(bits(&blocks) == bits(&open));
        }
        assert_eq!((blocks.len(), blocks.bytes()), (135, 2 * 2 * 135 * 68));
        assert_eq!(blocks.get().unwrap().0.dtype(), DType::Q8_0);

        let cut = |c: &KvCache| KvCache::cat(&[&c.narrow(0, 30), &c.narrow(50, 80), &KvCache::new()]);
        let (mut a, mut b) = (cut(&blocks), cut(&open));
        assert!((a.len(), a.dtype) == (110, Some(DType::Q8_0)) && bits(&a) == bits(&b));
        assert!(bits(&a.to_device(&cpu)) == bits(&b));

        let mut pools = [&blocks, &open].map(|c| {
            let mut pool = KvPool::new();
            let ids = [pool.insert(std::slice::from_ref(c)), pool.insert(&[cut(c)])];
            (pool, ids)
        });
        for _ in 0..40 {
            let (q, k, v) = (rows(4, 2), rows(2, 2), rows(2, 2));
            let [got, want] = [0, 1].map(|i| {
                let (pool, ids) = &mut pools[i];
                let mut step = pool.step(ids);
                let (k, v) = if i == 0 { (k.clone(), v.clone()) } else { (rounded(&k), rounded(&v)) };
                pool.attention(0, &mut step, &q, &k, &v, &o).to_vec()
            });
            let e = error(&got, &want);
            assert!(e < 3e-6, "{o:?} in a pool on {}: {e}", dev.name());
        }
        let (k, v) = (rows(2, 1), rows(2, 1));
        a.append(&k, &v);
        b.append(&rounded(&k), &rounded(&v));
        assert!(bits(&a) == bits(&b));
    }
}

/// The device rounds to `Q8_0` as the CPU, with numbers that have no code, halves, and scales at both ends of `F16`.
#[test]
fn a_cache_in_blocks_has_the_bytes_of_quantizing() {
    let mut rng = Rng::new(9);
    let mut all = Tensor::randn(&[80 * 64], &mut rng, &Device::cpu()).to_vec();
    for (i, block) in all.as_chunks_mut::<32>().0.iter_mut().enumerate() {
        match i {
            0 => block.fill(0.0),
            1 => block.fill(-0.0),
            2 => block[3] = f32::NAN,
            3 => block[31] = f32::INFINITY,
            4 => (block[0], block[7]) = (f32::NEG_INFINITY, f32::NAN),
            5 => block.fill(f32::NAN),
            // Halves, which go away from 0.
            6..20 => (0..32).for_each(|e| block[e] = [127.0, (e as f32 - 16.0) * (i as f32 - 6.0) + 0.5][(e > 0) as usize] * 0.25),
            20..60 => block.iter_mut().for_each(|x| *x *= 2f32.powi(i as i32 - 38)),
            60 => block.iter_mut().for_each(|x| *x *= 1e8),
            _ => {}
        }
    }
    let x = Tensor::from_vec(all, &[1, 2, 40, 64], &Device::cpu());
    let want = x.to_dtype(DType::Q8_0).to_bytes();
    for dev in devices() {
        let mut cache = KvCache::with_dtype(DType::Q8_0);
        let (k, v) = cache.append(&x.to_device(&dev), &x.to_device(&dev));
        for got in [k, v].map(|t| t.to_bytes()) {
            for (i, (got, want)) in got.as_chunks::<34>().0.iter().zip(want.as_chunks::<34>().0).enumerate() {
                assert_eq!(got, want, "block {i} on {}", dev.name());
            }
        }
    }
}

/// Several positions of a sequence in a step of a pool are those of as many steps, also when they need more room.
#[test]
fn several_positions_in_a_step_are_those_of_several_steps() {
    let causal = AttentionOptions::causal();
    let capped = AttentionOptions { softcap: Some(5.0), ..causal };
    let shapes = [(4, 2, 16, causal), (3, 3, 30, causal), (6, 1, 64, AttentionOptions { window: Some(3), ..causal }), (2, 1, 32, capped)];
    for ((heads, kv, d, options), dtype) in shapes.into_iter().flat_map(|s| [(s, DType::F32), (s, DType::F16)]) {
        for dev in devices() {
            let mut rng = Rng::new(5);
            let mut rows = |heads: usize, n: usize| Tensor::randn(&[1, heads, n, d], &mut rng, &Device::cpu()).to_device(&dev);
            let start = [50, 62].map(|len| {
                let mut c = KvCache::with_dtype(dtype);
                c.append(&rows(kv, len), &rows(kv, len));
                c
            });
            let mut pools = [KvPool::new(), KvPool::new()];
            let ids = start.each_ref().map(|c| pools.each_mut().map(|p| p.insert(std::slice::from_ref(c)))[0]);
            for order in [&[0, 1, 1, 0, 1, 1][..], &[1], &[1; 90], &[0, 1]] {
                let n = order.len();
                let order: Vec<usize> = order.iter().map(|&i| ids[i]).collect();
                let (q, k, v) = (rows(heads, n), rows(kv, n), rows(kv, n));
                let mut step = pools[0].step(&order);
                let positions: Vec<usize> = step.positions().collect();
                let flat = |t: &Tensor| t.permute(&[0, 2, 1, 3]).reshape(&[n, t.shape()[1] * d]);
                let (fq, fk, fv) = (flat(&q), flat(&k), flat(&v));
                let p = Projected { q: &fq, k: &fk, v: &fv, heads, kv_heads: kv, biases: None, norms: None, rope: None, rotate_first: false };
                let got = pools[0].attention_of(0, &mut step, &p, &options);
                for (i, &id) in order.iter().enumerate() {
                    let one = |t: &Tensor| t.narrow(2, i, 1);
                    let mut step = pools[1].step(&[id]);
                    assert_eq!(step.positions().next(), Some(positions[i]));
                    let want = pools[1].attention(0, &mut step, &one(&q), &one(&k), &one(&v), &options);
                    let e = error(&got.narrow(0, i, 1).to_vec(), &want.to_vec());
                    assert!(e < 3e-6, "{heads} {kv} {d} {options:?} {dtype:?} on {}, {i} of {n}: {e}", dev.name());
                }
            }
        }
    }
}

/// Sequences that come, grow and leave in a pool get what each one gets from caches of its own.
#[test]
fn a_pool_gives_what_each_cache_gives() {
    let causal = AttentionOptions::causal();
    let window = |w| AttentionOptions { window: Some(w), ..causal };
    // Heads that share keys or not, and a size that no backend has in one pass.
    let shapes = [(4, 2, 16, causal), (3, 3, 30, causal), (6, 1, 64, window(20)), (4, 4, 8, window(1)), (2, 2, 5, causal)];
    let capped = AttentionOptions { softcap: Some(5.0), scale: Some(0.7), ..window(9) };
    let shapes = shapes.into_iter().chain([(2, 1, 32, capped)]);
    let cpu = Device::cpu();
    for ((heads, kv, d, options), dtype) in shapes.flat_map(|s| [(s, DType::F32), (s, DType::F16)]) {
        for dev in devices() {
            let mut rng = Rng::new(17);
            let mut rows = |heads: usize, n: usize| Tensor::randn(&[1, heads, n, d], &mut rng, &cpu).to_device(&dev);
            // Two layers for each sequence, with its number in the pool.
            let mut alone: Vec<(usize, [KvCache; 2])> = Vec::new();
            let mut pool = KvPool::new();
            let mut check = |pool: &mut KvPool, alone: &mut Vec<(usize, [KvCache; 2])>, pick: &[usize]| {
                let ids: Vec<usize> = pick.iter().map(|&i| alone[i].0).collect();
                let mut step = pool.step(&ids);
                let lengths: Vec<usize> = pick.iter().map(|&i| alone[i].1[0].len()).collect();
                assert_eq!(step.positions().collect::<Vec<_>>(), lengths);
                #[allow(clippy::needless_range_loop)]
                for layer in 0..2 {
                    let n = pick.len();
                    let (q, k, v) = (rows(heads, n), rows(kv, n), rows(kv, n));
                    let got = pool.attention(layer, &mut step, &q, &k, &v, &options);
                    assert_eq!(got.shape(), q.shape());
                    for (at, &i) in pick.iter().enumerate() {
                        let one = |t: &Tensor| t.narrow(2, at, 1);
                        let want = alone[i].1[layer].attention_with(&one(&q), &one(&k), &one(&v), &options);
                        let e = error(&one(&got).to_vec(), &want.to_vec());
                        assert!(e < 3e-6, "{heads} {kv} {d} {options:?} {dtype:?} on {}: {e}", dev.name());
                    }
                }
            };
            for round in 0..5 {
                let len = [60, 90, 1, 64, 40][round];
                let mut caches = [KvCache::with_dtype(dtype), KvCache::with_dtype(dtype)];
                for c in &mut caches {
                    let mut rng = Rng::new(round as u64);
                    let mut rows = || Tensor::randn(&[1, kv, len, d], &mut rng, &cpu).to_device(&dev);
                    c.append(&rows(), &rows());
                }
                let id = pool.insert(&caches);
                assert_eq!(pool.len(id), len);
                alone.push((id, caches));
                let all: Vec<usize> = (0..alone.len()).rev().collect();
                // More than what the room of a new one takes.
                (0..if round == 1 { 20 } else { 4 }).for_each(|_| check(&mut pool, &mut alone, &all));
                check(&mut pool, &mut alone, &all[..1]);
                if round == 2 {
                    // The place of one that leaves is for the next.
                    let (id, _) = alone.remove(0);
                    pool.remove(id);
                }
            }
            for (id, caches) in &alone {
                let start = pool.get(*id, 2).remove(1).get().unwrap().0;
                assert!(start.to_vec() == caches[1].get().unwrap().0.narrow(2, 0, 2).to_vec());
                for (got, want) in pool.get(*id, pool.len(*id)).iter().zip(caches) {
                    let (got, want) = (got.get().unwrap(), want.get().unwrap());
                    let bits = |t: &Tensor| t.to_dtype(DType::F32).to_vec();
                    assert_eq!(got.0.dtype(), dtype);
                    assert!(bits(&got.0) == bits(&want.0) && bits(&got.1) == bits(&want.1), "{}", dev.name());
                }
            }
            assert!(!pool.is_empty());
            pool.clear();
            assert!(pool.is_empty());
        }
    }
}

/// Masked attention against the composition in `F64`, which no kernel takes.
#[test]
fn masked_attention_matches_double_precision() {
    let cpu = Device::cpu();
    for dev in devices() {
        let rng = &mut Rng::new(21);
        for (batch, heads, kv, tq, tk, d) in [
            (1, 1, 1, 1, 1, 16),
            (2, 4, 4, 33, 33, 10),
            (2, 4, 2, 70, 70, 32),
            (1, 6, 2, 5, 90, 64),
            (3, 2, 1, 65, 130, 80),
            (1, 2, 2, 64, 200, 48),
        ] {
            let q = Tensor::randn(&[batch, heads, tq, d], rng, &cpu);
            let k = Tensor::randn(&[batch, kv, tk, d], rng, &cpu);
            let v = Tensor::randn(&[batch, kv, tk, d], rng, &cpu);
            for (shape, causal) in [
                (vec![tq, tk], false),
                (vec![tq, tk], true),
                (vec![batch, 1, 1, tk], false),
                (vec![batch, heads, tq, tk], true),
                (vec![heads, 1, tk], false),
            ] {
                // The first key is always seen, so that every query sees one.
                let n: usize = shape.iter().product();
                let given = Tensor::randn(&[n], rng, &cpu).to_vec();
                let sees: Vec<bool> = given.iter().enumerate().map(|(i, &x)| i % tk == 0 || x > 0.3).collect();
                let bias: Vec<f32> = given.iter().zip(&sees).map(|(&x, &s)| if s { x } else { f32::NEG_INFINITY }).collect();
                let on = Tensor::from_i32(sees.iter().map(|&s| s as i32).collect(), &shape, &cpu).to_dtype(DType::Bool);
                let bias = Tensor::from_vec(bias, &shape, &cpu);
                for mask in [on, bias] {
                    let run = |d: &Device, ty: DType| {
                        let [q, k, v] = [&q, &k, &v].map(|t| t.to_device(d).to_dtype(ty));
                        let m = mask.to_device(d);
                        let m = if m.dtype() == DType::Bool { m } else { m.to_dtype(ty) };
                        no_grad(|| attention(&q, &k, &v, Some(&m), causal, None)).to_device(&cpu).to_dtype(DType::F32).to_vec()
                    };
                    let (got, want) = (run(&dev, DType::F32), run(&cpu, DType::F64));
                    for (i, (a, b)) in got.iter().zip(&want).enumerate() {
                        let what = format!("{batch} {heads} {kv} {tq} {tk} {d}, mask {:?} {shape:?} causal {causal}", mask.dtype());
                        assert!((a - b).abs() < 3e-6, "{what} on {dev:?} at {i}: {a}, not {b}");
                    }
                }
            }
        }
        // A query that sees nothing gives NaN and leaves the others alone.
        let x = Tensor::randn(&[1, 1, 40, 16], rng, &dev);
        let sees: Vec<i32> = (0..1600).map(|i| (i / 40 != 7) as i32).collect();
        let mask = Tensor::from_i32(sees, &[40, 40], &dev).to_dtype(DType::Bool);
        let y = no_grad(|| attention(&x, &x, &x, Some(&mask), false, None)).to_vec();
        for (i, y) in y.iter().enumerate() {
            assert_eq!(y.is_nan(), i / 16 == 7, "value {i} is {y} on {dev:?}");
        }
    }
}

/// From the products to the result of attention, all at once and one operation after another: the same
/// bits, in the result and in the cache.
#[test]
fn a_step_in_one_launch_keeps_its_bits() {
    let causal = AttentionOptions::causal();
    let window = AttentionOptions { window: Some(9), ..causal };
    // Heads, key heads, head, rotated values and texts; the size 6 has no kernel.
    let shapes = [(14, 2, 64, 64, 1), (16, 8, 128, 128, 5), (3, 3, 12, 8, 2), (4, 1, 256, 256, 3), (2, 2, 6, 4, 3)];
    let cpu = Device::cpu();
    for dev in devices() {
        for (case, (heads, kv, d, dims, n)) in shapes.into_iter().enumerate() {
            for (dtype, kind) in [DType::F32, DType::F16].into_iter().flat_map(|t| (0..4).map(move |k| (t, k))) {
                let mut rng = Rng::new((8 * case + kind) as u64);
                let mut random = |shape: &[usize]| Tensor::randn(shape, &mut rng, &cpu).to_device(&dev);
                let biases = [heads, kv, kv].map(|h| random(&[h * d]));
                let norms = [(); 2].map(|_| random(&[d]));
                let mut rope = Rope::new(dims, 1e4);
                rope.interleaved = kind % 2 == 1;
                let options = if kind == 2 { window } else { causal };
                // The same caches three times: alone, and in a pool for each way.
                let lens: Vec<usize> = (0..n).map(|i| [3, 270, 1, 40, 64][i]).collect();
                let caches: Vec<KvCache> = lens
                    .iter()
                    .map(|&len| {
                        let mut c = KvCache::with_dtype(dtype);
                        c.append(&random(&[1, kv, len, d]), &random(&[1, kv, len, d]));
                        c
                    })
                    .collect();
                let mut pools = [KvPool::new(), KvPool::new()];
                let ids: Vec<usize> = caches.iter().map(|c| pools.each_mut().map(|p| p.insert(std::slice::from_ref(c)))[0]).collect();
                let mut alone = [caches[0].clone(), caches[0].clone()];
                for round in 0..3 {
                    let at: Vec<usize> = lens.iter().map(|l| l + round).collect();
                    let (cos, sin) = rope.tables(&at, &dev);
                    let [q, k, v] = [heads, kv, kv].map(|h| random(&[n, h * d]));
                    let p = Projected {
                        q: &q,
                        k: &k,
                        v: &v,
                        heads,
                        kv_heads: kv,
                        biases: (kind != 1).then_some(biases.each_ref()),
                        norms: (kind > 0).then_some((norms.each_ref(), 1e-6)),
                        rope: (kind != 2).then_some((&rope, &cos, &sin)),
                        rotate_first: kind == 3,
                    };
                    let what = format!("{heads} {kv} {d} {dtype:?} kind {kind} round {round} on {}", dev.name());
                    no_grad(|| {
                        let [one, other] = &mut pools;
                        let mut step = one.step(&ids);
                        let got = one.attention_of(0, &mut step, &p, &options).to_vec();
                        let [a, b, c] = p.split();
                        let mut step = other.step(&ids);
                        let want = other.attention(0, &mut step, &a, &b, &c, &options);
                        let want = want.permute(&[0, 2, 1, 3]).reshape(&[n, heads * d]).to_vec();
                        assert!(got == want, "pool, {what}: {}", error(&got, &want));
                        if n == 1 {
                            let [one, other] = &mut alone;
                            let got = one.attention_of(&p, &options).to_vec();
                            let want = other.attention_with(&a, &b, &c, &options).to_vec();
                            assert!(got == want, "alone, {what}: {}", error(&got, &want));
                        }
                    });
                }
                for (i, &id) in ids.iter().enumerate() {
                    let [a, b] = pools.each_ref().map(|p| p.get(id, lens[i] + 3).remove(0).get().unwrap());
                    let bits = |t: &Tensor| t.to_dtype(DType::F32).to_vec();
                    assert!(bits(&a.0) == bits(&b.0) && bits(&a.1) == bits(&b.1), "{dtype:?} on {}", dev.name());
                }
                if n == 1 {
                    let [a, b] = alone.each_ref().map(|c| c.get().unwrap());
                    let bits = |t: &Tensor| t.to_dtype(DType::F32).to_vec();
                    assert!(bits(&a.0) == bits(&b.0) && bits(&a.1) == bits(&b.1), "{dtype:?} on {}", dev.name());
                }
            }
        }
    }
}

/// Prompts with a cache in `F16`, read whole and in pieces: the cache gets the bits that the operations one by one
/// give, and the result has the digits of `F32` against `F64`.
#[test]
fn prompts_keep_their_digits() {
    let cpu = Device::cpu();
    let causal = AttentionOptions::causal();
    // Heads, key heads, head, rotated values, how many positions come each time, and the size of the queries.
    type Case = (usize, usize, usize, usize, &'static [usize], f32);
    let shapes: [Case; 6] = [
        (14, 2, 64, 64, &[130, 8, 300], 1.0),
        (4, 4, 128, 128, &[512, 1, 33], 1.0),
        (3, 1, 128, 96, &[9, 128, 129], 30.0),
        (2, 2, 64, 32, &[31, 40], 1e-30),
        (2, 1, 64, 64, &[17, 65], 1e6),
        (2, 1, 32, 32, &[17, 65], 1.0),
    ];
    for dev in devices() {
        for (case, (heads, kv, d, dims, pieces, size)) in shapes.into_iter().enumerate() {
            for kind in 0..4 {
                let mut rng = Rng::new((8 * case + kind) as u64);
                let mut random = |shape: &[usize]| Tensor::randn(shape, &mut rng, &cpu);
                let biases = [heads, kv, kv].map(|h| random(&[h * d]));
                let norms = [(); 2].map(|_| random(&[d]));
                let mut rope = Rope::new(dims, 1e4);
                rope.interleaved = kind % 2 == 1;
                let mut options = causal;
                if size > 1.0 {
                    options.scale = Some(1.0 / size);
                }
                // On the device at once; one by one, for the cache; and in F64.
                let mut caches = [(); 3].map(|_| KvCache::with_dtype(DType::F16));
                if kind == 1 {
                    caches[0].reserve(600);
                }
                let mut seen = 0;
                for &n in pieces {
                    let at: Vec<usize> = (seen..seen + n).collect();
                    let [q, k, v] = [heads, kv, kv].map(|h| random(&[n, h * d]));
                    let q = &q * if kind < 2 { size } else { 1.0 };
                    let run = |cache: &mut KvCache, dev: &Device, dtype: DType, whole: bool| {
                        let to = |t: &Tensor| t.to_dtype(dtype).to_device(dev);
                        let (cos, sin) = rope.tables(&at, &cpu);
                        let (q, k, v, cos, sin) = (to(&q), to(&k), to(&v), to(&cos), to(&sin));
                        let (biases, norms) = (biases.each_ref().map(to), norms.each_ref().map(to));
                        let p = Projected {
                            q: &q,
                            k: &k,
                            v: &v,
                            heads,
                            kv_heads: kv,
                            biases: (kind == 2).then_some(biases.each_ref()),
                            norms: (kind > 1).then_some((norms.each_ref(), 1e-6)),
                            rope: Some((&rope, &cos, &sin)),
                            rotate_first: kind == 3,
                        };
                        no_grad(|| {
                            if whole {
                                return cache.attention_of(&p, &options).to_dtype(DType::F32).to_vec();
                            }
                            let [a, b, c] = p.split();
                            let y = cache.attention_with(&a, &b, &c, &options);
                            y.permute(&[0, 2, 1, 3]).reshape(&[n, heads * d]).to_dtype(DType::F32).to_vec()
                        })
                    };
                    let [one, other, wide] = &mut caches;
                    let what = format!("{heads} {kv} {d} kind {kind}, {n} after {seen}, on {}", dev.name());
                    let got = run(one, &dev, DType::F32, true);
                    let apart = run(other, &dev, DType::F32, false);
                    let (a, b) = (one.get().unwrap(), other.get().unwrap());
                    let bits = |t: &Tensor| t.to_dtype(DType::F32).to_vec();
                    assert_eq!(one.len(), seen + n);
                    assert!(bits(&a.0) == bits(&b.0) && bits(&a.1) == bits(&b.1), "the cache, {what}");
                    let want = run(wide, &cpu, DType::F64, true);
                    let most = want.iter().fold(0.0f32, |m, v| m.max(v.abs()));
                    let off = |x: &[f32]| x.iter().zip(&want).fold(0.0f32, |m, (a, b)| if (a - b).is_nan() { f32::NAN } else { m.max((a - b).abs()) });
                    assert!(off(&got) <= 2.0 * off(&apart) + 4e-6 * most, "{what}: {:e}, and one by one {:e}, of {most}", off(&got), off(&apart));
                    seen += n;
                }
            }
        }
    }
}

/// A sum and its normalization, together and apart, also when somebody else reads the sum.
#[test]
#[cfg(feature = "std")]
fn a_sum_and_its_norm_keep_their_bits() {
    let cpu = Device::cpu();
    for dev in devices() {
        let mut rng = Rng::new(5);
        for (rows, n) in [(1, 896), (16, 1024), (3, 7), (2, 5000)] {
            let mut random = |shape: &[usize]| Tensor::randn(shape, &mut rng, &cpu).to_device(&dev);
            let (a, b, w) = (random(&[rows, n]), random(&[rows, n]), random(&[n]));
            let both = || {
                no_grad(|| {
                    let sum = &a + &b;
                    let y = sum.rms_norm(&w, 1e-5);
                    (sum.to_vec(), y.to_vec())
                })
            };
            let old = dev.set_fusion(forja::Fusion::Off);
            let want = both();
            dev.set_fusion(forja::Fusion::Wait);
            let got = both();
            dev.set_fusion(old);
            assert!(got == want, "{rows} x {n} on {}", dev.name());
        }
    }
}

/// Several products of the same activations give what each one gives.
#[test]
fn products_together_keep_their_bits() {
    let cpu = Device::cpu();
    for dev in devices() {
        let mut rng = Rng::new(21);
        for ty in [DType::Q8_0, DType::F16, DType::Q4K, DType::Q5_0, DType::F32] {
            let k = 256;
            for (m, rows) in [(1, vec![64, 8, 8]), (3, vec![200, 7]), (16, vec![50, 4, 130]), (20, vec![16, 16]), (2, vec![3, 40, 5, 6])] {
                let ws = rows.iter().map(|&n| Tensor::randn(&[n, k], &mut rng, &cpu).to_dtype(ty).to_device(&dev));
                let ws: Vec<Tensor> = ws.collect();
                let x = Tensor::randn(&[m, k], &mut rng, &cpu).to_device(&dev);
                no_grad(|| {
                    let got = x.matmul_t_each(&ws.iter().collect::<Vec<_>>());
                    assert_eq!(got.len(), rows.len());
                    for (y, w) in got.iter().zip(&ws) {
                        assert_eq!(y.shape(), [m, w.shape()[0]]);
                        assert!(y.to_vec() == x.matmul_t(w).to_vec(), "{ty:?} {m} {rows:?} on {}", dev.name());
                    }
                });
            }
        }
    }
}

/// Rows of a quantized table taken as they are stored and opened on another device are those that `select` gives.
#[test]
fn stored_rows_open_to_the_same_values() {
    let cpu = Device::cpu();
    let mut rng = Rng::new(24);
    let ids = [3, 0, 39, 3, 17];
    for dev in devices() {
        for ty in [DType::Q8_0, DType::Q4K, DType::Q6K, DType::F16, DType::F32] {
            let table = Tensor::randn(&[40, 512], &mut rng, &cpu).to_dtype(ty);
            let rows = table.select_stored(&ids);
            assert_eq!((rows.dtype(), rows.shape()), (ty, &[5, 512][..]));
            let got = rows.to_device(&dev).to_dtype(DType::F32).to_vec();
            assert!(got == table.select(&ids).to_dtype(DType::F32).to_vec(), "{ty:?} on {}", dev.name());
        }
    }
}

/// The gated half of a feed-forward layer in one call, against `F64`. With 65 rows or more GPUs with tensor cores do it in the
/// kernel of the products, unless some rows are left for another one; neither the rows of the weights nor the tiles are whole.
#[test]
fn a_gated_product_keeps_its_digits() {
    let cpu = Device::cpu();
    for dev in devices() {
        let mut rng = Rng::new(23);
        for (ty, k) in [(DType::Q8_0, 448), (DType::Q4K, 768), (DType::Q6K, 512), (DType::Q5_0, 384), (DType::F16, 256)] {
            for (m, n) in [(1, 90), (30, 700), (128, 1500), (200, 1), (230, 777), (300, 640)] {
                let mut weight = || Tensor::randn(&[n, k], &mut rng, &cpu).to_dtype(ty);
                let (gate, up) = (weight(), weight());
                // Values of the gate on both sides of 0, where it is neither 0 nor 1.
                let x = &Tensor::randn(&[m, k], &mut rng, &cpu) * 0.1;
                no_grad(|| {
                    let wide = |t: &Tensor| t.to_dtype(DType::F32).to_dtype(DType::F64);
                    let want = wide(&x).matmul_t(&wide(&gate)).swiglu(&wide(&x).matmul_t(&wide(&up)));
                    let [input, g, u] = [&x, &gate, &up].map(|t| t.to_device(&dev));
                    let got = input.matmul_t_swiglu(&g, &u);
                    assert_eq!(got.shape(), [m, n]);
                    // These products are too small for XDNA. Like the CPU (also behind a server),
                    // it rounds activations to 8 bits for quantized weights. Compare to the CPU.
                    if dev.name().starts_with("CPU") || (dev.name().contains("XDNA") && ty.is_quantized()) {
                        let apart = x.matmul_t(&gate).swiglu(&x.matmul_t(&up));
                        return assert!(got.to_vec() == apart.to_vec(), "{ty:?} {m} x {k} x {n}");
                    }
                    let e = error(&got.to_vec(), &want.to_dtype(DType::F32).to_vec());
                    assert!(e < 3e-6, "{ty:?} {m} x {k} x {n} on {}: {e}", dev.name());
                });
            }
        }
    }
}

/// The host gets the first columns of a large product while the last ones are computed: all of them
/// have to be those of this product, also when the buffer is used again and changes in between.
#[test]
fn a_large_product_arrives_whole() {
    let cpu = Device::cpu();
    for dev in devices() {
        let mut rng = Rng::new(22);
        let w = Tensor::randn(&[40_000, 64], &mut rng, &cpu).to_dtype(DType::Q8_0).to_device(&dev);
        let big = Tensor::randn(&[2048, 2048], &mut rng, &cpu).to_device(&dev);
        no_grad(|| {
            for round in 0..12 {
                let m = [4, 16, 5][round % 3];
                let x = Tensor::randn(&[m, 64], &mut rng, &cpu).to_device(&dev);
                // Something long before it, or the product ends before anybody can read too early.
                let busy = big.matmul(&big);
                let y = x.matmul_t(&w);
                let got = y.to_vec();
                drop(busy);
                // On its way through another operation it is read whole.
                let want = (&x.matmul_t(&w) + &Tensor::zeros(&[1], &dev)).to_vec();
                assert!(got == want, "round {round} on {}", dev.name());
                let twice = (&y * 2.0).to_vec();
                assert!(twice.iter().zip(&want).all(|(a, b)| *a == 2.0 * b));
                assert!(y.to_vec() == want, "read again on {}", dev.name());
            }
        });
    }
}
