//! The operations of phase 2 and their gradients against PyTorch, on the CPU and on every GPU.
//! Fixtures come from scripts/gen_ops_fixtures.py.
#![cfg_attr(target_arch = "wasm32", allow(unused_imports))]

use forja::nn::{self, BatchNorm, Lstm, Module};
use forja::{ConvOptions, DType, Device, PoolOptions, Rng, Status, Tensor, io};
use std::collections::BTreeMap;
#[cfg(target_arch = "wasm32")]
use wasm_bindgen_test::wasm_bindgen_test as test;

#[path = "cases/ops.rs"]
mod cases;
use cases::CASES;

const FIXTURES: &[u8] = include_bytes!("data/torch_ops.safetensors");

/// A browser has no environment, so there the variable is read when the test is compiled.
fn test_devices() -> Option<String> {
    let fixed = option_env!("FORJA_TEST_DEVICES").filter(|_| cfg!(target_arch = "wasm32"));
    std::env::var("FORJA_TEST_DEVICES").ok().or(fixed.map(String::from))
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

#[test]
fn packed_mask_tail_and_triangle() {
    for dev in devices() {
        let row = vec![f32::NAN, -0., f32::INFINITY, f32::NEG_INFINITY, 3.];
        let x = Tensor::from_vec(row, &[1, 5], &dev).requires_grad();
        let y = Tensor::zeros(&[1, 5], &dev).requires_grad();
        let m = x.gt(&y);
        assert_eq!(m.to_vec_i32(), [0, 0, 1, 0, 1]);
        let z = Tensor::where_(&m, &x, &y);
        assert_eq!(z.to_vec(), [0., 0., f32::INFINITY, 0., 3.]);
        let g = z.sum().backward();
        assert_eq!(g.get(&x).unwrap().to_vec(), [0., 0., 1., 0., 1.]);
        assert_eq!(g.get(&y).unwrap().to_vec(), [1., 1., 0., 1., 0.]);
        let filled = x.masked_fill(&m, -4.).to_vec();
        assert!(filled[0].is_nan());
        assert_eq!(filled[1].to_bits(), (-0f32).to_bits());
        assert_eq!(filled[2..], [-4., f32::NEG_INFINITY, -4.]);
        let upper = [0., 0., f32::INFINITY, f32::NEG_INFINITY, 3.];
        assert_eq!(x.triu(2).to_vec(), upper);
        let g = x.tril(1).sum().backward();
        assert_eq!(g.get(&x).unwrap().to_vec(), [1., 1., 0., 0., 0.]);
        assert_eq!(x.triu(i64::MAX).to_vec(), [0.; 5]);

        let values = (0..203).map(|i| (i % 7) as f32 - 3.).collect();
        let wide = Tensor::from_vec(values, &[7, 29], &dev);
        let mask = wide.gt(0.0);
        let window = mask.narrow(1, 3, 5).narrow(0, 6, 1);
        assert_eq!(window.to_vec_i32(), [0, 0, 1, 1, 1]);
        let want: Vec<i32> = (0..203).filter(|i| i % 7 > 3).collect();
        let found = mask.nonzero();
        let rows: Vec<i32> = want.iter().map(|i| i / 29).collect();
        let cols: Vec<i32> = want.iter().map(|i| i % 29).collect();
        assert_eq!(found[0].to_vec_i32(), rows);
        assert_eq!(found[1].to_vec_i32(), cols);
        assert_eq!(wide.mask_select(&mask).len(), want.len());
        assert_eq!(wide.gt(9.0).nonzero()[0].shape(), [0]);
        let rolled = x.roll(&[-2], &[1]);
        let bits: Vec<u32> = rolled.to_vec().iter().map(|v| v.to_bits()).collect();
        let want = [f32::INFINITY, f32::NEG_INFINITY, 3., f32::NAN, -0.];
        assert_eq!(bits, want.map(f32::to_bits));
        let w = Tensor::from_vec(vec![1., 2., 3., 4., 5.], &[1, 5], &dev);
        let g = (&rolled * &w).sum().backward();
        assert_eq!(g.get(&x).unwrap().to_vec(), [4., 5., 1., 2., 3.]);
    }
}

fn wrap_index(j: i32, n: usize) -> usize {
    (if j < 0 { j + n as i32 } else { j }) as usize
}

#[test]
fn gather_and_scatter_along_columns() {
    // [3, 5, 2] read and written through indices [3, 4, 2], some negative, with repeats and ties.
    let (n, m, inner) = (5usize, 4usize, 2usize);
    let mut xs: Vec<f32> = (0..30).map(|i| ((i * 7) % 11) as f32 - 5.0).collect();
    xs[7] = f32::NAN;
    xs[12] = -0.0;
    let idx: Vec<i32> = (0..24).map(|i| (i * 3 % 9) as i32 - 4).collect();
    let src: Vec<f32> = (0..24).map(|i| ((i * 5) % 7) as f32 - 2.0).collect();
    let at = |o: usize, k: usize, c: usize| (o * m + k) * inner + c;
    let to = |o: usize, j: usize, c: usize| (o * n + j) * inner + c;
    let mut take = vec![0.0; 24];
    // In order from the own value, as PyTorch on the CPU.
    let (mut added, mut largest) = (xs.clone(), xs.clone());
    for o in 0..3 {
        for k in 0..m {
            for c in 0..inner {
                let j = wrap_index(idx[at(o, k, c)], n);
                take[at(o, k, c)] = xs[to(o, j, c)];
                added[to(o, j, c)] += src[at(o, k, c)];
                let (b, v) = (&mut largest[to(o, j, c)], src[at(o, k, c)]);
                if v > *b || v.is_nan() {
                    *b = v;
                }
            }
        }
    }
    let same = |got: Vec<f32>, want: &[f32], what: &str, dev: &Device| {
        for (i, (g, w)) in got.iter().zip(want).enumerate() {
            assert!(g.to_bits() == w.to_bits() || (g.is_nan() && w.is_nan()), "{what}[{i}] on {dev:?}: {g} != {w}");
        }
    };
    for dev in devices() {
        let x = Tensor::from_vec(xs.clone(), &[3, n, inner], &dev).requires_grad();
        let i = Tensor::from_i32(idx.clone(), &[3, m, inner], &dev);
        let s = Tensor::from_vec(src.clone(), &[3, m, inner], &dev).requires_grad();
        same(x.take_along_axis(1, &i).to_vec(), &take, "take", &dev);
        same(x.scatter_along_axis(1, &i, &s, true).to_vec(), &added, "sum", &dev);
        let y = x.scatter_reduce(1, &i, &s, forja::ScatterReduce::Max, true);
        same(y.to_vec(), &largest, "max", &dev);

        // Gradients: what each element of `x` was read for, and the share of ties.
        let w = Tensor::from_vec((0..24).map(|v| v as f32).collect(), &[3, m, inner], &dev);
        let g = (&x.take_along_axis(1, &i) * &w).sum().backward();
        let mut want = vec![0.0; 30];
        for o in 0..3 {
            for k in 0..m {
                for c in 0..inner {
                    want[to(o, wrap_index(idx[at(o, k, c)], n), c)] += (at(o, k, c)) as f32;
                }
            }
        }
        same(g.get(&x).unwrap().to_vec(), &want, "take gradient", &dev);
        let g = x.scatter_along_axis(1, &i, &s, true).sum().backward();
        same(g.get(&s).unwrap().to_vec(), &[1.0; 24], "sum gradient", &dev);
        let g = y.sum().backward();
        let ys = y.to_vec();
        let mut ties = vec![0.0f32; 30];
        let kept: Vec<f32> = xs.iter().zip(&ys).map(|(a, b)| f32::from(u8::from(a == b))).collect();
        for o in 0..3 {
            for k in 0..m {
                for c in 0..inner {
                    let p = to(o, wrap_index(idx[at(o, k, c)], n), c);
                    ties[p] += f32::from(u8::from(src[at(o, k, c)] == ys[p]));
                }
            }
        }
        let own: Vec<f32> = (0..30).map(|p| kept[p] / (kept[p] + ties[p])).collect();
        let got = g.get(&x).unwrap().to_vec();
        for p in 0..30 {
            assert!(got[p] == own[p] || (got[p].is_nan() && own[p].is_nan()), "max gradient[{p}] on {dev:?}: {} != {}", got[p], own[p]);
        }
    }
}

#[test]
fn repeat_tiles_and_sums_copies() {
    for dev in devices() {
        let row = [f32::NAN, -0.0, f32::INFINITY, f32::NEG_INFINITY, 3.0];
        let x = Tensor::from_vec(row.to_vec(), &[1, 5], &dev).requires_grad();
        let y = x.repeat(&[3, 2]);
        assert_eq!(y.shape(), [3, 10]);
        for (i, v) in y.to_vec().iter().enumerate() {
            assert_eq!(v.to_bits(), row[i % 5].to_bits());
        }
        let w = Tensor::from_vec((0..30).map(|i| i as f32).collect(), &[3, 10], &dev);
        let g = (&y * &w).sum().backward();
        assert_eq!(g.get(&x).unwrap().to_vec(), [75., 81., 87., 93., 99.]);
        let empty = x.repeat(&[0, 3]);
        assert_eq!(empty.shape(), [0, 15]);
        let g = empty.backward_with(&Tensor::zeros(empty.shape(), &dev));
        assert_eq!(g.get(&x).unwrap().to_vec(), [0.; 5]);
    }
}

#[track_caller]
fn close(what: &str, got: &Tensor, want: &Tensor, tol: f32) {
    assert_eq!(got.shape(), want.shape(), "{what} on {:?}", got.device());
    let (g, w) = (got.to_dtype(DType::F32).to_vec(), want.to_vec());
    let scale = w.iter().fold(1.0f32, |m, v| m.max(v.abs()));
    for (i, (g, w)) in g.iter().zip(&w).enumerate() {
        assert!(
            (g - w).abs() <= tol * scale,
            "{what}[{i}] on {:?}: got {g}, want {w}",
            got.device()
        );
    }
}

#[test]
fn ops_and_gradients() {
    for dev in devices() {
        let fx = io::from_bytes(FIXTURES, &dev).unwrap();
        for (name, f) in CASES {
            let xs: Vec<Tensor> = (0..)
                .map_while(|i| fx.get(&format!("{name}.x{i}")))
                .map(Tensor::requires_grad)
                .collect();
            assert!(!xs.is_empty(), "no fixture for {name}");
            let y = f(&xs);
            close(name, &y, &fx[&format!("{name}.y")], 1e-5);
            let grads = (&y * &fx[&format!("{name}.w")]).sum().backward();
            for (i, x) in xs.iter().enumerate() {
                let want = &fx[&format!("{name}.g{i}")];
                // Rounding and sign have no gradient; PyTorch's is zeros.
                let zeros = Tensor::zeros(x.shape(), x.device());
                close(&format!("{name} grad {i}"), grads.get(x).unwrap_or(&zeros), want, 2e-5);
            }
        }
    }
}

#[test]
fn every_fixture_is_tested() {
    let fx = io::from_bytes(FIXTURES, &Device::cpu()).unwrap();
    for name in fx.keys().filter_map(|k| k.strip_suffix(".x0")) {
        assert!(CASES.iter().any(|c| c.0 == name), "fixture {name} is unused");
    }
}

#[test]
fn tiny_log_probabilities_keep_their_digits() {
    // 1 + e^-18 rounds to 1 in f32, and PyTorch's float32 kernel returns 0; forja keeps the
    // -1.7e-8 that float64 gives.
    for dev in devices() {
        let fx = io::from_bytes(FIXTURES, &dev).unwrap();
        let got = fx["log_softmax_tiny.x0"].log_softmax(-1).to_vec();
        let want = fx["log_softmax_tiny.exact"].to_vec();
        for (g, w) in got.iter().zip(&want) {
            assert!((g - w).abs() <= 1e-6 * w.abs().max(1e-30), "log_softmax on {dev:?}: {g} vs {w}");
        }
        let lse = fx["log_softmax_tiny.x0"].logsumexp_axis(-1).to_vec();
        let x = fx["log_softmax_tiny.x0"].to_vec();
        assert!((lse[0] - x[0] + want[0]).abs() < 1e-12, "logsumexp on {dev:?}: {}", lse[0]);
    }
}

#[test]
fn indices_and_windows() {
    for dev in devices() {
        let fx: BTreeMap<String, Tensor> = io::from_bytes(FIXTURES, &dev).unwrap();
        let as_f32 = |t: Tensor| t.to_vec_i32().iter().map(|&v| v as f32).collect::<Vec<_>>();
        let z = &fx["argmax.x"];
        assert_eq!(as_f32(z.argmax_axis(1)), fx["argmax.i"].to_vec(), "argmax on {dev:?}");
        assert_eq!(as_f32(z.argmin_axis(0)), fx["argmin.i"].to_vec(), "argmin on {dev:?}");
        let x = Tensor::from_vec((0..252).map(|i| (i as f32).sin()).collect(), &[2, 3, 7, 6], &dev);
        let (_, i) = x.max_pool_with_indices(&PoolOptions::new(&[3]).stride(&[2]).padding(&[1]));
        assert_eq!(as_f32(i), fx["max_pool_indices.i"].to_vec(), "max pool indices on {dev:?}");
        let (_, column) = x.max_pool_global_indices(&PoolOptions::new(&[3]).stride(&[2]).padding(&[1]), true);
        assert_eq!(as_f32(column), fx["max_pool_indices.column"].to_vec(), "column indices on {dev:?}");
        close("hann", &Tensor::hann_window(10, true, &dev), &fx["windows.hann"], 1e-6);
        close("hann symmetric", &Tensor::hann_window(10, false, &dev), &fx["windows.hann_symmetric"], 1e-6);
        close("hamming", &Tensor::hamming_window(10, true, &dev), &fx["windows.hamming"], 1e-6);
        close("blackman", &Tensor::blackman_window(10, true, &dev), &fx["windows.blackman"], 1e-6);
        for (name, axis) in [("unique", None), ("unique_dim", Some(1))] {
            let u = fx[&format!("{name}.x")].unique(true, axis);
            close(name, &u.values, &fx[&format!("{name}.values")], 0.0);
            assert_eq!(as_f32(u.inverse), fx[&format!("{name}.inverse")].to_vec(), "{name} inverse on {dev:?}");
            assert_eq!(as_f32(u.counts), fx[&format!("{name}.counts")].to_vec(), "{name} counts on {dev:?}");
        }
    }
}

#[cfg(not(target_arch = "wasm32"))] // Browsers have no threads.
#[test]
fn fused_paths_match_composition_at_size() {
    // Large enough for the fused CPU kernels to split work among threads; the reference is the
    // composition from unfold, products and sums, which no backend fuses.
    for dev in devices() {
        for threads in [1, 3] {
            let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
            pool.install(|| {
                let mut rng = Rng::new(7);
                let (n, c, len, k) = (2, 48, 1500, 9);
                let x = Tensor::randn(&[n, c, len], &mut rng, &dev).requires_grad();
                let w = Tensor::randn(&[c, 1, k], &mut rng, &dev).requires_grad();
                let o = ConvOptions::default().stride(&[2]).padding(&[4]).dilation(&[2]).groups(c);
                let fused = x.conv(&w, &o);
                let cols = x.unfold(&[k], &[2], &[(4, 4)], &[2]).reshape(&[n, c, k, fused.shape()[2]]);
                let composed = (&cols * &w.reshape(&[c, k, 1])).sum_axis(2).reshape(fused.shape());
                close("depthwise at size", &fused, &composed, 1e-5);
                let wt = Tensor::randn(fused.shape(), &mut rng, &dev);
                let (gf, gc) = ((&fused * &wt).sum().backward(), (&composed * &wt).sum().backward());
                close("depthwise input gradient at size", gf.get(&x).unwrap(), gc.get(&x).unwrap(), 1e-5);
                close("depthwise kernel gradient at size", gf.get(&w).unwrap(), gc.get(&w).unwrap(), 1e-5);

                let x = &Tensor::randn(&[64, 4000], &mut rng, &dev) * 3.0 + 2.0;
                let centered = &x - &x.mean_axes(&[1]);
                let composed = &centered / &(centered.square().mean_axes(&[1]) + 1e-5).sqrt();
                close("normalize at size", &x.normalize(&[-1], 1e-5), &composed, 1e-5);
            });
        }
    }
}

#[test]
fn unique_keeps_first_appearances() {
    let x = Tensor::from_vec(vec![2.0, 1.0, 2.0, 3.0, 1.0], &[5], &Device::cpu());
    let u = x.unique(false, None);
    assert_eq!(u.values.to_vec(), [2.0, 1.0, 3.0]);
    assert_eq!(u.indices.to_vec_i32(), [0, 1, 3]);
    assert_eq!(u.inverse.to_vec_i32(), [0, 1, 0, 2, 1]);
    assert_eq!(u.counts.to_vec_i32(), [2, 2, 1]);
}

#[test]
fn layers_match_pytorch_modules() {
    for dev in devices() {
        let fx: BTreeMap<String, Tensor> = io::from_bytes(FIXTURES, &dev).unwrap();
        let bn = BatchNorm::new(3, &dev);
        bn.forward(&fx["batch_norm_module.x"]);
        close("running mean", &bn.running_mean.get(), &fx["batch_norm_module.mean"], 1e-6);
        close("running var", &bn.running_var.get(), &fx["batch_norm_module.var"], 1e-6);

        let lstm = Lstm::new(3, 4, 2, true, &mut Rng::new(1), &dev);
        for (n, p) in lstm.params() {
            p.set(&fx[&format!("lstm_module.{n}")]);
        }
        // With gradients the cell is composed; without them it may take the backend's fused one.
        for grads in [true, false] {
            let run = || lstm.run(&fx["lstm_module.x"]);
            let (y, h, c) = if grads { run() } else { forja::no_grad(run) };
            close("lstm output", &y, &fx["lstm_module.y"], 1e-5);
            close("lstm h", &h, &fx["lstm_module.h"], 1e-5);
            close("lstm c", &c, &fx["lstm_module.c"], 1e-5);
        }
        let x: Vec<Tensor> = (0..5).map(|i| fx[&format!("lstm_peephole.x{i}")].clone()).collect();
        let z = Tensor::zeros(&[2, 3], &dev);
        let y = forja::no_grad(|| nn::lstm_peephole(&x[0], (&z, &z), &x[1], &x[2], Some(&x[3]), &x[4], false).0);
        close("lstm with peepholes, no gradient", &y, &fx["lstm_peephole.y"], 1e-5);
    }
}
