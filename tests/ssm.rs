//! Mamba (`Tensor::selective_scan`, `nn::Mamba`, `nn::Mamba2`, `nn::MambaCache`) and RWKV (`Tensor::wkv`,
//! `Tensor::wkv7`, `nn::RwkvBlock`, `nn::Rwkv7Block`, `nn::RwkvCache`) against PyTorch in double precision on the CPU and single
//! precision on every device. Fixtures come from `scripts/gen_ssm_fixtures.py`.

use forja::nn::{Mamba, Mamba2, Mamba2Config, MambaCache, MambaConfig, Module, Rwkv7Block, Rwkv7Config, RwkvBlock, RwkvCache, RwkvConfig, scoped};
use forja::{DType, Device, Rng, Status, Tensor, Tolerance, io};
use std::collections::BTreeMap;

const FIXTURES: &[u8] = include_bytes!("data/ssm.safetensors");

fn devices() -> Vec<Device> {
    let ids: Vec<String> = match std::env::var("FORJA_TEST_DEVICES") {
        Ok(only) => only.split(',').map(String::from).collect(),
        Err(_) => Device::list()
            .into_iter()
            .filter(|d| d.status != Status::DetectedOnly)
            .map(|d| d.id)
            .collect(),
    };
    let others = ids
        .iter()
        .filter(|id| *id != "cpu")
        .map(|id| Device::open(id).unwrap());
    std::iter::once(Device::cpu()).chain(others).collect()
}

fn fixtures() -> BTreeMap<String, Tensor> {
    io::from_bytes(FIXTURES, &Device::cpu()).unwrap()
}

#[track_caller]
fn close(what: &str, got: &Tensor, want: &Tensor, tol: f64) {
    let scale = want
        .to_vec_f64()
        .into_iter()
        .filter(|v| v.is_finite())
        .fold(1.0f64, |m, v| m.max(v.abs()));
    let want = want.to_device(&Device::cpu()).to_dtype(got.dtype());
    if let Err(e) = got
        .to_device(&Device::cpu())
        .check_close(&want, Tolerance::absolute(tol * scale))
    {
        panic!("{what} in {:?} on {}: {e}", got.dtype(), got.device().name());
    }
}

fn cast(t: &Tensor, dtype: DType, dev: &Device) -> Tensor {
    t.to_dtype(dtype).to_device(dev)
}

#[test]
fn selective_scan_matches_pytorch() {
    let fx = fixtures();
    for dev in devices() {
        let dtypes: &[DType] = if dev == Device::cpu() {
            &[DType::F64, DType::F32]
        } else {
            &[DType::F32]
        };
        for &dtype in dtypes {
            let tol = if dtype == DType::F64 { 1e-11 } else { 2e-5 };

            // Full scan: 3D B/C, D, Z, initial state.
            let u = cast(&fx["scan_full.u"], dtype, &dev).requires_grad();
            let delta = cast(&fx["scan_full.delta"], dtype, &dev).requires_grad();
            let a = cast(&fx["scan_full.a"], dtype, &dev).requires_grad();
            let b = cast(&fx["scan_full.b"], dtype, &dev).requires_grad();
            let c = cast(&fx["scan_full.c"], dtype, &dev).requires_grad();
            let d = cast(&fx["scan_full.d"], dtype, &dev).requires_grad();
            let z = cast(&fx["scan_full.z"], dtype, &dev).requires_grad();
            let state = cast(&fx["scan_full.state"], dtype, &dev).requires_grad();
            let (y, last) =
                Tensor::selective_scan(&u, &delta, &a, &b, &c, Some(&d), Some(&z), Some(&state));
            close("scan_full.y", &y, &fx["scan_full.y"], tol);
            close("scan_full.last", &last, &fx["scan_full.y1"], tol);
            let w0 = cast(&fx["scan_full.dy"], dtype, &dev);
            let w1 = cast(&fx["scan_full.dy1"], dtype, &dev);
            let grads = (&(&y * &w0).sum() + &(&last * &w1).sum()).backward();
            for (name, t) in [
                ("u", &u),
                ("delta", &delta),
                ("a", &a),
                ("b", &b),
                ("c", &c),
                ("d", &d),
                ("z", &z),
                ("state", &state),
            ] {
                close(
                    &format!("scan_full.{name}.grad"),
                    grads.get(t).unwrap(),
                    &fx[&format!("scan_full.{name}.grad")],
                    tol,
                );
            }

            // 4D B/C without D, Z or initial state.
            let u2 = cast(&fx["scan_4d.u"], dtype, &dev).requires_grad();
            let delta2 = cast(&fx["scan_4d.delta"], dtype, &dev).requires_grad();
            let a2 = cast(&fx["scan_4d.a"], dtype, &dev).requires_grad();
            let b2 = cast(&fx["scan_4d.b"], dtype, &dev).requires_grad();
            let c2 = cast(&fx["scan_4d.c"], dtype, &dev).requires_grad();
            let (y2, last2) = Tensor::selective_scan(&u2, &delta2, &a2, &b2, &c2, None, None, None);
            close("scan_4d.y", &y2, &fx["scan_4d.y"], tol);
            close("scan_4d.last", &last2, &fx["scan_4d.y1"], tol);
            let w0 = cast(&fx["scan_4d.dy"], dtype, &dev);
            let w1 = cast(&fx["scan_4d.dy1"], dtype, &dev);
            let grads2 = (&(&y2 * &w0).sum() + &(&last2 * &w1).sum()).backward();
            for (name, t) in [
                ("u", &u2),
                ("delta", &delta2),
                ("a", &a2),
                ("b", &b2),
                ("c", &c2),
            ] {
                close(
                    &format!("scan_4d.{name}.grad"),
                    grads2.get(t).unwrap(),
                    &fx[&format!("scan_4d.{name}.grad")],
                    tol,
                );
            }
        }
    }
}

/// Without gradients a device can do it in one pass: the values are those of the composition, also in parts.
#[test]
fn selective_scan_in_one_pass() {
    let (cpu, mut rng) = (Device::cpu(), Rng::new(5));
    for dev in devices() {
        // Channels and states that fill neither the lanes nor the parts of the threads, and those of Mamba.
        for [batch, time, dim, n] in [[1, 1, 1, 1], [2, 7, 5, 3], [1, 33, 65, 16], [3, 20, 130, 17], [1, 300, 256, 16], [1, 1, 1536, 16]] {
            let mut normal = |shape: &[usize]| Tensor::randn(shape, &mut rng, &cpu).to_device(&dev);
            let [u, z] = [0, 1].map(|_| normal(&[batch, time, dim]));
            let [b, c] = [0, 1].map(|_| normal(&[batch, time, n]));
            let (delta, a) = (normal(&[batch, time, dim]).softplus(), normal(&[dim, n]).softplus().mul_f64(-1.0));
            let (d, state) = (normal(&[dim]), normal(&[batch, dim, n]));
            let run = |u: &Tensor, from: usize, len: usize, state: Option<&Tensor>| {
                let [u, delta, b, c, z] = [u, &delta, &b, &c, &z].map(|t| t.narrow(1, from, len));
                Tensor::selective_scan(&u, &delta, &a, &b, &c, Some(&d), Some(&z), state)
            };
            let what = format!("{:?}", [batch, time, dim, n]);
            for state in [None, Some(&state)] {
                // A tensor that asks for a gradient has it from the composition.
                let (want, want_last) = run(&u.requires_grad(), 0, time, state);
                assert!(want.is_tracked());
                let (y, last) = run(&u, 0, time, state);
                // Up to 300 steps of a sum that forgets, each with a few roundings of 2^-24.
                close(&format!("{what} y"), &y, &want.detach(), 5e-6);
                close(&format!("{what} last"), &last, &want_last.detach(), 5e-6);
                if time > 1 {
                    let (y0, middle) = run(&u, 0, time / 2, state);
                    let (y1, end) = run(&u, time / 2, time - time / 2, Some(&middle));
                    close(&format!("{what} y in parts"), &Tensor::cat(&[&y0, &y1], 1), &y, 5e-6);
                    close(&format!("{what} last in parts"), &end, &last, 5e-6);
                }
            }
        }
        // What is not finite stays in its channel, from its step on.
        let ones = |shape: &[usize]| Tensor::ones(shape, &dev);
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut u = vec![1.0; 5 * 70];
            u[2 * 70 + 66] = bad;
            let u = Tensor::from_vec(u, &[1, 5, 70], &dev);
            let (delta, a) = (ones(&[1, 5, 70]), Tensor::full(-1.0, &[70, 16], &dev));
            let run = |u: &Tensor| Tensor::selective_scan(u, &delta, &a, &ones(&[1, 5, 16]), &ones(&[1, 5, 16]), None, None, None);
            let [got, want] = [run(&u).0, run(&u.requires_grad()).0.detach()].map(|y| y.to_vec());
            for (i, (got, want)) in got.iter().zip(&want).enumerate() {
                assert_eq!(got.is_finite(), i % 70 != 66 || i / 70 < 2, "{bad} at {i}");
                assert!(got == want || got.is_nan() && want.is_nan() || (got - want).abs() < 1e-4, "{bad} at {i}: {got} and {want}");
            }
        }
    }
}

#[test]
fn mamba_block_and_cache_match_pytorch() {
    let fx = fixtures();
    for dev in devices() {
        let dtypes: &[DType] = if dev == Device::cpu() {
            &[DType::F64, DType::F32]
        } else {
            &[DType::F32]
        };
        for &dtype in dtypes {
            let tol = if dtype == DType::F64 { 1e-11 } else { 2e-5 };
            let mut rng = Rng::new(0);
            let mut cfg = MambaConfig::new(8);
            cfg.state = 4;
            cfg.conv = 3;
            cfg.expand = 2;
            cfg.dt_rank = 2;
            let mamba = Mamba::new(&cfg, &mut rng, &dev);
            for (pname, p) in mamba.params() {
                p.convert(dtype);
                p.set(&cast(&fx[&format!("mamba.{pname}")], dtype, &dev));
            }
            let x = cast(&fx["mamba.x"], dtype, &dev).requires_grad();
            let y = mamba.forward(&x);
            close("mamba.y", &y, &fx["mamba.y"], tol);

            let w = cast(&fx["mamba.dy"], dtype, &dev);
            let grads = (&y * &w).sum().backward();
            close("mamba.x.grad", grads.get(&x).unwrap(), &fx["mamba.x.grad"], tol);
            for (pname, p) in mamba.params() {
                close(
                    &format!("mamba.{pname}.grad"),
                    grads.get(&p.get()).unwrap(),
                    &fx[&format!("mamba.{pname}.grad")],
                    tol,
                );
            }

            // Streaming step-by-step (1 token at a time, and chunked 2 + 4) matches forward.
            let mut cache1 = MambaCache::new();
            let mut steps = Vec::new();
            for t in 0..6 {
                steps.push(mamba.step(&x.detach().narrow(1, t, 1), &mut cache1));
            }
            let streamed = Tensor::cat(&steps.iter().collect::<Vec<_>>(), 1);
            close("mamba.step_1", &streamed, &fx["mamba.y"], tol);

            let mut cache2 = MambaCache::new();
            let part1 = mamba.step(&x.detach().narrow(1, 0, 2), &mut cache2);
            let part2 = mamba.step(&x.detach().narrow(1, 2, 4), &mut cache2);
            let chunked = Tensor::cat(&[&part1, &part2], 1);
            close("mamba.step_chunked", &chunked, &fx["mamba.y"], tol);
        }
    }
}

#[test]
fn mamba2_and_cache_match_transformers() {
    let fx = fixtures();
    for dev in devices() {
        let dtypes: &[DType] = if dev == Device::cpu() { &[DType::F64, DType::F32] } else { &[DType::F32] };
        for (&dtype, (name, groups, bias)) in
            dtypes.iter().flat_map(|d| [(d, ("mamba2", 1, false)), (d, ("mamba2_groups", 2, true))])
        {
            let tol = if dtype == DType::F64 { 1e-11 } else { 5e-6 };
            let get = |what: &str| cast(&fx[&format!("{name}.{what}")], dtype, &dev);
            let config = Mamba2Config { state: 3, conv: 3, head_dim: 4, groups, bias, conv_bias: !bias, chunk: 4, ..Mamba2Config::new(8) };
            let mut mamba = Mamba2::new(&config, &mut Rng::new(0), &dev);
            let params = mamba.params();
            let prefix = format!("{name}.");
            assert_eq!(params.len(), fx.keys().filter(|k| k.starts_with(&prefix) && k.ends_with("grad")).count() - 1);
            for (key, p) in &params {
                p.convert(dtype);
                p.set(&get(key));
            }
            let x = get("x").requires_grad();
            let y = mamba.forward(&x);
            close(name, &y, &get("y"), tol);
            let grads = (&y * &get("dy")).sum().backward();
            close(&format!("{name}.x.grad"), grads.get(&x).unwrap(), &get("x.grad"), tol);
            for (key, p) in &params {
                let key = format!("{key}.grad");
                close(&format!("{name}.{key}"), grads.get(&p.get()).unwrap(), &get(&key), tol);
            }
            // The length of the chunks does not change the result, nor does the state between calls.
            mamba.chunk = 256;
            close("whole", &mamba.forward(&x), &get("y"), tol);
            for parts in [&[1; 10][..], &[2, 0, 7, 1]] {
                let mut cache = MambaCache::new();
                let mut at = 0;
                let steps = parts.iter().map(|&n| {
                    at += n;
                    mamba.step(&x.detach().narrow(1, at - n, n), &mut cache)
                });
                let ys: Vec<Tensor> = steps.collect();
                close("in parts", &Tensor::cat(&ys.iter().collect::<Vec<_>>(), 1), &get("y"), tol);
                assert_eq!(cache.ssm_state.unwrap().shape(), [2, 4, 4, 3]);
            }
        }
    }
}

#[test]
fn wkv_and_rwkv_block_match_pytorch() {
    let fx = fixtures();
    for dev in devices() {
        let dtypes: &[DType] = if dev == Device::cpu() {
            &[DType::F64, DType::F32]
        } else {
            &[DType::F32]
        };
        for &dtype in dtypes {
            let tol = if dtype == DType::F64 { 1e-11 } else { 2e-5 };

            // 1. WKV with data-dependent decay, bonus u, initial state, kd != vd.
            let r = cast(&fx["wkv_full.r"], dtype, &dev).requires_grad();
            let k = cast(&fx["wkv_full.k"], dtype, &dev).requires_grad();
            let v = cast(&fx["wkv_full.v"], dtype, &dev).requires_grad();
            let w = cast(&fx["wkv_full.w"], dtype, &dev).requires_grad();
            let u = cast(&fx["wkv_full.u"], dtype, &dev).requires_grad();
            let state = cast(&fx["wkv_full.state"], dtype, &dev).requires_grad();
            let (y, last) = Tensor::wkv(&r, &k, &v, &w, Some(&u), Some(&state));
            close("wkv_full.y", &y, &fx["wkv_full.y"], tol);
            close("wkv_full.last", &last, &fx["wkv_full.y1"], tol);
            let w0 = cast(&fx["wkv_full.dy"], dtype, &dev);
            let w1 = cast(&fx["wkv_full.dy1"], dtype, &dev);
            let grads = (&(&y * &w0).sum() + &(&last * &w1).sum()).backward();
            for (name, t) in [
                ("r", &r),
                ("k", &k),
                ("v", &v),
                ("w", &w),
                ("u", &u),
                ("state", &state),
            ] {
                close(
                    &format!("wkv_full.{name}.grad"),
                    grads.get(t).unwrap(),
                    &fx[&format!("wkv_full.{name}.grad")],
                    tol,
                );
            }

            // 2. WKV with static decay [H, K], no u, no state.
            let r2 = cast(&fx["wkv_static.r"], dtype, &dev).requires_grad();
            let k2 = cast(&fx["wkv_static.k"], dtype, &dev).requires_grad();
            let v2 = cast(&fx["wkv_static.v"], dtype, &dev).requires_grad();
            let w2 = cast(&fx["wkv_static.w"], dtype, &dev).requires_grad();
            let (y2, last2) = Tensor::wkv(&r2, &k2, &v2, &w2, None, None);
            close("wkv_static.y", &y2, &fx["wkv_static.y"], tol);
            close("wkv_static.last", &last2, &fx["wkv_static.y1"], tol);
            let w0 = cast(&fx["wkv_static.dy"], dtype, &dev);
            let w1 = cast(&fx["wkv_static.dy1"], dtype, &dev);
            let grads2 = (&(&y2 * &w0).sum() + &(&last2 * &w1).sum()).backward();
            for (name, t) in [("r", &r2), ("k", &k2), ("v", &v2), ("w", &w2)] {
                close(
                    &format!("wkv_static.{name}.grad"),
                    grads2.get(t).unwrap(),
                    &fx[&format!("wkv_static.{name}.grad")],
                    tol,
                );
            }

            // 3. Full RWKV block + streaming cache equivalence.
            let mut rng = Rng::new(0);
            let cfg = RwkvConfig::new(8, 2, 12);
            let block = RwkvBlock::new(&cfg, &mut rng, &dev);
            for (pname, p) in block.params() {
                p.convert(dtype);
                p.set(&cast(&fx[&format!("rwkv.{pname}")], dtype, &dev));
            }
            let x = cast(&fx["rwkv.x"], dtype, &dev).requires_grad();
            let y = block.forward(&x);
            close("rwkv.y", &y, &fx["rwkv.y"], tol);
            let rw = cast(&fx["rwkv.dy"], dtype, &dev);
            let rgrads = (&y * &rw).sum().backward();
            close("rwkv.x.grad", rgrads.get(&x).unwrap(), &fx["rwkv.x.grad"], tol);
            for (pname, p) in block.params() {
                close(
                    &format!("rwkv.{pname}.grad"),
                    rgrads.get(&p.get()).unwrap(),
                    &fx[&format!("rwkv.{pname}.grad")],
                    tol,
                );
            }

            let mut cache1 = RwkvCache::new();
            let mut steps = Vec::new();
            for t in 0..6 {
                steps.push(block.step(&x.detach().narrow(1, t, 1), &mut cache1));
            }
            let streamed = Tensor::cat(&steps.iter().collect::<Vec<_>>(), 1);
            close("rwkv.step_1", &streamed, &fx["rwkv.y"], tol);

            let mut cache2 = RwkvCache::new();
            let p1 = block.step(&x.detach().narrow(1, 0, 2), &mut cache2);
            let p2 = block.step(&x.detach().narrow(1, 2, 4), &mut cache2);
            close("rwkv.step_chunked", &Tensor::cat(&[&p1, &p2], 1), &fx["rwkv.y"], tol);
        }
    }
}

#[test]
fn ssm_edge_cases_and_second_derivatives() {
    let cpu = Device::cpu();
    let mut rng = Rng::new(11);

    // Empty sequences (L = 0) and single step (L = 1).
    let u0 = Tensor::zeros(&[2, 0, 4], &cpu);
    let d0 = Tensor::zeros(&[2, 0, 4], &cpu);
    let a = Tensor::full(-1.0, &[4, 3], &cpu);
    let b0 = Tensor::zeros(&[2, 0, 3], &cpu);
    let c0 = Tensor::zeros(&[2, 0, 3], &cpu);
    let h0 = Tensor::randn(&[2, 4, 3], &mut rng, &cpu);
    let (y0, last0) = Tensor::selective_scan(&u0, &d0, &a, &b0, &c0, None, None, Some(&h0));
    assert_eq!(y0.shape(), &[2, 0, 4]);
    assert_eq!(last0.to_vec(), h0.to_vec());

    let r0 = Tensor::zeros(&[2, 0, 2, 3], &cpu);
    let w0 = Tensor::full(0.5, &[2, 3], &cpu);
    let s0 = Tensor::randn(&[2, 2, 3, 3], &mut rng, &cpu);
    let (wy0, wlast0) = Tensor::wkv(&r0, &r0, &r0, &w0, None, Some(&s0));
    assert_eq!(wy0.shape(), &[2, 0, 2, 3]);
    assert_eq!(wlast0.to_vec(), s0.to_vec());

    // Empty Mamba & RWKV blocks and config JSON round-trips.
    let mcfg = MambaConfig::new(8);
    assert_eq!(MambaConfig::from_json(&mcfg.to_json()).unwrap(), mcfg);
    let mamba = Mamba::new(&mcfg, &mut rng, &cpu);
    assert_eq!(mamba.forward(&Tensor::zeros(&[2, 0, 8], &cpu)).shape(), &[2, 0, 8]);

    let rcfg = RwkvConfig::new(8, 2, 12);
    assert_eq!(RwkvConfig::from_json(&rcfg.to_json()).unwrap(), rcfg);
    let rwkv = RwkvBlock::new(&rcfg, &mut rng, &cpu);
    assert_eq!(rwkv.forward(&Tensor::zeros(&[2, 0, 8], &cpu)).shape(), &[2, 0, 8]);

    // NaN propagation in selective_scan and wkv.
    let u_nan = Tensor::from_vec(vec![1.0, f32::NAN, 2.0, 3.0], &[1, 2, 2], &cpu);
    let dt = Tensor::full(0.5, &[1, 2, 2], &cpu);
    let a2 = Tensor::full(-1.0, &[2, 2], &cpu);
    let bc = Tensor::ones(&[1, 2, 2], &cpu);
    let (yn, _) = Tensor::selective_scan(&u_nan, &dt, &a2, &bc, &bc, None, None, None);
    let yn_v = yn.to_vec();
    assert!(yn_v[0].is_finite() && yn_v[1].is_nan() && yn_v[3].is_nan());

    // Second derivatives of both selective_scan and wkv match central finite differences.
    let eps = 1e-6;
    let u64 = Tensor::from_f64(vec![0.3, -0.5, 0.7, -0.2, 0.4, 0.6], &[1, 3, 2], &cpu).requires_grad();
    let dt64 = Tensor::from_f64(vec![0.4, 0.6, 0.3, 0.5, 0.7, 0.2], &[1, 3, 2], &cpu);
    let a64 = Tensor::from_f64(vec![-0.8, -1.2, -0.5, -1.5], &[2, 2], &cpu);
    let b64 = Tensor::from_f64(vec![0.2, -0.3, 0.5, 0.1, -0.4, 0.6], &[1, 3, 2], &cpu);
    let c64 = Tensor::from_f64(vec![-0.1, 0.4, 0.3, -0.5, 0.2, 0.7], &[1, 3, 2], &cpu);
    let (sy, _) = Tensor::selective_scan(&u64, &dt64, &a64, &b64, &c64, None, None, None);
    let sg1 = sy.square().sum().backward_graph().unwrap();
    let sdu = sg1.get(&u64).unwrap().clone();
    let sg2 = sdu.square().sum().backward();
    let s_got = sg2.get(&u64).unwrap().to_vec_f64();
    let base = u64.to_vec_f64();
    for i in 0..base.len() {
        let eval = |delta: f64| {
            let mut v = base.clone();
            v[i] += delta;
            let t = Tensor::from_f64(v, &[1, 3, 2], &cpu).requires_grad();
            let (y, _) = Tensor::selective_scan(&t, &dt64, &a64, &b64, &c64, None, None, None);
            let g = y.square().sum().backward();
            g.get(&t).unwrap().square().sum().to_vec_f64()[0]
        };
        let fd = (eval(eps) - eval(-eps)) / (2.0 * eps);
        assert!(
            (s_got[i] - fd).abs() < 1e-5 * fd.abs().max(1.0),
            "selective_scan 2nd grad mismatch at {i}: got {}, fd {fd}",
            s_got[i]
        );
    }

    let r64 = Tensor::from_f64(vec![0.3, -0.4, 0.5, 0.2, -0.6, 0.7], &[1, 3, 1, 2], &cpu).requires_grad();
    let k64 = Tensor::from_f64(vec![0.5, 0.2, -0.3, 0.4, 0.1, -0.5], &[1, 3, 1, 2], &cpu);
    let v64 = Tensor::from_f64(vec![-0.2, 0.6, 0.4, -0.1, 0.3, 0.5], &[1, 3, 1, 2], &cpu);
    let w64 = Tensor::from_f64(vec![0.7, 0.8], &[1, 2], &cpu);
    let u_bonus = Tensor::from_f64(vec![0.3, -0.2], &[1, 2], &cpu);
    let (wy, _) = Tensor::wkv(&r64, &k64, &v64, &w64, Some(&u_bonus), None);
    let wg1 = wy.square().sum().backward_graph().unwrap();
    let wdr = wg1.get(&r64).unwrap().clone();
    let wg2 = wdr.square().sum().backward();
    let w_got = wg2.get(&r64).unwrap().to_vec_f64();
    let rbase = r64.to_vec_f64();
    for i in 0..rbase.len() {
        let eval = |delta: f64| {
            let mut v = rbase.clone();
            v[i] += delta;
            let t = Tensor::from_f64(v, &[1, 3, 1, 2], &cpu).requires_grad();
            let (y, _) = Tensor::wkv(&t, &k64, &v64, &w64, Some(&u_bonus), None);
            let g = y.square().sum().backward();
            g.get(&t).unwrap().square().sum().to_vec_f64()[0]
        };
        let fd = (eval(eps) - eval(-eps)) / (2.0 * eps);
        assert!(
            (w_got[i] - fd).abs() < 1e-5 * fd.abs().max(1.0),
            "wkv 2nd grad mismatch at {i}: got {}, fd {fd}",
            w_got[i]
        );
    }
}

/// Two blocks, because those after the first mix its values with theirs.
#[test]
fn rwkv7_blocks_match_the_graph_of_llama_cpp() {
    let fx = fixtures();
    for dev in devices() {
        let dtypes: &[DType] = if dev == Device::cpu() { &[DType::F64, DType::F32] } else { &[DType::F32] };
        for &dtype in dtypes {
            let tol = if dtype == DType::F64 { 1e-11 } else { 1e-5 };
            let get = |what: &str| cast(&fx[&format!("rwkv7.{what}")], dtype, &dev);
            let config = Rwkv7Config { decay_rank: 2, rate_rank: 3, value_rank: 2, gate_rank: 4, ..Rwkv7Config::new(8, 2, 12) };
            let blocks: Vec<_> = (0..2).map(|i| Rwkv7Block::new(&config, i == 0, &mut Rng::new(0), &dev)).collect();
            let params: Vec<_> = blocks.iter().enumerate().flat_map(|(i, b)| scoped(i, b)).collect();
            assert_eq!(params.len(), fx.keys().filter(|k| k.starts_with("rwkv7.") && k.ends_with("grad")).count() - 1);
            for (key, p) in &params {
                p.convert(dtype);
                let value = get(key);
                assert_eq!(p.get().shape(), value.shape(), "{key}");
                p.set(&value);
            }
            let run = |x: &Tensor, caches: Option<&mut [RwkvCache; 2]>| {
                let (mut x, mut first) = (x.clone(), None);
                let mut caches = caches.map(|c| c.iter_mut());
                for block in &blocks {
                    x = block.forward_with(&x, &mut first, caches.as_mut().and_then(|c| c.next()));
                }
                x
            };
            let x = get("x").requires_grad();
            let y = run(&x, None);
            close("rwkv7.y", &y, &get("y"), tol);
            let grads = (&y * &get("dy")).sum().backward();
            close("rwkv7.x.grad", grads.get(&x).unwrap(), &get("x.grad"), tol);
            for (key, p) in &params {
                let key = format!("{key}.grad");
                close(&key, grads.get(&p.get()).unwrap(), &get(&key), tol);
            }
            for parts in [&[1; 6][..], &[2, 0, 4]] {
                let mut caches = [RwkvCache::new(), RwkvCache::new()];
                let mut at = 0;
                let steps = parts.iter().map(|&n| {
                    at += n;
                    run(&x.detach().narrow(1, at - n, n), Some(&mut caches))
                });
                let ys: Vec<Tensor> = steps.collect();
                close("rwkv7 in parts", &Tensor::cat(&ys.iter().collect::<Vec<_>>(), 1), &get("y"), tol);
            }
            // A key of zeros has no direction: nothing is divided by zero, in the values or in the gradients.
            let zeros = Tensor::zeros(&[1, 2, 8], &dev).to_dtype(dtype);
            blocks[0].att.key.weight.set(&Tensor::zeros(&[8, 8], &dev).to_dtype(dtype));
            let y = blocks[0].forward(&zeros);
            let grads = y.sum().backward();
            let grad = grads.get(&blocks[0].att.key.weight.get()).unwrap().to_vec_f64();
            assert!(y.to_vec_f64().iter().chain(&grad).all(|v| v.is_finite()));
        }
    }
}

/// The ranks are those of the file of 0.1B published (size 768), and a block that is not the first says what it lacks.
#[test]
#[should_panic(expected = "the values of the first layer")]
fn rwkv7_published_ranks_and_first_layer() {
    let cpu = Device::cpu();
    let block = Rwkv7Block::new(&Rwkv7Config::new(768, 12, 8), false, &mut Rng::new(0), &cpu);
    let att = &block.att;
    let shapes = [&att.w1, &att.a1, att.v1.as_ref().unwrap(), &att.g1].map(|p| p.get().shape()[1]);
    assert_eq!(shapes, [64, 64, 32, 128]);
    block.forward(&Tensor::zeros(&[1, 2, 768], &cpu));
}

/// Every layer of the block with an adapter: one position at a time gives what the whole sequence does.
#[test]
fn mamba_cache_sees_the_adapters() {
    let dev = Device::cpu();
    let mut rng = Rng::new(3);
    let mut mamba = Mamba::new(&MambaConfig::new(8), &mut rng, &dev);
    let count = forja::nn::apply_lora(&mut mamba, &forja::nn::LoraConfig::new(2, 4.0), &mut rng);
    assert_eq!(count, 5);
    for (_, p) in forja::nn::lora_params(mamba.params()) {
        p.set(&(Tensor::randn(p.get().shape(), &mut rng, &dev) * 0.3));
    }
    let x = Tensor::randn(&[1, 6, 8], &mut rng, &dev);
    let mut cache = MambaCache::default();
    let steps: Vec<Tensor> = (0..6).map(|i| mamba.step(&x.narrow(1, i, 1), &mut cache)).collect();
    close("steps", &Tensor::cat(&steps.iter().collect::<Vec<_>>(), 1), &mamba.forward(&x), 1e-5);
}
