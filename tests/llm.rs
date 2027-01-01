//! Pieces for language models on the CPU and on every GPU: GGUF files, rotary embeddings and the
//! key/value cache. Fixtures come from scripts/gen_llm_fixtures.py: the GGUF file is written by
//! gguf-py and its values, like the rotary embeddings, are computed by ggml.

use forja::io::gguf::{self, Gguf, Value};
use forja::nn::{AttentionOptions, KvCache, KvPool, Rope, Yarn, attention, attention_with, visibility_mask};
use forja::{DType, Device, Rng, Status, Tensor, io, no_grad};
use std::collections::BTreeMap;

const DATA: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data");

fn devices() -> Vec<Device> {
    // FORJA_TEST_DEVICES=cuda:0,xdna limits a run to some devices, which must then exist.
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

fn fixtures() -> BTreeMap<String, Tensor> {
    io::load(format!("{DATA}/llm.safetensors"), &Device::cpu()).unwrap()
}

/// Largest difference relative to the largest value of `want`.
fn error(got: &[f32], want: &[f32]) -> f32 {
    assert_eq!(got.len(), want.len());
    let scale = want.iter().fold(1e-6f32, |m, v| m.max(v.abs()));
    let diff = got.iter().zip(want).map(|(g, w)| (g - w).abs() / scale);
    diff.fold(0.0, |m, d| if d <= m { m } else { d })
}

#[test]
fn gguf_metadata_of_every_type() {
    let g = Gguf::open(format!("{DATA}/types.gguf")).unwrap();
    assert_eq!(g.version, 3);
    let m = |k: &str| g.get(k).unwrap_or_else(|| panic!("missing {k}"));
    assert_eq!(m("general.architecture").as_str(), Some("test"));
    assert_eq!(m("v.u8"), &Value::U8(200));
    assert_eq!(m("v.i8"), &Value::I8(-100));
    assert_eq!(m("v.u16"), &Value::U16(60000));
    assert_eq!(m("v.i16"), &Value::I16(-30000));
    assert_eq!(m("v.u32"), &Value::U32(4_000_000_000));
    assert_eq!(m("v.i32"), &Value::I32(-2_000_000_000));
    assert_eq!(m("v.u64"), &Value::U64(1 << 60));
    assert_eq!(m("v.i64"), &Value::I64(-(1 << 60)));
    assert_eq!(m("v.f32"), &Value::F32(0.1));
    assert_eq!(m("v.f64"), &Value::F64(0.1));
    assert_eq!(m("v.bool"), &Value::Bool(true));
    assert_eq!(m("v.string").as_str(), Some("forja ⚒"));
    let strings: Vec<&str> = m("v.strings")
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap())
        .collect();
    assert_eq!(strings, ["a", "", "ñandú"]);
    let ints: Vec<i64> = m("v.ints")
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_i64().unwrap())
        .collect();
    assert_eq!(ints, [1, -2, 3]);
    assert_eq!(m("v.u32").as_u64(), Some(4_000_000_000));
    assert_eq!(m("v.i8").as_u64(), None);
    assert_eq!(m("v.f32").as_f64(), Some(0.1f32 as f64));
}

#[test]
fn gguf_tensors_load_as_ggml_reads_them() {
    let g = Gguf::open(format!("{DATA}/types.gguf")).unwrap();
    let fx = fixtures();
    let want_types = [
        ("q8_0", DType::Q8_0),
        ("q4_0", DType::Q4_0),
        ("q4_1", DType::Q4_1),
        ("q5_0", DType::Q5_0),
        ("q5_1", DType::Q5_1),
        ("q2_k", DType::Q2K),
        ("q3_k", DType::Q3K),
        ("q4_k", DType::Q4K),
        ("q5_k", DType::Q5K),
        ("q6_k", DType::Q6K),
        ("iq4_nl", DType::IQ4_NL),
        ("iq4_xs", DType::IQ4_XS),
        ("tq1_0", DType::TQ1_0),
        ("tq2_0", DType::TQ2_0),
        ("iq1_s", DType::IQ1_S),
        ("iq1_m", DType::IQ1_M),
        ("iq2_xxs", DType::IQ2_XXS),
        ("iq2_xs", DType::IQ2_XS),
        ("iq2_s", DType::IQ2_S),
        ("iq3_xxs", DType::IQ3_XXS),
        ("iq3_s", DType::IQ3_S),
        ("mxfp4", DType::MXFP4),
        ("f16", DType::F16),
        ("bf16", DType::BF16),
        ("f32", DType::F32),
        ("f64", DType::F64),
        ("i8", DType::I8),
        ("i16", DType::I16),
        ("i32", DType::I32),
        ("i64", DType::I64),
    ];
    for dev in devices() {
        for (name, dtype) in want_types {
            let t = g.tensor(name, &dev).unwrap();
            let want = &fx[&format!("{name}.values")];
            assert_eq!(t.dtype(), dtype, "{name}");
            assert_eq!(t.shape(), want.shape(), "{name}");
            if matches!(dtype, DType::I8 | DType::I16 | DType::I32 | DType::I64) {
                assert_eq!(
                    t.to_vec_i32(),
                    want.to_vec_i32(),
                    "{name} on {}",
                    dev.name()
                );
            } else {
                // Unpacking is exact: the same values as ggml's, bit for bit.
                let got = t.to_dtype(DType::F32).to_vec();
                assert_eq!(error(&got, &want.to_vec()), 0.0, "{name} on {}", dev.name());
            }
        }
    }
    let e = g.tensor("q8_k", &Device::cpu()).unwrap_err().to_string();
    assert!(e.contains("Q8_K") && e.contains("not supported"), "{e}");
    assert!(g.tensor("missing", &Device::cpu()).is_err());
}

#[test]
fn gguf_written_files_read_back() {
    let cpu = Device::cpu();
    let g = Gguf::open(format!("{DATA}/types.gguf")).unwrap();
    let tensors: BTreeMap<String, Tensor> = g
        .tensors
        .keys()
        .filter(|n| *n != "q8_k")
        .map(|n| (n.clone(), g.tensor(n, &cpu).unwrap()))
        .collect();
    let mut metadata = g.metadata.clone();
    // A larger alignment moves every tensor.
    metadata.insert("general.alignment".into(), Value::U32(64));
    let path = std::env::temp_dir().join(format!("forja-{}.gguf", std::process::id()));
    gguf::save(&path, &metadata, &tensors).unwrap();
    let back = Gguf::open(&path).unwrap();
    assert_eq!(back.metadata, metadata);
    for (name, t) in &tensors {
        assert_eq!(back.tensors[name].offset % 64, 0);
        let b = back.tensor(name, &cpu).unwrap();
        assert_eq!((b.dtype(), b.shape()), (t.dtype(), t.shape()), "{name}");
        assert_eq!(b.to_bytes(), t.to_bytes(), "{name}");
    }
    std::fs::remove_file(&path).unwrap();
    let mut bad = BTreeMap::new();
    bad.insert(
        "u8".to_string(),
        Tensor::from_bytes(&[1, 2], &[2], DType::U8, &cpu),
    );
    assert!(gguf::save(std::env::temp_dir().join("forja-bad.gguf"), &metadata, &bad).is_err());
}

/// `llama-quantize` writes four axes for every tensor since b13548 at the latest.
#[test]
fn gguf_axes_added_by_llama_cpp_are_dropped() {
    let read = |shapes: &[&[usize]]| -> Vec<Vec<usize>> {
        let one = |(i, s): (usize, &&[usize])| (i.to_string(), Tensor::zeros(s, &Device::cpu()));
        let tensors: BTreeMap<String, Tensor> = shapes.iter().enumerate().map(one).collect();
        let name = format!("forja-axes-{}-{}.gguf", std::process::id(), shapes.len());
        let path = std::env::temp_dir().join(name);
        gguf::save(&path, &BTreeMap::new(), &tensors).unwrap();
        let g = Gguf::open(&path).unwrap();
        let read = tensors.keys().map(|n| g.tensor(n, &Device::cpu()).unwrap());
        let shapes = read.map(|t| t.shape().to_vec()).collect();
        std::fs::remove_file(path).unwrap();
        shapes
    };
    let padded: &[&[usize]] = &[&[1, 1, 1, 8], &[1, 1, 1, 6], &[1, 3, 2, 4], &[2, 1, 1, 4]];
    assert_eq!(
        read(padded),
        [vec![8], vec![6], vec![3, 2, 4], vec![2, 1, 1, 4]]
    );
    // Kernels, and files with other ranks, are as they were written.
    let kernels: &[&[usize]] = &[&[1, 1, 3, 3], &[1, 2, 3, 3]];
    assert_eq!(read(kernels), kernels);
    let mixed: &[&[usize]] = &[&[1, 1, 1, 8], &[1, 1, 2, 4], &[5]];
    assert_eq!(read(mixed), mixed);
}

#[test]
fn rope_matches_ggml() {
    let fx = fixtures();
    let positions: Vec<usize> = fx["rope.positions"]
        .to_vec_i32()
        .iter()
        .map(|&p| p as usize)
        .collect();
    let factors = fx["rope.factors"].to_vec();
    let cases = [
        ("neox", 64, false, 1e6, 1.0, None, None),
        ("normal", 64, true, 1e4, 1.0, None, None),
        ("neox_partial", 32, false, 1e4, 0.25, None, None),
        (
            "normal_factors",
            64,
            true,
            5e5,
            1.0,
            Some(factors.clone()),
            None,
        ),
        (
            "yarn",
            64,
            false,
            1e6,
            0.25,
            None,
            Some(Yarn::new(32768, 4.0)),
        ),
        // Every setting away from its default.
        (
            "yarn_normal",
            64,
            true,
            1e6,
            1.0 / 16.0,
            Some(factors),
            Some(Yarn {
                trained: 16384,
                beta_fast: 24.0,
                beta_slow: 2.0,
                extrapolation: 0.75,
                magnitude: 1.25,
                truncate: true,
            }),
        ),
    ];
    for dev in devices() {
        // ggml's layout is [tokens, heads, head]; the rope runs over [..., time, head].
        let x = fx["rope.x"].to_device(&dev).permute(&[1, 0, 2]);
        for (name, dims, interleaved, base, scale, factors, yarn) in cases.clone() {
            let rope = Rope {
                dims,
                base,
                scale,
                factors,
                yarn,
                interleaved,
            };
            let got = rope.apply_at(&x, &positions).permute(&[1, 0, 2]).to_vec();
            let e = error(&got, &fx[&format!("rope.{name}")].to_vec());
            assert!(e < 1e-6, "{name} on {}: {e}", dev.name());
        }
        // Consecutive positions from a start, as a cache fills.
        let rope = Rope::new(64, 1e6);
        let x3 = x.narrow(1, 0, 3);
        let a = rope.apply(&x3, 5).to_vec();
        let b = rope.apply_at(&x3, &[5, 6, 7]).to_vec();
        assert_eq!(a, b);
    }
}

#[test]
fn cached_attention_equals_full_attention() {
    let mut rng = Rng::new(3);
    for dev in devices() {
        no_grad(|| {
            // 4 query heads share 2 key/value heads.
            let (t, d) = (9, 16);
            let q = Tensor::randn(&[1, 4, t, d], &mut rng, &dev);
            let k = Tensor::randn(&[1, 2, t, d], &mut rng, &dev);
            let v = Tensor::randn(&[1, 2, t, d], &mut rng, &dev);
            let full = attention(&q, &k, &v, None, true, None).to_vec();
            // Grouped queries give what every query head with its own copy of the keys gives,
            // also when queries are fewer than keys.
            let rep = |x: &Tensor| {
                x.reshape(&[1, 2, 1, t, d])
                    .expand(&[1, 2, 2, t, d])
                    .reshape(&[1, 4, t, d])
            };
            let (kr, vr) = (rep(&k), rep(&v));
            assert!(error(&attention(&q, &kr, &vr, None, true, None).to_vec(), &full) < 1e-6);
            let tail = q.narrow(2, 5, 4);
            let grouped = attention(&tail, &k, &v, None, true, None).to_vec();
            assert!(
                error(
                    &grouped,
                    &attention(&tail, &kr, &vr, None, true, None).to_vec()
                ) < 1e-6
            );
            assert!(
                error(
                    &grouped,
                    &attention(&q, &k, &v, None, true, None)
                        .narrow(2, 5, 4)
                        .to_vec()
                ) < 1e-6
            );
            for dtype in [None, Some(DType::F16)] {
                let mut cache = dtype.map_or_else(KvCache::new, KvCache::with_dtype);
                let mut parts = Vec::new();
                let mut start = 0;
                for len in [4, 1, 1, 3] {
                    let (ks, vs) = cache.append(&k.narrow(2, start, len), &v.narrow(2, start, len));
                    assert_eq!(
                        (cache.len(), ks.shape()[2], vs.shape()[2]),
                        (start + len, start + len, start + len)
                    );
                    parts.push(attention(
                        &q.narrow(2, start, len),
                        &ks,
                        &vs,
                        None,
                        true,
                        None,
                    ));
                    start += len;
                }
                let refs: Vec<&Tensor> = parts.iter().collect();
                let got = Tensor::cat(&refs, 2).to_vec();
                let tol = if dtype.is_some() { 2e-3 } else { 1e-5 };
                let e = error(&got, &full);
                assert!(e < tol, "{dtype:?} cache on {}: {e}", dev.name());
                if let Some(d) = dtype {
                    assert_eq!(cache.get().unwrap().0.dtype(), d);
                }
                // Going back two positions and running them again gives the same rows.
                cache.truncate(7);
                assert_eq!(cache.len(), 7);
                let (ks, vs) = cache.append(&k.narrow(2, 7, 2), &v.narrow(2, 7, 2));
                let again = attention(&q.narrow(2, 7, 2), &ks, &vs, None, true, None).to_vec();
                let last = Tensor::cat(&refs, 2).narrow(2, 7, 2).to_vec();
                assert!(error(&again, &last) < 1e-6);
                cache.clear();
                assert!(cache.is_empty() && cache.get().is_none());
            }
        });
    }
}

/// `inv_freq` of transformers 5.27 with `rope_type: dynamic` (`ROPE_INIT_FUNCTIONS["dynamic"]`)
/// for heads of 16, base 10000, 2048 positions, factor 2 and a sequence of 8192.
#[test]
fn dynamic_ntk_matches_transformers() {
    let want = [
        1.0,
        0.239_481_37,
        0.057_351_32,
        0.013_734_572,
        0.003_289_173_8,
        0.000_787_695_9,
        0.000_188_638_47,
        0.000_045_175_395,
    ];
    let rope = || Rope::new(16, 1e4);
    // The angles of position 1.
    let angles = |r: &Rope| {
        let (cos, sin) = r.tables(&[1], &Device::cpu());
        let pairs = sin.to_vec().into_iter().zip(cos.to_vec());
        pairs.map(|(s, c)| s.atan2(c)).collect::<Vec<f32>>()
    };
    for (g, w) in angles(&rope().with_dynamic_ntk(2.0, 2048, 8192))
        .iter()
        .zip(want)
    {
        assert!((g - w).abs() < 1e-5 * w, "{g} {w}");
    }
    let short = rope().with_dynamic_ntk(2.0, 2048, 2048);
    assert_eq!(angles(&short), angles(&rope()));
}

/// `_compute_yarn_parameters` of transformers 5.27 with the settings of gpt-oss, every third pair from the sixth on.
#[test]
fn yarn_without_whole_pairs_matches_transformers() {
    let want = [0.107024, 0.0317057, 0.00679496, 0.0010526, 3.83088e-05, 1.25326e-05, 4.09998e-06];
    let yarn = Yarn { truncate: false, ..Yarn::new(4096, 32.0) };
    assert!((yarn.magnitude - 1.3465736).abs() < 1e-6);
    let rope = Rope { yarn: Some(yarn), scale: 1.0 / 32.0, ..Rope::new(64, 150000.0) };
    let (cos, sin) = rope.tables(&[1], &Device::cpu());
    let got = sin.to_vec().into_iter().zip(cos.to_vec()).map(|(s, c)| s.atan2(c)).skip(6).step_by(3);
    for (g, w) in got.zip(want) {
        assert!((g - w).abs() < 1e-5 * w, "{g} {w}");
    }
}

/// A window and a cap over a cache filled in parts give what they give over the whole sequence.
#[test]
fn windowed_cache_equals_full_attention() {
    let mut rng = Rng::new(5);
    for dev in devices() {
        no_grad(|| {
            let (t, d) = (24, 16);
            let q = Tensor::randn(&[1, 4, t, d], &mut rng, &dev);
            let k = Tensor::randn(&[1, 2, t, d], &mut rng, &dev);
            let v = Tensor::randn(&[1, 2, t, d], &mut rng, &dev);
            for (window, softcap) in [(Some(5), None), (Some(5), Some(2.0)), (None, Some(2.0))] {
                let o = AttentionOptions {
                    window,
                    softcap,
                    scale: Some(0.3),
                    ..AttentionOptions::causal()
                };
                let full = attention_with(&q, &k, &v, None, &o);
                let plain = attention(&q, &k, &v, None, true, Some(0.3));
                assert!(error(&plain.to_vec(), &full.to_vec()) > 1e-2);
                for dtype in [None, Some(DType::F16)] {
                    let step = |cache: &mut KvCache, start: usize, n: usize| {
                        let cut = |x: &Tensor| x.narrow(2, start, n);
                        cache.attention_with(&cut(&q), &cut(&k), &cut(&v), &o)
                    };
                    let mut cache = dtype.map_or_else(KvCache::new, KvCache::with_dtype);
                    let mut parts = Vec::new();
                    for n in [3, 1, 1, 1, 1, 7, 1, 9] {
                        let start = cache.len();
                        parts.push(step(&mut cache, start, n));
                    }
                    let got = Tensor::cat(&parts.iter().collect::<Vec<_>>(), 2);
                    let tol = if dtype.is_some() { 3e-3 } else { 1e-5 };
                    let e = error(&got.to_vec(), &full.to_vec());
                    let id = dev.name();
                    assert!(e < tol, "{window:?} {softcap:?} {dtype:?} on {id}: {e}");
                    // Back to before the window: the cache still has those rows.
                    cache.truncate(8);
                    let again = step(&mut cache, 8, 2);
                    let e = error(&again.to_vec(), &full.narrow(2, 8, 2).to_vec());
                    assert!(e < tol, "after truncate on {id}: {e}");
                }
            }
        });
    }
}

/// Sinks are one more key that every query sees and that has no value: what a cache and a pool give with them is what the
/// plain attention gives with that key, whose score comes from the mask.
#[test]
fn sinks_are_one_more_key() {
    let mut rng = Rng::new(7);
    for dev in devices() {
        no_grad(|| {
            let (t, d) = (12, 16);
            let q = Tensor::randn(&[1, 4, t, d], &mut rng, &dev);
            let k = Tensor::randn(&[1, 2, t, d], &mut rng, &dev);
            let v = Tensor::randn(&[1, 2, t, d], &mut rng, &dev);
            let sinks = Tensor::from_vec(vec![0.5, -1.0, 2.0, 0.0], &[4], &dev);
            for window in [None, Some(5)] {
                let o = AttentionOptions { window, ..AttentionOptions::causal() };
                let empty = Tensor::zeros(&[1, 2, 1, d], &dev);
                // 0 where it is seen, and minus infinity.
                let seen = visibility_mask(t, t, &o, &dev).to_dtype(DType::F32).ln().reshape(&[1, 1, t, t]).expand(&[1, 4, t, t]);
                let mask = Tensor::cat(&[&sinks.reshape(&[1, 4, 1, 1]).expand(&[1, 4, t, 1]), &seen], -1);
                let more = |x: &Tensor| Tensor::cat(&[&empty, x], 2);
                let want = attention_with(&q, &more(&k), &more(&v), Some(&mask), &AttentionOptions::default());
                assert!(error(&attention_with(&q, &k, &v, None, &o).to_vec(), &want.to_vec()) > 1e-2);
                let cut = |start, n| [&q, &k, &v].map(|x| x.narrow(2, start, n));
                let (mut cache, mut parts) = (KvCache::with_dtype(DType::F32), Vec::new());
                for n in [4, 1, 3] {
                    let [q, k, v] = cut(cache.len(), n);
                    parts.push(cache.attention_with_sinks(&q, &k, &v, &sinks, &o));
                }
                let mut pool = KvPool::new();
                let id = pool.insert(&[cache]);
                for start in 8..t {
                    let [q, k, v] = cut(start, 1);
                    let mut step = pool.step(&[id]);
                    parts.push(pool.attention_with_sinks(0, &mut step, [&q, &k, &v], &sinks, &o));
                }
                let got = Tensor::cat(&parts.iter().collect::<Vec<_>>(), 2);
                let e = error(&got.to_vec(), &want.to_vec());
                assert!(e < 1e-5, "{window:?} on {}: {e}", dev.name());
            }
        });
    }
}

/// Other queries over what a cache or a pool already has give what they would with its keys and values beside them, and
/// leave it as it was.
#[test]
fn a_layer_reads_the_cache_of_another() {
    let mut rng = Rng::new(8);
    for dev in devices() {
        no_grad(|| {
            let (t, d) = (12, 16);
            let [q, other] = [(); 2].map(|()| Tensor::randn(&[1, 4, t, d], &mut rng, &dev));
            let [k, v] = [(); 2].map(|()| Tensor::randn(&[1, 2, t, d], &mut rng, &dev));
            for (window, softcap) in [(None, None), (Some(5), None), (Some(5), Some(2.0))] {
                let o = AttentionOptions { window, softcap, ..AttentionOptions::causal() };
                let cut = |x: &Tensor, start, n| x.narrow(2, start, n);
                // What a sequence of `len` positions gives for its last `n`.
                let want = |len: usize, n: usize| {
                    attention_with(&cut(&other, len - n, n), &cut(&k, 0, len), &cut(&v, 0, len), None, &o).to_vec()
                };
                let check = |got: Tensor, want: Vec<f32>, what: &str| {
                    let e = error(&got.to_vec(), &want);
                    assert!(e < 1e-5, "{what}, {window:?} {softcap:?} on {}: {e}", dev.name());
                };
                let mut caches = [(); 2].map(|()| KvCache::with_dtype(DType::F32));
                for (cache, parts) in caches.iter_mut().zip([&[4, 1, 3][..], &[6]]) {
                    for &n in parts {
                        let at = cache.len();
                        cache.attention_with(&cut(&q, at, n), &cut(&k, at, n), &cut(&v, at, n), &o);
                        check(cache.attention_over(&cut(&other, at, n), &o), want(at + n, n), "a cache");
                        check(cache.attention_over(&cut(&other, at + n - 1, 1), &o), want(at + n, 1), "the last one");
                        assert_eq!(cache.len(), at + n);
                    }
                }
                let mut pool = KvPool::new();
                let ids = caches.map(|cache| pool.insert(&[cache]));
                for i in 0..2 {
                    let mut step = pool.step(&ids);
                    let at = [8 + i, 6 + i];
                    let rows = |x: &Tensor| Tensor::cat(&at.map(|at| cut(x, at, 1)).each_ref(), 2);
                    pool.attention(0, &mut step, &rows(&q), &rows(&k), &rows(&v), &o);
                    let got = pool.attention_over(0, &mut step, &rows(&other), &o);
                    for (n, at) in at.into_iter().enumerate() {
                        check(cut(&got, n, 1), want(at + 1, 1), "a pool");
                    }
                }
            }
        });
    }
}
