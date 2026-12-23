//! Pieces for language models on the CPU and on every GPU: GGUF files, rotary embeddings and the
//! key/value cache. Fixtures come from scripts/gen_llm_fixtures.py: the GGUF file is written by
//! gguf-py and its values, like the rotary embeddings, are computed by ggml.

use forja::io::gguf::{self, Gguf, Value};
use forja::nn::{KvCache, Rope, attention};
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
        ("neox", 64, false, 1e6, 1.0, None),
        ("normal", 64, true, 1e4, 1.0, None),
        ("neox_partial", 32, false, 1e4, 0.25, None),
        ("normal_factors", 64, true, 5e5, 1.0, Some(factors)),
    ];
    for dev in devices() {
        // ggml's layout is [tokens, heads, head]; the rope runs over [..., time, head].
        let x = fx["rope.x"].to_device(&dev).permute(&[1, 0, 2]);
        for (name, dims, interleaved, base, scale, factors) in cases.clone() {
            let rope = Rope {
                dims,
                base,
                scale,
                factors,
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
