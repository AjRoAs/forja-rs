//! Multi-head latent attention (`nn::LatentAttention`) against DeepSeek V2 and V3 in transformers, on every device.
//! Fixtures come from `scripts/gen_latent_fixtures.py`.

use forja::nn::{KvCache, LatentAttention, LatentAttentionConfig, LoraConfig, Module, Yarn, apply_lora, lora_params};
use forja::{DType, Device, Rng, Status, Tensor, Tolerance, io};
use std::collections::BTreeMap;

const FIXTURES: &[u8] = include_bytes!("data/latent.safetensors");

fn devices() -> Vec<Device> {
    let ids: Vec<String> = match std::env::var("FORJA_TEST_DEVICES") {
        Ok(only) => only.split(',').map(String::from).collect(),
        Err(_) => Device::list().into_iter().filter(|d| d.status != Status::DetectedOnly).map(|d| d.id).collect(),
    };
    let others = ids.iter().filter(|id| *id != "cpu").map(|id| Device::open(id).unwrap());
    std::iter::once(Device::cpu()).chain(others).collect()
}

/// Differences of up to `tol` times the largest value of `want`, or 1.
#[track_caller]
fn close(what: &str, got: &Tensor, want: &Tensor, tol: f64) {
    let scale = want.to_vec().into_iter().fold(1.0f32, |m, v| m.max(v.abs()));
    let (got, want) = (got.to_device(&Device::cpu()), want.to_device(&Device::cpu()));
    if let Err(e) = got.check_close(&want, Tolerance::absolute(tol * f64::from(scale))) {
        panic!("{what}: {e}");
    }
}

/// The layer given `x` in parts of these lengths, with a cache.
fn in_parts(layer: &LatentAttention, x: &Tensor, parts: &[usize], mut cache: KvCache) -> (Tensor, KvCache) {
    let mut at = cache.len();
    let mut ys = Vec::new();
    for &n in parts {
        ys.push(layer.step(&x.narrow(1, at, n), &mut cache));
        at += n;
    }
    (Tensor::cat(&ys.iter().collect::<Vec<_>>(), 1), cache)
}

#[test]
fn latent_attention_matches_transformers() {
    let fx: BTreeMap<String, Tensor> = io::from_bytes(FIXTURES, &Device::cpu()).unwrap();
    for dev in devices() {
        for (name, q_rank, bias) in [("v2", 0, false), ("v3", 6, true), ("halves", 6, false)] {
            let get = |what: &str| fx[&format!("{name}.{what}")].to_device(&dev);
            let config = LatentAttentionConfig { q_rank, bias, ..LatentAttentionConfig::new(12, 3, 8, 4, 4, 5) };
            let mut layer = LatentAttention::new(&config, &mut Rng::new(0), &dev);
            layer.rope.interleaved = name != "halves";
            if name == "v2" {
                let all = Yarn::magnitude(4.0, 0.707);
                layer.rope = layer.rope.with_yarn(16, 4.0);
                layer.rope.yarn.as_mut().unwrap().magnitude = Yarn::magnitude(4.0, 1.0) / all;
                layer.scale *= all * all;
            }
            assert!((layer.scale - get("scale").item()).abs() < 1e-7);
            let params = layer.params();
            assert_eq!(params.len(), fx.keys().filter(|k| k.starts_with(name) && k.ends_with("grad")).count() - 1);
            params.iter().for_each(|(key, p)| p.set(&get(key)));
            let x = get("x").requires_grad();
            let y = layer.forward(&x);
            close(name, &y, &get("y"), 2e-6);
            let grads = (&y * &get("w")).sum().backward();
            close(&format!("{name}.x"), grads.get(&x).unwrap(), &get("x.grad"), 5e-6);
            for (key, p) in &params {
                close(&format!("{name}.{key}"), grads.get(&p.get()).unwrap(), &get(&format!("{key}.grad")), 5e-6);
            }

            // Position by position and in parts, also after going back.
            let x = x.detach();
            close("one by one", &in_parts(&layer, &x, &[1; 7], KvCache::new()).0, &get("y"), 2e-6);
            let (parts, mut cache) = in_parts(&layer, &x, &[3, 0, 4], KvCache::new());
            close("in parts", &parts, &get("y"), 2e-6);
            let (k, v) = cache.get().unwrap();
            assert_eq!((k.shape(), v.shape()), (&[2, 1, 7, 8][..], &[2, 1, 7, 4][..]));
            cache.truncate(4);
            close("again", &in_parts(&layer, &x, &[2, 1], cache).0, &get("y").narrow(1, 4, 3), 2e-6);
            // Half precision: 2^-11 of each value held, which several products add up.
            close("halves", &in_parts(&layer, &x, &[4, 3], KvCache::with_dtype(DType::F16)).0, &get("y"), 5e-3);

            // With an adapter on `kv_b_proj`, the cache takes another way.
            let mut rng = Rng::new(3);
            apply_lora(&mut layer, &LoraConfig::new(2, 4.0), &mut rng);
            for (_, p) in lora_params(layer.params()) {
                p.set(&(Tensor::randn(p.get().shape(), &mut rng, &dev) * 0.3));
            }
            close("adapters", &in_parts(&layer, &x, &[3, 1, 3], KvCache::new()).0, &layer.forward(&x), 2e-6);
        }
    }
}
