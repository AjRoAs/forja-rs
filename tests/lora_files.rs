//! `io::Adapter`: the LoRA adapters of PEFT and of llama.cpp, added to the weights of a model and beside them, against
//! what PEFT merges and computes. Fixtures from `scripts/gen_lora_fixtures.py`.
#![cfg(not(target_arch = "wasm32"))]

use forja::io::{self, Adapter, LowRank, Recipe, Remap, Storage, Weight, Weights};
use forja::nn::{self, Checkpoint, Module, QuantLinear};
use forja::{BlockFormat, BlockWeight, DType, Device, Rng, Status, Tensor};
use std::collections::BTreeMap;
use std::path::PathBuf;

fn devices() -> Vec<Device> {
    let ids: Vec<String> = match std::env::var("FORJA_TEST_DEVICES") {
        Ok(only) => only.split(',').map(String::from).collect(),
        Err(_) => {
            let usable = Device::list().into_iter();
            let usable = usable.filter(|d| d.status != Status::DetectedOnly);
            usable.map(|d| d.id).collect()
        }
    };
    ids.iter().map(|id| Device::open(id).unwrap()).collect()
}

fn at(name: &str) -> PathBuf {
    PathBuf::from("tests/data/lora").join(name)
}

fn base() -> Weights {
    Weights::open(at("base.safetensors")).unwrap()
}

fn off(a: &Tensor, b: &Tensor) -> f32 {
    assert_eq!(a.shape(), b.shape());
    let each = a.to_vec().into_iter().zip(b.to_vec()).map(|(a, b)| (a - b).abs());
    // A NaN must not pass for a small error.
    each.fold(0.0, |m, e| if e.is_nan() { f32::INFINITY } else { m.max(e) })
}

fn why<T>(r: forja::Result<T>) -> String {
    r.err().expect("an error").to_string()
}

fn close(a: &Tensor, b: &Tensor, tolerance: f32, what: &str) {
    let off = off(a, b);
    assert!(off <= tolerance, "{what}: off by {off}");
}

const PEFT: [&str; 5] = ["linear", "patterns", "transposed", "kernels", "whole"];

#[test]
fn peft_adapters_merge_as_in_peft() {
    for name in PEFT {
        let adapter = Adapter::open(at(name)).unwrap();
        let ours = base().lora(&adapter, 1.0).unwrap();
        let theirs = io::load(at(name).join("merged.safetensors"), &Device::cpu()).unwrap();
        let mut changed = 0;
        for layer in ours.names() {
            let (got, want) = (ours.tensor(layer).unwrap(), &theirs[layer]);
            // Sums of four products and one more, of values below 8: a few roundings of 2^-22.
            close(&got, want, 1e-6, &format!("{name}: {layer}"));
            changed += (off(&base().tensor(layer).unwrap(), want) > 1e-3) as usize;
        }
        assert_eq!(changed, adapter.pairs.len() + adapter.whole.len(), "{name}");
        // The file with the weights is as good as its directory.
        let file = Adapter::open(at(name).join("adapter_model.safetensors")).unwrap();
        assert!(file.pairs.keys().eq(adapter.pairs.keys()));
    }
}

/// The products with the adapter beside the weight are those of PEFT, in every device and storage.
#[test]
fn adapters_beside_the_weight() {
    let adapter = Adapter::open(at("linear")).unwrap();
    let theirs = io::load(at("linear/merged.safetensors"), &Device::cpu()).unwrap();
    for device in devices() {
        let weights = base().to(&device).lora_apart(&adapter, 1.0).unwrap();
        for layer in ["up", "down"] {
            let w = weights.weight(&format!("{layer}.weight")).unwrap();
            assert!(matches!(w, Weight::Lora(_)));
            let x = theirs[&format!("{layer}.x")].to_device(&device);
            let mut want = theirs[&format!("{layer}.y")].to_device(&device);
            if layer == "up" {
                want = &want - &weights.tensor("up.bias").unwrap();
            }
            close(&w.product(&x), &want, 1e-5, layer);
            close(&w.tensor(), &theirs[&format!("{layer}.weight")], 1e-6, layer);
            // A tensor has no place for an adapter.
            close(&weights.tensor(&format!("{layer}.weight")).unwrap(), &w.tensor(), 1e-6, layer);
        }
    }
}

/// `[outputs, inputs]`, and a LoRA of rank 3 for it.
fn large(device: &Device) -> (Tensor, LowRank) {
    let mut rng = Rng::new(3);
    let mut t = |shape: &[usize]| Tensor::randn(shape, &mut rng, device);
    let (w, a, b) = (t(&[64, 256]), t(&[3, 256]), t(&[64, 3]));
    (w, LowRank::new(&a, &b, 0.25).unwrap())
}

#[test]
fn every_storage_takes_an_adapter() {
    for device in devices() {
        let (w, lora) = large(&device);
        let x = Tensor::randn(&[5, 256], &mut Rng::new(4), &device);
        let extra = x.matmul_t(lora.a()).matmul_t(lora.b()) * 0.25;
        let blocks = |f| Weight::Blocks(BlockWeight::quantize(&w, f).unwrap());
        let stored = [
            Weight::Tensor(w.clone()),
            Weight::Tensor(w.to_dtype(DType::F16)),
            Weight::Tensor(w.to_dtype(DType::Q8_0)),
            Weight::Tensor(w.to_dtype(DType::Q4K)),
            blocks(BlockFormat::NF4),
            blocks(BlockFormat::NVFP4),
        ];
        for w in &stored {
            let what = format!("{}", w.storage());
            let beside = w.with_lora(&lora).unwrap();
            assert_eq!((beside.storage(), beside.shape()), (w.storage(), w.shape()));
            assert_eq!(beside.bytes(), w.bytes() + 4 * 3 * (64 + 256));
            let want = &w.product(&x) + &extra;
            close(&beside.product(&x), &want, 1e-5, &what);
            // Twice, then another scale from the weight alone.
            let twice = beside.with_lora(&lora).unwrap();
            close(&twice.product(&x), &(&want + &extra), 2e-5, &what);
            let half = twice.without_lora().with_lora(&lora.times(0.5)).unwrap();
            close(&half.product(&x), &(&w.product(&x) + &(&extra * 0.5)), 1e-5, &what);
            // Each row with its strength, and beside another adapter.
            let strengths: Vec<f32> = (0..x.shape()[0]).map(|row| [0.0, 1.0, -0.5][row % 3]).collect();
            let strengths = Tensor::from_vec(strengths, &[x.shape()[0]], &Device::cpu());
            let mixed = beside.with_lora(&lora.by_rows(&strengths).unwrap()).unwrap();
            let extras = &extra * &(&strengths.to_device(&device).reshape(&[strengths.len(), 1]) + 1.0);
            close(&mixed.product(&x), &(&w.product(&x) + &extras), 2e-5, &what);
            close(&mixed.rows(8, 16).unwrap().product(&x), &mixed.product(&x).narrow(1, 8, 16), 2e-5, &what);
            assert!(why(w.merge(&lora.by_rows(&strengths).unwrap())).contains("each row"));
            // The products of one pass.
            let each = Weight::products(&[&beside, w], &x);
            close(&each[0], &beside.product(&x), 1e-5, &what);
            close(&each[1], &w.product(&x), 1e-5, &what);
            let gated = Weight::swiglu(&beside, w, &x);
            close(&gated, &beside.product(&x).swiglu(&w.product(&x)), 1e-4, &what);
            // Some of the rows.
            let rows = beside.rows(8, 16).unwrap();
            let want = &w.rows(8, 16).unwrap().product(&x) + &extra.narrow(1, 8, 16);
            close(&rows.product(&x), &want, 1e-5, &what);
            // Each device adds its own: three products and the weight, below 16, a few roundings of 2^-21.
            let moved = beside.to_device(&Device::cpu()).tensor();
            let most = if device == Device::cpu() { 0.0 } else { 4e-6 };
            close(&moved, &beside.tensor().to_device(&Device::cpu()), most, &what);

            let merged = w.merge(&lora).unwrap();
            assert_eq!(merged.storage(), w.storage());
            // As good as quantizing the sum, because it is that.
            let sum = Weight::Tensor(beside.tensor()).convert(w.storage()).unwrap();
            assert_eq!(merged.tensor().to_bytes(), sum.tensor().to_bytes(), "{what}");
        }
    }
}

/// Weights with quantized types: once more in their type, or only once if the recipe asks for another.
#[test]
fn quantized_files_are_quantized_again() {
    let cpu = Device::cpu();
    let (w, lora) = large(&cpu);
    let file = std::env::temp_dir().join(format!("forja-lora-{}.gguf", std::process::id()));
    let tensors = BTreeMap::from([("a.weight".to_string(), w.to_dtype(DType::Q4K)), ("b.weight".to_string(), w)]);
    io::gguf::save(&file, &BTreeMap::new(), &tensors).unwrap();
    let pairs = ["a.weight", "b.weight"].map(|n| (n.to_string(), lora.clone()));
    let adapter = Adapter { pairs: BTreeMap::from(pairs), ..Adapter::default() };
    let open = || Weights::open(&file).unwrap().lora(&adapter, 2.0).unwrap();
    let sum = |name: &str| &tensors[name].to_dtype(DType::F32) + &(lora.delta(&[64, 256]).unwrap() * 2.0);
    let (a, b) = (open().weight("a.weight").unwrap(), open().weight("b.weight").unwrap());
    assert_eq!(a.storage(), Storage::Plain(DType::Q4K));
    close(&a.tensor().to_dtype(DType::F32), &sum("a.weight").to_dtype(DType::Q4K).to_dtype(DType::F32), 1e-6, "again");
    close(&b.tensor(), &sum("b.weight"), 1e-6, "float");
    let other = open().recipe(Recipe::parse("q8_0").unwrap());
    let want = sum("a.weight").to_dtype(DType::Q8_0);
    close(&other.tensor("a.weight").unwrap().to_dtype(DType::F32), &want.to_dtype(DType::F32), 1e-6, "once");
    assert_eq!(other.info("a.weight").unwrap().loads, Some(Storage::Plain(DType::Q8_0)));
    // The file that is saved has them too.
    let saved = file.with_extension("out.gguf");
    open().save(&saved).unwrap();
    let again = Weights::open(&saved).unwrap();
    assert_eq!(again.tensor("a.weight").unwrap().to_bytes(), a.tensor().to_bytes());
    // Beside the weight, the recipe changes only the weight.
    let apart = Weights::open(&file).unwrap().lora_apart(&adapter, 2.0).unwrap();
    let apart = apart.recipe(Recipe::parse("q8_0").unwrap()).weight("b.weight").unwrap();
    assert_eq!(apart.storage(), Storage::Plain(DType::Q8_0));
    assert!(matches!(apart, Weight::Lora(_)));
    drop((again, other));
    let _ = (std::fs::remove_file(&file), std::fs::remove_file(&saved));
}

#[test]
fn adapters_of_llama_cpp() {
    let ours = Adapter::open(at("adapter.gguf")).unwrap();
    let theirs = Adapter::open(at("linear")).unwrap();
    for layer in ["up.weight", "down.weight"] {
        let (a, b) = (&ours.pairs[layer], &theirs.pairs[layer]);
        assert_eq!((a.scale(), a.a().to_vec(), a.b().to_vec()), (b.scale(), b.a().to_vec(), b.b().to_vec()));
    }
    // A row of `A` for each token.
    let raw = Weights::open(at("adapter.gguf")).unwrap();
    let half = |end: &str| raw.tensor(&format!("token_embd.weight.lora_{end}")).unwrap();
    let want = half("a").matmul_t(&half("b")) * 3.0;
    close(&ours.pairs["token_embd.weight"].delta(&[9, 8]).unwrap(), &want, 1e-6, "tokens");
    // With the names of another model.
    let names = Remap::new().rename("^token_embd", "embed").unwrap();
    assert!(base().lora(&ours.rename(&names).unwrap(), 1.0).is_ok());
    let turned = Remap::new().transpose("^up").unwrap();
    assert!(why(ours.rename(&turned)).contains("up.weight"));
}

/// The remap acts on the sum.
#[test]
fn a_remap_sees_the_sum() {
    let adapter = Adapter::open(at("linear")).unwrap();
    let remap = || Remap::new().rename("^up", "first").unwrap().transpose("^first.weight").unwrap();
    let theirs = io::load(at("linear/merged.safetensors"), &Device::cpu()).unwrap();
    for weights in [base().lora(&adapter, 1.0), base().lora_apart(&adapter, 1.0)] {
        let w = weights.unwrap().remap(remap()).unwrap();
        close(&w.weight("first.weight").unwrap().tensor(), &theirs["up.weight"].transpose(0, 1), 1e-6, "turned");
    }
}

#[test]
fn what_would_be_wrong_is_an_error() {
    let mut adapter = Adapter::open(at("linear")).unwrap();
    let pair = adapter.pairs["up.weight"].clone();
    adapter.pairs.insert("nowhere.weight".into(), pair.clone());
    assert!(why(base().lora(&adapter, 1.0)).contains("no tensor nowhere.weight"));
    adapter.pairs.remove("nowhere.weight");
    adapter.pairs.insert("down.weight".into(), pair.clone());
    assert!(why(base().lora(&adapter, 1.0)).contains("down.weight: a LoRA of"));
    assert!(LowRank::new(pair.a(), pair.a(), 1.0).is_err());
    assert!(LowRank::new(pair.a(), pair.b(), f32::NAN).is_err());

    let weights = Weights::open(at("linear/adapter_model.safetensors")).unwrap();
    let read = std::fs::read(at("linear/adapter_config.json")).unwrap();
    let config: serde_json::Value = serde_json::from_slice(&read).unwrap();
    let with = |key: &str, value: serde_json::Value| {
        let mut config = config.clone();
        config[key] = value;
        Adapter::from_peft(&weights, &config)
    };
    assert!(with("use_dora", false.into()).is_ok());
    for (key, value) in [
        ("use_dora", true.into()),
        ("peft_type", "LOHA".into()),
        ("init_lora_weights", "pissa".into()),
        ("trainable_token_indices", vec![1].into()),
        ("lora_alpha", serde_json::Value::Null),
        ("alpha_pattern", serde_json::json!({"up": 1, "u.": 2})),
    ] {
        assert!(why(with(key, value)).contains(if key == "peft_type" { "LOHA" } else { key }), "{key}");
    }
    // Without its configuration the scale is unknown, and a model is no adapter.
    assert!(why(Adapter::open(at("base.safetensors"))).contains("adapter_config.json"));
    assert!(Adapter::from_peft(&base(), &config).unwrap().pairs.is_empty());

    // Those of GPTQ and AWQ cannot be made again, but take an adapter beside them.
    let cpu = Device::cpu();
    let blocks = io::from_bytes(include_bytes!("data/blocks.safetensors"), &cpu).unwrap();
    let layer = QuantLinear::load(&blocks, "real.gptq", Checkpoint::Gptq, &cpu).unwrap();
    let w = Weight::Blocks(layer.weight);
    let (shape, mut rng) = (w.shape(), Rng::new(5));
    let mut t = |shape: &[usize]| Tensor::randn(shape, &mut rng, &cpu);
    let lora = LowRank::new(&t(&[2, shape[1]]), &t(&[shape[0], 2]), 1.0).unwrap();
    assert!(why(w.merge(&lora)).contains("GPTQ and AWQ"));
    assert!(why(lora.by_rows(&t(&[2, 2]))).contains("for each row"));
    let x = t(&[3, shape[1]]);
    let want = &w.product(&x) + &x.matmul_t(lora.a()).matmul_t(lora.b());
    close(&w.with_lora(&lora).unwrap().product(&x), &want, 1e-5, "gptq");
}

struct Net {
    embed: nn::Embedding,
    up: nn::Linear,
    square: nn::Linear,
    image: nn::Conv2d,
    memory: nn::Gru,
}

impl Module for Net {
    fn forward(&self, _: &Tensor) -> Tensor {
        unreachable!()
    }
    forja::submodules!(embed, up, square, image, memory);
}

/// What `save_lora` writes, read as an adapter of PEFT, is what the layers merge.
#[test]
fn saved_adapters_are_those_of_peft() {
    let (cpu, mut rng) = (Device::cpu(), Rng::new(6));
    let mut net = Net {
        // As wide as long: its shape does not tell that it is a table.
        embed: nn::Embedding::new(8, 8, &mut rng, &cpu),
        up: nn::Linear::new(8, 6, true, &mut rng, &cpu),
        square: nn::Linear::new(6, 6, false, &mut rng, &cpu),
        image: nn::Conv2d::new(2, 4, 3, true, &mut rng, &cpu),
        memory: nn::Gru::new(8, 8, 1, false, &mut rng, &cpu),
    };
    let dir = std::env::temp_dir().join(format!("forja-save-lora-{}", std::process::id()));
    assert!(why(io::save_lora(&dir, &mut net, str::to_string)).contains("without LoRA"));
    net.embed.add_lora(2, 3.0, &mut rng);
    net.up.add_lora(3, 1.0, &mut rng);
    net.square.add_lora(2, 5.0, &mut rng);
    net.image.add_lora(2, 3.0, &mut rng);
    for (_, p) in nn::lora_params(net.params()) {
        p.set(&Tensor::randn(p.get().shape(), &mut rng, &cpu));
    }
    let base: BTreeMap<String, Tensor> =
        net.params().into_iter().filter(|(n, _)| !n.contains("lora_")).map(|(n, p)| (format!("m.{n}"), p.get())).collect();
    io::save_lora(&dir, &mut net, |layer| format!("m.{layer}")).unwrap();
    let adapter = Adapter::open(&dir).unwrap();
    assert_eq!(adapter.pairs.len(), 4);
    nn::merge_lora(&mut net);
    for (name, p) in net.params() {
        let name = format!("m.{name}");
        let Some(pair) = adapter.pairs.get(&name) else { continue };
        let want = &base[&name] + &pair.delta(base[&name].shape()).unwrap();
        close(&p.get(), &want, 1e-6, &name);
    }
    let same = |_: &str| "same".to_string();
    net.up.add_lora(2, 1.0, &mut rng);
    net.square.add_lora(2, 1.0, &mut rng);
    assert!(why(io::save_lora(&dir, &mut net, same)).contains("two layers called same"));
    nn::apply_lora(&mut net, &nn::LoraConfig::new(2, 4.0), &mut rng);
    assert!(why(io::save_lora(&dir, &mut net, str::to_string)).contains("memory.weight_ih_l0"));
    std::fs::remove_dir_all(&dir).unwrap();
}
