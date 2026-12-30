//! LoRA adapters in files, of PEFT and of llama.cpp: [`Adapter`].

use super::{LowRank, Remap, Weights};
use crate::{Device, Error, Result, Tensor};
use regex_lite::Regex;
use serde_json::Value as Json;
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

fn bad(why: String) -> Error {
    Error::Format(why)
}

/// An error with the name of what it is about.
fn about(what: &str, e: Error) -> Error {
    match e {
        Error::Format(why) => bad(format!("{what}: {why}")),
        other => other,
    }
}

/// A LoRA adapter: what it changes of each weight, by the name of the weight. [`Weights::lora`] applies it.
///
/// ```no_run
/// use forja::io::{Adapter, Weights};
/// let adapter = Adapter::open("my-adapter")?;
/// let weights = Weights::open("model.safetensors")?.lora(&adapter, 1.0)?;
/// # Ok::<(), forja::Error>(())
/// ```
#[derive(Clone, Debug, Default)]
pub struct Adapter {
    /// The low-rank changes.
    pub pairs: BTreeMap<String, LowRank>,
    /// Tensors that take the place of the model's, whatever the strength: those that PEFT saves whole, by
    /// `modules_to_save`, `bias` or training an embedding.
    pub whole: BTreeMap<String, Tensor>,
}

impl Adapter {
    /// Opens a GGUF adapter of llama.cpp, or one of PEFT: its directory, or the file in it with the weights, which
    /// needs `adapter_config.json` beside it. Everything is read to the CPU.
    ///
    /// The names are those of the file without `base_model.model.`, so an adapter of PEFT goes with a model of
    /// Hugging Face and one of llama.cpp with a GGUF model. For other names there is [`Adapter::rename`].
    ///
    /// What would give another result than PEFT or llama.cpp is an error: DoRA, aLoRA, biases inside the adapter,
    /// trained tokens, repeated layers, and initializations that also change the model, such as PiSSA.
    pub fn open(path: impl AsRef<Path>) -> Result<Adapter> {
        let path = path.as_ref();
        let file = match ["adapter_model.safetensors", "adapter_model.bin"].map(|f| path.join(f)) {
            _ if !path.is_dir() => path.to_path_buf(),
            [file, _] if file.is_file() => file,
            [_, file] if file.is_file() => file,
            _ => return Err(bad(format!("{}: no adapter_model.safetensors or .bin", path.display()))),
        };
        let named = |e| about(&file.display().to_string(), e);
        let weights = Weights::open(&file)?;
        if weights.gguf().is_some() {
            return Adapter::from_gguf(&weights).map_err(named);
        }
        let config = file.with_file_name("adapter_config.json");
        let config = std::fs::read(&config).map_err(|e| {
            // Without it the scale is unknown.
            bad(format!("{}: {e}", config.display()))
        })?;
        let config = serde_json::from_slice(&config).map_err(super::format_err).map_err(named)?;
        Adapter::from_peft(&weights, &config).map_err(named)
    }

    /// The adapter in a GGUF file, open.
    pub fn from_gguf(weights: &Weights) -> Result<Adapter> {
        let gguf = weights.gguf().ok_or_else(|| bad("not a GGUF file".into()))?;
        let text = |key: &str| gguf.get(key).and_then(|v| v.as_str());
        let kind = (text("general.type"), text("adapter.type"));
        if kind != (Some("adapter"), Some("lora")) {
            return Err(bad(format!("not a LoRA adapter: its type is {kind:?}")));
        }
        if gguf.get("adapter.alora.invocation_tokens").is_some() {
            return Err(bad("aLoRA, which works from some tokens on, is not supported".into()));
        }
        let alpha = gguf.get("adapter.lora.alpha").and_then(|v| v.as_f64());
        let alpha = alpha.ok_or_else(|| bad("without adapter.lora.alpha".into()))? as f32;
        let mut pairs = BTreeMap::new();
        for name in weights.names() {
            let Some(base) = name.strip_suffix(".lora_a") else {
                if name.strip_suffix(".lora_b").is_some_and(|b| weights.contains(&format!("{b}.lora_a"))) {
                    continue;
                }
                return Err(bad(format!("{name} is not half of a LoRA")));
            };
            let (a, b) = (read(weights, name)?, read(weights, &format!("{base}.lora_b"))?);
            // `token_embd` has both halves the other way around: rows of `A` are looked up by token.
            let embedding = base.ends_with("token_embd.weight");
            let (a, b) = if embedding && a.rank() == 2 && b.rank() == 2 {
                (b.transpose(0, 1), a)
            } else {
                (a, b)
            };
            let rank = b.shape().last().copied().unwrap_or(0).max(1);
            // As llama.cpp: an alpha of 0 is none.
            let scale = if alpha == 0.0 { 1.0 } else { alpha / rank as f32 };
            let pair = LowRank::new(&a, &b, scale).map_err(|e| about(base, e))?;
            pairs.insert(base.to_string(), pair);
        }
        Adapter { pairs, whole: BTreeMap::new() }.filled()
    }

    /// The adapter in a file of PEFT, open, with the contents of its `adapter_config.json`.
    pub fn from_peft(weights: &Weights, config: &Json) -> Result<Adapter> {
        let config = Config::new(config)?;
        let mut adapter = Adapter::default();
        for name in weights.names() {
            let old = name;
            let name = name.strip_prefix("base_model.model.").unwrap_or(name);
            let halves = |a: &str, b: &str| {
                let layer = name.strip_suffix(a)?;
                Some((layer.to_string(), format!("{}{b}", old.strip_suffix(a)?)))
            };
            let other = |b: &str, a: &str| old.strip_suffix(b).is_some_and(|n| weights.contains(&format!("{n}{a}")));
            let pair = if let Some((layer, b)) = halves(".lora_A.weight", ".lora_B.weight") {
                let (a, b) = (read(weights, old)?, read(weights, &b)?);
                // Those of a convolution have the axes of its kernel: `[rank, in, k..]` and `[out, rank, 1..]`.
                let flat = |t: &Tensor| t.reshape(&[t.shape()[0], t.len() / t.shape()[0].max(1)]);
                let kernel = a.rank() > 2 && a.rank() == b.rank() && b.shape()[2..].iter().all(|&k| k == 1);
                let (a, b) = if kernel { (flat(&a), flat(&b)) } else { (a, b) };
                let pair = config.pair(&layer, &a, &b)?;
                let pair = if config.transposed && !kernel { pair.transposed() } else { pair };
                Some((layer, pair))
            } else if let Some((layer, b)) = halves(".lora_embedding_A", ".lora_embedding_B") {
                let pair = config.pair(&layer, &read(weights, old)?, &read(weights, &b)?)?;
                Some((layer, pair.transposed()))
            } else {
                None
            };
            if let Some((layer, pair)) = pair {
                adapter.pairs.insert(format!("{layer}.weight"), pair);
            } else if other(".lora_B.weight", ".lora_A.weight") || other(".lora_embedding_B", ".lora_embedding_A") {
                continue;
            } else if name.contains(".lora_") {
                return Err(bad(format!("{name} is not part of a plain LoRA")));
            } else if !name.contains(".original_module.") {
                // Where PEFT has put what a layer had, and the copy of it that is trained.
                let name = name.replace(".base_layer.", ".").replace(".modules_to_save.", ".");
                let t = read(weights, old)?;
                if let Some(other) = adapter.whole.insert(name.clone(), t.clone())
                    && other.to_bytes() != t.to_bytes()
                {
                    return Err(bad(format!("two different tensors for {name}")));
                }
            }
        }
        adapter.filled()
    }

    fn filled(self) -> Result<Adapter> {
        if self.pairs.is_empty() && self.whole.is_empty() {
            return Err(bad("an adapter without tensors".into()));
        }
        Ok(self)
    }

    /// Changes the names as `remap` does, for a model with other names than those the adapter was trained with. An
    /// adapter cannot follow the changes of values of `remap`: an error where there is one.
    ///
    /// Some GGUF files hold the weights of Hugging Face in another order, such as the queries and keys of Llama.
    /// Renaming does not change it: convert those adapters with `convert_lora_to_gguf.py` of llama.cpp.
    pub fn rename(&self, remap: &Remap) -> Result<Adapter> {
        let names: BTreeSet<&String> = self.pairs.keys().chain(self.whole.keys()).collect();
        let (plan, skipped) = remap.plan(names.into_iter().cloned().collect())?;
        if let Some(name) = skipped.first() {
            return Err(bad(format!("the remap leaves out {name}, which the adapter changes")));
        }
        let mut out = Adapter::default();
        for (new, old) in plan {
            if remap.changes(&new) {
                return Err(bad(format!("the remap changes the values of {new}, which the adapter also does")));
            }
            if let Some(pair) = self.pairs.get(&old) {
                out.pairs.insert(new.clone(), pair.clone());
            }
            if let Some(t) = self.whole.get(&old) {
                out.whole.insert(new, t.clone());
            }
        }
        Ok(out)
    }
}

fn read(weights: &Weights, name: &str) -> Result<Tensor> {
    weights.tensor_on(name, &Device::cpu())
}

/// What `adapter_config.json` says of the scales.
struct Config {
    alpha: f64,
    /// Those of the layers whose names match.
    alphas: Vec<(Regex, f64)>,
    /// `alpha / sqrt(rank)`.
    rooted: bool,
    /// The weights of linear layers are `[inputs, outputs]`, as in GPT-2.
    transposed: bool,
}

impl Config {
    fn new(json: &Json) -> Result<Config> {
        let empty = |v: &Json| match v {
            Json::Null | Json::Bool(false) => true,
            Json::Array(a) => a.is_empty(),
            Json::Object(o) => o.is_empty(),
            _ => false,
        };
        if json["peft_type"] != "LORA" {
            return Err(bad(format!("an adapter of type {}, not LORA", json["peft_type"])));
        }
        for key in [
            "use_dora",
            "use_qalora",
            "use_bdlora",
            "lora_bias",
            "alora_invocation_tokens",
            "trainable_token_indices",
            "layer_replication",
            "velora_config",
            "monteclora_config",
            "arrow_config",
            "kasa_config",
        ] {
            if !empty(&json[key]) {
                return Err(bad(format!("{key} = {} is not supported", json[key])));
            }
        }
        // The other ways to start from change the model too, which PEFT repeats when it loads them.
        let start = &json["init_lora_weights"];
        if !matches!(start, Json::Null | Json::Bool(_)) && !["gaussian", "eva", "orthogonal"].iter().any(|s| start == s) {
            return Err(bad(format!("init_lora_weights = {start} is not supported")));
        }
        let alpha = json["lora_alpha"].as_f64().ok_or_else(|| bad("no lora_alpha".into()))?;
        let mut alphas = Vec::new();
        for (pattern, alpha) in json["alpha_pattern"].as_object().into_iter().flatten() {
            let regex = Regex::new(&format!("^(?:.*\\.)?(?:{pattern})$"));
            let regex = regex.map_err(|e| bad(format!("alpha_pattern {pattern:?}: {e}")))?;
            let alpha = alpha.as_f64().ok_or_else(|| bad(format!("alpha_pattern {pattern:?}: {alpha}")))?;
            alphas.push((regex, alpha));
        }
        let flag = |key: &str| json[key].as_bool().unwrap_or(false);
        Ok(Config { alpha, alphas, rooted: flag("use_rslora"), transposed: flag("fan_in_fan_out") })
    }

    fn pair(&self, layer: &str, a: &Tensor, b: &Tensor) -> Result<LowRank> {
        let mut own = self.alphas.iter().filter(|(r, _)| r.is_match(layer)).map(|&(_, alpha)| alpha);
        let alpha = own.next().unwrap_or(self.alpha);
        // PEFT takes the first in the order of the file, which a map of JSON does not keep.
        if own.any(|other| other != alpha) {
            return Err(bad(format!("{layer}: several patterns of alpha_pattern match it")));
        }
        let rank = a.shape().first().copied().unwrap_or(0) as f64;
        let scale = alpha / if self.rooted { rank.sqrt() } else { rank };
        LowRank::new(a, b, scale as f32).map_err(|e| about(layer, e))
    }
}
