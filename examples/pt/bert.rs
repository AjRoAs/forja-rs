//! BERT's encoder with the parameter names of Hugging Face.

use forja::io::{PtFile, Remap, Report};
use forja::nn::{self, Embedding, LayerNorm, Linear, Module, Param, scoped};
use forja::{Device, Error, Result, Rng, Tensor};

struct Layer {
    query: Linear,
    key: Linear,
    value: Linear,
    attention: Linear,
    attention_norm: LayerNorm,
    intermediate: Linear,
    output: Linear,
    output_norm: LayerNorm,
}

pub struct Bert {
    words: Embedding,
    positions: Embedding,
    types: Embedding,
    norm: LayerNorm,
    layers: Vec<Layer>,
    heads: usize,
    device: Device,
}

fn layer_norm(size: usize, device: &Device) -> LayerNorm {
    let mut norm = LayerNorm::new(size, device);
    norm.eps = 1e-12;
    norm
}

impl Bert {
    /// Builds the model with the sizes that the checkpoint has, and loads it.
    pub fn load(pt: &PtFile, heads: usize, device: &Device) -> Result<(Bert, Report)> {
        // Old checkpoints put the encoder under `bert.` and call the parameters of their
        // normalizations `gamma` and `beta`.
        let remap = Remap::new()
            .rename(r"^bert\.", "")?
            .rename(r"LayerNorm\.gamma$", "LayerNorm.weight")?
            .rename(r"LayerNorm\.beta$", "LayerNorm.bias")?;
        let table = |name: &str| {
            let found = [name.to_string(), format!("bert.{name}")]
                .into_iter()
                .find_map(|n| match pt.shape(&n)? {
                    &[rows, columns] => Some((rows, columns)),
                    _ => None,
                });
            found.ok_or_else(|| Error::Format(format!("no table {name}")))
        };
        let (vocabulary, size) = table("embeddings.word_embeddings.weight")?;
        let (positions, _) = table("embeddings.position_embeddings.weight")?;
        let (types, _) = table("embeddings.token_type_embeddings.weight")?;
        let (inner, _) = table("encoder.layer.0.intermediate.dense.weight")?;
        let rng = &mut Rng::new(0);
        let mut linear = |i: usize, o: usize| Linear::new(i, o, true, rng, device);
        let layers = (0..)
            .take_while(|i| table(&format!("encoder.layer.{i}.intermediate.dense.weight")).is_ok())
            .map(|_| Layer {
                query: linear(size, size),
                key: linear(size, size),
                value: linear(size, size),
                attention: linear(size, size),
                attention_norm: layer_norm(size, device),
                intermediate: linear(size, inner),
                output: linear(inner, size),
                output_norm: layer_norm(size, device),
            })
            .collect();
        let bert = Bert {
            words: Embedding::new(vocabulary, size, rng, device),
            positions: Embedding::new(positions, size, rng, device),
            types: Embedding::new(types, size, rng, device),
            norm: layer_norm(size, device),
            layers,
            heads,
            device: device.clone(),
        };
        let report = remap.load(pt, &bert.params())?;
        Ok((bert, report))
    }

    fn params(&self) -> Vec<(String, Param)> {
        let under = |prefix: &str, params: Vec<(String, Param)>| {
            params
                .into_iter()
                .map(move |(n, p)| (format!("{prefix}.{n}"), p))
                .collect::<Vec<_>>()
        };
        let mut all = under("embeddings.word_embeddings", self.words.params());
        all.extend(under(
            "embeddings.position_embeddings",
            self.positions.params(),
        ));
        all.extend(under(
            "embeddings.token_type_embeddings",
            self.types.params(),
        ));
        all.extend(scoped("embeddings.LayerNorm", &self.norm));
        for (i, l) in self.layers.iter().enumerate() {
            let parts: [(&str, &dyn Module); 8] = [
                ("attention.self.query", &l.query),
                ("attention.self.key", &l.key),
                ("attention.self.value", &l.value),
                ("attention.output.dense", &l.attention),
                ("attention.output.LayerNorm", &l.attention_norm),
                ("intermediate.dense", &l.intermediate),
                ("output.dense", &l.output),
                ("output.LayerNorm", &l.output_norm),
            ];
            for (name, m) in parts {
                all.extend(scoped(format!("encoder.layer.{i}.{name}"), m));
            }
        }
        all
    }

    /// The last hidden state, `[tokens, size]`, of one sentence.
    pub fn run(&self, ids: &[u32]) -> Tensor {
        let n = ids.len();
        let positions: Vec<u32> = (0..n as u32).collect();
        let x = &self.words.forward(ids) + &self.positions.forward(&positions);
        let x = &x + &self.types.forward(&vec![0; n]);
        let mut x = self.norm.forward(&x);
        let size = x.shape()[1];
        let split = |t: Tensor| {
            t.reshape(&[1, n, self.heads, size / self.heads])
                .permute(&[0, 2, 1, 3])
        };
        assert_eq!(x.device(), &self.device);
        for l in &self.layers {
            let (q, k, v) = (l.query.forward(&x), l.key.forward(&x), l.value.forward(&x));
            let a = nn::attention(&split(q), &split(k), &split(v), None, false, None);
            let a = a.permute(&[0, 2, 1, 3]).reshape(&[n, size]);
            x = l.attention_norm.forward(&(&x + &l.attention.forward(&a)));
            let h = l.intermediate.forward(&x).gelu_erf();
            x = l.output_norm.forward(&(&x + &l.output.forward(&h)));
        }
        x
    }
}
