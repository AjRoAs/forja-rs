//! Activations, pooling, attention, transformer and recurrent layers against PyTorch, and what
//! the layers do as a whole: initializers, freezing, training mode, LoRA, configurations. On the
//! CPU and on every GPU. Fixtures come from scripts/gen_nn_fixtures.py.
#![cfg_attr(target_arch = "wasm32", allow(unused_imports, dead_code))]

use forja::nn::{
    Activation, AdaptiveAvgPool, AttentionOptions, BatchCache, BatchNorm, CausalAlignment,
    CellOptions, Conv, DeformConv2d, Dropout, Embedding, GaussianNoise, Gru, Init, LayerNorm,
    Linear, LoraConfig, Lstm, Masks, Module, ModuleExt, MultiHeadAttention, NormKind,
    Normalization, PRelu, Param, ParamGroup, PositionalEncoding, RRelu, Reparameterization,
    Reparameterized, Rnn, SeqLength, SwiGlu, TransformerConfig, TransformerDecoder,
    TransformerDecoderLayer, TransformerEncoder, TransformerEncoderLayer,
};
use forja::{ConvOptions, DType, Device, PoolOptions, Rng, Status, Tensor, Tolerance, io, nn};
use std::collections::BTreeMap;
#[cfg(target_arch = "wasm32")]
use wasm_bindgen_test::wasm_bindgen_test as test;

const FIXTURES: &[u8] = include_bytes!("data/torch_nn.safetensors");

/// A browser has no environment, so there the variable is read when the test is compiled.
fn test_devices() -> Option<String> {
    let fixed = option_env!("FORJA_TEST_DEVICES").filter(|_| cfg!(target_arch = "wasm32"));
    std::env::var("FORJA_TEST_DEVICES")
        .ok()
        .or(fixed.map(String::from))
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

#[track_caller]
fn close(what: &str, got: &Tensor, want: &Tensor) {
    assert_eq!(got.shape(), want.shape(), "{what}");
    let scale = want.to_vec().iter().fold(1.0f32, |m, v| m.max(v.abs()));
    if let Err(e) = got.check_close(want, Tolerance::absolute((2e-5 * scale) as f64)) {
        panic!("{what} on {:?}: {e}", got.device());
    }
}

struct Fixtures {
    all: BTreeMap<String, Tensor>,
    device: Device,
}

impl Fixtures {
    fn new(device: &Device) -> Fixtures {
        Fixtures {
            all: io::from_bytes(FIXTURES, device).unwrap(),
            device: device.clone(),
        }
    }

    #[track_caller]
    fn get(&self, name: &str) -> &Tensor {
        self.all
            .get(name)
            .unwrap_or_else(|| panic!("no fixture {name}"))
    }

    fn inputs(&self, case: &str) -> Vec<Tensor> {
        (0..)
            .map_while(|i| self.all.get(&format!("{case}.x{i}")))
            .map(Tensor::requires_grad)
            .collect()
    }

    /// Copies the parameters of the case into `params`, whose names must be those stored.
    #[track_caller]
    fn load(&self, case: &str, params: &[(String, Param)]) {
        let prefix = format!("{case}.p.");
        let stored = self.all.keys().filter(|k| k.starts_with(&prefix)).count();
        assert_eq!(params.len(), stored, "{case}: {:?}", names(params));
        for (name, p) in params {
            p.set(self.get(&format!("{prefix}{name}")));
        }
    }

    /// Checks `f` of the inputs, and the gradients of the inputs and of `params`.
    #[track_caller]
    fn check(&self, case: &str, params: &[(String, Param)], f: impl FnOnce(&[Tensor]) -> Tensor) {
        let xs = self.inputs(case);
        let y = f(&xs);
        close(case, &y, self.get(&format!("{case}.y")));
        let grads = (&y * self.get(&format!("{case}.w"))).sum().backward();
        let grad = |t: &Tensor| match grads.get(t) {
            Some(g) => g.clone(),
            None => Tensor::zeros(t.shape(), &self.device),
        };
        for (i, x) in xs.iter().enumerate() {
            let want = self.get(&format!("{case}.g{i}"));
            close(&format!("{case}: gradient {i}"), &grad(x), want);
        }
        for (name, p) in params {
            // A frozen parameter has no stored gradient to match: it gets none.
            if !p.requires_grad() {
                assert!(
                    grads.get(&p.get()).is_none(),
                    "{case}: {name} got a gradient"
                );
                continue;
            }
            let want = self.get(&format!("{case}.d.{name}"));
            close(
                &format!("{case}: gradient of {name}"),
                &grad(&p.get()),
                want,
            );
        }
    }

    /// A case of a layer: loads its parameters and checks it.
    #[track_caller]
    fn layer<M: Module>(&self, case: &str, m: &M, f: impl FnOnce(&M, &[Tensor]) -> Tensor) {
        let params = m.params();
        self.load(case, &params);
        self.check(case, &params, |x| f(m, x));
    }
}

fn names(params: &[(String, Param)]) -> Vec<&str> {
    params.iter().map(|(n, _)| n.as_str()).collect()
}

#[test]
fn activations() {
    let cases: &[(&str, Activation)] = &[
        ("celu", Activation::Celu(0.7)),
        ("celu_large", Activation::Celu(1.0)),
        ("selu", Activation::Selu),
        ("hard_shrink", Activation::HardShrink(0.5)),
        ("soft_shrink", Activation::SoftShrink(0.5)),
        (
            "shrink",
            Activation::Shrink {
                lambda: 0.5,
                bias: 0.2,
            },
        ),
        ("softsign", Activation::Softsign),
        ("log_sigmoid", Activation::LogSigmoid),
        ("tanhshrink", Activation::Tanhshrink),
        (
            "threshold",
            Activation::Threshold {
                threshold: 0.25,
                value: -2.0,
            },
        ),
        ("thresholded_relu", Activation::ThresholdedRelu(0.25)),
        (
            "softplus",
            Activation::Softplus {
                beta: 1.0,
                threshold: 20.0,
            },
        ),
        (
            "softplus_beta",
            Activation::Softplus {
                beta: 2.0,
                threshold: 3.0,
            },
        ),
        ("gelu", Activation::Gelu),
    ];
    for dev in devices() {
        let fx = Fixtures::new(&dev);
        for (name, a) in cases {
            fx.check(name, &[], |x| a.apply(&x[0]));
        }
        fx.check("softplus", &[], |x| x[0].softplus());
        fx.check("softmin", &[], |x| x[0].softmin(-1));
        fx.check("quiet_softmax", &[], |x| x[0].quiet_softmax(-1));
        for (case, count) in [("prelu_one", 1), ("prelu_channels", 6)] {
            fx.layer(case, &PRelu::new(count, &dev), |m, x| m.forward(&x[0]));
        }
    }
}

#[test]
fn pooling_shuffling_and_distances() {
    for dev in devices() {
        let fx = Fixtures::new(&dev);
        let one = |name: &str, f: &dyn Fn(&Tensor) -> Tensor| fx.check(name, &[], |x| f(&x[0]));
        one("adaptive1", &|x| x.adaptive_avg_pool(&[4]));
        one("adaptive2", &|x| AdaptiveAvgPool(vec![3, 5]).forward(x));
        one("adaptive3", &|x| x.adaptive_avg_pool(&[1, 2, 3]));
        one("lp_pool1", &|x| {
            x.lp_pool(2.0, &PoolOptions::new(&[3]).stride(&[2]))
        });
        one("lp_pool2", &|x| x.lp_pool(2.0, &PoolOptions::new(&[2, 3])));
        one("lp_pool3", &|x| x.lp_pool(3.0, &PoolOptions::new(&[2])));
        one("pixel_shuffle", &|x| nn::PixelShuffle(3).forward(x));
        one("pixel_unshuffle", &|x| nn::PixelUnshuffle(2).forward(x));
        one("lrn_odd", &|x| x.local_response_norm(3, 0.5, 0.6, 1.5));
        one("lrn_even", &|x| x.local_response_norm(4, 0.5, 0.75, 1.0));
        let two = |name: &str, f: &dyn Fn(&Tensor, &Tensor) -> Tensor| {
            fx.check(name, &[], |x| f(&x[0], &x[1]))
        };
        two("cosine", &|a, b| {
            nn::CosineSimilarity::default().forward(a, b)
        });
        two("cosine0", &|a, b| a.cosine_similarity(b, 0, 1e-8));
        for (name, p) in [
            ("distance2", 2.0),
            ("distance1", 1.0),
            ("distance_inf", f32::INFINITY),
            ("distance3", 3.0),
        ] {
            two(name, &|a, b| a.pairwise_distance(b, p, 1e-6));
        }
        // As `torch.linalg.vector_norm`: how many are not 0, and the smallest.
        let a = Tensor::from_vec(vec![1.0, -2.0, 5.0], &[1, 3], &dev);
        let b = Tensor::from_vec(vec![1.0, 2.0, 2.0], &[1, 3], &dev);
        assert_eq!(a.pairwise_distance(&b, 0.0, 0.0).to_vec(), [2.0]);
        assert_eq!(a.pairwise_distance(&b, f32::NEG_INFINITY, 0.5).to_vec(), [0.5]);
        // An `eps` whose square is no `f32`.
        let zero = Tensor::zeros(&[1, 3], &dev);
        assert_eq!(a.cosine_similarity(&zero, 1, 1e-30).to_vec(), [0.0]);
        let norm = LayerNorm::without_bias(6, &dev);
        fx.layer("layer_norm_no_bias", &norm, |m, x| m.forward(&x[0]));
        close(
            "sinusoids",
            &nn::sinusoids(7, 6, 10_000.0, &dev),
            fx.get("sinusoids.y"),
        );
    }
}

#[test]
fn attention_options() {
    let o = AttentionOptions::default();
    let top_left = AttentionOptions {
        alignment: CausalAlignment::TopLeft,
        ..AttentionOptions::causal()
    };
    let cases: &[(&str, AttentionOptions)] = &[
        (
            "softcap",
            AttentionOptions {
                softcap: Some(0.5),
                ..o
            },
        ),
        (
            "window",
            AttentionOptions {
                window: Some(3),
                ..o
            },
        ),
        (
            "window_causal",
            AttentionOptions {
                window: Some(2),
                softcap: Some(2.0),
                causal: true,
                ..o
            },
        ),
        ("top_left", top_left),
        (
            "top_left_window",
            AttentionOptions {
                window: Some(2),
                ..top_left
            },
        ),
    ];
    for dev in devices() {
        let fx = Fixtures::new(&dev);
        for (name, o) in cases {
            fx.check(name, &[], |x| {
                nn::attention_with(&x[0], &x[1], &x[2], None, o)
            });
        }
        let lengths = [6, 4, 5];
        let cache = BatchCache {
            lengths: &lengths,
            pages: None,
        };
        let causal = AttentionOptions::causal();
        let windowed = AttentionOptions {
            window: Some(3),
            ..causal
        };
        for (name, o) in [("cached", causal), ("cached_window", windowed)] {
            fx.check(name, &[], |x| {
                nn::attention_cached(&x[0], &x[1], &x[2], &cache, &o)
            });
        }

        // The same contents in pages of 4, stored out of order, give the same result.
        let x = fx.inputs("cached");
        let paged = |t: &Tensor| {
            // Pool pages 0..6; sequence b owns the pair `pages[b]`.
            let split = t.reshape(&[3, 2, 2, 4, 4]).permute(&[0, 2, 1, 3, 4]);
            let pool = split.reshape(&[6, 2, 4, 4]);
            pool.index_select(0, &[1, 5, 3, 0, 2, 4])
        };
        // Page `p` of the pool holds the old page `[1, 5, 3, 0, 2, 4][p]`.
        let pages = [vec![3, 0], vec![4, 2], vec![5, 1]];
        let cache_in_pages = BatchCache {
            lengths: &lengths,
            pages: Some(&pages),
        };
        let y = nn::attention_cached(
            &x[0],
            &paged(&x[1]),
            &paged(&x[2]),
            &cache_in_pages,
            &causal,
        );
        close("paged cache", &y, fx.get("cached.y"));
    }
}

fn config(size: usize, heads: usize) -> TransformerConfig {
    TransformerConfig::new(size, heads, 1, 12)
}

#[test]
fn multi_head_attention() {
    let padding = [[1, 1, 1, 1, 1], [1, 1, 1, 0, 0]].concat();
    for dev in devices() {
        let fx = Fixtures::new(&dev);
        let mut rng = Rng::new(0);
        let padding = Tensor::from_i32(padding.clone(), &[2, 5], &dev);
        let upper = nn::autoregressive_mask(5, &dev);
        let masks = Masks {
            padding: Some(&padding),
            attention: Some(&upper),
        };
        let mha = MultiHeadAttention::new(8, 2, &mut rng, &dev);
        fx.layer("mha", &mha, |m, x| m.attend(&x[0], &x[0], &x[0], masks));
        let x = fx.get("mha.x0");
        let (y, weights) = mha.attend_with_weights(x, x, x, masks);
        close("mha with weights", &y, fx.get("mha.y"));
        close("mha weights", &weights, fx.get("mha.weights"));

        let cross = MultiHeadAttention::with_sizes(8, 6, 4, 4, 2, true, &mut rng, &dev);
        let only_padding = Masks {
            padding: Some(&padding),
            attention: None,
        };
        fx.layer("cross", &cross, |m, x| {
            m.attend(&x[0], &x[1], &x[1], only_padding)
        });
        let mut cache = nn::CrossCache::default();
        let x = fx.get("cross.x0");
        let context = fx.get("cross.x1");
        for _ in 0..2 {
            let y = cross.cross(x, context, &mut cache, only_padding);
            close("cross with a cache", &y, fx.get("cross.y"));
        }
    }
}

#[test]
fn transformer_layers() {
    let padding = [[1, 1, 1, 1, 1], [1, 1, 1, 0, 0]].concat();
    for dev in devices() {
        let fx = Fixtures::new(&dev);
        let mut rng = Rng::new(0);
        let padding = Tensor::from_i32(padding.clone(), &[2, 5], &dev);
        let masks = Masks {
            padding: Some(&padding),
            attention: None,
        };
        for (case, first, activation) in [
            ("encoder_after", false, Activation::Gelu),
            ("encoder_first", true, Activation::Relu),
        ] {
            let mut c = config(8, 2);
            (c.norm_first, c.activation) = (first, activation);
            let layer = TransformerEncoderLayer::new(&c, &mut rng, &dev);
            fx.layer(case, &layer, |m, x| m.forward_masked(&x[0], masks));
        }
        let causal = nn::autoregressive_mask(4, &dev);
        let masks = nn::DecoderMasks {
            target: Masks {
                padding: None,
                attention: Some(&causal),
            },
            memory: masks,
        };
        for (case, first) in [("decoder_after", false), ("decoder_first", true)] {
            let mut c = config(8, 2);
            c.norm_first = first;
            let layer = TransformerDecoderLayer::new(&c, &mut rng, &dev);
            fx.layer(case, &layer, |m, x| m.decode(&x[0], &x[1], masks));
        }
    }
}

/// Generating step by step gives what one causal pass over the whole sequence does.
#[test]
fn transformer_steps() {
    for dev in devices() {
        let mut rng = Rng::new(3);
        let mut c = config(8, 2);
        c.layers = 2;
        let x = Tensor::randn(&[2, 6, 8], &mut rng, &dev);
        let memory = Tensor::randn(&[2, 3, 8], &mut rng, &dev);
        let causal = nn::autoregressive_mask(6, &dev);
        let own = Masks {
            padding: None,
            attention: Some(&causal),
        };
        for (first, quiet) in [(false, false), (true, false), (true, true)] {
            (c.norm_first, c.quiet_softmax) = (first, quiet);
            let encoder = TransformerEncoder::new(&c, &mut rng, &dev);
            let decoder = TransformerDecoder::new(&c, &mut rng, &dev);
            nn::Init::Normal {
                mean: 0.0,
                std: 0.4,
            }
            .apply_to(&encoder.params(), &mut rng);
            let whole = encoder.forward_masked(&x, own);
            let masks = nn::DecoderMasks {
                target: own,
                memory: Masks::default(),
            };
            let decoded = decoder.decode(&x, &memory, masks);
            let (mut a, mut b) = (encoder.cache(), decoder.cache());
            let (mut ys, mut zs) = (Vec::new(), Vec::new());
            // A prompt of three positions, then one at a time.
            for (start, len) in [(0, 3), (3, 1), (4, 1), (5, 1)] {
                let part = x.narrow(1, start, len);
                ys.push(encoder.step(&part, &mut a));
                zs.push(decoder.step(&part, &memory, Masks::default(), &mut b));
            }
            let joined = |v: &[Tensor]| Tensor::cat(&v.iter().collect::<Vec<_>>(), 1);
            close("encoder steps", &joined(&ys), &whole);
            close("decoder steps", &joined(&zs), &decoded);
        }
    }
}

#[test]
fn recurrent_layers() {
    for dev in devices() {
        let fx = Fixtures::new(&dev);
        let mut rng = Rng::new(0);
        let gru = Gru::new(3, 4, 2, true, &mut rng, &dev);
        fx.layer("gru", &gru, |m, x| {
            let (y, h) = m.run(&x[0], Some(&x[1]));
            close("gru states", &h, fx.get("gru.last"));
            y
        });
        let rnn = Rnn::new(3, 4, 2, true, &mut rng, &dev);
        fx.layer("rnn", &rnn, |m, x| {
            let (y, h) = m.run(&x[0], Some(&x[1]));
            close("rnn states", &h, fx.get("rnn.last"));
            y
        });
        let lstm = Lstm::new(3, 4, 2, true, &mut rng, &dev);
        fx.layer("lstm", &lstm, |m, x| {
            let (y, h, c) = m.run_from(&x[0], Some((&x[1], &x[2])));
            close("lstm states", &h, fx.get("lstm.last"));
            close("lstm cells", &c, fx.get("lstm.cell"));
            y
        });

        let mut rnn = Rnn::new(3, 4, 1, false, &mut rng, &dev);
        (rnn.reverse, rnn.activation, rnn.clip) = (true, Activation::Elu(1.0), Some(0.4));
        fx.layer("rnn_custom", &rnn, |m, x| m.forward(&x[0]));
        // PyTorch's hard sigmoid.
        let gate = Activation::HardSigmoid {
            alpha: 1.0 / 6.0,
            beta: 0.5,
        };
        let mut gru = Gru::new(3, 4, 1, false, &mut rng, &dev);
        (gru.reset_after, gru.gate_activation) = (false, gate);
        (gru.activation, gru.clip) = (Activation::Softsign, Some(0.3));
        fx.layer("gru_custom", &gru, |m, x| m.forward(&x[0]));
        for (case, input_forget) in [("lstm_custom", false), ("lstm_input_forget", true)] {
            let mut lstm = Lstm::new(3, 4, 1, false, &mut rng, &dev);
            lstm.options = CellOptions {
                gate,
                cell: Activation::Softsign,
                hidden: Activation::Elu(1.0),
                clip: Some(0.5),
                input_forget,
            };
            fx.layer(case, &lstm, |m, x| m.forward(&x[0]));
        }
    }
}

#[test]
fn lora_and_reparameterization() {
    for dev in devices() {
        let fx = Fixtures::new(&dev);
        let mut rng = Rng::new(0);

        let mut conv = Conv::new(3, 4, &[3, 3], 1, true, &mut rng, &dev);
        conv.add_lora(2, 3.0, &mut rng);
        for (_, p) in conv.params().iter().take(2) {
            p.set_require_grad(false);
        }
        fx.layer("lora_conv", &conv, |m, x| m.forward(&x[0]));
        let x = fx.get("lora_conv.x0");
        conv.merge_lora();
        assert_eq!(conv.params().len(), 2);
        close("merged conv", &conv.forward(x), fx.get("lora_conv.y"));

        let mut emb = Embedding::new(7, 5, &mut rng, &dev);
        emb.add_lora(2, 1.0, &mut rng);
        emb.weight.set_require_grad(false);
        fx.load("lora_embedding", &emb.params());
        let ids = [1, 3, 3, 6];
        let y = emb.forward(&ids);
        close("lora embedding", &y, fx.get("lora_embedding.y"));
        let grads = (&y * fx.get("lora_embedding.w")).sum().backward();
        for (name, p) in emb.params().iter().skip(1) {
            let want = fx.get(&format!("lora_embedding.d.{name}"));
            close(name, grads.get(&p.get()).unwrap(), want);
        }
        let ids = Tensor::from_i32(ids.map(|i| i as i32).to_vec(), &[4], &dev);
        close("lora lookup", &emb.lookup(&ids), fx.get("lora_embedding.y"));
        emb.merge_lora();
        close(
            "merged embedding",
            &emb.lookup(&ids),
            fx.get("lora_embedding.y"),
        );

        let linear = Linear::new(5, 3, true, &mut rng, &dev);
        let model = Reparameterized::new(linear, &ParamGroup::names(&["weight"]), |w| {
            let norm = w.square().sum_axis(1).sqrt();
            Reparameterization::new(vec![("g", norm.clone()), ("v", w / &norm)], |s| {
                &(&s[1] / &s[1].square().sum_axis(1).sqrt()) * &s[0]
            })
        });
        assert_eq!(names(&model.params()), ["weight.g", "weight.v", "bias"]);
        fx.layer("weight_norm", &model, |m, x| m.forward(&x[0]));
        let linear = model.into_inner();
        let x = fx.get("weight_norm.x0");
        close("materialized", &linear.forward(x), fx.get("weight_norm.y"));
        assert!(linear.weight.get().is_leaf());
    }
}

/// A model with every kind of child.
struct Net {
    embed: Embedding,
    blocks: Vec<Linear>,
    norm: BatchNorm,
    drop: Dropout,
    extra: Option<Linear>,
    scale: Param,
}

impl Net {
    fn new(rng: &mut Rng, dev: &Device) -> Net {
        Net {
            embed: Embedding::new(10, 4, rng, dev),
            blocks: vec![
                Linear::new(4, 4, true, rng, dev),
                Linear::new(4, 4, true, rng, dev),
            ],
            norm: BatchNorm::new(4, dev),
            drop: Dropout::new(0.5, rng),
            extra: None,
            scale: Param::new(&Tensor::ones(&[4], dev)),
        }
    }
}

impl Module for Net {
    fn forward(&self, x: &Tensor) -> Tensor {
        let x = self.embed.lookup(x);
        let x = self.blocks.iter().fold(x, |x, l| l.forward(&x));
        let x = self.drop.forward(&self.norm.forward(&x));
        &x * &self.scale.get()
    }
    forja::submodules!(embed, blocks, norm, drop, extra, scale);
}

#[test]
fn modules() {
    let devs = devices();
    for dev in &devs {
        let mut rng = Rng::new(1);
        let mut net = Net::new(&mut rng, dev);
        assert_eq!(net.num_params(), 40 + 2 * 20 + 16 + 4);
        assert_eq!(net.params()[1].0, "blocks.0.weight");
        assert_eq!(net.devices().len(), 1);
        let summary = net.summary();
        for part in [
            "Net [100]",
            "  blocks.1: Linear [20]",
            "  drop: Dropout(p=0.5) [0]",
        ] {
            assert!(summary.contains(part), "{part} not in\n{summary}");
        }
        let mut paths = Vec::new();
        net.visit(&mut |path, m| paths.push(format!("{path} {}", m.kind())));
        assert_eq!(paths[0], " Net");
        assert!(paths.contains(&"blocks.1 Linear".to_string()));

        let ids = Tensor::from_i32(vec![1, 2, 3, 4], &[4], dev);
        net.eval();
        assert!(!net.norm.training && !net.drop.training);
        close("evaluation repeats", &net.forward(&ids), &net.forward(&ids));
        net.train();
        assert!(net.norm.training && net.drop.training);

        // Frozen parameters get no gradient and keep their flag through every change.
        net.freeze();
        net.unfreeze_group(&ParamGroup::glob("blocks.1.*"));
        let trained: Vec<String> = net
            .params()
            .into_iter()
            .filter(|(_, p)| p.requires_grad())
            .map(|(n, _)| n)
            .collect();
        assert_eq!(trained, ["blocks.1.weight", "blocks.1.bias"]);
        let grads = net.forward(&ids).sum().backward();
        for (name, p) in net.params() {
            assert_eq!(
                grads.get(&p.get()).is_some(),
                trained.contains(&name),
                "{name}"
            );
        }
        let w = &net.blocks[0].weight;
        w.set(&w.get());
        assert!(!w.requires_grad() && !w.get().is_tracked());
        net.unfreeze();
        assert!(net.params().iter().all(|(_, p)| p.requires_grad()));

        // Moving and copying.
        let other = Net::new(&mut Rng::new(7), &Device::cpu());
        net.eval();
        let mut copy = Net::new(&mut Rng::new(9), dev);
        copy.eval();
        copy.copy_params_from(&net);
        close("copied", &copy.forward(&ids), &net.forward(&ids));
        other.to_device(dev);
        assert_eq!(
            format!("{:?}", other.devices()),
            format!("{:?}", net.devices())
        );
        let grads = other.forward(&ids).sum().backward();
        assert!(grads.get(&other.scale.get()).is_some());
    }
}

#[test]
fn lora_by_name() {
    for dev in devices() {
        let mut rng = Rng::new(2);
        let mut net = Net::new(&mut rng, &dev);
        net.eval();
        let ids = Tensor::from_i32(vec![1, 2, 3, 4], &[4], &dev);
        let before = net.forward(&ids);
        let mut config = LoraConfig::new(2, 4.0);
        config.target =
            ParamGroup::glob("blocks.*.weight").or(ParamGroup::names(&["embed.weight"]));
        assert_eq!(nn::apply_lora(&mut net, &config, &mut rng), 3);
        close("adapters start at zero", &net.forward(&ids), &before);
        let adapters = nn::lora_params(net.params());
        assert_eq!(adapters.len(), 6, "{:?}", names(&adapters));
        for (name, p) in net.params() {
            let adapter = adapters.iter().any(|(n, _)| *n == name);
            assert_eq!(p.requires_grad(), adapter, "{name}");
        }
        for (_, p) in &adapters {
            p.set(&Tensor::randn(p.get().shape(), &mut rng, &dev));
        }
        let adapted = net.forward(&ids);
        assert!(
            adapted
                .check_close(&before, Tolerance::absolute(1e-2))
                .is_err()
        );
        nn::merge_lora(&mut net);
        assert!(nn::lora_params(net.params()).is_empty());
        close("merged", &net.forward(&ids), &adapted);

        // QLoRA: the adapted weights are quantized first; the standard deviation is that asked.
        let mut linear = Linear::new(64, 64, false, &mut rng, &dev);
        let mut config = LoraConfig::new(8, 8.0);
        (config.quantize, config.std) = (Some(DType::Q4_0), Some(0.01));
        assert_eq!(nn::apply_lora(&mut linear, &config, &mut rng), 1);
        assert_eq!(linear.weight.get().dtype(), DType::Q4_0);
        let a = linear.lora.as_ref().unwrap().a.get().to_vec();
        let std = (a.iter().map(|x| x * x).sum::<f32>() / a.len() as f32).sqrt();
        assert!((0.007..0.013).contains(&std), "std {std}");
    }
}

fn moments(x: &[f32]) -> (f64, f64) {
    let n = x.len() as f64;
    let mean = x.iter().map(|&v| f64::from(v)).sum::<f64>() / n;
    let var = x
        .iter()
        .map(|&v| (f64::from(v) - mean).powi(2))
        .sum::<f64>()
        / n;
    (mean, var.sqrt())
}

#[test]
fn initializer_distributions() {
    let mut rng = Rng::new(5);
    // fan_in = 200 * 3, fan_out = 100 * 3.
    let shape = [100, 200, 3];
    assert_eq!(nn::fans(&shape), (600, 300));
    let mut check = |init: Init, mean: f64, std: f64, limit: Option<(f32, f32)>| {
        let x = init.tensor(&shape, &mut rng, &Device::cpu()).to_vec();
        let (m, s) = moments(&x);
        assert!(
            (m - mean).abs() < 0.02 * std + 1e-7,
            "{init:?}: mean {m}, want {mean}"
        );
        assert!(
            (s - std).abs() < 0.02 * std + 1e-7,
            "{init:?}: std {s}, want {std}"
        );
        if let Some((lo, hi)) = limit {
            let (min, max) = x
                .iter()
                .fold((f32::MAX, f32::MIN), |(a, b), &v| (a.min(v), b.max(v)));
            assert!(min >= lo && max <= hi, "{init:?}: [{min}, {max}]");
            // A uniform distribution reaches its bounds; this catches a shrunk one.
            assert!(
                max - min > 0.99 * (hi - lo),
                "{init:?}: only [{min}, {max}]"
            );
        }
    };
    check(Init::Constant(2.5), 2.5, 0.0, None);
    check(Init::Zeros, 0.0, 0.0, None);
    check(Init::Ones, 1.0, 0.0, None);
    let sqrt = f64::sqrt;
    check(
        Init::Uniform {
            min: -1.0,
            max: 3.0,
        },
        1.0,
        4.0 / sqrt(12.0),
        Some((-1.0, 3.0)),
    );
    check(
        Init::Normal {
            mean: 1.0,
            std: 2.0,
        },
        1.0,
        2.0,
        None,
    );
    for (out, fan) in [(false, 600.0), (true, 300.0)] {
        let std = 1.5 / sqrt(fan);
        let a = (sqrt(3.0) * std) as f32;
        let init = Init::KaimingUniform {
            gain: 1.5,
            fan_out_only: out,
        };
        check(init, 0.0, std, Some((-a, a)));
        let init = Init::KaimingNormal {
            gain: 1.5,
            fan_out_only: out,
        };
        check(init, 0.0, std, None);
    }
    let std = 2.0 * sqrt(2.0 / 900.0);
    let a = (sqrt(3.0) * std) as f32;
    check(Init::XavierUniform { gain: 2.0 }, 0.0, std, Some((-a, a)));
    check(Init::XavierNormal { gain: 2.0 }, 0.0, std, None);
    // Normal cut at two deviations: the variance is 0.773741 of the uncut one.
    let cut = |min, max| Init::TruncatedNormal {
        mean: 0.0,
        std: 1.0,
        min,
        max,
    };
    check(cut(-2.0, 2.0), 0.0, sqrt(0.773741), Some((-2.0, 2.0)));
    // A narrow interval, off centre, takes the other sampling method: E and std of N(0,1) in
    // [0.5, 1.5].
    check(cut(0.5, 1.5), 0.920_657, 0.278_00, Some((0.5, 1.5)));

    for (rows, cols) in [(16, 48), (48, 16), (32, 32)] {
        let x = Init::Orthogonal { gain: 3.0 }.tensor(&[rows, cols], &mut rng, &Device::cpu());
        let gram = if rows <= cols {
            x.matmul_t(&x)
        } else {
            x.transpose(0, 1).matmul(&x)
        };
        let n = rows.min(cols);
        let want = Tensor::eye(n, &Device::cpu()) * 9.0;
        gram.assert_close(&want.to_dtype(DType::F32), Tolerance::absolute(1e-4));
    }

    // Applying to a model draws the matrices and leaves vectors and types alone.
    let linear = Linear::new(8, 8, true, &mut rng, &Device::cpu());
    let bias = linear.bias.as_ref().unwrap().get().to_vec();
    linear.weight.convert(DType::F16);
    Init::Ones.apply_to(&linear.params(), &mut rng);
    assert_eq!(linear.weight.get().dtype(), DType::F16);
    assert_eq!(linear.weight.get().to_vec(), vec![1.0; 64]);
    assert_eq!(linear.bias.unwrap().get().to_vec(), bias);
}

/// What a resumed training needs of a layer that draws numbers.
#[test]
fn random_layers_repeat_from_their_state() {
    let mut rng = Rng::new(12);
    let x = Tensor::full(-1.0, &[8, 8], &Device::cpu());
    let layers: [Box<dyn Module>; 3] = [
        Box::new(GaussianNoise::new(0.5, &mut rng)),
        Box::new(Dropout::new(0.25, &mut rng)),
        Box::new(RRelu::new(0.1, 0.3, &mut rng)),
    ];
    for layer in &layers {
        let own = layer.rng().expect("a generator");
        let state = own.lock().unwrap().state();
        let first = layer.forward(&x).to_vec();
        assert_ne!(first, layer.forward(&x).to_vec(), "{}", layer.kind());
        *own.lock().unwrap() = Rng::new(state);
        assert_eq!(first, layer.forward(&x).to_vec(), "{}", layer.kind());
    }
}

#[test]
fn random_layers() {
    for dev in devices() {
        let mut rng = Rng::new(11);
        let x = Tensor::full(-1.0, &[100, 100], &dev);

        let mut noise = GaussianNoise::new(0.5, &mut rng);
        let (m, s) = moments(&noise.forward(&x).to_vec());
        assert!((m + 1.0).abs() < 0.02 && (s - 0.5).abs() < 0.02, "{m} {s}");
        noise.set_training(false);
        close("no noise", &noise.forward(&x), &x);

        let mut drop = Dropout::new(0.25, &mut rng);
        let y = drop.forward(&x).to_vec();
        let zeros = y.iter().filter(|&&v| v == 0.0).count() as f64 / y.len() as f64;
        assert!((zeros - 0.25).abs() < 0.02, "{zeros}");
        drop.set_training(false);
        close("no dropout", &drop.forward(&x), &x);

        let mut rrelu = RRelu::new(0.1, 0.3, &mut rng);
        let tracked = x.requires_grad();
        let y = rrelu.forward(&tracked);
        let grad = y.sum().backward().get(&tracked).unwrap().to_vec();
        let (m, s) = moments(&y.to_vec());
        assert!((m + 0.2).abs() < 0.005 && (s - 0.2 / 12f64.sqrt()).abs() < 0.005);
        // The slope that scaled a value is its gradient.
        assert!(
            grad.iter()
                .zip(y.to_vec())
                .all(|(g, y)| (g + y).abs() < 1e-6)
        );
        rrelu.set_training(false);
        close(
            "mean slope",
            &rrelu.forward(&x),
            &Tensor::full(-0.2, &[100, 100], &dev),
        );
    }
}

#[test]
fn small_layers() {
    for dev in devices() {
        let mut rng = Rng::new(4);
        let x = Tensor::randn(&[2, 3, 4], &mut rng, &dev);

        let swiglu = SwiGlu::new(4, 6, false, &mut rng, &dev);
        let want = &swiglu.linear_inner.forward(&x).silu() * &swiglu.linear_outer.forward(&x);
        close("swiglu", &swiglu.forward(&x), &want);
        assert_eq!(swiglu.num_params(), 48);

        let mut norm = Normalization::new(NormKind::Instance, 3, &dev);
        close(
            "instance norm",
            &norm.forward(&x),
            &x.normalize(&[-1], 1e-5),
        );
        norm = Normalization::new(NormKind::Batch, 3, &dev);
        norm.set_training(false);
        close(
            "batch norm at rest",
            &norm.forward(&x),
            &(&x * (1.0 / 1.000_01f32.sqrt())),
        );
        assert_eq!(norm.params().len(), 4);

        let pos = PositionalEncoding::new(16, 4, &dev);
        let parts = [
            pos.forward(&x.narrow(1, 0, 1)),
            pos.forward_at(&x.narrow(1, 1, 2), 1),
        ];
        close(
            "positions by steps",
            &Tensor::cat(&parts.iter().collect::<Vec<_>>(), 1),
            &pos.forward(&x),
        );

        let deform = DeformConv2d::new(2, 3, [3, 3], 1, true, &mut rng, &dev);
        let image = Tensor::randn(&[1, 2, 5, 5], &mut rng, &dev);
        let offset = Tensor::zeros(&[1, 18, 3, 3], &dev);
        let plain = image.conv(&deform.weight.get(), &ConvOptions::default());
        let bias = deform.bias.as_ref().unwrap().get().reshape(&[3, 1, 1]);
        close(
            "deform conv without offsets",
            &deform.forward(&image, &offset, None),
            &(&plain + &bias),
        );

        // "Same" padding: PyTorch's split for stride 1, and ceil(size / stride) for any stride.
        let o = ConvOptions::default().dilation(&[2]).same(&[9], &[4]);
        assert_eq!(o.padding, [(3, 3)]);
        let o = ConvOptions::default().same(&[5, 6], &[2, 3]);
        assert_eq!(o.padding, [(0, 1), (1, 1)]);
        for (size, stride, kernel) in [(10, 3, 3), (7, 2, 4), (5, 4, 2), (1, 3, 1)] {
            let o = ConvOptions::default()
                .stride(&[stride])
                .same(&[size], &[kernel]);
            let x = Tensor::zeros(&[1, 1, size], &dev);
            let w = Tensor::zeros(&[1, 1, kernel], &dev);
            assert_eq!(
                x.conv(&w, &o).shape()[2],
                size.div_ceil(stride),
                "{size} {stride}"
            );
        }

        let sequences = [vec![5, 6, 7], vec![8], vec![]];
        let (tokens, mask) = nn::padding_mask(&sequences, 9, SeqLength::Longest, &dev);
        assert_eq!(tokens.to_vec_i32(), [5, 6, 7, 8, 9, 9, 9, 9, 9]);
        assert_eq!(mask.to_vec_i32(), [1, 1, 1, 1, 0, 0, 0, 0, 0]);
        let (tokens, _) = nn::padding_mask(&sequences, 0, SeqLength::Max(2), &dev);
        assert_eq!(tokens.to_vec_i32(), [5, 6, 8, 0, 0, 0]);
        let (tokens, _) = nn::padding_mask(&sequences, 0, SeqLength::Fixed(4), &dev);
        assert_eq!(tokens.shape(), [3, 4]);

        // A query that sees nothing gets zeros, not NaN.
        let q = Tensor::randn(&[1, 1, 2, 4], &mut rng, &dev);
        let hidden = Tensor::from_i32(vec![0, 0, 1, 0], &[2, 2], &dev).to_dtype(DType::Bool);
        let kv = q.narrow(2, 0, 2);
        let y = nn::attention_with(&q, &kv, &kv, Some(&hidden), &AttentionOptions::default());
        assert_eq!(y.narrow(2, 0, 1).to_vec(), vec![0.0; 4]);
    }
}

#[test]
fn configurations() {
    let mut c = TransformerConfig::new(64, 4, 2, 256);
    assert_eq!(c.activation, Activation::Gelu);
    (c.activation, c.dropout) = (
        Activation::Threshold {
            threshold: 0.5,
            value: -1.0,
        },
        0.1,
    );
    let text = c.to_json();
    assert!(text.contains("\"dropout\": 0.1"), "{text}");
    assert_eq!(TransformerConfig::from_json(&text).unwrap(), c);
    let short = r#"{"size": 8, "heads": 2, "layers": 1, "feed_forward": 16}"#;
    let short = TransformerConfig::from_json(short).unwrap();
    assert_eq!(short, TransformerConfig::new(8, 2, 1, 16));
    for bad in [
        r#"{"size": 8}"#,
        r#"{"size": 8, "heads": 2, "layers": 1, "feed_forward": 16, "typo": 1}"#,
        r#"{"size": -8, "heads": 2, "layers": 1, "feed_forward": 16}"#,
        "not json",
    ] {
        assert!(TransformerConfig::from_json(bad).is_err(), "{bad}");
    }

    forja::config! {
        struct Outer {
            inner: TransformerConfig,
            inits: Vec<Init>,
            activations: Vec<Activation>,
            clip: Option<f32> = None,
        }
    }
    let outer = Outer::new(
        short,
        vec![
            Init::Zeros,
            Init::Constant(0.5),
            Init::KaimingUniform {
                gain: 0.25,
                fan_out_only: true,
            },
        ],
        vec![
            Activation::Glu(-1),
            Activation::LeakyRelu(0.2),
            Activation::Selu,
        ],
    );
    #[cfg(all(feature = "std", not(target_arch = "wasm32")))]
    {
        let path = std::env::temp_dir().join(format!("forja-config-{}.json", std::process::id()));
        outer.save(&path).unwrap();
        assert_eq!(Outer::load(&path).unwrap(), outer);
        std::fs::remove_file(&path).unwrap();
    }
    assert_eq!(Outer::from_json(&outer.to_json()).unwrap(), outer);
}
