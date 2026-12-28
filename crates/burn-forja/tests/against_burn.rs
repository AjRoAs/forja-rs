//! What docs/PARIDAD-BURN.md calls equal or equivalent, run in both libraries: Burn on its CPU
//! backend and forja on its own API, with the same data and weights. Options are written out where
//! the defaults differ, and the comments say so.

use burn::nn;
use burn::optim::{self as bo, GradientsParams};
use burn::tensor::{self as bt, Bool, Device, Int, TensorData, activation as ba, module as bm};
use forja::loss::{self as fl, Reduction as R};
use forja::nn::{self as fnn, Activation, Module as _, Param};
use forja::optim::{self as fo, Schedule};
use forja::{ConvOptions, PoolOptions, Rng, Tensor};

type B<const D: usize> = bt::Tensor<D>;
type Red = nn::loss::Reduction;

fn here() -> forja::Device {
    let id = std::env::var("FORJA_TEST_DEVICES").unwrap_or("cpu".into());
    forja::Device::open(id.split(',').next().unwrap()).unwrap()
}

/// Numbers in `[-2, 2]` without ties, different for each seed.
fn noise(n: usize, seed: u64) -> Vec<f32> {
    let mut rng = Rng::new(seed);
    (0..n).map(|_| (rng.next_u64() >> 40) as f32 / (1u64 << 22) as f32 - 2.0).collect()
}

struct Pair {
    burn: Device,
    forja: forja::Device,
    wrong: Vec<String>,
    done: usize,
}

impl Pair {
    fn new() -> Pair {
        Pair { burn: Device::flex().autodiff(), forja: here(), wrong: Vec::new(), done: 0 }
    }
    fn b<const D: usize>(&self, v: &[f32], shape: [usize; D]) -> B<D> {
        B::from_data(TensorData::new(v.to_vec(), shape), &self.burn)
    }
    fn f(&self, v: &[f32], shape: &[usize]) -> Tensor {
        Tensor::from_vec(v.to_vec(), shape, &self.forja)
    }
    fn ints<const D: usize>(&self, v: &[i32], shape: [usize; D]) -> (bt::Tensor<D, Int>, Tensor) {
        let b = bt::Tensor::<D, Int>::from_data(TensorData::new(v.to_vec(), shape), &self.burn);
        (b, Tensor::from_i32(v.to_vec(), &shape, &self.forja))
    }
    /// A parameter of Burn as one of forja.
    fn p<const D: usize>(&self, b: &B<D>) -> Param {
        Param::new(&self.f(&values(b), &b.dims()))
    }
    /// The weight of a linear layer: Burn keeps `[input, output]`.
    fn linear(&self, b: &nn::Linear, f: &mut forja::nn::Linear) {
        f.weight = Param::new(&self.f(&values(&b.weight.val()), &b.weight.val().dims()).transpose(0, 1));
        f.bias = b.bias.as_ref().map(|b| self.p(&b.val()));
    }
    fn close(&mut self, name: &str, got: &Tensor, want: &[f32], shape: &[usize], tolerance: f32) {
        self.done += 1;
        if got.shape() != shape {
            return self.wrong.push(format!("{name}: shape {:?} and {shape:?} in Burn", got.shape()));
        }
        let got = got.to_vec();
        for (i, (g, w)) in got.iter().zip(want).enumerate() {
            let same = g == w || (g.is_nan() && w.is_nan()) || (g - w).abs() <= tolerance * w.abs().max(1.0);
            if !same {
                return self.wrong.push(format!("{name}: {g} and {w} in Burn, at {i}"));
            }
        }
    }
    fn same<const D: usize>(&mut self, name: &str, got: &Tensor, want: &B<D>, tolerance: f32) {
        self.close(name, got, &values(want), &want.dims(), tolerance);
    }
    /// A function of one tensor and the gradient of a weighted sum of its result.
    fn grad<const D: usize, const E: usize>(
        &mut self,
        name: &str,
        data: &[f32],
        shape: [usize; D],
        burn: impl Fn(B<D>) -> B<E>,
        forja: impl Fn(&Tensor) -> Tensor,
        tolerance: f32,
    ) {
        let x = self.b(data, shape).require_grad();
        let y = burn(x.clone());
        let z = self.f(data, &shape).requires_grad();
        let w = forja(&z);
        self.same(name, &w, &y, tolerance);
        let dims = y.dims();
        let seed = noise(dims.iter().product(), 99);
        if w.shape() != dims {
            return;
        }
        let g = x.grad(&(y * self.b(&seed, dims)).sum().backward()).expect("a gradient");
        let h = w.backward_with(&self.f(&seed, &dims));
        let h = h.get(&z).expect("a gradient").clone();
        self.same(&format!("gradient of {name}"), &h, &g, 4.0 * tolerance);
    }
    fn end(self) {
        assert!(self.wrong.is_empty(), "{} of {} differ:\n{}", self.wrong.len(), self.done, self.wrong.join("\n"));
        println!("{} comparisons", self.done);
    }
}

fn values<const D: usize>(t: &B<D>) -> Vec<f32> {
    t.clone().into_data().try_into_vec::<f32>().unwrap()
}

#[test]
fn activations() {
    let mut p = Pair::new();
    // No number on a kink: there each library picks a side.
    let mut x = noise(60, 1);
    x.extend([-40.0, -7.5, 7.25, 40.0]);
    let s = [4, 16];
    macro_rules! act {
        ($name:literal, $b:expr, $f:expr) => {
            p.grad($name, &x, s, $b, $f, 2e-5)
        };
    }
    act!("relu", ba::relu, |x| x.relu());
    act!("leaky_relu", |x| ba::leaky_relu(x, 0.1), |x| x.leaky_relu(0.1));
    act!("elu", |x| ba::elu(x, 1.5), |x| x.elu(1.5));
    act!("celu", |x| ba::celu(x, 1.5), |x| x.celu(1.5));
    act!("selu", ba::selu, |x| x.selu());
    act!("gelu", ba::gelu, |x| x.gelu_erf());
    act!("gelu_approximate", ba::gelu_approximate, |x| x.gelu());
    act!("sigmoid", ba::sigmoid, |x| x.sigmoid());
    act!("log_sigmoid", ba::log_sigmoid, |x| x.log_sigmoid());
    act!("hard_sigmoid", |x| ba::hard_sigmoid(x, 0.2, 0.5), |x| x.hard_sigmoid(0.2, 0.5));
    act!("hard_swish", ba::hard_swish, |x| x.hard_swish());
    act!("mish", ba::mish, |x| x.mish());
    act!("silu", ba::silu, |x| x.silu());
    act!("softplus", |x| ba::softplus(x, 2.0), |x| x.softplus_with(2.0, 20.0));
    act!("softsign", ba::softsign, |x| x.softsign());
    act!("tanhshrink", ba::tanhshrink, |x| x.tanhshrink());
    act!("shrink", |x| ba::shrink(x, 0.5, 0.2), |x| x.shrink(0.5, 0.2));
    act!("hard_shrink", |x| ba::hard_shrink(x, 0.5), |x| x.hard_shrink(0.5));
    act!("soft_shrink", |x| ba::soft_shrink(x, 0.5), |x| x.soft_shrink(0.5));
    act!("threshold", |x| ba::threshold(x, 0.3, -1.0), |x| x.threshold(0.3, -1.0));
    act!("thresholded_relu", |x| ba::thresholded_relu(x, 0.7), |x| x.thresholded_relu(0.7));
    act!("relu6", ba::relu6, |x| x.clamp(0.0, 6.0));
    act!("softmax", |x| ba::softmax(x, 1), |x| x.softmax(1));
    act!("softmin", |x| ba::softmin(x, 1), |x| x.softmin(1));
    act!("log_softmax", |x| ba::log_softmax(x, 1), |x| x.log_softmax(1));
    act!("quiet_softmax", |x| ba::quiet_softmax(x, 1), |x| x.quiet_softmax(1));
    act!("glu", |x| ba::glu(x, 1), |x| x.glu(1));
    let slope = noise(16, 2);
    let (sb, sf) = (p.b(&slope, [16]), p.f(&slope, &[16]));
    act!("prelu", |x| ba::prelu(x, sb.clone()), |x| x.prelu(&sf));
    p.end();
}

#[test]
fn a_nan_goes_through_the_activations() {
    let mut p = Pair::new();
    let x = [f32::NAN, 1.5, -1.5, f32::INFINITY, f32::NEG_INFINITY];
    let (b, f) = (p.b(&x, [5]), p.f(&x, &[5]));
    macro_rules! act {
        ($($name:ident $(($($c:expr),*))?),*) => { $(
            p.same(stringify!($name), &f.$name($($($c as f32),*)?), &ba::$name(b.clone() $($(, $c)*)?), 1e-6);
        )* };
    }
    act!(relu, leaky_relu(0.1), elu(1.0), celu(1.0), selu, sigmoid, mish, softsign, silu);
    act!(threshold(0.3, 7.0), thresholded_relu(0.7), hard_shrink(0.5), soft_shrink(0.5));
    p.end();
}

#[test]
fn convolutions() {
    let mut p = Pair::new();
    let x = noise(2 * 4 * 9 * 10, 3);
    let w = noise(6 * 2 * 3 * 2, 4);
    let bias = noise(6, 5);
    let (wb, wf) = (p.b(&w, [6, 2, 3, 2]), p.f(&w, &[6, 2, 3, 2]));
    let (bb, bf) = (p.b(&bias, [6]), p.f(&bias, &[1, 6, 1, 1]));
    let o = ConvOptions::default().stride(&[2, 1]).padding(&[1, 2]).dilation(&[1, 2]).groups(2);
    p.grad(
        "conv2d",
        &x,
        [2, 4, 9, 10],
        |x| bm::conv2d(x, wb.clone(), Some(bb.clone()), bt::ops::ConvOptions::new([2, 1], [1, 2], [1, 2], 2)),
        |x| &x.conv(&wf, &o) + &bf,
        1e-5,
    );
    let x1 = noise(2 * 4 * 21, 6);
    let w1 = noise(4 * 4 * 3, 7);
    let (wb, wf) = (p.b(&w1, [4, 4, 3]), p.f(&w1, &[4, 4, 3]));
    let o = ConvOptions::default().stride(&[2]).padding(&[1]).dilation(&[2]);
    p.grad(
        "conv1d",
        &x1,
        [2, 4, 21],
        |x| bm::conv1d(x, wb.clone(), None, bt::ops::ConvOptions::new([2], [1], [2], 1)),
        |x| x.conv(&wf, &o),
        1e-5,
    );
    let x3 = noise(2 * 5 * 6 * 7, 8);
    let w3 = noise(3 * 2 * 2 * 3 * 2, 9);
    let (wb, wf) = (p.b(&w3, [3, 2, 2, 3, 2]), p.f(&w3, &[3, 2, 2, 3, 2]));
    let o = ConvOptions::default().stride(&[1, 2, 1]).padding(&[1, 0, 1]);
    p.grad(
        "conv3d",
        &x3,
        [1, 2, 5, 6, 7],
        |x| bm::conv3d(x, wb.clone(), None, bt::ops::ConvOptions::new([1, 2, 1], [1, 0, 1], [1; 3], 1)),
        |x| x.conv(&wf, &o),
        1e-5,
    );
    let (wb, wf) = (p.b(&w, [4, 3, 3, 2]), p.f(&w, &[4, 3, 3, 2]));
    let o = ConvOptions::default().stride(&[2, 2]).padding(&[1, 0]).output_padding(&[1, 0]).groups(2);
    p.grad(
        "conv_transpose2d",
        &x,
        [2, 4, 9, 10],
        |x| {
            let o = bt::ops::ConvTransposeOptions::new([2, 2], [1, 0], [1, 0], [1, 1], 2);
            bm::conv_transpose2d(x, wb.clone(), None, o)
        },
        |x| x.conv_transpose(&wf, &o),
        1e-5,
    );
    p.end();
}

#[test]
fn pooling_and_resizing() {
    let mut p = Pair::new();
    let x = noise(2 * 3 * 8 * 11, 10);
    let s = [2, 3, 8, 11];
    use nn::pool::*;
    for (ceil, pad) in [(false, false), (false, true), (true, false), (true, true)] {
        let b = AvgPool2dConfig::new([3, 2])
            .with_strides([2, 3])
            .with_padding(nn::PaddingConfig2d::Explicit(1, 1, 1, 1))
            .with_ceil_mode(ceil)
            .with_count_include_pad(pad)
            .init();
        // `count_include_pad` is true in Burn unless told otherwise, and false in forja.
        let o = PoolOptions::new(&[3, 2]).stride(&[2, 3]).padding(&[1, 1]).ceil_mode(ceil).count_include_pad(pad);
        p.grad(&format!("avg_pool, ceil {ceil}, pad {pad}"), &x, s, |x| b.forward(x), |x| x.avg_pool(&o), 1e-5);
        if pad {
            let b = MaxPool2dConfig::new([3, 2])
                .with_strides([2, 3])
                .with_padding(nn::PaddingConfig2d::Explicit(1, 1, 1, 1))
                .with_ceil_mode(ceil)
                .init();
            p.grad(&format!("max_pool, ceil {ceil}"), &x, s, |x| b.forward(x), |x| x.max_pool(&o), 1e-6);
        }
    }
    // With an odd exponent forja follows PyTorch, which keeps the signs; Burn takes magnitudes.
    let b = LpPool2dConfig::new([2, 2]).with_p(2.0).with_strides([2, 2]).init();
    p.grad("lp_pool", &x, s, |x| b.forward(x), |x| x.lp_pool(2.0, &PoolOptions::new(&[2, 2])), 1e-4);
    let b = AdaptiveAvgPool2dConfig::new([3, 5]).init();
    p.grad("adaptive_avg_pool", &x, s, |x| b.forward(x), |x| x.adaptive_avg_pool(&[3, 5]), 1e-5);

    use bt::ops::{CoordinateTransformMode as At, InterpolateMode as M, InterpolateOptions};
    use forja::{Coordinates as C, Interpolation as I, Nearest, Resize};
    let modes = [
        ("nearest", M::Nearest, I::Nearest(Nearest::Floor), C::Asymmetric),
        ("nearest exact", M::NearestExact, I::Nearest(Nearest::RoundPreferCeil), C::HalfPixel),
        ("bilinear", M::Bilinear { coordinate_transform: At::HalfPixel }, I::Linear, C::HalfPixel),
        ("bicubic", M::Bicubic { coordinate_transform: At::HalfPixel, a: -0.75 }, I::Cubic(-0.75), C::HalfPixel),
        ("lanczos", M::Lanczos3 { coordinate_transform: At::HalfPixel }, I::Lanczos, C::HalfPixel),
    ];
    for (name, b, f, at) in modes {
        for (h, w) in [(16, 22), (5, 7), (13, 4)] {
            let mut r = Resize::new(f, at);
            r.exclude_outside = name == "lanczos";
            let y = bm::interpolate(p.b(&x, s), InterpolateOptions::new(b.clone()).with_output_size([h, w]));
            let z = p.f(&x, &s).resize(2, h, None, &r).resize(3, w, None, &r);
            p.same(&format!("{name} to {h}x{w}"), &z, &y, 1e-4);
        }
    }
    p.end();
}

#[test]
fn normalizations() {
    let mut p = Pair::new();
    let x = noise(3 * 6 * 5, 11);
    let s = [3, 6, 5];
    let (g, h) = (noise(6, 12), noise(6, 13));
    let affine = |p: &Pair, n: usize| (Param::new(&p.f(&g[..n], &[n])), Param::new(&p.f(&h[..n], &[n])));
    let set = |p: &Pair, n: usize| {
        let of = |v: &[f32]| burn::module::Param::from_tensor(p.b(&v[..n], [n]));
        (of(&g), of(&h))
    };

    let mut b = nn::BatchNormConfig::new(6).init(&p.burn);
    (b.gamma, b.beta) = set(&p, 6);
    let mut f = fnn::BatchNorm::new(6, &p.forja);
    (f.weight, f.bias) = affine(&p, 6);
    p.grad("batch norm, training", &x, s, |x| b.forward(x), |x| f.forward(x), 1e-5);
    p.same("running mean", &f.running_mean.get(), &b.running_mean.value_sync(), 1e-5);
    // forja keeps the unbiased variance, as PyTorch, and Burn the biased one: with 15 values per
    // channel, what this batch added differs by 15/14.
    let unbiased: Vec<f32> =
        values(&b.running_var.value_sync()).iter().map(|v| 0.9 + (v - 0.9) * 15.0 / 14.0).collect();
    p.close("running variance", &f.running_var.get(), &unbiased, &[6], 1e-5);

    let mut b = nn::GroupNormConfig::new(3, 6).init(&p.burn);
    let (gamma, beta) = set(&p, 6);
    (b.gamma, b.beta) = (Some(gamma), Some(beta));
    let mut f = fnn::GroupNorm::new(3, 6, &p.forja);
    (f.weight, f.bias) = affine(&p, 6);
    p.grad("group norm", &x, s, |x| b.forward(x), |x| f.forward(x), 1e-5);

    let mut b = nn::InstanceNormConfig::new(6).init(&p.burn);
    let (gamma, beta) = set(&p, 6);
    (b.gamma, b.beta) = (Some(gamma), Some(beta));
    let mut f = fnn::GroupNorm::new(6, 6, &p.forja);
    (f.weight, f.bias) = affine(&p, 6);
    p.grad("instance norm", &x, s, |x| b.forward(x), |x| f.forward(x), 1e-5);

    let mut b = nn::LayerNormConfig::new(5).init(&p.burn);
    let (gamma, beta) = set(&p, 5);
    (b.gamma, b.beta) = (gamma, Some(beta));
    let mut f = forja::nn::LayerNorm::new(5, &p.forja);
    let (gamma, beta) = affine(&p, 5);
    (f.weight, f.bias) = (gamma, Some(beta));
    p.grad("layer norm", &x, s, |x| b.forward(x), |x| f.forward(x), 1e-5);

    let mut b = nn::RmsNormConfig::new(5).with_epsilon(1e-6).init(&p.burn);
    b.gamma = set(&p, 5).0;
    // Its default epsilon is 1e-6, and 1e-5 in Burn.
    let mut f = fnn::RmsNorm::new(5, &p.forja);
    f.weight = affine(&p, 5).0;
    p.grad("rms norm", &x, s, |x| b.forward(x), |x| f.forward(x), 1e-5);

    // The windows of even sizes differ in one channel: forja's are those of PyTorch.
    let b = nn::LocalResponseNormConfig::new(3).with_alpha(0.3).with_beta(0.6).with_k(1.5).init();
    let f = fnn::LocalResponseNorm { size: 3, alpha: 0.3, beta: 0.6, k: 1.5 };
    p.grad("local response norm", &x, s, |x| b.forward(x), |x| f.forward(x), 1e-5);
    p.end();
}

/// The gates of Burn, one layer each, stacked as forja and PyTorch keep them.
fn stack(p: &Pair, gates: &[&nn::GateController]) -> [Param; 4] {
    let join = |f: &dyn Fn(&nn::GateController) -> Tensor| {
        let parts: Vec<Tensor> = gates.iter().map(|g| f(g)).collect();
        Param::new(&Tensor::cat(&parts.iter().collect::<Vec<_>>(), 0))
    };
    let weight = |l: &nn::Linear| p.f(&values(&l.weight.val()), &l.weight.val().dims()).transpose(0, 1);
    let bias = |l: &nn::Linear| {
        let b = l.bias.as_ref().unwrap().val();
        p.f(&values(&b), &b.dims())
    };
    [
        join(&|g| weight(&g.input_transform)),
        join(&|g| weight(&g.hidden_transform)),
        join(&|g| bias(&g.input_transform)),
        join(&|g| bias(&g.hidden_transform)),
    ]
}

#[test]
fn recurrent_layers() {
    let mut p = Pair::new();
    let (input, hidden) = (4, 3);
    let x = noise(2 * 7 * input, 14);
    let s = [2, 7, input];
    let rng = &mut Rng::new(1);
    let of = |l: &nn::Lstm, p: &Pair| {
        let forget = l.forget_gate.as_ref().unwrap();
        stack(p, &[&l.input_gate, forget, &l.cell_gate, &l.output_gate])
    };
    for reverse in [false, true] {
        let b = nn::LstmConfig::new(input, hidden, true).with_reverse(reverse).init(&p.burn);
        let mut f = fnn::Lstm::new(input, hidden, 1, false, rng, &p.forja);
        f.weights = vec![of(&b, &p)];
        f.reverse = reverse;
        p.grad(&format!("lstm, reverse {reverse}"), &x, s, |x| b.forward(x, None).0, |x| f.run(x).0, 1e-5);
    }
    let b = nn::BiLstmConfig::new(input, hidden, true).init(&p.burn);
    let mut f = fnn::Lstm::new(input, hidden, 1, true, rng, &p.forja);
    f.weights = vec![of(&b.forward, &p), of(&b.reverse, &p)];
    p.grad("bidirectional lstm", &x, s, |x| b.forward(x, None).0, |x| f.run(x).0, 1e-5);

    for reset_after in [true, false] {
        let b = nn::gru::GruConfig::new(input, hidden, true).with_reset_after(reset_after).init(&p.burn);
        let mut f = fnn::Gru::new(input, hidden, 1, false, rng, &p.forja);
        f.weights = vec![stack(&p, &[&b.reset_gate, &b.update_gate, &b.new_gate])];
        f.reset_after = reset_after;
        let name = format!("gru, reset after {reset_after}");
        p.grad(&name, &x, s, |x| b.forward(x, None), |x| f.run(x, None).0, 1e-5);
    }
    let b = nn::RnnConfig::new(input, hidden, true).init(&p.burn);
    let mut f = fnn::Rnn::new(input, hidden, 1, false, rng, &p.forja);
    f.weights = vec![stack(&p, &[&b.gate])];
    p.grad("rnn", &x, s, |x| b.forward(x, None).0, |x| f.run(x, None).0, 1e-5);
    p.end();
}

fn copy_attention(p: &Pair, b: &nn::attention::MultiHeadAttention, f: &mut fnn::MultiHeadAttention) {
    p.linear(&b.query, &mut f.query);
    p.linear(&b.key, &mut f.key);
    p.linear(&b.value, &mut f.value);
    p.linear(&b.output, &mut f.output);
}

#[test]
fn attention_and_transformer() {
    let mut p = Pair::new();
    let x = noise(2 * 5 * 8, 15);
    let s = [2, 5, 8];
    let rng = &mut Rng::new(1);
    let b = nn::attention::MultiHeadAttentionConfig::new(8, 2).with_dropout(0.0).init(&p.burn);
    let mut f = fnn::MultiHeadAttention::new(8, 2, rng, &p.forja);
    copy_attention(&p, &b, &mut f);
    // True hides a position in Burn and shows it in forja.
    let hidden = [false, false, false, false, true, false, false, false, true, true];
    let pad = bt::Tensor::<2, Bool>::from_data(TensorData::new(hidden.to_vec(), [2, 5]), &p.burn);
    let shown: Vec<i32> = hidden.iter().map(|h| !h as i32).collect();
    let shown = Tensor::from_i32(shown, &[2, 5], &p.forja).to_dtype(forja::DType::Bool);
    let causal = nn::attention::generate_autoregressive_mask(2, 5, &p.burn);
    let visible = fnn::autoregressive_mask(5, &p.forja);
    let masks = fnn::Masks { padding: Some(&shown), attention: Some(&visible) };
    p.grad(
        "attention with both masks",
        &x,
        s,
        |x| {
            let input = nn::attention::MhaInput::self_attn(x).mask_pad(pad.clone()).mask_attn(causal.clone());
            b.forward(input).context
        },
        |x| f.attend(x, x, x, masks),
        1e-5,
    );
    for norm_first in [false, true] {
        let b = nn::transformer::TransformerEncoderConfig::new(8, 16, 2, 2)
            .with_dropout(0.0)
            .with_norm_first(norm_first)
            .init(&p.burn);
        let mut c = fnn::TransformerConfig::new(8, 2, 2, 16);
        c.norm_first = norm_first;
        let mut f = fnn::TransformerEncoder::new(&c, rng, &p.forja);
        for (b, f) in b.layers.iter().zip(&mut f.layers) {
            copy_attention(&p, &b.mha, &mut f.self_attn);
            p.linear(&b.pwff.linear_inner, &mut f.feed_forward.linear1);
            p.linear(&b.pwff.linear_outer, &mut f.feed_forward.linear2);
        }
        p.grad(
            &format!("transformer encoder, norm first {norm_first}"),
            &x,
            s,
            |x| b.forward(nn::transformer::TransformerEncoderInput::new(x).mask_pad(pad.clone())),
            |x| f.forward_masked(x, fnn::Masks { padding: Some(&shown), attention: None }),
            2e-5,
        );
    }
    let b = nn::RotaryEncodingConfig::new(16, 4).init(&p.burn);
    let mut rope = fnn::Rope::new(4, 10000.0);
    // Burn turns neighbouring pairs; by default forja turns the first half with the second.
    rope.interleaved = true;
    let y = b.forward(p.b(&x, [2, 2, 5, 4]));
    let z = rope.apply(&p.f(&x, &[2, 2, 5, 4]), 0);
    p.same("rotary encoding", &z, &y, 1e-5);
    let y = nn::PositionalEncodingConfig::new(8).init(&p.burn).forward(p.b(&x, s));
    let z = fnn::PositionalEncoding::new(16, 8, &p.forja).forward(&p.f(&x, &s));
    p.same("positional encoding", &z, &y, 1e-5);
    p.end();
}

#[test]
fn losses() {
    let mut p = Pair::new();
    let (x, y) = (noise(12, 16), noise(12, 17));
    let s = [4, 3];
    let (tb, tf) = p.ints(&[2, 0, 1, 2], [4]);
    let (yb, yf) = (p.b(&y, s), p.f(&y, &s));
    let sign: Vec<f32> = y.iter().map(|v| v.signum()).collect();
    let (gb, gf) = (p.b(&sign, s), p.f(&sign, &s));
    use nn::loss::*;
    macro_rules! loss {
        ($name:literal, $b:expr, $f:expr) => {
            p.grad($name, &x, s, $b, $f, 1e-5)
        };
    }
    let flat = |t: Tensor| t.reshape(&[1]);
    let b = CrossEntropyLossConfig::new()
        .with_smoothing(Some(0.1))
        .with_weights(Some(vec![0.5, 1.0, 2.0]))
        .init(&p.burn);
    let f = fl::CrossEntropy { weight: Some(p.f(&[0.5, 1.0, 2.0], &[3])), smoothing: 0.1, ..Default::default() };
    loss!("cross entropy, weighted and smoothed", |x| b.forward(x, tb.clone()), |x| flat(f.forward(x, &tf)));
    let b = CrossEntropyLossConfig::new().with_pad_tokens(Some(vec![1])).init(&p.burn);
    let f = fl::CrossEntropy { ignore: vec![1], ..Default::default() };
    loss!("cross entropy, padded", |x| b.forward(x, tb.clone()), |x| flat(f.forward(x, &tf)));
    loss!("mse", |x| MseLoss::new().forward(x, yb.clone(), Red::Mean), |x| flat(fl::mse(x, &yf, R::Mean)));
    let b = HuberLossConfig::new(0.7).init();
    loss!("huber", |x| b.forward(x, yb.clone(), Red::Mean), |x| flat(fl::huber(x, &yf, 0.7, R::Mean)));
    let b = SmoothL1LossConfig::new().with_beta(0.7).init();
    loss!("smooth l1", |x| b.forward(x, yb.clone()), |x| fl::smooth_l1(x, &yf, 0.7, R::None));
    let b = LpLossConfig::new(1.0).init();
    loss!("lp", |x| b.forward(x, yb.clone(), Red::Sum), |x| flat(fl::lp(x, &yf, 1.0, R::Sum)));
    let b = HingeEmbeddingLossConfig::new().init();
    let f = |x: &Tensor| flat(fl::hinge_embedding(x, &gf, 1.0, R::Mean));
    loss!("hinge embedding", |x| b.forward(x, gb.clone(), Red::Mean), f);
    let b = MarginRankingLossConfig::new().with_margin(0.2).init();
    let f = |x: &Tensor| flat(fl::margin_ranking(x, &yf, &gf, 0.2, R::Mean));
    loss!("margin ranking", |x| b.forward(x, yb.clone(), gb.clone(), Red::Mean), f);
    let f = |x: &Tensor| flat(fl::soft_margin(x, &gf, R::Mean));
    loss!("soft margin", |x| SoftMarginLoss::new().forward(x, gb.clone(), Red::Mean), f);
    p.end();
}

#[test]
fn numbers_of_tensors() {
    let mut p = Pair::new();
    let x = noise(4 * 6 * 5, 18);
    let y = noise(4 * 6 * 5, 19);
    let s = [4, 6, 5];
    let (yb, yf) = (p.b(&y, s), p.f(&y, &s));
    macro_rules! op {
        ($name:literal, $b:expr, $f:expr) => {
            p.grad($name, &x, s, $b, $f, 1e-5)
        };
    }
    op!("mean_dim", |x| x.mean_dim(1), |x| x.mean_axis(1));
    op!("var", |x| x.var(1), |x| x.var(1, 1));
    op!("var_bias", |x| x.var_bias(1), |x| x.var(1, 0));
    op!("max_dim", |x| x.max_dim(1), |x| x.max_axis(1));
    op!("prod_dim", |x| x.prod_dim(2), |x| x.prod_axis(2));
    op!("cumsum", |x| x.cumsum(1), |x| x.cumsum(1, false, false));
    op!("cumprod", |x| x.cumprod(1), |x| x.cumprod(1, false, false));
    op!("cummax", |x| x.cummax(1), |x| x.cummax(1).0);
    op!("median", |x| x.median(1), |x| x.median(1).0);
    op!("sort", |x| x.sort(1), |x| x.sort(1, false).0);
    op!("topk", |x| x.topk(3, 1), |x| x.topk(3, 1, true).0);
    op!("atan2", |x| x.atan2(yb.clone()), |x| x.atan2(&yf));
    op!("hypot", |x| x.hypot(yb.clone()), |x| x.hypot(&yf));
    op!("erf", |x| x.erf(), |x| x.erf());
    op!("expm1", |x| x.expm1(), |x| x.expm1());
    op!("tril", |x| x.tril(-1), |x| x.tril(-1));
    op!("roll", |x| x.roll(&[2, -1], &[1, 2]), |x| x.roll(&[2, -1], &[1, 2]));
    op!("matmul", |x| x.matmul(yb.clone().swap_dims(1, 2)), |x| x.matmul(&yf.transpose(1, 2)));
    let at: Vec<i32> = (0..4 * 3 * 5).map(|i| i * 7 % 6).collect();
    let (ib, i) = p.ints(&at, [4, 3, 5]);
    op!("gather", |x| x.gather(1, ib.clone()), |x| x.take_along_axis(1, &i));
    p.end();
}

#[test]
fn transforms_and_windows() {
    let mut p = Pair::new();
    let x = noise(2 * 50, 20);
    use burn::signal as bs;
    for periodic in [true, false] {
        for n in [1, 2, 9, 16] {
            let y = bs::hann_window(n, periodic, &p.burn);
            p.same(&format!("hann {n}"), &Tensor::hann_window(n, periodic, &p.forja), &y, 1e-6);
            let y = bs::blackman_window(n, periodic, &p.burn);
            p.same(&format!("blackman {n}"), &Tensor::blackman_window(n, periodic, &p.forja), &y, 1e-6);
            // Burn takes 25/46, where PyTorch and `Tensor::hamming_window` take 0.54.
            let y = bs::hamming_window(n, periodic, &p.burn);
            let z = Tensor::cosine_window(n, periodic, &[25.0 / 46.0, -21.0 / 46.0], &p.forja);
            p.same(&format!("hamming {n}"), &z, &y, 1e-6);
        }
    }
    let (re, im) = bs::rfft(p.b(&x, [2, 50]), 1, None);
    let y = p.f(&x, &[2, 50, 1]).dft(1, None, false, true);
    p.same("rfft, real", &y.narrow(2, 0, 1).reshape(&[2, 26]), &re, 1e-5);
    p.same("rfft, imaginary", &y.narrow(2, 1, 1).reshape(&[2, 26]), &im, 1e-5);

    let o = bs::StftOptions { n_fft: 16, hop_length: 4, win_length: Some(12), center: true, onesided: true };
    let mut f = forja::Stft::new(16);
    (f.step, f.window) = (4, 12);
    let (wb, wf) = (bs::hann_window(12, true, &p.burn), Tensor::hann_window(12, true, &p.forja));
    let y = bs::stft(p.b(&x, [2, 50]), Some(wb.clone()), o.clone());
    let z = p.f(&x, &[2, 50]).stft_with(Some(&wf), &f);
    p.same("stft", &z, &y, 1e-5);
    p.same("istft", &z.istft(Some(&wf), &f, Some(48)), &bs::istft(y, Some(wb), Some(48), o), 1e-5);
    p.end();
}

#[test]
fn linear_algebra() {
    let mut p = Pair::new();
    let mut a = noise(2 * 4 * 4, 21);
    for i in 0..8 {
        a[i / 4 * 16 + i % 4 * 5] += 5.0;
    }
    let s = [2, 4, 4];
    use burn::linalg as bl;
    let b = noise(2 * 4 * 3, 22);
    let (ab, af) = (p.b(&a, s), p.f(&a, &s));
    let y: B<3> = bl::solve(ab.clone(), p.b(&b, [2, 4, 3]));
    p.same("solve", &af.solve(&p.f(&b, &[2, 4, 3])).unwrap(), &y, 1e-4);
    p.same("det", &af.det(), &bl::det::<3, 2, 1>(ab.clone()), 1e-4);
    let (bp, bl_, bu) = bl::lu::<3, 2>(ab.clone());
    let (fp, fl_, fu) = af.lu();
    p.same("lu, permutation", &fp, &bp, 0.0);
    p.same("lu, lower", &fl_, &bl_, 1e-5);
    p.same("lu, upper", &fu, &bu, 1e-5);
    let spd = ab.clone().matmul(ab.clone().swap_dims(1, 2));
    let spd_f = af.matmul(&af.transpose(1, 2));
    p.same("cholesky", &spd_f.cholesky(false).unwrap(), &bl::cholesky(spd, false), 1e-4);
    // The signs of the vectors are free in the next two. Burn's `svd` has no gradient.
    let (q, r) = af.qr(true);
    p.close("qr", &q.matmul(&r), &a, &s, 1e-5);
    let (_, values_b, _) = bl::svd::<3, 2>(ab.clone().inner(), 30);
    p.same("singular values", &af.svd().1, &values_b, 1e-4);
    for (name, n, norm) in [("l1", 1.0, bl::Norm::L1), ("l2", 2.0, bl::Norm::L2), ("max", f32::INFINITY, bl::Norm::LInf)] {
        let y = bl::vector_norm(ab.clone(), norm, 2);
        let z = af.vector_norm(n, &[2]).reshape(&[2, 4, 1]);
        p.same(&format!("{name} norm"), &z, &y, 1e-5);
    }
    p.end();
}

/// The rates of a schedule of Burn, and forja's.
#[test]
fn schedules() {
    let mut p = Pair::new();
    use burn::optim::lr_scheduler as ls;
    macro_rules! rates {
        ($name:literal, $b:expr, $f:expr, $base:expr) => {{
            let mut b = $b.init().unwrap();
            let want: Vec<f32> = (0..30).map(|_| b.step().base() as f32).collect();
            let got: Vec<f32> = (0..30).map(|s| $f.lr($base, s)).collect();
            p.done += 1;
            if let Some(i) = (0..30).find(|&i| (got[i] - want[i]).abs() > 2e-6 * want[i].abs().max(1e-3)) {
                p.wrong.push(format!("{}: step {i} at {} and {} in Burn", $name, got[i], want[i]));
            }
        }};
    }
    rates!(
        "step",
        ls::step::StepLrSchedulerConfig::new(0.1, 7).with_gamma(0.5),
        Schedule::Step { every: 7, gamma: 0.5 },
        0.1
    );
    rates!("exponential", ls::exponential::ExponentialLrSchedulerConfig::new(0.1, 0.9), Schedule::Exponential { gamma: 0.9 }, 0.1);
    rates!(
        "linear",
        ls::linear::LinearLrSchedulerConfig::new(0.1, 0.01, 20),
        Schedule::Linear { from: 1.0, to: 0.1, steps: 20 },
        0.1
    );
    rates!(
        "noam",
        ls::noam::NoamLrSchedulerConfig::new(2.0).with_warmup_steps(8).with_model_size(64),
        Schedule::Noam { warmup: 8, size: 64 },
        2.0
    );
    p.end();
}

#[derive(burn::module::Module, Debug)]
struct Weights {
    w: burn::module::Param<B<2>>,
}

/// Six steps over a quadratic with the same options in both: the defaults differ.
#[test]
fn optimizers() {
    let mut p = Pair::new();
    let (start, goal) = (noise(12, 23), noise(12, 24));
    let s = [4, 3];
    let mut run = |name: &str, mut b: bo::ModuleOptimizer, f: &dyn Fn(Vec<(String, Param)>) -> Box<dyn fo::Optimizer>, lr: f64, tolerance: f32| {
        let mut model = Weights { w: burn::module::Param::from_tensor(p.b(&start, s)) };
        let w = Param::new(&p.f(&start, &s));
        let mut f = f(vec![("w".into(), w.clone())]);
        for step in 0..6 {
            let loss = (model.w.val() - p.b(&goal, s)).powf_scalar(4.0).sum();
            let grads = GradientsParams::from_grads(loss.backward(), &model);
            model = b.step(lr, model, grads);
            let d = &w.get() - &p.f(&goal, &s);
            let square = d.square();
            f.step(&(&square * &square).sum().backward());
            p.same(&format!("{name}, step {step}"), &w.get(), &model.w.val(), tolerance);
        }
    };
    let decay = || Some(bo::decay::WeightDecayConfig::new(0.05));
    let momentum = bo::momentum::MomentumConfig::new().with_momentum(0.9).with_dampening(0.1).with_nesterov(false);
    let b = bo::SgdConfig::new().with_momentum(Some(momentum)).with_weight_decay(decay()).init();
    run("sgd", b, &|w| {
        let mut o = fo::Sgd::new(w, 1e-3, 0.9);
        (o.dampening, o.weight_decay) = (0.1, 0.05);
        Box::new(o)
    }, 1e-3, 1e-5);
    for amsgrad in [false, true] {
        let b = bo::AdamConfig::new().with_epsilon(1e-8).with_weight_decay(decay()).with_amsgrad(amsgrad).init();
        run("adam", b, &|w| {
            let mut o = fo::Adam::new(w, 1e-2);
            (o.weight_decay, o.amsgrad) = (0.05, amsgrad);
            Box::new(o)
        }, 1e-2, 1e-5);
    }
    let b = bo::AdamWConfig::new().with_epsilon(1e-8).with_weight_decay(0.1).init();
    run("adamw", b, &|w| Box::new(fo::AdamW::new(w, 1e-2, 0.1)), 1e-2, 1e-5);
    let b = bo::AdaGradConfig::new().with_epsilon(1e-10).with_lr_decay(0.1).init();
    run("adagrad", b, &|w| {
        let mut o = fo::AdaGrad::new(w, 1e-2);
        o.lr_decay = 0.1;
        Box::new(o)
    }, 1e-2, 1e-5);
    let b = bo::RmsPropConfig::new().with_epsilon(1e-8).with_alpha(0.95).with_momentum(0.5).with_centered(true).init();
    run("rmsprop", b, &|w| {
        let mut o = fo::RmsProp::new(w, 1e-3);
        (o.alpha, o.momentum, o.centered) = (0.95, 0.5, true);
        Box::new(o)
    }, 1e-3, 1e-4);
    let b = bo::LionConfig::new().with_beta_1(0.9).with_beta_2(0.99).with_weight_decay(0.1).init();
    run("lion", b, &|w| {
        let mut o = fo::Lion::new(w, 1e-3);
        (o.beta1, o.beta2, o.weight_decay) = (0.9, 0.99, 0.1);
        Box::new(o)
    }, 1e-3, 1e-5);
    let b = bo::LambConfig::new().with_epsilon(1e-6).with_weight_decay(0.01).init();
    run("lamb", b, &|w| {
        let mut o = fo::Lamb::new(w, 1e-2);
        (o.eps, o.weight_decay) = (1e-6, 0.01);
        Box::new(o)
    }, 1e-2, 1e-4);
    p.end();
}

/// Activations that forja chooses by value, as Burn's `ActivationConfig`.
#[test]
fn activations_by_value() {
    let mut p = Pair::new();
    let x = noise(20, 25);
    let (b, f) = (p.b(&x, [20]), p.f(&x, &[20]));
    use nn::activation::ActivationConfig as C;
    for (name, c, a) in [
        ("relu", C::Relu, Activation::Relu),
        ("gelu", C::Gelu, Activation::Gelu),
        ("tanh", C::Tanh, Activation::Tanh),
        ("sigmoid", C::Sigmoid, Activation::Sigmoid),
        ("softsign", C::Softsign, Activation::Softsign),
        ("selu", C::Selu, Activation::Selu),
        ("identity", C::Identity, Activation::Identity),
    ] {
        p.same(name, &a.apply(&f), &c.init(&p.burn).forward(b.clone()), 1e-5);
    }
    p.end();
}
