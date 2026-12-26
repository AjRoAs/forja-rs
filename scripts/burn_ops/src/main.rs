//! The operations of `examples/ops.rs` in Burn: same names, shapes and inputs.
//!
//! `cargo run --release -- <cuda|vulkan-rtx|vulkan-880m|cpu> [--values] [filter]...` prints `name<TAB>milliseconds`, the best
//! of up to 15 runs after two that do not count, waiting for the device (`Device::sync`) at the end of each. With fusion and autotune, as
//! Burn comes. The CPU is Flex, its default there. `--values` prints the results instead, which
//! `python scripts/ops_common.py compare FORJA THIS` compares with those of forja.
//!
//! What Burn has no function for is `no existe`, unless one line of its functions does it, as its users write it.

use burn::module::{Param, ParamId};
use burn::nn::loss::*;
use burn::nn::{self, gru, lstm, pool};
use burn::optim::{self, GradientsParams, ModuleOptimizer};
use burn::prelude::*;
use burn::tensor::ops::*;
use burn::tensor::{
    DType, Distribution, IndexingUpdateOp, TensorData, activation as act, einsum, grid, module as f,
};
use burn::{linalg, signal, vision};
use std::cell::RefCell;
use std::time::Instant;

mod inputs;
use inputs::Rng;

const BIG: [usize; 3] = [16, 1024, 1024];

/// What a row may give: the numbers it holds, for the check.
trait Row {
    fn numbers(self) -> Vec<f32>;
}
impl<const D: usize> Row for Tensor<D> {
    fn numbers(self) -> Vec<f32> {
        self.cast(DType::F32)
            .into_data()
            .try_into_vec_as::<f32>()
            .unwrap()
    }
}
impl<const D: usize> Row for Tensor<D, Int> {
    fn numbers(self) -> Vec<f32> {
        self.into_data().iter::<i64>().map(|v| v as f32).collect()
    }
}
impl<const D: usize> Row for Tensor<D, Bool> {
    fn numbers(self) -> Vec<f32> {
        self.into_data()
            .iter::<bool>()
            .map(|v| v as u8 as f32)
            .collect()
    }
}
/// The real and the imaginary parts of complex numbers.
impl<const D: usize> Row for (Tensor<D>, Tensor<D>) {
    fn numbers(self) -> Vec<f32> {
        let (re, im) = (self.0.numbers(), self.1.numbers());
        re.into_iter().zip(im).flat_map(|(a, b)| [a, b]).collect()
    }
}

struct Bench {
    filter: Vec<String>,
    radeon: bool,
    values: bool,
    d: Device,
}

impl Bench {
    fn wants(&self, name: &str) -> bool {
        // Burn 0.23.0-pre.4 repeatedly reset the gfx ring on RADV GFX1150.
        // Skip even explicit filters, including during --values checks.
        if self.radeon && name.starts_with("grad conv") {
            return false;
        }
        let fits = |f: &String| {
            f.strip_suffix('$')
                .map_or(name.starts_with(f.as_str()), |f| name == f)
        };
        self.filter.is_empty() || self.filter.iter().any(fits)
    }
    fn family(&self, names: &[&str]) -> bool {
        self.filter.is_empty()
            || self.filter.iter().any(|f| {
                names
                    .iter()
                    .any(|n| f.starts_with(n) || n.starts_with(f.trim_end_matches('$')))
            })
    }
    fn run<R: Row>(&self, name: &str, f: impl Fn() -> R) {
        if !self.wants(name) {
            return;
        }
        let once = || {
            let start = Instant::now();
            let y = f();
            self.d.sync().unwrap();
            let took = start.elapsed().as_secs_f64() * 1e3;
            drop(y);
            took
        };
        let work = || {
            if self.values {
                return values(&f().numbers());
            }
            once();
            if once() > 5000.0 {
                return format!("{:.4}", once()); // five more would not fit in a turn of `bench_quiet.py`
            }
            let (begin, mut best) = (Instant::now(), f64::MAX);
            for i in 0..15 {
                best = best.min(once());
                if i >= 2 && begin.elapsed().as_secs_f64() > 1.5 {
                    break;
                }
            }
            format!("{best:.4}")
        };
        let out = std::panic::catch_unwind(std::panic::AssertUnwindSafe(work));
        println!("{name}\t{}", out.unwrap_or("nan".into()));
        if self.values {
            self.d.memory_cleanup();
        }
    }
    fn missing(&self, names: &[&str]) {
        names
            .iter()
            .filter(|n| self.wants(n))
            .for_each(|n| println!("{n}\tno existe"));
    }
}

/// As `examples/ops --values`.
fn values(v: &[f32]) -> String {
    let mean = |f: fn(f64) -> f64| v.iter().map(|&a| f(a as f64)).sum::<f64>() / v.len() as f64;
    let mut out = format!("{} {:e} {:e}", v.len(), mean(|a| a), mean(f64::abs));
    for k in 0..64.min(v.len()) {
        out += &format!(" {:e}", v[k * 2_654_435_761 % v.len()]);
    }
    out
}

/// Normal numbers.
fn r<const D: usize>(shape: [usize; D], rng: &mut Rng, d: &Device) -> Tensor<D> {
    Tensor::from_data(
        TensorData::new(rng.normal(shape.iter().product()), shape),
        d,
    )
}
fn uniform<const D: usize>(
    lo: f32,
    hi: f32,
    shape: [usize; D],
    rng: &mut Rng,
    d: &Device,
) -> Tensor<D> {
    Tensor::from_data(
        TensorData::new(rng.uniform(shape.iter().product(), lo, hi), shape),
        d,
    )
}
fn ids<const D: usize>(n: usize, m: usize, shape: [usize; D], d: &Device) -> Tensor<D, Int> {
    Tensor::from_data(
        TensorData::new(
            (0..n).map(|i| (i * 7919 % m) as i32).collect::<Vec<_>>(),
            shape,
        ),
        d,
    )
}
/// The gradient of `x` for the sum of `y`.
fn slopes<const D: usize, const E: usize>(y: Tensor<E>, x: &Tensor<D>) -> Tensor<D> {
    x.grad(&y.sum().backward()).unwrap()
}
/// The first numbers of two gradients, added, so that both have to be there.
fn both<const D: usize, const E: usize>(y: Tensor<1>, x: &Tensor<D>, w: &Tensor<E>) -> Tensor<1> {
    let g = y.backward();
    let first = |n: usize, t: Tensor<1>| t.narrow(0, 0, n.min(1));
    let (gx, gw) = (x.grad(&g).unwrap(), w.grad(&g).unwrap());
    first(1, gx.flatten(0, D - 1)) + first(1, gw.flatten(0, E - 1))
}
fn leaf<const D: usize>(x: &Tensor<D>) -> Tensor<D> {
    x.clone().autodiff().require_grad()
}
/// Copies a tensor whose axes were only renamed.
fn whole<const D: usize>(x: Tensor<D>) -> Tensor<D> {
    x.add_scalar(0.0)
}

fn main() {
    let (flags, args): (Vec<String>, Vec<String>) =
        std::env::args().skip(1).partition(|a| a.starts_with("--"));
    let mut args = args.into_iter();
    let target = args.next();
    let d = match target.as_deref() {
        Some("cuda") => Device::cuda(0),
        Some("vulkan-rtx") => Device::vulkan(burn::tensor::DeviceKind::DiscreteGpu(0)),
        Some("vulkan-880m") => Device::vulkan(burn::tensor::DeviceKind::IntegratedGpu(0)),
        Some("cpu") => Device::flex(),
        other => panic!("device {other:?}: cuda, vulkan-rtx, vulkan-880m or cpu"),
    };
    eprintln!("{d:?} {:?}", d.description());
    let b = Bench {
        filter: args.collect(),
        radeon: target.as_deref() == Some("vulkan-880m"),
        values: flags.iter().any(|f| f == "--values"),
        d,
    };
    basic(&b);
    products(&b);
    convolutions(&b);
    images(&b);
    elementwise(&b);
    integers(&b);
    other_types(&b);
    reductions(&b);
    indices(&b);
    layers(&b);
    pictures(&b);
    more_products(&b);
    losses(&b);
    optimizers(&b);
    small(&b);
    gradients(&b);
}

fn rms(x: Tensor<3>, w: &Tensor<1>) -> Tensor<3> {
    let mut layer = nn::RmsNormConfig::new(1024)
        .with_epsilon(1e-6)
        .init(&x.device());
    layer.gamma = Param::from_tensor(w.clone());
    layer.forward(x)
}

fn basic(b: &Bench) {
    if !b.family(&[
        "0", "elem", "act", "type", "reduce", "scan", "norm", "move", "index", "sort", "random",
    ]) {
        return;
    }
    let (d, rng) = (&b.d, &mut Rng::new(11));
    let one = r([1], rng, d);
    b.run("0 read back only", || one.clone());
    let (x0, y0) = (r(BIG, rng, d), r(BIG, rng, d));
    let (x, y) = (|| x0.clone(), || y0.clone());
    let pos0 = x().abs().add_scalar(0.1);
    let pos = || pos0.clone();
    let row = r([1024], rng, d);
    b.run("elem add", || x() + y());
    b.run("elem mul", || x() * y());
    b.run("elem div", || x() / pos());
    b.run("elem add broadcast row", || x() + row.clone().unsqueeze());
    b.run("elem add scalar", || x() + 1.5);
    b.run("elem maximum", || x().max_pair(y()));
    b.run("elem pow tensor", || pos().powf(y()));
    b.run("elem greater", || x().greater(y()));
    let mask = x().greater_scalar(0.0);
    b.run("elem where", || y().mask_where(mask.clone(), x()));
    b.run("elem masked_fill", || x().mask_fill(mask.clone(), 0.0));
    b.run("elem clamp", || x().clamp(-1.0, 1.0));
    b.run("elem exp", || x().exp());
    b.run("elem log", || pos().log());
    b.run("elem sqrt", || pos().sqrt());
    b.run("elem reciprocal", || pos().recip());
    b.run("elem sin", || x().sin());
    b.run("elem erf", || x().erf());
    b.run("elem powf 2.5", || pos().powf_scalar(2.5));
    b.run("act relu", || act::relu(x()));
    b.run("act gelu", || act::gelu(x()));
    b.run("act gelu tanh", || act::gelu_approximate(x()));
    b.run("act silu", || act::silu(x()));
    b.run("act sigmoid", || act::sigmoid(x()));
    b.run("act tanh", || act::tanh(x()));
    b.run("act softplus", || act::softplus(x(), 1.0));
    b.run("act leaky_relu", || act::leaky_relu(x(), 0.1));
    b.run("act elu", || act::elu(x(), 1.0));
    b.run("act mish", || act::mish(x()));
    b.run("act hard_swish", || act::hard_swish(x()));
    b.run("type f32 to f16", || x().cast(DType::F16));
    let half = x().cast(DType::F16);
    b.run("type f16 to f32", || half.clone().cast(DType::F32));
    b.run("type f32 to i32", || x().int());

    b.run("reduce sum all", || x().sum());
    b.run("reduce sum last axis", || x().sum_dim(2));
    b.run("reduce sum first axis", || x().sum_dim(0));
    b.run("reduce mean middle axis", || x().mean_dim(1));
    b.run("reduce max last axis", || x().max_dim(2));
    b.run("reduce argmax last axis", || x().argmax(2));
    b.run("reduce var last axis", || x().var(2));
    b.run("reduce prod last axis", || x().prod_dim(2));
    b.run("reduce norm L2 last axis", || linalg::l2_norm(x(), 2));
    b.missing(&["reduce logsumexp last axis"]);
    b.run("scan cumsum last axis", || x().cumsum(2));
    let line: Tensor<1> = x().reshape([1 << 24]);
    b.run("scan cumsum 16.8M", || line.clone().cumsum(0));

    b.run("norm softmax", || act::softmax(x(), 2));
    b.run("norm log_softmax", || act::log_softmax(x(), 2));
    let (w, s) = (r([1024], rng, d), r([1024], rng, d));
    b.run("norm layer_norm", || {
        f::layer_norm(x(), w.clone(), Some(s.clone()), 1e-5)
    });
    b.run("norm rms_norm", || rms(x(), &w));

    b.run("move transpose", || whole(x().swap_dims(1, 2)));
    b.run("move concat", || Tensor::cat(vec![x(), y()], 1));
    b.run("move pad", || {
        x().pad([(8, 8), (8, 8)], PadMode::Constant(0.0))
    });
    b.run("move roll", || x().roll(&[3], &[1]));
    b.run("move flip", || x().flip([1]));
    b.run("move triu", || x().triu(0));
    b.run("move repeat", || x().repeat(&[2, 1, 1]));
    let at = ids(1 << 24, 1024, BIG, d);
    b.run("index gather", || x().gather(1, at.clone()));
    b.run("index scatter_add", || {
        x().scatter(1, at.clone(), y(), IndexingUpdateOp::Add)
    });
    b.run("index scatter amax", || {
        x().scatter(1, at.clone(), y(), IndexingUpdateOp::Max)
    });
    let table = r([32000, 1024], rng, d);
    let tokens = ids(16384, 32000, [16, 1024], d);
    b.run("index embedding", || {
        f::embedding(table.clone(), tokens.clone())
    });
    b.run("index nonzero", || mask.clone().nonzero().swap_remove(0));
    b.run("sort sort last axis", || x().sort(2));
    b.run("sort topk 50", || x().topk(50, 2));
    let flat = r([4_000_000], rng, d);
    b.run("sort sort 4M", || flat.clone().sort(0));
    let random = |how| Tensor::<3>::random(BIG, how, d);
    b.run("random normal", || random(Distribution::Normal(0.0, 1.0)));
    b.missing(&["random seeded uniform", "random seeded normal"]);
    b.run("random uniform", || random(Distribution::Uniform(0.0, 1.0)));
    b.run("random bernoulli", || random(Distribution::Bernoulli(0.5)));
}

fn plain(is_causal: bool) -> AttentionModuleOptions {
    AttentionModuleOptions {
        is_causal,
        ..Default::default()
    }
}

fn products(b: &Bench) {
    if !b.family(&["matmul", "attention"]) {
        return;
    }
    let (d, rng) = (&b.d, &mut Rng::new(12));
    let half = |x: &Tensor<2>| x.clone().cast(DType::F16);
    let cpu = matches!(b.d.clone(), d if d == Device::flex());
    for n in [1024, 2048, 4096] {
        let (p, q) = (r([n, n], rng, d), r([n, n], rng, d));
        b.run(&format!("matmul {n}"), || p.clone().matmul(q.clone()));
        if n < 4096 && !cpu {
            let (p, q) = (half(&p), half(&q));
            b.run(&format!("matmul f16 {n}"), || p.clone().matmul(q.clone()));
        }
    }
    let (x, w) = (r(BIG, rng, d), r([1024, 4096], rng, d));
    b.run("matmul linear 16x1024, 1024 to 4096", || {
        f::linear(x.clone(), w.clone(), None)
    });
    if !cpu {
        let (x, w) = (x.clone().cast(DType::F16), half(&w));
        b.run("matmul f16 linear 16x1024, 1024 to 4096", || {
            f::linear(x.clone(), w.clone(), None)
        });
    }
    let (p, q) = (r([4096, 4096], rng, d), r([4096, 1], rng, d));
    b.run("matmul matrix by vector 4096", || {
        p.clone().matmul(q.clone())
    });
    let (p, q) = (r([4096, 64, 64], rng, d), r([4096, 64, 64], rng, d));
    b.run("matmul batch 4096 of 64", || p.clone().matmul(q.clone()));
    let q = r([8, 16, 1024, 64], rng, d);
    let (k, v) = (r([8, 16, 1024, 64], rng, d), r([8, 16, 1024, 64], rng, d));
    let kt = whole(k.clone().swap_dims(2, 3));
    b.run("matmul scores 8x16 heads, 1024", || {
        q.clone().matmul(kt.clone())
    });
    let attend = |causal| {
        f::attention(
            q.clone(),
            k.clone(),
            v.clone(),
            None,
            None,
            None,
            plain(causal),
        )
    };
    b.run("attention 8x16 heads, 1024", || attend(false));
    b.run("attention causal 8x16 heads, 1024", || attend(true));
    let (a, c) = (r([1 << 24], rng, d), r([1 << 24], rng, d));
    b.run("matmul dot 16.8M", || a.clone().dot(c.clone()));
}

fn at<const N: usize>(pad: usize, stride: usize, dilation: usize, groups: usize) -> ConvOptions<N> {
    ConvOptions::new([stride; N], [pad; N], [dilation; N], groups)
}

/// A convolution, the same in `f16`, and its gradients.
fn conv<const D: usize>(
    b: &Bench,
    seed: u64,
    name: &str,
    (x, w): ([usize; D], [usize; D]),
    f: impl Fn(Tensor<D>, Tensor<D>) -> Tensor<D>,
) {
    if !b.family(&["conv", &format!("grad {name}")]) {
        return;
    }
    let rng = &mut Rng::new(seed);
    let (x, w) = (r(x, rng, &b.d), r(w, rng, &b.d));
    b.run(name, || f(x.clone(), w.clone()));
    if b.d != Device::flex() {
        let (x, w) = (x.clone().cast(DType::F16), w.clone().cast(DType::F16));
        b.run(&name.replacen(' ', " f16 ", 1), || f(x.clone(), w.clone()));
    }
    let (x, w) = (leaf(&x), leaf(&w));
    b.run(&format!("grad {name}"), || {
        both(f(x.clone(), w.clone()).sum(), &x, &w)
    });
}

fn convolutions(b: &Bench) {
    let two = |o: ConvOptions<2>| move |x, w| f::conv2d(x, w, None, o.clone());
    conv(
        b,
        20,
        "conv2d 3x3 2x320x64x64",
        ([2, 320, 64, 64], [320, 320, 3, 3]),
        two(at(1, 1, 1, 1)),
    );
    conv(
        b,
        21,
        "conv2d 3x3 1x512x128x128",
        ([1, 512, 128, 128], [512, 512, 3, 3]),
        two(at(1, 1, 1, 1)),
    );
    conv(
        b,
        22,
        "conv2d 3x3 stride 2 2x320x64x64",
        ([2, 320, 64, 64], [320, 320, 3, 3]),
        two(at(1, 2, 1, 1)),
    );
    conv(
        b,
        23,
        "conv2d 1x1 16x256x56x56",
        ([16, 256, 56, 56], [512, 256, 1, 1]),
        two(at(0, 1, 1, 1)),
    );
    conv(
        b,
        24,
        "conv2d 7x7 stride 2 32x3x224x224",
        ([32, 3, 224, 224], [64, 3, 7, 7]),
        two(at(3, 2, 1, 1)),
    );
    conv(
        b,
        25,
        "conv2d depthwise 7x7 16x384x56x56",
        ([16, 384, 56, 56], [384, 1, 7, 7]),
        two(at(3, 1, 1, 384)),
    );
    conv(
        b,
        26,
        "conv2d dilated 3x3 8x256x64x64",
        ([8, 256, 64, 64], [256, 256, 3, 3]),
        two(at(2, 1, 2, 1)),
    );
    conv(
        b,
        27,
        "conv1d 3 8x512x3000",
        ([8, 512, 3000], [512, 512, 3]),
        |x, w| f::conv1d(x, w, None, at::<1>(1, 1, 1, 1)),
    );
    let three = |x, w| f::conv3d(x, w, None, at::<3>(1, 1, 1, 1));
    conv(
        b,
        28,
        "conv3d 3x3x3 1x64x32x64x64",
        ([1, 64, 32, 64, 64], [64, 64, 3, 3, 3]),
        three,
    );
}

fn transposed(x: &Tensor<4>, w: &Tensor<4>) -> Tensor<4> {
    f::conv_transpose2d(
        x.clone(),
        w.clone(),
        None,
        ConvTransposeOptions::new([2, 2], [1, 1], [0, 0], [1, 1], 1),
    )
}
fn max(k: usize, s: usize, p: usize) -> MaxPoolOptions<2> {
    MaxPoolOptions::new([k, k])
        .with_stride([s, s])
        .with_padding([p, p])
}
fn avg(k: usize, s: usize, p: usize) -> AvgPoolOptions<2> {
    AvgPoolOptions::new([k, k])
        .with_stride([s, s])
        .with_padding([p, p])
}

/// The weights of a layer of forja, one direction after the other, given to Burn's, whose gates are apart.
type Four = (Tensor<2>, Tensor<2>, Tensor<1>, Tensor<1>);
fn weights(
    gates: usize,
    inputs: usize,
    n: usize,
    layers: usize,
    dirs: usize,
    rng: &mut Rng,
    d: &Device,
) -> Vec<Four> {
    let (bound, rows) = (1.0 / (n as f32).sqrt(), gates * n);
    (0..layers * dirs)
        .map(|i| {
            let fan = if i < dirs { inputs } else { n * dirs };
            let mut u = |cols: usize| uniform(-bound, bound, [rows, cols], rng, d);
            (u(fan), u(n), u(1).reshape([rows]), u(1).reshape([rows]))
        })
        .collect()
}
fn gate((ih, hh, bi, bh): &Four, k: usize, d: &Device) -> nn::GateController {
    let [rows, inputs] = ih.dims();
    let n = hh.dims()[1];
    assert!((k + 1) * n <= rows);
    let mut g = nn::GateController::new(inputs, n, true, nn::Initializer::Zeros, d);
    let set = |layer: &mut nn::Linear, w: &Tensor<2>, b: &Tensor<1>| {
        layer.weight = Param::from_tensor(whole(w.clone().narrow(0, k * n, n).transpose()));
        layer.bias = Some(Param::from_tensor(whole(b.clone().narrow(0, k * n, n))));
    };
    set(&mut g.input_transform, ih, bi);
    set(&mut g.hidden_transform, hh, bh);
    g
}
fn lstm_of(w: &Four, d: &Device) -> lstm::Lstm {
    let mut l = lstm::LstmConfig::new(w.0.dims()[1], w.1.dims()[1], true).init(d);
    l.input_gate = gate(w, 0, d);
    l.forget_gate = Some(gate(w, 1, d));
    l.cell_gate = gate(w, 2, d);
    l.output_gate = gate(w, 3, d);
    l
}
fn gru_of(w: &Four, d: &Device) -> gru::Gru {
    let mut l = gru::GruConfig::new(w.0.dims()[1], w.1.dims()[1], true).init(d);
    l.reset_gate = gate(w, 0, d);
    l.update_gate = gate(w, 1, d);
    l.new_gate = gate(w, 2, d);
    l
}
fn rnn_of(w: &Four, d: &Device) -> nn::Rnn {
    let mut l = nn::RnnConfig::new(w.0.dims()[1], w.1.dims()[1], true).init(d);
    l.gate = gate(w, 0, d);
    l
}
fn lstms(w: &[Four], d: &Device) -> Vec<lstm::BiLstm> {
    w.chunks(2)
        .map(|w| {
            let mut l = lstm::BiLstmConfig::new(w[0].0.dims()[1], w[0].1.dims()[1], true).init(d);
            (l.forward, l.reverse) = (lstm_of(&w[0], d), lstm_of(&w[1], d));
            l
        })
        .collect()
}
fn grus(w: &[Four], d: &Device) -> Vec<gru::BiGru> {
    w.chunks(2)
        .map(|w| {
            let mut l = gru::BiGruConfig::new(w[0].0.dims()[1], w[0].1.dims()[1], true).init(d);
            (l.forward, l.reverse) = (gru_of(&w[0], d), gru_of(&w[1], d));
            l
        })
        .collect()
}

fn interpolate(x: &Tensor<4>, size: usize, mode: InterpolateMode) -> Tensor<4> {
    f::interpolate(
        x.clone(),
        InterpolateOptions {
            mode,
            output_size: Some([size, size]),
            scale_factor: None,
        },
    )
}
const HALF: CoordinateTransformMode = CoordinateTransformMode::HalfPixel;

fn images(b: &Bench) {
    if !b.family(&[
        "conv2d transposed",
        "pool",
        "norm",
        "resize",
        "move",
        "recurrent",
        "fft",
        "linalg",
    ]) {
        return;
    }
    let (d, rng) = (&b.d, &mut Rng::new(13));
    let (x, w) = (r([4, 256, 64, 64], rng, d), r([256, 128, 4, 4], rng, d));
    b.run("conv2d transposed 4x4 stride 2", || transposed(&x, &w));
    let x0 = r([16, 64, 224, 224], rng, d);
    let x = || x0.clone();
    b.run("pool max 2x2", || f::max_pool2d(x(), max(2, 2, 0)));
    b.run("pool max 3x3 stride 2", || f::max_pool2d(x(), max(3, 2, 0)));
    b.run("pool avg 2x2", || f::avg_pool2d(x(), avg(2, 2, 0)));
    b.run("pool global average", || {
        f::adaptive_avg_pool2d(x(), [1, 1])
    });
    let mut norm = nn::GroupNormConfig::new(32, 64).init(d);
    (norm.gamma, norm.beta) = (
        Some(Param::from_tensor(r([64], rng, d))),
        Some(Param::from_tensor(r([64], rng, d))),
    );
    b.run("norm group_norm 32", || norm.forward(x()));
    b.run("resize nearest x2", || {
        interpolate(&x0, 448, InterpolateMode::Nearest)
    });
    b.run("resize bilinear x2", || {
        interpolate(
            &x0,
            448,
            InterpolateMode::Bilinear {
                coordinate_transform: HALF,
            },
        )
    });
    b.run("resize bicubic x2", || {
        interpolate(
            &x0,
            448,
            InterpolateMode::Bicubic {
                coordinate_transform: HALF,
                a: -0.75,
            },
        )
    });
    let shuffle = nn::PixelShuffleConfig::new(2).init();
    b.run("move pixel_shuffle", || whole(shuffle.forward(x())));
    b.run("move permute NCHW to NHWC", || {
        whole(x().permute([0, 2, 3, 1]))
    });

    let w = weights(4, 512, 512, 2, 2, rng, d);
    let x = r([16, 256, 512], rng, d);
    if b.family(&["recurrent"]) {
        let net = lstms(&w, d);
        b.run("recurrent LSTM 2x512 bidirectional", || {
            net.iter().fold(x.clone(), |x, l| l.forward(x, None).0)
        });
    }
    let audio = r([8, 480_000], rng, d);
    let window = signal::hann_window(400, true, d);
    let o = signal::StftOptions {
        n_fft: 400,
        hop_length: 160,
        win_length: None,
        center: false,
        onesided: true,
    };
    b.run("fft STFT 8x30 s", || {
        signal::stft(audio.clone(), Some(window.clone()), o)
    });
    let z = r([4096, 1024, 2], rng, d);
    let parts = split(&z);
    b.run("fft complex 4096x1024", || {
        signal::cfft(parts.0.clone(), parts.1.clone(), 1, None)
    });
    let a = r([1024, 1024], rng, d);
    let eye = |n: usize| Tensor::<2>::eye(n, d);
    let spd = a.clone().matmul(a.clone().transpose()) + eye(1024) * 1024.0;
    let v = r([1024, 1], rng, d);
    b.run("linalg cholesky 1024", || {
        linalg::cholesky(spd.clone(), false)
    });
    b.run("linalg solve 1024", || {
        linalg::solve::<2, 2, 2>(spd.clone(), v.clone())
    });
    b.run("linalg lu 1024", || upper(b, &a));
    b.run("linalg qr 1024", || linalg::qr(a.clone(), true).0);
    let a = r([512, 512], rng, d);
    b.run("linalg svd 512", || linalg::svd::<2, 1>(a.clone(), 100).1);

    for n in [512, 1024, 2048, 4096] {
        if !b.family(&["linalg"]) {
            continue;
        }
        let rng = &mut Rng::new(n as u64);
        let (a, v) = (r([n, n], rng, d), r([n, 1], rng, d));
        let spd = a.clone().matmul(a.clone().transpose()) + eye(n) * n as f32;
        let near = eye(n) + a.clone() * (0.5 / n as f32);
        if n != 1024 {
            b.run(&format!("linalg cholesky {n}"), || {
                linalg::cholesky(spd.clone(), false)
            });
            b.run(&format!("linalg solve {n}"), || {
                linalg::solve::<2, 2, 2>(spd.clone(), v.clone())
            });
            b.run(&format!("linalg lu {n}"), || upper(b, &a));
            b.run(&format!("linalg qr {n}"), || linalg::qr(a.clone(), true).0);
        }
        b.missing(&[&format!("linalg inverse {n}")]);
        b.run(&format!("linalg det {n}"), || {
            linalg::det::<3, 2, 1>(near.clone().unsqueeze())
        });
        if n != 512 {
            b.run(&format!("linalg svd {n}"), || {
                linalg::svd::<2, 1>(a.clone(), 100).1
            });
        }
    }
    batches(b, 64, "256x64", &mut Rng::new(64));
    b.missing(&["linalg inverse 256x64"]);
}

/// The upper half of `lu`. For the check, also how far the product of the three is from the matrix.
fn upper(b: &Bench, a: &Tensor<2>) -> Tensor<2> {
    let (p, l, u) = linalg::lu::<2, 1>(a.clone());
    if b.values {
        let gap = (p.matmul(l).matmul(u.clone()) - a.clone())
            .abs()
            .max()
            .into_scalar::<f32>();
        eprintln!(
            "lu of {:?}: P L U differs from the matrix by {gap}",
            a.dims()
        );
    }
    u
}

/// 256 systems of `n` equations.
fn batches(b: &Bench, n: usize, size: &str, rng: &mut Rng) {
    if !b.family(&["linalg"]) {
        return;
    }
    let d = &b.d;
    let (a, v) = (r([256, n, n], rng, d), r([256, n, 1], rng, d));
    let eye = || Tensor::<2>::eye(n, d).unsqueeze::<3>();
    let spd = a.clone().matmul(a.clone().swap_dims(1, 2)) + eye() * n as f32;
    let other = if n == 64 {
        eye() + a.clone() * (0.5 / n as f32)
    } else {
        a.clone()
    };
    b.run(&format!("linalg cholesky {size}"), || {
        linalg::cholesky(spd.clone(), false)
    });
    b.run(&format!("linalg solve {size}"), || {
        linalg::solve::<3, 3, 3>(spd.clone(), v.clone())
    });
    b.run(&format!("linalg det {size}"), || {
        linalg::det::<3, 2, 1>(other.clone())
    });
    if n == 64 {
        b.run(&format!("linalg lu {size}"), || {
            linalg::lu::<3, 2>(a.clone()).2
        });
    }
    b.run(&format!("linalg qr {size}"), || {
        linalg::qr(a.clone(), true).0
    });
    b.run(&format!("linalg svd {size}"), || {
        linalg::svd::<3, 2>(a.clone(), 100).1
    });
}

/// Pairs to real and imaginary parts.
fn split(z: &Tensor<3>) -> (Tensor<2>, Tensor<2>) {
    let part = |k| whole(z.clone().select_dim::<2>(2, k));
    (part(0), part(1))
}

fn elementwise(b: &Bench) {
    if !b.family(&["trig", "math", "logic", "act"]) {
        return;
    }
    let (d, rng) = (&b.d, &mut Rng::new(1));
    let (x0, y0) = (r(BIG, rng, d), r(BIG, rng, d));
    let (x, y) = (|| x0.clone(), || y0.clone());
    let (pos0, unit0) = (x().abs() + 0.1, x().tanh() * 0.99);
    let (pos, unit) = (|| pos0.clone(), || unit0.clone());
    let over = pos() + 1.0;
    b.run("trig cos", || x().cos());
    b.run("trig tan", || x().tan());
    b.run("trig asin", || unit().asin());
    b.run("trig acos", || unit().acos());
    b.run("trig atan", || x().atan());
    b.run("trig atan2", || x().atan2(y()));
    b.run("trig sinh", || x().sinh());
    b.run("trig cosh", || x().cosh());
    b.run("trig asinh", || x().asinh());
    b.run("trig acosh", || over.clone().acosh());
    b.run("trig atanh", || unit().atanh());
    b.run("trig hypot", || x().hypot(y()));

    b.run("math sub", || x() - y());
    b.run("math neg", || x().neg());
    b.run("math abs", || x().abs());
    b.run("math sign", || x().sign());
    b.run("math square", || x().square());
    b.missing(&["math erfc", "math logaddexp"]);
    b.run("math log1p", || pos().log1p());
    b.run("math expm1", || x().expm1());
    b.run("math floor", || x().floor());
    b.run("math ceil", || x().ceil());
    b.run("math round", || x().round());
    b.run("math trunc", || x().trunc());
    b.run("math minimum", || x().min_pair(y()));
    b.run("math fmod", || x().fmod(pos()));
    b.run("math remainder", || x().remainder(pos()));
    b.run("math div_trunc", || (x() / pos()).trunc());

    b.run("logic equal", || x().equal(y()));
    b.run("logic less or equal scalar", || x().lower_equal_scalar(0.5));
    b.run("logic is_nan", || x().is_nan());
    b.run("logic is_finite", || x().is_finite());
    b.run("logic is_close", || x().is_close(y(), None, None));
    let mask = x().greater_scalar(-9.0);
    b.run("logic any", || mask.clone().any());
    b.run("logic all", || mask.clone().all());
    b.run("logic all last axis", || mask.clone().all_dim(2));
    let half = y().greater_scalar(0.0);
    b.run("logic and", || mask.clone().bool_and(half.clone()));
    b.run("logic not", || mask.clone().bool_not());

    let slope = r([1024], rng, d);
    b.run("act celu", || act::celu(x(), 1.5));
    b.run("act selu", || act::selu(x()));
    b.run("act prelu", || act::prelu(x(), slope.clone()));
    b.run("act hard_shrink", || act::hard_shrink(x(), 0.5));
    b.run("act soft_shrink", || act::soft_shrink(x(), 0.5));
    b.run("act softsign", || act::softsign(x()));
    b.run("act log_sigmoid", || act::log_sigmoid(x()));
    b.run("act hard_sigmoid", || {
        act::hard_sigmoid(x(), 1.0 / 6.0, 0.5)
    });
    b.run("act tanhshrink", || x() - x().tanh());
    b.run("act threshold", || act::threshold(x(), 0.1, 2.0));
    b.run("act glu", || act::glu(x(), 2));
    b.run("act softmin", || act::softmin(x(), 2));
    b.run("act swiglu", || act::silu(x()) * y());
}

fn integers(b: &Bench) {
    if !b.family(&["int"]) {
        return;
    }
    let d = &b.d;
    let int = |t: Tensor<3, Int>| t.cast(DType::I32);
    let x0 = int(ids(1 << 24, 1_000_003, BIG, d));
    let y0 = int(ids(1 << 24, 1021, BIG, d) + 1);
    let by = int(ids(1 << 24, 13, BIG, d));
    let (x, y) = (|| x0.clone(), || y0.clone());
    b.run("int add", || x() + y());
    b.run("int mul", || x() * y());
    b.run("int add scalar", || x() + 3);
    b.run("int div_trunc", || x() / y());
    b.run("int remainder", || x().remainder(y()));
    b.run("int maximum", || x().max_pair(y()));
    b.run("int greater", || x().greater(y()));
    b.run("int and", || x().bitwise_and(y()));
    b.run("int or", || x().bitwise_or(y()));
    b.run("int xor", || x().bitwise_xor(y()));
    b.run("int not", || x().bitwise_not());
    b.run("int shift left", || x().bitwise_left_shift(by.clone()));
    b.run("int shift right", || x().bitwise_right_shift(by.clone()));
    b.run("int to f32", || x().float());
    b.run("int to u8", || x().cast(DType::U8));
    b.run("int sum last axis", || y().sum_dim(2));
    b.run("int max last axis", || x().max_dim(2));
    b.run("int cumsum last axis", || y().cumsum(2));
    b.run("int sort last axis", || x().sort(2));
}

fn other_types(b: &Bench) {
    let (d, rng) = (&b.d, &mut Rng::new(2));
    for (name, ty) in [
        ("f16", DType::F16),
        ("bf16", DType::BF16),
        ("f64", DType::F64),
    ] {
        let cpu = b.d == Device::flex();
        if !b.family(&[name]) || (ty == DType::F64 && !cpu) {
            continue;
        }
        let shapes = [BIG, BIG];
        let [x32, y32] = shapes.map(|s| r(s, rng, d));
        let (w, s) = (r([1024], rng, d).cast(ty), r([1024], rng, d).cast(ty));
        let row = |what: &str, f: &dyn Fn() -> Tensor<3>| b.run(&format!("{name} {what}"), f);
        let (x0, y0) = (x32.clone().cast(ty), y32.cast(ty));
        let (x, y) = (|| x0.clone(), || y0.clone());
        row("add", &|| x() + y());
        row("mul", &|| x() * y());
        row("add scalar", &|| x() + 1.5);
        row("exp", &|| x().exp());
        row("gelu", &|| act::gelu(x()));
        row("silu", &|| act::silu(x()));
        row("sum last axis", &|| x().sum_dim(2));
        row("softmax", &|| act::softmax(x(), 2));
        row("layer_norm", &|| {
            f::layer_norm(x(), w.clone(), Some(s.clone()), 1e-5)
        });
        row("rms_norm", &|| rms(x(), &w));
        row("transpose", &|| whole(x().swap_dims(1, 2)));
        row("concat", &|| Tensor::cat(vec![x(), y()], 1));
        row("to f32", &|| x().cast(DType::F32));
        row("from f32", &|| x32.clone().cast(ty));
        if ty != DType::F16 {
            for n in [1024, 2048] {
                let (p, q) = (r([n, n], rng, d).cast(ty), r([n, n], rng, d).cast(ty));
                b.run(&format!("{name} matmul {n}"), || {
                    p.clone().matmul(q.clone())
                });
            }
            let (x, w) = (
                r([2, 320, 64, 64], rng, d).cast(ty),
                r([320, 320, 3, 3], rng, d).cast(ty),
            );
            let o = at::<2>(1, 1, 1, 1);
            b.run(&format!("{name} conv2d 3x3 2x320x64x64"), || {
                f::conv2d(x.clone(), w.clone(), None, o.clone())
            });
        }
    }
}

fn reductions(b: &Bench) {
    if !b.family(&["reduce", "scan", "sort", "norm"]) {
        return;
    }
    let d = &b.d;
    let x0 = r(BIG, &mut Rng::new(3), d);
    let x = || x0.clone();
    b.run("reduce max all", || x().max());
    b.run("reduce mean all", || x().mean());
    b.run("reduce min first axis", || x().min_dim(0));
    b.run("reduce argmin middle axis", || x().argmin(1));
    b.run("reduce sum two axes", || x().sum_dims(&[1, 2]));
    b.run("reduce max with indices", || x().max_dim_with_indices(2).1);
    b.run("reduce nan_max", || x().nan_max());
    b.run("reduce norm L1 last axis", || linalg::l1_norm(x(), 2));
    b.run("reduce norm L3 last axis", || linalg::lp_norm(x(), 3.0, 2));
    b.run("reduce median last axis", || x().median(2));
    let near = x() * 1e-3 + 1.0;
    b.run("scan cumsum middle axis", || x().cumsum(1));
    b.run("scan cumprod last axis", || near.clone().cumprod(2));
    b.run("scan cummax last axis", || x().cummax(2));
    b.run("scan cummin first axis", || x().cummin(0));
    b.missing(&[
        "reduce logsumexp first axis",
        "scan logcumsumexp last axis",
        "sort unique 4M",
    ]);
    b.run("sort argsort last axis", || x().argsort(2));
    b.run("sort sort descending middle axis", || {
        x().sort_descending(1)
    });
    b.run("sort topk 5", || x().topk(5, 2));
    b.run("norm softmax middle axis", || act::softmax(x(), 1));
    b.run("norm normalize L2", || {
        linalg::vector_normalize(x(), linalg::Norm::L2, 2, 1e-12)
    });
    let flat: Tensor<2> = x().reshape([1 << 14, 1024]);
    b.run("reduce covariance", || flat.clone().cov(0, 1));
}

fn indices(b: &Bench) {
    if !b.family(&["index", "move", "make", "random"]) {
        return;
    }
    let (d, rng) = (&b.d, &mut Rng::new(4));
    let (x0, y0) = (r(BIG, rng, d), r(BIG, rng, d));
    let (x, y) = (|| x0.clone(), || y0.clone());
    let few = ids(512, 1024, [512], d);
    let half = whole(y().narrow(1, 0, 512));
    let mask = x().greater_scalar(0.0);
    let at = ids(1 << 24, 1024, BIG, d);
    let any: Vec<i32> = (0..1 << 24).map(|_| rng.below(1024) as i32).collect();
    let any: Tensor<3, Int> = Tensor::from_data(TensorData::new(any, BIG), d);
    use IndexingUpdateOp::{Add, Assign, Max};
    b.run("index select middle axis", || x().select(1, few.clone()));
    b.run("index select last axis", || x().select(2, few.clone()));
    b.run("index copy middle axis", || {
        x().select_assign(1, few.clone(), half.clone(), Assign)
    });
    b.run("index add middle axis", || {
        x().select_assign(1, few.clone(), half.clone(), Add)
    });
    b.run("index scatter replace", || {
        x().scatter(1, at.clone(), y(), Assign)
    });
    b.run("index gather random", || x().gather(1, any.clone()));
    b.run("index scatter_add random", || {
        x().scatter(1, any.clone(), y(), Add)
    });
    b.run("index scatter amax random", || {
        x().scatter(1, any.clone(), y(), Max)
    });
    b.run("index scatter replace random", || {
        x().scatter(1, any.clone(), y(), Assign)
    });
    b.run("index mask_select", || x().mask_select(mask.clone()));
    let source = y().mask_select(mask.clone());
    b.run("index mask_scatter", || {
        x().mask_scatter(mask.clone(), source.clone())
    });
    let pairs = Tensor::cat(
        vec![
            ids(1 << 20, 16, [1 << 20, 1], d),
            ids(1 << 20, 1024, [1 << 20, 1], d),
        ],
        1,
    );
    b.run("index gather_nd", || x().gather_nd::<2, 2>(pairs.clone()));
    let classes = ids(1 << 16, 256, [1 << 16], d);
    b.run("index one_hot", || {
        classes.clone().one_hot::<2>(256).float()
    });
    b.run("index slice step 2", || {
        whole(x().slice(s![.., ..;2, ..;2]))
    });
    let part = whole(y().narrow(1, 0, 512).narrow(2, 0, 512));
    b.run("index slice_assign", || {
        x().slice_assign(s![.., 256..768, 256..768], part.clone())
    });

    b.run("move narrow", || whole(x().narrow(2, 100, 800)));
    b.run("move expand", || whole(x().narrow(0, 0, 1).expand(BIG)));
    b.run("move stack", || Tensor::stack::<4>(vec![x(), y()], 1));
    b.run("move concat last axis", || Tensor::cat(vec![x(), y()], 2));
    b.run("move split", || {
        let parts = x().split(256, 2);
        parts[0].clone() + parts[3].clone()
    });
    b.run("move tril", || x().tril(0));
    b.run("move flip last axis", || x().flip([2]));
    b.run("move pad reflect", || {
        x().pad([(8, 8), (8, 8)], PadMode::Reflect)
    });
    b.run("move pad edge", || x().pad([(8, 8), (8, 8)], PadMode::Edge));
    b.missing(&["move diagonal", "move pad circular"]);

    b.run("make zeros", || whole(Tensor::<3>::zeros(BIG, d)));
    b.run("make full", || whole(Tensor::<3>::full(BIG, 1.5, d)));
    b.run("make arange 16.8M", || {
        Tensor::<1, Int>::arange(0..1 << 24, d)
    });
    b.run("make eye 4096", || Tensor::<2>::eye(4096, d));
    b.run("make tril_mask 4096", || {
        // True where forja has false.
        let mask = Tensor::<2, Bool>::tril_mask([4096, 4096], 0, d);
        if b.values { mask.bool_not() } else { mask }
    });
    let line = Tensor::<1, Int>::arange(0..4096, d);
    b.run("make meshgrid 4096", || {
        let [i, j] = grid::meshgrid(&[line.clone(), line.clone()], grid::GridIndexing::Matrix);
        i + j
    });
    b.run("make from host memory", || {
        Tensor::<3>::from_data(TensorData::new(vec![1.0f32; 1 << 24], BIG), d)
    });

    let (drop, tracked) = (nn::DropoutConfig::new(0.1).init(), x().autodiff());
    b.run("random dropout", || drop.forward(tracked.clone()));
    let weights: Tensor<2> = x().narrow(0, 0, 4).abs().reshape([4096, 1024]);
    b.run("random categorical 4096x1024", || {
        weights.clone().categorical(1)
    });
}

fn layers(b: &Bench) {
    let (d, rng) = (&b.d, &mut Rng::new(5));
    if b.family(&["norm", "resize", "pool", "move"]) {
        let x0 = r([16, 64, 224, 224], rng, d);
        let x = || x0.clone();
        let full = |v: f32| Tensor::<1>::full([64], v, d);
        let (one, zero) = (full(1.0), full(0.0));
        b.run("norm batch_norm training", || {
            f::batch_norm_train(x(), one.clone(), zero.clone(), 1e-5).output
        });
        let still = || {
            f::batch_norm(
                x(),
                one.clone(),
                zero.clone(),
                zero.clone(),
                one.clone(),
                1e-5,
            )
        };
        b.run("norm batch_norm inference", still);
        let mut norm = nn::InstanceNormConfig::new(64).init(d);
        (norm.gamma, norm.beta) = (
            Some(Param::from_tensor(r([64], rng, d))),
            Some(Param::from_tensor(r([64], rng, d))),
        );
        b.run("norm instance_norm", || norm.forward(x()));
        let near = nn::LocalResponseNormConfig::new(5).init();
        b.run("norm local_response 5", || near.forward(x()));
        b.run("pool max with indices 2x2", || {
            f::max_pool2d_with_indices(x(), max(2, 2, 0)).1
        });
        b.missing(&["pool max_unpool 2x2", "resize bilinear antialias half"]);
        b.run("pool avg 3x3 stride 1", || f::avg_pool2d(x(), avg(3, 1, 1)));
        b.run("pool max 5x5 stride 1", || f::max_pool2d(x(), max(5, 1, 2)));
        b.run("pool adaptive avg 7x7", || {
            f::adaptive_avg_pool2d(x(), [7, 7])
        });
        let two = pool::LpPool2dConfig::new([2, 2]).init();
        b.run("pool L2 2x2", || two.forward(x()));
        let line: Tensor<3> = x().reshape([16, 64, 224 * 224]);
        b.run("pool max 1d 2", || {
            f::max_pool1d(line.clone(), MaxPoolOptions::new([2]))
        });
        let shuffle = nn::PixelUnshuffleConfig::new(2).init();
        b.run("move pixel_unshuffle", || whole(shuffle.forward(x())));
        let part = whole(x().narrow(0, 0, 4));
        let o = UnfoldOptions::new([1, 1], [1, 1], [1, 1]);
        b.run("move unfold 3x3", || {
            f::unfold4d(part.clone(), [3, 3], o.clone())
        });
        let columns = f::unfold4d(part.clone(), [3, 3], o.clone());
        b.run("move fold 3x3", || {
            f::fold4d(columns.clone(), [224, 224], [3, 3], o.clone())
        });
        b.run("resize bilinear half", || {
            interpolate(
                &x0,
                112,
                InterpolateMode::Bilinear {
                    coordinate_transform: HALF,
                },
            )
        });
    }
    if b.family(&["recurrent"]) {
        let x = r([16, 256, 512], rng, d);
        let net = grus(&weights(3, 512, 512, 2, 2, rng, d), d);
        b.run("recurrent GRU 2x512 bidirectional", || {
            net.iter().fold(x.clone(), |x, l| l.forward(x, None).0)
        });
        let w = weights(1, 512, 512, 2, 2, rng, d);
        let net: Vec<nn::BiRnn> = (w.chunks(2))
            .map(|w| {
                let mut l = nn::BiRnnConfig::new(w[0].0.dims()[1], 512, true).init(d);
                (l.forward, l.reverse) = (rnn_of(&w[0], d), rnn_of(&w[1], d));
                l
            })
            .collect();
        b.run("recurrent RNN 2x512 bidirectional", || {
            net.iter().fold(x.clone(), |x, l| l.forward(x, None).0)
        });
        let wide = r([16, 256, 1024], rng, d);
        let net = grus(&weights(3, 1024, 1024, 2, 2, rng, d), d);
        b.run("recurrent GRU 2x1024 bidirectional", || {
            net.iter().fold(wide.clone(), |x, l| l.forward(x, None).0)
        });
        let net = lstms(&weights(4, 1024, 1024, 2, 2, rng, d), d);
        b.run("recurrent LSTM 2x1024 bidirectional", || {
            net.iter().fold(wide.clone(), |x, l| l.forward(x, None).0)
        });
        let net = lstm_of(&weights(4, 80, 128, 1, 1, rng, d)[0], d);
        let x = r([1, 100, 80], rng, d);
        b.run("recurrent LSTM 1x128 batch 1", || {
            net.forward(x.clone(), None).0
        });
    }
    if b.family(&["conv"]) {
        let mut two = |name: &str, x: [usize; 4], w: [usize; 4], o: ConvOptions<2>| {
            let (x, w) = (r(x, rng, d), r(w, rng, d));
            b.run(name, || f::conv2d(x.clone(), w.clone(), None, o.clone()));
        };
        two(
            "conv2d groups 32 3x3 16x256x56x56",
            [16, 256, 56, 56],
            [256, 8, 3, 3],
            at(1, 1, 1, 32),
        );
        two(
            "conv2d 5x5 8x64x128x128",
            [8, 64, 128, 128],
            [64, 64, 5, 5],
            at(2, 1, 1, 1),
        );
        two(
            "conv2d small 3x3 1x1x28x28",
            [1, 1, 28, 28],
            [16, 1, 3, 3],
            at(0, 1, 1, 1),
        );
        let (x, w) = (r([8, 512, 3000], rng, d), r([512, 1, 31], rng, d));
        b.run("conv1d depthwise 31 8x512x3000", || {
            f::conv1d(x.clone(), w.clone(), None, at::<1>(15, 1, 1, 512))
        });
        let (x, w) = (r([8, 256, 1500], rng, d), r([256, 128, 16], rng, d));
        let o = ConvTransposeOptions::new([8], [4], [0], [1], 1);
        b.run("conv1d transposed 16 stride 8", || {
            f::conv_transpose1d(x.clone(), w.clone(), None, o.clone())
        });
        let (x, w) = (r([4, 64, 64, 64], rng, d), r([64, 64, 3, 3], rng, d));
        let (offset, mask) = (
            r([4, 18, 64, 64], rng, d),
            act::sigmoid(r([4, 9, 64, 64], rng, d)),
        );
        let o = DeformConvOptions::new([1, 1], [1, 1], [1, 1], 1, 1);
        b.run("conv2d deformable 3x3 4x64x64x64", || {
            f::deform_conv2d(
                x.clone(),
                offset.clone(),
                w.clone(),
                Some(mask.clone()),
                None,
                o.clone(),
            )
        });
    }
}

fn sample(
    x: &Tensor<4>,
    grid: &Tensor<4>,
    mode: GridSampleMode,
    edge: GridSamplePaddingMode,
) -> Tensor<4> {
    let o = GridSampleOptions::new(mode)
        .with_padding_mode(edge)
        .with_align_corners(false);
    x.clone().grid_sample_2d(grid.clone(), o)
}

fn pictures(b: &Bench) {
    let (d, rng) = (&b.d, &mut Rng::new(6));
    if b.family(&["sample"]) {
        let x = r([8, 32, 256, 256], rng, d);
        let grid = uniform(-1.1, 1.1, [8, 256, 256, 2], rng, d);
        b.run("sample grid bilinear", || {
            sample(
                &x,
                &grid,
                GridSampleMode::Bilinear,
                GridSamplePaddingMode::Zeros,
            )
        });
        if b.d != Device::flex() {
            b.missing(&["sample grid nearest"]); // «Unsupported grid_sample interpolation mode»
        } else {
            b.run("sample grid nearest", || {
                sample(
                    &x,
                    &grid,
                    GridSampleMode::Nearest,
                    GridSamplePaddingMode::Border,
                )
            });
        }
        // Its `affine_grid_2d` puts the corners elsewhere (`align_corners`).
        b.missing(&[
            "sample grid bicubic",
            "sample affine_grid 8x256x256",
            "sample roi_align 1000 boxes",
        ]);
        r([8, 2, 3], rng, d);
        let (corner, size) = (
            uniform(0.0, 150.0, [1000, 2], rng, d),
            uniform(20.0, 100.0, [1000, 2], rng, d),
        );
        let boxes = Tensor::cat(vec![corner.clone(), corner + size], 1);
        let scores = uniform(0.0, 1.0, [1000], rng, d);
        let o = vision::NmsOptions {
            iou_threshold: 0.5,
            score_threshold: 0.0,
            max_output_boxes: 0,
        };
        b.run("sample nms 1000 boxes", || {
            vision::Nms::nms(boxes.clone(), scores.clone(), o)
        });
    }
    if b.family(&["fft"]) {
        let z = split(&r([4096, 1024, 2], rng, d));
        b.run("fft inverse 4096x1024", || {
            signal::ifft(z.0.clone(), z.1.clone(), 1, None)
        });
        let x = r([4096, 1024], rng, d);
        b.run("fft real 4096x1024", || signal::rfft(x.clone(), 1, None));
        let half = signal::rfft(x.clone(), 1, None);
        b.run("fft real inverse 4096x1024", || {
            signal::irfft(half.0.clone(), half.1.clone(), 1, Some(1024))
        });
        let k = split(&r([1024, 1000, 2], rng, d));
        b.run("fft complex 1024x1000", || {
            signal::cfft(k.0.clone(), k.1.clone(), 1, None)
        });
        let k = split(&r([64, 1021, 2], rng, d));
        b.run("fft complex prime 64x1021", || {
            signal::cfft(k.0.clone(), k.1.clone(), 1, None)
        });
        let k = split(&r([1, 1 << 20, 2], rng, d));
        b.run("fft complex 1M points", || {
            signal::cfft(k.0.clone(), k.1.clone(), 1, None)
        });
        let audio = r([8, 480_000], rng, d);
        let window = signal::hann_window(400, true, d);
        let o = signal::StftOptions {
            n_fft: 400,
            hop_length: 160,
            win_length: None,
            center: true,
            onesided: true,
        };
        if b.wants("fft inverse STFT 8x30 s") {
            let spectrum = signal::stft(audio, Some(window.clone()), o);
            b.run("fft inverse STFT 8x30 s", || {
                signal::istft(spectrum.clone(), Some(window.clone()), None, o)
            });
        }
    }
}

fn more_products(b: &Bench) {
    let (d, rng) = (&b.d, &mut Rng::new(7));
    if b.family(&["einsum"]) {
        let (x, y) = (r([64, 256, 256], rng, d), r([64, 256, 256], rng, d));
        let t = |t: &Tensor<3>| t.clone();
        b.run("einsum bij,bjk->bik", || -> Tensor<3> {
            einsum!("bij,bjk->bik", t(&x), t(&y))
        });
        b.run("einsum bij,bij->b", || -> Tensor<1> {
            einsum!("bij,bij->b", t(&x), t(&y))
        });
        b.run("einsum bii->b", || -> Tensor<1> {
            einsum!("bii->b", t(&x))
        });
        let (q, k) = (r([8, 512, 8, 64], rng, d), r([8, 512, 8, 64], rng, d));
        b.run("einsum bqhd,bkhd->bhqk", || -> Tensor<4> {
            einsum!("bqhd,bkhd->bhqk", q.clone(), k.clone())
        });
        let (u, v) = (r([4096], rng, d), r([4096], rng, d));
        b.run("einsum i,j->ij", || -> Tensor<2> {
            einsum!("i,j->ij", u.clone(), v.clone())
        });
    }
    if b.family(&["linalg", "distance"]) {
        batches(b, 32, "256 of 32", rng);
        let (x, y) = (r(BIG, rng, d), r(BIG, rng, d));
        b.run("linalg trace", || linalg::trace::<3, 2>(x.clone()));
        let (p, q) = (r([1 << 22, 3], rng, d), r([1 << 22, 3], rng, d));
        b.run("linalg cross 4M", || p.clone().cross(q.clone(), 1));
        b.run("distance cosine_similarity", || {
            linalg::cosine_similarity(x.clone(), y.clone(), 2, Some(1e-8))
        });
        let far = nn::PairwiseDistanceConfig::new().init();
        b.run("distance pairwise L2", || {
            let flat = |t: &Tensor<3>| t.clone().reshape([1 << 14, 1024]);
            far.forward(flat(&x), flat(&y))
        });
    }
    if b.family(&["attention", "matmul"]) {
        let q = r([8, 16, 1024, 64], rng, d);
        // True hides, against forja.
        let hide = Tensor::<2, Bool>::tril_mask([1024, 1024], 0, d)
            .unsqueeze::<4>()
            .expand([8, 16, 1024, 1024]);
        let q0 = || q.clone();
        let masked = || {
            f::attention(
                q0(),
                q0(),
                q0(),
                Some(hide.clone()),
                None,
                None,
                plain(false),
            )
        };
        b.run("attention masked 8x16 heads, 1024", masked);
        let (one, past) = (r([1, 16, 1, 64], rng, d), r([1, 16, 2048, 64], rng, d));
        let next = || {
            f::attention(
                one.clone(),
                past.clone(),
                past.clone(),
                None,
                None,
                None,
                plain(false),
            )
        };
        b.run("attention 1 token against 2048", next);
        let mut two = |name: &str, x: [usize; 2], w: [usize; 2]| {
            let (x, w) = (r(x, rng, d), r(w, rng, d));
            b.run(name, || x.clone().matmul(w.clone()));
        };
        two("matmul vector by matrix 4096", [1, 4096], [4096, 4096]);
        two("matmul thin 4096x32x4096", [4096, 32], [32, 4096]);
        two("matmul long inner 32x65536x32", [32, 65536], [65536, 32]);
        let whole = ids(1 << 20, 100, [1024, 1024], d).cast(DType::I32);
        b.run("matmul i32 1024", || whole.clone().matmul(whole.clone()));
    }
}

fn losses(b: &Bench) {
    if !b.family(&["loss", "grad"]) {
        return;
    }
    let (d, rng) = (&b.d, &mut Rng::new(8));
    let mean = || Reduction::Mean;
    let n = [4096, 1024];
    let (x, y, z) = (r(n, rng, d), r(n, rng, d), r(n, rng, d));
    let (p, q, var) = (
        act::sigmoid(x.clone()),
        act::sigmoid(y.clone()),
        z.clone().abs() + 0.1,
    );
    let (log_p, target_p) = (act::log_softmax(x.clone(), 1), act::softmax(y.clone(), 1));
    let sign = y.clone().greater_scalar(0.0).float() * 2.0 - 1.0;
    let class = ids(4096, 1024, [4096], d);
    let first = |t: &Tensor<2>| -> Tensor<1> { whole(t.clone().select_dim::<1>(1, 0)) };
    let side = first(&sign);
    let side_int = side.clone().int();
    let (near, far) = (first(&x), first(&y));
    let steps = r([500, 16, 64], rng, d);
    let labels: Vec<i32> = (0..800).map(|i| i * 7919 % 63 + 1).collect();
    let labels: Tensor<2, Int> = Tensor::from_data(TensorData::new(labels, [16, 50]), d);
    let same = |n: usize, v: usize| Tensor::<1, Int>::full([n], v as i64, d);

    // Every tensor on the device that records gradients goes in with one of these, or Burn does not mix them.
    type Loss<'a, const D: usize> =
        Box<dyn Fn(Tensor<D>, &dyn Fn(&Tensor<2>) -> Tensor<2>) -> Tensor<1> + 'a>;
    let cross = CrossEntropyLossConfig::new().init(d);
    let smooth = CrossEntropyLossConfig::new()
        .with_smoothing(Some(0.1))
        .init(d);
    let rows: Vec<(&str, &Tensor<2>, Loss<2>)> = vec![
        (
            "mse",
            &x,
            Box::new(|x, on| MseLoss::new().forward(x, on(&y), mean())),
        ),
        (
            "l1",
            &x,
            Box::new(|x, on| LpLossConfig::l1().forward(x, on(&y), mean())),
        ),
        (
            "huber",
            &x,
            Box::new(|x, on| HuberLossConfig::new(1.0).init().forward(x, on(&y), mean())),
        ),
        (
            "smooth_l1",
            &x,
            Box::new(|x, on| {
                SmoothL1LossConfig::new()
                    .with_beta(0.5)
                    .init()
                    .forward_with_reduction(x, on(&y), mean())
            }),
        ),
        (
            "gaussian_nll",
            &x,
            Box::new(|x, on| {
                GaussianNLLLossConfig::new()
                    .init()
                    .forward(x, on(&y), on(&var), mean())
            }),
        ),
        (
            "poisson_nll",
            &x,
            Box::new(|x, on| {
                PoissonNllLossConfig::new()
                    .init()
                    .forward(x, on(&var), mean())
            }),
        ),
        // Its layer takes classes, not probabilities.
        (
            "bce",
            &p,
            Box::new(|p, on| {
                (on(&q) * p.clone().log() + (on(&q).neg() + 1.0) * p.neg().log1p())
                    .mean()
                    .neg()
            }),
        ),
        (
            "bce_with_logits",
            &x,
            Box::new(|x, on| (act::softplus(x.clone(), 1.0) - x * on(&q)).mean()),
        ),
        (
            "kl_div",
            &log_p,
            Box::new(|l, on| {
                KLDivLossConfig::new()
                    .init()
                    .forward(l, on(&target_p), Reduction::BatchMean)
            }),
        ),
        (
            "cross_entropy",
            &x,
            Box::new(|x, _| cross.forward(x.clone(), class.clone().to_device(&x.device()))),
        ),
        (
            "cross_entropy smoothed",
            &x,
            Box::new(|x, _| smooth.forward(x.clone(), class.clone().to_device(&x.device()))),
        ),
        (
            "cross_entropy soft targets",
            &x,
            Box::new(|x, on| {
                (on(&target_p) * act::log_softmax(x, 1))
                    .sum_dim(1)
                    .mean()
                    .neg()
            }),
        ),
        (
            "nll",
            &log_p,
            Box::new(|l, _| {
                let at = class.clone().to_device(&l.device()).unsqueeze_dim::<2>(1);
                l.gather(1, at).mean().neg()
            }),
        ),
        (
            "hinge_embedding",
            &x,
            Box::new(|x, on| {
                HingeEmbeddingLossConfig::new()
                    .init()
                    .forward(x, on(&sign), mean())
            }),
        ),
        (
            "soft_margin",
            &x,
            Box::new(|x, on| SoftMarginLoss::new().forward(x, on(&sign), mean())),
        ),
        (
            "multi_margin",
            &x,
            Box::new(|x, _| {
                MultiMarginLossConfig::new().init().forward(
                    x.clone(),
                    class.clone().to_device(&x.device()),
                    mean(),
                )
            }),
        ),
        (
            "triplet_margin",
            &x,
            Box::new(|x, on| {
                TripletMarginLossConfig::new()
                    .init()
                    .forward(x, on(&y), on(&z), mean())
            }),
        ),
        (
            "cosine_embedding",
            &x,
            Box::new(|x, on| {
                let side = side_int.clone().to_device(&x.device());
                CosineEmbeddingLossConfig::new()
                    .with_margin(0.1)
                    .init()
                    .forward(x, on(&y), side)
            }),
        ),
    ];
    let rank = |a: Tensor<1>, on: &dyn Fn(&Tensor<1>) -> Tensor<1>| {
        MarginRankingLossConfig::new()
            .with_margin(0.1)
            .init()
            .forward(a, on(&far), on(&side), mean())
    };
    let ctc = |s: Tensor<3>, labels: &Tensor<2, Int>| {
        let ([steps, batch, _], count, on) = (s.dims(), labels.dims()[1], s.device());
        let same = |v| same(batch, v).to_device(&on);
        let s = act::log_softmax(s, 2);
        CTCLossConfig::new().init().forward_with_reduction(
            s,
            labels.clone().to_device(&on),
            same(steps),
            same(count),
            mean(),
        )
    };
    for (name, x, f) in &rows {
        b.run(&format!("loss {name}"), || f((*x).clone(), &|t| t.clone()));
    }
    b.run("loss margin_ranking", || rank(near.clone(), &|t| t.clone()));
    b.run("loss CTC 16x500, 50 labels", || ctc(steps.clone(), &labels));
    for (name, x, f) in &rows {
        let x = leaf(x);
        b.run(&format!("grad loss {name}"), || {
            slopes(f(x.clone(), &|t| t.clone().autodiff()), &x)
        });
    }
    let a = leaf(&near);
    b.run("grad loss margin_ranking", || {
        slopes(rank(a.clone(), &|t| t.clone().autodiff()), &a)
    });
    let s = leaf(&steps);
    b.run("grad loss CTC 16x500, 50 labels", || {
        slopes(ctc(s.clone(), &labels), &s)
    });

    for (op, batch, steps, classes, count) in [
        ("CTC", 16, 500, 32, 100),
        ("CTC", 1, 1500, 32, 200),
        ("CTC", 16, 250, 5000, 50),
        ("RNN-T", 8, 200, 512, 40),
        ("RNN-T", 4, 100, 4096, 20),
    ] {
        let name = format!("grad loss {op} {batch}x{steps}x{classes}, {count} labels");
        let labels = ids(batch * count, classes - 1, [batch, count], d) + 1;
        if op == "CTC" {
            let x = leaf(&r([steps, batch, classes], rng, d));
            b.run(&name, || slopes(ctc(x.clone(), &labels), &x));
        } else {
            let x = leaf(&r([batch, steps, count + 1, classes], rng, d));
            let on = x.device();
            let same = |v| same(batch, v).to_device(&on);
            let (labels, rnnt) = (labels.to_device(&on), RNNTLossConfig::new().init());
            b.run(&name, || {
                slopes(
                    rnnt.forward_with_reduction(
                        x.clone(),
                        labels.clone(),
                        same(steps),
                        same(count),
                        mean(),
                    ),
                    &x,
                )
            });
        }
    }

    let on = d.clone().autodiff();
    let img = leaf(&r([4, 64, 64, 64], rng, d));
    let full = |v: f32| Tensor::<1>::full([64], v, &on);
    b.run("grad batch_norm", || {
        slopes(
            f::batch_norm_train(img.clone(), full(1.0), full(0.0), 1e-5)
                .output
                .square(),
            &img,
        )
    });
    b.run("grad avg_pool 2x2", || {
        slopes(f::avg_pool2d(img.clone(), avg(2, 2, 0)), &img)
    });
    let w = leaf(&r([64, 32, 4, 4], rng, d));
    b.run("grad conv2d transposed 4x4 stride 2", || {
        slopes(transposed(&img, &w), &w)
    });
    let grid = uniform(-1.0, 1.0, [4, 64, 64, 2], rng, d).autodiff();
    let picture = || {
        slopes(
            sample(
                &img,
                &grid,
                GridSampleMode::Bilinear,
                GridSamplePaddingMode::Zeros,
            ),
            &img,
        )
    };
    b.run("grad grid_sample", picture);
    let q = leaf(&r([4, 8, 512, 64], rng, d));
    let attend = || {
        slopes(
            f::attention(
                q.clone(),
                q.clone(),
                q.clone(),
                None,
                None,
                None,
                plain(false),
            ),
            &q,
        )
    };
    b.run("grad attention 4x8 heads, 512", attend);
    let table = leaf(&r([32000, 512], rng, d));
    let tokens = ids(4096, 32000, [8, 512], d).to_device(&on);
    b.run("grad embedding", || {
        slopes(f::embedding(table.clone(), tokens.clone()), &table)
    });
    let track = |w: Vec<Four>| {
        w.into_iter()
            .map(|w| {
                (
                    w.0.autodiff(),
                    w.1.autodiff(),
                    w.2.autodiff(),
                    w.3.autodiff(),
                )
            })
            .collect::<Vec<_>>()
    };
    let net = lstm_of(&track(weights(4, 128, 128, 1, 1, rng, d))[0], &on);
    let x = leaf(&r([16, 64, 128], rng, d));
    b.run("grad LSTM 1x128, 16x64", || {
        slopes(net.forward(x.clone(), None).0, &x)
    });
    let net = gru_of(&track(weights(3, 128, 128, 1, 1, rng, d))[0], &on);
    b.run("grad GRU 1x128, 16x64", || {
        slopes(net.forward(x.clone(), None), &x)
    });
}

type Model = Vec<Param<Tensor<2>>>;

fn optimizers(b: &Bench) {
    if !b.family(&["optim"]) {
        return;
    }
    let (d, rng) = (&b.d.clone().autodiff(), &mut Rng::new(9));
    let half = |momentum, nesterov| optim::momentum::MomentumConfig {
        momentum,
        dampening: 0.0,
        nesterov,
    };
    for (size, count, side) in [("16.8M", 1, 4096), ("100 of 256x256", 100, 256)] {
        let shape = [side, side];
        let grads: Vec<Tensor<2>> = (0..count).map(|_| r(shape, rng, &b.d)).collect();
        // forja's constants, which are PyTorch's; Burn's own are others for some.
        let kinds: [(&str, ModuleOptimizer); 10] = [
            (
                "SGD momentum",
                optim::SgdConfig::new()
                    .with_momentum(Some(half(0.9, false)))
                    .init(),
            ),
            ("Adam", optim::AdamConfig::new().with_epsilon(1e-8).init()),
            (
                "AdamW",
                optim::AdamWConfig::new()
                    .with_epsilon(1e-8)
                    .with_weight_decay(0.01)
                    .init(),
            ),
            (
                "AdaGrad",
                optim::AdaGradConfig::new().with_epsilon(1e-10).init(),
            ),
            (
                "RMSprop",
                optim::RmsPropConfig::new()
                    .with_momentum(0.0)
                    .with_epsilon(1e-8)
                    .init(),
            ),
            (
                "Adafactor",
                optim::AdafactorConfig::new()
                    .with_relative_step(false)
                    .init(),
            ),
            ("Muon", {
                let decay = optim::decay::WeightDecayConfig { penalty: 0.1 };
                optim::MuonConfig::new()
                    .with_weight_decay(Some(decay))
                    .init()
            }),
            ("LAMB", optim::LambConfig::new().init()),
            ("Adan", optim::AdanConfig::new().init()),
            ("Lion", optim::LionConfig::new().init()),
        ];
        for (kind, optimizer) in kinds {
            let name = format!("optim {kind} {size}");
            if name == "optim Muon 16.8M" {
                continue;
            }
            let model: Model = (0..count)
                .map(|_| Param::initialized(ParamId::new(), r(shape, rng, d).require_grad()))
                .collect();
            step(b, &name, model, &grads, optimizer, 1);
        }
    }
}

fn step(
    b: &Bench,
    name: &str,
    model: Model,
    grads: &[Tensor<2>],
    optimizer: ModuleOptimizer,
    times: usize,
) {
    let state = RefCell::new((Some(model), optimizer));
    b.run(name, || {
        let (model, optimizer) = &mut *state.borrow_mut();
        for _ in 0..times {
            let mut given = GradientsParams::new();
            let now = model.take().unwrap();
            now.iter()
                .zip(grads)
                .for_each(|(p, g)| given.register(p.id, g.clone()));
            *model = Some(optimizer.step(1e-3, now, given));
        }
        model.as_ref().unwrap().last().unwrap().val().inner()
    });
}

fn small(b: &Bench) {
    if !b.family(&["small"]) {
        return;
    }
    let (d, rng) = (&b.d, &mut Rng::new(10));
    for (size, m, n) in [("128x10", 128, 10), ("64x256", 64, 256)] {
        let x0 = r([m, n], rng, d);
        let x = || x0.clone();
        let w = r([n, n], rng, d) * (1.0 / (n as f32).sqrt());
        let (scale, shift) = (Tensor::<1>::ones([n], d), Tensor::<1>::zeros([n], d));
        let mask = x().greater_scalar(0.0);
        let at = ids(m, m, [m], d);
        let chain = |name: &str, f: &dyn Fn(Tensor<2>) -> Tensor<2>| {
            b.run(&format!("small 100 {name} {size}"), || {
                (0..100).fold(x(), |y, _| f(y))
            });
        };
        chain("add", &|y| y + x());
        chain("mul scalar", &|y| y * 0.99);
        chain("tanh", &|y| y.tanh());
        chain("gelu", &|y| act::gelu(y));
        chain("where", &|y| x().mask_where(mask.clone(), y));
        chain("softmax", &|y| act::softmax(y, 1));
        chain("log_softmax", &|y| act::log_softmax(y, 1));
        chain("layer_norm", &|y| {
            f::layer_norm(y, scale.clone(), Some(shift.clone()), 1e-5)
        });
        chain("sum and add", &|y| x() + y.sum_dim(1));
        chain("sum all and add", &|y| x() + y.sum().unsqueeze());
        chain("max and add", &|y| x() + y.max_dim(1));
        chain("matmul", &|y| y.matmul(w.clone()));
        chain("index select", &|y| y.select(0, at.clone()));
        chain("concat and narrow", &|y| {
            Tensor::cat(vec![y, x()], 0).narrow(0, 5, m)
        });

        let on = d.clone().autodiff();
        let class = ids(m, n, [m], d).to_device(&on);
        let (cross, tracked) = (CrossEntropyLossConfig::new().init(&on), leaf(&x0));
        b.run(&format!("small grad cross_entropy {size}"), || {
            slopes(cross.forward(tracked.clone(), class.clone()), &tracked)
        });
        let (weight, still) = (leaf(&w), x().autodiff());
        b.run(&format!("small grad linear and gelu {size}"), || {
            slopes(act::gelu(still.clone().matmul(weight.clone())), &weight)
        });
        let model = vec![Param::initialized(ParamId::new(), leaf(&x0))];
        let adam = optim::AdamConfig::new().with_epsilon(1e-8).init();
        step(
            b,
            &format!("small 100 Adam steps {size}"),
            model,
            &[x() * 0.1],
            adam,
            100,
        );
    }
}

fn gradients(b: &Bench) {
    if !b.family(&["grad"]) {
        return;
    }
    let (d, rng) = (&b.d, &mut Rng::new(14));
    let (x, w) = (leaf(&r(BIG, rng, d)), leaf(&r([1024, 1024], rng, d)));
    b.run("grad linear 1024", || {
        both(f::linear(x.clone(), w.clone(), None).sum(), &x, &w)
    });
    b.run("grad gelu", || slopes(act::gelu(x.clone()), &x));
    b.run("grad softmax", || {
        slopes(act::softmax(x.clone(), 2).square(), &x)
    });
    let (s, t) = (r([1024], rng, d).autodiff(), r([1024], rng, d).autodiff());
    b.run("grad layer_norm", || {
        slopes(
            f::layer_norm(x.clone(), s.clone(), Some(t.clone()), 1e-5).square(),
            &x,
        )
    });
    let logits = leaf(&r([2048, 32000], rng, d));
    let on = d.clone().autodiff();
    let (cross, class) = (
        CrossEntropyLossConfig::new().init(&on),
        ids(2048, 32000, [2048], d).to_device(&on),
    );
    b.run("grad cross_entropy 2048x32000", || {
        slopes(cross.forward(logits.clone(), class.clone()), &logits)
    });
    let img = leaf(&r([16, 64, 112, 112], rng, d));
    b.run("grad max_pool 2x2", || {
        slopes(f::max_pool2d(img.clone(), max(2, 2, 0)), &img)
    });
}
