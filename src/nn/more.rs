//! Convolutions of any rank, normalizations, recurrent layers, attention and rotary embeddings.
//! Names and layouts of parameters follow PyTorch.

use super::*;
use crate::{ConvOptions, no_grad};

/// Convolution over 1 to 3 spatial axes: PyTorch's `Conv1d`, `Conv2d` and `Conv3d`.
pub struct Conv {
    /// `[output, input / groups, kernel..]`.
    pub weight: Param,
    /// `[output]`.
    pub bias: Option<Param>,
    /// Stride, padding, dilation and groups.
    pub options: ConvOptions,
    /// With an adapter, `weight` and `bias` are frozen: see [`Conv::add_lora`].
    pub lora: Option<Lora>,
}

impl Conv {
    /// One size of `kernel` per spatial axis. `groups` divides `input` and `output`. Set the other
    /// options in `options`.
    pub fn new(
        input: usize,
        output: usize,
        kernel: &[usize],
        groups: usize,
        bias: bool,
        rng: &mut Rng,
        device: &Device,
    ) -> Conv {
        let fan_in = input / groups * kernel.iter().product::<usize>();
        let shape = [&[output, input / groups][..], kernel].concat();
        Conv {
            weight: init(&shape, fan_in, rng, device),
            bias: bias.then(|| init(&[output], fan_in, rng, device)),
            options: ConvOptions::default().groups(groups),
            lora: None,
        }
    }
}

/// `y + b` with `b` along axis 1 of `y`.
fn add_channels(y: Tensor, bias: Option<Tensor>) -> Tensor {
    match bias {
        Some(b) => {
            let mut shape = vec![1; y.rank()];
            shape[1] = b.len();
            &y + &b.reshape(&shape)
        }
        None => y,
    }
}

impl Conv {
    /// The layer with other options than its own.
    pub(super) fn run(&self, x: &Tensor, options: &ConvOptions) -> Tensor {
        // An adapter needs the values of the weight.
        let quantized = self
            .lora
            .is_none()
            .then(|| self.weight.quantized_conv(x, || options.clone()));
        let y = quantized.flatten().unwrap_or_else(|| {
            adapted_conv(x, &self.weight, self.lora.as_ref(), |x, w| x.conv(w, options))
        });
        let bias = self.bias.as_ref().map(Param::get);
        // With an adapter the layer's own bias is frozen too.
        let bias = bias.map(|b| if self.lora.is_some() { b.detach() } else { b });
        add_channels(y, bias)
    }
}

impl Module for Conv {
    fn forward(&self, x: &Tensor) -> Tensor {
        let _layer = crate::profile::layer(self);
        self.run(x, &self.options)
    }
    fn params(&self) -> Vec<(String, Param)> {
        let mut params = weight_bias(&self.weight, &self.bias);
        params.extend(self.lora.iter().flat_map(Lora::params));
        params
    }
    fn set_training(&mut self, training: bool) {
        if let Some(l) = &mut self.lora {
            l.set_training(training);
        }
    }
    fn rng(&self) -> Option<&Mutex<Rng>> {
        self.lora.as_ref()?.rng()
    }
    fn lora_slot(&mut self) -> Option<&mut dyn LoraTarget> {
        Some(self)
    }
}

/// Transposed convolution: PyTorch's `ConvTranspose1d` to `3d`, weight `[in, out / groups, ..]`.
pub struct ConvTranspose {
    /// `[input, output / groups, kernel..]`.
    pub weight: Param,
    /// `[output]`.
    pub bias: Option<Param>,
    /// Stride, padding, dilation, groups and output padding.
    pub options: ConvOptions,
}

impl ConvTranspose {
    /// One size of `kernel` per spatial axis. `groups` divides `input` and `output`. Set the other
    /// options in `options`.
    pub fn new(
        input: usize,
        output: usize,
        kernel: &[usize],
        groups: usize,
        bias: bool,
        rng: &mut Rng,
        device: &Device,
    ) -> ConvTranspose {
        let fan_in = output / groups * kernel.iter().product::<usize>();
        let shape = [&[input, output / groups][..], kernel].concat();
        ConvTranspose {
            weight: init(&shape, fan_in, rng, device),
            bias: bias.then(|| init(&[output], fan_in, rng, device)),
            options: ConvOptions::default().groups(groups),
        }
    }
}

impl Module for ConvTranspose {
    fn forward(&self, x: &Tensor) -> Tensor {
        let _layer = crate::profile::layer(self);
        let y = x.conv_transpose(&self.weight.get(), &self.options);
        add_channels(y, self.bias.as_ref().map(Param::get))
    }
    fn params(&self) -> Vec<(String, Param)> {
        weight_bias(&self.weight, &self.bias)
    }
}

/// Batch normalization over axis 1 of `[n, c, ...]`. While `training`, it normalizes with the
/// statistics of the batch and updates the running ones as PyTorch does, with `momentum` and the
/// unbiased variance; otherwise it uses the running ones.
pub struct BatchNorm {
    /// One multiplier per channel.
    pub weight: Param,
    /// What is added to each channel.
    pub bias: Param,
    /// The mean of each channel seen in training. The optimizer does not change it.
    pub running_mean: Param,
    /// The variance of each channel seen in training. The optimizer does not change it.
    pub running_var: Param,
    /// Added to the variance.
    pub eps: f32,
    /// How much of the running values each batch replaces.
    pub momentum: f32,
    /// Whether to use the batch. It starts as true; [`super::ModuleExt::eval`] turns it off.
    pub training: bool,
}

impl BatchNorm {
    /// PyTorch's defaults: `eps = 1e-5` and `momentum = 0.1`.
    pub fn new(channels: usize, device: &Device) -> BatchNorm {
        let p = |v: f32| Param::new(&Tensor::full(v, &[channels], device));
        BatchNorm {
            weight: p(1.0),
            bias: p(0.0),
            running_mean: p(0.0),
            running_var: p(1.0),
            eps: 1e-5,
            momentum: 0.1,
            training: true,
        }
    }
}

impl BatchNorm {
    /// Moves the running statistics towards those of a batch.
    pub(super) fn follow(&self, mean: &Tensor, var: &Tensor) {
        let m = self.momentum;
        let blend = |p: &Param, v: &Tensor| p.set(&(&(&p.get().to_float() * (1.0 - m)) + &(v * m)));
        blend(&self.running_mean, mean);
        blend(&self.running_var, var);
    }
}

/// `t` of `[c]` shaped to broadcast along axis 1 of a tensor of rank `rank`.
fn channels(t: &Tensor, rank: usize) -> Tensor {
    let mut shape = vec![1; rank];
    shape[1] = t.len();
    t.reshape(&shape)
}

impl Module for BatchNorm {
    fn forward(&self, x: &Tensor) -> Tensor {
        let _layer = crate::profile::layer(self);
        let r = x.rank();
        let axes: Vec<isize> = std::iter::once(0).chain(2..r as isize).collect();
        let (w, b) = (self.weight.get(), self.bias.get());
        let same = [&w, &b, &self.running_mean.get(), &self.running_var.get()].iter().all(|t| t.dtype() == x.dtype());
        if same && x.dtype() == crate::DType::F32 && !self.training {
            let var = self.running_var.get().detach();
            let scale = &(&var + self.eps).sqrt().recip() * &w;
            return x.channel_affine(&self.running_mean.get().detach(), &scale, &b);
        }
        let known = if same && self.training { x.normalize_channels(self.eps, &w, &b) } else { None };
        if let Some([y, mean, var]) = known {
            let count = x.len() / x.shape()[1];
            no_grad(|| self.follow(&mean, &var.mul_f64(count as f64 / (count.max(2) - 1) as f64)));
            return y;
        }
        let y = if self.training {
            let count: usize = axes.iter().map(|&a| x.shape()[a as usize]).product();
            no_grad(|| {
                let x = x.to_float();
                let mean = x.mean_axes(&axes).reshape(&[x.shape()[1]]);
                let var = x.var_axes(&axes).reshape(&[x.shape()[1]]).mul_f64(count as f64 / (count.max(2) - 1) as f64);
                self.follow(&mean, &var);
            });
            x.normalize(&axes, self.eps)
        } else {
            let mean = channels(&self.running_mean.get().detach(), r);
            let var = channels(&self.running_var.get().detach(), r);
            &(x - &mean) / &(var + self.eps).sqrt()
        };
        &(&y * &channels(&w, r)) + &channels(&b, r)
    }
    fn params(&self) -> Vec<(String, Param)> {
        vec![
            ("weight".into(), self.weight.clone()),
            ("bias".into(), self.bias.clone()),
            ("running_mean".into(), self.running_mean.clone()),
            ("running_var".into(), self.running_var.clone()),
        ]
    }
    fn set_training(&mut self, training: bool) {
        self.training = training;
    }
}

/// Group normalization of `[n, c, ...]`: channels in `groups` groups, each normalized over its
/// channels and all positions, then scaled per channel.
pub struct GroupNorm {
    /// How many groups the channels are split into.
    pub groups: usize,
    /// One multiplier per channel.
    pub weight: Param,
    /// What is added to each channel.
    pub bias: Param,
    /// Added to the variance.
    pub eps: f32,
}

impl GroupNorm {
    /// Panics unless `groups` divides `channels`.
    pub fn new(groups: usize, channels: usize, device: &Device) -> GroupNorm {
        assert_eq!(channels % groups, 0, "{channels} channels in {groups} groups");
        GroupNorm {
            groups,
            weight: Param::new(&Tensor::ones(&[channels], device)),
            bias: Param::new(&Tensor::zeros(&[channels], device)),
            eps: 1e-5,
        }
    }
}

/// `x` normalized in `groups` groups of channels.
pub fn group_norm(x: &Tensor, groups: usize, eps: f32) -> Tensor {
    let n = x.shape()[0];
    x.reshape(&[n, groups, x.len() / n / groups]).normalize(&[-1], eps).reshape(x.shape())
}

/// [`group_norm`] and then a scale and a shift per channel, both `[c]`.
pub fn group_norm_scaled(x: &Tensor, groups: usize, eps: f32, scale: &Tensor, shift: &Tensor) -> Tensor {
    let (n, c) = (x.shape()[0], x.shape()[1]);
    assert!(scale.len() == c && shift.len() == c, "scale {:?} and shift {:?} for {:?}", scale.shape(), shift.shape(), x.shape());
    let inner = x.shape()[2..].iter().product();
    if let Some(y) = x.normalize_scaled(n * groups, eps, scale, Some(shift), inner) {
        return y;
    }
    &(&group_norm(x, groups, eps) * &channels(scale, x.rank())) + &channels(shift, x.rank())
}

impl Module for GroupNorm {
    fn forward(&self, x: &Tensor) -> Tensor {
        let _layer = crate::profile::layer(self);
        group_norm_scaled(x, self.groups, self.eps, &self.weight.get(), &self.bias.get())
    }
    fn params(&self) -> Vec<(String, Param)> {
        vec![("weight".into(), self.weight.clone()), ("bias".into(), self.bias.clone())]
    }
}

/// RMS normalization of the last axis with a scale, as in LLaMA and T5.
pub struct RmsNorm {
    /// One multiplier per element of the last axis.
    pub weight: Param,
    /// Added to the mean square.
    pub eps: f32,
}

impl RmsNorm {
    /// Weights of 1 and `eps = 1e-6`.
    pub fn new(size: usize, device: &Device) -> RmsNorm {
        RmsNorm { weight: Param::new(&Tensor::ones(&[size], device)), eps: 1e-6 }
    }
}

impl Module for RmsNorm {
    fn forward(&self, x: &Tensor) -> Tensor {
        let _layer = crate::profile::layer(self);
        x.rms_norm(&self.weight.get(), self.eps)
    }
    fn params(&self) -> Vec<(String, Param)> {
        vec![("weight".into(), self.weight.clone())]
    }
}

/// One direction of one LSTM layer over `[batch, time, input]`, PyTorch's gate order `i, f, g, o`:
/// `w_ih` is `[4 * hidden, input]`, `w_hh` `[4 * hidden, hidden]`, `bias` the sum of both biases.
/// Returns the outputs `[batch, time, hidden]` and the last `h` and `c`, `[batch, hidden]`.
pub fn lstm(
    x: &Tensor,
    (h0, c0): (&Tensor, &Tensor),
    w_ih: &Tensor,
    w_hh: &Tensor,
    bias: Option<&Tensor>,
    reverse: bool,
) -> (Tensor, Tensor, Tensor) {
    let options = CellOptions::default();
    lstm_cells(x, (h0, c0), (w_ih, w_hh, bias), None, &options, reverse)
}

/// What an LSTM cell may do differently from PyTorch's, as ONNX and Burn allow.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CellOptions {
    /// Of the input, forget and output gates.
    pub gate: Activation,
    /// Of the new cell contents.
    pub cell: Activation,
    /// Of the cell state on its way to the output.
    pub hidden: Activation,
    /// Limits the cell state to `[-clip, clip]`.
    pub clip: Option<f32>,
    /// The forget gate is `1 - input` (its weights are not used).
    pub input_forget: bool,
}

impl Default for CellOptions {
    fn default() -> CellOptions {
        CellOptions {
            gate: Activation::Sigmoid,
            cell: Activation::Tanh,
            hidden: Activation::Tanh,
            clip: None,
            input_forget: false,
        }
    }
}

/// [`lstm`] with peephole connections, as ONNX `LSTM` with input `P`: `peephole` `[3 * hidden]`
/// holds the weights of the cell state in the gates `i`, `f` and `o`, in that order. The input and
/// forget gates see the previous cell state, the output gate the new one.
pub fn lstm_peephole(
    x: &Tensor,
    (h0, c0): (&Tensor, &Tensor),
    w_ih: &Tensor,
    w_hh: &Tensor,
    bias: Option<&Tensor>,
    peephole: &Tensor,
    reverse: bool,
) -> (Tensor, Tensor, Tensor) {
    let options = CellOptions::default();
    let weights = (w_ih, w_hh, bias);
    lstm_cells(x, (h0, c0), weights, Some(peephole), &options, reverse)
}

pub(super) fn lstm_cells(
    x: &Tensor,
    (h0, c0): (&Tensor, &Tensor),
    (w_ih, w_hh, bias): (&Tensor, &Tensor, Option<&Tensor>),
    peephole: Option<&Tensor>,
    options: &CellOptions,
    reverse: bool,
) -> (Tensor, Tensor, Tensor) {
    let usual = *options == CellOptions::default();
    let &[batch, time, _] = x.shape() else {
        panic!("lstm needs [batch, time, input], got {:?}", x.shape())
    };
    let hidden = w_hh.shape()[1];
    let peep = peephole.map(|p| {
        assert_eq!(p.shape(), [3 * hidden], "peephole weights for {hidden} units");
        (p.narrow(0, 0, hidden), p.narrow(0, hidden, hidden), p.narrow(0, 2 * hidden, hidden))
    });
    // Input projections of every step in one product.
    let mut xs = x.matmul_t(w_ih);
    if let Some(b) = bias {
        xs = &xs + b;
    }
    if usual && peephole.is_none() && let Some([y, h, c]) = Tensor::lstm_sequence(&xs, w_hh, [h0, c0], reverse, 1) {
        return (y, h, c);
    }
    let (mut h, mut c) = (h0.clone(), c0.clone());
    let mut outs = vec![None; time];
    for step in 0..time {
        let t = if reverse { time - 1 - step } else { step };
        let gates = &xs.narrow(1, t, 1).reshape(&[batch, 4 * hidden]) + &h.matmul_t(w_hh);
        if usual && let Some((hn, cn)) = Tensor::lstm_cell(&gates, &c, peephole) {
            (h, c) = (hn, cn);
            outs[t] = Some(h.reshape(&[batch, 1, hidden]));
            continue;
        }
        let gate = |i: usize| gates.narrow(1, i * hidden, hidden);
        let (i, f, g, o) = match &peep {
            Some((pi, pf, _)) => (&gate(0) + &(&c * pi), &gate(1) + &(&c * pf), gate(2), gate(3)),
            None => (gate(0), gate(1), gate(2), gate(3)),
        };
        let (i, g) = (options.gate.apply(&i), options.cell.apply(&g));
        let f = if options.input_forget {
            &(&i * -1.0) + 1.0
        } else {
            options.gate.apply(&f)
        };
        c = &(&f * &c) + &(&i * &g);
        if let Some(limit) = options.clip {
            c = c.clamp(-limit, limit);
        }
        let o = match &peep {
            Some((_, _, po)) => options.gate.apply(&(&o + &(&c * po))),
            None => options.gate.apply(&o),
        };
        h = &o * &options.hidden.apply(&c);
        outs[t] = Some(h.reshape(&[batch, 1, hidden]));
    }
    let outs: Vec<Tensor> = outs.into_iter().map(Option::unwrap).collect();
    let refs: Vec<&Tensor> = outs.iter().collect();
    (Tensor::cat(&refs, 1), h, c)
}

/// One direction of one GRU layer, PyTorch's gate order `r, z, n`. With `linear_before_reset`
/// (PyTorch's form) the reset gate scales `W_hn h + b_hn`; without it (ONNX's default) it scales
/// `h` before the product. Returns the outputs and the last `h`.
pub fn gru(
    x: &Tensor,
    h0: &Tensor,
    (w_ih, w_hh): (&Tensor, &Tensor),
    (b_ih, b_hh): (Option<&Tensor>, Option<&Tensor>),
    reverse: bool,
    linear_before_reset: bool,
) -> (Tensor, Tensor) {
    let usual = (Activation::Sigmoid, Activation::Tanh, None);
    let weights = (w_ih, w_hh);
    let biases = (b_ih, b_hh);
    gru_cells(x, h0, weights, biases, reverse, linear_before_reset, usual)
}

/// [`gru`] with a gate activation, a hidden one and a limit of the hidden state.
pub(super) fn gru_cells(
    x: &Tensor,
    h0: &Tensor,
    (w_ih, w_hh): (&Tensor, &Tensor),
    (b_ih, b_hh): (Option<&Tensor>, Option<&Tensor>),
    reverse: bool,
    linear_before_reset: bool,
    (gate, act, clip): (Activation, Activation, Option<f32>),
) -> (Tensor, Tensor) {
    let &[batch, time, _] = x.shape() else {
        panic!("gru needs [batch, time, input], got {:?}", x.shape())
    };
    let hidden = w_hh.shape()[1];
    let mut xs = x.matmul_t(w_ih);
    if let Some(b) = b_ih {
        xs = &xs + b;
    }
    let part = |t: &Tensor, i: usize| t.narrow(-1, i * hidden, hidden);
    let w_rz = w_hh.narrow(0, 0, 2 * hidden);
    let w_n = w_hh.narrow(0, 2 * hidden, hidden);
    let mut h = h0.clone();
    let mut outs = vec![None; time];
    for step in 0..time {
        let t = if reverse { time - 1 - step } else { step };
        let xt = xs.narrow(1, t, 1).reshape(&[batch, 3 * hidden]);
        let mut hrz = h.matmul_t(&w_rz);
        if let Some(b) = b_hh {
            hrz = &hrz + &b.narrow(0, 0, 2 * hidden);
        }
        let r = gate.apply(&(&part(&xt, 0) + &part(&hrz, 0)));
        let z = gate.apply(&(&part(&xt, 1) + &part(&hrz, 1)));
        let bn = b_hh.map(|b| b.narrow(0, 2 * hidden, hidden));
        let hn = if linear_before_reset {
            let hn = h.matmul_t(&w_n);
            let hn = bn.map_or(hn.clone(), |b| &hn + &b);
            &r * &hn
        } else {
            let hn = (&r * &h).matmul_t(&w_n);
            bn.map_or(hn.clone(), |b| &hn + &b)
        };
        let n = act.apply(&(&part(&xt, 2) + &hn));
        h = &(&(&z * -1.0) + 1.0) * &n + (&z * &h);
        if let Some(limit) = clip {
            h = h.clamp(-limit, limit);
        }
        outs[t] = Some(h.reshape(&[batch, 1, hidden]));
    }
    let outs: Vec<Tensor> = outs.into_iter().map(Option::unwrap).collect();
    let refs: Vec<&Tensor> = outs.iter().collect();
    (Tensor::cat(&refs, 1), h)
}

/// One direction of one Elman RNN layer: `h = act(x W_ih^T + h W_hh^T + bias)`, `act` usually
/// `tanh`. Returns the outputs `[batch, time, hidden]` and the last `h`.
pub fn rnn(
    x: &Tensor,
    h0: &Tensor,
    (w_ih, w_hh): (&Tensor, &Tensor),
    bias: Option<&Tensor>,
    reverse: bool,
    act: impl Fn(&Tensor) -> Tensor,
) -> (Tensor, Tensor) {
    let &[batch, time, _] = x.shape() else {
        panic!("rnn needs [batch, time, input], got {:?}", x.shape())
    };
    let hidden = w_hh.shape()[1];
    let mut xs = x.matmul_t(w_ih);
    if let Some(b) = bias {
        xs = &xs + b;
    }
    let mut h = h0.clone();
    let mut outs = vec![None; time];
    for step in 0..time {
        let t = if reverse { time - 1 - step } else { step };
        h = act(&(&xs.narrow(1, t, 1).reshape(&[batch, hidden]) + &h.matmul_t(w_hh)));
        outs[t] = Some(h.reshape(&[batch, 1, hidden]));
    }
    let outs: Vec<Tensor> = outs.into_iter().map(Option::unwrap).collect();
    (Tensor::cat(&outs.iter().collect::<Vec<_>>(), 1), h)
}

/// Scaled dot-product attention of `q` `[batch, heads, tq, d]` over `k` and `v`
/// `[batch, kv_heads, tk, d]`, with `heads` a multiple of `kv_heads` (grouped-query attention).
///
/// `mask` broadcasts to `[batch, heads, tq, tk]`: a `Bool` one says which keys a query may see, a
/// float one is added to the scores. `causal` lets query `i` see keys up to `i + tk - tq`, so that
/// with a cache of earlier keys the last query sees them all. `scale` defaults to `1 / sqrt(d)`.
pub fn attention(q: &Tensor, k: &Tensor, v: &Tensor, mask: Option<&Tensor>, causal: bool, scale: Option<f32>) -> Tensor {
    let (heads, kv_heads) = (q.shape()[1], k.shape()[1]);
    assert!(q.rank() == 4 && heads % kv_heads == 0, "attention of {:?} over {:?}", q.shape(), k.shape());
    let (tq, tk) = (q.shape()[2], k.shape()[2]);
    if mask.is_none() {
        let scale = scale.unwrap_or(1.0 / (q.shape()[3] as f32).sqrt());
        if let Some(y) = q.attend(k, v, tk, causal, scale) {
            return y;
        }
    }
    if let Some(m) = mask {
        let scale = scale.unwrap_or(1.0 / (q.shape()[3] as f32).sqrt());
        if let Some(y) = q.attend_masked(k, v, m, causal, scale) {
            return y;
        }
    }
    if heads != kv_heads && mask.is_none() {
        // The queries that share a key head become rows of one product, so keys and values are
        // read once instead of copied for every query head. Row `j * tq + i` is query `i` of the
        // `j`-th head of the group.
        let (b, d, g) = (q.shape()[0], q.shape()[3], heads / kv_heads);
        let scale = scale.map_or(1.0 / (d as f64).sqrt(), f64::from);
        let mut scores = q.reshape(&[b, kv_heads, g * tq, d]).matmul(&k.transpose(-1, -2)).mul_f64(scale);
        // A single query sees every key, so the mask would hide nothing.
        if causal && tq > 1 {
            let offset = tk as i64 - tq as i64;
            let hidden = (0..g * tq * tk).map(|i| ((i % tk) as i64 > ((i / tk) % tq) as i64 + offset) as i32);
            let hidden = Tensor::from_i32(hidden.collect(), &[g * tq, tk], q.device());
            scores = scores.masked_fill(&hidden, f32::NEG_INFINITY);
        }
        return scores.softmax(-1).matmul(v).reshape(&[b, heads, tq, v.shape()[3]]);
    }
    let repeat = |t: &Tensor| {
        if heads == kv_heads {
            return t.clone();
        }
        let s = t.shape();
        let g = heads / kv_heads;
        t.reshape(&[s[0], s[1], 1, s[2], s[3]]).expand(&[s[0], s[1], g, s[2], s[3]]).reshape(&[s[0], heads, s[2], s[3]])
    };
    let scale = scale.map_or(1.0 / (q.shape()[3] as f64).sqrt(), f64::from);
    let mut scores = q.matmul(&repeat(k).transpose(-1, -2)).mul_f64(scale);
    if let Some(m) = mask {
        scores = if m.dtype() == DType::Bool {
            scores.masked_fill(&m.eq(&Tensor::zeros(&[], m.device())), f32::NEG_INFINITY)
        } else {
            &scores + m
        };
    }
    if causal && tq > 1 {
        let offset = tk as i64 - tq as i64;
        let hidden: Vec<i32> = (0..tq * tk).map(|i| ((i % tk) as i64 > (i / tk) as i64 + offset) as i32).collect();
        scores = scores.masked_fill(&Tensor::from_i32(hidden, &[tq, tk], q.device()), f32::NEG_INFINITY);
    }
    scores.softmax(-1).matmul(&repeat(v))
}

/// Rotary position embedding of `x` `[..., d]` with `cos` and `sin` `[..., d / 2]` that broadcast
/// to it. `interleaved` rotates pairs of neighbours; otherwise the first half with the second.
pub fn rotary(x: &Tensor, cos: &Tensor, sin: &Tensor, interleaved: bool) -> Tensor {
    let d = *x.shape().last().unwrap();
    let half = d / 2;
    if interleaved {
        let lead = &x.shape()[..x.rank() - 1];
        let pairs = x.reshape(&[lead, &[half, 2]].concat());
        let (a, b) = (pairs.narrow(-1, 0, 1), pairs.narrow(-1, 1, 1));
        let c = cos.reshape(&[cos.shape(), &[1]].concat());
        let s = sin.reshape(&[sin.shape(), &[1]].concat());
        let ya = &(&a * &c) - &(&b * &s);
        let yb = &(&b * &c) + &(&a * &s);
        return Tensor::cat(&[&ya, &yb], -1).reshape(x.shape());
    }
    let (a, b) = (x.narrow(-1, 0, half), x.narrow(-1, half, half));
    let ya = &(&a * cos) - &(&b * sin);
    let yb = &(&b * cos) + &(&a * sin);
    Tensor::cat(&[&ya, &yb], -1)
}
