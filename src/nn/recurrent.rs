//! Recurrent layers over `[batch, time, input]`: Elman RNN, GRU and LSTM, of several layers and
//! one or two directions, with PyTorch's parameter names. The single-direction functions are
//! [`rnn`], [`gru`](super::gru) and [`lstm`](super::lstm).

use std::prelude::v1::*;
use super::more::{CellOptions, gru_cells, lstm_cells};
use super::lora::{adapted, fold};
use super::{Activation, Lora, LoraTarget, Module, Param, init, rnn};
use crate::backend::Cell;
use crate::{Device, Rng, Tensor};

/// `weight_ih`, `weight_hh`, `bias_ih`, `bias_hh` per layer and direction, with `gates` blocks of
/// `hidden` rows.
fn weights(
    gates: usize,
    input: usize,
    hidden: usize,
    layers: usize,
    dirs: usize,
    rng: &mut Rng,
    device: &Device,
) -> Vec<[Param; 4]> {
    (0..layers * dirs)
        .map(|i| {
            let fan = if i < dirs { input } else { hidden * dirs };
            let u = |shape: &[usize], rng: &mut Rng| init(shape, hidden, rng, device);
            [
                u(&[gates * hidden, fan], rng),
                u(&[gates * hidden, hidden], rng),
                u(&[gates * hidden], rng),
                u(&[gates * hidden], rng),
            ]
        })
        .collect()
}

/// The adapters of the `weight_ih` and `weight_hh` of a layer and direction.
type Adapters = [Option<Lora>; 2];

/// What PyTorch adds to the names of the weights of layer and direction `i`.
fn suffix(i: usize, dirs: usize) -> String {
    let reverse = if i % dirs == 1 { "_reverse" } else { "" };
    format!("_l{}{reverse}", i / dirs)
}

fn named(weights: &[[Param; 4]], lora: &[Adapters], dirs: usize) -> Vec<(String, Param)> {
    let names = ["weight_ih", "weight_hh", "bias_ih", "bias_hh"];
    let own = weights.iter().enumerate().flat_map(|(i, w)| {
        let suffix = suffix(i, dirs);
        names.iter().zip(w).map(move |(n, p)| (format!("{n}{suffix}"), p.clone()))
    });
    let adapters = lora.iter().enumerate().flat_map(|(i, both)| {
        let suffix = suffix(i, dirs);
        let both = names.iter().zip(both).filter_map(|(n, l)| Some((n, l.as_ref()?)));
        both.flat_map(move |(n, l)| {
            let name = format!("{n}{suffix}");
            l.params().into_iter().map(move |(half, p)| (format!("{name}.{half}"), p))
        })
    });
    own.chain(adapters).collect()
}

/// The values that each layer and direction computes with. A cell with an adapter has the rest frozen.
fn values(weights: &[[Param; 4]], lora: &[Adapters]) -> Vec<[Tensor; 4]> {
    let cells = weights.iter().enumerate();
    cells
        .map(|(cell, w)| {
            let own = |i: usize| lora.get(cell).and_then(|both| both.get(i)?.as_ref());
            let frozen = own(0).or(own(1)).is_some();
            std::array::from_fn(|i| match own(i) {
                Some(l) => adapted(&w[i], Some(l)),
                _ if frozen => w[i].get().detach().to_float(),
                _ if w[i].get().dtype().is_quantized() => w[i].get().to_float(),
                _ => w[i].get(),
            })
        })
        .collect()
}

/// A matrix of a recurrent layer as something that takes an adapter.
struct Slot<'a> {
    weight: &'a Param,
    lora: &'a mut Option<Lora>,
}

impl LoraTarget for Slot<'_> {
    fn weight_param(&self) -> &Param {
        self.weight
    }
    fn adapter(&self) -> Option<&Lora> {
        self.lora.as_ref()
    }
    fn adapter_mut(&mut self) -> Option<&mut Lora> {
        self.lora.as_mut()
    }
    /// The kernels take the sum of the weight and the adapter, which cannot see different inputs.
    fn takes_dropout(&self) -> bool {
        false
    }
    fn add_lora(&mut self, rank: usize, alpha: f32, rng: &mut Rng) {
        let w = self.weight.get();
        *self.lora = Some(Lora::new(w.shape(), rank, alpha, rng, &w));
    }
    fn merge_lora(&mut self) {
        if let Some(l) = self.lora.take() {
            fold(self.weight, |shape| l.delta(shape));
        }
    }
}

fn slots(
    weights: &[[Param; 4]],
    lora: &mut Vec<Adapters>,
    dirs: usize,
    f: &mut dyn FnMut(&str, &mut dyn LoraTarget),
) {
    lora.resize_with(weights.len(), Adapters::default);
    for (i, (w, both)) in weights.iter().zip(lora).enumerate() {
        for ((name, weight), lora) in ["weight_ih", "weight_hh"].iter().zip(w).zip(both) {
            f(&format!("{name}{}", suffix(i, dirs)), &mut Slot { weight, lora });
        }
    }
}

fn concat(v: &[Tensor], axis: isize) -> Tensor {
    Tensor::cat(&v.iter().collect::<Vec<_>>(), axis)
}

/// Runs the stacked layers: `step(x, layer_and_direction, backwards)` gives the outputs and the
/// final states of one direction of one layer. States come back as `[layers * dirs, batch, ..]`.
fn stack<const S: usize>(
    x: &Tensor,
    layers: usize,
    dirs: usize,
    reverse: bool,
    mut step: impl FnMut(&Tensor, usize, bool) -> (Tensor, [Tensor; S]),
) -> (Tensor, [Tensor; S]) {
    let mut x = x.clone();
    let mut states: [Vec<Tensor>; S] = std::array::from_fn(|_| Vec::new());
    for l in 0..layers {
        let mut outs = Vec::new();
        for d in 0..dirs {
            let backwards = d == 1 || (dirs == 1 && reverse);
            let (y, last) = step(&x, l * dirs + d, backwards);
            outs.push(y);
            for (all, s) in states.iter_mut().zip(last) {
                all.push(s.unsqueeze(0));
            }
        }
        x = concat(&outs, -1);
    }
    (x, states.map(|s| concat(&s, 0)))
}

/// Row `i` of an initial state `[layers * dirs, batch, hidden]`, or zeros.
fn initial(state: Option<&Tensor>, i: usize, x: &Tensor, hidden: usize) -> Tensor {
    let batch = x.shape()[0];
    match state {
        Some(s) => {
            assert_eq!(
                &s.shape()[1..],
                [batch, hidden],
                "initial state of {:?}",
                s.shape()
            );
            s.index_axis(0, i as isize)
        }
        None => Tensor::zeros(&[batch, hidden], x.device()).to_dtype(x.dtype()),
    }
}

/// All the layers through [`Tensor::recurrent`]: the outputs and the last `h` and `c`, or `None` where
/// the backend does not have it.
fn whole(
    cell: Cell,
    x: &Tensor,
    weights: &[[Tensor; 4]],
    dirs: usize,
    reverse: bool,
    state: [Option<&Tensor>; 2],
) -> Option<(Tensor, [Tensor; 2])> {
    let &[batch, time, _] = x.shape() else { return None };
    let hidden = weights.first()?[1].shape()[1];
    let (mut x, mut states) = (x.clone(), [Vec::new(), Vec::new()]);
    // The input of a layer once for each direction, if the one before left it so.
    let mut twice: Option<Tensor> = None;
    for (l, layer) in weights.chunks(dirs).enumerate() {
        let all = |i: usize| concat(&layer.iter().map(|w| w[i].clone()).collect::<Vec<_>>(), 0);
        // The products with the input, of one direction after the other.
        let (wide, input) = (cell.gates() * hidden, layer[0][0].shape()[1]);
        let z = if dirs == 1 {
            x.matmul_t(&all(0))
        } else if x.device() == &Device::cpu() {
            let z = x.matmul_t(&all(0));
            z.reshape(&[batch, time, dirs, wide]).permute(&[2, 0, 1, 3]).reshape(&[dirs * batch, time, wide])
        } else {
            // A batch saves a GPU turning the result, which is much larger than two copies of the input.
            let once = || x.reshape(&[1, batch * time, input]).expand(&[dirs, batch * time, input]);
            let x = twice.take().unwrap_or_else(once);
            x.matmul_transposed(&all(0).reshape(&[dirs, wide, input]), false, true).reshape(&[dirs * batch, time, wide])
        };
        let first = state.map(|s| concat(&(0..dirs).map(|d| initial(s, dirs * l + d, &x, hidden)).collect::<Vec<_>>(), 0));
        let [input_bias, state_bias] = [2, 3].map(|i| all(i).reshape(&[dirs, 1, wide]));
        let bias = Tensor::cat(&[&state_bias, &input_bias], 1);
        let w = all(1).reshape(&[dirs, wide, hidden]);
        let [y, h, c] = Tensor::recurrent(cell, &z, &w, &bias, first.each_ref(), reverse && dirs == 1)?;
        let last = (l + 1) * dirs == weights.len();
        twice = if dirs > 1 && !last { y.next_inputs(dirs) } else { None };
        x = if twice.is_some() {
            x
        } else if dirs > 1 {
            y.reshape(&[dirs, batch, time, hidden]).permute(&[1, 2, 0, 3]).reshape(&[batch, time, dirs * hidden])
        } else {
            y
        };
        for (all, s) in states.iter_mut().zip([h, c]) {
            all.push(s.reshape(&[dirs, batch, hidden]));
        }
    }
    Some((x, states.map(|s| concat(&s, 0))))
}

/// LSTM, as PyTorch's `nn.LSTM` with `batch_first=True`.
pub struct Lstm {
    /// The size of the state.
    pub hidden: usize,
    /// How many layers, one on the output of the other.
    pub layers: usize,
    /// Whether each layer also reads backwards. Its output is then `2 * hidden` wide.
    pub bidirectional: bool,
    /// Per layer and direction: `weight_ih`, `weight_hh`, `bias_ih`, `bias_hh`.
    pub weights: Vec<[Param; 4]>,
    /// Per layer and direction, the adapters of `weight_ih` and `weight_hh`, that [`apply_lora`](super::apply_lora)
    /// adds: empty without any. The four weights of a cell with one are frozen. PEFT has none for these layers.
    pub lora: Vec<[Option<Lora>; 2]>,
    /// Reads backwards; only for one direction.
    pub reverse: bool,
    /// Gate, cell and hidden activations, and clipping of the cell state.
    pub options: CellOptions,
}

impl Lstm {
    /// Weights drawn as PyTorch does. For the other options, change the fields.
    pub fn new(
        input: usize,
        hidden: usize,
        layers: usize,
        bidirectional: bool,
        rng: &mut Rng,
        device: &Device,
    ) -> Lstm {
        let dirs = 1 + bidirectional as usize;
        Lstm {
            hidden,
            layers,
            bidirectional,
            weights: weights(4, input, hidden, layers, dirs, rng, device),
            lora: Vec::new(),
            reverse: false,
            options: CellOptions::default(),
        }
    }

    /// Outputs `[batch, time, dirs * hidden]` and the last `h` and `c` of every layer and
    /// direction, `[layers * dirs, batch, hidden]`. Initial states are zeros.
    pub fn run(&self, x: &Tensor) -> (Tensor, Tensor, Tensor) {
        let _layer = crate::profile::layer(self);
        self.run_from(x, None)
    }

    /// [`Lstm::run`] starting from `(h, c)`, each `[layers * dirs, batch, hidden]`.
    pub fn run_from(
        &self,
        x: &Tensor,
        state: Option<(&Tensor, &Tensor)>,
    ) -> (Tensor, Tensor, Tensor) {
        let _layer = crate::profile::layer(self);
        let dirs = 1 + self.bidirectional as usize;
        let weights = values(&self.weights, &self.lora);
        if self.options == CellOptions::default() {
            let state = [state.map(|s| s.0), state.map(|s| s.1)];
            if let Some((y, [h, c])) = whole(Cell::Lstm, x, &weights, dirs, self.reverse, state) {
                return (y, h, c);
            }
        }
        if let Some(all) = self.run_both_ways(x, &weights, state) {
            return all;
        }
        let (y, [h, c]) = stack(x, self.layers, dirs, self.reverse, |x, i, backwards| {
            let [w_ih, w_hh, b_ih, b_hh] = &weights[i];
            let bias = b_ih + b_hh;
            let h0 = initial(state.map(|s| s.0), i, x, self.hidden);
            let c0 = initial(state.map(|s| s.1), i, x, self.hidden);
            let (y, h, c) = lstm_cells(
                x,
                (&h0, &c0),
                (w_ih, w_hh, Some(&bias)),
                None,
                &self.options,
                backwards,
            );
            (y, [h, c])
        });
        (y, h, c)
    }

    /// [`Lstm::run_from`] with both directions of every layer in one pass of the backend, which
    /// saves half of the launches; `None` where that is not possible.
    fn run_both_ways(
        &self,
        x: &Tensor,
        weights: &[[Tensor; 4]],
        state: Option<(&Tensor, &Tensor)>,
    ) -> Option<(Tensor, Tensor, Tensor)> {
        if !self.bidirectional || self.options != CellOptions::default() {
            return None;
        }
        let &[batch, time, _] = x.shape() else { return None };
        let (mut x, mut states) = (x.clone(), [Vec::new(), Vec::new()]);
        for (l, pair) in weights.chunks(2).enumerate() {
            let gates = |[w_ih, _, b_ih, b_hh]: &[Tensor; 4]| &x.matmul_t(w_ih) + &(b_ih + b_hh);
            let gates = concat(&[gates(&pair[0]), gates(&pair[1])], 0);
            let w = concat(&[pair[0][1].clone(), pair[1][1].clone()], 0);
            let first = |s: Option<&Tensor>| concat(&[0, 1].map(|d| initial(s, 2 * l + d, &x, self.hidden)), 0);
            let first = [first(state.map(|s| s.0)), first(state.map(|s| s.1))];
            let [y, h, c] = Tensor::lstm_sequence(&gates, &w, first.each_ref(), false, 2)?;
            x = y.reshape(&[2, batch, time, self.hidden]).permute(&[1, 2, 0, 3]).reshape(&[batch, time, 2 * self.hidden]);
            for (all, s) in states.iter_mut().zip([h, c]) {
                all.push(s.reshape(&[2, batch, self.hidden]));
            }
        }
        let [h, c] = states.map(|s| concat(&s, 0));
        Some((x, h, c))
    }
}

impl Module for Lstm {
    fn forward(&self, x: &Tensor) -> Tensor {
        let _layer = crate::profile::layer(self);
        self.run(x).0
    }
    fn params(&self) -> Vec<(String, Param)> {
        named(&self.weights, &self.lora, 1 + self.bidirectional as usize)
    }
    fn lora_slots(&mut self, f: &mut dyn FnMut(&str, &mut dyn LoraTarget)) {
        slots(&self.weights, &mut self.lora, 1 + self.bidirectional as usize, f);
    }
}

/// GRU, as PyTorch's `nn.GRU` with `batch_first=True`.
pub struct Gru {
    /// The size of the state.
    pub hidden: usize,
    /// How many layers, one on the output of the other.
    pub layers: usize,
    /// Whether each layer also reads backwards. Its output is then `2 * hidden` wide.
    pub bidirectional: bool,
    /// Per layer and direction: `weight_ih`, `weight_hh`, `bias_ih`, `bias_hh`.
    pub weights: Vec<[Param; 4]>,
    /// Per layer and direction, the adapters of `weight_ih` and `weight_hh`, that [`apply_lora`](super::apply_lora)
    /// adds: empty without any. The four weights of a cell with one are frozen. PEFT has none for these layers.
    pub lora: Vec<[Option<Lora>; 2]>,
    /// Reads backwards; only for one direction.
    pub reverse: bool,
    /// The reset gate scales `W_hn h + b_hn` (PyTorch), not `h` before the product.
    pub reset_after: bool,
    /// Of the reset and update gates: the sigmoid unless changed.
    pub gate_activation: Activation,
    /// Of the candidate state: `tanh` unless changed.
    pub activation: Activation,
    /// Limits the hidden state to `[-clip, clip]`.
    pub clip: Option<f32>,
}

impl Gru {
    /// Weights drawn as PyTorch does. For the other options, change the fields.
    pub fn new(
        input: usize,
        hidden: usize,
        layers: usize,
        bidirectional: bool,
        rng: &mut Rng,
        device: &Device,
    ) -> Gru {
        let dirs = 1 + bidirectional as usize;
        Gru {
            hidden,
            layers,
            bidirectional,
            weights: weights(3, input, hidden, layers, dirs, rng, device),
            lora: Vec::new(),
            reverse: false,
            reset_after: true,
            gate_activation: Activation::Sigmoid,
            activation: Activation::Tanh,
            clip: None,
        }
    }

    /// Outputs `[batch, time, dirs * hidden]` and the last `h`,
    /// `[layers * dirs, batch, hidden]`, starting from `h0` of that shape or zeros.
    pub fn run(&self, x: &Tensor, h0: Option<&Tensor>) -> (Tensor, Tensor) {
        let _layer = crate::profile::layer(self);
        let dirs = 1 + self.bidirectional as usize;
        let weights = values(&self.weights, &self.lora);
        let usual = (self.gate_activation, self.activation) == (Activation::Sigmoid, Activation::Tanh);
        if usual
            && self.reset_after
            && self.clip.is_none()
            && let Some((y, [h, _])) = whole(Cell::Gru, x, &weights, dirs, self.reverse, [h0, None])
        {
            return (y, h);
        }
        let (y, [h]) = stack(x, self.layers, dirs, self.reverse, |x, i, backwards| {
            let [w_ih, w_hh, b_ih, b_hh] = &weights[i];
            let h0 = initial(h0, i, x, self.hidden);
            let (y, h) = gru_cells(
                x,
                &h0,
                (w_ih, w_hh),
                (Some(b_ih), Some(b_hh)),
                backwards,
                self.reset_after,
                (self.gate_activation, self.activation, self.clip),
            );
            (y, [h])
        });
        (y, h)
    }
}

impl Module for Gru {
    fn forward(&self, x: &Tensor) -> Tensor {
        let _layer = crate::profile::layer(self);
        self.run(x, None).0
    }
    fn params(&self) -> Vec<(String, Param)> {
        named(&self.weights, &self.lora, 1 + self.bidirectional as usize)
    }
    fn lora_slots(&mut self, f: &mut dyn FnMut(&str, &mut dyn LoraTarget)) {
        slots(&self.weights, &mut self.lora, 1 + self.bidirectional as usize, f);
    }
}

/// Elman RNN, as PyTorch's `nn.RNN` with `batch_first=True`.
pub struct Rnn {
    /// The size of the state.
    pub hidden: usize,
    /// How many layers, one on the output of the other.
    pub layers: usize,
    /// Whether each layer also reads backwards. Its output is then `2 * hidden` wide.
    pub bidirectional: bool,
    /// Per layer and direction: `weight_ih`, `weight_hh`, `bias_ih`, `bias_hh`.
    pub weights: Vec<[Param; 4]>,
    /// Per layer and direction, the adapters of `weight_ih` and `weight_hh`, that [`apply_lora`](super::apply_lora)
    /// adds: empty without any. The four weights of a cell with one are frozen. PEFT has none for these layers.
    pub lora: Vec<[Option<Lora>; 2]>,
    /// Reads backwards; only for one direction.
    pub reverse: bool,
    /// Of the state: `tanh` unless changed.
    pub activation: Activation,
    /// Limits the hidden state to `[-clip, clip]`.
    pub clip: Option<f32>,
}

impl Rnn {
    /// Weights drawn as PyTorch does. For the other options, change the fields.
    pub fn new(
        input: usize,
        hidden: usize,
        layers: usize,
        bidirectional: bool,
        rng: &mut Rng,
        device: &Device,
    ) -> Rnn {
        let dirs = 1 + bidirectional as usize;
        Rnn {
            hidden,
            layers,
            bidirectional,
            weights: weights(1, input, hidden, layers, dirs, rng, device),
            lora: Vec::new(),
            reverse: false,
            activation: Activation::Tanh,
            clip: None,
        }
    }

    /// As [`Gru::run`].
    pub fn run(&self, x: &Tensor, h0: Option<&Tensor>) -> (Tensor, Tensor) {
        let _layer = crate::profile::layer(self);
        let dirs = 1 + self.bidirectional as usize;
        let weights = values(&self.weights, &self.lora);
        if self.activation == Activation::Tanh
            && self.clip.is_none()
            && let Some((y, [h, _])) = whole(Cell::Tanh, x, &weights, dirs, self.reverse, [h0, None])
        {
            return (y, h);
        }
        let act = |x: &Tensor| {
            let y = self.activation.apply(x);
            match self.clip {
                Some(c) => y.clamp(-c, c),
                None => y,
            }
        };
        let (y, [h]) = stack(x, self.layers, dirs, self.reverse, |x, i, backwards| {
            let [w_ih, w_hh, b_ih, b_hh] = &weights[i];
            let bias = b_ih + b_hh;
            let h0 = initial(h0, i, x, self.hidden);
            let (y, h) = rnn(
                x,
                &h0,
                (w_ih, w_hh),
                Some(&bias),
                backwards,
                act,
            );
            (y, [h])
        });
        (y, h)
    }
}

impl Module for Rnn {
    fn forward(&self, x: &Tensor) -> Tensor {
        let _layer = crate::profile::layer(self);
        self.run(x, None).0
    }
    fn params(&self) -> Vec<(String, Param)> {
        named(&self.weights, &self.lora, 1 + self.bidirectional as usize)
    }
    fn lora_slots(&mut self, f: &mut dyn FnMut(&str, &mut dyn LoraTarget)) {
        slots(&self.weights, &mut self.lora, 1 + self.bidirectional as usize, f);
    }
}
