//! LSTM, GRU and RNN. The common case goes to [`crate::nn`]; other activations, clipping, coupled
//! gates and sequences of several lengths go step by step.

use super::*;
use crate::nn::{gru, lstm, lstm_peephole, rnn};

pub fn run(c: &Call) -> Out {
    match c.op.as_str() {
        "LSTM" | "GRU" | "RNN" => layer(c),
        _ => Ok(None),
    }
}

/// One direction of a layer, with the gates in ONNX order.
struct Weights {
    /// `[gates * hidden, input]` and `[gates * hidden, hidden]`.
    w: Tensor,
    r: Tensor,
    /// `[gates * hidden]` each.
    bias: Option<(Tensor, Tensor)>,
    /// `[3 * hidden]`, for the input, output and forget gates.
    peephole: Option<Tensor>,
}

/// `Y` of `[batch, time, hidden]` and the last states of `[batch, hidden]`.
type Outputs = (Tensor, Tensor, Option<Tensor>);

fn layer(c: &Call) -> Out {
    let op = c.op.as_str();
    let (x, w, r) = (c.t(0)?, c.t(1)?, c.t(2)?);
    // Batch first or time first.
    let by_batch = c.int("layout", 0) == 1;
    let swap = |t: &Tensor| {
        if by_batch {
            t.clone()
        } else {
            t.permute(&[1, 0, 2])
        }
    };
    let x = swap(x);
    let (batch, time) = (x.shape()[0], x.shape()[1]);
    let (dirs, hidden) = (w.shape()[0], r.shape()[2]);
    let gates = match op {
        "LSTM" => 4,
        "GRU" => 3,
        _ => 1,
    };
    let lengths = c.opt(4).map(Val::ints);
    let lengths = lengths.filter(|l| l.iter().any(|&l| l != time as i64));
    let default: &[&str] = match op {
        "LSTM" => &["Sigmoid", "Tanh", "Tanh"],
        "GRU" => &["Sigmoid", "Tanh"],
        _ => &["Tanh"],
    };
    let named = c.strs("activations").unwrap_or_default();
    let acts = Activations::new(c, &named, default, dirs)?;
    let usual = named
        .iter()
        .zip(default.iter().cycle())
        .all(|(a, b)| a == b);
    let plain = usual
        && lengths.is_none()
        && !c.attrs.contains_key("clip")
        && c.int("input_forget", 0) == 0;

    // Direction `d` of a tensor with one per row.
    let part = |t: &Tensor, d: usize| t.narrow(0, d, 1).reshape(&t.shape()[1..]);
    let (mut ys, mut hs, mut cs) = (Vec::new(), Vec::new(), Vec::new());
    for d in 0..dirs {
        let state = |i: usize| match c.opt(i) {
            Some(v) if by_batch => v.t.narrow(1, d, 1).reshape(&[batch, hidden]),
            Some(v) => part(&v.t, d),
            None => c.full(0.0, &[batch, hidden]),
        };
        let weights = Weights {
            w: part(w, d),
            r: part(r, d),
            bias: c.opt(3).map(|b| {
                let b = part(&b.t, d);
                let half = gates * hidden;
                (b.narrow(0, 0, half), b.narrow(0, half, half))
            }),
            peephole: c.opt(7).filter(|_| op == "LSTM").map(|p| part(&p.t, d)),
        };
        let reverse = d == 1 || c.str("direction", "forward") == "reverse";
        let (h, cell) = (state(5), state(6));
        let (y, h, cell) = if plain {
            fused(c, &x, h, cell, &weights, reverse)
        } else {
            let lengths = lengths.as_deref();
            stepwise(c, &x, h, cell, &weights, reverse, &acts, d, lengths)
        };
        ys.push(y.reshape(&[batch, time, 1, hidden]));
        hs.push(h.reshape(&[batch, 1, hidden]));
        cs.extend(cell.map(|c| c.reshape(&[batch, 1, hidden])));
    }
    let join = |v: &[Tensor], a: isize| Tensor::cat(&v.iter().collect::<Vec<_>>(), a);
    // `[batch, time, dirs, hidden]`, or `[time, dirs, batch, hidden]`.
    let y = join(&ys, 2);
    let y = if by_batch {
        y
    } else {
        y.permute(&[1, 2, 0, 3])
    };
    let mut out = vec![y, swap(&join(&hs, 1))];
    if !cs.is_empty() {
        out.push(swap(&join(&cs, 1)));
    }
    many(out)
}

/// The rows of each gate, `t` holding one block of `hidden` per gate, in another order.
fn reorder(t: &Tensor, order: &[usize]) -> Tensor {
    let hidden = t.shape()[0] / order.len();
    let parts: Vec<Tensor> = order
        .iter()
        .map(|&g| t.narrow(0, g * hidden, hidden))
        .collect();
    Tensor::cat(&parts.iter().collect::<Vec<_>>(), 0)
}

fn fused(c: &Call, x: &Tensor, h: Tensor, cell: Tensor, m: &Weights, reverse: bool) -> Outputs {
    // PyTorch's gate order: `i, f, c, o` from `i, o, f, c`, and `r, z, h` from `z, r, h`.
    let order: &[usize] = match c.op.as_str() {
        "LSTM" => &[0, 2, 3, 1],
        "GRU" => &[1, 0, 2],
        _ => &[0],
    };
    let (w, r) = (reorder(&m.w, order), reorder(&m.r, order));
    let bias = m
        .bias
        .as_ref()
        .map(|(a, b)| (reorder(a, order), reorder(b, order)));
    let sum = bias.as_ref().map(|(a, b)| a + b);
    match c.op.as_str() {
        "LSTM" => {
            let state = (&h, &cell);
            let (y, h, cell) = match &m.peephole {
                Some(p) => {
                    let p = reorder(p, &[0, 2, 1]);
                    lstm_peephole(x, state, &w, &r, sum.as_ref(), &p, reverse)
                }
                None => lstm(x, state, &w, &r, sum.as_ref(), reverse),
            };
            (y, h, Some(cell))
        }
        "GRU" => {
            let after = c.int("linear_before_reset", 0) == 1;
            let (bw, br) = bias.unzip();
            let (y, h) = gru(x, &h, (&w, &r), (bw.as_ref(), br.as_ref()), reverse, after);
            (y, h, None)
        }
        _ => {
            let (y, h) = rnn(x, &h, (&w, &r), sum.as_ref(), reverse, Tensor::tanh);
            (y, h, None)
        }
    }
}

/// The activation functions of every direction, one after another.
struct Activations {
    list: Vec<(String, Option<f32>, Option<f32>)>,
    per_direction: usize,
    clip: Option<f32>,
}

impl Activations {
    fn new(c: &Call, named: &[String], default: &[&str], dirs: usize) -> Result<Activations> {
        let count = default.len();
        let (alpha, beta) = (c.floats("activation_alpha"), c.floats("activation_beta"));
        let (mut alpha, mut beta) = (
            alpha.unwrap_or_default().into_iter(),
            beta.unwrap_or_default().into_iter(),
        );
        let mut list = Vec::new();
        for i in 0..count * dirs {
            let name = named.get(i).map_or(default[i % count], |s| s.as_str());
            // Only the functions with parameters take one from the lists.
            let (takes_alpha, takes_beta) = match name.to_lowercase().as_str() {
                "affine" | "scaledtanh" | "hardsigmoid" => (true, true),
                "leakyrelu" | "thresholdedrelu" | "elu" => (true, false),
                "relu" | "tanh" | "sigmoid" | "softsign" | "softplus" => (false, false),
                _ => return Err(c.fail(format!("activation {name} is not supported"))),
            };
            let a = if takes_alpha { alpha.next() } else { None };
            let b = if takes_beta { beta.next() } else { None };
            list.push((name.to_lowercase(), a, b));
        }
        Ok(Activations {
            list,
            per_direction: count,
            clip: match c.attrs.get("clip") {
                Some(Attr::Float(v)) => Some(*v),
                _ => None,
            },
        })
    }

    /// Function `i` of direction `d`, after clipping its input.
    fn apply(&self, d: usize, i: usize, x: &Tensor) -> Tensor {
        let x = &match self.clip {
            Some(v) => x.clamp(-v, v),
            None => x.clone(),
        };
        let (name, a, b) = &self.list[d * self.per_direction + i];
        let (a, b) = (|d: f32| a.unwrap_or(d), |d: f32| b.unwrap_or(d));
        match name.as_str() {
            "affine" => &(x * a(1.0)) + b(0.0),
            "scaledtanh" => &(x * b(1.0)).tanh() * a(1.0),
            "hardsigmoid" => x.hard_sigmoid(a(0.2), b(0.5)),
            "leakyrelu" => x.leaky_relu(a(0.01)),
            "thresholdedrelu" => x * &(x - a(1.0)).step(),
            "elu" => x.elu(a(1.0)),
            "relu" => x.relu(),
            "sigmoid" => x.sigmoid(),
            "softsign" => x / &(x.abs() + 1.0),
            "softplus" => x.softplus(),
            _ => x.tanh(),
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn stepwise(
    c: &Call,
    x: &Tensor,
    mut h: Tensor,
    mut cell: Tensor,
    m: &Weights,
    reverse: bool,
    acts: &Activations,
    dir: usize,
    lengths: Option<&[i64]>,
) -> Outputs {
    let (batch, time, hidden) = (x.shape()[0], x.shape()[1], h.shape()[1]);
    let act = |i: usize, x: &Tensor| acts.apply(dir, i, x);
    // Gate `g` of a tensor with one block of `hidden` columns per gate.
    let gate = |t: &Tensor, g: usize| t.narrow(-1, g * hidden, hidden);
    let mut xs = x.matmul_t(&m.w);
    if let Some((b, _)) = &m.bias {
        xs = &xs + b;
    }
    let recur = |h: &Tensor| {
        let y = h.matmul_t(&m.r);
        match &m.bias {
            Some((_, b)) => &y + b,
            None => y,
        }
    };
    let peep = |g: usize, cell: &Tensor, t: Tensor| match &m.peephole {
        Some(p) => &t + &(cell * &gate(p, g)),
        None => t,
    };
    let coupled = c.int("input_forget", 0) == 1;
    let after = c.int("linear_before_reset", 0) == 1;
    let zeros = c.full(0.0, &[batch, hidden]);
    let mut outs = vec![zeros.clone(); time];
    for step in 0..time {
        let t = if reverse { time - 1 - step } else { step };
        let xt = xs.narrow(1, t, 1).reshape(&[batch, xs.shape()[2]]);
        let (new, new_cell) = match c.op.as_str() {
            "LSTM" => {
                // Gates i, o, f, c.
                let g = &xt + &recur(&h);
                let i = act(0, &peep(0, &cell, gate(&g, 0)));
                let f = if coupled {
                    &(&i * -1.0) + 1.0
                } else {
                    act(0, &peep(2, &cell, gate(&g, 2)))
                };
                let next = &(&f * &cell) + &(&i * &act(1, &gate(&g, 3)));
                let o = act(0, &peep(1, &next, gate(&g, 1)));
                (&o * &act(2, &next), Some(next))
            }
            "GRU" => {
                // Gates z, r, h.
                let g = &xt + &recur(&h);
                let (z, r) = (act(0, &gate(&g, 0)), act(0, &gate(&g, 1)));
                let past = if after {
                    &r * &gate(&recur(&h), 2)
                } else {
                    gate(&recur(&(&r * &h)), 2)
                };
                let n = act(1, &(&gate(&xt, 2) + &past));
                (&(&z * &h) + &(&(&(&z * -1.0) + 1.0) * &n), None)
            }
            _ => (act(0, &(&xt + &recur(&h))), None),
        };
        let Some(lengths) = lengths else {
            (outs[t], h) = (new.clone(), new);
            cell = new_cell.unwrap_or(cell);
            continue;
        };
        // Past the end of a sequence its state stays and its output is 0.
        let live = lengths.iter().map(|&l| (t < l as usize) as i32).collect();
        let live = Tensor::from_i32(live, &[batch, 1], c.dev);
        outs[t] = Tensor::where_(&live, &new, &zeros);
        h = Tensor::where_(&live, &new, &h);
        if let Some(n) = new_cell {
            cell = Tensor::where_(&live, &n, &cell);
        }
    }
    let outs: Vec<Tensor> = outs
        .iter()
        .map(|y| y.reshape(&[batch, 1, hidden]))
        .collect();
    let y = Tensor::cat(&outs.iter().collect::<Vec<_>>(), 1);
    (y, h, (c.op == "LSTM").then_some(cell))
}
