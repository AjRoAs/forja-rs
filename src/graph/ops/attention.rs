//! Attention in its variants, and rotary embeddings.

use super::*;
use crate::graph::control;

pub fn run(c: &Call) -> Out {
    match c.op.as_str() {
        "Attention" => attention(c),
        "ai.onnx.preview.FlexAttention" => flex(c),
        "LinearAttention" => linear(c),
        "RotaryEmbedding" => rotary(c),
        _ => Ok(None),
    }
}

/// `[batch, time, heads * d]` to `[batch, heads, time, d]`.
fn split_heads(c: &Call, t: &Tensor, heads: usize) -> Result<Tensor> {
    match *t.shape() {
        [b, n, d] if heads > 0 && d % heads == 0 => {
            Ok(t.reshape(&[b, n, heads, d / heads]).permute(&[0, 2, 1, 3]))
        }
        _ => Err(c.fail(format!("{heads} heads for shape {:?}", t.shape()))),
    }
}

/// The inverse of [`split_heads`].
fn join_heads(t: &Tensor) -> Tensor {
    let s = t.shape();
    t.permute(&[0, 2, 1, 3]).reshape(&[s[0], s[2], s[1] * s[3]])
}

/// Every head repeated until there are `heads`, for queries that share keys and values.
fn repeat_heads(t: &Tensor, heads: usize) -> Tensor {
    let &[b, h, n, d] = t.shape() else {
        panic!("4 axes are expected, got {:?}", t.shape());
    };
    if h == heads {
        return t.clone();
    }
    t.reshape(&[b, h, 1, n, d])
        .expand(&[b, h, heads / h, n, d])
        .reshape(&[b, heads, n, d])
}

fn attention(c: &Call) -> Out {
    let (q, k, v) = (c.t(0)?, c.t(1)?, c.t(2)?);
    let three = q.rank() == 3;
    let (q, mut k, mut v) = if three {
        let (hq, hk) = (c.int("q_num_heads", 0), c.int("kv_num_heads", 0));
        (
            split_heads(c, q, hq as usize)?,
            split_heads(c, k, hk as usize)?,
            split_heads(c, v, hk as usize)?,
        )
    } else {
        (q.clone(), k.clone(), v.clone())
    };
    let past = c.opt(4).map(|p| &p.t);
    if let Some(p) = past {
        k = Tensor::cat(&[p, &k], 2);
        v = Tensor::cat(&[c.t(5)?, &v], 2);
    }
    let &[_, heads, tq, d] = q.shape() else {
        return Err(c.fail(format!("queries of shape {:?}", q.shape())));
    };
    let tk = k.shape()[2];
    let scale = match c.float("scale", 0.0) {
        0.0 => 1.0 / (d as f32).sqrt(),
        s => s,
    };
    let s = scale.sqrt();
    let keys = repeat_heads(&k, heads) * s;
    let mut scores = (&q * s).matmul(&keys.transpose(-1, -2));
    let raw = scores.clone();
    let cap = c.float("softcap", 0.0);
    if cap > 0.0 {
        scores = &(&scores * (1.0 / cap)).tanh() * cap;
    }

    // What is added to the scores: mask, causal frontier, window and padding.
    let hidden = f32::NEG_INFINITY;
    let zero = c.full(0.0, &[]);
    let mut bias = c.full(0.0, &[tq, tk]);
    if let Some(m) = c.opt(3) {
        let m = if m.t.dtype() == DType::Bool {
            zero.masked_fill(&m.t.eq(&zero), hidden)
        } else {
            m.t.clone()
        };
        let mut p = vec![(0, 0); m.rank()];
        if let Some(last) = p.last_mut() {
            last.1 = tk - m.shape()[m.rank() - 1];
        }
        bias = &bias + &m.pad_value(&p, hidden);
    }
    let lengths = c.opt(6).map(Val::ints);
    // Position of the first query among the keys, per batch or for all.
    let offsets: Vec<i64> = match (past, &lengths) {
        (Some(p), _) => vec![p.shape()[2] as i64],
        (None, Some(l)) => l.iter().map(|&l| l - tq as i64).collect(),
        _ => vec![0],
    };
    let frontier = |allowed: &dyn Fn(i64, i64) -> bool| {
        let mut v = Vec::with_capacity(offsets.len() * tq * tk);
        for &o in &offsets {
            for i in 0..tq as i64 {
                v.extend((0..tk as i64).map(|j| if allowed(i + o, j) { 0.0 } else { hidden }));
            }
        }
        let shape: &[usize] = &[offsets.len(), 1, tq, tk];
        let shape = if offsets.len() == 1 {
            &shape[2..]
        } else {
            shape
        };
        Tensor::from_vec(v, shape, c.dev)
    };
    if c.int("is_causal", 0) == 1 {
        bias = &bias + &frontier(&|q, k| k <= q);
    }
    let left = c.int("left_window_size", -1);
    let right = c.int("right_window_size", -1);
    if left >= 0 || right >= 0 {
        let near = |q, k| (left < 0 || q - k <= left) && (right < 0 || k - q <= right);
        bias = &bias + &frontier(&near);
    }
    if let Some(l) = &lengths {
        let real = |&l: &i64| (0..tk as i64).map(move |j| if j < l { 0.0 } else { hidden });
        let v = l.iter().flat_map(real).collect();
        bias = &bias + &Tensor::from_vec(v, &[l.len(), 1, 1, tk], c.dev);
    }
    let biased = &scores + &bias;
    // A query that sees no key gives 0.
    let blind = bias.max_axis(-1).eq(&c.full(hidden, &[]));
    let probs = biased.softmax(-1).masked_fill(&blind, 0.0);
    let mut y = probs.matmul(&repeat_heads(&v, heads));
    if three {
        y = join_heads(&y);
    }
    let seen = match c.int("qk_matmul_output_mode", 0) {
        0 => raw,
        1 => scores,
        2 => biased,
        _ => probs,
    };
    many([y, k, v, seen])
}

/// Attention whose scores and probabilities go through subgraphs of the model.
fn flex(c: &Call) -> Out {
    let (q, k, v) = (c.t(0)?, c.t(1)?, c.t(2)?);
    let &[_, heads, _, d] = q.shape() else {
        return Err(c.fail(format!("queries of shape {:?}", q.shape())));
    };
    let s = c.float("scale", 1.0 / (d as f32).sqrt()).sqrt();
    let through = |name: &str, t: Tensor| match c.body(name) {
        Some(b) => control::call_tensor(b, c, t),
        None => Ok(t),
    };
    let keys = repeat_heads(k, heads) * s;
    let scores = (q * s).matmul(&keys.transpose(-1, -2));
    let probs = through("score_mod", scores)?.softmax(-1);
    let probs = through("prob_mod", probs)?;
    one(probs.matmul(&repeat_heads(v, heads)))
}

/// Attention without softmax, as a recurrence over a state `[batch, heads, d_k, d_v]`: each step
/// decays it, corrects the value by what the state already predicts, and adds `key x value`.
fn linear(c: &Call) -> Out {
    let (mut hq, mut hk) = (
        c.int("q_num_heads", 0) as usize,
        c.int("kv_num_heads", 0) as usize,
    );
    let mut q = split_heads(c, c.t(0)?, hq)?;
    let mut k = split_heads(c, c.t(1)?, hk)?;
    let hv = c.int("v_num_heads", 0) as usize;
    if hv > 0 {
        (q, k) = (repeat_heads(&q, hv), repeat_heads(&k, hv));
        (hq, hk) = (hv, hv);
    }
    let v = split_heads(c, c.t(2)?, hk)?;
    let (batch, time) = (q.shape()[0], q.shape()[2]);
    let (dk, dv) = (q.shape()[3], v.shape()[3]);
    let rule = c.str("update_rule", "gated_delta");
    let gated = matches!(rule.as_str(), "gated" | "gated_delta");
    let delta = matches!(rule.as_str(), "delta" | "gated_delta");
    // One factor per head or per key dimension.
    let decay = match gated {
        true => Some(split_heads(c, c.t(4)?, hk)?.exp()),
        false => None,
    };
    let beta = match delta {
        true => {
            let b = c.t(5)?;
            Some(split_heads(c, b, b.shape()[2])?)
        }
        false => None,
    };
    let scale = match c.float("scale", 0.0) {
        0.0 => 1.0 / (dk as f32).sqrt(),
        s => s,
    };
    let mut state = match c.opt(3) {
        Some(p) => p.t.clone(),
        None => c.full(0.0, &[batch, hk, dk, dv]),
    };
    let (mut outs, mut states) = (Vec::new(), Vec::new());
    // Row `i` of `[batch, heads, time, d]`, still with 4 axes.
    let row = |t: &Tensor, i: usize| t.narrow(2, i, 1);
    for i in 0..time {
        if let Some(g) = &decay {
            state = &state * &row(g, i).transpose(-1, -2);
        }
        let ki = row(&k, i);
        let mut vi = row(&v, i);
        if let Some(b) = &beta {
            vi = &(&vi - &ki.matmul(&state)) * &row(b, i);
        }
        state = &state + &ki.transpose(-1, -2).matmul(&vi);
        outs.push(row(&q, i).matmul(&repeat_heads(&state, hq)));
        if c.outputs.len() > 2 {
            states.push(state.reshape(&[batch, 1, hk, dk, dv]));
        }
    }
    let stack = |v: &[Tensor], a: isize, empty: &[usize]| {
        if v.is_empty() {
            return c.full(0.0, empty);
        }
        Tensor::cat(&v.iter().collect::<Vec<_>>(), a)
    };
    let y = join_heads(&(&stack(&outs, 2, &[batch, hq, 0, dv]) * scale));
    let states = stack(&states, 1, &[batch, 0, hk, dk, dv]);
    many([y, state, states])
}

fn rotary(c: &Call) -> Out {
    let t = c.t(0)?;
    let shape = t.shape();
    // `[batch, time, heads, d]`.
    let x = if t.rank() == 4 {
        t.permute(&[0, 2, 1, 3])
    } else {
        split_heads(c, t, c.int("num_heads", 0) as usize)?.permute(&[0, 2, 1, 3])
    };
    let head = x.shape()[3];
    let dim = match c.int("rotary_embedding_dim", 0) as usize {
        0 => head,
        d => d,
    };
    let table = |i: usize| -> Result<Tensor> {
        let table = c.t(i)?;
        let (batch, time) = (x.shape()[0], x.shape()[1]);
        let rows = match c.opt(3) {
            Some(p) => {
                let at: Vec<u32> = p.ints().iter().map(|&i| i as u32).collect();
                table.index_select(0, &at)
            }
            None => table.clone(),
        };
        Ok(rows.reshape(&[batch, time, 1, dim / 2]))
    };
    let (cos, sin) = (table(1)?, table(2)?);
    let interleaved = c.int("interleaved", 0) == 1;
    let mut y = crate::nn::rotary(&x.narrow(-1, 0, dim), &cos, &sin, interleaved);
    if dim < head {
        y = Tensor::cat(&[&y, &x.narrow(-1, dim, head - dim)], -1);
    }
    one(if t.rank() == 4 {
        y.permute(&[0, 2, 1, 3])
    } else {
        y.reshape(shape)
    })
}
