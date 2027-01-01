//! State-space and linear-recurrence scans composed from differentiable tensor operations:
//! Mamba's [`Tensor::selective_scan`] and [`Tensor::mamba2_scan`], and RWKV's [`Tensor::wkv`] and [`Tensor::wkv7`].

use super::sequence::plain;
use super::*;
use crate::backend::Selective;

/// Solves the first-order linear recurrence `h[t] = a[t] * h[t - 1] + b[t]` along axis 1 (`time`)
/// using a Hillis-Steele associative prefix scan in `ceil(log2(time))` steps.
///
/// Purely composed from `mul`, `add`, `narrow` and `cat`, so first and second derivatives work on
/// every device without taking logarithms or dividing by `a`.
fn linear_scan(a: &Tensor, b: &Tensor, init: Option<&Tensor>) -> (Tensor, Tensor) {
    let shape = b.shape();
    assert!(shape.len() >= 2, "linear_scan needs [batch, time, ...], got {shape:?}");
    let time = shape[1];
    let mut state_shape = Vec::with_capacity(shape.len() - 1);
    state_shape.push(shape[0]);
    state_shape.extend_from_slice(&shape[2..]);
    if let Some(h0) = init {
        assert_eq!(
            h0.shape(),
            state_shape.as_slice(),
            "initial state {:?} does not match {:?}",
            h0.shape(),
            state_shape
        );
    }
    if time == 0 {
        let last = match init {
            Some(h0) => h0.clone(),
            None => Tensor::zeros(&state_shape, b.device()).to_dtype(b.dtype()),
        };
        return (b.clone(), last);
    }
    let a = if a.shape() == shape {
        a.clone()
    } else {
        a.expand(shape)
    };
    if time == 1 {
        let h = match init {
            Some(h0) => &(&a * &h0.unsqueeze(1)) + b,
            None => b.clone(),
        };
        let last = h.index_axis(1, 0);
        return (h, last);
    }
    let (mut aa, mut bb, len) = match init {
        Some(h0) => {
            let mut one_shape = shape.to_vec();
            one_shape[1] = 1;
            let ones = Tensor::ones(&one_shape, b.device()).to_dtype(b.dtype());
            (
                Tensor::cat(&[&ones, &a], 1),
                Tensor::cat(&[&h0.unsqueeze(1), b], 1),
                time + 1,
            )
        }
        None => (a, b.clone(), time),
    };
    let mut stride = 1usize;
    while stride < len {
        let keep = len - stride;
        let a_prev = aa.narrow(1, 0, keep);
        let b_prev = bb.narrow(1, 0, keep);
        let a_curr = aa.narrow(1, stride, keep);
        let b_curr = bb.narrow(1, stride, keep);
        let next_b = &(&a_curr * &b_prev) + &b_curr;
        bb = Tensor::cat(&[&bb.narrow(1, 0, stride), &next_b], 1);
        if (stride << 1) < len {
            let next_a = &a_curr * &a_prev;
            aa = Tensor::cat(&[&aa.narrow(1, 0, stride), &next_a], 1);
        }
        stride <<= 1;
    }
    if init.is_some() {
        bb = bb.narrow(1, 1, time);
    }
    let last = bb.index_axis(1, (time - 1) as isize);
    (bb, last)
}

impl Tensor {
    /// Mamba selective state space scan (Gu & Dao 2023) over `[batch, time, dim]`.
    ///
    /// For each step `t = 0..time`:
    /// - `h[t] = exp(delta[t] * a) * h[t - 1] + delta[t] * b[t] * u[t]`
    /// - `y[t] = sum_n h[t, n] * c[t, n]`
    /// - With `d`, adds `u * d`; with `z`, multiplies by `silu(z)`.
    ///
    /// Shapes: `u` and `delta` `[batch, time, dim]`, `a` `[dim, state]`, `b` and `c` either
    /// `[batch, time, state]` (shared across `dim`) or `[batch, time, dim, state]`, optional `d`
    /// `[dim]`, optional `z` `[batch, time, dim]`, optional initial `state` `[batch, dim, state]`.
    ///
    /// Returns `(y, last_state)` with shapes `[batch, time, dim]` and `[batch, dim, state]`.
    ///
    /// On the CPU it is one pass in `F32`, with `b` and `c` shared across `dim` and without gradients. Otherwise it is
    /// composed, and takes the memory of several tensors of `[batch, time, dim, state]`.
    #[allow(clippy::too_many_arguments)]
    pub fn selective_scan(
        u: &Tensor,
        delta: &Tensor,
        a: &Tensor,
        b: &Tensor,
        c: &Tensor,
        d: Option<&Tensor>,
        z: Option<&Tensor>,
        state: Option<&Tensor>,
    ) -> (Tensor, Tensor) {
        let &[batch, time, dim] = u.shape() else {
            panic!("selective_scan expects u [batch, time, dim], got {:?}", u.shape());
        };
        assert_eq!(
            delta.shape(),
            &[batch, time, dim],
            "delta {:?} does not match u {:?}",
            delta.shape(),
            u.shape()
        );
        let &[ad, n] = a.shape() else {
            panic!("selective_scan expects a [dim, state], got {:?}", a.shape());
        };
        assert_eq!(ad, dim, "a dim {ad} does not match u dim {dim}");
        let expand_bc = |t: &Tensor, name: &str| -> Tensor {
            match t.shape() {
                &[tb, tl, tn] if (tb, tl, tn) == (batch, time, n) => t.unsqueeze(2),
                &[tb, tl, td, tn] if (tb, tl, td, tn) == (batch, time, dim, n) => t.clone(),
                s => panic!("{name} shape {s:?} does not match [{batch}, {time}, ({dim},) {n}]"),
            }
        };
        let kernel = || {
            let zeros = state.is_none().then(|| Tensor::zeros(&[batch, dim, n], u.device()));
            let state = state.or(zeros.as_ref()).unwrap();
            if [batch, time, dim, n].contains(&0) || b.rank() != 3 || c.rank() != 3 || state.shape() != [batch, dim, n] {
                return None;
            }
            let all = [u, delta, b, c, a, state];
            all.iter().for_each(|t| u.same_device(t));
            // What asks for a gradient goes through the composition.
            if !plain(&all) {
                return None;
            }
            let inputs = [&u.0.buf, &delta.0.buf, &b.0.buf, &c.0.buf];
            let s = Selective { batch, time, dim, n };
            let buf = u.device().0.selective_scan(inputs, &a.0.buf, &state.0.buf, s)?;
            let (steps, outputs) = (batch * time * dim * n, batch * time * dim);
            crate::profile::work(6 * steps, 8 * steps);
            let all = Tensor::leaf(u.device(), buf, vec![outputs + batch * dim * n], false);
            let y = all.narrow(0, 0, outputs).reshape(&[batch, time, dim]);
            Some((y, all.narrow(0, outputs, batch * dim * n).reshape(&[batch, dim, n])))
        };
        let b4 = expand_bc(b, "b");
        let c4 = expand_bc(c, "c");
        if let Some(d) = d {
            assert_eq!(d.shape(), &[dim], "d shape {:?} != [{dim}]", d.shape());
        }
        if let Some(z) = z {
            assert_eq!(
                z.shape(),
                &[batch, time, dim],
                "z shape {:?} != [{batch}, {time}, {dim}]",
                z.shape()
            );
        }
        let (mut y, last) = kernel().unwrap_or_else(|| {
            let delta4 = delta.unsqueeze(3);
            let da = (&delta4 * &a.reshape(&[1, 1, dim, n])).exp();
            let dbu = &(&delta4 * &b4) * &u.unsqueeze(3);
            let (h, last) = linear_scan(&da, &dbu, state);
            let y = if time == 0 {
                Tensor::zeros(&[batch, 0, dim], u.device()).to_dtype(u.dtype())
            } else {
                (&h * &c4).sum_axis(3).reshape(&[batch, time, dim])
            };
            (y, last)
        });
        if let Some(d) = d {
            y = &y + &(u * &d.reshape(&[1, 1, dim]));
        }
        if let Some(z) = z {
            y = &y * &z.silu();
        }
        (y, last)
    }

    /// The scan of Mamba-2 (Dao & Gu 2024), whose state decays at one rate for each head.
    ///
    /// For each step `t = 0..time`, in each head, with the `b` and `c` of its group:
    /// - `h[t] = exp(delta[t] * a) * h[t - 1] + delta[t] * u[t]^T b[t]`
    /// - `y[t] = h[t] c[t]`
    ///
    /// Shapes: `u` `[batch, time, heads, head_dim]`, `delta` `[batch, time, heads]`, `a` `[heads]`, `b` and `c`
    /// `[batch, time, groups, state]`, whose groups divide the heads, and optional initial `state`
    /// `[batch, heads, head_dim, state]`.
    ///
    /// Returns `(y, last_state)` with the shapes of `u` and of `state`.
    ///
    /// It computes `chunk` positions at once with products of matrices, in memory that grows with its square. That does
    /// not change the result.
    pub fn mamba2_scan(
        u: &Tensor,
        delta: &Tensor,
        a: &Tensor,
        b: &Tensor,
        c: &Tensor,
        state: Option<&Tensor>,
        chunk: usize,
    ) -> (Tensor, Tensor) {
        let &[batch, time, heads, head_dim] = u.shape() else {
            panic!("mamba2_scan expects u [batch, time, heads, head_dim], got {:?}", u.shape());
        };
        let &[_, _, groups, size] = b.shape() else {
            panic!("mamba2_scan expects b [batch, time, groups, state], got {:?}", b.shape());
        };
        assert!(chunk > 0, "chunks of no positions");
        assert!(groups > 0 && heads.is_multiple_of(groups), "{heads} heads in {groups} groups");
        assert_eq!(b.shape(), [batch, time, groups, size], "b {:?} for u {:?}", b.shape(), u.shape());
        assert_eq!(c.shape(), b.shape(), "c {:?} for b {:?}", c.shape(), b.shape());
        assert_eq!(delta.shape(), [batch, time, heads], "delta {:?} for u {:?}", delta.shape(), u.shape());
        assert_eq!(a.shape(), [heads], "a {:?} for {heads} heads", a.shape());
        let kept = [batch, heads, head_dim, size];
        if let Some(h) = state {
            assert_eq!(h.shape(), kept, "state {:?} for u {:?} and b {:?}", h.shape(), u.shape(), b.shape());
        }
        if u.is_empty() {
            let none = || Tensor::zeros(&kept, u.device()).to_dtype(u.dtype());
            return (u.clone(), state.map_or_else(none, Tensor::clone));
        }
        let each = heads / groups;
        // `[batch, groups, heads of the group or 1, time, ..]`.
        let split = |t: &Tensor, heads: usize, last: usize| {
            t.reshape(&[batch, time, groups, heads, last]).permute(&[0, 2, 3, 1, 4])
        };
        let (b, c) = (split(b, 1, size), split(c, 1, size));
        let delta = split(delta, each, 1);
        let decay = &a.reshape(&[1, groups, each, 1, 1]) * &delta;
        let source = &split(u, each, head_dim) * &delta;

        let mut h = state.map(|h| h.reshape(&[batch, groups, each, head_dim, size]));
        let mut ys = Vec::new();
        for at in (0..time).step_by(chunk) {
            let n = chunk.min(time - at);
            let [decay, source, b, c] = [&decay, &source, &b, &c].map(|t| t.narrow(3, at, n));
            // At `[t, s]`, the sum of the decays from `s + 1` to `t`. Differences of a running sum would lose digits.
            let passed = decay.expand(&[batch, groups, each, n, n]).tril(-1).cumsum(-2, false, false);
            let weights = &passed.exp().tril(0) * &c.matmul(&b.transpose(-1, -2));
            let mut y = weights.matmul(&source);
            let kept = passed.narrow(3, n - 1, 1).transpose(-1, -2).exp();
            let mut last = source.transpose(-1, -2).matmul(&(&kept * &b));
            if let Some(h) = &h {
                let since = (&passed.narrow(4, 0, 1) + &decay.narrow(3, 0, 1)).exp();
                y = &y + &(&since * &c.matmul(&h.transpose(-1, -2)));
                last = &last + &(&since.narrow(3, n - 1, 1) * h);
            }
            h = Some(last);
            ys.push(y);
        }
        let y = Tensor::cat(&ys.iter().collect::<Vec<_>>(), 3).permute(&[0, 3, 1, 2, 4]);
        (y.reshape(u.shape()), h.expect("some positions").reshape(&kept))
    }

    /// Multi-head linear state recurrence of RWKV-v5/v6 (Eagle / Finch).
    ///
    /// For each step `t = 0..time`:
    /// - `kv[t] = k[t]^T v[t]` (`[batch, heads, k_dim, v_dim]`)
    /// - `y[t] = sum_k r[t, k] * (s[t - 1, k, :] + u[k] * kv[t, k, :])` (`u = 0` when `None`)
    /// - `s[t] = w[t] * s[t - 1] + kv[t]`
    ///
    /// Shapes: `r` and `k` `[batch, time, heads, k_dim]`, `v` `[batch, time, heads, v_dim]`,
    /// `w` `[batch, time, heads, k_dim]` (data-dependent decay) or `[heads, k_dim]` (static decay),
    /// optional `u` `[heads, k_dim]`, optional initial `state` `[batch, heads, k_dim, v_dim]`.
    ///
    /// Returns `(y, last_state)` with shapes `[batch, time, heads, v_dim]` and
    /// `[batch, heads, k_dim, v_dim]`.
    pub fn wkv(
        r: &Tensor,
        k: &Tensor,
        v: &Tensor,
        w: &Tensor,
        u: Option<&Tensor>,
        state: Option<&Tensor>,
    ) -> (Tensor, Tensor) {
        let &[batch, time, heads, kd] = k.shape() else {
            panic!("wkv expects k [batch, time, heads, k_dim], got {:?}", k.shape());
        };
        assert_eq!(
            r.shape(),
            &[batch, time, heads, kd],
            "r shape {:?} != k shape {:?}",
            r.shape(),
            k.shape()
        );
        let &[vb, vt, vh, vd] = v.shape() else {
            panic!("wkv expects v [batch, time, heads, v_dim], got {:?}", v.shape());
        };
        assert_eq!(
            (vb, vt, vh),
            (batch, time, heads),
            "v shape {:?} incompatible with k shape {:?}",
            v.shape(),
            k.shape()
        );
        let w5 = match w.shape() {
            &[wh, wk] if (wh, wk) == (heads, kd) => w.reshape(&[1, 1, heads, kd, 1]),
            &[wb, wt, wh, wk] if (wb, wt, wh, wk) == (batch, time, heads, kd) => w.unsqueeze(4),
            s => panic!("w shape {s:?} does not match [{heads}, {kd}] or [{batch}, {time}, {heads}, {kd}]"),
        };
        if let Some(u) = u {
            assert_eq!(u.shape(), &[heads, kd], "u shape {:?} != [{heads}, {kd}]", u.shape());
        }
        if time == 0 {
            let last = match state {
                Some(s) => {
                    assert_eq!(s.shape(), &[batch, heads, kd, vd]);
                    s.clone()
                }
                None => Tensor::zeros(&[batch, heads, kd, vd], k.device()).to_dtype(k.dtype()),
            };
            let y = Tensor::zeros(&[batch, 0, heads, vd], k.device()).to_dtype(k.dtype());
            return (y, last);
        }
        let kv = &k.unsqueeze(4) * &v.unsqueeze(3);
        let (s_after, last) = linear_scan(&w5, &kv, state);
        let first = match state {
            Some(s) => s.unsqueeze(1),
            None => Tensor::zeros(&[batch, 1, heads, kd, vd], k.device()).to_dtype(k.dtype()),
        };
        let s_before = if time == 1 {
            first
        } else {
            Tensor::cat(&[&first, &s_after.narrow(1, 0, time - 1)], 1)
        };
        let eff = match u {
            Some(u) => &s_before + &(&u.reshape(&[1, 1, heads, kd, 1]) * &kv),
            None => s_before,
        };
        let y = (&r.unsqueeze(4) * &eff)
            .sum_axis(3)
            .reshape(&[batch, time, heads, vd]);
        (y, last)
    }

    /// Multi-head linear state recurrence of RWKV-v7 (Goose), whose state can also forget by directions.
    ///
    /// For each step `t = 0..time`, in each head:
    /// - `s[t] = w[t] * s[t - 1] + b[t]^T (a[t] s[t - 1]) + k[t]^T v[t]`, with `w` a factor for each row
    /// - `y[t] = r[t] s[t]`
    ///
    /// Shapes: `r`, `k`, `w`, `a` and `b` `[batch, time, heads, k_dim]`, `v` `[batch, time, heads, v_dim]`, optional
    /// initial `state` `[batch, heads, k_dim, v_dim]` (ggml has its last two axes the other way round).
    ///
    /// Returns `(y, last_state)` with shapes `[batch, time, heads, v_dim]` and `[batch, heads, k_dim, v_dim]`.
    ///
    /// It goes step by step, unlike [`Tensor::wkv`]: joining steps in pairs would take products of `k_dim` by `k_dim`
    /// matrices.
    pub fn wkv7(
        r: &Tensor,
        k: &Tensor,
        v: &Tensor,
        w: &Tensor,
        a: &Tensor,
        b: &Tensor,
        state: Option<&Tensor>,
    ) -> (Tensor, Tensor) {
        let &[batch, time, heads, kd] = k.shape() else {
            panic!("wkv7 expects k [batch, time, heads, k_dim], got {:?}", k.shape());
        };
        for (name, t) in [("r", r), ("w", w), ("a", a), ("b", b)] {
            assert_eq!(t.shape(), k.shape(), "{name} shape {:?} != k shape {:?}", t.shape(), k.shape());
        }
        let vd = *v.shape().last().unwrap_or(&0);
        assert_eq!(v.shape(), [batch, time, heads, vd], "v shape {:?} incompatible with k shape {:?}", v.shape(), k.shape());
        let mut s = match state {
            Some(s) => s.clone(),
            None => Tensor::zeros(&[batch, heads, kd, vd], k.device()).to_dtype(k.dtype()),
        };
        assert_eq!(s.shape(), [batch, heads, kd, vd], "state {:?} for k {:?} and v {:?}", s.shape(), k.shape(), v.shape());
        if time == 0 {
            return (v.clone(), s);
        }
        let [r, k, v, w, a, b] = [r, k, v, w, a, b].map(|t| t.permute(&[0, 2, 1, 3]));
        let mut ys = Vec::with_capacity(time);
        for t in 0..time {
            let row = |x: &Tensor| x.narrow(2, t, 1);
            let column = |x: &Tensor| row(x).transpose(-1, -2);
            let added = &(&column(&b) * &row(&a).matmul(&s)) + &(&column(&k) * &row(&v));
            s = &(&column(&w) * &s) + &added;
            ys.push(row(&r).matmul(&s));
        }
        (Tensor::cat(&ys.iter().collect::<Vec<_>>(), 2).permute(&[0, 2, 1, 3]), s)
    }
}
