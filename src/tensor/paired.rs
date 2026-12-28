//! Losses of pairs of values and sums over pairs of rows, in one pass where the device has the
//! kernels of `backend/paired.rs`. Every function returns `None` where it has not, and then the caller
//! composes the result from basic operations.

use super::loss::Reduction;
use super::*;
pub(super) use crate::backend::paired::{Kind, Rows};
use crate::backend::Statistic;
use crate::backend::paired::{Over, TEAM, Which, kernel};

/// Values that one item of a GPU adds up, where there are many. They are far apart, so that the items
/// of a group read neighbours. With 64, 4 M values took 22 us of an RTX 5060 Ti instead of 16.
const EACH: usize = 32;
/// Items that keep a GPU busy.
const BUSY: usize = 1 << 15;
/// Items next to each other that share a row at least. Reading one row each, they go through memory in steps
/// of a row: when that is a power of 2 all fall in the same part of the caches, 50 times slower on a Radeon.
const NEXT: usize = 32;
/// Values of a row that each item takes in the margin loss, on a GPU that shares the memory of the host and on others.
/// With 32, 4 M values took 0.31 ms of a Radeon 880M instead of 0.28; with 8, 37 us of an RTX 5060 Ti instead of 32.
const MARGIN_EACH: [usize; 2] = [8, 16];
/// The longest sum: offsets have 32 bits, and a step more must fit.
const LONGEST: usize = 1 << 30;

fn tracked(x: &Tensor) -> bool {
    x.0.requires_grad && !NO_GRAD.get()
}

/// Whether kernels take these tensors, all of the same device.
fn plain(inputs: &[&Tensor]) -> bool {
    inputs.iter().for_each(|t| inputs[0].same_device(t));
    inputs
        .iter()
        .all(|t| t.dtype() == DType::F32 && !t.is_empty() && t.len() <= LONGEST)
}

impl Tensor {
    fn paired_kernel(
        which: Which,
        inputs: &[&Tensor],
        params: &[u32],
        shape: &[usize],
    ) -> Option<Tensor> {
        Tensor::launch(kernel(which), inputs, params, shape, DType::F32)
    }
    /// The sums that the teams of a kernel left at the start of this result, one for each [`TEAM`] of the
    /// `items`, added up.
    fn of_teams(&self, items: usize) -> Tensor {
        let teams = items.div_ceil(TEAM);
        let sums = Tensor::typed_leaf(self.device(), self.0.buf.clone(), vec![teams], DType::F32, false);
        if teams == 1 { sums.reshape(&[]) } else { no_grad(|| sums.sum()) }
    }
    /// Whether kernels run in this process, over memory of its own.
    fn in_host_memory(&self) -> bool {
        self.device().0.host(&self.0.buf).is_some()
    }
}

/// The loss `kind` of `a` for `b`, and of `c` for those that take three inputs, with its constants.
/// Also `None` if an input has a gradient that the kernels do not compute.
pub(super) fn loss(
    kind: Kind,
    [a, b]: [&Tensor; 2],
    c: Option<&Tensor>,
    [p, q]: [f64; 2],
    reduction: Reduction,
) -> Option<Tensor> {
    let third = c.unwrap_or(a);
    let three = kind == Kind::Gaussian;
    if !plain(&[a, b, third])
        || tracked(b) && !kind.of_difference()
        || c.is_some_and(tracked) && !three
        || [b, third].iter().any(|t| t.shape() != a.shape())
    {
        return None;
    }
    let n = a.len();
    let scale = match reduction {
        Reduction::None | Reduction::Sum => 1.0,
        Reduction::Mean => 1.0 / n as f64,
        Reduction::BatchMean => 1.0 / a.shape()[0] as f64,
    } as f32;
    let each = reduction == Reduction::None;
    let shape = if each {
        a.shape().to_vec()
    } else if a.in_host_memory() {
        vec![1]
    } else {
        vec![n.div_ceil(EACH).next_multiple_of(TEAM)]
    };
    let teams = !each && shape[0] > 1;
    let [p, q] = [p as f32, q as f32];
    let params = [
        kind as u32,
        n as u32,
        scale.to_bits(),
        p.to_bits(),
        q.to_bits(),
        teams as u32,
    ];
    let parts = Tensor::paired_kernel(Which::Sum, &[a, b, third], &params, &shape)?;
    let y = match (each, teams) {
        (true, _) => parts,
        (false, false) => parts.reshape(&[]),
        (false, true) => parts.of_teams(parts.len()),
    };
    profile::work(0, 8 * n);
    Some(Tensor::second(
        y.0.buf.clone(),
        y.shape().to_vec(),
        &[a, b, third],
        move |x, _, g| {
            if !NO_GRAD.get() {
                return recorded_loss(kind, x, p, &(g * scale));
            }
            let slope = |of_third: bool| {
                let params = [
                    kind as u32,
                    scale.to_bits(),
                    p.to_bits(),
                    each as u32,
                    of_third as u32,
                ];
                Tensor::paired_kernel(
                    Which::Grad,
                    &[g, &x[0], &x[1], &x[2]],
                    &params,
                    x[0].shape(),
                )
                .expect("a device with the loss has its gradient")
            };
            let need = [0, 1, 2].map(|i| x[i].0.requires_grad);
            let first = (need[0] || need[1]).then(|| slope(false));
            vec![
                first.clone(),
                first.filter(|_| need[1]).map(|g| g.neg()),
                // Without a third input, `a` takes its place.
                (three && need[2]).then(|| slope(true)),
            ]
        },
    ))
}

// The third parent is a placeholder except for Gaussian and Ranking. In
// particular, never accumulate its gradient twice when it aliases a.
fn recorded_loss(kind: Kind, x: &[Tensor], p: f32, g: &Tensor) -> Vec<Option<Tensor>> {
    use Kind::*;
    let (a, b, c) = (&x[0], &x[1], &x[2]);
    let mut third = None;
    let slope = match kind {
        Square => (a - b) * 2.,
        Absolute => (a - b).sign(),
        Huber => (a - b).clamp(-p, p),
        SmoothL1 => (a - b).clamp(-p, p) / p,
        Gaussian => {
            // PyTorch clamps the variance under no_grad (straight through).
            let v = c + &(&c.detach().maximum(p) - &c.detach());
            let da = &(a - b) / &v;
            third = c.is_tracked().then(|| &(g * 0.5) * &(&v.recip() - &da.square()));
            da
        }
        PoissonLog => &a.exp() - b,
        Poisson => &(b / &(a + p)).neg() + 1.,
        Bce => &(a - b) / &(a * &(a.neg() + 1.)).maximum(1e-12),
        BceLogits => &a.sigmoid() - b,
        Kl => b.neg(),
        KlLog => b.exp().neg(),
        Hinge => Tensor::where_(&b.gt(0.), &Tensor::ones(a.shape(), a.device()), &a.lt(p).to_float().neg()),
        SoftMargin => &b.neg() * &(a * b).neg().sigmoid(),
        Ranking => c.neg().keep(&(&(a - b) * c).lt(p)),
    };
    let da = g * &slope;
    let db = (kind.of_difference() && b.is_tracked()).then(|| da.neg());
    vec![Some(da), db, third]
}

/// How many items of a GPU share each of `rows` rows of `n` values.
fn lanes(x: &Tensor, rows: usize, n: usize) -> usize {
    if x.in_host_memory() {
        1
    } else {
        (BUSY / rows).max(NEXT).clamp(1, n.div_ceil(16))
    }
}

/// The sums `what` over the rows of `n` values of `a`, `b` and `c`, as `[rows, sums]`, and without gradients.
fn row_sums(what: Rows, [a, b, c]: [&Tensor; 3], n: usize, eps: f64) -> Option<Tensor> {
    if n == 0 || !plain(&[a, b, c]) || a.len() != b.len() || a.len() != c.len() {
        return None;
    }
    let rows = a.len() / n;
    let lanes = lanes(a, rows, n);
    let params = [
        rows,
        n,
        lanes,
        what as usize,
        (eps as f32).to_bits() as usize,
    ]
    .map(|v| v as u32);
    let y = Tensor::paired_kernel(
        Which::Rows,
        &[a, b, c],
        &params,
        &[rows, lanes, what.sums()],
    )?;
    profile::work(2 * a.len() * what.sums(), 8 * a.len());
    Some(no_grad(|| {
        if lanes > 1 { y.sum_axis(1) } else { y }.reshape(&[rows, what.sums()])
    }))
}

/// `u b`, `u (a - b + eps)`, `u b + v a` or `u (a - b + eps) + v (a - c + eps)`, by what was added up, with
/// a `u` and a `v` for each row.
fn row_grad(what: Rows, [a, b, c]: [&Tensor; 3], [u, v]: [&Tensor; 2], eps: f64) -> Tensor {
    if !NO_GRAD.get() {
        let row = |x: &Tensor| x.reshape(&[u.len(), a.len() / u.len()]);
        let part = |t: &Tensor| (&row(a) - &row(t)).add_f64(eps);
        let (u, v) = (u.unsqueeze(1), v.unsqueeze(1));
        return match what {
            Rows::Dot => &u * &row(b),
            Rows::Distance => &u * &part(b),
            Rows::Distances => &(&u * &part(b)) + &(&v * &part(c)),
            Rows::Cosine => &(&u * &row(b)) + &(&v * &row(a)),
        }.reshape(a.shape());
    }
    let params = [
        (a.len() / u.len()) as u32,
        what as u32,
        (eps as f32).to_bits(),
    ];
    Tensor::paired_kernel(Which::RowsGrad, &[a, b, c, u, v], &params, a.shape())
        .expect("a device with sums over rows has their gradient")
}

/// The dot products of the rows of `n` values, `[rows]`.
pub(super) fn dot(a: &Tensor, b: &Tensor, n: usize) -> Option<Tensor> {
    let y = row_sums(Rows::Dot, [a, b, a], n, 0.0)?;
    Some(Tensor::second(
        y.0.buf.clone(),
        vec![y.len()],
        &[a, b],
        |x, _, g| {
            let part = |a: usize, b: usize| {
                (x[a].0.requires_grad)
                    .then(|| row_grad(Rows::Dot, [&x[a], &x[b], &x[a]], [g, g], 0.0))
            };
            vec![part(0, 1), part(1, 0)]
        },
    ))
}

/// `||a - b + eps||` of the rows of `n` values, `[rows]`. Where it is 0 so is the gradient.
pub(super) fn distance(a: &Tensor, b: &Tensor, n: usize, eps: f64) -> Option<Tensor> {
    let y = no_grad(|| row_sums(Rows::Distance, [a, b, a], n, eps).map(|y| y.sqrt()))?;
    Some(Tensor::second(
        y.0.buf.clone(),
        vec![y.len()],
        &[a, b],
        move |x, y, g| {
            let u = quotient(g, y);
            let ga = row_grad(Rows::Distance, [&x[0], &x[1], &x[0]], [&u, &u], eps);
            let gb = x[1].0.requires_grad.then(|| ga.neg());
            vec![Some(ga), gb]
        },
    ))
}

fn quotient(g: &Tensor, d: &Tensor) -> Tensor {
    let q = if NO_GRAD.get() { g / d } else { g / &d.masked_fill(&d.eq(0.), 1.) };
    q.keep(&d.ne(0.))
}

/// `max(0, |a - b + eps| - |a - c + eps| + margin)` of the rows of `n` values, `[rows]`. `None` also if
/// `b` or `c` have a gradient.
pub(super) fn triplet([a, b, c]: [&Tensor; 3], n: usize, margin: f64, eps: f64) -> Option<Tensor> {
    if tracked(b) || tracked(c) {
        return None;
    }
    let sums = row_sums(Rows::Distances, [a, b, c], n, eps)?;
    let rows = sums.shape()[0];
    let [near, far, y] = no_grad(|| {
        let [near, far] = [0, 1].map(|k| sums.narrow(1, k, 1).reshape(&[rows]).sqrt());
        let y = (&near - &far).add_f64(margin).relu();
        [near, far, y]
    });
    Some(Tensor::second(
        y.0.buf.clone(),
        vec![rows],
        &[a, b, c],
        move |x, y, g| {
            let g = g.keep(&y.gt(0.0));
            let part = |d: &Tensor, i| {
                if NO_GRAD.get() { return quotient(&g, d); }
                let gap = (&x[0] - &x[i]).add_f64(eps);
                quotient(&g, &gap.vector_norm(2., &[-1]).reshape(d.shape()))
            };
            let ga = row_grad(
                Rows::Distances,
                [&x[0], &x[1], &x[2]],
                [&part(&near, 1), &part(&far, 2).neg()],
                eps,
            );
            vec![Some(ga), None, None]
        },
    ))
}

/// How a cosine avoids a division by 0.
#[derive(Clone, Copy, PartialEq)]
pub(super) enum Guard {
    /// Norms are at least this.
    Norm(f64),
    /// This is added to the squares of the norms.
    Square(f64),
}

/// The cosines between the rows of `n` values, `[rows]`.
pub(super) fn cosine(a: &Tensor, b: &Tensor, n: usize, guard: Guard) -> Option<Tensor> {
    // Under 1e-19 the square of `eps` would be 0 in `f32`, and the cosine of a zero vector NaN.
    let least = |eps: f64| (eps * eps).max(f64::from(f32::MIN_POSITIVE));
    let sums = row_sums(Rows::Cosine, [a, b, a], n, 0.0)?;
    let rows = sums.shape()[0];
    let sizes = move |sums: &Tensor| {
        [1, 2].map(move |k| {
            let square = sums.narrow(1, k, 1).reshape(&[rows]);
            match guard {
                Guard::Norm(eps) => square.maximum(least(eps)),
                Guard::Square(eps) => square.add_f64(eps),
            }
        })
    };
    let y = no_grad(|| {
        let [aa, bb] = sizes(&sums);
        &(&sums.narrow(1, 0, 1).reshape(&[rows]) / &aa.sqrt()) / &bb.sqrt()
    });
    Some(Tensor::second(
        y.0.buf.clone(),
        vec![rows],
        &[a, b],
        move |x, y, g| {
            let squares = if NO_GRAD.get() { sizes(&sums) } else {
                [0, 1].map(|i| {
                    let sq = x[i].square().reshape(&[rows, x[i].len() / rows]).sum_axis(1).reshape(&[rows]);
                    match guard {
                        Guard::Norm(eps) => sq.maximum(least(eps)),
                        Guard::Square(eps) => sq.add_f64(eps),
                    }
                })
            };
            let u = &(g / &squares[0].sqrt()) / &squares[1].sqrt();
            let part = |i: usize| {
                x[i].0.requires_grad.then(|| {
                    let mut v = (&(g * y) / &squares[i]).neg();
                    if let Guard::Norm(eps) = guard {
                        // A norm that was replaced does not change with its row.
                        let own = sums.narrow(1, 1 + i, 1).reshape(&[rows]);
                        v = v.keep(&own.gt(least(eps)));
                    }
                    row_grad(Rows::Cosine, [&x[i], &x[1 - i], &x[i]], [&u, &v], 0.0)
                })
            };
            vec![part(0), part(1)]
        },
    ))
}

/// The multi-class margin loss of `[n, classes]`, for each row or reduced.
pub(super) fn margin(
    x: &Tensor,
    targets: &Tensor,
    p: u32,
    margin: f64,
    reduction: Reduction,
) -> Option<Tensor> {
    let &[rows, classes] = x.shape() else {
        return None;
    };
    if !plain(&[x]) || targets.device() != x.device() {
        return None;
    }
    let targets = targets.to_dtype(DType::I32);
    let scale = match reduction {
        Reduction::None | Reduction::Sum => 1.0 / classes as f64,
        Reduction::Mean | Reduction::BatchMean => 1.0 / (classes * rows) as f64,
    } as f32;
    let (margin, each) = (margin as f32, reduction == Reduction::None);
    let each_item = MARGIN_EACH[!x.device().0.shares_memory() as usize];
    let lanes = if x.in_host_memory() { 1 } else { (classes / each_item).next_power_of_two().clamp(16, TEAM) };
    let (value, slope) = match p {
        1 => (Over::Value, Over::ValueSlope),
        _ => (Over::Square, Over::SquareSlope),
    };
    // With a gradient to come, the slopes are added up in the same pass.
    let both = tracked(x);
    let params = [
        rows as u32,
        classes as u32,
        lanes as u32,
        value as u32,
        margin.to_bits(),
        scale.to_bits(),
        both as u32,
        !each as u32,
    ];
    let shape = [1 + both as usize, rows];
    let sums = Tensor::paired_kernel(Which::Margin, &[x, &targets], &params, &shape)?;
    let part = |k: usize| no_grad(|| sums.narrow(0, k, 1).reshape(&[rows]));
    let slopes = both.then(|| part(1));
    let y = if each { part(0) } else { sums.of_teams(rows * lanes) };
    profile::work(0, 4 * x.len());
    Some(Tensor::second(
        y.0.buf.clone(),
        y.shape().to_vec(),
        &[x],
        move |x, _, g| {
            if !NO_GRAD.get() {
                let hot = loss::class_mask(&targets, classes);
                let gap = &(&x[0] - &x[0].keep(&hot).sum_axis(1)) + margin;
                let slope = if matches!(slope, Over::SquareSlope) { gap.relu() * 2. } else { gap.step() };
                let others = slope.keep(&!&hot);
                let all = &others - &others.sum_axis(1).expand(x[0].shape()).keep(&hot);
                let seed = g.reshape(&[g.len(), 1]);
                return vec![Some(&all * &(&seed * scale))];
            }
            let params = [
                rows as u32,
                classes as u32,
                lanes as u32,
                slope as u32,
                margin.to_bits(),
                scale.to_bits(),
                each as u32,
            ];
            let gx = slopes.as_ref().and_then(|s| {
                Tensor::paired_kernel(
                    Which::MarginGrad,
                    &[g, &x[0], &targets, s],
                    &params,
                    x[0].shape(),
                )
            });
            vec![Some(gx.expect("a device with the loss has its gradient"))]
        },
    ))
}

/// `u a + v b + w c` of tensors of the same shape, in one pass where the device can and without gradients.
pub(crate) fn mix([a, b, c]: [&Tensor; 3], [u, v, w]: [f32; 3]) -> Tensor {
    if plain(&[a, b, c]) && a.shape() == b.shape() && a.shape() == c.shape() {
        let params = [u, v, w].map(f32::to_bits);
        if let Some(y) = Tensor::paired_kernel(Which::Mix, &[a, b, c], &params, a.shape()) {
            return y;
        }
    }
    let y = &(a * u) + &(b * v);
    if w == 0.0 { y } else { y + c * w }
}

/// The numbers of a step of [`crate::optim::Adafactor`].
#[derive(Clone, Copy)]
pub(crate) struct Factored {
    /// How much of the means stays.
    pub keep: f32,
    /// Added to the squares.
    pub eps: f32,
    pub rate: f32,
    pub decay: f32,
    /// Largest root mean square of the update before the rate.
    pub threshold: f32,
    /// The rate is also multiplied by the root mean square of the weights, at least this.
    pub scale: Option<f32>,
}

/// A step of Adafactor in few passes: the weights and the new state, from the old one or none.
/// `None` where the device lacks some of the kernels, or for other types.
pub(crate) fn factored(w: &Tensor, g: &Tensor, old: &[Tensor], f: Factored) -> Option<(Tensor, Vec<Tensor>)> {
    if !plain(&[w, g]) || !old.is_empty() && !plain(&old.iter().collect::<Vec<_>>()) {
        return None;
    }
    let rank = w.rank();
    let keep = if old.is_empty() { 0.0 } else { f.keep };
    let gain = 1.0 - keep;
    // The mean of the squares of `n` elements with this norm, mixed with the old one.
    let mean = |norm: &Tensor, n: usize, old: Option<&Tensor>, shape: &[usize]| {
        let params = [keep, gain / n as f32, gain * f.eps].map(f32::to_bits);
        Tensor::paired_kernel(Which::Decay, &[old.unwrap_or(norm), norm], &params, shape)
    };
    let (m, n) = match rank {
        0 | 1 => (1, w.len()),
        _ => (w.shape()[rank - 2], w.shape()[rank - 1]),
    };
    let (r, c, state) = if rank < 2 {
        let v = mean(g, 1, old.first(), w.shape())?;
        (Tensor::ones(&[1], w.device()), v.sqrt().recip(), vec![v])
    } else {
        let batch = &w.shape()[..rank - 2];
        let row = g.aggregated(Statistic::Norm2, rank - 1, 1.0)?;
        let row = mean(&row, n, old.first(), &[batch, &[m]].concat())?;
        let col = g.aggregated(Statistic::Norm2, rank - 2, 1.0)?;
        let col = mean(&col, m, old.get(1), &[batch, &[n]].concat())?;
        let r = (&row / &row.mean_axis(-1)).sqrt().recip();
        (r, col.sqrt().recip(), vec![row, col])
    };
    let len = w.len();
    let parts = if w.in_host_memory() { 1 } else { len.div_ceil(EACH).max(BUSY.min(len.div_ceil(16))) };
    let params = [len, m, n, parts].map(|v| v as u32);
    let sums = Tensor::paired_kernel(Which::OuterSums, &[w, g, &r, &c], &params, &[2, parts])?;
    let sums = if parts > 1 { sums.sum_axis(1) } else { sums };
    let floats = [len as f32, f.rate, f.decay, 1.0 / f.threshold, f.scale.unwrap_or(-1.0)];
    let params = [&[m as u32, n as u32][..], &floats.map(f32::to_bits)].concat();
    let new = Tensor::paired_kernel(Which::OuterStep, &[w, g, &r, &c, &sums], &params, w.shape())?;
    profile::work(6 * len, 4 * 7 * len);
    Some((new, state))
}
