//! Recurrent layers in one operation of the backend, with their gradient. The composition took about
//! twenty launches per step and direction, and its gradient as many more.

use super::*;
use crate::backend::{Cell, Recurrence, View};

/// Units up to which a GPU runs the whole sequence of an LSTM in one launch faster than step by step.
const SMALL: usize = 80;
/// The same for a single sequence, which leaves most of a group of [`Tensor::recurrent`] idle.
const SMALL_ALONE: usize = 256;

/// Keep the backend's original backward pass and its captures. Only a recorded
/// VJP needs to materialize the gates and the states of every step.
struct Sequence<F>(Recurrence, F);

impl<F> BackwardFn for Sequence<F>
where F: Fn(&[Tensor], &Tensor, &Tensor, Recurrence) -> Vec<Option<Tensor>> + Send + Sync + 'static {
    fn check_graph(&self) -> Result<()> { Ok(()) }
    fn apply(&self, x: &[Tensor], y: &Tensor, g: &Tensor) -> Vec<Option<Tensor>> {
        (self.1)(x, y, g, self.0)
    }
    fn apply_graph(&self, x: &[Tensor], _: &Tensor, g: &Tensor) -> Result<Vec<Option<Tensor>>> {
        Tensor::replay(x, x.len(), g, |xs| unroll(xs, self.0, g.rank() == 3))
    }
}

fn unroll(xs: &[Tensor], r: Recurrence, outputs_only: bool) -> Tensor {
    let Recurrence { batch, time, hidden, cell, dirs, .. } = r;
    let mut outputs = Vec::new();
    let (mut hs, mut cs) = (Vec::new(), Vec::new());
    let cat = |v: &[Tensor], axis| Tensor::cat(&v.iter().collect::<Vec<_>>(), axis);
    for d in 0..dirs {
        let rows = |i: usize| xs[i].narrow(0, d * batch, batch);
        let (z, mut h, mut c) = (rows(0), rows(3), rows(4));
        let w = xs[1].index_axis(0, d as isize);
        let b = xs[2].index_axis(0, d as isize);
        let mut steps = Vec::new();
        for step in 0..time {
            let a = &z.index_axis(1, r.at(d, step) as isize) + &b.index_axis(0, 1);
            let s = &h.matmul_t(&w) + &b.index_axis(0, 0);
            let gates = &a + &s;
            let part = |i: usize| gates.narrow(1, i * hidden, hidden);
            h = match cell {
                Cell::Tanh => gates.tanh(),
                Cell::Lstm => {
                    c = &(&part(1).sigmoid() * &c) + &(&part(0).sigmoid() * &part(2).tanh());
                    &part(3).sigmoid() * &c.tanh()
                }
                Cell::Gru => {
                    let last = |t: &Tensor| t.narrow(1, 2 * hidden, hidden);
                    let n = (&last(&a) + &(&part(0).sigmoid() * &last(&s))).tanh();
                    &n + &(&part(1).sigmoid() * &(&h - &n))
                }
            };
            steps.push(h.unsqueeze(1));
        }
        if r.at(d, 0) != 0 { steps.reverse(); }
        outputs.push(cat(&steps, 1));
        hs.push(h);
        cs.push(c);
    }
    let y = cat(&outputs, 0);
    if outputs_only { return y; }
    Tensor::cat(&[&y.reshape(&[r.sequences() * time, hidden]), &cat(&hs, 0), &cat(&cs, 0)], 0)
}

impl Tensor {
    /// Every direction of a recurrent layer: the outputs `[dirs * batch, time, hidden]` and the last `h`
    /// and `c` `[dirs * batch, hidden]` from `z` `[dirs * batch, time, gates * hidden]`, the products
    /// with the input, the weights `w` `[dirs, gates * hidden, hidden]` of the states, `bias`
    /// `[dirs, 2, gates * hidden]`, for the states and for the input, and the first states. `c` only counts for an LSTM. `None`
    /// where the backend has no such operation.
    pub(crate) fn recurrent(
        cell: Cell,
        z: &Tensor,
        w: &Tensor,
        bias: &Tensor,
        [h, c]: [&Tensor; 2],
        reverse: bool,
    ) -> Option<[Tensor; 3]> {
        let (&[rows, time, _], &[dirs, _, hidden]) = (z.shape(), w.shape()) else {
            return None;
        };
        let given = [z, w, bias, h, c];
        if given.iter().any(|t| t.dtype() != DType::F32) || rows * time * hidden == 0 {
            return None;
        }
        let keep = !NO_GRAD.get() && given.iter().any(|t| t.0.requires_grad);
        let small = hidden <= SMALL || (rows == dirs && hidden <= SMALL_ALONE);
        if cell == Cell::Lstm && !keep && small && z.device().0.host(&z.0.buf).is_none() {
            let z = z.reshape(&[dirs, rows / dirs, time, 4 * hidden]);
            let part = |i: usize| bias.narrow(1, i, 1).reshape(&[dirs, 1, 1, 4 * hidden]);
            let z = &(&z + &part(1)) + &part(0);
            let (z, w) = (z.reshape(&[rows, time, 4 * hidden]), w.reshape(&[dirs * 4 * hidden, hidden]));
            if let Some(all) = Tensor::lstm_sequence(&z, &w, [h, c], reverse, dirs) {
                return Some(all);
            }
        }
        let r = Recurrence { cell, batch: rows / dirs, time, hidden, reverse, dirs, keep };
        let bufs = given.map(|t| &t.0.buf);
        if keep && let Some(both) = z.device().0.recurrent_kept(bufs[0], bufs[1], bufs[2], [bufs[3], bufs[4]], r) {
            return Some(Tensor::kept_layer(&given, both, r));
        }
        let buf = z.device().0.recurrent(bufs[0], bufs[1], bufs[2], [bufs[3], bufs[4]], r)?;
        let slopes = |given: &[Tensor], y: &Tensor, g: &Tensor, r| {
            let grad = z_slopes(&given[1], y, g, r);
            grad.into_iter().map(Some).collect()
        };
        let all = Tensor::op_on(z.device(), buf, vec![rows * (time + 2), hidden], DType::F32, &given, Sequence(r, slopes));
        let part = |from: usize, len: usize| all.narrow(0, from, len);
        let y = if keep || z.device().0.host(&all.0.buf).is_some() {
            part(0, rows * time).reshape(&[rows, time, hidden])
        } else {
            // The start of a buffer needs no copy.
            Tensor::leaf(z.device(), all.0.buf.clone(), vec![rows, time, hidden], false)
        };
        Some([y, part(rows * time, rows), part(rows * (time + 1), rows)])
    }

    /// [`Tensor::recurrent`] with a gradient, from the buffers of [`crate::backend::Backend::recurrent_kept`].
    fn kept_layer(given: &[&Tensor; 5], [out, starts]: [Buf; 2], r: Recurrence) -> [Tensor; 3] {
        let Recurrence { cell, batch, time, hidden, dirs, .. } = r;
        let (device, rows, steps) = (given[0].device(), r.sequences(), r.sequences() * time);
        let shape = vec![rows, time, hidden];
        let slopes = Sequence(r, move |x: &[Tensor], y: &Tensor, g: &Tensor, r| kept_slopes(x, y, &starts, g, r));
        let state = |i: usize| {
            let all = Tensor::leaf(device, out.clone(), vec![rows * (time + 4), hidden], false);
            all.narrow(0, steps + i * rows, rows)
        };
        if cell == Cell::Lstm {
            let all = Tensor::op_on(device, out, vec![rows * (time + 2), hidden], DType::F32, given, slopes);
            // The start of a buffer needs no copy.
            let y = Tensor::second(all.0.buf.clone(), shape, &[&all], move |_, _, g| {
                vec![Some(g.reshape(&[steps, hidden]).pad(&[(0, 2 * rows), (0, 0)]))]
            });
            return [y, all.narrow(0, steps, rows), all.narrow(0, steps + rows, rows)];
        }
        // The last state is one of the outputs, so that their gradient is all there is.
        let [h, c] = [state(0), state(1)];
        let y = Tensor::op_on(device, out, shape, DType::F32, given, slopes);
        let h = Tensor::second(h.0.buf.clone(), vec![rows, hidden], &[&y], move |_, _, g| {
            let last = |d: usize| {
                let at = r.at(d, time - 1);
                g.narrow(0, d * batch, batch).reshape(&[batch, 1, hidden]).pad(&[(0, 0), (at, time - 1 - at), (0, 0)])
            };
            let all: Vec<Tensor> = (0..dirs).map(last).collect();
            vec![Some(Tensor::cat(&all.iter().collect::<Vec<_>>(), 0))]
        });
        [y, h, c]
    }

    /// From outputs `[dirs * batch, time, hidden]`, the input of the next layer once for each direction,
    /// `[dirs, batch * time, dirs * hidden]`, in one copy. `None` with gradients or on the CPU.
    pub(crate) fn next_inputs(&self, dirs: usize) -> Option<Tensor> {
        let &[rows, time, hidden] = self.shape() else { return None };
        let device = &self.device().0;
        if self.0.requires_grad || self.dtype() != DType::F32 || self.is_empty() || device.host(&self.0.buf).is_some() {
            return None;
        }
        let steps = rows / dirs * time;
        let view = View { offset: 0, sizes: vec![dirs, steps, dirs, hidden], strides: vec![0, hidden, steps * hidden, 1] };
        let buf = device.gather(&self.0.buf, &view);
        Some(Tensor::leaf(self.device(), buf, vec![dirs, steps, dirs * hidden], false))
    }
}

/// The gradients of `z`, `w`, `bias`, `h` and `c` for [`Tensor::kept_layer`].
fn kept_slopes(given: &[Tensor], y: &Tensor, starts: &Buf, g: &Tensor, r: Recurrence) -> Vec<Option<Tensor>> {
    let Recurrence { cell, batch, time, hidden, dirs, .. } = r;
    let (rows, wide) = (r.sequences(), cell.gates() * hidden);
    let all = y.device().0.recurrent_kept_grad(&y.0.buf, &given[1].0.buf, &g.0.buf, r);
    let [all, through, sums] = all.expect("a backend with `recurrent_kept` has its gradient");
    let whole = |buf: &Buf, shape: Vec<usize>| Tensor::leaf(y.device(), buf.clone(), shape, false);
    let wants = |i: usize| given[i].0.requires_grad;
    let state = |i: usize| {
        let all = whole(&all, vec![rows * (time * cell.gates() + 2), hidden]);
        all.narrow(0, rows * (time * cell.gates() + i), rows)
    };
    let slope = |i: usize| match i {
        0 => whole(&all, vec![rows, time, wide]),
        1 => {
            let through = whole(&through, vec![dirs, batch * time, wide]);
            through.matmul_transposed(&whole(starts, vec![dirs, batch * time, hidden]), true, false)
        }
        2 => whole(&sums, vec![dirs, batch, 2 * wide]).sum_axis(1).reshape(&[dirs, 2, wide]),
        _ => state(i - 3),
    };
    (0..5).map(|i| wants(i).then(|| slope(i))).collect()
}

/// The gradients of `z`, `w`, `bias`, `h` and `c` from that of the outputs and last states, `g`, and
/// the result of the forward pass, `y`.
fn z_slopes(w: &Tensor, y: &Tensor, g: &Tensor, r: Recurrence) -> [Tensor; 5] {
    let Recurrence { cell, batch, time, hidden, reverse, dirs, .. } = r;
    let (rows, gates) = (r.sequences(), cell.gates());
    let device = &y.device().0;
    let buf = device.recurrent_grad(&y.0.buf, &w.0.buf, &g.0.buf, r);
    let buf = buf.expect("a backend with recurrent layers has their gradient");
    let whole = |buf: &Buf, count: usize| Tensor::leaf(y.device(), buf.clone(), vec![count, hidden], false);
    let all = whole(&buf, r.grad_words() / hidden);
    let steps = rows * time;
    // The start of a buffer needs no copy.
    let dz = whole(&buf, steps * gates).reshape(&[rows, time, gates * hidden]);
    let state = |i: usize| all.narrow(0, steps * gates + i * rows, rows);
    // What reached the products of the states: for the last gate of a GRU it went through the reset gate.
    let through = if cell == Cell::Gru {
        let last = all.narrow(0, steps * gates + 3 * rows, steps).reshape(&[rows, time, hidden]);
        Tensor::cat(&[&dz.narrow(2, 0, 2 * hidden), &last], 2)
    } else {
        dz.clone()
    };
    let through = through.reshape(&[dirs, batch * time, gates * hidden]);
    // The state that each step started from.
    let taken = |from: usize, len: usize| {
        let view = View { offset: from * hidden, sizes: vec![batch, len, hidden], strides: vec![time * hidden, hidden, 1] };
        Tensor::leaf(y.device(), device.gather(&y.0.buf, &view), vec![1, batch, len, hidden], false)
    };
    let firsts = whole(&y.0.buf, rows * (time + 4)).narrow(0, rows * (time + 2), rows).reshape(&[dirs, batch, 1, hidden]);
    let mut before = Vec::new();
    for d in 0..dirs {
        let (first, start) = (if dirs == 1 { firsts.clone() } else { firsts.narrow(0, d, 1) }, d * batch * time);
        before.push(match (time > 1, reverse != (d == 1)) {
            (false, _) => first,
            (true, true) => Tensor::cat(&[&taken(start + 1, time - 1), &first], 2),
            (true, false) => Tensor::cat(&[&first, &taken(start, time - 1)], 2),
        });
    }
    let before = if dirs == 1 { before.remove(0) } else { Tensor::cat(&before.iter().collect::<Vec<_>>(), 0) };
    let dw = through.matmul_transposed(&before.reshape(&[dirs, batch * time, hidden]), true, false);
    let dbias = through.sum_axis(1);
    let input = if cell == Cell::Gru { dz.reshape(&[dirs, batch * time, gates * hidden]).sum_axis(1) } else { dbias.clone() };
    let dbias = Tensor::cat(&[&dbias, &input], 1);
    [dz, dw, dbias, state(0), state(1)]
}
