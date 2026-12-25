//! Recurrent layers in one operation of the backend, with their gradient. The composition took about
//! twenty launches per step and direction, and its gradient as many more.

use super::*;
use crate::backend::{Cell, Recurrence, View};

/// Units up to which a GPU runs the whole sequence of an LSTM in one launch faster than step by step.
const SMALL: usize = 80;
/// The same for a single sequence, which leaves most of a group of [`Tensor::recurrent`] idle.
const SMALL_ALONE: usize = 256;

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
        let buf = z.device().0.recurrent(bufs[0], bufs[1], bufs[2], [bufs[3], bufs[4]], r)?;
        let all = Tensor::op(buf, vec![rows * (time + 2), hidden], &given, move |given, y, g| {
            let grad = z_slopes(&given[1], y, g, r);
            grad.into_iter().map(Some).collect()
        });
        let part = |from: usize, len: usize| all.narrow(0, from, len);
        let y = if keep || z.device().0.host(&all.0.buf).is_some() {
            part(0, rows * time).reshape(&[rows, time, hidden])
        } else {
            // The start of a buffer needs no copy.
            Tensor::leaf(z.device(), all.0.buf.clone(), vec![rows, time, hidden], false)
        };
        Some([y, part(rows * time, rows), part(rows * (time + 1), rows)])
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
