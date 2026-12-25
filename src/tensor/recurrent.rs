//! Recurrent layers in one operation of the backend, with their gradient. The composition took about
//! twenty launches per step and direction, and its gradient as many more.

use super::*;
use crate::backend::{Cell, Recurrence};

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
        let y = part(0, rows * time).reshape(&[rows, time, hidden]);
        Some([y, part(rows * time, rows), part(rows * (time + 1), rows)])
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
    let dz = all.narrow(0, 0, steps * gates).reshape(&[rows, time, gates * hidden]);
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
    let kept = whole(&y.0.buf, rows * (time + 4));
    let first = kept.narrow(0, rows * (time + 2), rows).reshape(&[dirs, batch, 1, hidden]);
    let outputs = kept.narrow(0, 0, steps).reshape(&[dirs, batch, time, hidden]);
    let before: Vec<Tensor> = (0..dirs)
        .map(|d| {
            let (first, outputs) = (first.narrow(0, d, 1), outputs.narrow(0, d, 1));
            if reverse != (d == 1) {
                Tensor::cat(&[&outputs.narrow(2, 1, time - 1), &first], 2)
            } else {
                Tensor::cat(&[&first, &outputs.narrow(2, 0, time - 1)], 2)
            }
        })
        .collect();
    let before = Tensor::cat(&before.iter().collect::<Vec<_>>(), 0).reshape(&[dirs, batch * time, hidden]);
    let dw = through.transpose(1, 2).matmul(&before);
    let dbias = through.sum_axis(1);
    let input = if cell == Cell::Gru { dz.reshape(&[dirs, batch * time, gates * hidden]).sum_axis(1) } else { dbias.clone() };
    let dbias = Tensor::cat(&[&dbias, &input], 1);
    [dz, dw, dbias, state(0), state(1)]
}
