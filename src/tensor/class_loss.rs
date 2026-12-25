//! `nll_loss` and `cross_entropy` against the numbers of the classes, with a kernel that reads one
//! value per target and another for the gradient. The composition in [`CrossEntropy::nll`] made a
//! mask of every class, and one with targets on the host uploaded it: 262 MB for 2048 x 32000.

use super::*;
use crate::backend::sequences::{self, LOGITS, MAX_IGNORED, SHARES, WEIGHTED};

/// The options that change the loss of an element.
pub(super) struct Options<'a> {
    /// `[classes]`, in `F32`.
    pub weight: Option<&'a Tensor>,
    pub smoothing: f64,
    pub ignore: &'a [i64],
}

/// The loss of each of the integer `targets` `[n, ..]`, and what each one counts in the mean if
/// `shares`. `x` `[n, classes, ..]` holds logits if `logits`, else logarithms of probabilities.
/// `None` where the composition has to do it: other types, and devices without the kernels.
pub(super) fn losses(
    x: &Tensor,
    targets: &Tensor,
    o: &Options,
    logits: bool,
    shares: bool,
) -> Option<(Tensor, Option<Tensor>)> {
    let shape = [&x.shape()[..1], &x.shape()[2..]].concat();
    if x.dtype() != DType::F32 || x.is_empty() || o.ignore.len() > MAX_IGNORED {
        return None;
    }
    let classes = x.shape()[1];
    let ignored = o.ignore.iter().map(|&i| i32::try_from(i).ok().map(|i| i as u32));
    let ignored = ignored.collect::<Option<Vec<u32>>>()?;
    let targets = targets.to_dtype(DType::I32).detach();
    let weights = match o.weight {
        Some(w) => {
            let w = w.reshape(&[classes]);
            Tensor::cat(&[&w, &w.sum().reshape(&[1])], 0)
        }
        None => Tensor::zeros(&[1], x.device()),
    };
    let inner: usize = shape[1..].iter().product();
    let flags = if o.weight.is_some() { WEIGHTED } else { 0 };
    let params = move |flag: u32| {
        let word = |v: usize| u32::try_from(v).expect("class loss too large");
        let head = [word(classes), word(inner), (o.smoothing as f32).to_bits(), flags | flag, word(ignored.len())];
        [&head[..], &ignored[..]].concat()
    };
    let read = no_grad(|| if logits { x.log_softmax(1) } else { x.detach() });
    let value = |flag: u32| {
        let inputs = [&read, &targets, &weights];
        Tensor::launch(sequences::class_loss(), &inputs, &params(flag), &shape, DType::F32)
    };
    let loss = value(0)?;
    let shares = if shares { Some(value(SHARES)?) } else { None };
    let p = params(if logits { LOGITS } else { 0 });
    let loss = Tensor::op(loss.0.buf.clone(), shape, &[x], move |xs, _, g| {
        let inputs = [&read, &targets, &weights, g];
        let grad = Tensor::launch(sequences::class_loss_grad(), &inputs, &p, xs[0].shape(), DType::F32);
        vec![Some(grad.expect("a device with the kernel of the loss has that of its gradient"))]
    });
    Some((loss, shares))
}
