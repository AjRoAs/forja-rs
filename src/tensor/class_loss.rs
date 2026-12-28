//! `nll_loss` and `cross_entropy` against the numbers of the classes, with a kernel that reads one
//! value per target and another for the gradient. The composition in [`CrossEntropy::nll`] made a
//! mask of every class, and one with targets on the host uploaded it: 262 MB for 2048 x 32000.

use super::*;
use crate::backend::sequences::{self, LOGITS, MAX_IGNORED, SHARES, SOFT, WEIGHTED};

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
    if logits && inner == 1 {
        let p = [(o.smoothing as f32).to_bits(), if o.weight.is_some() { WEIGHTED } else { 0 }, ignored.len() as u32];
        let p = [&p[..], &ignored[..]].concat();
        let rows = x.reshape(&[shape[0], classes]);
        if let Some(loss) = by_rows(&rows, targets.clone(), weights.clone(), p) {
            let shares = shares.then(|| {
                let word = |v: usize| u32::try_from(v).expect("class loss too large");
                let head = [word(classes), 1, 0, SHARES | if o.weight.is_some() { WEIGHTED } else { 0 }];
                let p = [&head[..], &[word(ignored.len())], &ignored[..]].concat();
                let inputs = [&x.detach(), &targets, &weights];
                Tensor::launch(sequences::class_loss(), &inputs, &p, &shape, DType::F32)
                    .expect("a device with class_rows has class_loss")
            });
            return Some((loss.reshape(&shape), shares));
        }
    }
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
    let loss = Tensor::second(loss.0.buf.clone(), shape, &[x], move |xs, _, g| {
        if !NO_GRAD.get() {
            return recorded(&xs[0], &targets, &weights, &p[2..], g);
        }
        let inputs = [&read, &targets, &weights, g];
        let grad = Tensor::launch(sequences::class_loss_grad(), &inputs, &p, xs[0].shape(), DType::F32);
        vec![Some(grad.expect("a device with the kernel of the loss has that of its gradient"))]
    });
    Some((loss, shares))
}

// Both kernels encode [smoothing, flags, count, ignored...]. Only the label
// distribution is constant: neither the saved log probabilities nor g are.
fn recorded(x: &Tensor, targets: &Tensor, weights: &Tensor, params: &[u32], g: &Tensor) -> Vec<Option<Tensor>> {
    let (n, flags) = (x.shape()[1], params[1]);
    let labels = if flags & SOFT != 0 {
        targets.clone()
    } else {
        class_mask(targets, n).to_dtype(x.dtype())
    };
    let mut p = smooth_labels(&labels, f32::from_bits(params[0]).into(), n);
    if flags & WEIGHTED != 0 {
        p = &p * &weights.narrow(0, 0, n).reshape(&class_axis(n, x.rank()));
    }
    if flags & SOFT == 0 {
        let mut valid = &targets.ge(0) & &targets.lt(n as i32);
        for &i in &params[3..] {
            valid = &valid & &targets.ne(i as i32);
        }
        p = p.keep(&valid.unsqueeze(1));
    }
    let slope = if flags & LOGITS != 0 { &(&x.softmax(1) * &p.sum_axis(1)) - &p } else { p.neg() };
    vec![Some(&slope * &g.unsqueeze(1))]
}

/// The cross-entropy `[rows]` of logits `[rows, classes]`, without their `log_softmax` in memory.
/// `rest` are the parameters of `native/class_rows.c` after the two sizes.
fn by_rows(x: &Tensor, targets: Tensor, weights: Tensor, rest: Vec<u32>) -> Option<Tensor> {
    let &[rows, classes] = x.shape() else { return None };
    let words = [rows, classes, rows.checked_mul(classes.max(3))?].map(u32::try_from);
    let [Ok(n), Ok(c), Ok(_)] = words else { return None };
    let p = [&[n, c][..], &rest].concat();
    let read = x.detach();
    let inputs = [&read, &targets, &weights];
    let plain = rest[0] == 0 && rest[1] != SOFT;
    // Never by where the memory is: a client of a server would get other bits than the device itself.
    let all = Tensor::launch(sequences::class_rows(plain), &inputs, &p, &[3 * rows], DType::F32);
    let all = all.or_else(|| {
        // Four logits at a time, without weights nor probabilities.
        let fours = classes.is_multiple_of(4) && rest[1] == 0;
        let shader = custom::Shader {
            name: if fours { "class_rows_fours" } else { "class_rows" },
            output: "f32",
            inputs: if fours { &["vec4<f32>", "u32"] } else { &["f32", "u32", "f32"] },
            source: &|| match fours {
                true => include_str!("../backend/gpu/class_rows_fours.wgsl").into(),
                false => include_str!("../backend/gpu/class_rows.wgsl").into(),
            },
        };
        let across = n.min(65535);
        let down = n.div_ceil(across);
        // A group for each short row would be mostly idle. A client of a server never gets here: from 16
        // classes on, the last bits of a loss on Vulkan may differ between the two.
        if down > 65535 || classes < 16 {
            return None;
        }
        let p = [&[across], &p[..]].concat();
        Tensor::dispatch(&shader, &inputs[..shader.inputs.len()], &p, [across, down, 1], &[3 * rows], DType::F32)
    })?;
    // The losses are the first of the three numbers of each row.
    let buf = all.0.buf.clone();
    Some(Tensor::second(buf, vec![rows], &[x], move |xs, _, g| {
        if !NO_GRAD.get() {
            let mut options = p[2..].to_vec();
            options[1] |= LOGITS;
            return recorded(&xs[0], &targets, &weights, &options, g);
        }
        let inputs = [&read, &targets, &weights, &all, g];
        let grad = Tensor::launch(sequences::class_rows_grad(), &inputs, &p, xs[0].shape(), DType::F32);
        vec![Some(grad.expect("a device with the kernel of the loss has that of its gradient"))]
    }))
}

/// The cross-entropy `[rows]` of logits `[rows, classes]` against probabilities of the same shape, or
/// `None` where the composition has to do it.
pub(super) fn soft(x: &Tensor, p: &Tensor, smoothing: f64) -> Option<Tensor> {
    let f32s = x.dtype() == DType::F32 && p.dtype() == DType::F32;
    if !f32s || x.rank() != 2 || x.shape() != p.shape() || x.is_empty() {
        return None;
    }
    if p.0.requires_grad && !NO_GRAD.get() {
        return None;
    }
    x.same_device(p);
    let rest = vec![(smoothing as f32).to_bits(), SOFT, 0];
    by_rows(x, p.detach(), Tensor::zeros(&[1], x.device()), rest)
}
