//! The overlap-add that ends an inverse short-time Fourier transform, in one kernel: each sample
//! sums the windowed frames that cover it and divides by the sum of the squared window there.
//! [`Tensor::fold`] did the same in two passes of a general kernel, plus the window's sums.

use super::*;
use crate::backend::sequences;
#[cfg(not(target_arch = "wasm32"))]
use crate::backend::sequences::covering;

/// The smallest sum of the squared window over the samples `start..start + used` of `count`
/// frames, in `f64`. Away from both ends it repeats every `step` samples, so only the ends and
/// one period are summed.
#[cfg(not(target_arch = "wasm32"))]
fn least_weight(w: &[f32], count: usize, step: usize, start: usize, used: usize) -> f64 {
    let frame = w.len();
    let at = |i: usize| -> f64 {
        let (first, last) = covering(i, count, frame, step);
        (first..=last)
            .map(|f| f64::from(w[i - f * step]).powi(2))
            .sum()
    };
    let end = start + used;
    // Samples whose frames are all there: those after the first frame and before the last one.
    let (inner, outer) = (frame.max(start), ((count - 1) * step).min(end));
    let ends = (start..end.min(inner)).chain(outer.max(start)..end);
    let period = inner..(inner + step).min(outer);
    ends.chain(period).map(at).fold(f64::INFINITY, f64::min)
}

/// `frames` `[batch * count, frame]` (not yet windowed) added at `step` and divided by the sum of
/// the squared `window` there, samples `start..start + used` of each signal: `[batch, used]`.
/// `None` where the device has no kernel or the tensors are tracked; the caller then composes it.
pub(super) fn overlap_add(
    frames: &Tensor,
    window: Option<&Tensor>,
    batch: usize,
    count: usize,
    step: usize,
    (start, used): (usize, usize),
) -> Option<Tensor> {
    let frame = frames.shape()[1];
    let ones;
    let window = match window {
        Some(w) => w,
        None => {
            ones = Tensor::ones(&[frame], frames.device());
            &ones
        }
    };
    if !super::sequence::plain(&[frames, window]) || used == 0 || batch == 0 {
        return None;
    }
    // The same reading the composition does to refuse windows that leave samples out.
    #[cfg(not(target_arch = "wasm32"))]
    {
        let least = least_weight(&window.to_vec(), count, step, start, used);
        assert!(
            least > 1e-11,
            "no window reaches some samples: step {step}, frame {frame}"
        );
    }
    let p = [count, frame, step, used, start].map(|v| u32::try_from(v).expect("istft too long"));
    Tensor::launch(sequences::overlap(), &[frames, window], &p, &[batch, used], DType::F32)
}
