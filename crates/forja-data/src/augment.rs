//! Random changes to a batch that is already a tensor, so they run on the device that trains.
//!
//! Every item gets a change of its own, except in [`mixup`]. The choices come from the generator, the same ones on every
//! device. They go between the loader and the model, and only when training:
//!
//! ```
//! use forja::{Device, Rng, Tensor};
//! use forja_data::augment::{random_crop, random_erase, random_flip};
//! let mut rng = Rng::new(0);
//! let images = Tensor::ones(&[8, 3, 32, 32], &Device::cpu());
//! // The usual ones for CIFAR-10.
//! let x = random_flip(&images, -1, 0.5, &mut rng);
//! let x = random_crop(&x, [32, 32], 4, &mut rng);
//! let x = random_erase(&x, [8, 8], 0.0, &mut rng);
//! assert_eq!(x.shape(), images.shape());
//! ```

use forja::distribution::{Beta, Distribution};
use forja::{Device, Rng, Tensor};

/// Flips `axis` of each item with this probability: of images `[n, c, h, w]`, -1 swaps left and right.
pub fn random_flip(x: &Tensor, axis: isize, probability: f32, rng: &mut Rng) -> Tensor {
    let n = items(x, 2);
    let flipped: Vec<i32> = (0..n).map(|_| (rng.uniform() < probability).into()).collect();
    let flipped = Tensor::from_i32(flipped, &per_item(x), x.device());
    Tensor::where_(&flipped, &x.flip(&[axis]), x)
}

/// A window of `size`, rows and columns, at a random place of each image of `[n, c, h, w]`, after adding `padding`
/// zeros on the four sides. Panics if it does not fit.
#[track_caller]
pub fn random_crop(x: &Tensor, size: [usize; 2], padding: usize, rng: &mut Rng) -> Tensor {
    let n = items(x, 4);
    let mut y = x.pad_value(&[(0, 0), (0, 0), (padding, padding), (padding, padding)], 0.0);
    for (axis, size) in [2, 3].into_iter().zip(size) {
        let full = y.shape()[axis];
        assert!(size <= full, "a crop of {size} from {full}");
        let starts = (0..n).map(|_| rng.below(full - size + 1));
        let at = starts.flat_map(|s| (s..s + size).map(|i| i as i32)).collect();
        let mut shape = [n, 1, 1, 1];
        shape[axis] = size;
        let mut whole = y.shape().to_vec();
        whole[axis] = size;
        let at = Tensor::from_i32(at, &shape, x.device()).expand(&whole);
        y = y.take_along_axis(axis as isize, &at);
    }
    y
}

/// Writes `value` in a rectangle of `size`, rows and columns, of each image of `[n, c, h, w]`: Cutout. Its centre can be
/// any pixel, so part of it may fall outside.
pub fn random_erase(x: &Tensor, size: [usize; 2], value: f32, rng: &mut Rng) -> Tensor {
    let n = items(x, 4);
    let mut side = |axis: usize, size: usize| {
        let full = x.shape()[axis];
        let start = |rng: &mut Rng| rng.below(full.max(1)) as i64 - size as i64 / 2;
        let spans: Vec<_> = (0..n).map(|_| start(rng)).map(|s| (s, s + size as i64)).collect();
        inside(x, axis, &spans)
    };
    let (rows, columns) = (side(2, size[0]), side(3, size[1]));
    x.masked_fill(&(&rows * &columns).gt(0.5), value)
}

/// Writes `value` in up to `most` consecutive places of `axis`, at random in each item: with a spectrogram
/// `[n, bins, frames]`, the masks of frequency and of time of SpecAugment. The length is uniform from 0 to `most`, which
/// panics if the axis is shorter.
#[track_caller]
pub fn random_mask(x: &Tensor, axis: isize, most: usize, value: f32, rng: &mut Rng) -> Tensor {
    let n = items(x, 2);
    let axis = if axis < 0 { x.rank() - axis.unsigned_abs() } else { axis as usize };
    let full = x.shape()[axis];
    assert!(axis > 0 && most <= full, "masks of up to {most} in axis {axis}, of {full}");
    let mut span = |_| {
        let len = rng.below(most + 1);
        let start = rng.below(full - len + 1) as i64;
        (start, start + len as i64)
    };
    let spans: Vec<_> = (0..n).map(&mut span).collect();
    x.masked_fill(&inside(x, axis, &spans).gt(0.5), value)
}

/// Adds white noise to each item, `[n, samples]` for example, whose power is `snr` decibels under that of the item. The
/// ratio is uniform from the first to the second. Silence stays silent.
pub fn random_noise(x: &Tensor, snr: (f32, f32), rng: &mut Rng) -> Tensor {
    let n = items(x, 2);
    let each: usize = x.shape()[1..].iter().product();
    if n * each == 0 {
        return x.clone();
    }
    let part: Vec<f32> = (0..n).map(|_| 10f32.powf(-(snr.0 + (snr.1 - snr.0) * rng.uniform()) / 20.0)).collect();
    let part = Tensor::from_vec(part, &per_item(x), x.device());
    let power = x.square().reshape(&[n, each]).mean_axis(-1).sqrt().reshape(&per_item(x));
    let noise = Tensor::randn(x.shape(), rng, x.device());
    x + &(&noise * &(&power * &part))
}

/// Mixes each item with another of the batch, and its target in the same proportion: `(x, targets)`. The proportion comes
/// from `Beta(alpha, alpha)`, one for the batch, as in the paper (Zhang et al. 2017) and its code. The targets are
/// probabilities, `[n, classes]`: see `Tensor::one_hot_fill`.
#[track_caller]
pub fn mixup(x: &Tensor, targets: &Tensor, alpha: f32, rng: &mut Rng) -> (Tensor, Tensor) {
    let n = items(x, 1);
    assert_eq!(items(targets, 2), n, "one target per item");
    assert!(targets.dtype().is_float(), "targets as probabilities, not {:?}", targets.dtype());
    let alpha = || Tensor::full(alpha, &[1], &Device::cpu());
    let keep = Beta::new(alpha(), alpha()).sample(&[], rng).item();
    let mut other: Vec<u32> = (0..n as u32).collect();
    rng.shuffle(&mut other);
    let mix = |t: &Tensor| &(t * keep) + &(&t.index_select(0, &other) * (1.0 - keep));
    (mix(x), mix(targets))
}

/// How many items there are, of a batch with at least `rank` axes.
#[track_caller]
fn items(x: &Tensor, rank: usize) -> usize {
    assert!(x.rank() >= rank, "a batch of at least {rank} axes is expected, got {:?}", x.shape());
    x.shape()[0]
}

/// `[n, 1, 1...]`, to go with `x`.
fn per_item(x: &Tensor) -> Vec<usize> {
    let mut shape = vec![1; x.rank()];
    shape[0] = x.shape()[0];
    shape
}

/// 1 in the places of `axis` that are in the span of each item, and 0 in the rest, to go with `x`.
fn inside(x: &Tensor, axis: usize, spans: &[(i64, i64)]) -> Tensor {
    let len = x.shape()[axis];
    let one = |&(from, to): &(i64, i64)| (0..len as i64).map(move |i| f32::from(u8::from((from..to).contains(&i))));
    let mut shape = per_item(x);
    shape[axis] = len;
    Tensor::from_vec(spans.iter().flat_map(one).collect(), &shape, x.device())
}
