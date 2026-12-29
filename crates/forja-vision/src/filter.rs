//! Linear filters.

use crate::{Border, median_blur, pad};
use forja::{ConvOptions, Rng, Tensor};

/// Slides `kernel` `[kh, kw]` over every channel by itself, without turning it round: OpenCV's
/// `filter2D`. The result has the size of the image, and the centre of a kernel is element
/// `[kh / 2, kw / 2]`.
pub fn filter2d(x: &Tensor, kernel: &Tensor, border: &Border) -> Tensor {
    let [_, c, _, _] = crate::sizes(x);
    let &[kh, kw] = kernel.shape() else {
        panic!("a kernel is [kh, kw], got {:?}", kernel.shape())
    };
    assert!(kh > 0 && kw > 0, "empty kernel");
    let around = |k: usize| (k / 2, k - 1 - k / 2);
    let x = pad(x, around(kh), around(kw), border);
    let weight = kernel.reshape(&[1, 1, kh, kw]).expand(&[c, 1, kh, kw]);
    x.conv(&weight, &ConvOptions::default().groups(c))
}

/// The mean of the `size x size` pixels around each one. The border is that of OpenCV.
pub fn box_blur(x: &Tensor, size: usize) -> Tensor {
    assert!(size > 0, "empty window");
    // One axis at a time is the same with `2 size` products instead of `size^2`.
    let line = |shape: [usize; 2]| Tensor::full(1.0 / size as f32, &shape, x.device());
    let y = filter2d(x, &line([size, 1]), &Border::Reflect101);
    filter2d(&y, &line([1, size]), &Border::Reflect101)
}

/// A blur for augmenting data: a whole batch gets it, or does not, at random.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Blur {
    /// [`box_blur`].
    Box {
        /// The side of the window.
        size: usize,
        /// How likely it is that a batch is blurred.
        probability: f32,
    },
    /// [`median_blur`].
    Median {
        /// The side of the window.
        size: usize,
        /// How likely it is that a batch is blurred.
        probability: f32,
    },
}

impl Blur {
    /// Always blurs.
    pub fn apply(&self, x: &Tensor) -> Tensor {
        match *self {
            Blur::Box { size, .. } => box_blur(x, size),
            Blur::Median { size, .. } => median_blur(x, size),
        }
    }
    /// Blurs with its probability, which takes one number of `rng`.
    pub fn forward(&self, x: &Tensor, rng: &mut Rng) -> Tensor {
        let (Blur::Box { probability, .. } | Blur::Median { probability, .. }) = *self;
        if rng.uniform() < probability {
            self.apply(x)
        } else {
            x.clone()
        }
    }
}
