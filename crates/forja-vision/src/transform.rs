//! Affine transforms of images.

use forja::{GridMode, GridPadding, Tensor};

/// `[x', y'] = A [x, y, 1]`: from a place in the result to the one in the image whose pixel goes
/// there. So `scale(2.0, ..)` makes things smaller, as with every grid sampler.
///
/// Places are in the units of the method that uses it: [`Affine::warp`] or [`Affine::warp_pixels`].
/// In both, `x` goes to the right and `y` down.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Affine(pub [[f64; 3]; 2]);

impl Affine {
    /// Leaves everything where it is.
    pub const IDENTITY: Affine = Affine([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]);

    /// By `angle` radians around a point.
    pub fn rotation(angle: f64, (x, y): (f64, f64)) -> Affine {
        let (s, c) = angle.sin_cos();
        Affine([[c, -s, x - c * x + s * y], [s, c, y - s * x - c * y]])
    }
    /// By a factor for each axis, around a point.
    pub fn scale(sx: f64, sy: f64, (x, y): (f64, f64)) -> Affine {
        Affine([[sx, 0.0, x - sx * x], [0.0, sy, y - sy * y]])
    }
    /// `x` grows with `y` by `sx` and `y` with `x` by `sy`, around a point.
    pub fn shear(sx: f64, sy: f64, (x, y): (f64, f64)) -> Affine {
        Affine([[1.0, sx, -sx * y], [sy, 1.0, -sy * x]])
    }
    /// Reads each pixel from `x` further to the right and `y` further down.
    pub fn translation(x: f64, y: f64) -> Affine {
        Affine([[1.0, 0.0, x], [0.0, 1.0, y]])
    }
    /// The product `self * other`: applies `other` to a place first, then `self`.
    pub fn compose(&self, other: &Affine) -> Affine {
        let (a, b) = (&self.0, &other.0);
        let at = |i: usize, j: usize| {
            let last = if j == 2 { a[i][2] } else { 0.0 };
            a[i][0] * b[0][j] + a[i][1] * b[1][j] + last
        };
        Affine([0, 1].map(|i| [0, 1, 2].map(|j| at(i, j))))
    }
    /// The one that undoes it. `None` if it flattens the plane.
    pub fn inverse(&self) -> Option<Affine> {
        let [[a, b, c], [d, e, f]] = self.0;
        let det = a * e - b * d;
        if det == 0.0 || !det.is_finite() {
            return None;
        }
        let [a, b, d, e] = [e, -b, -d, a].map(|v| v / det);
        Some(Affine([[a, b, -(a * c + b * f)], [d, e, -(d * c + e * f)]]))
    }

    /// Images `[n, c, h, w]` through this transform, with coordinates that go from -1, the centre
    /// of the first pixel of an axis, to 1, that of the last. Rotating like this distorts images
    /// that are not square.
    pub fn warp(&self, x: &Tensor, mode: GridMode, outside: GridPadding) -> Tensor {
        let [n, _, _, _] = crate::sizes(x);
        let theta = self.0.iter().flatten().map(|&v| v as f32).collect();
        let theta = Tensor::from_vec(theta, &[1, 2, 3], x.device()).expand(&[n, 2, 3]);
        let grid = Tensor::affine_grid(&theta, x.shape(), true);
        x.grid_sample(&grid, mode, outside, true)
    }
    /// The same with coordinates in pixels, the centre of the first one being `(0, 0)`: OpenCV's
    /// `warpAffine` with `WARP_INVERSE_MAP`.
    pub fn warp_pixels(&self, x: &Tensor, mode: GridMode, outside: GridPadding) -> Tensor {
        let [_, _, h, w] = crate::sizes(x);
        // An axis with a single pixel has all of its coordinates on it.
        let half = |n: usize| (n.max(2) - 1) as f64 / 2.0;
        let to_pixels = Affine([[half(w), 0.0, half(w)], [0.0, half(h), half(h)]]);
        let back = to_pixels.inverse().unwrap();
        back.compose(self)
            .compose(&to_pixels)
            .warp(x, mode, outside)
    }
}
