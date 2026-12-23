//! What there is around an image.

use forja::Tensor;

/// How pixels outside of the image are made up, with OpenCV's names.
#[derive(Clone, Debug, PartialEq)]
pub enum Border {
    /// One value, or one per channel.
    Constant(Vec<f32>),
    /// `aaa|abcd|ddd`
    Replicate,
    /// `cba|abcd|dcb`
    Reflect,
    /// `dcb|abcd|cba`
    Reflect101,
    /// `bcd|abcd|abc`
    Wrap,
}

impl Border {
    /// The pixel of a line of `n` that stands for pixel `i`, at any distance.
    pub(crate) fn source(&self, i: i64, n: i64) -> i64 {
        match self {
            Border::Constant(_) => unreachable!("no pixel stands for a constant"),
            Border::Replicate => i.clamp(0, n - 1),
            Border::Reflect => {
                let k = i.rem_euclid(2 * n);
                k.min(2 * n - 1 - k)
            }
            Border::Reflect101 if n == 1 => 0,
            Border::Reflect101 => {
                let k = i.rem_euclid(2 * (n - 1));
                k.min(2 * (n - 1) - k)
            }
            Border::Wrap => i.rem_euclid(n),
        }
    }
}

/// Adds `(above, below)` rows and `(left, right)` columns to images `[n, c, h, w]`.
pub fn pad(x: &Tensor, rows: (usize, usize), columns: (usize, usize), border: &Border) -> Tensor {
    let [_, c, _, _] = crate::sizes(x);
    let mut y = x.clone();
    for (axis, (before, after)) in [(2, rows), (3, columns)] {
        if (before, after) == (0, 0) {
            continue;
        }
        let n = y.shape()[axis] as i64;
        let edge = |from: i64, len: usize| match border {
            Border::Constant(v) => {
                assert!(
                    v.len() == 1 || v.len() == c,
                    "{} border values for {c} channels",
                    v.len()
                );
                let mut shape = y.shape().to_vec();
                shape[axis] = len;
                let v = Tensor::from_vec(v.clone(), &[1, v.len(), 1, 1], x.device());
                v.to_dtype(x.dtype()).expand(&shape)
            }
            _ => {
                assert!(n > 0, "no pixels to pad {:?} with", x.shape());
                let at = |i: i64| border.source(from + i, n) as u32;
                let idx: Vec<u32> = (0..len as i64).map(at).collect();
                y.index_select(axis as isize, &idx)
            }
        };
        let (first, last) = (edge(-(before as i64), before), edge(n, after));
        let parts = [(before, &first), (n as usize, &y), (after, &last)];
        let parts: Vec<&Tensor> = parts.iter().filter(|p| p.0 > 0).map(|p| p.1).collect();
        y = Tensor::cat(&parts, axis as isize);
    }
    y
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The drawings above, and distances of several times the image.
    #[test]
    fn sources() {
        let line =
            |b: Border, n: i64| -> Vec<i64> { (-5..n + 5).map(|i| b.source(i, n)).collect() };
        assert_eq!(
            line(Border::Replicate, 3),
            [0, 0, 0, 0, 0, 0, 1, 2, 2, 2, 2, 2, 2]
        );
        assert_eq!(
            line(Border::Reflect, 3),
            [1, 2, 2, 1, 0, 0, 1, 2, 2, 1, 0, 0, 1]
        );
        assert_eq!(
            line(Border::Reflect101, 3),
            [1, 0, 1, 2, 1, 0, 1, 2, 1, 0, 1, 2, 1]
        );
        assert_eq!(
            line(Border::Wrap, 3),
            [1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1]
        );
        assert_eq!(line(Border::Reflect101, 1), [0; 11]);
    }
}
