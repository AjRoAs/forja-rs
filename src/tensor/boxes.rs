//! Boxes that overlap.

use super::*;

/// What [`Tensor::nms`] keeps.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Nms {
    /// A box goes when its intersection with a better one, over their union, is larger than this.
    pub overlap: f32,
    /// Only boxes with a larger score count, if there is a limit.
    pub score: Option<f32>,
    /// The most boxes that stay.
    pub most: usize,
}

impl Default for Nms {
    fn default() -> Nms {
        Nms {
            overlap: 0.5,
            score: None,
            most: usize::MAX,
        }
    }
}

impl Nms {
    /// The numbers of the boxes that stay, best first. Boxes are `[x1, y1, x2, y2]`; the first of
    /// several with the same score wins, and NaN counts as the lowest score.
    pub(crate) fn choose(&self, boxes: &[[f32; 4]], scores: &[f32]) -> Vec<u32> {
        let counts = |s: f32| self.score.is_none_or(|least| s > least);
        let mut order: Vec<usize> = (0..scores.len()).filter(|&i| counts(scores[i])).collect();
        let key = |i: usize| {
            if scores[i].is_nan() {
                f32::NEG_INFINITY
            } else {
                scores[i]
            }
        };
        order.sort_by(|&i, &j| key(j).total_cmp(&key(i)));
        let area = |b: &[f32; 4]| (b[2] - b[0]) * (b[3] - b[1]);
        // The coordinates and areas of the boxes kept, 16 to a group so that they are compared at
        // once. Boxes of NaN fill up the last one: they overlap nothing.
        let mut kept: Vec<[[f32; 16]; 5]> = Vec::new();
        let mut out = Vec::new();
        for i in order {
            if out.len() >= self.most {
                break;
            }
            let b = &boxes[i];
            let mine = area(b);
            let hit = kept.iter().any(|[x1, y1, x2, y2, areas]| {
                let mut hit = false;
                for k in 0..16 {
                    let w = smaller(b[2], x2[k]) - larger(b[0], x1[k]);
                    let h = smaller(b[3], y2[k]) - larger(b[1], y1[k]);
                    let both = w * h;
                    let over = both / (mine + areas[k] - both) > self.overlap;
                    hit |= (w > 0.0) & (h > 0.0) & over;
                }
                hit
            });
            if hit {
                continue;
            }
            let k = out.len() % 16;
            if k == 0 {
                kept.push([[f32::NAN; 16]; 5]);
            }
            let group = kept.last_mut().unwrap();
            for (d, v) in [b[0], b[1], b[2], b[3], mine].into_iter().enumerate() {
                group[d][k] = v;
            }
            out.push(i as u32);
        }
        out
    }
}

// Comparisons that, unlike `f32::min`, are single instructions, and that keep the NaN of `b`.
fn smaller(a: f32, b: f32) -> f32 {
    if a < b { a } else { b }
}
fn larger(a: f32, b: f32) -> f32 {
    if a > b { a } else { b }
}

impl Tensor {
    /// Non-maximum suppression of boxes `[n, 4]`, `x1, y1, x2, y2` with `x1 <= x2` and `y1 <= y2`,
    /// by their `scores` `[n]`: the numbers of those that stay, `I32` and best first. Like
    /// `torchvision.ops.nms`; runs on the host.
    pub fn nms(&self, scores: &Tensor, options: &Nms) -> Tensor {
        self.same_device(scores);
        let n = scores.len();
        assert!(
            scores.rank() == 1 && self.shape() == [n, 4],
            "nms of boxes {:?} with scores {:?}",
            self.shape(),
            scores.shape()
        );
        let host = Tensor::read_all(&[&self.to_dtype(DType::F32), &scores.to_dtype(DType::F32)]);
        let boxes = host[0].to_vec();
        let kept = options.choose(boxes.as_chunks::<4>().0, &host[1].to_vec());
        let len = kept.len();
        Tensor::from_i32(
            kept.into_iter().map(|i| i as i32).collect(),
            &[len],
            self.device(),
        )
    }
}
