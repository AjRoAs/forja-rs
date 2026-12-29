//! Connected components of masks.

use forja::{DType, Tensor};
use rayon::prelude::*;

/// Which neighbours of a pixel touch it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Connectivity {
    /// Those that share a side.
    Four,
    /// Also those that share a corner.
    Eight,
}

/// Pixels of one component and the box around them, whose last row and column are inside.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Component {
    /// How many pixels it has.
    pub area: usize,
    /// The first column.
    pub left: usize,
    /// The first row.
    pub top: usize,
    /// The last column.
    pub right: usize,
    /// The last row.
    pub bottom: usize,
}

impl Component {
    const NONE: Component = Component {
        area: 0,
        left: usize::MAX,
        top: usize::MAX,
        right: 0,
        bottom: 0,
    };

    fn add(&mut self, y: usize, from: usize, to: usize) {
        self.area += to - from;
        self.left = self.left.min(from);
        self.right = self.right.max(to - 1);
        self.top = self.top.min(y);
        self.bottom = self.bottom.max(y);
    }
}

/// What [`connected_components`] finds.
pub struct Components {
    /// The number of the component of every pixel, `I32` and shaped as the mask. 0 is the
    /// background; the others count from 1 in every image, in the order of their first pixels.
    pub labels: Tensor,
    /// For every image, its components by number. The first is the background, with area 0 and a
    /// box of zeros if there is none.
    pub stats: Vec<Vec<Component>>,
}

/// The connected components of a mask `[h, w]`, or of several `[n, h, w]`: pixels that are not 0
/// belong to the foreground. Runs on the host, and the labels go back to the device of the mask.
pub fn connected_components(mask: &Tensor, connectivity: Connectivity) -> Components {
    let (h, w) = match *mask.shape() {
        [h, w] | [_, h, w] => (h, w),
        _ => panic!("a mask is [h, w] or [n, h, w], got {:?}", mask.shape()),
    };
    let count = if mask.rank() == 3 { mask.shape()[0] } else { 1 };
    let on: Vec<bool> = match mask.dtype() {
        DType::Bool | DType::U8 => mask.to_bytes().iter().map(|&v| v != 0).collect(),
        ty if ty.is_float() => mask.to_vec().iter().map(|&v| v != 0.0).collect(),
        _ => mask.to_vec_i64().iter().map(|&v| v != 0).collect(),
    };
    let mut labels = vec![0; on.len()];
    let stats = if h * w == 0 {
        vec![
            vec![Component {
                left: 0,
                top: 0,
                ..Component::NONE
            }];
            count
        ]
    } else {
        let images = on.par_chunks(h * w).zip(labels.par_chunks_mut(h * w));
        images
            .map(|(on, labels)| image(on, w, connectivity, labels))
            .collect()
    };
    Components {
        labels: Tensor::from_i32(labels, mask.shape(), mask.device()),
        stats,
    }
}

/// Neighbouring pixels of a row.
struct Run {
    y: usize,
    from: usize,
    to: usize,
}

/// The first run of the component of run `i`. Every run points to an earlier one.
fn first(parent: &mut [usize], mut i: usize) -> usize {
    while parent[i] != i {
        parent[i] = parent[parent[i]];
        i = parent[i];
    }
    i
}

fn image(on: &[bool], w: usize, connectivity: Connectivity, labels: &mut [i32]) -> Vec<Component> {
    let reach = (connectivity == Connectivity::Eight) as usize;
    let mut runs: Vec<Run> = Vec::new();
    let mut parent: Vec<usize> = Vec::new();
    // The runs of the row above that may still touch one of this row.
    let mut above = 0..0;
    for (y, row) in on.chunks(w).enumerate() {
        let start = runs.len();
        let mut x = 0;
        while let Some(skip) = row[x..].iter().position(|v| *v) {
            let from = x + skip;
            let to = row[from..].iter().position(|v| !*v).map_or(w, |n| from + n);
            let me = runs.len();
            runs.push(Run { y, from, to });
            parent.push(me);
            while above.start < above.end && runs[above.start].to + reach <= from {
                above.start += 1;
            }
            for other in above.clone() {
                if runs[other].from >= to + reach {
                    break;
                }
                let (a, b) = (first(&mut parent, me), first(&mut parent, other));
                parent[a.max(b)] = a.min(b);
            }
            x = to;
        }
        above = start..runs.len();
    }

    let mut stats = vec![Component::NONE];
    let mut number = vec![0; runs.len()];
    for (i, run) in runs.iter().enumerate() {
        // Never later than the run itself, so it has its number already.
        let root = first(&mut parent, i);
        if root == i {
            number[i] = stats.len();
            stats.push(Component::NONE);
        }
        number[i] = number[root];
        stats[number[i]].add(run.y, run.from, run.to);
        labels[run.y * w + run.from..run.y * w + run.to].fill(number[i] as i32);
    }
    background(&runs, on.len() / w, w, &mut stats[0]);
    stats
}

/// The gaps between runs.
fn background(runs: &[Run], h: usize, w: usize, stats: &mut Component) {
    let mut next = runs.iter().peekable();
    for y in 0..h {
        let mut x = 0;
        while let Some(run) = next.next_if(|r| r.y == y) {
            if run.from > x {
                stats.add(y, x, run.from);
            }
            x = run.to;
        }
        if x < w {
            stats.add(y, x, w);
        }
    }
    if stats.area == 0 {
        (stats.left, stats.top) = (0, 0);
    }
}
