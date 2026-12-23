//! Median filter: a sorting network without the steps that the middle value does not need. It is
//! the same for every pixel, so whole images go through it, or whole vectors on the CPU.

use crate::host::{Value, widest};
use crate::{Border, pad};
use forja::{DType, Tensor};
use rayon::prelude::*;

/// The median of the `size x size` pixels around each one, with the border repeated outwards. For
/// an even `size`, the upper one of the two in the middle, of a window with one more pixel above
/// and to the left. Of any type; gradients go to the pixel that was chosen.
pub fn median_blur(x: &Tensor, size: usize) -> Tensor {
    let [n, c, h, w] = crate::sizes(x);
    assert!(size > 0, "empty window");
    if x.is_empty() || size == 1 {
        return x.clone();
    }
    let steps = network(size * size);
    let r = size / 2;
    if crate::is_host(x) {
        let planes = [n * c, h, w];
        let ty = x.dtype();
        let y = match ty {
            DType::F64 => {
                let y = filter(&x.to_vec_f64(), planes, size, &steps);
                Some(Tensor::from_f64(y, x.shape(), x.device()))
            }
            DType::I64 | DType::U64 => None,
            _ if ty.is_float() => {
                let y = filter(&x.to_vec(), planes, size, &steps);
                Some(Tensor::from_vec(y, x.shape(), x.device()))
            }
            _ => {
                let y = filter(&x.to_vec_i32(), planes, size, &steps);
                Some(Tensor::from_i32(y, x.shape(), x.device()))
            }
        };
        if let Some(y) = y {
            return y.to_dtype(ty);
        }
    }
    let padded = pad(
        &x.to_dtype(crate::lane(x.dtype())),
        (r, r),
        (r, r),
        &Border::Replicate,
    );
    let at = |i: usize| padded.narrow(2, i / size, h).narrow(3, i % size, w);
    let mut v: Vec<Tensor> = (0..size * size).map(at).collect();
    for s in &steps {
        let (a, b) = (v[s.low].clone(), v[s.high].clone());
        if s.needs_low {
            v[s.low] = a.minimum(&b);
        }
        if s.needs_high {
            v[s.high] = a.maximum(&b);
        }
    }
    v[size * size / 2].to_dtype(x.dtype())
}

/// Leaves the smaller of two values at `low` and the larger at `high`, if anything later needs it.
#[derive(Clone, Copy)]
struct Step {
    low: usize,
    high: usize,
    needs_low: bool,
    needs_high: bool,
}

/// Batcher's odd-even merge sort of `n` values, as far as it takes to have the median in place
/// `n / 2`. For lengths that are no power of 2, the missing values count as infinite.
fn network(n: usize) -> Vec<Step> {
    let mut pairs = Vec::new();
    let whole = n.next_power_of_two();
    let mut p = 1;
    while p < whole {
        let mut k = p;
        while k > 0 {
            for j in (k % p..whole - k).step_by(2 * k) {
                for i in j..(j + k).min(whole - k) {
                    if i / (2 * p) == (i + k) / (2 * p) && i + k < n {
                        pairs.push((i, i + k));
                    }
                }
            }
            k /= 2;
        }
        p *= 2;
    }
    let mut needed = vec![false; n];
    needed[n / 2] = true;
    let mut steps = Vec::new();
    for &(low, high) in pairs.iter().rev() {
        let (needs_low, needs_high) = (needed[low], needed[high]);
        if needs_low || needs_high {
            (needed[low], needed[high]) = (true, true);
            steps.push(Step {
                low,
                high,
                needs_low,
                needs_high,
            });
        }
    }
    steps.reverse();
    steps
}

/// Pixels that go through the network together.
const LANES: usize = 64;

fn filter<T: Value>(x: &[T], [planes, h, w]: [usize; 3], size: usize, steps: &[Step]) -> Vec<T> {
    let r = size / 2;
    let wide = w + 2 * r;
    // Rows with their border, filled up so that every group of lanes is whole.
    let row = w.next_multiple_of(LANES) + 2 * r;
    let mut padded = vec![T::default(); planes * h * row];
    padded
        .par_chunks_mut(row)
        .zip(x.par_chunks(w))
        .for_each(|(to, from)| {
            to[..r].fill(from[0]);
            to[r..r + w].copy_from_slice(from);
            to[r + w..wide].fill(from[w - 1]);
        });
    let mut out = x.to_vec();
    let work = |v: &mut Vec<[T; LANES]>, (i, out): (usize, &mut [T])| {
        let (plane, y) = (i / h, i % h);
        let rows: Vec<&[T]> = (0..size)
            .map(|k| {
                let y = (y + k).saturating_sub(r).min(h - 1);
                &padded[(plane * h + y) * row..][..row]
            })
            .collect();
        line(&rows, out, v, steps);
    };
    let memory = || vec![[T::default(); LANES]; size * size];
    out.par_chunks_mut(w)
        .enumerate()
        .for_each_init(memory, work);
    out
}

fn line<T: Value>(rows: &[&[T]], out: &mut [T], v: &mut [[T; LANES]], steps: &[Step]) {
    widest!(plain::<T>(rows: &[&[T]], out: &mut [T], v: &mut [[T; LANES]], steps: &[Step]))
}

#[inline(always)]
fn plain<T: Value>(rows: &[&[T]], out: &mut [T], v: &mut [[T; LANES]], steps: &[Step]) {
    let size = rows.len();
    for (g, out) in out.chunks_mut(LANES).enumerate() {
        for (i, v) in v.iter_mut().enumerate() {
            v.copy_from_slice(&rows[i / size][g * LANES + i % size..][..LANES]);
        }
        for s in steps {
            let (a, b) = (v[s.low], v[s.high]);
            for l in 0..LANES {
                v[s.low][l] = if b[l] < a[l] { b[l] } else { a[l] };
            }
            for l in 0..LANES {
                v[s.high][l] = if b[l] < a[l] { a[l] } else { b[l] };
            }
        }
        out.copy_from_slice(&v[v.len() / 2][..out.len()]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A network that sorts all sequences of 0 and 1 sorts everything.
    #[test]
    fn networks_find_the_median() {
        for n in 1..=16usize {
            let steps = network(n);
            for bits in 0..1u32 << n {
                let mut v: Vec<u32> = (0..n).map(|i| bits >> i & 1).collect();
                for s in &steps {
                    let (a, b) = (v[s.low], v[s.high]);
                    (v[s.low], v[s.high]) = (a.min(b), a.max(b));
                }
                let zeros = n - bits.count_ones() as usize;
                assert_eq!(v[n / 2], (n / 2 >= zeros) as u32, "{n} values {bits:b}");
            }
        }
        println!(
            "steps for 3, 5, 7 and 9: {:?}",
            [9, 25, 49, 81].map(|n| network(n).len())
        );
    }
}
