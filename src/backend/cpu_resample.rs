//! Resizing, average pooling and their gradients on the CPU: each line of the input is resampled
//! across once, and the lines of the output are sums of those, which stay in the cache.

use super::*;
use crate::backend::simd::widest_fma;

/// An axis with its taps apart: all the first ones, then all the second ones...
struct Across {
    /// The line goes through as it is.
    same: bool,
    out: usize,
    input: usize,
    /// `[taps, out]`. Inside of the input also where the weight is 0.
    at: Vec<u32>,
    weights: Vec<f32>,
    /// By tap, whether some weight is 0, which must hide what it is next to.
    holes: Vec<bool>,
}

impl Across {
    fn new(t: &Taps) -> Across {
        let out = t.first.len();
        assert_eq!(t.weights.len(), out * t.taps);
        let same = out == t.input
            && t.taps == 1
            && t.first.iter().enumerate().all(|(i, &f)| f as usize == i)
            && t.weights.iter().all(|&w| w == 1.0);
        let (mut at, mut weights) = (Vec::with_capacity(out * t.taps), Vec::with_capacity(out * t.taps));
        let mut holes = Vec::new();
        for k in 0..t.taps {
            let own = t.weights[k..].iter().step_by(t.taps);
            holes.push(own.clone().any(|&w| w == 0.0));
            for (&first, &w) in t.first.iter().zip(own) {
                let i = first as usize + k;
                assert!(w == 0.0 || i < t.input, "a tap outside of the input");
                at.push(i.min(t.input.saturating_sub(1)) as u32);
                weights.push(w);
            }
        }
        Across { same, out, input: t.input, at, weights, holes }
    }
}

#[inline(always)]
fn fused<const FMA: bool>(a: f32, b: f32, c: f32) -> f32 {
    if FMA { a.mul_add(b, c) } else { a * b + c }
}

/// A line of the input to a line of the output.
#[inline(always)]
fn line<const FMA: bool>(x: &[f32], o: &mut [f32], t: &Across) {
    assert!(x.len() == t.input && !x.is_empty());
    o.fill(0.0);
    let taps = t.at.chunks_exact(t.out).zip(t.weights.chunks_exact(t.out));
    for ((at, w), &holes) in taps.zip(&t.holes) {
        for ((o, &at), &w) in o.iter_mut().zip(at).zip(w) {
            // SAFETY: `Across::new` keeps every position below `input`, the length of `x`.
            let v = unsafe { *x.get_unchecked(at as usize) };
            *o = if holes && w == 0.0 { *o } else { fused::<FMA>(w, v, *o) };
        }
    }
}
widest_fma!(line_best, line, (x: &[f32], o: &mut [f32], t: &Across));

/// `o = w x`, or `o += w x`.
#[inline(always)]
fn add_line<const FMA: bool>(x: &[f32], o: &mut [f32], w: f32, first: bool) {
    if first {
        o.iter_mut().zip(x).for_each(|(o, &v)| *o = w * v);
    } else {
        o.iter_mut().zip(x).for_each(|(o, &v)| *o = fused::<FMA>(w, v, *o));
    }
}
widest_fma!(add_line_best, add_line, (x: &[f32], o: &mut [f32], w: f32, first: bool));

pub(super) fn resample(a: &[f32], planes: usize, [down, across]: [&Taps; 2], factor: f32) -> Buf {
    let (h, w, oh, ow) = (down.input, across.input, down.first.len(), across.first.len());
    assert!(a.len() >= planes * h * w && down.weights.len() == oh * down.taps);
    let mut out = scratch(planes * oh * ow);
    if out.is_empty() {
        return buf(out);
    }
    if h * w == 0 {
        out.fill(0.0);
        return buf(out);
    }
    let t = Across::new(across);
    for_rows(&mut out, ow, |s, chunk| {
        // The last lines that were resampled across, each at its number modulo the taps.
        let mut kept = vec![0.0f32; if t.same { 0 } else { down.taps * ow }];
        let mut which = vec![usize::MAX; down.taps];
        for (i, o) in chunk.chunks_exact_mut(ow).enumerate() {
            let (plane, y) = ((s / ow + i) / oh, (s / ow + i) % oh);
            let mut first = true;
            for (k, &weight) in down.weights[y * down.taps..][..down.taps].iter().enumerate() {
                if weight == 0.0 {
                    continue;
                }
                let row = down.first[y] as usize + k;
                assert!(row < h, "a tap outside of the input");
                let x = &a[(plane * h + row) * w..][..w];
                let slot = row % down.taps;
                let x = if t.same {
                    x
                } else {
                    let own = &mut kept[slot * ow..][..ow];
                    if which[slot] != plane * h + row {
                        line_best(x, own, &t);
                        which[slot] = plane * h + row;
                    }
                    own
                };
                add_line_best(x, o, weight, first);
                first = false;
            }
            if first {
                o.fill(0.0);
            } else if factor != 1.0 {
                o.iter_mut().for_each(|v| *v *= factor);
            }
        }
    });
    buf(out)
}
