//! Fourier transforms, windows and mel filters.

use super::*;

pub fn run(c: &Call) -> Out {
    match c.op.as_str() {
        "DFT" => {
            let t = c.t(0)?;
            let length = c.opt(1).map(Val::int).transpose()?;
            let length = length.filter(|&l| l > 0).map(|l| l as usize);
            let a = if c.opset >= 20 {
                c.opt(2).map_or(Ok(-2), Val::int)?
            } else {
                c.int("axis", 1)
            };
            let a = axis(a, t.rank()) as isize;
            let (inverse, onesided) = (c.int("inverse", 0) == 1, c.int("onesided", 0) == 1);
            one(t.dft(a, length, inverse, onesided))
        }
        "STFT" => {
            let t = c.t(0)?;
            let step = c.arg(1)?.int()? as usize;
            let window = c.opt(2).map(|v| &v.t);
            let frame = match (c.opt(3), window) {
                (Some(n), _) => n.int()? as usize,
                (None, Some(w)) => w.len(),
                _ => return Err(c.fail("missing the frame length")),
            };
            let (batch, len) = match *t.shape() {
                [batch, len] | [batch, len, 1] => (batch, len),
                _ => return Err(c.fail("complex signals are not supported")),
            };
            let onesided = c.int("onesided", 1) == 1;
            one(t.reshape(&[batch, len]).stft(frame, step, window, onesided))
        }
        "HannWindow" | "HammingWindow" | "BlackmanWindow" => {
            let size = c.arg(0)?.int()? as usize;
            let periodic = c.int("periodic", 1) == 1;
            one(match c.op.as_str() {
                "HannWindow" => Tensor::hann_window(size, periodic, c.dev),
                "BlackmanWindow" => Tensor::blackman_window(size, periodic, c.dev),
                // Opset 17 has 25/46 and 21/46; 29 PyTorch's 0.54 and 0.46, configurable.
                _ => {
                    let (a, b) = if c.opset < 29 {
                        (25.0 / 46.0, 21.0 / 46.0)
                    } else {
                        let (a, b) = (c.float("alpha", 0.54), c.float("beta", 0.46));
                        (f64::from(a), f64::from(b))
                    };
                    Tensor::cosine_window(size, periodic, &[a, -b], c.dev)
                }
            })
        }
        "MelWeightMatrix" => mel_weights(c),
        _ => Ok(None),
    }
}

fn mel_weights(c: &Call) -> Out {
    let size = |i: usize| Ok::<_, Error>(c.arg(i)?.int()? as usize);
    let (bins, dft, rate) = (size(0)?, size(1)?, size(2)? as f64);
    let (lo, hi) = (c.arg(3)?.float()? as f64, c.arg(4)?.float()? as f64);
    let mel = |f: f64| 2595.0 * (1.0 + f / 700.0).log10();
    let hz = |m: f64| 700.0 * (10f64.powf(m / 2595.0) - 1.0);
    let freqs = dft / 2 + 1;
    // As ONNX's reference: the step divides by `bins + 2`, and edges are floored bins.
    let step = (mel(hi) - mel(lo)) / (bins + 2) as f64;
    let edge = |i: usize| ((dft as f64 + 1.0) * hz(mel(lo) + i as f64 * step) / rate).max(0.0);
    let edges: Vec<usize> = (0..bins + 2).map(|i| edge(i) as usize).collect();
    let mut m = vec![0.0f32; freqs * bins];
    let mut set = |f: usize, b: usize, v: f64| {
        if f < freqs {
            m[f * bins + b] = v as f32;
        }
    };
    for b in 0..bins {
        let (left, top, right) = (edges[b], edges[b + 1], edges[b + 2]);
        if top == left {
            set(top, b, 1.0);
        } else {
            let slope = (top - left) as f64;
            (left..=top).for_each(|f| set(f, b, (f - left) as f64 / slope));
        }
        if right > top {
            let slope = (right - top) as f64;
            (top..right).for_each(|f| set(f, b, (right - f) as f64 / slope));
        }
    }
    one(Tensor::from_vec(m, &[freqs, bins], c.dev))
}
