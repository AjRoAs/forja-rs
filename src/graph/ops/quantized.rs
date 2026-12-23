//! Operators on 8-bit and packed values. Products of integers go through `F32`, which holds sums
//! up to 2^24 exactly.

use super::*;

pub fn run(c: &Call) -> Out {
    match c.op.as_str() {
        "QuantizeLinear" => {
            let zero = c.opt(2).map(|z| &z.t);
            // The type of the zero point, else `output_dtype`, else uint8.
            let to = match (zero, c.int("output_dtype", 0)) {
                (Some(z), _) => z.dtype(),
                (None, 0) => DType::U8,
                (None, t) => dtype_of(t)?,
            };
            if to.is_small_float() && c.int("saturate", 1) == 0 {
                return Err(c.fail("saturate 0 is not supported"));
            }
            let (axis, block) = (c.int("axis", 1), c.int("block_size", 0));
            one(c
                .t(0)?
                .quantize_linear(c.t(1)?, zero, axis as isize, block as usize, to))
        }
        "DequantizeLinear" => {
            let (axis, block) = (c.int("axis", 1), c.int("block_size", 0));
            let zero = c.opt(2).map(|z| &z.t);
            one(c
                .t(0)?
                .dequantize_linear(c.t(1)?, zero, axis as isize, block as usize))
        }
        "DynamicQuantizeLinear" => {
            let x = c.t(0)?;
            let v = x.to_vec();
            // The range always holds 0.
            let hi = v.iter().fold(0f32, |m, &x| m.max(x));
            let lo = v.iter().fold(0f32, |m, &x| m.min(x));
            let scale = if hi == lo { 1.0 } else { (hi - lo) / 255.0 };
            let zero = (-lo / scale).clamp(0.0, 255.0).round_ties_even();
            let scale = c.full(scale, &[]);
            let zero = Val::from_ints(vec![zero as i64], &[], DType::U8, c.dev);
            let y = x.quantize_linear(&scale, Some(&zero.t), 0, 0, DType::U8);
            Ok(Some(vec![Val::new(y), Val::new(scale), zero]))
        }
        "MatMulInteger" => {
            let (a, b) = (c.t(0)?, c.t(1)?);
            // One zero point per row of `a`, one per column of `b`.
            let a0 = c.opt(2).map(|z| match z.t.rank() {
                1 if z.t.len() > 1 => z.t.reshape(&[z.t.len(), 1]),
                _ => z.t.clone(),
            });
            let (a, b) = (
                centered(a, a0.as_ref()),
                centered(b, c.opt(3).map(|z| &z.t)),
            );
            let terms = a.shape().last().copied().unwrap_or(1);
            one(exact(&a, terms, |a| product::matmul(c, a, &b)))
        }
        "ConvInteger" => {
            let (x, w) = (c.t(0)?, c.t(1)?);
            let o = window::conv_options(c, x, w);
            let w0 = c.opt(3).map(|z| per_output(&z.t, w.rank()));
            let (x, w) = (
                centered(x, c.opt(2).map(|z| &z.t)),
                centered(w, w0.as_ref()),
            );
            let terms = w.shape()[1..].iter().product();
            one(exact(&x, terms, |x| x.conv(&w, &o)))
        }
        "QLinearMatMul" => {
            let (a, a_scale, b, b_scale) = (c.t(0)?, c.t(1)?, c.t(3)?, c.t(4)?);
            let (a0, b0) = (c.opt(2).map(|z| &z.t), c.opt(5).map(|z| &z.t));
            let y = product::matmul(c, &centered(a, a0), &centered(b, b0));
            let scale = &(a_scale * b_scale) / c.t(6)?;
            one(requantize(&(&y * &scale), &c.t(7)?.clone()))
        }
        "QLinearConv" => {
            let (x, w) = (c.t(0)?, c.t(3)?);
            let r = x.rank();
            let o = window::conv_options(c, x, w);
            let w0 = c.opt(5).map(|z| per_output(&z.t, r));
            let x = centered(x, c.opt(2).map(|z| &z.t));
            let mut y = x.conv(&centered(w, w0.as_ref()), &o);
            if let Some(b) = c.opt(8) {
                y = &y + &channels(&b.t.to_dtype(DType::F32), r);
            }
            let w_scale = match c.t(4)? {
                s if s.len() > 1 => channels(s, r),
                s => s.reshape(&[]),
            };
            let scale = &(&w_scale * c.t(1)?) / c.t(6)?;
            one(requantize(&(&y * &scale), c.t(7)?))
        }
        "DequantizePacked" => {
            let shape = usizes(&c.ints("shape").unwrap_or_default());
            let name = c.str("format", "");
            let dtype =
                gguf(&name).ok_or_else(|| c.fail(format!("format {name:?} is not supported")))?;
            let bytes = c.t(0)?.to_bytes();
            let t = Tensor::from_bytes(&bytes, &shape, dtype, c.dev);
            one(t.to_dtype(DType::F32))
        }
        "Pack" => pack(c),
        "Unpack" => unpack(c),
        _ => Ok(None),
    }
}

/// `x - zero` in `F32`.
fn centered(x: &Tensor, zero: Option<&Tensor>) -> Tensor {
    let x = x.to_dtype(DType::F32);
    match zero {
        Some(z) => &x - &z.to_dtype(DType::F32),
        None => x,
    }
}

/// One value per output channel against weights `[out, in, ...]`, or a scalar.
fn per_output(z: &Tensor, rank: usize) -> Tensor {
    let mut shape = vec![1; if z.len() > 1 { rank } else { 0 }];
    if let Some(first) = shape.first_mut() {
        *first = z.len();
    }
    z.reshape(&shape)
}

/// `f(a)`, linear in the integers `a` of up to 9 bits and with sums of `terms` products by others
/// of 9 bits, in `I32`. Long sums are done in two halves so that each stays within 2^24.
fn exact(a: &Tensor, terms: usize, f: impl Fn(&Tensor) -> Tensor) -> Tensor {
    if terms * 255 * 255 < 1 << 24 {
        return f(a).to_dtype(DType::I32);
    }
    let high = (a * (1.0 / 16.0)).floor();
    let low = a - &(&high * 16.0);
    let (high, low) = (f(&high).to_dtype(DType::I32), f(&low).to_dtype(DType::I32));
    let sixteen = Tensor::from_i32(vec![16], &[], a.device());
    &(&high * &sixteen) + &low
}

/// `y`, already in steps of the output, rounded and moved to the zero point, in its type.
fn requantize(y: &Tensor, zero: &Tensor) -> Tensor {
    let one = Tensor::ones(&[], y.device());
    let zero = zero.reshape(&vec![1; if zero.len() == 1 { 0 } else { zero.rank() }]);
    y.quantize_linear(&one, Some(&zero), 0, 0, zero.dtype())
}

/// The type of a `gguf:` format of `DequantizePacked`.
fn gguf(name: &str) -> Option<DType> {
    use DType::*;
    Some(match name.strip_prefix("gguf:")? {
        "q4_0" => Q4_0,
        "q4_1" => Q4_1,
        "q5_0" => Q5_0,
        "q5_1" => Q5_1,
        "q8_0" => Q8_0,
        "q2_k" => Q2K,
        "q3_k" => Q3K,
        "q4_k" => Q4K,
        "q5_k" => Q5K,
        "q6_k" => Q6K,
        "iq4_nl" => IQ4_NL,
        "iq4_xs" => IQ4_XS,
        "mxfp4" => MXFP4,
        "tq1_0" => TQ1_0,
        "tq2_0" => TQ2_0,
        "iq1_s" => IQ1_S,
        "iq1_m" => IQ1_M,
        "iq2_xxs" => IQ2_XXS,
        "iq2_xs" => IQ2_XS,
        "iq2_s" => IQ2_S,
        "iq3_xxs" => IQ3_XXS,
        "iq3_s" => IQ3_S,
        _ => return None,
    })
}

/// How codes are packed: base, codes per group and bits per group.
fn packing(c: &Call) -> Result<(u64, usize, usize)> {
    match (
        c.attrs.get("bits"),
        c.int("radix", 0),
        c.int("group_size", 0),
    ) {
        (Some(Attr::Int(b @ 1..=8)), 0, 0) => Ok((1 << b, 1, *b as usize)),
        (None, radix @ 2..=256, group @ 1..) => {
            let most = (radix as u64)
                .checked_pow(group as u32)
                .filter(|&m| m <= i64::MAX as u64)
                .ok_or_else(|| c.fail("groups of more than 63 bits"))?;
            let width = u64::BITS - (most - 1).leading_zeros();
            Ok((radix as u64, group as usize, width as usize))
        }
        _ => Err(c.fail("bits, or radix and group_size, are expected")),
    }
}

/// Applies `f` to every line along `axis`, which gives lines of `len` elements.
fn lines(
    v: &[i64],
    shape: &[usize],
    a: usize,
    len: usize,
    f: impl Fn(&[i64]) -> Vec<i64>,
) -> (Vec<i64>, Vec<usize>) {
    let n = shape[a];
    let inner: usize = shape[a + 1..].iter().product();
    let outer: usize = shape[..a].iter().product();
    let mut out = vec![0; outer * len * inner];
    for o in 0..outer {
        for i in 0..inner {
            let line: Vec<i64> = (0..n).map(|k| v[(o * n + k) * inner + i]).collect();
            for (k, x) in f(&line).into_iter().enumerate() {
                out[(o * len + k) * inner + i] = x;
            }
        }
    }
    let mut to = shape.to_vec();
    to[a] = len;
    (out, to)
}

fn pack(c: &Call) -> Out {
    let x = c.arg(0)?;
    let (radix, group, width) = packing(c)?;
    let to = c.dtype("output_type", DType::U8)?;
    let word = to.bits().unwrap_or(8);
    let a = axis(c.int("axis", -1), x.t.rank());
    let words = (x.t.shape()[a].div_ceil(group) * width).div_ceil(word);
    let (v, shape) = lines(&x.ints(), x.t.shape(), a, words, |line| {
        let mut out = vec![0i64; words];
        for (g, digits) in line.chunks(group).enumerate() {
            let code = digits
                .iter()
                .rev()
                .fold(0, |code, &d| code * radix + d as u64);
            for bit in (0..width).filter(|b| code >> b & 1 == 1) {
                let at = g * width + bit;
                out[at / word] |= 1 << (at % word);
            }
        }
        out
    });
    Ok(Some(vec![Val::from_ints(v, &shape, to, c.dev)]))
}

fn unpack(c: &Call) -> Out {
    let (x, count) = (c.arg(0)?, c.arg(1)?.int()? as usize);
    let (radix, group, width) = packing(c)?;
    let word = if x.t.dtype() == DType::U8 { 8 } else { 32 };
    let a = axis(c.int("axis", -1), x.t.rank());
    let words = (count.div_ceil(group) * width).div_ceil(word);
    if x.t.shape()[a] != words {
        return Err(c.fail(format!("{count} codes take {words} words")));
    }
    let (v, shape) = lines(&x.ints(), x.t.shape(), a, count, |line| {
        let bit = |at: usize| (line[at / word] >> (at % word) & 1) as u64;
        let mut out = Vec::with_capacity(count);
        for g in 0..count.div_ceil(group) {
            let mut code = (0..width).fold(0, |code, b| code | bit(g * width + b) << b);
            for _ in 0..group.min(count - g * group) {
                out.push((code % radix) as i64);
                code /= radix;
            }
        }
        out
    });
    Ok(Some(vec![Val::from_ints(v, &shape, DType::U8, c.dev)]))
}
