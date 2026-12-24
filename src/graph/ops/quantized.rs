//! Operators on 8-bit and packed values. Products of integers are computed as such where values are
//! in host memory, and go through `F32` elsewhere, which holds sums up to 2^24 exactly.

use super::*;
use crate::ConvOptions;
use crate::backend::integer::{Output, Steps};
use crate::tensor::integer::{IntWeights, limits};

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
            if let Some(y) = rounded(c.t(0)?, c.t(1)?, zero, to) {
                return one(y);
            }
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
            let flat = x.reshape(&[x.len()]);
            let steps = |lo: f32, hi: f32| {
                let scale = if hi == lo { 1.0 } else { (hi - lo) / 255.0 };
                (
                    scale,
                    (-lo / scale).clamp(0.0, 255.0).round_ties_even() as i32,
                )
            };
            if let Some((y, scale, zero)) =
                flat.int_round(Steps::PerRow(&steps), DType::U8, [0, 255])
            {
                let zero = Val::from_ints(vec![zero[0] as i64], &[], DType::U8, c.dev);
                return Ok(Some(vec![
                    Val::new(y.reshape(x.shape())),
                    Val::new(c.full(scale[0], &[])),
                    zero,
                ]));
            }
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
            let sides = [side(x, None, c.opt(2)), side(w, None, c.opt(3))];
            if let [Some(x), Some(w)] = sides
                && let Some(y) = in_integers(x, w, None, Some(&o), Output::I32)
            {
                return one(y);
            }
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
            if let Some(y) = fused(c, x, w, Some(&o))? {
                return one(y);
            }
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
        // The product by a `[outputs, inputs]` matrix with the inputs of `QLinearConv`, which
        // `Graph::fuse_integer` makes. Without a scale for the result it is a float, or the sums if
        // `integer` is 1.
        "forja.QLinear" => match fused(c, c.t(0)?, c.t(3)?, None)? {
            Some(y) => one(y),
            None => Err(c.fail("only for devices with values in host memory")),
        },
        // Each code through a table with the results for the 256 bytes.
        "forja.Lookup" => {
            let table = c
                .t(1)?
                .to_bytes()
                .try_into()
                .map_err(|_| c.fail("a table of 256"))?;
            let to = if c.int("signed", 0) == 1 {
                DType::I8
            } else {
                DType::U8
            };
            let y = c.t(0)?.int_lookup(&table, to);
            one(y.ok_or_else(|| c.fail("only for devices with values in host memory"))?)
        }
        "com.microsoft.QLinearAdd" => {
            let (a, b) = (c.t(0)?, c.t(3)?);
            let (sides, zero) = (
                [side(a, c.opt(1), c.opt(2)), side(b, c.opt(4), c.opt(5))],
                c.opt(7),
            );
            let to = zero.map_or(DType::U8, |z| z.t.dtype());
            if let [Some(l), Some(r)] = sides
                && let ([ls], [lz], [rs], [rz]) =
                    (&l.scale[..], &l.zero[..], &r.scale[..], &r.zero[..])
            {
                let (y, zero) = (c.t(6)?.item(), zero.map_or(0, |z| z.t.to_vec_i32()[0]));
                if let Some(y) = a.int_add((*lz, ls / y), b, (*rz, rs / y), zero, to) {
                    return one(y);
                }
            }
            let sum = &opened(c, 0)? + &opened(c, 3)?;
            one(sum.quantize_linear(c.t(6)?, zero.map(|z| &z.t), 0, 0, to))
        }
        "com.microsoft.QLinearMul" => {
            let y = &opened(c, 0)? * &opened(c, 3)?;
            closed(c, &y, 6)
        }
        "com.microsoft.QLinearSigmoid" => closed(c, &opened(c, 0)?.sigmoid(), 3),
        "com.microsoft.QLinearLeakyRelu" => {
            let y = opened(c, 0)?.leaky_relu(c.float("alpha", 0.01));
            closed(c, &y, 3)
        }
        "com.microsoft.QLinearConcat" => {
            let parts = (2..c.ins.len())
                .step_by(3)
                .map(|i| opened(c, i))
                .collect::<Result<Vec<_>>>()?;
            let y = Tensor::cat(&parts.iter().collect::<Vec<_>>(), c.int("axis", 0) as isize);
            closed(c, &y, 0)
        }
        "com.microsoft.QLinearGlobalAveragePool" => {
            let x = c.t(0)?;
            if c.int("channels_last", 0) == 1 {
                return Err(c.fail("channels_last 1 is not supported"));
            }
            let planes = x
                .shape()
                .get(2..)
                .unwrap_or_default()
                .iter()
                .product::<usize>();
            if let Some(sums) = x.int_plane_sums() {
                let zero = c.opt(2).map_or(0, |z| z.t.to_vec_i32()[0]);
                let sums = &sums - &Tensor::from_i32(vec![zero * planes as i32], &[], c.dev);
                let y = &sums.to_dtype(DType::F32)
                    * (c.t(1)?.item() / (c.t(3)?.item() * planes as f32));
                return one(requantize(&y, c.t(4)?));
            }
            let y = opened(c, 0)?;
            closed(c, &y.mean_axes(&window::spatial(&y)), 3)
        }
        "com.microsoft.QGemm" => {
            let turned = |t: Tensor, name: &str| {
                if c.int(name, 0) == 1 {
                    t.transpose(0, 1)
                } else {
                    t
                }
            };
            let b0 = c.opt(5).map(|z| &z.t);
            let (a, b) = (
                turned(centered(c.t(0)?, c.opt(2).map(|z| &z.t)), "transA"),
                c.t(3)?,
            );
            // The scales of `B` are one per output, its last axis after the transposition.
            let mut y = a.matmul(&turned(b.to_dtype(DType::F32), "transB"));
            if let Some(z) = b0 {
                y = &y - &(&a.sum_axis(1) * &z.to_dtype(DType::F32));
            }
            if let Some(bias) = c.opt(6) {
                y = &y + &(&bias.t.to_dtype(DType::F32) * (1.0 / c.float("alpha", 1.0)));
            }
            let y = &y * &(&(c.t(1)? * c.t(4)?) * c.float("alpha", 1.0));
            if c.opt(7).is_none() {
                one(y)
            } else {
                closed(c, &y, 7)
            }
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

/// `QuantizeLinear` to bytes with one scale, where values are in host memory.
fn rounded(x: &Tensor, scale: &Tensor, zero: Option<&Tensor>, to: DType) -> Option<Tensor> {
    let one = scale.len() == 1 && zero.is_none_or(|z| z.len() == 1);
    if !one || !matches!(to, DType::I8 | DType::U8) || x.is_empty() || x.rank() == 0 {
        return None;
    }
    x.as_slice()?;
    let zero = zero.map_or(0, |z| z.to_vec_i32()[0]);
    Some(
        x.int_round(Steps::Fixed(scale.to_vec()[0], zero), to, limits(to))?
            .0,
    )
}

/// A factor with its scales and zero points on the host.
struct Side<'a> {
    codes: &'a Tensor,
    scale: Vec<f32>,
    zero: Vec<i32>,
}

/// `None` where reading them would wait for a device.
fn side<'a>(codes: &'a Tensor, scale: Option<&Val>, zero: Option<&Val>) -> Option<Side<'a>> {
    Tensor::zeros(&[], codes.device()).as_slice()?;
    Some(Side {
        codes,
        scale: scale.map_or(vec![1.0], |s| s.t.to_vec()),
        zero: zero.map_or(vec![0], |z| z.t.to_vec_i32()),
    })
}

/// A convolution, or without options a product by `[outputs, inputs]` weights, in integers.
fn in_integers(
    x: Side,
    w: Side,
    bias: Option<&Tensor>,
    o: Option<&ConvOptions>,
    to: Output,
) -> Option<Tensor> {
    let outputs = w.codes.shape()[0];
    let fits = |n: usize| n == 1 || n == outputs;
    let ([x_scale], [x_zero]) = (&x.scale[..], &x.zero[..]) else {
        return None;
    };
    if !fits(w.scale.len()) || !fits(w.zero.len()) {
        return None;
    }
    let bias = bias.map_or(Vec::new(), Tensor::to_vec_i32);
    let scale: Vec<f32> = w.scale.iter().map(|s| s * x_scale).collect();
    let weights = IntWeights {
        codes: w.codes,
        zero: &w.zero,
        scale: &scale,
        bias: &bias,
    };
    match o {
        Some(o) => x.codes.int_conv(*x_zero, &weights, o, to),
        None => x.codes.int_product(&[*x_zero], &[1.0], &weights, to),
    }
}

/// `QLinearConv`, or the product with the same inputs. Without a scale for the result, input 6, it
/// is in `F32`, or in `I32` if `integer` is 1.
fn fused(c: &Call, x: &Tensor, w: &Tensor, o: Option<&ConvOptions>) -> Result<Option<Tensor>> {
    let (Some(mut x), Some(mut w)) = (side(x, c.opt(1), c.opt(2)), side(w, c.opt(4), c.opt(5)))
    else {
        return Ok(None);
    };
    let to = match c.opt(6) {
        Some(y) => {
            // In the order of onnxruntime, for the same rounding.
            let (y, by) = (y.t.item(), std::mem::replace(&mut x.scale, vec![1.0])[0]);
            w.scale.iter_mut().for_each(|s| *s = by * *s / y);
            let zero = c.opt(7);
            Output::Codes {
                signed: zero.is_some_and(|z| z.t.dtype() == DType::I8),
                zero: zero.map_or(0, |z| z.t.to_vec_i32()[0]),
            }
        }
        None if c.int("integer", 0) == 1 => Output::I32,
        None => Output::F32,
    };
    Ok(in_integers(x, w, c.opt(8).map(|b| &b.t), o, to))
}

/// Codes with their scale and zero point in the inputs from `i` on, in `F32`.
fn opened(c: &Call, i: usize) -> Result<Tensor> {
    Ok(c.t(i)?
        .dequantize_linear(c.t(i + 1)?, c.opt(i + 2).map(|z| &z.t), 0, 0))
}

/// `y` as codes with the scale and zero point in the inputs from `i` on.
fn closed(c: &Call, y: &Tensor, i: usize) -> Out {
    let zero = c.opt(i + 1).map(|z| &z.t);
    one(y.quantize_linear(c.t(i)?, zero, 0, 0, zero.map_or(DType::U8, Tensor::dtype)))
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
