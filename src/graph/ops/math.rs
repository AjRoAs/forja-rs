//! Elementwise functions, comparisons, conversions and reductions.

use super::*;

pub fn run(c: &Call) -> Out {
    let x = || c.t(0);
    let y = || c.t(1);
    let alpha = |d| c.float("alpha", d);
    let op = c.op.as_str();
    match op {
        "Abs" => one(x()?.abs()),
        "Neg" => one(x()?.neg()),
        "Exp" => one(x()?.exp()),
        "Expm1" => one(x()?.expm1()),
        "Log" => one(x()?.ln()),
        "Log1p" => one(x()?.log1p()),
        "Sqrt" => one(x()?.sqrt()),
        "Reciprocal" => one(x()?.recip()),
        "Floor" => one(x()?.floor()),
        "Ceil" => one(x()?.ceil()),
        "Round" => one(x()?.round()),
        "Sign" => one(x()?.sign()),
        "Erf" => one(x()?.erf()),
        "Sin" => one(x()?.sin()),
        "Cos" => one(x()?.cos()),
        "Tan" => one(x()?.tan()),
        "Sinh" => one(x()?.sinh()),
        "Cosh" => one(x()?.cosh()),
        "Asin" => one(x()?.asin()),
        "Acos" => one(x()?.acos()),
        "Atan" => one(x()?.atan()),
        "Asinh" => one(x()?.asinh()),
        "Acosh" => one(x()?.acosh()),
        "Atanh" => one(x()?.atanh()),
        "Tanh" => one(x()?.tanh()),

        // Activations
        "Sigmoid" => one(x()?.sigmoid()),
        "Relu" => one(x()?.relu()),
        "LeakyRelu" => one(x()?.leaky_relu(alpha(0.01))),
        "ThresholdedRelu" => one(x()? * &(x()? - alpha(1.0)).step()),
        "PRelu" => one(&x()?.relu() - &(&x()?.neg().relu() * y()?)),
        "Elu" => one(x()?.elu(alpha(1.0))),
        "Selu" => {
            let (alpha, gamma) = (alpha(1.673_263_2), c.float("gamma", 1.050_701));
            one(&x()?.elu(alpha) * gamma)
        }
        "Celu" => {
            let a = alpha(1.0);
            let neg = (x()? * (1.0 / a)).neg().relu().neg();
            one(&x()?.relu() + &(&(neg.exp() - 1.0) * a))
        }
        "Softplus" => one(x()?.softplus()),
        "Softsign" => one(x()? / &(x()?.abs() + 1.0)),
        "HardSigmoid" => one(x()?.hard_sigmoid(alpha(0.2), c.float("beta", 0.5))),
        "HardSwish" => one(x()?.hard_swish()),
        "Mish" => one(x()?.mish()),
        "Swish" => one(x()? * &(x()? * alpha(1.0)).sigmoid()),
        "Gelu" => one(gelu(c, x()?)),
        "GeGLU" => one(&gelu(c, x()?) * y()?),
        "SwiGLU" => {
            let a = x()?;
            one(&(a * &(a * alpha(1.0)).sigmoid()) * y()?)
        }
        "Shrink" => {
            let t = x()?;
            let (lambd, bias) = (c.float("lambd", 0.5), c.float("bias", 0.0));
            let (lo, hi) = (t.lt(&c.full(-lambd, &[])), t.gt(&c.full(lambd, &[])));
            let zero = c.full(0.0, &[]);
            let up = Tensor::where_(&hi, &(t - bias), &zero);
            one(Tensor::where_(&lo, &(t + bias), &up))
        }
        "Clip" => clip(c),

        // Two or more inputs
        "Add" => one(x()? + y()?),
        "Sub" => one(x()? - y()?),
        "Mul" => one(x()? * y()?),
        "Div" => {
            let (a, b) = (x()?, y()?);
            let q = a / b;
            // Integer division truncates, as in onnxruntime.
            one(if is_int(a) && is_int(b) {
                q.to_dtype(DType::I32)
            } else {
                q
            })
        }
        "Pow" => {
            let (a, b) = (x()?, y()?);
            let p = if b.len() == 1 && !is_int(a) {
                // A constant exponent has faster paths, such as squares.
                let shape = host::broadcast_shape(a.shape(), b.shape());
                a.powf(b.to_vec()[0]).reshape(&shape)
            } else {
                a.pow(b)
            };
            one(p.to_dtype(working(a.dtype())))
        }
        "Mod" => one(modulo(x()?, y()?, c.int("fmod", 0) == 1, c.dev)),
        "Max" | "Min" | "Sum" | "Mean" => {
            let mut acc = x()?.clone();
            for v in c.ins[1..].iter().flatten() {
                acc = match op {
                    "Max" => acc.maximum(&v.t),
                    "Min" => acc.minimum(&v.t),
                    _ => &acc + &v.t,
                };
            }
            let count = c.ins.iter().flatten().count();
            one(if op == "Mean" {
                &acc * (1.0 / count as f32)
            } else {
                acc
            })
        }
        "Equal" => one(x()?.eq(y()?)),
        "Less" => one(x()?.lt(y()?)),
        "LessOrEqual" => one(x()?.le(y()?)),
        "Greater" => one(x()?.gt(y()?)),
        "GreaterOrEqual" => one(x()?.ge(y()?)),
        "Not" => one(x()?.eq(&Tensor::zeros(&[], c.dev).to_dtype(x()?.dtype()))),
        "And" => one((x()? * y()?).to_dtype(DType::Bool)),
        "Or" => one((x()? + y()?).to_dtype(DType::Bool)),
        "Xor" => one(x()?.ne(y()?)),
        "Range" => {
            // Floats, or integers that only the device knows.
            let (start, end, step) = (x()?, y()?, c.t(2)?);
            let value = |t: &Tensor| t.to_vec().first().copied().map(f64::from);
            let (Some(a), Some(b), Some(d)) = (value(start), value(end), value(step)) else {
                return Err(c.fail("one value expected"));
            };
            let len = ((b - a) / d).ceil().max(0.0) as usize;
            let v = (0..len).map(|i| (a + i as f64 * d) as f32).collect();
            one(Tensor::from_vec(v, &[len], c.dev).to_dtype(start.dtype()))
        }
        "Where" => one(Tensor::where_(x()?, y()?, c.t(2)?).to_dtype(y()?.dtype())),
        "IsNaN" => one(x()?.ne(x()?)),
        "IsInf" => {
            let inf = c.full(f32::INFINITY, &[]);
            let side = |name: &str, inf: &Tensor| -> Result<Tensor> {
                Ok(&x()?.eq(inf).to_dtype(DType::I32) * c.int(name, 1) as f32)
            };
            let (up, down) = (
                side("detect_positive", &inf)?,
                side("detect_negative", &inf.neg())?,
            );
            one((&up + &down).to_dtype(DType::Bool))
        }

        // Types
        "Cast" => cast(c, c.dtype("to", DType::F32)?),
        "CastLike" => cast(c, y()?.dtype()),
        "BitCast" => bit_cast(c),

        // Reductions
        "ReduceMean" => one(reduce(c, x()?, |t, a| t.mean_axis(a))),
        "ReduceSum" => one(reduce(c, x()?, |t, a| t.sum_axis(a))),
        "ReduceSumSquare" => one(reduce(c, &square(x()?), |t, a| t.sum_axis(a))),
        "ReduceL1" => one(reduce(c, &x()?.abs(), |t, a| t.sum_axis(a))),
        "ReduceL2" => one(reduce(c, &square(x()?), |t, a| t.sum_axis(a)).sqrt()),
        "ReduceLogSum" => one(reduce(c, x()?, |t, a| t.sum_axis(a)).ln()),
        "ReduceLogSumExp" if is_empty_reduction(c, x()?) => {
            one(reduce(c, x()?, |t, a| t.sum_axis(a)).ln())
        }
        "ReduceLogSumExp" => one(reduce(c, x()?, |t, a| t.logsumexp_axis(a))),
        "ReduceMax" | "ReduceMin" | "ReduceProd" => {
            let t = x()?;
            if is_empty_reduction(c, t) {
                let identity = match (op, t.dtype() == DType::Bool) {
                    ("ReduceMax", true) => 0.0,
                    ("ReduceMax", false) => f32::NEG_INFINITY,
                    ("ReduceMin", false) => f32::INFINITY,
                    _ => 1.0,
                };
                let axes = reduce_axes(c, t.rank()).unwrap_or_default();
                let mut shape = t.shape().to_vec();
                axes.iter().for_each(|&a| shape[a] = 1);
                let full = c.full(identity, &shape).to_dtype(working(t.dtype()));
                return one(reduce(c, &full, |t, _| t.clone()));
            }
            one(reduce(c, t, |t, a| match op {
                "ReduceMax" => t.max_axis(a),
                "ReduceMin" => t.min_axis(a),
                _ => t.prod_axis(a),
            }))
        }
        "ArgMax" | "ArgMin" => {
            let t = x()?;
            let a = axis(c.int("axis", 0), t.rank());
            let find = |t: &Tensor| match op {
                "ArgMax" => t.argmax_axis(a as isize),
                _ => t.argmin_axis(a as isize),
            };
            let mut at = if c.int("select_last_index", 0) == 1 {
                let last = t.shape()[a] as f32 - 1.0;
                &(&find(&t.flip(&[a as isize])) * -1.0) + last
            } else {
                find(t)
            };
            if c.int("keepdims", 1) == 0 {
                let mut shape = t.shape().to_vec();
                shape.remove(a);
                at = at.reshape(&shape);
            }
            one(at)
        }
        "CumSum" | "CumProd" => {
            let t = x()?;
            let a = axis(c.arg(1)?.int()?, t.rank()) as isize;
            let (exclusive, reverse) = (c.int("exclusive", 0) == 1, c.int("reverse", 0) == 1);
            one(if op == "CumSum" {
                t.cumsum(a, exclusive, reverse)
            } else {
                t.cumprod(a, exclusive, reverse)
            })
        }
        "LogCumSumExp" => {
            // Unlike CumSum and CumProd, the axis is an attribute.
            let t = x()?;
            let a = axis(c.int("axis", 0), t.rank()) as isize;
            let (exclusive, reverse) = (c.int("exclusive", 0) == 1, c.int("reverse", 0) == 1);
            one(t.logcumsumexp(a, exclusive, reverse))
        }
        "Softmax" | "LogSoftmax" => {
            let t = x()?;
            one(flattened(c, t, |t, a| match op {
                "Softmax" => t.softmax(a),
                _ => t.log_softmax(a),
            }))
        }
        "Hardmax" => one(flattened(c, x()?, |t, a| {
            let mut shape = vec![1; t.rank()];
            let k = t.shape()[a as usize];
            shape[a as usize] = k;
            let iota = Tensor::from_i32((0..k as i32).collect(), &shape, c.dev);
            t.argmax_axis(a).eq(&iota).to_dtype(DType::F32)
        })),
        _ => Ok(None),
    }
}

pub fn is_int(t: &Tensor) -> bool {
    Kind::of(t.dtype()) != Kind::Float
}

/// `x * x`, keeping integers.
fn square(x: &Tensor) -> Tensor {
    x * x
}

fn gelu(c: &Call, x: &Tensor) -> Tensor {
    if c.str("approximate", "none") == "tanh" {
        x.gelu()
    } else {
        x.gelu_erf()
    }
}

fn clip(c: &Call) -> Out {
    let t = c.t(0)?;
    let bound = |i: usize, name: &str| {
        let given = c.attrs.contains_key(name).then(|| c.float(name, 0.0));
        c.opt(i).map(|v| v.float()).transpose().map(|v| v.or(given))
    };
    let (lo, hi) = (bound(1, "min")?, bound(2, "max")?);
    if !is_int(t) {
        let (lo, hi) = (lo.unwrap_or(f32::NEG_INFINITY), hi.unwrap_or(f32::INFINITY));
        return one(t.clamp(lo, hi));
    }
    let at = |v: f32| c.full(v, &[]).to_dtype(DType::I32);
    let mut y = t.clone();
    if let Some(lo) = lo {
        y = y.maximum(&at(lo));
    }
    if let Some(hi) = hi {
        y = y.minimum(&at(hi));
    }
    one(y)
}

fn modulo(a: &Tensor, b: &Tensor, fmod: bool, dev: &Device) -> Tensor {
    let int = is_int(a);
    let (a, b) = (a.to_dtype(DType::F32), b.to_dtype(DType::F32));
    let q = &a / &b;
    let q = if fmod { q.trunc() } else { q.floor() };
    let mut r = &a - &(&b * &q);
    if !fmod && !int {
        // A finite x over an infinite y: x if their signs agree, else y, as Python's %.
        let inf = Tensor::full(f32::INFINITY, &[], dev);
        let edge = &b.abs().eq(&inf).to_dtype(DType::I32) * &a.abs().lt(&inf).to_dtype(DType::I32);
        let same = (&a * &b).ge(&Tensor::zeros(&[], dev));
        r = Tensor::where_(&edge, &Tensor::where_(&same, &a, &b), &r);
    }
    if int {
        r.round().to_dtype(DType::I32)
    } else {
        r
    }
}

fn cast(c: &Call, to: DType) -> Out {
    let v = c.arg(0)?;
    if to.is_float() {
        let t = v.t.to_dtype(DType::F32);
        // To 16 bits, rounded as if it were stored.
        return one(t.to_dtype(to).to_dtype(DType::F32));
    }
    // The 8- and 4-bit floats clamp what does not fit, unless told otherwise.
    if to.is_small_float() && c.int("saturate", 1) == 1 {
        return one(v.t.to_dtype_saturated(to));
    }
    if let Some(ints) = &v.ints {
        let bits = to.bits().unwrap_or(64) as u32;
        let v = match to {
            DType::Bool => ints.iter().map(|&x| (x != 0) as i64).collect(),
            DType::I32 => ints.iter().map(|&x| x as i32 as i64).collect(),
            DType::U32 => ints.iter().map(|&x| x as u32 as i64).collect(),
            _ if bits >= 32 => ints.to_vec(),
            _ => return one(v.t.to_dtype(to)),
        };
        let v = Val::from_ints(v, c.t(0)?.shape(), to, c.dev);
        return Ok(Some(vec![v]));
    }
    one(v.t.to_dtype(working(to)))
}

/// The bits of the input read as another type of the same size.
fn bit_cast(c: &Call) -> Out {
    let v = c.arg(0)?;
    let to = c.dtype("to", DType::F32)?;
    let shape = v.t.shape();
    if to.bits() == Some(64) {
        // Values of 64 bits compute in 32: a double has the digits of an `f32`.
        return if to == DType::F64 {
            let f = |b: i64| f64::from_bits(b as u64) as f32;
            let f = v.ints().into_iter().map(f).collect();
            one(Tensor::from_vec(f, shape, c.dev))
        } else if is_int(&v.t) {
            Ok(Some(vec![v.clone()]))
        } else {
            let bits = v.t.to_vec().into_iter().map(|x| f64::from(x).to_bits());
            integers(bits.map(|b| b as i64).collect(), shape, c.dev)
        };
    }
    if !is_int(&v.t) && to.bits() == Some(16) {
        return Err(c.fail("from a 16-bit float, which is computed in 32 bits"));
    }
    if to == DType::U32 || (v.t.dtype() == DType::I32 && to == DType::I32) {
        // As a U32 the values may exceed I32, so they come from the host.
        let bytes = v.ints().into_iter().map(|x| match to {
            DType::U32 => x as u32 as i64,
            _ => x as i32 as i64,
        });
        if is_int(&v.t) {
            let v = Val::from_ints(bytes.collect(), shape, to, c.dev);
            return Ok(Some(vec![v]));
        }
    }
    let bytes = v.t.to_bytes();
    let t = Tensor::from_bytes(&bytes, shape, to, c.dev);
    one(t.to_dtype(working(to)))
}

/// Axes of a reduction: attribute, or input 1 from opset 13 (ReduceSum) or 18 (the others).
/// `None` when nothing is to be reduced.
pub fn reduce_axes(c: &Call, rank: usize) -> Option<Vec<usize>> {
    match c.list("axes", 1) {
        Some(a) if !a.is_empty() => Some(a.iter().map(|&a| axis(a, rank)).collect()),
        _ if c.int("noop_with_empty_axes", 0) == 1 => None,
        _ => Some((0..rank).collect()),
    }
}

fn is_empty_reduction(c: &Call, t: &Tensor) -> bool {
    let axes = reduce_axes(c, t.rank());
    axes.is_some_and(|a| a.iter().any(|&d| t.shape()[d] == 0))
}

fn reduce(c: &Call, x: &Tensor, f: impl Fn(&Tensor, isize) -> Tensor) -> Tensor {
    let Some(axes) = reduce_axes(c, x.rank()) else {
        return x.clone();
    };
    let y = axes.iter().fold(x.clone(), |y, &a| f(&y, a as isize));
    if c.int("keepdims", 1) == 1 {
        return y;
    }
    let shape: Vec<usize> = (0..x.rank())
        .filter(|d| !axes.contains(d))
        .map(|d| y.shape()[d])
        .collect();
    y.reshape(&shape)
}

/// `f` along `axis`. Before opset 13 the axes from `axis` on are flattened into one.
fn flattened(c: &Call, x: &Tensor, f: impl Fn(&Tensor, isize) -> Tensor) -> Tensor {
    if c.opset >= 13 {
        return f(x, axis(c.int("axis", -1), x.rank()) as isize);
    }
    let a = axis(c.int("axis", 1), x.rank());
    let rows: usize = x.shape()[..a].iter().product();
    f(&x.reshape(&[rows, x.len() / rows.max(1)]), 1).reshape(x.shape())
}
