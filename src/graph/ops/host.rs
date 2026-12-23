//! Integer arithmetic on the host, exact in 64 bits, when every input is known there: the shape
//! arithmetic that exporters leave in graphs, loop counters and conditions. On a GPU it also saves
//! waiting for the device. The bitwise operators always run here: on the device they would
//! see 32 bits.

use super::*;

/// Above this many elements the device is faster.
const LARGEST: usize = 1 << 16;

pub fn run(c: &Call) -> Out {
    let op = c.op.as_str();
    let bits = matches!(
        op,
        "BitShift" | "BitwiseAnd" | "BitwiseNot" | "BitwiseOr" | "BitwiseXor"
    );
    let first = match c.opt(0) {
        Some(v) => v,
        None if bits => c.arg(0)?,
        None => return Ok(None),
    };
    let known = c.ins.iter().flatten().all(|v| v.ints.is_some());
    let small = c.ins.iter().flatten().all(|v| v.t.len() <= LARGEST);
    if !bits && first.ints.is_some() && first.t.len() <= LARGEST && MOVES.contains(&op) {
        return moved(c, first).map(Some);
    }
    if !bits && !(known && small) {
        return Ok(None);
    }
    let dev = c.dev;
    let ty = first.t.dtype();
    let make = |v: Vec<i64>, shape: &[usize]| {
        let v = v.into_iter().map(|x| wrap(x, ty)).collect();
        Ok(Some(vec![Val::from_ints(v, shape, ty, dev)]))
    };
    let unary =
        |f: &dyn Fn(i64) -> i64| make(first.ints().into_iter().map(f).collect(), first.t.shape());
    let fold = |f: &dyn Fn(i64, i64) -> i64| -> Result<(Vec<i64>, Vec<usize>)> {
        c.arg(1)?;
        let mut acc = (first.ints(), first.t.shape().to_vec());
        for v in c.ins[1..].iter().flatten() {
            acc = zip(&acc.0, &acc.1, &v.ints(), v.t.shape(), f);
        }
        Ok(acc)
    };
    let arithmetic = |f: &dyn Fn(i64, i64) -> i64| fold(f).and_then(|(v, s)| make(v, &s));
    let test = |f: &dyn Fn(&i64, &i64) -> bool| {
        let (v, s) = fold(&|a, b| f(&a, &b) as i64)?;
        Ok(Some(vec![Val::from_ints(v, &s, DType::Bool, dev)]))
    };
    match op {
        "Add" | "Sum" => arithmetic(&i64::wrapping_add),
        "Sub" => arithmetic(&i64::wrapping_sub),
        "Mul" => arithmetic(&i64::wrapping_mul),
        // Integer division truncates, as in onnxruntime.
        "Div" => arithmetic(&|a, b| a.checked_div(b).unwrap_or(0)),
        "Mod" if c.int("fmod", 0) == 1 => arithmetic(&|a, b| a.checked_rem(b).unwrap_or(0)),
        "Mod" => arithmetic(&|a, b| {
            let r = a.checked_rem(b).unwrap_or(0);
            if r != 0 && (r < 0) != (b < 0) {
                r + b
            } else {
                r
            }
        }),
        "Pow" => arithmetic(&|a, b| if b < 0 { 0 } else { a.wrapping_pow(b as u32) }),
        "Max" => arithmetic(&i64::max),
        "Min" => arithmetic(&i64::min),
        "Neg" => unary(&i64::wrapping_neg),
        "Abs" => unary(&i64::wrapping_abs),
        "Sign" => unary(&i64::signum),
        "BitwiseAnd" => arithmetic(&|a, b| a & b),
        "BitwiseOr" => arithmetic(&|a, b| a | b),
        "BitwiseXor" => arithmetic(&|a, b| a ^ b),
        "BitwiseNot" => unary(&|a| !a),
        "BitShift" => {
            let width = ty.bits().filter(|&b| b < 32).unwrap_or(64) as i64;
            let left = c.str("direction", "") == "LEFT";
            arithmetic(&|a, b| match (0..width).contains(&b) {
                true if left => a << b,
                true => a >> b,
                false if left => 0,
                false => a >> 63,
            })
        }
        "And" => test(&|&a, &b| a != 0 && b != 0),
        "Or" => test(&|&a, &b| a != 0 || b != 0),
        "Xor" => test(&|&a, &b| (a != 0) != (b != 0)),
        "Equal" => test(&i64::eq),
        "Less" => test(&i64::lt),
        "LessOrEqual" => test(&i64::le),
        "Greater" => test(&i64::gt),
        "GreaterOrEqual" => test(&i64::ge),
        "Not" => {
            let v = first.ints().into_iter().map(|a| (a == 0) as i64).collect();
            let not = Val::from_ints(v, first.t.shape(), DType::Bool, dev);
            Ok(Some(vec![not]))
        }
        "Where" => {
            let (a, b) = (c.arg(1)?, c.arg(2)?);
            // Which side each element comes from, then its value.
            let shape =
                broadcast_shape(&broadcast_shape(first.t.shape(), a.t.shape()), b.t.shape());
            let (vc, va, vb) = (first.ints(), a.ints(), b.ints());
            let at = |v: &Val| source_index(v.t.shape(), &shape);
            let v = at(first)
                .into_iter()
                .zip(at(a).into_iter().zip(at(b)))
                .map(|(i, (j, k))| if vc[i] != 0 { va[j] } else { vb[k] })
                .collect();
            let v = Val::from_ints(v, &shape, a.t.dtype(), dev);
            Ok(Some(vec![v]))
        }
        "Range" => {
            let (start, end, step) = (first.int()?, c.arg(1)?.int()?, c.arg(2)?.int()?);
            let mut v = Vec::new();
            let mut x = start;
            while (step > 0 && x < end) || (step < 0 && x > end) {
                v.push(x);
                x += step;
            }
            let len = v.len();
            make(v, &[len])
        }
        "Concat" if first.t.rank() == 1 => {
            let v: Vec<i64> = c.ins.iter().flatten().flat_map(Val::ints).collect();
            let len = v.len();
            make(v, &[len])
        }
        "ReduceProd" | "ReduceSum" | "ReduceMax" | "ReduceMin" if first.t.rank() == 1 => {
            if math::reduce_axes(c, 1).is_none() || first.t.is_empty() {
                return Ok(None);
            }
            let v = first.ints().into_iter();
            let r = match op {
                "ReduceProd" => v.fold(1, i64::wrapping_mul),
                "ReduceSum" => v.fold(0, i64::wrapping_add),
                "ReduceMax" => v.fold(i64::MIN, i64::max),
                _ => v.fold(i64::MAX, i64::min),
            };
            let shape: &[usize] = if c.int("keepdims", 1) == 1 { &[1] } else { &[] };
            make(vec![r], shape)
        }
        _ => Ok(None),
    }
}

/// Operators that only choose and reorder elements of their first input.
const MOVES: &[&str] = &["Expand", "Gather", "Slice", "Split", "Tile", "Transpose"];

/// Runs the operator on the positions of the elements, then reads the elements there.
fn moved(c: &Call, first: &Val) -> Result<Vec<Val>> {
    let dev = Device::cpu();
    let n = first.t.len() as i64;
    let positions = Tensor::from_i32((0..n as i32).collect(), first.t.shape(), &dev);
    let mut ins = c.ins.to_vec();
    ins[0] = Some(Val::new(positions));
    let at = Call {
        ins: &ins,
        dev: &dev,
        ..*c
    };
    let out = match shape::run(&at)? {
        Some(out) => out,
        None => index::run(&at)?.unwrap_or_default(),
    };
    let v = first.ints();
    Ok(out
        .iter()
        .map(|p| {
            let picked = p.ints().iter().map(|&i| v[i as usize]).collect();
            Val::from_ints(picked, p.t.shape(), first.t.dtype(), c.dev)
        })
        .collect())
}

/// `x` as an integer type of 16 bits or fewer stores it.
fn wrap(x: i64, ty: DType) -> i64 {
    let Some(bits) = ty.bits().filter(|&b| b < 32 && ty != DType::Bool) else {
        return x;
    };
    let low = x & ((1 << bits) - 1);
    let signed = matches!(ty, DType::I16 | DType::I8 | DType::I4 | DType::I2);
    if signed && low >> (bits - 1) == 1 {
        low - (1 << bits)
    } else {
        low
    }
}

fn zip(
    a: &[i64],
    sa: &[usize],
    b: &[i64],
    sb: &[usize],
    f: &dyn Fn(i64, i64) -> i64,
) -> (Vec<i64>, Vec<usize>) {
    let shape = broadcast_shape(sa, sb);
    let (ia, ib) = (source_index(sa, &shape), source_index(sb, &shape));
    let v = ia.iter().zip(&ib).map(|(&i, &j)| f(a[i], b[j])).collect();
    (v, shape)
}

/// NumPy broadcasting of two shapes.
pub fn broadcast_shape(a: &[usize], b: &[usize]) -> Vec<usize> {
    let r = a.len().max(b.len());
    let at = |s: &[usize], i: usize| {
        if i + s.len() >= r {
            s[i + s.len() - r]
        } else {
            1
        }
    };
    (0..r)
        .map(|i| match (at(a, i), at(b, i)) {
            (1, n) | (n, 1) => n,
            (n, m) if n == m => n,
            _ => panic!("shapes {a:?} and {b:?} do not broadcast"),
        })
        .collect()
}

/// For each element of `to`, the element of a tensor of shape `from` broadcast onto it.
fn source_index(from: &[usize], to: &[usize]) -> Vec<usize> {
    let lead = to.len() - from.len();
    let total: usize = to.iter().product();
    (0..total)
        .map(|mut flat| {
            let (mut src, mut stride) = (0, 1);
            for d in (0..to.len()).rev() {
                let i = flat % to[d];
                flat /= to[d];
                if d >= lead {
                    let size = from[d - lead];
                    if size != 1 {
                        src += i * stride;
                    }
                    stride *= size;
                }
            }
            src
        })
        .collect()
}
