//! Normalizations, dropout and losses.

use super::window::spatial;
use super::*;

pub fn run(c: &Call) -> Out {
    let x = || c.t(0);
    let eps = |d| c.float("epsilon", d);
    match c.op.as_str() {
        "Identity" => Ok(Some(vec![c.arg(0)?.clone()])),
        "Dropout" => dropout(c),
        "BatchNormalization" => batch_norm(c),
        "LayerNormalization" => {
            let t = x()?;
            let axes = from_axis(c, t);
            if c.outputs.len() > 1 {
                let mean = t.mean_axes(&axes);
                let inv = (t.var_axes(&axes) + eps(1e-5)).sqrt().recip();
                let y = scaled(c, &(&(t - &mean) * &inv))?;
                return many([y, mean, inv]);
            }
            one(scaled(c, &t.normalize(&axes, eps(1e-5)))?)
        }
        "RMSNormalization" => {
            let t = x()?;
            one(&t.rms_normalize(&from_axis(c, t), eps(1e-5)) * c.t(1)?)
        }
        "InstanceNormalization" => {
            let t = x()?;
            one(crate::nn::group_norm_scaled(t, t.shape()[1], eps(1e-5), c.t(1)?, c.t(2)?))
        }
        "GroupNormalization" => {
            let t = x()?;
            let (groups, ch) = (c.int("num_groups", 1) as usize, t.shape()[1]);
            // Opset 18 has one scale per group, 21 one per channel.
            let per_channel = |v: &Tensor| {
                if v.len() == groups && groups != ch {
                    v.reshape(&[groups, 1])
                        .expand(&[groups, ch / groups])
                        .reshape(&[ch])
                } else {
                    v.clone()
                }
            };
            let (scale, shift) = (per_channel(c.t(1)?), per_channel(c.t(2)?));
            one(crate::nn::group_norm_scaled(t, groups, eps(1e-5), &scale, &shift))
        }
        "MeanVarianceNormalization" => {
            let t = x()?;
            let axes = c.ints("axes").unwrap_or(vec![0, 2, 3]);
            let axes: Vec<isize> = axes.iter().map(|&a| a as isize).collect();
            let deviation = t.var_axes(&axes).sqrt() + eps(1e-9);
            one(&(t - &t.mean_axes(&axes)) / &deviation)
        }
        "LpNormalization" => {
            one(x()?.lp_normalize(c.int("axis", -1) as isize, c.int("p", 2) as u32))
        }
        "LRN" => {
            let t = x()?;
            let (size, ch) = (c.int("size", 1) as usize, t.shape()[1]);
            let (alpha, beta) = (c.float("alpha", 1e-4), c.float("beta", 0.75));
            let mut p = vec![(0, 0); t.rank()];
            let before = (size - 1) / 2;
            p[1] = (before, size - 1 - before);
            let squares = t.square().pad(&p);
            let sum = (1..size).fold(squares.narrow(1, 0, ch), |sum, k| {
                &sum + &squares.narrow(1, k, ch)
            });
            let d = &(&sum * (alpha / size as f32)) + c.float("bias", 1.0);
            one(t / &d.powf(beta))
        }
        "SoftmaxCrossEntropyLoss" | "NegativeLogLikelihoodLoss" => loss(c),
        _ => Ok(None),
    }
}

/// The axes from the `axis` attribute on.
fn from_axis(c: &Call, t: &Tensor) -> Vec<isize> {
    (axis(c.int("axis", -1), t.rank()) as isize..t.rank() as isize).collect()
}

/// `y` times input 1 plus input 2, if there is one.
fn scaled(c: &Call, y: &Tensor) -> Result<Tensor> {
    let y = y * c.t(1)?;
    Ok(match c.opt(2) {
        Some(b) => &y + &b.t,
        None => y,
    })
}

fn dropout(c: &Call) -> Out {
    let v = c.arg(0)?;
    let training = c.opt(2).map_or(Ok(0), Val::int)? != 0;
    let ratio = match c.opt(1) {
        Some(r) => r.float()?,
        None => c.float("ratio", 0.5),
    };
    if !training || ratio == 0.0 {
        let all = Tensor::ones(v.t.shape(), c.dev).to_dtype(DType::Bool);
        return Ok(Some(vec![v.clone(), Val::new(all)]));
    }
    let kept = random::uniform(c, v.t.shape(), 0.0, 1.0).ge(&c.full(ratio, &[]));
    let y = &v.t * &(&kept.to_dtype(DType::F32) * (1.0 / (1.0 - ratio)));
    many([y, kept])
}

fn batch_norm(c: &Call) -> Out {
    let t = c.t(0)?;
    let per_channel = |v: &Tensor| channels(v, t.rank());
    if c.int("training_mode", 0) == 1 {
        let axes: Vec<isize> = std::iter::once(0).chain(spatial(t)).collect();
        let m = c.float("momentum", 0.9);
        let y = t.normalize(&axes, c.float("epsilon", 1e-5));
        let y = &(&y * &per_channel(c.t(1)?)) + &per_channel(c.t(2)?);
        let running =
            |old: &Tensor, new: Tensor| &(old * m) + &(&new.reshape(old.shape()) * (1.0 - m));
        let mean = running(c.t(3)?, t.mean_axes(&axes));
        let var = running(c.t(4)?, t.var_axes(&axes));
        return many([y, mean, var]);
    }
    if c.t(1)?.is_tracked() || c.t(2)?.is_tracked() {
        // Training them: the way below reads their values.
        let inv = (c.t(4)? + c.float("epsilon", 1e-5)).sqrt().recip();
        let y = &(t - &per_channel(c.t(3)?)) * &per_channel(&inv);
        return one(&(&y * &per_channel(c.t(1)?)) + &per_channel(c.t(2)?));
    }
    let (scale, shift) = batch_norm_affine(c, |i| c.t(i).map(Tensor::to_vec))?;
    let per_channel = |v: Vec<f32>| {
        let len = v.len();
        channels(&Tensor::from_vec(v, &[len], c.dev), t.rank())
    };
    one(&(t * &per_channel(scale)) + &per_channel(shift))
}

/// Scale and shift per channel of an inference `BatchNormalization`: `x * scale + shift`.
pub(crate) fn batch_norm_affine(
    n: &Node,
    input: impl Fn(usize) -> Result<Vec<f32>>,
) -> Result<(Vec<f32>, Vec<f32>)> {
    let eps = n.float("epsilon", 1e-5);
    let (gamma, beta, mean, var) = (input(1)?, input(2)?, input(3)?, input(4)?);
    let scale: Vec<f32> = gamma
        .iter()
        .zip(&var)
        .map(|(&g, &v)| g / (v + eps).sqrt())
        .collect();
    let shift = beta
        .iter()
        .zip(&mean)
        .zip(&scale)
        .map(|((&b, &m), &s)| b - m * s)
        .collect();
    Ok((scale, shift))
}

/// Cross entropy over `[N, C, d...]`, from scores or from log-probabilities.
fn loss(c: &Call) -> Out {
    let (scores, labels) = (c.t(0)?, c.arg(1)?);
    let ignore = match c.attrs.get("ignore_index") {
        Some(Attr::Int(i)) => Some(*i),
        _ => None,
    };
    let logp = if c.op == "SoftmaxCrossEntropyLoss" {
        scores.log_softmax(1)
    } else {
        scores.clone()
    };
    let shape = labels.t.shape();
    let ids = labels.ints();
    let counts: Vec<f32> = ids
        .iter()
        .map(|&l| (Some(l) != ignore) as u8 as f32)
        .collect();
    let counts = Tensor::from_vec(counts, shape, c.dev);
    let ids: Vec<u32> = ids
        .iter()
        .map(|&l| if Some(l) == ignore { 0 } else { l as u32 })
        .collect();
    // `[N, 1, d...]` labels against `[1, C, 1...]`.
    let mut at = shape.to_vec();
    at.insert(1, 1);
    let ids_i32 = ids.iter().map(|&l| l as i32).collect();
    let classes = scores.shape()[1];
    let iota = Tensor::from_i32((0..classes as i32).collect(), &[classes], c.dev);
    let hot = Tensor::from_i32(ids_i32, &at, c.dev).eq(&channels(&iota, at.len()));
    let picked = (&logp * &hot.to_dtype(DType::F32))
        .sum_axis(1)
        .reshape(shape);
    let weights = match c.opt(2) {
        Some(w) => &w.t.index_select(0, &ids).reshape(shape) * &counts,
        None => counts,
    };
    let each = (&picked * &weights).neg();
    let total = match c.str("reduction", "mean").as_str() {
        "none" => each,
        "sum" => each.sum(),
        _ => &each.sum() / &weights.sum(),
    };
    many([total, logp])
}
