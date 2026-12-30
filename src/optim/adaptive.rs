//! Optimizers with per-parameter statistics beyond Adam's: AdaGrad, RMSprop, Adafactor, LAMB,
//! Adan, Lion and Muon. Each follows the reference named in its documentation, which the tests
//! compare against.

use std::prelude::v1::*;
use super::{Given, Rule, Slots, l2, per_parameter};
use crate::backend::Step;
use crate::nn::Param;
use crate::tensor::paired::{Factored, factored, mix};
use crate::{DType, Tensor, autocast};

per_parameter!(
    AdaGrad, RmsProp, Adafactor, Lamb, Adan, Lion, Muon, RAdam, NAdam, Adamax, Adadelta, ASGD,
    Rprop, Lars, Adam8
);

fn scalar(value: f32, like: &Tensor) -> Tensor {
    Tensor::full(value, &[], like.device())
}

/// Root mean square of all the elements, as a tensor of shape `[]`.
fn rms(x: &Tensor) -> Tensor {
    x.square().mean().sqrt()
}

/// AdaGrad, as `torch.optim.Adagrad`.
pub struct AdaGrad {
    /// The learning rate.
    pub lr: f32,
    /// The rate at step `t` is `lr / (1 + (t - 1) * lr_decay)`.
    pub lr_decay: f32,
    /// L2 penalty added to the gradient.
    pub weight_decay: f32,
    /// Added to the root of the sum of squares.
    pub eps: f32,
    /// What the sum of squares starts from.
    pub initial_accumulator_value: f32,
    slots: Slots,
}

impl AdaGrad {
    /// PyTorch's defaults for the rest.
    pub fn new(params: Vec<(String, Param)>, lr: f32) -> AdaGrad {
        AdaGrad {
            lr,
            lr_decay: 0.0,
            weight_decay: 0.0,
            eps: 1e-10,
            initial_accumulator_value: 0.0,
            slots: Slots::new(params),
        }
    }
}

impl Rule for AdaGrad {
    fn names(&self) -> &'static [&'static str] {
        &["sum"]
    }
    fn update(&self, p: &Tensor, g: &Tensor, t: i32, bufs: &[Tensor]) -> (Tensor, Vec<Tensor>) {
        let g = l2(g, p, self.weight_decay);
        let clr = self.lr / (1.0 + (t - 1) as f32 * self.lr_decay);
        let sum = match (bufs, self.initial_accumulator_value) {
            ([sum], _) => sum + &g.square(),
            (_, 0.0) => g.square(),
            (_, init) => g.square() + init,
        };
        let std = sum.sqrt() + self.eps;
        (p - &(&(&g / &std) * clr), vec![sum])
    }
    fn in_place(&self, t: i32) -> Option<Step> {
        let lr = self.lr / (1.0 + (t - 1) as f32 * self.lr_decay);
        Some(Step::AdaGrad { lr, decay: self.weight_decay, eps: self.eps })
    }
}

/// RMSprop, as `torch.optim.RMSprop`, with its momentum and centered variants.
pub struct RmsProp {
    /// The learning rate.
    pub lr: f32,
    /// Smoothing of the mean square.
    pub alpha: f32,
    /// Added to the root of the mean square.
    pub eps: f32,
    /// L2 penalty added to the gradient.
    pub weight_decay: f32,
    /// How much of the last update each step keeps.
    pub momentum: f32,
    /// Divides by an estimate of the variance of the gradient instead of its mean square.
    pub centered: bool,
    slots: Slots,
}

impl RmsProp {
    /// PyTorch's defaults for the rest.
    pub fn new(params: Vec<(String, Param)>, lr: f32) -> RmsProp {
        RmsProp {
            lr,
            alpha: 0.99,
            eps: 1e-8,
            weight_decay: 0.0,
            momentum: 0.0,
            centered: false,
            slots: Slots::new(params),
        }
    }
}

impl Rule for RmsProp {
    fn names(&self) -> &'static [&'static str] {
        match (self.momentum > 0.0, self.centered) {
            (false, false) => &["square_avg"],
            (true, false) => &["square_avg", "momentum_buffer"],
            (false, true) => &["square_avg", "grad_avg"],
            (true, true) => &["square_avg", "momentum_buffer", "grad_avg"],
        }
    }
    fn update(&self, p: &Tensor, g: &Tensor, _: i32, bufs: &[Tensor]) -> (Tensor, Vec<Tensor>) {
        let g = l2(g, p, self.weight_decay);
        let a = self.alpha;
        let momentum = self.momentum > 0.0;
        let fresh = bufs.is_empty();
        let sq = match bufs.first() {
            Some(sq) => &(sq * a) + &(g.square() * (1.0 - a)),
            None => g.square() * (1.0 - a),
        };
        let mut out = vec![sq.clone()];
        let avg = if self.centered {
            let ga = match fresh {
                true => &g * (1.0 - a),
                false => &(bufs.last().unwrap() * a) + &(&g * (1.0 - a)),
            };
            // Rounding can make the variance slightly negative.
            let var = (&sq - &ga.square()).maximum(&scalar(0.0, &sq));
            out.push(ga);
            var.sqrt() + self.eps
        } else {
            sq.sqrt() + self.eps
        };
        let mut d = &g / &avg;
        if momentum {
            d = match fresh {
                true => d,
                false => &(&bufs[1] * self.momentum) + &d,
            };
            out.insert(1, d.clone());
        }
        (p - &(&d * self.lr), out)
    }
    fn in_place(&self, _: i32) -> Option<Step> {
        let plain = self.momentum <= 0.0 && !self.centered;
        plain.then_some(Step::RmsProp {
            lr: self.lr,
            decay: self.weight_decay,
            alpha: self.alpha,
            eps: self.eps,
        })
    }
}

/// Adafactor (Shazeer and Stern 2018) as `transformers.optimization.Adafactor`: the second moment
/// of a matrix is kept as the means of its rows and columns, so it takes memory for a vector.
/// Tensors of rank 3 and more factor their last two axes.
///
/// With `relative_step` the rate is `min(lr, 1 / √t)` (Hugging Face fixes `lr` at 0.01), and with
/// `scale_parameter` it is multiplied by the root mean square of the parameter, at least `eps2`.
/// The decoupled weight decay uses that same rate; Burn's uses `lr` alone.
pub struct Adafactor {
    /// The learning rate, or its limit with `relative_step`.
    pub lr: f32,
    /// Added to the squared gradient.
    pub eps1: f32,
    /// Smallest root mean square of a parameter when scaling the step.
    pub eps2: f32,
    /// Largest root mean square of the update before the rate.
    pub clip_threshold: f32,
    /// The second moment decays by `1 - t^decay_rate`.
    pub decay_rate: f32,
    /// Lowers the rate with the steps, as above.
    pub relative_step: bool,
    /// Multiplies the rate by the size of the parameter, as above.
    pub scale_parameter: bool,
    /// Decoupled, with the rate of the step.
    pub weight_decay: f32,
    slots: Slots,
}

impl Adafactor {
    /// The defaults of transformers, with `relative_step` and `scale_parameter`.
    pub fn new(params: Vec<(String, Param)>, lr: f32) -> Adafactor {
        Adafactor {
            lr,
            eps1: 1e-30,
            eps2: 1e-3,
            clip_threshold: 1.0,
            decay_rate: -0.8,
            relative_step: true,
            scale_parameter: true,
            weight_decay: 0.0,
            slots: Slots::new(params),
        }
    }
}

impl Rule for Adafactor {
    fn buffers(&self, shape: &[usize]) -> Vec<(&'static str, Vec<usize>)> {
        let n = shape.len();
        if n < 2 {
            return vec![("exp_avg_sq", shape.to_vec())];
        }
        let cols = [&shape[..n - 2], &shape[n - 1..]].concat();
        vec![
            ("exp_avg_sq_row", shape[..n - 1].to_vec()),
            ("exp_avg_sq_col", cols),
        ]
    }
    fn update(&self, p: &Tensor, g: &Tensor, t: i32, bufs: &[Tensor]) -> (Tensor, Vec<Tensor>) {
        let tf = t as f32;
        let rho = match self.relative_step {
            true => self.lr.min(1.0 / tf.sqrt()),
            false => self.lr,
        };
        let beta2t = 1.0 - tf.powf(self.decay_rate);
        let numbers = Factored {
            keep: beta2t,
            eps: self.eps1,
            rate: rho,
            decay: self.weight_decay,
            threshold: self.clip_threshold,
            scale: self.scale_parameter.then_some(self.eps2),
        };
        if let Some(done) = factored(p, g, bufs, numbers) {
            return done;
        }
        let alpha = match self.scale_parameter {
            true => &rms(p).maximum(&scalar(self.eps2, p)) * rho,
            false => scalar(rho, p),
        };
        let mix = |old: Option<&Tensor>, new: Tensor| match old {
            Some(old) => &(old * beta2t) + &(new * (1.0 - beta2t)),
            None => new,
        };
        let u = g.square() + self.eps1;
        let shape = p.shape();
        let n = shape.len();
        let (update, bufs) = if n >= 2 {
            let specs = self.buffers(shape);
            let row = u.mean_axis(-1).reshape(&specs[0].1);
            let col = u.mean_axis(-2).reshape(&specs[1].1);
            let (row, col) = (mix(bufs.first(), row), mix(bufs.get(1), col));
            let r = (&row / &row.mean_axis(-1)).sqrt().recip();
            let c = col.sqrt().recip();
            let r = r.reshape(&[&shape[..n - 1], &[1]].concat());
            let c = c.reshape(&[&shape[..n - 2], &[1], &shape[n - 1..]].concat());
            (&(&r * &c) * g, vec![row, col])
        } else {
            let v = mix(bufs.first(), u);
            (&v.sqrt().recip() * g, vec![v])
        };
        let clip = (rms(&update) * (1.0 / self.clip_threshold)).maximum(&scalar(1.0, p));
        let update = &(&update / &clip) * &alpha;
        let p = match self.weight_decay {
            0.0 => p.clone(),
            wd => p - &(p * &(&alpha * wd)),
        };
        (&p - &update, bufs)
    }
}

/// LAMB (You et al. 2019) as in Burn and in timm's `Lamb` with `always_adapt`: Adam's step plus
/// `weight_decay * p`, scaled by `‖p‖ / ‖step‖` (1 when either norm is 0).
pub struct Lamb {
    /// The learning rate.
    pub lr: f32,
    /// Smoothing of the gradient.
    pub beta1: f32,
    /// Smoothing of its square.
    pub beta2: f32,
    /// Added to the root of the second moment.
    pub eps: f32,
    /// Added to the step as `weight_decay * p`, before scaling it.
    pub weight_decay: f32,
    /// Scale each update by the trust ratio; without it this is Adam with the decay added to the
    /// step.
    pub trust_ratio: bool,
    slots: Slots,
}

impl Lamb {
    /// Betas of 0.9 and 0.999, `eps = 1e-6` and no weight decay.
    pub fn new(params: Vec<(String, Param)>, lr: f32) -> Lamb {
        Lamb {
            lr,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-6,
            weight_decay: 0.0,
            trust_ratio: true,
            slots: Slots::new(params),
        }
    }
}

impl Rule for Lamb {
    fn names(&self) -> &'static [&'static str] {
        &["exp_avg", "exp_avg_sq"]
    }
    fn update(&self, p: &Tensor, g: &Tensor, t: i32, bufs: &[Tensor]) -> (Tensor, Vec<Tensor>) {
        let (b1, b2) = (self.beta1, self.beta2);
        let (m, v) = match bufs {
            [m, v] => (
                &(m * b1) + &(g * (1.0 - b1)),
                &(v * b2) + &(g.square() * (1.0 - b2)),
            ),
            _ => (g * (1.0 - b1), g.square() * (1.0 - b2)),
        };
        let (c1, c2) = (1.0 - b1.powi(t), (1.0 - b2.powi(t)).sqrt());
        let denom = v.sqrt() * (1.0 / c2) + self.eps;
        let mut update = &(&m * (1.0 / c1)) / &denom;
        if self.weight_decay != 0.0 {
            update = &update + &(p * self.weight_decay);
        }
        if self.trust_ratio {
            let (pn, un) = (p.square().sum().sqrt(), update.square().sum().sqrt());
            let zero = scalar(0.0, p);
            let valid = &pn.gt(&zero).to_dtype(DType::I32) * &un.gt(&zero).to_dtype(DType::I32);
            let ratio = Tensor::where_(&valid, &(&pn / &un), &scalar(1.0, p));
            update = &update * &ratio;
        }
        (p - &(&update * self.lr), vec![m, v])
    }
}

/// Rectified Adam, as `torch.optim.RAdam`.
pub struct RAdam {
    /// The learning rate.
    pub lr: f32,
    /// Smoothing of the gradient.
    pub beta1: f32,
    /// Smoothing of its square.
    pub beta2: f32,
    /// Added to the denominator, so that it is never 0.
    pub eps: f32,
    /// Added to the gradient as `weight_decay * p`.
    pub weight_decay: f32,
    slots: Slots,
}

impl RAdam {
    /// Betas of 0.9 and 0.999, `eps = 1e-8` and no weight decay.
    pub fn new(params: Vec<(String, Param)>, lr: f32) -> RAdam {
        RAdam {
            lr,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            weight_decay: 0.0,
            slots: Slots::new(params),
        }
    }
}

impl Rule for RAdam {
    fn names(&self) -> &'static [&'static str] {
        &["exp_avg", "exp_avg_sq"]
    }
    fn update(&self, p: &Tensor, g: &Tensor, t: i32, bufs: &[Tensor]) -> (Tensor, Vec<Tensor>) {
        let g = l2(g, p, self.weight_decay);
        let (m, v) = match bufs {
            [m, v] => (
                &(m * self.beta1) + &(g.clone() * (1.0 - self.beta1)),
                &(v * self.beta2) + &(g.square() * (1.0 - self.beta2)),
            ),
            _ => (
                g.clone() * (1.0 - self.beta1),
                g.square() * (1.0 - self.beta2),
            ),
        };
        let c1 = 1.0 - self.beta1.powi(t);
        // From the decimals that were written: in `f32`, 1 - 0.999 is off by 1.3e-5 of itself, and here nothing cancels it.
        let beta2: f64 = self.beta2.to_string().parse().expect("a number");
        let left = libm::pow(beta2, f64::from(t));
        let rho_inf = 2.0 / (1.0 - beta2) - 1.0;
        let rho = rho_inf - 2.0 * f64::from(t) * left / (1.0 - left);
        let mhat = &m * (1.0 / c1);
        let update = if rho > 5.0 {
            let c2 = (1.0 - self.beta2.powi(t)).sqrt();
            let rect = (rho - 4.0) * (rho - 2.0) * rho_inf / ((rho_inf - 4.0) * (rho_inf - 2.0) * rho);
            let rect = libm::sqrt(rect) as f32;
            &(&mhat / &(v.sqrt() * (1.0 / c2) + self.eps)) * rect
        } else {
            mhat
        };
        (p - &(&update * self.lr), vec![m, v])
    }
}

/// NAdam, as `torch.optim.NAdam`.
pub struct NAdam {
    /// The learning rate.
    pub lr: f32,
    /// Smoothing of the gradient.
    pub beta1: f32,
    /// Smoothing of its square.
    pub beta2: f32,
    /// Added to the denominator, so that it is never 0.
    pub eps: f32,
    /// Added to the gradient as `weight_decay * p`.
    pub weight_decay: f32,
    /// How fast the momentum approaches `beta1`.
    pub momentum_decay: f32,
    slots: Slots,
}

impl NAdam {
    /// Betas of 0.9 and 0.999, `eps = 1e-8`, a momentum decay of 4e-3 and no weight decay.
    pub fn new(params: Vec<(String, Param)>, lr: f32) -> NAdam {
        NAdam {
            lr,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            weight_decay: 0.0,
            momentum_decay: 4e-3,
            slots: Slots::new(params),
        }
    }
}

impl Rule for NAdam {
    fn buffers(&self, shape: &[usize]) -> Vec<(&'static str, Vec<usize>)> {
        vec![
            ("exp_avg", shape.to_vec()),
            ("exp_avg_sq", shape.to_vec()),
            ("mu_product", vec![]),
        ]
    }
    fn update(&self, p: &Tensor, g: &Tensor, t: i32, bufs: &[Tensor]) -> (Tensor, Vec<Tensor>) {
        let g = l2(g, p, self.weight_decay);
        let (m, v) = match bufs {
            [m, v, _] => (
                &(m * self.beta1) + &(g.clone() * (1.0 - self.beta1)),
                &(v * self.beta2) + &(g.square() * (1.0 - self.beta2)),
            ),
            _ => (
                g.clone() * (1.0 - self.beta1),
                g.square() * (1.0 - self.beta2),
            ),
        };
        let mu = self.beta1 * (1.0 - 0.5 * 0.96f32.powf(t as f32 * self.momentum_decay));
        let mu_next = self.beta1 * (1.0 - 0.5 * 0.96f32.powf((t + 1) as f32 * self.momentum_decay));
        let old_mu = match bufs {
            [_, _, mu] => mu.clone(),
            _ => scalar(1.0, p),
        };
        let mu_product = &old_mu * mu;
        let c1 = scalar(1.0, p) - (&mu_product * mu_next);
        let c2 = scalar(1.0, p) - mu_product.clone();
        let numerator = &(&(&m * mu_next) / &c1) + &(&(&g * (1.0 - mu)) / &c2);
        let c2v = (1.0 - self.beta2.powi(t)).sqrt();
        let update = &numerator / &(v.sqrt() * (1.0 / c2v) + self.eps);
        (p - &(&update * self.lr), vec![m, v, mu_product])
    }
}

/// Adam with an infinity-norm second moment, as `torch.optim.Adamax`.
pub struct Adamax {
    /// The learning rate.
    pub lr: f32,
    /// Smoothing of the gradient.
    pub beta1: f32,
    /// Decay of the largest gradient seen.
    pub beta2: f32,
    /// Added to the denominator, so that it is never 0.
    pub eps: f32,
    /// Added to the gradient as `weight_decay * p`.
    pub weight_decay: f32,
    slots: Slots,
}

impl Adamax {
    /// Betas of 0.9 and 0.999, `eps = 1e-8` and no weight decay.
    pub fn new(params: Vec<(String, Param)>, lr: f32) -> Adamax {
        Adamax {
            lr,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            weight_decay: 0.0,
            slots: Slots::new(params),
        }
    }
}

impl Rule for Adamax {
    fn names(&self) -> &'static [&'static str] {
        &["exp_avg", "exp_inf"]
    }
    fn update(&self, p: &Tensor, g: &Tensor, t: i32, bufs: &[Tensor]) -> (Tensor, Vec<Tensor>) {
        let g = l2(g, p, self.weight_decay);
        let (m, u) = match bufs {
            [m, u] => (
                &(m * self.beta1) + &(g.clone() * (1.0 - self.beta1)),
                (u * self.beta2).maximum(&(g.abs() + self.eps)),
            ),
            _ => (g.clone() * (1.0 - self.beta1), g.abs() + self.eps),
        };
        let c1 = 1.0 - self.beta1.powi(t);
        (p - &(&(&(&m * (1.0 / c1)) / &u) * self.lr), vec![m, u])
    }
}

/// 8-bit AdamW using dynamic quantization of its moments in blocks of 256.
///
/// Every parameter uses quantized state, including tensors smaller than the default
/// `bitsandbytes` threshold. The checkpoint stores codes and per-block scales.
pub struct Adam8 {
    /// The learning rate.
    pub lr: f32,
    /// Smoothing of the gradient.
    pub beta1: f32,
    /// Smoothing of its square.
    pub beta2: f32,
    /// Added to the denominator, so that it is never 0.
    pub eps: f32,
    /// Shrinks the weight by `lr * weight_decay` before each step, as AdamW does.
    pub weight_decay: f32,
    slots: Slots,
}

impl Adam8 {
    /// Betas of 0.9 and 0.999 and `eps = 1e-8`.
    pub fn new(params: Vec<(String, Param)>, lr: f32, weight_decay: f32) -> Adam8 {
        let mut slots = Slots::new(params);
        slots.quantized = true;
        Adam8 {
            lr,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            weight_decay,
            slots,
        }
    }

    fn codebook(signed: bool) -> Vec<f32> {
        let mut values = Vec::with_capacity(256);
        for i in 0..7 {
            let count = 1usize << (i + usize::from(!signed));
            let exponent = 10f32.powi(i as i32 - 6);
            for j in 0..count {
                let left = 0.1f32 + (0.9f32 / count as f32) * j as f32;
                let right = if j + 1 == count {
                    1.0
                } else {
                    0.1f32 + (0.9f32 / count as f32) * (j + 1) as f32
                };
                let value = exponent * ((left + right) * 0.5);
                values.push(value);
                if signed {
                    values.push(-value);
                }
            }
        }
        values.extend([0.0, 1.0]);
        values.sort_by(f32::total_cmp);
        values
    }

    fn quantize(moment: &Tensor, signed: bool) -> (Tensor, Tensor) {
        let len = moment.len();
        let blocks = len.div_ceil(256);
        if len == 0 {
            return (
                moment.to_dtype(DType::U8),
                Tensor::zeros(&[0], moment.device()).to_dtype(moment.dtype()),
            );
        }
        let rows = moment
            .reshape(&[len])
            .pad(&[(0, blocks * 256 - len)])
            .reshape(&[blocks, 256]);
        let absmax = rows.abs().max_axis(-1).reshape(&[blocks]);
        let scale = absmax.maximum(1e-30).reshape(&[blocks, 1]);
        let normalized = &rows / &scale;
        let book = Adam8::codebook(signed);
        let thresholds: Vec<f32> = book.windows(2).map(|p| (p[0] + p[1]) * 0.5).collect();
        let thresholds = Tensor::from_vec(thresholds, &[255], moment.device());
        let codes = thresholds
            .searchsorted(&normalized, false)
            .reshape(&[blocks * 256])
            .narrow(0, 0, len)
            .reshape(moment.shape())
            .to_dtype(DType::U8);
        (codes, absmax)
    }

    fn dequantize(codes: &Tensor, absmax: &Tensor, signed: bool) -> Tensor {
        let len = codes.len();
        if len == 0 {
            return codes.to_dtype(DType::F32);
        }
        let blocks = len.div_ceil(256);
        let book = Tensor::from_vec(Adam8::codebook(signed), &[256], codes.device());
        let indices = codes.reshape(&[len]).to_dtype(DType::I32);
        let values = book
            .take_along_axis(0, &indices)
            .pad(&[(0, blocks * 256 - len)])
            .reshape(&[blocks, 256]);
        (&values * &absmax.reshape(&[blocks, 1]))
            .reshape(&[blocks * 256])
            .narrow(0, 0, len)
            .reshape(codes.shape())
    }
}

impl Rule for Adam8 {
    fn buffer_dtype(&self, name: &str, lane: DType) -> Option<DType> {
        Some(if name.ends_with("_codes") {
            DType::U8
        } else {
            lane
        })
    }

    fn buffers(&self, shape: &[usize]) -> Vec<(&'static str, Vec<usize>)> {
        let blocks = shape.iter().product::<usize>().div_ceil(256);
        vec![
            ("exp_avg_codes", shape.to_vec()),
            ("exp_avg_absmax", vec![blocks]),
            ("exp_avg_sq_codes", shape.to_vec()),
            ("exp_avg_sq_absmax", vec![blocks]),
        ]
    }

    fn update(&self, p: &Tensor, g: &Tensor, t: i32, bufs: &[Tensor]) -> (Tensor, Vec<Tensor>) {
        let (m, v) = match bufs {
            [m_codes, m_absmax, v_codes, v_absmax] => {
                let m_old = Adam8::dequantize(m_codes, m_absmax, true);
                let v_old = Adam8::dequantize(v_codes, v_absmax, false);
                (
                    &(m_old * self.beta1) + &(g * (1.0 - self.beta1)),
                    &(v_old * self.beta2) + &(g.square() * (1.0 - self.beta2)),
                )
            }
            _ => (g * (1.0 - self.beta1), g.square() * (1.0 - self.beta2)),
        };
        let c1 = 1.0 - self.beta1.powi(t);
        let c2 = (1.0 - self.beta2.powi(t)).sqrt();
        let u = &(&m / c1) / &(v.sqrt() * (1.0 / c2) + self.eps);
        let decayed = p * (1.0 - self.lr * self.weight_decay);
        let (m_codes, m_absmax) = Adam8::quantize(&m, true);
        let (v_codes, v_absmax) = Adam8::quantize(&v, false);
        (
            decayed - (&u * self.lr),
            vec![m_codes, m_absmax, v_codes, v_absmax],
        )
    }
}

/// Adadelta, as `torch.optim.Adadelta`.
pub struct Adadelta {
    /// Multiplies the step.
    pub lr: f32,
    /// Smoothing of the squares of the gradient and of the step.
    pub rho: f32,
    /// Added to both averages before their roots.
    pub eps: f32,
    /// Added to the gradient as `weight_decay * p`.
    pub weight_decay: f32,
    slots: Slots,
}

impl Adadelta {
    /// `rho = 0.9`, `eps = 1e-6` and no weight decay. PyTorch's default `lr` is 1.
    pub fn new(params: Vec<(String, Param)>, lr: f32) -> Adadelta {
        Adadelta {
            lr,
            rho: 0.9,
            eps: 1e-6,
            weight_decay: 0.0,
            slots: Slots::new(params),
        }
    }
}

impl Rule for Adadelta {
    fn names(&self) -> &'static [&'static str] {
        &["square_avg", "acc_delta"]
    }
    fn update(&self, p: &Tensor, g: &Tensor, _: i32, bufs: &[Tensor]) -> (Tensor, Vec<Tensor>) {
        let g = l2(g, p, self.weight_decay);
        let square = match bufs {
            [s, _] => &(s * self.rho) + &(g.square() * (1.0 - self.rho)),
            _ => g.square() * (1.0 - self.rho),
        };
        let acc = match bufs {
            [_, a] => a.clone(),
            _ => Tensor::zeros(g.shape(), g.device()),
        };
        let update = &((acc.clone() + self.eps).sqrt() / (square.clone() + self.eps).sqrt()) * &g;
        let acc = (acc * self.rho) + (update.square() * (1.0 - self.rho));
        (p - &(&update * self.lr), vec![square, acc])
    }
}

/// Averaged stochastic gradient descent, as `torch.optim.ASGD`.
pub struct ASGD {
    /// The learning rate.
    pub lr: f32,
    /// Decay of the weight and of the learning rate.
    pub lambd: f32,
    /// Power of the decay of the learning rate.
    pub alpha: f32,
    /// Steps before the average starts; until then it is the last weight.
    pub t0: f32,
    /// Added to the gradient as `weight_decay * p`.
    pub weight_decay: f32,
    slots: Slots,
}

impl ASGD {
    /// `lambd = 1e-4`, `alpha = 0.75`, `t0 = 1e6` and no weight decay.
    pub fn new(params: Vec<(String, Param)>, lr: f32) -> ASGD {
        ASGD {
            lr,
            lambd: 1e-4,
            alpha: 0.75,
            t0: 1e6,
            weight_decay: 0.0,
            slots: Slots::new(params),
        }
    }
}

impl Rule for ASGD {
    fn names(&self) -> &'static [&'static str] {
        &["ax"]
    }
    fn update(&self, p: &Tensor, g: &Tensor, t: i32, bufs: &[Tensor]) -> (Tensor, Vec<Tensor>) {
        let g = l2(g, p, self.weight_decay);
        let previous = (t - 1) as f32;
        let mu = 1.0 / (previous - self.t0).max(1.0);
        let eta = self.lr / (1.0 + self.lambd * self.lr * previous).powf(self.alpha);
        let updated = &(p * (1.0 - self.lambd * eta)) - &(&g * eta);
        let ax = match bufs {
            [ax] => ax + &(&(&updated - ax) * mu),
            _ => updated.clone(),
        };
        (updated, vec![ax])
    }
}

/// Resilient backpropagation, as `torch.optim.Rprop`.
pub struct Rprop {
    /// The first step size of every element.
    pub lr: f32,
    /// Factors of the step size when the gradient changes sign and when it keeps it.
    pub etas: (f32, f32),
    /// The smallest and the largest step size.
    pub step_sizes: (f32, f32),
    slots: Slots,
}

impl Rprop {
    /// Factors of 0.5 and 1.2, and step sizes from 1e-6 to 50.
    pub fn new(params: Vec<(String, Param)>, lr: f32) -> Rprop {
        Rprop {
            lr,
            etas: (0.5, 1.2),
            step_sizes: (1e-6, 50.0),
            slots: Slots::new(params),
        }
    }
}

impl Rule for Rprop {
    fn names(&self) -> &'static [&'static str] {
        &["prev", "step_sizes"]
    }
    fn update(&self, p: &Tensor, g: &Tensor, _: i32, bufs: &[Tensor]) -> (Tensor, Vec<Tensor>) {
        let (prev, step) = match bufs {
            [prev, step] => (prev.clone(), step.clone()),
            _ => (
                Tensor::zeros(g.shape(), g.device()),
                Tensor::full(self.lr, g.shape(), g.device()),
            ),
        };
        let same = &(&prev * g).gt(&scalar(0.0, g));
        let diff = &(&prev * g).lt(&scalar(0.0, g));
        let step_same = (&step * self.etas.1).minimum(&scalar(self.step_sizes.1, p));
        let step_diff = (&step * self.etas.0).maximum(&scalar(self.step_sizes.0, p));
        let step = Tensor::where_(same, &step_same, &Tensor::where_(diff, &step_diff, &step));
        let grad = Tensor::where_(diff, &Tensor::zeros(g.shape(), g.device()), g);
        let change = &grad.sign() * &step;
        (p - &change, vec![grad, step])
    }
}

/// LARS (You et al. 2017): SGD momentum with per-tensor layer-wise adaptive rates. The norm of the gradient counts the
/// weight decay, as in SimCLR and MAE; the paper adds up both norms, and timm leaves the decay out.
pub struct Lars {
    /// The learning rate.
    pub lr: f32,
    /// Momentum; 0 keeps no buffer.
    pub momentum: f32,
    /// Added to the gradient as `weight_decay * p`.
    pub weight_decay: f32,
    /// What is taken off the gradient that enters the momentum, from the second step on.
    pub dampening: f32,
    /// Nesterov momentum.
    pub nesterov: bool,
    /// Multiplies the ratio of the norms of the weight and the gradient.
    pub trust_coefficient: f32,
    /// Added to the norm of the gradient.
    pub eps: f32,
    slots: Slots,
}

impl Lars {
    /// Momentum of 0.9, a trust coefficient of 1e-3, `eps = 1e-8` and no weight decay.
    pub fn new(params: Vec<(String, Param)>, lr: f32) -> Lars {
        Lars {
            lr,
            momentum: 0.9,
            weight_decay: 0.0,
            dampening: 0.0,
            nesterov: false,
            trust_coefficient: 1e-3,
            eps: 1e-8,
            slots: Slots::new(params),
        }
    }
}

impl Rule for Lars {
    fn names(&self) -> &'static [&'static str] {
        match self.momentum {
            0.0 => &[],
            _ => &["momentum_buffer"],
        }
    }
    fn update(&self, p: &Tensor, g: &Tensor, _: i32, bufs: &[Tensor]) -> (Tensor, Vec<Tensor>) {
        let decayed = g + &(p * self.weight_decay);
        let pn = p.square().sum().sqrt();
        let gn = decayed.square().sum().sqrt();
        let valid = &pn.gt(0.0).to_dtype(DType::I32) * &gn.gt(0.0).to_dtype(DType::I32);
        let ratio = Tensor::where_(
            &valid,
            &(&(&pn / &(gn + self.eps)) * self.trust_coefficient),
            &scalar(1.0, p),
        );
        let g = &decayed * &ratio;
        let v = match bufs {
            [v] if self.dampening == 0.0 => &(v * self.momentum) + &g,
            [v] => &(v * self.momentum) + &(&g * (1.0 - self.dampening)),
            _ => g.clone(),
        };
        let d = match self.nesterov {
            true => &g + &(&v * self.momentum),
            false => v.clone(),
        };
        let bufs = match self.momentum {
            0.0 => Vec::new(),
            _ => vec![v],
        };
        (p - &(&d * self.lr), bufs)
    }
}

/// Adan (Xie et al. 2022), as timm's `Adan`: Nesterov momentum estimated from the difference of
/// consecutive gradients.
pub struct Adan {
    /// The learning rate.
    pub lr: f32,
    /// Smoothing of the gradient.
    pub beta1: f32,
    /// Smoothing of the difference of gradients.
    pub beta2: f32,
    /// Smoothing of the square.
    pub beta3: f32,
    /// Added to the root of the second moment.
    pub eps: f32,
    /// Decoupled: see `no_prox`.
    pub weight_decay: f32,
    /// Decay as `p * (1 - lr * weight_decay)` before the step; otherwise the step is divided by
    /// `1 + lr * weight_decay` after it (the proximal form of the paper).
    pub no_prox: bool,
    slots: Slots,
}

impl Adan {
    /// Betas of 0.98, 0.92 and 0.99, `eps = 1e-8` and no weight decay.
    pub fn new(params: Vec<(String, Param)>, lr: f32) -> Adan {
        Adan {
            lr,
            beta1: 0.98,
            beta2: 0.92,
            beta3: 0.99,
            eps: 1e-8,
            weight_decay: 0.0,
            no_prox: false,
            slots: Slots::new(params),
        }
    }
}

impl Rule for Adan {
    fn names(&self) -> &'static [&'static str] {
        &["exp_avg", "exp_avg_sq", "exp_avg_diff", "neg_pre_grad"]
    }
    fn update(&self, p: &Tensor, g: &Tensor, t: i32, bufs: &[Tensor]) -> (Tensor, Vec<Tensor>) {
        let (b1, b2, b3) = (self.beta1, self.beta2, self.beta3);
        // The first step has no previous gradient: the difference is 0.
        let (m, d, v) = match bufs {
            [m, v, d, neg] => {
                let diff = neg + g;
                let mixed = &(&diff * b2) + g;
                (
                    &(m * b1) + &(g * (1.0 - b1)),
                    &(d * b2) + &(&diff * (1.0 - b2)),
                    &(v * b3) + &(mixed.square() * (1.0 - b3)),
                )
            }
            _ => (
                g * (1.0 - b1),
                Tensor::zeros(g.shape(), g.device()),
                g.square() * (1.0 - b3),
            ),
        };
        let (c1, c2) = (1.0 - b1.powi(t), 1.0 - b2.powi(t));
        let c3 = (1.0 - b3.powi(t)).sqrt();
        let denom = v.sqrt() * (1.0 / c3) + self.eps;
        let step = &(&(&m / &denom) * (self.lr / c1)) + &(&(&d / &denom) * (self.lr * b2 / c2));
        let decay = self.lr * self.weight_decay;
        let p = match (self.no_prox, decay) {
            (_, 0.0) => p - &step,
            (true, _) => &(p * (1.0 - decay)) - &step,
            (false, _) => (p - &step) * (1.0 / (1.0 + decay)),
        };
        (p, vec![m, v, d, g.neg()])
    }
}

/// Lion (Chen et al. 2023), as timm's `Lion`: the sign of a momentum, with decoupled weight decay.
/// It usually wants a rate 3 to 10 times smaller than AdamW and a larger decay.
pub struct Lion {
    /// The learning rate: how far every value moves in a step.
    pub lr: f32,
    /// How much of the momentum goes into the sign.
    pub beta1: f32,
    /// Smoothing of the momentum.
    pub beta2: f32,
    /// Each step first multiplies the parameter by `1 - lr * weight_decay`.
    pub weight_decay: f32,
    slots: Slots,
}

impl Lion {
    /// Betas of 0.9 and 0.99, and no weight decay.
    pub fn new(params: Vec<(String, Param)>, lr: f32) -> Lion {
        Lion {
            lr,
            beta1: 0.9,
            beta2: 0.99,
            weight_decay: 0.0,
            slots: Slots::new(params),
        }
    }
}

impl Rule for Lion {
    fn names(&self) -> &'static [&'static str] {
        &["exp_avg"]
    }
    fn update(&self, p: &Tensor, g: &Tensor, _: i32, bufs: &[Tensor]) -> (Tensor, Vec<Tensor>) {
        let (b1, b2) = (self.beta1, self.beta2);
        let (c, m) = match bufs {
            [m] => (&(m * b1) + &(g * (1.0 - b1)), &(m * b2) + &(g * (1.0 - b2))),
            _ => (g * (1.0 - b1), g * (1.0 - b2)),
        };
        let u = c.sign().to_dtype(DType::F32);
        let p = p * (1.0 - self.lr * self.weight_decay);
        (&p - &(&u * self.lr), vec![m])
    }
}

/// How [`Muon`] scales the rate of a `[rows, cols]` matrix.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MuonLr {
    /// `√max(1, rows / cols)`, Keller Jordan's.
    Original,
    /// `0.2 √max(rows, cols)`, Moonshot's: the update has the size of AdamW's, so AdamW's rate
    /// and decay can be reused.
    MatchRmsAdamW,
}

/// Muon, as `torch.optim.Muon`: SGD momentum whose update is replaced by the nearest orthogonal
/// matrix, found with a Newton-Schulz iteration. Only for matrices: give the biases, norms and
/// embeddings another optimizer through [`super::Groups`].
///
/// PyTorch always runs the iteration in `bfloat16`. forja runs its products in [`Muon::products`].
pub struct Muon {
    /// The learning rate, before `adjust_lr`.
    pub lr: f32,
    /// Decoupled, with the rate before [`MuonLr`] scales it.
    pub weight_decay: f32,
    /// Smoothing of the gradient.
    pub momentum: f32,
    /// Looks ahead along the momentum.
    pub nesterov: bool,
    /// `(a, b, c)` of the iteration `X <- a X + (b A + c A²) X` with `A = X Xᵀ`.
    pub ns_coefficients: (f32, f32, f32),
    /// Iterations.
    pub ns_steps: usize,
    /// The least that the norm of a matrix counts as.
    pub eps: f32,
    /// How the rate depends on the shape.
    pub adjust_lr: MuonLr,
    /// The type of the products of the iteration, as in [`crate::autocast`]: `F32`, or `BF16` as in
    /// PyTorch, several times as fast on a GPU. The sums stay in `F32`.
    pub products: DType,
    slots: Slots,
}

impl Muon {
    /// Panics if a parameter is not a matrix.
    pub fn new(params: Vec<(String, Param)>, lr: f32) -> Muon {
        for (name, p) in &params {
            let shape = p.get().shape().to_vec();
            assert!(
                shape.len() == 2,
                "Muon takes matrices; {name} has shape {shape:?}"
            );
        }
        Muon {
            lr,
            weight_decay: 0.1,
            momentum: 0.95,
            nesterov: true,
            ns_coefficients: (3.4445, -4.775, 2.0315),
            ns_steps: 5,
            eps: 1e-7,
            adjust_lr: MuonLr::Original,
            products: DType::F32,
            slots: Slots::new(params),
        }
    }

    /// Approximately `U Vᵀ` for `G = U S Vᵀ`.
    /// Of each matrix of `[count, rows, cols]`.
    fn orthogonalize(&self, g: &Tensor) -> Tensor {
        let &[count, rows, cols] = g.shape() else { unreachable!("three axes") };
        let tall = rows > cols;
        let mut x = if tall { g.transpose(1, 2) } else { g.clone() };
        let norm = x.square().reshape(&[count, rows * cols]).sum_axis(1).sqrt();
        x = &x / &norm.maximum(&scalar(self.eps, g)).reshape(&[count, 1, 1]);
        let (a, b, c) = self.ns_coefficients;
        // With `G = x x^T`, `(b G + c G^2) x` is `b G x + c G (G x)`: also three products, and one pass to add up
        // instead of three. With many more columns than rows `G^2` is the smaller product.
        let square = rows.max(cols) <= 2 * rows.min(cols);
        for _ in 0..self.ns_steps {
            let gram = x.matmul_transposed(&x, false, true);
            x = if square {
                let once = gram.matmul(&x);
                mix([&x, &once, &gram.matmul(&once)], [a, b, c])
            } else {
                let poly = mix([&gram, &gram.matmul(&gram), &gram], [b, c, 0.0]);
                let more = poly.matmul(&x);
                mix([&x, &more, &x], [a, 1.0, 0.0])
            };
        }
        if tall { x.transpose(1, 2) } else { x }
    }
}

impl Rule for Muon {
    fn names(&self) -> &'static [&'static str] {
        &["momentum_buffer"]
    }
    fn update(&self, p: &Tensor, g: &Tensor, t: i32, bufs: &[Tensor]) -> (Tensor, Vec<Tensor>) {
        let given = Given { p: p.clone(), g: g.clone(), t, bufs: bufs.to_vec() };
        self.update_all(&[given]).pop().unwrap()
    }
    /// One product of small matrices does not fill a GPU.
    fn together(&self, shape: &[usize]) -> usize {
        /// Elements in a batch, which is copied.
        const MOST: usize = 1 << 24;
        (MOST / shape.iter().product::<usize>().max(1)).max(1)
    }
    fn update_all(&self, all: &[Given]) -> Vec<(Tensor, Vec<Tensor>)> {
        let m = self.momentum;
        let shape = all[0].p.shape();
        let (rows, cols) = (shape[0], shape[1]);
        let (updates, bufs): (Vec<Tensor>, Vec<Tensor>) = all
            .iter()
            .map(|Given { g, bufs, .. }| {
                let buf = match &bufs[..] {
                    [b] => mix([b, g, g], [m, 1.0 - m, 0.0]),
                    _ => g * (1.0 - m),
                };
                let update = match self.nesterov {
                    true => mix([g, &buf, g], [1.0 - m, m, 0.0]),
                    false => buf.clone(),
                };
                (update.reshape(&[1, rows, cols]), buf)
            })
            .unzip();
        let x = Tensor::cat(&updates.iter().collect::<Vec<_>>(), 0);
        let x = match self.products {
            // Or what the caller asked for.
            DType::F32 => self.orthogonalize(&x),
            ty => autocast(ty, || self.orthogonalize(&x)),
        };
        let (r, c) = (rows as f32, cols as f32);
        let ratio = match self.adjust_lr {
            MuonLr::Original => (r / c).max(1.0).sqrt(),
            MuonLr::MatchRmsAdamW => 0.2 * r.max(c).sqrt(),
        };
        let keep = 1.0 - self.lr * self.weight_decay;
        let each = all.iter().zip(bufs).enumerate();
        each.map(|(i, (Given { p, .. }, buf))| {
            let x = x.narrow(0, i, 1).reshape(&[rows, cols]);
            (mix([p, &x, p], [keep, -self.lr * ratio, 0.0]), vec![buf])
        })
        .collect()
    }
}
