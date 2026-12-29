//! Quantizing with calibration data: GPTQ and AWQ.
//!
//! Both store a weight as unsigned integers with a scale and a zero per group of inputs, a
//! [`BlockWeight`], and both need the inputs that each linear layer gets on typical data. They
//! differ in what they do with them:
//!
//! - **GPTQ** ([`Gptq`]) rounds one input after another and corrects the inputs left for the error
//!   made so far. It works on one layer at a time: collect a [`Gram`], call [`Gptq::quantize`].
//! - **AWQ** ([`awq_scales`], [`awq_clip`]) moves a factor per input from what comes before a layer
//!   into its weight, so that the inputs that matter lose less, and then rounds to nearest
//!   ([`Groups::round`]). Only the program knows what comes before, so it moves the factors.
//!
//! [`QuantLinear::save`](crate::nn::QuantLinear::save) names the tensors as Hugging Face does, and
//! [`Gptq::config`] and [`Groups::awq_config`] make the `quantization_config` of `config.json`.

use crate::{BlockWeight, DType, Device, Error, Result, Tensor, no_grad};
use half::f16;
use crate::rayon::prelude::*;
use serde_json::{Value as Json, json};

fn bad(why: String) -> Error {
    Error::Format(why)
}

/// `[outputs, inputs]` of a weight.
fn matrix(w: &Tensor) -> Result<[usize; 2]> {
    match *w.shape() {
        [n, k] if n * k > 0 => Ok([n, k]),
        ref shape => Err(bad(format!("a weight must be a matrix, not {shape:?}"))),
    }
}

/// Unsigned integers of `bits` bits with a scale and a zero for every `size` inputs of a row.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Groups {
    /// 2, 4 or 8.
    pub bits: usize,
    /// A multiple of 16, or 0 for a whole row.
    pub size: usize,
    /// The zero is in the middle and the scale reaches the largest magnitude. If not, both follow
    /// the smallest and the largest value.
    pub symmetric: bool,
}

impl Groups {
    fn check(&self) -> Result<()> {
        if !matches!(self.bits, 2 | 4 | 8) {
            return Err(bad(format!("codes of {} bits: only 2, 4 and 8", self.bits)));
        }
        if !self.size.is_multiple_of(16) {
            return Err(bad(format!(
                "groups of {}: only multiples of 16, and 0 for whole rows",
                self.size
            )));
        }
        Ok(())
    }

    fn top(&self) -> f32 {
        ((1u32 << self.bits) - 1) as f32
    }

    /// Size of the groups of a row of `k`.
    fn of(&self, k: usize) -> usize {
        if self.size == 0 { k } else { self.size.min(k) }
    }

    /// The scale and the zero for values between `min` and `max`. Files keep scales in half
    /// precision, so it is rounded before any code is chosen with it.
    fn fit(&self, min: f32, max: f32) -> (f32, f32) {
        let (min, max) = (min.min(0.0), max.max(0.0));
        let top = self.top();
        let span = if self.symmetric {
            2.0 * max.max(-min)
        } else {
            max - min
        };
        // The least and the largest half precision numbers: a scale is never 0 nor infinite.
        let scale = f16::from_f32((span / top).clamp(5.960_464_5e-8, 65504.0)).to_f32();
        let zero = if self.symmetric {
            (top + 1.0) / 2.0
        } else {
            (-min / scale).round_ties_even().clamp(0.0, top)
        };
        (scale, zero)
    }

    fn code(&self, v: f32, (scale, zero): (f32, f32)) -> f32 {
        ((v / scale).round_ties_even() + zero).clamp(0.0, self.top())
    }

    /// Rounds every value to the nearest one its group can hold, without calibration data.
    pub fn round(&self, w: &Tensor) -> Result<BlockWeight> {
        self.check()?;
        let [n, k] = matrix(w)?;
        let (x, size) = (w.to_vec(), self.of(k));
        let mut codes = vec![0u8; n * k];
        let pairs = codes
            .par_chunks_mut(k)
            .zip(x.par_chunks(k))
            .flat_map_iter(|(codes, x)| {
                let groups = codes.chunks_mut(size).zip(x.chunks(size));
                groups.map(|(codes, x)| {
                    let (min, max) = range(x);
                    let pair = self.fit(min, max);
                    for (code, &v) in codes.iter_mut().zip(x) {
                        *code = self.code(v, pair) as u8;
                    }
                    pair
                })
            });
        let pairs = pairs.collect::<Vec<_>>().into_iter().unzip();
        BlockWeight::grouped(self.bits, [n, k], size, &codes, pairs, None, w.device())
    }

    /// The values that [`Groups::round`] keeps, computed on the device of `w`. The groups must
    /// fill the rows.
    pub fn rounded(&self, w: &Tensor) -> Result<Tensor> {
        self.check()?;
        let [n, k] = matrix(w)?;
        let size = self.of(k);
        if !k.is_multiple_of(size) {
            return Err(bad(format!("rows of {k} do not fill groups of {size}")));
        }
        Ok(no_grad(|| {
            let x = w.to_dtype(DType::F32).reshape(&[n * k / size, size]);
            self.nearest(&x).reshape(&[n, k])
        }))
    }

    /// Rows that are groups, rounded.
    fn nearest(&self, x: &Tensor) -> Tensor {
        let top = self.top();
        let (min, max) = (x.min_axis(1).minimum(0.0), x.max_axis(1).maximum(0.0));
        let span = if self.symmetric {
            &max.maximum(&min.neg()) * 2.0
        } else {
            &max - &min
        };
        let scale = (&span / top).clamp(5.960_464_5e-8, 65504.0);
        let scale = scale.to_dtype(DType::F16).to_dtype(DType::F32);
        let zero = if self.symmetric {
            Tensor::full((top + 1.0) / 2.0, &[1], x.device())
        } else {
            (&min.neg() / &scale).round().clamp(0.0, top)
        };
        let codes = (&(x / &scale).round() + &zero).clamp(0.0, top);
        &(&codes - &zero) * &scale
    }

    /// The `quantization_config` that Hugging Face expects for AWQ weights.
    pub fn awq_config(&self) -> Json {
        json!({
            "quant_method": "awq",
            "version": "gemm",
            "bits": self.bits,
            "group_size": if self.size == 0 { -1 } else { self.size as i64 },
            "zero_point": !self.symmetric,
            "modules_to_not_convert": null,
        })
    }
}

fn range(x: &[f32]) -> (f32, f32) {
    x.iter()
        .fold((0.0f32, 0.0f32), |(a, b), &v| (a.min(v), b.max(v)))
}

/// `X^T X` of the inputs `X` of a linear layer, one per row: what GPTQ calls the Hessian. It stays
/// on the device of the inputs.
#[derive(Clone, Debug, Default)]
pub struct Gram {
    sum: Option<Tensor>,
    rows: usize,
}

impl Gram {
    /// Without inputs, to fill with [`Gram::add`].
    pub fn new() -> Gram {
        Gram::default()
    }

    /// Adds inputs `[.., inputs]`.
    pub fn add(&mut self, x: &Tensor) {
        let k = *x.shape().last().expect("a scalar as input");
        if x.is_empty() {
            return;
        }
        let rows = x.len() / k;
        no_grad(|| {
            let x = x.detach().reshape(&[rows, k]).to_dtype(DType::F32);
            let product = x.transpose(0, 1).matmul(&x);
            self.sum = Some(match &self.sum {
                Some(sum) => sum + &product,
                None => product,
            });
        });
        self.rows += rows;
    }

    /// How many rows of inputs it has seen.
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// Mean of the squares of the differences between the outputs of the layer with weight `a` and
    /// with weight `b`, over the inputs added.
    pub fn loss(&self, a: &Tensor, b: &Tensor) -> f64 {
        let sum = self.sum.as_ref().expect("no inputs were added");
        no_grad(|| {
            let on = |w: &Tensor| w.to_dtype(DType::F32).to_device(sum.device());
            let e = &on(a) - &on(b);
            let total = (&e.matmul(sum) * &e).sum().item() as f64;
            total / (self.rows * e.shape()[0]) as f64
        })
    }
}

/// The order in which [`Gptq`] rounds the inputs. Rounding first those with more energy loses less,
/// because the ones left make up for their errors.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Order {
    /// As they are.
    Natural,
    /// Whole groups by their strongest input, and by energy inside of each. The result is stored as
    /// with `Natural`. What GPTQModel does unless told otherwise (`act_group_aware`).
    Groups,
    /// All by energy, and groups of consecutive ones. Loses the least on paper, but every product
    /// has to reorder its input (`desc_act`).
    Energy,
}

/// GPTQ (Frantar et al., 2022).
///
/// ```
/// use forja::calibrate::{Gptq, Gram, Groups};
/// use forja::{Device, Rng, Tensor};
/// let (mut rng, cpu) = (Rng::new(1), Device::cpu());
/// let weight = Tensor::randn(&[16, 64], &mut rng, &cpu);
/// // Inputs that depend on each other, as those of a real layer.
/// let mix = Tensor::randn(&[12, 64], &mut rng, &cpu);
/// let inputs = Tensor::randn(&[256, 12], &mut rng, &cpu).matmul(&mix);
/// let mut gram = Gram::new();
/// gram.add(&inputs);
/// let groups = Groups { bits: 4, size: 32, symmetric: true };
/// let fitted = Gptq::new(groups).quantize(&weight, &gram)?;
/// let nearest = groups.round(&weight)?;
/// let loss = |w: &forja::BlockWeight| gram.loss(&weight, &w.dequantize());
/// assert!(loss(&fitted) < 0.5 * loss(&nearest));
/// # Ok::<(), forja::Error>(())
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Gptq {
    /// Bits and size of the groups that share a scale.
    pub groups: Groups,
    /// The order in which columns are rounded.
    pub order: Order,
    /// Part of the mean of the diagonal of [`Gram`] added to all of it. More of it trusts the
    /// calibration data less.
    pub damp: f64,
}

/// Columns of a whole row that are rounded together.
const BLOCK: usize = 128;

impl Gptq {
    /// With the order and the damping that GPTQModel uses.
    pub fn new(groups: Groups) -> Gptq {
        Gptq {
            groups,
            order: Order::Groups,
            damp: 0.05,
        }
    }

    /// Quantizes the weight `[outputs, inputs]` of a layer that got the inputs in `gram`.
    ///
    /// The usual formulation inverts the damped matrix `H`. Here `H = R R^T` with `R` upper
    /// triangular. The error `e` of a row of the weight costs `|e R|^2`, and term `j` of `e R` has
    /// only the errors of columns up to `j`, so each column in turn makes its term as small as it
    /// can. The steps are the same with one factorization instead of three.
    pub fn quantize(&self, w: &Tensor, gram: &Gram) -> Result<BlockWeight> {
        self.groups.check()?;
        let [n, k] = matrix(w)?;
        let h = gram
            .sum
            .as_ref()
            .ok_or_else(|| bad("GPTQ without calibration data".into()))?;
        if h.shape() != [k, k] {
            return Err(bad(format!(
                "calibration inputs of {} for a weight [{n}, {k}]",
                h.shape()[0]
            )));
        }
        let h: Vec<f64> = h.to_vec().into_iter().map(f64::from).collect();
        let energy: Vec<f64> = (0..k).map(|i| h[i * k + i]).collect();
        let size = self.groups.of(k);
        let perm = self.permutation(&energy, size);
        let r = self.factor(&h, &energy, &perm)?;
        drop(h);

        // Columns in the order they are rounded.
        let original = w.to_vec();
        let w0: Vec<f32> = original
            .par_chunks(k)
            .flat_map_iter(|row| perm.iter().map(|&i| row[i]))
            .collect();
        let mut errors = vec![0.0f32; n * k];
        let mut codes = vec![0u8; n * k];
        let groups = k.div_ceil(size);
        let mut pairs = vec![(0.0f32, 0.0f32); n * groups];
        if size == k {
            pairs
                .par_iter_mut()
                .zip(w0.par_chunks(k))
                .for_each(|(p, row)| {
                    let (min, max) = range(row);
                    *p = self.groups.fit(min, max);
                });
        }
        let step = if size == k { BLOCK } else { size };
        let cpu = Device::cpu();
        for at in (0..k).step_by(step) {
            let m = step.min(k - at);
            // What the errors so far put in the terms of these columns.
            let pending = if at == 0 {
                vec![0.0; n * m]
            } else {
                let block = |x: &[f32], rows: usize, columns: std::ops::Range<usize>| {
                    let rows = x.chunks_exact(k).take(rows);
                    let values: Vec<f32> =
                        rows.flat_map(|r| &r[columns.clone()]).copied().collect();
                    let len = values.len() / columns.len();
                    Tensor::from_vec(values, &[len, columns.len()], &cpu)
                };
                no_grad(|| block(&errors, n, 0..at).matmul(&block(&r, at, at..at + m))).to_vec()
            };
            let triangle: Vec<&[f32]> = (at..at + m).map(|i| &r[i * k + at..][..m]).collect();
            let rows = errors
                .par_chunks_mut(k)
                .zip(codes.par_chunks_mut(k))
                .zip(pairs.par_chunks_mut(groups))
                .zip(w0.par_chunks(k).zip(pending.par_chunks(m)));
            rows.for_each(|(((errors, codes), pairs), (w0, pending))| {
                let (w0, errors) = (&w0[at..at + m], &mut errors[at..at + m]);
                let pair = &mut pairs[if size == k { 0 } else { at / size }];
                if size != k {
                    *pair = self.fit_ahead(w0, pending, &triangle);
                }
                let mut terms = pending.to_vec();
                for j in 0..m {
                    let code = self.groups.code(w0[j] + terms[j] / triangle[j][j], *pair);
                    codes[at + j] = code as u8;
                    let e = w0[j] - (code - pair.1) * pair.0;
                    errors[j] = e;
                    for (t, r) in terms[j + 1..].iter_mut().zip(&triangle[j][j + 1..]) {
                        *t += e * r;
                    }
                }
            });
        }
        self.store(w.device(), [n, k], perm, codes, pairs)
    }

    /// The scale of a group for its values once they make up for the errors `pending`, if they did
    /// not have to be rounded: `x` of `x R = pending` is what they move.
    fn fit_ahead(&self, w: &[f32], pending: &[f32], r: &[&[f32]]) -> (f32, f32) {
        let mut terms = pending.to_vec();
        let (mut min, mut max) = (0.0f32, 0.0f32);
        for j in 0..w.len() {
            let x = terms[j] / r[j][j];
            for (t, r) in terms[j + 1..].iter_mut().zip(&r[j][j + 1..]) {
                *t -= x * r;
            }
            (min, max) = (min.min(w[j] + x), max.max(w[j] + x));
        }
        self.groups.fit(min, max)
    }

    /// The columns in the order they are rounded.
    fn permutation(&self, energy: &[f64], size: usize) -> Vec<usize> {
        let mut perm: Vec<usize> = (0..energy.len()).collect();
        let descending = |&a: &usize, &b: &usize| energy[b].total_cmp(&energy[a]);
        match self.order {
            Order::Natural => {}
            Order::Energy => perm.sort_by(descending),
            Order::Groups => {
                let full = energy.len() / size * size;
                let mut groups: Vec<Vec<usize>> =
                    perm[..full].chunks(size).map(<[usize]>::to_vec).collect();
                groups.iter_mut().for_each(|g| g.sort_by(descending));
                groups.sort_by(|a, b| descending(&a[0], &b[0]));
                // A short group stays the last one.
                let tail = perm.split_off(full);
                perm = groups.concat();
                perm.extend(tail);
            }
        }
        perm
    }

    /// `R`, row by row and in `f32`, for the columns in the order `perm`.
    fn factor(&self, h: &[f64], energy: &[f64], perm: &[usize]) -> Result<Vec<f32>> {
        let k = perm.len();
        let mean = energy.iter().sum::<f64>() / k as f64;
        if !mean.is_finite() || self.damp.is_nan() || self.damp <= 0.0 {
            return Err(Error::Numeric(format!(
                "GPTQ with damping {} and inputs of mean square {mean}",
                self.damp
            )));
        }
        // Inputs that were always 0: any rounding is as good as the nearest.
        let mean = if mean > 0.0 { mean } else { 1.0 };
        let mut damp = self.damp;
        loop {
            // `L L^T` of the matrix from last to first is `R R^T` read backwards.
            let mut a = vec![0.0f64; k * k];
            a.par_chunks_mut(k).enumerate().for_each(|(i, row)| {
                let from = perm[k - 1 - i];
                for (j, v) in row.iter_mut().enumerate() {
                    *v = h[from * k + perm[k - 1 - j]];
                }
                row[i] += damp * mean;
            });
            let a = Tensor::from_f64(a, &[k, k], &Device::cpu());
            match a.cholesky(false) {
                Ok(l) => return Ok(l.to_vec_f64().into_iter().rev().map(|v| v as f32).collect()),
                Err(_) if damp < 1.0 => damp *= 2.0,
                Err(e) => return Err(e),
            }
        }
    }

    /// Puts the columns back in the order they are stored in.
    fn store(
        &self,
        device: &Device,
        [n, k]: [usize; 2],
        perm: Vec<usize>,
        codes: Vec<u8>,
        pairs: Vec<(f32, f32)>,
    ) -> Result<BlockWeight> {
        let (bits, size) = (self.groups.bits, self.groups.of(k));
        let groups = k.div_ceil(size);
        // Position in memory of each input. With groups of inputs from anywhere, those of a group
        // are in order, as they come from a file.
        let mut place: Vec<usize> = (0..k).collect();
        let mut order = None;
        if self.order == Order::Energy && size < k {
            let mut sorted = perm.clone();
            sorted.chunks_mut(size).for_each(<[usize]>::sort_unstable);
            for (at, &i) in sorted.iter().enumerate() {
                place[i] = at;
            }
            order = Some(sorted.into_iter().map(|i| i as u32).collect());
        }
        let (mut stored, mut scales) = (vec![0u8; n * k], vec![0.0; n * groups]);
        let mut zeros = scales.clone();
        for row in 0..n {
            for (j, &i) in perm.iter().enumerate() {
                stored[row * k + place[i]] = codes[row * k + j];
                let (scale, zero) = pairs[row * groups + j / size];
                scales[row * groups + place[i] / size] = scale;
                zeros[row * groups + place[i] / size] = zero;
            }
        }
        BlockWeight::grouped(bits, [n, k], size, &stored, (scales, zeros), order, device)
    }

    /// The `quantization_config` that Hugging Face expects for these weights.
    pub fn config(&self) -> Json {
        json!({
            "quant_method": "gptq",
            "checkpoint_format": "gptq",
            "bits": self.groups.bits,
            "group_size": if self.groups.size == 0 { -1 } else { self.groups.size as i64 },
            "sym": self.groups.symmetric,
            "desc_act": self.order == Order::Energy,
            "damp_percent": self.damp,
            "static_groups": false,
            "true_sequential": true,
            "lm_head": false,
            "pack_dtype": "int32",
            "meta": {"quantizer": [concat!("forja:", env!("CARGO_PKG_VERSION"))]},
        })
    }
}

/// Exponents that [`awq_scales`] tries.
const RATIOS: usize = 20;

/// The factors of AWQ (Lin et al., 2023), one per input: multiply the weights by them, and divide
/// by them what makes the inputs.
///
/// `weights` are the layers that get the same input, and `size`, of shape `[inputs]`, the mean of
/// its magnitudes. `loss` tells how far the output is from the original when the layers have the
/// weights it gets, in the same order. They are already divided by the factors, so the inputs do
/// not change. It is called 20 times.
pub fn awq_scales(
    groups: Groups,
    weights: &[&Tensor],
    size: &Tensor,
    mut loss: impl FnMut(&[Tensor]) -> f64,
) -> Result<Tensor> {
    let first = weights
        .first()
        .ok_or_else(|| bad("AWQ without weights".into()))?;
    let k = matrix(first)?[1];
    let width = groups.of(k);
    if size.shape() != [k] || !k.is_multiple_of(width) {
        return Err(bad(format!(
            "AWQ with inputs {:?} in groups of {width} for a weight {:?}",
            size.shape(),
            first.shape()
        )));
    }
    let weights: Vec<Tensor> = weights
        .iter()
        .map(|w| w.detach().to_dtype(DType::F32))
        .collect();
    no_grad(|| {
        // How large each input's weights are inside of their groups, on average.
        let all = Tensor::cat(&weights.iter().collect::<Vec<_>>(), 0);
        let rows = all.shape()[0];
        let g = all.abs().reshape(&[rows * k / width, width]);
        let share = &g / &(&g.max_axis(1) + 1e-6);
        let share = share.reshape(&[rows, k]).mean_axis(0).to_vec();
        let size = size.to_vec();
        let mut best = (f64::INFINITY, None);
        for i in 0..RATIOS {
            let ratio = i as f32 / RATIOS as f32;
            let mut s: Vec<f32> = size
                .iter()
                .zip(&share)
                .map(|(x, w)| (x.powf(ratio) / (w.powf(1.0 - ratio) + 1e-4)).max(1e-4))
                .collect();
            let (min, max) = s
                .iter()
                .fold((f32::MAX, 0.0f32), |(a, b), &v| (a.min(v), b.max(v)));
            let middle = (max * min).sqrt();
            for v in &mut s {
                *v /= middle;
                if !v.is_finite() || *v == 0.0 {
                    *v = 1.0;
                }
            }
            let s = Tensor::from_vec(s, &[1, k], first.device());
            let rounded = weights
                .iter()
                .map(|w| Ok(&groups.rounded(&(w * &s))? / &s))
                .collect::<Result<Vec<_>>>()?;
            let e = loss(&rounded);
            if e < best.0 {
                best = (e, Some(s));
            }
        }
        let s = best
            .1
            .ok_or_else(|| Error::Numeric("AWQ: every loss is NaN or infinite".into()))?;
        Ok(s.reshape(&[k]))
    })
}

/// Clips the largest weights of each group where the outputs lose less that way than with a coarser
/// scale, down to half of the largest one. `x` are inputs `[rows, inputs]` of the layer: some
/// hundreds are enough. AWQ leaves out the layers that make queries and keys.
pub fn awq_clip(groups: Groups, w: &Tensor, x: &Tensor) -> Result<Tensor> {
    const STEPS: usize = 10;
    /// Values of the outputs of all groups that are computed at once.
    const AT_ONCE: usize = 1 << 25;
    groups.check()?;
    let [n, k] = matrix(w)?;
    let size = groups.of(k);
    let rows = x.len() / k;
    if x.shape() != [rows, k] || rows == 0 || !k.is_multiple_of(size) {
        return Err(bad(format!(
            "AWQ with inputs {:?} in groups of {size} for a weight [{n}, {k}]",
            x.shape()
        )));
    }
    Ok(no_grad(|| {
        let (w, x) = (
            w.detach().to_dtype(DType::F32),
            x.detach().to_dtype(DType::F32),
        );
        // A product per group: `[groups, rows, size]` by `[groups, outputs, size]`.
        let count = k / size;
        let x = x.reshape(&[rows, count, size]).permute(&[1, 0, 2]);
        let some = (AT_ONCE / (rows * count)).clamp(1, n);
        let mut parts = Vec::new();
        for at in (0..n).step_by(some) {
            let m = some.min(n - at);
            let part = w.narrow(0, at, m).reshape(&[m, count, size]);
            let part = part.permute(&[1, 0, 2]);
            let outputs = |w: &Tensor| x.matmul(&w.transpose(1, 2));
            let (exact, limit) = (outputs(&part), part.abs().max_axis(2));
            let mut best: Option<(Tensor, Tensor)> = None;
            for i in 0..STEPS {
                let max = &limit * (1.0 - i as f32 / (2 * STEPS) as f32);
                let clipped = part.maximum(&max.neg()).minimum(&max);
                let flat = clipped.reshape(&[count * m, size]);
                let rounded = groups.nearest(&flat).reshape(&[count, m, size]);
                let e = (&outputs(&rounded) - &exact).square().mean_axis(1);
                let e = e.reshape(&[count, m, 1]);
                best = Some(match best {
                    None => (e, max),
                    Some((least, kept)) => {
                        let better = e.lt(&least);
                        let choose = |a: &Tensor, b: &Tensor| Tensor::where_(&better, a, b);
                        (choose(&e, &least), choose(&max, &kept))
                    }
                });
            }
            let (_, max) = best.expect("there are steps");
            let clipped = part.maximum(&max.neg()).minimum(&max).permute(&[1, 0, 2]);
            parts.push(clipped.reshape(&[m, k]));
        }
        Tensor::cat(&parts.iter().collect::<Vec<_>>(), 0)
    }))
}
