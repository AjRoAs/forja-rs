//! L-BFGS, a quasi-Newton method for full-batch problems.

use std::prelude::v1::*;
use super::Optimizer;
use crate::nn::Param;
use crate::{DType, Device, Error, Grads, Result, Tensor, no_grad};
use std::collections::BTreeMap;

/// L-BFGS, ported from `torch.optim.LBFGS`, with its optional strong Wolfe line search.
///
/// [`Lbfgs::minimize`] does what PyTorch's `step(closure)` does: up to `max_iter` iterations,
/// each evaluating the loss again. [`Optimizer::step`] takes gradients already computed and
/// makes one iteration with the fixed rate, the same as PyTorch with `max_iter = 1` and no line
/// search, for a training loop that draws a new batch every step.
///
/// The history is kept on the parameters' device, `(history_size + 2)` copies of all of them.
/// Every iteration reads some numbers back from the device, so it does not run in a browser's
/// WebGPU.
pub struct Lbfgs {
    /// The length of each step, or the first one that the line search tries.
    pub lr: f32,
    /// Most iterations per [`Lbfgs::minimize`].
    pub max_iter: usize,
    /// Most evaluations of the loss per [`Lbfgs::minimize`]; `max_iter * 5 / 4` if `None`.
    pub max_eval: Option<usize>,
    /// Stops when no gradient is larger than this.
    pub tolerance_grad: f32,
    /// Stops when neither the parameters nor the loss change by more than this.
    pub tolerance_change: f32,
    /// How many past steps approximate the curvature.
    pub history_size: usize,
    /// Choose each step's length with a strong Wolfe line search instead of using `lr`.
    pub strong_wolfe: bool,
    params: Vec<(String, Param)>,
    s: History,
}

#[derive(Default)]
struct History {
    n_iter: i32,
    d: Option<Tensor>,
    t: f64,
    old_dirs: Vec<Tensor>,
    old_stps: Vec<Tensor>,
    ro: Vec<f64>,
    h_diag: f64,
    prev_flat_grad: Option<Tensor>,
}

fn dot(a: &Tensor, b: &Tensor) -> f64 {
    (a * b).sum().item_f64()
}

fn max_abs(a: &Tensor) -> f64 {
    a.abs().max_axis(0).item_f64()
}

fn cubic_interpolate(
    (x1, f1, g1): (f64, f64, f64),
    (x2, f2, g2): (f64, f64, f64),
    bounds: Option<(f64, f64)>,
) -> f64 {
    let (lo, hi) = bounds.unwrap_or(if x1 <= x2 { (x1, x2) } else { (x2, x1) });
    let d1 = g1 + g2 - 3.0 * (f1 - f2) / (x1 - x2);
    let d2_square = d1 * d1 - g1 * g2;
    if d2_square < 0.0 {
        return (lo + hi) / 2.0;
    }
    let d2 = d2_square.sqrt();
    let min_pos = if x1 <= x2 {
        x2 - (x2 - x1) * ((g2 + d2 - d1) / (g2 - g1 + 2.0 * d2))
    } else {
        x1 - (x1 - x2) * ((g1 + d2 - d1) / (g1 - g2 + 2.0 * d2))
    };
    min_pos.max(lo).min(hi)
}

/// One point of the line search: step, loss, gradient and directional derivative.
#[derive(Clone)]
struct Point {
    t: f64,
    f: f64,
    g: Tensor,
    gtd: f64,
}

/// PyTorch's `_strong_wolfe`, with its constants. Returns the chosen point and the number of
/// evaluations.
fn strong_wolfe(
    eval: &mut dyn FnMut(f64) -> (f64, Tensor),
    d: &Tensor,
    start: Point,
    mut t: f64,
    max_ls: usize,
) -> (Point, usize) {
    let (c1, c2, tolerance_change) = (1e-4, 0.9, 1e-9);
    let (f, gtd) = (start.f, start.gtd);
    let d_norm = max_abs(d);
    let probe = |eval: &mut dyn FnMut(f64) -> (f64, Tensor), t: f64| {
        let (f, g) = eval(t);
        let gtd = dot(&g, d);
        Point { t, f, g, gtd }
    };
    let mut new = probe(eval, t);
    let mut evals = 1;
    let mut prev = Point {
        t: 0.0,
        ..start.clone()
    };
    let mut done = false;
    let mut ls_iter = 0;
    let mut bracket: Vec<Point> = Vec::new();
    while ls_iter < max_ls {
        if new.f > f + c1 * t * gtd || (ls_iter > 1 && new.f >= prev.f) {
            bracket = vec![prev.clone(), new.clone()];
            break;
        }
        if new.gtd.abs() <= -c2 * gtd {
            bracket = vec![new.clone()];
            done = true;
            break;
        }
        if new.gtd >= 0.0 {
            bracket = vec![prev.clone(), new.clone()];
            break;
        }
        let (min_step, max_step) = (t + 0.01 * (t - prev.t), t * 10.0);
        t = cubic_interpolate(
            (prev.t, prev.f, prev.gtd),
            (t, new.f, new.gtd),
            Some((min_step, max_step)),
        );
        prev = new;
        new = probe(eval, t);
        evals += 1;
        ls_iter += 1;
    }
    if ls_iter == max_ls {
        // PyTorch keeps the derivatives of the bracket it had, if any; they are only read by the
        // zoom below, which a spent budget skips.
        let gtds = [bracket.first().map_or(gtd, |p| p.gtd), new.gtd];
        bracket = vec![
            Point {
                t: 0.0,
                gtd: gtds[0],
                ..start
            },
            Point {
                gtd: gtds[1],
                ..new
            },
        ];
    }
    let low = |b: &[Point]| {
        if b[0].f <= b[b.len() - 1].f {
            (0, 1)
        } else {
            (1, 0)
        }
    };
    let (mut lo, mut hi) = low(&bracket);
    let mut insufficient = false;
    while !done && ls_iter < max_ls {
        let (b0, b1) = (&bracket[0], &bracket[1]);
        if (b1.t - b0.t).abs() * d_norm < tolerance_change {
            break;
        }
        t = cubic_interpolate((b0.t, b0.f, b0.gtd), (b1.t, b1.f, b1.gtd), None);
        let (bmax, bmin) = (b0.t.max(b1.t), b0.t.min(b1.t));
        let eps = 0.1 * (bmax - bmin);
        if (bmax - t).min(t - bmin) < eps {
            if insufficient || t >= bmax || t <= bmin {
                t = if (t - bmax).abs() < (t - bmin).abs() {
                    bmax - eps
                } else {
                    bmin + eps
                };
                insufficient = false;
            } else {
                insufficient = true;
            }
        } else {
            insufficient = false;
        }
        let point = probe(eval, t);
        evals += 1;
        ls_iter += 1;
        if point.f > f + c1 * t * gtd || point.f >= bracket[lo].f {
            bracket[hi] = point;
            (lo, hi) = low(&bracket);
        } else {
            if point.gtd.abs() <= -c2 * gtd {
                done = true;
            } else if point.gtd * (bracket[hi].t - bracket[lo].t) >= 0.0 {
                bracket[hi] = bracket[lo].clone();
            }
            bracket[lo] = point;
        }
    }
    (bracket.swap_remove(lo), evals)
}

impl Lbfgs {
    /// PyTorch's defaults with the given rate (PyTorch's is 1).
    pub fn new(params: Vec<(String, Param)>, lr: f32) -> Lbfgs {
        // One that two layers share must move once.
        let mut distinct: Vec<(String, Param)> = Vec::with_capacity(params.len());
        for (name, p) in params {
            if !distinct.iter().any(|(_, q)| q.same(&p)) {
                distinct.push((name, p));
            }
        }
        Lbfgs {
            lr,
            max_iter: 20,
            max_eval: None,
            tolerance_grad: 1e-7,
            tolerance_change: 1e-9,
            history_size: 100,
            strong_wolfe: false,
            params: distinct,
            s: History::default(),
        }
    }

    fn device(&self) -> Device {
        self.params[0].1.get().device().clone()
    }

    /// The gradients of all parameters in one vector, 0 for those without one.
    fn flat_grad(&self, grads: &Grads) -> Tensor {
        let parts = self.params.iter().map(|(_, p)| {
            let p = p.get();
            match grads.get(&p) {
                Some(g) => g.to_float().reshape(&[p.len()]),
                None => Tensor::zeros(&[p.len()], p.device()),
            }
        });
        let parts: Vec<Tensor> = parts.collect();
        Tensor::cat(&parts.iter().collect::<Vec<_>>(), 0)
    }

    /// `p += t * d` for the slice of `d` of each parameter.
    fn add_grad(&self, t: f64, d: &Tensor) {
        no_grad(|| {
            let mut offset = 0;
            for (_, p) in &self.params {
                let v = p.get();
                let part = d.narrow(0, offset, v.len()).reshape(v.shape());
                p.set(&(&v.to_float() + &part.mul_f64(t)));
                offset += v.len();
            }
        })
    }

    fn loss_and_grad(&self, closure: &mut dyn FnMut() -> Tensor) -> (f64, Tensor) {
        let loss = closure();
        let grads = loss.backward();
        no_grad(|| (loss.item_f64(), self.flat_grad(&grads)))
    }

    /// Minimizes the loss that `closure` computes from the parameters, as PyTorch's
    /// `step(closure)`: up to `max_iter` iterations, with a line search if `strong_wolfe` is set.
    /// Returns the loss before the first iteration.
    pub fn minimize(&mut self, mut closure: impl FnMut() -> Tensor) -> f32 {
        if self.params.is_empty() {
            return closure().item();
        }
        let (loss, g) = self.loss_and_grad(&mut closure);
        // Not inside `no_grad`: the closure must record its graph.
        self.iterate(loss, g, self.max_iter, Some(&mut closure));
        loss as f32
    }

    fn iterate(
        &mut self,
        mut loss: f64,
        mut g: Tensor,
        max_iter: usize,
        mut closure: Option<&mut dyn FnMut() -> Tensor>,
    ) {
        let max_eval = self.max_eval.unwrap_or(self.max_iter * 5 / 4);
        let (tolerance_grad, tolerance_change) =
            (self.tolerance_grad as f64, self.tolerance_change as f64);
        let mut evals = 1;
        if max_abs(&g) <= tolerance_grad {
            return;
        }
        let mut d = self.s.d.take().unwrap_or_else(|| g.neg());
        let mut t = self.s.t;
        let mut prev_flat_grad = self.s.prev_flat_grad.take();
        let mut n_iter = 0;
        while n_iter < max_iter {
            n_iter += 1;
            self.s.n_iter += 1;
            let s = &mut self.s;
            if s.n_iter == 1 {
                d = g.neg();
                s.old_dirs.clear();
                s.old_stps.clear();
                s.ro.clear();
                s.h_diag = 1.0;
            } else {
                let y = &g - prev_flat_grad.as_ref().unwrap();
                let step = d.mul_f64(t);
                let ys = dot(&y, &step);
                if ys > 1e-10 {
                    if s.old_dirs.len() == self.history_size {
                        s.old_dirs.remove(0);
                        s.old_stps.remove(0);
                        s.ro.remove(0);
                    }
                    s.h_diag = ys / dot(&y, &y);
                    s.old_dirs.push(y);
                    s.old_stps.push(step);
                    s.ro.push(1.0 / ys);
                }
                let mut q = g.neg();
                let mut al = vec![0.0; s.old_dirs.len()];
                for i in (0..s.old_dirs.len()).rev() {
                    al[i] = dot(&s.old_stps[i], &q) * s.ro[i];
                    q = &q - &s.old_dirs[i].mul_f64(al[i]);
                }
                let mut r = q.mul_f64(s.h_diag);
                for i in 0..s.old_dirs.len() {
                    let be = dot(&s.old_dirs[i], &r) * s.ro[i];
                    r = &r + &s.old_stps[i].mul_f64(al[i] - be);
                }
                d = r;
            }
            prev_flat_grad = Some(g.clone());
            let prev_loss = loss;
            t = match self.s.n_iter {
                1 => (1.0 / g.abs().sum().item_f64()).min(1.0) * self.lr as f64,
                _ => self.lr as f64,
            };
            let gtd = dot(&g, &d);
            if gtd > -tolerance_change {
                break;
            }
            let mut ls_evals = 0;
            let mut optimal = false;
            if self.strong_wolfe {
                let closure = closure
                    .as_mut()
                    .expect("a line search needs the loss closure");
                let x: Vec<Tensor> = self.params.iter().map(|(_, p)| p.get()).collect();
                let mut eval = |t: f64| {
                    self.add_grad(t, &d);
                    let out = self.loss_and_grad(&mut **closure);
                    for ((_, p), x) in self.params.iter().zip(&x) {
                        p.set(x);
                    }
                    out
                };
                let start = Point {
                    t: 0.0,
                    f: loss,
                    g: g.clone(),
                    gtd,
                };
                let budget = max_eval.saturating_sub(evals);
                let (point, n) = strong_wolfe(&mut eval, &d, start, t, budget);
                (loss, g, t, ls_evals) = (point.f, point.g, point.t, n);
                self.add_grad(t, &d);
                optimal = max_abs(&g) <= tolerance_grad;
            } else {
                self.add_grad(t, &d);
                if n_iter != max_iter {
                    let closure = closure
                        .as_mut()
                        .expect("several iterations need the closure");
                    (loss, g) = self.loss_and_grad(&mut **closure);
                    optimal = max_abs(&g) <= tolerance_grad;
                    ls_evals = 1;
                }
            }
            evals += ls_evals;
            if n_iter == max_iter || evals >= max_eval || optimal {
                break;
            }
            if max_abs(&d.mul_f64(t)) <= tolerance_change {
                break;
            }
            if (loss - prev_loss).abs() < tolerance_change {
                break;
            }
        }
        self.s.d = Some(d);
        self.s.t = t;
        self.s.prev_flat_grad = prev_flat_grad;
    }
}

fn f64s(values: &[f64]) -> Tensor {
    let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    Tensor::from_bytes(&bytes, &[values.len()], DType::F64, &Device::cpu())
}

fn read_f64s(t: &Tensor) -> Option<Vec<f64>> {
    (t.dtype() == DType::F64).then(|| {
        let bytes = t.to_bytes();
        bytes
            .chunks(8)
            .map(|c| f64::from_le_bytes(c.try_into().unwrap()))
            .collect()
    })
}

impl Optimizer for Lbfgs {
    /// One iteration with gradients already computed: see [`Lbfgs`].
    fn step(&mut self, grads: &Grads) {
        let _part = crate::profile::named("optimizer");
        if self.params.is_empty() {
            return;
        }
        no_grad(|| {
            let g = self.flat_grad(grads);
            // The loss only matters for the stopping tests of later iterations.
            self.iterate(0.0, g, 1, None)
        })
    }
    fn lr(&self) -> f32 {
        self.lr
    }
    fn set_lr(&mut self, lr: f32) {
        self.lr = lr;
    }
    /// `n_iter`, the scalars `t` and `H_diag` and the history's `ro` in `F64`, and the vectors
    /// `d`, `prev_flat_grad`, `old_dirs.{i}` and `old_stps.{i}`: PyTorch's names.
    fn state(&self) -> BTreeMap<String, Tensor> {
        let mut out = BTreeMap::new();
        let s = &self.s;
        let (Some(d), Some(prev)) = (&s.d, &s.prev_flat_grad) else {
            return out;
        };
        out.insert(
            "n_iter".into(),
            Tensor::from_i32(vec![s.n_iter], &[1], &Device::cpu()),
        );
        out.insert("t".into(), f64s(&[s.t]));
        out.insert("H_diag".into(), f64s(&[s.h_diag]));
        out.insert("d".into(), d.clone());
        out.insert("prev_flat_grad".into(), prev.clone());
        if !s.ro.is_empty() {
            out.insert("ro".into(), f64s(&s.ro));
        }
        for (i, (y, step)) in s.old_dirs.iter().zip(&s.old_stps).enumerate() {
            out.insert(format!("old_dirs.{i}"), y.clone());
            out.insert(format!("old_stps.{i}"), step.clone());
        }
        out
    }
    fn load_state(&mut self, state: &BTreeMap<String, Tensor>) -> Result<()> {
        let err = |m: &str| Err(Error::Format(format!("L-BFGS state: {m}")));
        if state.is_empty() {
            self.s = History::default();
            return Ok(());
        }
        let n: usize = self.params.iter().map(|(_, p)| p.get().len()).sum();
        let scalar = |k: &str| state.get(k).and_then(read_f64s).filter(|v| v.len() == 1);
        let vector = |k: &str| state.get(k).filter(|t| t.shape() == [n]);
        let (Some(n_iter), Some(t), Some(h_diag)) =
            (state.get("n_iter"), scalar("t"), scalar("H_diag"))
        else {
            return err("n_iter, t or H_diag missing or malformed");
        };
        let (Some(d), Some(prev)) = (vector("d"), vector("prev_flat_grad")) else {
            return err("d or prev_flat_grad missing or of the wrong length");
        };
        let ro = match state.get("ro") {
            Some(t) => match read_f64s(t) {
                Some(ro) => ro,
                None => return err("ro is not F64"),
            },
            None => Vec::new(),
        };
        let device = self.device();
        let mut dirs = Vec::with_capacity(ro.len());
        let mut stps = Vec::with_capacity(ro.len());
        for i in 0..ro.len() {
            let (Some(y), Some(s)) = (
                vector(&format!("old_dirs.{i}")),
                vector(&format!("old_stps.{i}")),
            ) else {
                return err(&format!("history entry {i} missing or of the wrong length"));
            };
            dirs.push(y.to_device(&device).to_float());
            stps.push(s.to_device(&device).to_float());
        }
        let mut known: Vec<String> = ["n_iter", "t", "H_diag", "d", "prev_flat_grad", "ro"]
            .map(String::from)
            .into();
        for i in 0..ro.len() {
            known.extend([format!("old_dirs.{i}"), format!("old_stps.{i}")]);
        }
        if let Some(k) = state.keys().find(|k| !known.contains(k)) {
            return err(&format!("unknown tensor {k}"));
        }
        let n_iter = n_iter.to_vec_i32();
        if n_iter.len() != 1 {
            return err("n_iter is not a scalar");
        }
        self.s = History {
            n_iter: n_iter[0],
            d: Some(d.to_device(&device).to_float()),
            t: t[0],
            old_dirs: dirs,
            old_stps: stps,
            ro,
            h_diag: h_diag[0],
            prev_flat_grad: Some(prev.to_device(&device).to_float()),
        };
        Ok(())
    }
}
