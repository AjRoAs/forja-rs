//! Steps of optimizers that update weights and state in place, in one pass:
//! [`Backend::optimize`](super::Backend::optimize).

use super::{Kernel, cpu::Ptr, simd::widest_fma, threads};
use std::prelude::v1::*;
use std::sync::OnceLock;

/// PTX of `native/optimize.c`, for `compute_50`, so that CUDA needs no NVRTC.
pub(crate) const PTX: &str = include_str!("../../assets/cuda/optimize.ptx");
pub(crate) const SOURCE: &str = include_str!("native/optimize.c");

/// The update of a weight `w` from its gradient `x`, to which `decay * w` is added first.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Step {
    /// `w -= lr x`, without state.
    Plain {
        /// The learning rate.
        lr: f32,
        /// What `w` is multiplied by before it is added to the gradient.
        decay: f32,
    },
    /// `v = momentum v + gain x`, and `w -= lr v`, or `w -= lr (x + momentum v)` with `nesterov`.
    Momentum {
        /// The learning rate.
        lr: f32,
        /// What `w` is multiplied by before it is added to the gradient.
        decay: f32,
        /// How much of the last update stays.
        momentum: f32,
        /// How much of the gradient enters: 1 less the dampening.
        gain: f32,
        /// Looks ahead along the momentum.
        nesterov: bool,
    },
    /// `v += x^2` and `w -= lr x / (sqrt(v) + eps)`.
    AdaGrad {
        /// The learning rate.
        lr: f32,
        /// What `w` is multiplied by before it is added to the gradient.
        decay: f32,
        /// Added to the root.
        eps: f32,
    },
    /// The same with `v = alpha v + (1 - alpha) x^2`.
    RmsProp {
        /// The learning rate.
        lr: f32,
        /// What `w` is multiplied by before it is added to the gradient.
        decay: f32,
        /// Smoothing of the mean square.
        alpha: f32,
        /// Added to the root.
        eps: f32,
    },
    /// `m = beta1 m + (1 - beta1) x`, `v = beta2 v + (1 - beta2) x^2` and
    /// `w = keep w - lr m / (sqrt(v) root + eps)`.
    Adam {
        /// The learning rate, corrected for the first steps.
        lr: f32,
        /// What `w` is multiplied by before it is added to the gradient.
        decay: f32,
        /// Smoothing of the gradient.
        beta1: f32,
        /// Smoothing of its square.
        beta2: f32,
        /// Corrects `sqrt(v)` for the first steps.
        root: f32,
        /// Added to the root.
        eps: f32,
        /// What is left of the weight after a decoupled decay; 1 without it.
        keep: f32,
    },
}

impl Step {
    /// Buffers of state, as long as the weights.
    pub fn states(&self) -> usize {
        match self {
            Step::Plain { .. } => 0,
            Step::Adam { .. } => 2,
            _ => 1,
        }
    }

    /// What tells apart the updates of a kernel, and the constants that it takes.
    pub(crate) fn constants(&self) -> (u32, [f32; 7]) {
        match *self {
            Step::Plain { lr, decay } => (0, [lr, decay, 0.0, 0.0, 0.0, 0.0, 0.0]),
            Step::Momentum {
                lr,
                decay,
                momentum,
                gain,
                nesterov,
            } => (
                0,
                [lr, decay, momentum, gain, nesterov as u8 as f32, 0.0, 0.0],
            ),
            Step::AdaGrad { lr, decay, eps } => (1, [lr, decay, 1.0, 1.0, eps, 0.0, 0.0]),
            Step::RmsProp {
                lr,
                decay,
                alpha,
                eps,
            } => (2, [lr, decay, alpha, 1.0 - alpha, eps, 0.0, 0.0]),
            Step::Adam {
                lr,
                decay,
                beta1,
                beta2,
                root,
                eps,
                keep,
            } => (0, [lr, decay, beta1, beta2, root, eps, keep]),
        }
    }

    /// The parameters of the kernels after the length.
    #[cfg_attr(not(any(feature = "gpu", feature = "native")), allow(dead_code))]
    pub(crate) fn params(&self) -> Vec<u32> {
        let (kind, k) = self.constants();
        std::iter::once(kind).chain(k.map(f32::to_bits)).collect()
    }

    /// The kernel for its number of states: the weights to write, the states, the weights to read
    /// and the gradient.
    #[cfg_attr(not(feature = "native"), allow(dead_code))]
    pub(crate) fn kernel(&self) -> &'static Kernel {
        static ALL: OnceLock<[Kernel; 3]> = OnceLock::new();
        let all = ALL.get_or_init(|| {
            ["optimize_plain", "optimize_one", "optimize_adam"].map(|name| Kernel {
                name: name.into(),
                c: Some(SOURCE.into()),
                ptx: Some(PTX.into()),
                ..Kernel::default()
            })
        });
        &all[self.states()]
    }

    /// The shader for `states` buffers of state: `o` is written, then come the parameters, the states
    /// and the gradient, and the old weights unless they are in `o`.
    #[cfg(feature = "gpu")]
    pub(crate) fn wgsl(states: usize, in_place: bool, group: usize) -> String {
        let mut s = String::from(
            "@group(0) @binding(0) var<storage, read_write> o: array<f32>;
@group(0) @binding(1) var<storage, read> p: array<u32>;\n",
        );
        for (k, name) in ["s", "t"][..states].iter().enumerate() {
            s += &format!(
                "@group(0) @binding({}) var<storage, read_write> {name}: array<f32>;\n",
                k + 2
            );
        }
        s += &format!(
            "@group(0) @binding({}) var<storage, read> g: array<f32>;\n",
            states + 2
        );
        if !in_place {
            s += &format!(
                "@group(0) @binding({}) var<storage, read> old: array<f32>;\n",
                states + 3
            );
        }
        let body = match states {
            0 => "o[i] = w - k(0u) * x;",
            1 => {
                "var v = s[i]; var d = 0.0;
    if (p[2] == 0u) {
        v = k(2u) * v + k(3u) * x;
        d = select(v, x + k(2u) * v, k(4u) != 0.0);
    } else {
        v = k(2u) * v + k(3u) * (x * x);
        d = x / (sqrt(v) + k(4u));
    }
    s[i] = v;
    o[i] = w - k(0u) * d;"
            }
            _ => {
                "let a = k(2u) * s[i] + (1.0 - k(2u)) * x;
    let b = k(3u) * t[i] + (1.0 - k(3u)) * (x * x);
    s[i] = a;
    t[i] = b;
    o[i] = k(6u) * w - k(0u) * (a / (sqrt(b) * k(4u) + k(5u)));"
            }
        };
        s + &format!(
            "fn k(i: u32) -> f32 {{ return bitcast<f32>(p[3u + i]); }}
@compute @workgroup_size({group})
fn main(@builtin(global_invocation_id) at: vec3<u32>) {{
    let i = at.x + at.y * p[0];
    if (i >= p[1]) {{ return; }}
    let w = {}[i];
    let x = g[i] + k(1u) * w;
    {body}
}}",
            if in_place { "o" } else { "old" }
        )
    }
}

// ---- on the CPU ----

/// Weights of a task, which fit in the second cache with their state and gradient.
const TASK: usize = 1 << 14;

#[inline(always)]
fn ma<const FMA: bool>(a: f32, b: f32, c: f32) -> f32 {
    if FMA { a.mul_add(b, c) } else { a * b + c }
}

#[inline(always)]
fn plain<const F: bool>(k: &[f32; 7], w: &mut [f32], g: &[f32]) {
    let [lr, decay, ..] = *k;
    for (w, &g) in w.iter_mut().zip(g) {
        *w = ma::<F>(-lr, ma::<F>(decay, *w, g), *w);
    }
}
widest_fma!(plain_best, plain, (k: &[f32; 7], w: &mut [f32], g: &[f32]));

#[inline(always)]
fn momentum<const F: bool>(k: &[f32; 7], w: &mut [f32], v: &mut [f32], g: &[f32]) {
    let [lr, decay, momentum, gain, nesterov, ..] = *k;
    // Without it, the gradient counts nothing and the state once.
    let (own, state) = if nesterov != 0.0 {
        (1.0, momentum)
    } else {
        (0.0, 1.0)
    };
    for ((w, v), &g) in w.iter_mut().zip(v).zip(g) {
        let x = ma::<F>(decay, *w, g);
        *v = ma::<F>(momentum, *v, gain * x);
        *w = ma::<F>(
            -lr,
            if own != 0.0 {
                ma::<F>(state, *v, x)
            } else {
                *v
            },
            *w,
        );
    }
}
widest_fma!(momentum_best, momentum, (k: &[f32; 7], w: &mut [f32], v: &mut [f32], g: &[f32]));

/// AdaGrad and RMSprop.
#[inline(always)]
fn squares<const F: bool>(k: &[f32; 7], w: &mut [f32], v: &mut [f32], g: &[f32]) {
    let [lr, decay, old, new, eps, ..] = *k;
    for ((w, v), &g) in w.iter_mut().zip(v).zip(g) {
        let x = ma::<F>(decay, *w, g);
        *v = ma::<F>(old, *v, new * (x * x));
        *w = ma::<F>(-lr, x / (v.sqrt() + eps), *w);
    }
}
widest_fma!(squares_best, squares, (k: &[f32; 7], w: &mut [f32], v: &mut [f32], g: &[f32]));

#[inline(always)]
fn adam<const F: bool>(k: &[f32; 7], w: &mut [f32], m: &mut [f32], v: &mut [f32], g: &[f32]) {
    let [lr, decay, b1, b2, root, eps, keep] = *k;
    let (c1, c2) = (1.0 - b1, 1.0 - b2);
    for (((w, m), v), &g) in w.iter_mut().zip(m).zip(v).zip(g) {
        let x = ma::<F>(decay, *w, g);
        *m = ma::<F>(b1, *m, c1 * x);
        *v = ma::<F>(b2, *v, c2 * (x * x));
        *w = ma::<F>(-lr, *m / ma::<F>(v.sqrt(), root, eps), keep * *w);
    }
}
widest_fma!(adam_best, adam, (k: &[f32; 7], w: &mut [f32], m: &mut [f32], v: &mut [f32], g: &[f32]));

/// Updates `w`, first copied from `old` if they are apart, and as many states as the step has.
pub(super) fn on_host(
    step: &Step,
    w: &mut [f32],
    old: Option<&[f32]>,
    states: &mut [&mut [f32]],
    g: &[f32],
) {
    let n = w.len();
    let (kind, k) = step.constants();
    let w = Ptr(w.as_mut_ptr());
    let states: Vec<Ptr> = states
        .iter_mut()
        .map(|s| Ptr(s[..n].as_mut_ptr()))
        .collect();
    threads::run(n.div_ceil(TASK), |t| {
        let (at, len) = (t * TASK, TASK.min(n - t * TASK));
        let g = &g[at..at + len];
        // SAFETY: every task has a part of its own of each buffer, and the buffers are different.
        let w = unsafe { w.part(at, len) };
        let state = |i: usize| unsafe { states[i].part(at, len) };
        if let Some(old) = old {
            w.copy_from_slice(&old[at..at + len]);
        }
        match (states.len(), kind) {
            (0, _) => plain_best(&k, w, g),
            (1, 0) => momentum_best(&k, w, state(0), g),
            (1, _) => squares_best(&k, w, state(0), g),
            _ => adam_best(&k, w, state(0), state(1), g),
        }
    });
}
