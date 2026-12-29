//! Spectral normalization of a module's weight.

use super::{Module, Param};
use crate::{Rng, Tensor, no_grad};
use std::collections::BTreeSet;
use std::prelude::v1::*;
use std::sync::Mutex;

/// Spectral normalization using power iteration, with the original weight and the two iteration
/// vectors included in [`Module::params`] as `{name}_orig`, `{name}_u` and `{name}_v`.
///
/// The vectors are frozen buffers. Save and restore them with the other parameters to resume.
/// The wrapped module must not share the selected parameter under another name.
/// Wrap the module before constructing its optimizer, which must use the wrapper's parameters.
/// LoRA adapters can be added to the wrapped module, but cannot be quantized or merged while this
/// wrapper is present. Use [`SpectralNorm::into_inner`] before merging an adapter.
pub struct SpectralNorm<M: Module> {
    inner: M,
    target: Param,
    name: String,
    /// The weight before normalizing: what the optimizer trains.
    pub original: Param,
    /// The left vector of the power iteration, frozen.
    pub u: Param,
    /// The right vector of the power iteration, frozen.
    pub v: Param,
    axis: usize,
    iterations: usize,
    eps: f64,
    training: bool,
    lock: Mutex<()>,
}

impl<M: Module> SpectralNorm<M> {
    /// Normalizes parameter `name`, flattening all dimensions except `axis` into matrix columns.
    pub fn new(
        inner: M,
        name: &str,
        axis: usize,
        iterations: usize,
        eps: f64,
        rng: &mut Rng,
    ) -> SpectralNorm<M> {
        assert!(
            iterations > 0,
            "spectral normalization needs at least one iteration"
        );
        assert!(
            eps.is_finite() && eps > 0.0,
            "invalid spectral normalization epsilon {eps}"
        );
        let params = inner.params();
        assert!(
            params.iter().filter(|(n, _)| n == name).count() <= 1,
            "duplicate spectral weight name {name}"
        );
        for suffix in ["orig", "u", "v"] {
            let generated = format!("{name}_{suffix}");
            assert!(
                params.iter().all(|(n, _)| n != &generated),
                "spectral parameter name {generated} already exists"
            );
        }
        let target = params
            .iter()
            .find(|(n, _)| n == name)
            .unwrap_or_else(|| panic!("no parameter named {name}"))
            .1
            .clone();
        assert!(
            params.iter().filter(|(_, p)| p.same(&target)).count() == 1,
            "spectral weight is shared"
        );
        assert!(
            target.quantized().is_none(),
            "spectral weight must not be quantized"
        );
        let weight = target.get();
        assert!(
            weight.dtype().is_float(),
            "spectral weight must be floating point"
        );
        assert!(
            weight.rank() >= 2 && axis < weight.rank(),
            "invalid spectral weight axis {axis}"
        );
        let rows = weight.shape()[axis];
        assert!(
            rows > 0 && !weight.is_empty(),
            "spectral weight must not be empty"
        );
        let cols = weight.len() / rows;
        let vector = |len, rng: &mut Rng| {
            let t = Tensor::randn(&[len], rng, weight.device()).to_dtype(weight.dtype());
            let norm = t.square().sum().sqrt().maximum(eps);
            Param::new(&(&t / &norm))
        };
        let u = vector(rows, rng);
        let v = vector(cols, rng);
        u.set_require_grad(false);
        v.set_require_grad(false);
        let original = Param::new(&weight);
        if !target.requires_grad() {
            original.set_require_grad(false);
        }
        SpectralNorm {
            inner,
            target,
            name: name.into(),
            original,
            u,
            v,
            axis,
            iterations,
            eps,
            training: true,
            lock: Mutex::new(()),
        }
    }

    fn matrix(&self, weight: &Tensor) -> Tensor {
        let mut order = vec![self.axis];
        order.extend((0..weight.rank()).filter(|&axis| axis != self.axis));
        let rows = weight.shape()[self.axis];
        weight.permute(&order).reshape(&[rows, weight.len() / rows])
    }

    fn apply(&self, update: bool) {
        let weight = self.original.get();
        let matrix = self.matrix(&weight);
        if update {
            no_grad(|| {
                let mut u = self.u.get();
                let mut v;
                let rows = matrix.shape()[0];
                let cols = matrix.shape()[1];
                for _ in 0..self.iterations {
                    v = matrix
                        .transpose(0, 1)
                        .matmul(&u.reshape(&[rows, 1]))
                        .reshape(&[cols]);
                    v = &v / &v.square().sum().sqrt().maximum(self.eps);
                    u = matrix.matmul(&v.reshape(&[cols, 1])).reshape(&[rows]);
                    u = &u / &u.square().sum().sqrt().maximum(self.eps);
                    self.v.set(&v);
                }
                self.u.set(&u);
            });
        }
        let u = self.u.get().detach().reshape(&[1, matrix.shape()[0]]);
        let v = self.v.get().detach().reshape(&[matrix.shape()[1], 1]);
        let sigma = u.matmul(&matrix).matmul(&v).reshape(&[]);
        self.target.assign(&weight / &sigma);
    }

    /// Materializes the normalized weight without advancing the iteration state.
    pub fn into_inner(self) -> M {
        {
            let _guard = self.lock.lock().unwrap();
            self.apply(false);
            let weight = self.target.get();
            self.target.set_require_grad(self.original.requires_grad());
            self.target.replace(&weight);
        }
        self.inner
    }
}

impl<M: Module> Module for SpectralNorm<M> {
    fn forward(&self, x: &Tensor) -> Tensor {
        let _guard = self.lock.lock().unwrap();
        self.apply(self.training);
        self.inner.forward(x)
    }
    fn params(&self) -> Vec<(String, Param)> {
        let mut out = Vec::new();
        for (name, p) in self.inner.params() {
            if name == self.name {
                out.push((format!("{name}_orig"), self.original.clone()));
                out.push((format!("{name}_u"), self.u.clone()));
                out.push((format!("{name}_v"), self.v.clone()));
            } else {
                out.push((name, p));
            }
        }
        let mut names = BTreeSet::new();
        for (name, _) in &out {
            assert!(
                names.insert(name),
                "duplicate spectral parameter name {name}"
            );
        }
        out
    }
    fn children(&self) -> Vec<(String, &dyn Module)> {
        vec![("inner".to_string(), &self.inner)]
    }
    fn children_mut(&mut self) -> Vec<(String, &mut dyn Module)> {
        vec![("inner".to_string(), &mut self.inner)]
    }
    fn lora_parameter_aliases(&self) -> Vec<(Param, Param)> {
        vec![(self.target.clone(), self.original.clone())]
    }
    fn lora_quantization_supported(&self) -> bool {
        false
    }
    fn lora_merge_supported(&self) -> bool {
        false
    }
    fn set_training(&mut self, training: bool) {
        self.training = training;
        self.inner.set_training(training);
    }
}
