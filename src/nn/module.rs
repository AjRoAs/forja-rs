//! The [`Module`] trait and what can be done with any model: walking its layers, freezing, moving
//! it to a device, switching between training and evaluation, printing it and reparameterizing it.
//!
//! There is no derive macro. A layer with submodules lists its fields once with
//! [`submodules!`](crate::submodules), which writes `params`, `children` and `children_mut`:
//!
//! ```
//! use forja::nn::{Activation, Linear, Module, ModuleExt};
//! use forja::{Device, Rng, Tensor};
//!
//! struct Mlp {
//!     hidden: Vec<Linear>,
//!     act: Activation,
//!     out: Linear,
//! }
//!
//! impl Module for Mlp {
//!     fn forward(&self, x: &Tensor) -> Tensor {
//!         let x = self.hidden.iter().fold(x.clone(), |x, l| self.act.forward(&l.forward(&x)));
//!         self.out.forward(&x)
//!     }
//!     forja::submodules!(hidden, act, out);
//! }
//!
//! let (mut rng, dev) = (Rng::new(0), Device::cpu());
//! let model = Mlp {
//!     hidden: vec![Linear::new(4, 8, true, &mut rng, &dev)],
//!     act: Activation::Relu,
//!     out: Linear::new(8, 2, false, &mut rng, &dev),
//! };
//! assert_eq!(model.num_params(), 4 * 8 + 8 + 8 * 2);
//! assert_eq!(model.params()[0].0, "hidden.0.weight");
//! ```

use std::prelude::v1::*;
use super::{LoraTarget, Param, ParamGroup};
use crate::{Device, Error, Result, Rng, Tensor};
use std::sync::{Arc, Mutex, PoisonError};

/// A layer or a model: a function of a tensor with parameters. [`submodules!`](crate::submodules)
/// writes `params` and `children` from a list of fields, and [`ModuleExt`] adds what every module
/// can do.
pub trait Module {
    /// The output for `x`, recorded for the gradients.
    fn forward(&self, x: &Tensor) -> Tensor;

    /// Parameters with dotted names.
    fn params(&self) -> Vec<(String, Param)>;

    /// The submodules and their names, for [`ModuleExt::visit`] and [`ModuleExt::summary`].
    fn children(&self) -> Vec<(String, &dyn Module)> {
        Vec::new()
    }

    /// [`Module::children`] to change them, for [`ModuleExt::train`] and
    /// [`apply_lora`](super::apply_lora).
    fn children_mut(&mut self) -> Vec<(String, &mut dyn Module)> {
        Vec::new()
    }

    /// Layers that behave differently while training override this; the rest pass it on.
    fn set_training(&mut self, training: bool) {
        for (_, child) in self.children_mut() {
            child.set_training(training);
        }
    }

    /// The generator that a layer draws from while training, such as that of dropout, so that a
    /// resumed run draws the same numbers: see [`ModuleExt::rng_states`].
    fn rng(&self) -> Option<&Mutex<Rng>> {
        None
    }

    /// The name of the layer in a summary: by default that of its type.
    fn kind(&self) -> String {
        let full = std::any::type_name::<Self>();
        let name = full.split('<').next().unwrap_or(full);
        name.rsplit("::").next().unwrap_or(name).to_string()
    }

    /// Settings worth printing in a summary, such as `p=0.1`.
    fn settings(&self) -> String {
        String::new()
    }

    /// The layer as something a LoRA adapter can be added to, if it is.
    fn lora_slot(&mut self) -> Option<&mut dyn LoraTarget> {
        None
    }

    /// Calls `f` with every weight of this layer that takes an adapter, not those of its submodules, and its name in
    /// [`Module::params`]. A layer with a single `weight` gives [`Module::lora_slot`] instead.
    fn lora_slots(&mut self, f: &mut dyn FnMut(&str, &mut dyn LoraTarget)) {
        if let Some(slot) = self.lora_slot() {
            f("weight", slot);
        }
    }

    /// Maps a wrapped LoRA weight to the parameter exposed by this module.
    fn lora_parameter_aliases(&self) -> Vec<(Param, Param)> {
        Vec::new()
    }

    /// Whether LoRA may quantize weights in this module and its descendants.
    fn lora_quantization_supported(&self) -> bool {
        true
    }

    /// Whether LoRA adapters in this module and its descendants may be merged in place.
    fn lora_merge_supported(&self) -> bool {
        true
    }
}

/// A field of a layer in [`submodules!`](crate::submodules): a parameter, a module, an `Option` of either, or a `Vec`
/// of modules.
pub trait Submodule {
    /// Adds the parameters to `out`, with `name` in front of theirs.
    fn named_params(&self, name: &str, out: &mut Vec<(String, Param)>);
    /// Adds the modules to `out`, called `name` or, in a list, `name.0`, `name.1`...
    fn named_children<'a>(&'a self, name: &str, out: &mut Vec<(String, &'a dyn Module)>);
    /// The same, to change them.
    fn named_children_mut<'a>(
        &'a mut self,
        name: &str,
        out: &mut Vec<(String, &'a mut dyn Module)>,
    );
}

impl<M: Module> Submodule for M {
    fn named_params(&self, name: &str, out: &mut Vec<(String, Param)>) {
        out.extend(scoped(name, self));
    }
    fn named_children<'a>(&'a self, name: &str, out: &mut Vec<(String, &'a dyn Module)>) {
        out.push((name.to_string(), self));
    }
    fn named_children_mut<'a>(
        &'a mut self,
        name: &str,
        out: &mut Vec<(String, &'a mut dyn Module)>,
    ) {
        out.push((name.to_string(), self));
    }
}

impl<M: Module> Submodule for Vec<M> {
    fn named_params(&self, name: &str, out: &mut Vec<(String, Param)>) {
        for (i, m) in self.iter().enumerate() {
            out.extend(scoped(format_args!("{name}.{i}"), m));
        }
    }
    fn named_children<'a>(&'a self, name: &str, out: &mut Vec<(String, &'a dyn Module)>) {
        for (i, m) in self.iter().enumerate() {
            out.push((format!("{name}.{i}"), m));
        }
    }
    fn named_children_mut<'a>(
        &'a mut self,
        name: &str,
        out: &mut Vec<(String, &'a mut dyn Module)>,
    ) {
        for (i, m) in self.iter_mut().enumerate() {
            out.push((format!("{name}.{i}"), m));
        }
    }
}

impl<M: Module> Submodule for Option<M> {
    fn named_params(&self, name: &str, out: &mut Vec<(String, Param)>) {
        if let Some(m) = self {
            m.named_params(name, out);
        }
    }
    fn named_children<'a>(&'a self, name: &str, out: &mut Vec<(String, &'a dyn Module)>) {
        if let Some(m) = self {
            m.named_children(name, out);
        }
    }
    fn named_children_mut<'a>(
        &'a mut self,
        name: &str,
        out: &mut Vec<(String, &'a mut dyn Module)>,
    ) {
        if let Some(m) = self {
            m.named_children_mut(name, out);
        }
    }
}

impl Submodule for Param {
    fn named_params(&self, name: &str, out: &mut Vec<(String, Param)>) {
        out.push((name.to_string(), self.clone()));
    }
    fn named_children<'a>(&'a self, _: &str, _: &mut Vec<(String, &'a dyn Module)>) {}
    fn named_children_mut<'a>(&'a mut self, _: &str, _: &mut Vec<(String, &'a mut dyn Module)>) {}
}

impl Submodule for Option<Param> {
    fn named_params(&self, name: &str, out: &mut Vec<(String, Param)>) {
        out.extend(self.iter().map(|p| (name.to_string(), p.clone())));
    }
    fn named_children<'a>(&'a self, _: &str, _: &mut Vec<(String, &'a dyn Module)>) {}
    fn named_children_mut<'a>(&'a mut self, _: &str, _: &mut Vec<(String, &'a mut dyn Module)>) {}
}

/// Writes [`Module::params`](crate::nn::Module::params), `children` and `children_mut` from the
/// names of the fields, inside an `impl Module`. See [`crate::nn`] for an example.
#[macro_export]
macro_rules! submodules {
    ($($field:ident),+ $(,)?) => {
        fn params(&self) -> Vec<(String, $crate::nn::Param)> {
            let mut out = Vec::new();
            $($crate::nn::Submodule::named_params(&self.$field, stringify!($field), &mut out);)+
            out
        }
        fn children(&self) -> Vec<(String, &dyn $crate::nn::Module)> {
            let mut out = Vec::new();
            $($crate::nn::Submodule::named_children(&self.$field, stringify!($field), &mut out);)+
            out
        }
        fn children_mut(&mut self) -> Vec<(String, &mut dyn $crate::nn::Module)> {
            let mut out = Vec::new();
            $($crate::nn::Submodule::named_children_mut(
                &mut self.$field,
                stringify!($field),
                &mut out,
            );)+
            out
        }
    };
}

/// Prefixes the parameter names of a submodule.
pub fn scoped(name: impl std::fmt::Display, m: &dyn Module) -> Vec<(String, Param)> {
    m.params()
        .into_iter()
        .map(|(n, p)| (format!("{name}.{n}"), p))
        .collect()
}

fn join(path: &str, name: &str) -> String {
    if path.is_empty() {
        name.to_string()
    } else {
        format!("{path}.{name}")
    }
}

fn walk(m: &dyn Module, path: &str, f: &mut dyn FnMut(&str, &dyn Module)) {
    f(path, m);
    for (name, child) in m.children() {
        walk(child, &join(path, &name), f);
    }
}

fn print(m: &dyn Module, name: &str, depth: usize, out: &mut String) {
    use std::fmt::Write;
    let children = m.children();
    let indent = "  ".repeat(depth);
    let settings = m.settings();
    let count: usize = m
        .params()
        .iter()
        .map(|(_, p)| p.shape().iter().product::<usize>())
        .sum();
    let label = if name.is_empty() {
        String::new()
    } else {
        format!("{name}: ")
    };
    let _ = write!(out, "{indent}{label}{}", m.kind());
    if !settings.is_empty() {
        let _ = write!(out, "({settings})");
    }
    let _ = writeln!(out, " [{count}]");
    for (name, child) in children {
        print(child, &name, depth + 1, out);
    }
}

/// What every [`Module`] can do.
pub trait ModuleExt: Module {
    /// Calls `f` on this module (with an empty path) and on every one below it, parents first.
    fn visit(&self, f: &mut dyn FnMut(&str, &dyn Module));
    /// The tree of layers, their settings and the number of parameter values of each.
    fn summary(&self) -> String;
    /// Parameter values, counting a shared parameter once. Running statistics count too.
    fn num_params(&self) -> usize;
    /// The devices its parameters are on.
    fn devices(&self) -> Vec<Device>;
    /// Moves every parameter. The state of an optimizer follows it in the next step.
    fn to_device(&self, device: &Device);
    /// Copies the values of the parameters of `other` with the same names, from whatever device.
    /// Panics if `other` lacks one.
    fn copy_params_from(&self, other: &dyn Module);
    /// With `false`, no parameter of `group` gets a gradient: see [`Param::set_require_grad`].
    fn set_require_grad_group(&self, group: &ParamGroup, require_grad: bool);
    /// [`ModuleExt::set_require_grad_group`] of all the parameters.
    fn set_require_grad(&self, require_grad: bool) {
        self.set_require_grad_group(&ParamGroup::all(), require_grad);
    }
    /// Stops training every parameter. They cost nothing in the backward pass.
    fn freeze(&self) {
        self.set_require_grad(false);
    }
    /// Trains every parameter again.
    fn unfreeze(&self) {
        self.set_require_grad(true);
    }
    /// Stops training the parameters of `group`.
    fn freeze_group(&self, group: &ParamGroup) {
        self.set_require_grad_group(group, false);
    }
    /// Trains the parameters of `group` again.
    fn unfreeze_group(&self, group: &ParamGroup) {
        self.set_require_grad_group(group, true);
    }
    /// The state of the generator of every layer that has one, with the path of the layer. With the
    /// parameters it is all that a model carries from one step to the next, so a checkpoint of a
    /// model with dropout needs it.
    fn rng_states(&self) -> Vec<(String, u64)>;
    /// Restores [`ModuleExt::rng_states`]. Fails, changing nothing, if the layers are not the same.
    fn set_rng_states(&self, states: &[(String, u64)]) -> Result<()>;
    /// Dropout, noise and batch statistics as while training.
    fn train(&mut self) {
        self.set_training(true);
    }
    /// The opposite of [`ModuleExt::train`].
    fn eval(&mut self) {
        self.set_training(false);
    }
}

impl<M: Module> ModuleExt for M {
    fn visit(&self, f: &mut dyn FnMut(&str, &dyn Module)) {
        walk(self, "", f);
    }
    fn summary(&self) -> String {
        let mut out = String::new();
        print(self, "", 0, &mut out);
        out
    }
    fn num_params(&self) -> usize {
        let mut seen: Vec<Param> = Vec::new();
        let mut count = 0;
        for (_, p) in self.params() {
            if !seen.iter().any(|q| q.same(&p)) {
                count += p.shape().iter().product::<usize>();
                seen.push(p);
            }
        }
        count
    }
    fn devices(&self) -> Vec<Device> {
        let mut out: Vec<Device> = Vec::new();
        for (_, p) in self.params() {
            let t = p.get();
            if !out.iter().any(|d| Arc::ptr_eq(&d.0, &t.device().0)) {
                out.push(t.device().clone());
            }
        }
        out
    }
    fn to_device(&self, device: &Device) {
        for (_, p) in self.params() {
            p.to_device(device);
        }
    }
    fn copy_params_from(&self, other: &dyn Module) {
        let from: std::collections::HashMap<String, Param> = other.params().into_iter().collect();
        for (name, p) in self.params() {
            let q = from
                .get(&name)
                .unwrap_or_else(|| panic!("no parameter {name} to copy from"));
            p.replace(&q.get().to_device(p.get().device()));
        }
    }
    fn rng_states(&self) -> Vec<(String, u64)> {
        let mut out = Vec::new();
        self.visit(&mut |path, m| {
            if let Some(rng) = m.rng() {
                let state = rng.lock().unwrap_or_else(PoisonError::into_inner).state();
                out.push((path.to_string(), state));
            }
        });
        out
    }
    fn set_rng_states(&self, states: &[(String, u64)]) -> Result<()> {
        let own = self.rng_states();
        if !own.iter().map(|s| &s.0).eq(states.iter().map(|s| &s.0)) {
            return Err(Error::Format(format!(
                "generators of the layers {:?}, but the model has {:?}",
                states.iter().map(|s| &s.0).collect::<Vec<_>>(),
                own.iter().map(|s| &s.0).collect::<Vec<_>>()
            )));
        }
        let mut states = states.iter();
        self.visit(&mut |_, m| {
            if let Some(rng) = m.rng() {
                let state = states.next().unwrap().1;
                *rng.lock().unwrap_or_else(PoisonError::into_inner) = Rng::new(state);
            }
        });
        Ok(())
    }
    fn set_require_grad_group(&self, group: &ParamGroup, require_grad: bool) {
        for (_, p) in group.select(&self.params()) {
            p.set_require_grad(require_grad);
        }
    }
}

type Rebuild = Arc<dyn Fn(&[Tensor]) -> Tensor + Send + Sync>;

struct Entry {
    /// The parameter of the model that is now computed.
    target: Param,
    name: String,
    sources: Vec<(String, Param)>,
    rebuild: Rebuild,
}

/// What replaces one weight: the new trainable tensors with their names, and the function that
/// makes the weight from them (in that order).
pub struct Reparameterization {
    /// The new tensors with their names, which the optimizer sees instead of the weight.
    pub sources: Vec<(String, Tensor)>,
    /// The weight from those tensors, in their order.
    pub rebuild: Rebuild,
}

impl Reparameterization {
    /// `rebuild` runs every time the weight is read, so its gradients reach `sources`.
    pub fn new(
        sources: Vec<(&str, Tensor)>,
        rebuild: impl Fn(&[Tensor]) -> Tensor + Send + Sync + 'static,
    ) -> Reparameterization {
        Reparameterization {
            sources: sources
                .into_iter()
                .map(|(n, t)| (n.to_string(), t))
                .collect(),
            rebuild: Arc::new(rebuild),
        }
    }
}

/// A model whose chosen parameters are computed from others before every forward pass, as
/// PyTorch's parametrizations: weight normalization, a symmetric or masked weight and so on. An
/// optimizer trains [`Module::params`] of this wrapper, which lists `name.source` in place of
/// `name`.
pub struct Reparameterized<M: Module> {
    inner: M,
    entries: Vec<Entry>,
}

impl<M: Module> Reparameterized<M> {
    /// Calls `f` with the value of each float parameter of `group` for its replacement.
    pub fn new(
        inner: M,
        group: &ParamGroup,
        mut f: impl FnMut(&Tensor) -> Reparameterization,
    ) -> Reparameterized<M> {
        let entries = group
            .select(&inner.params())
            .into_iter()
            .filter(|(_, p)| p.get().dtype().is_float())
            .map(|(name, target)| {
                let new = f(&target.get().detach());
                Entry {
                    sources: new
                        .sources
                        .into_iter()
                        .map(|(n, t)| (n, Param::new(&t)))
                        .collect(),
                    target,
                    name,
                    rebuild: new.rebuild,
                }
            })
            .collect();
        let new = Reparameterized { inner, entries };
        new.apply();
        new
    }

    /// Writes the computed weights into the model, keeping their history.
    fn apply(&self) {
        for e in &self.entries {
            let sources: Vec<Tensor> = e.sources.iter().map(|(_, p)| p.get()).collect();
            e.target.assign((e.rebuild)(&sources));
        }
    }

    /// The model alone, its weights set to what they compute to now.
    pub fn into_inner(self) -> M {
        self.apply();
        for e in &self.entries {
            e.target.replace(&e.target.get());
        }
        self.inner
    }
}

impl<M: Module> Module for Reparameterized<M> {
    fn forward(&self, x: &Tensor) -> Tensor {
        let _layer = crate::profile::layer(self);
        self.apply();
        self.inner.forward(x)
    }
    fn params(&self) -> Vec<(String, Param)> {
        let mut out = Vec::new();
        for (name, p) in self.inner.params() {
            match self.entries.iter().find(|e| e.name == name) {
                Some(e) => out.extend(
                    e.sources
                        .iter()
                        .map(|(n, p)| (format!("{name}.{n}"), p.clone())),
                ),
                None => out.push((name, p)),
            }
        }
        out
    }
    fn children(&self) -> Vec<(String, &dyn Module)> {
        vec![("inner".to_string(), &self.inner)]
    }
    fn set_training(&mut self, training: bool) {
        self.inner.set_training(training);
    }
}
