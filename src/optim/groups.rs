//! Parameter groups: a different optimizer, rate or decay for each part of a model.

use std::prelude::v1::*;
use super::Optimizer;
use crate::nn::{Param, ParamGroup};
use crate::{Error, Grads, Result, Tensor};
use std::collections::BTreeMap;

/// Several optimizers over disjoint parts of a model, stepped together: PyTorch's parameter
/// groups and Burn's `ModuleOptimizer::with_group`. Each can be of any kind, with its own rate
/// and decay (Muon for the matrices and AdamW for the rest, no decay for biases and norms).
///
/// ```
/// use forja::nn::{Linear, Module, ParamGroup};
/// use forja::optim::{AdamW, Groups, Optimizer};
/// use forja::{Device, Rng};
/// let layer = Linear::new(4, 2, true, &mut Rng::new(0), &Device::cpu());
/// let mut opt = Groups::split(layer.params())
///     .group(ParamGroup::all(), |p| AdamW::new(p, 1e-3, 0.1))
///     .group(ParamGroup::glob("*bias"), |p| AdamW::new(p, 1e-3, 0.0))
///     .build();
/// assert_eq!(opt.len(), 2);
/// opt.group_mut(1).set_lr(1e-4);
/// ```
pub struct Groups {
    groups: Vec<Group>,
}

struct Group {
    names: Vec<String>,
    optimizer: Box<dyn Optimizer>,
}

type Make = Box<dyn FnOnce(Vec<(String, Param)>) -> Box<dyn Optimizer>>;

/// Collects the groups of a [`Groups`]; see [`Groups::split`].
pub struct GroupsBuilder {
    params: Vec<(String, Param)>,
    groups: Vec<(ParamGroup, Make)>,
}

impl GroupsBuilder {
    /// Adds a group made by `make` from the parameters that `group` matches. A parameter that
    /// several groups match belongs to the last of them.
    pub fn group<O: Optimizer + 'static>(
        mut self,
        group: ParamGroup,
        make: impl FnOnce(Vec<(String, Param)>) -> O + 'static,
    ) -> GroupsBuilder {
        let make: Make = Box::new(move |p| Box::new(make(p)));
        self.groups.push((group, make));
        self
    }

    /// Panics if a parameter is in no group: leave frozen parameters out of the list given to
    /// [`Groups::split`] instead.
    pub fn build(self) -> Groups {
        let mut members = vec![Vec::new(); self.groups.len()];
        for (name, p) in self.params {
            let last = self.groups.iter().rposition(|(g, _)| g.matches(&name, &p));
            let Some(i) = last else {
                panic!("parameter {name} is in no group")
            };
            members[i].push((name, p));
        }
        let groups = self.groups.into_iter().zip(members);
        let groups = groups.map(|((_, make), params)| Group {
            names: params.iter().map(|(n, _)| n.clone()).collect(),
            optimizer: make(params),
        });
        Groups {
            groups: groups.collect(),
        }
    }
}

impl Groups {
    /// Starts to share out the parameters of a model between optimizers.
    pub fn split(params: Vec<(String, Param)>) -> GroupsBuilder {
        GroupsBuilder {
            params,
            groups: Vec::new(),
        }
    }
    /// How many groups there are.
    pub fn len(&self) -> usize {
        self.groups.len()
    }
    /// Whether there are no groups.
    pub fn is_empty(&self) -> bool {
        self.groups.is_empty()
    }
    /// The optimizer of group `i`, in the order they were added: to give it its own schedule.
    pub fn group(&self, i: usize) -> &dyn Optimizer {
        self.groups[i].optimizer.as_ref()
    }
    /// The same, to change it.
    pub fn group_mut(&mut self, i: usize) -> &mut dyn Optimizer {
        self.groups[i].optimizer.as_mut()
    }
    /// The names of the parameters in group `i`.
    pub fn names(&self, i: usize) -> &[String] {
        &self.groups[i].names
    }

    /// Group `i`'s key for a key of its optimizer: parameter keys stay, others get `groups.{i}.`.
    fn outer_key(&self, i: usize, key: &str) -> String {
        match self.owner_name(i, key) {
            Some(_) => key.to_string(),
            None => format!("groups.{i}.{key}"),
        }
    }

    /// The longest parameter name of group `i` that `key` starts with, followed by a dot.
    fn owner_name(&self, i: usize, key: &str) -> Option<usize> {
        let names = self.groups[i].names.iter();
        let owners = names.filter(|n| {
            key.strip_prefix(n.as_str())
                .is_some_and(|r| r.starts_with('.'))
        });
        owners.map(|n| n.len()).max()
    }
}

impl Optimizer for Groups {
    fn step(&mut self, grads: &Grads) {
        for g in &mut self.groups {
            g.optimizer.step(grads);
        }
    }
    /// The rate of the first group.
    fn lr(&self) -> f32 {
        self.groups.first().map_or(0.0, |g| g.optimizer.lr())
    }
    /// Sets the same rate in every group; [`Groups::group_mut`] sets one.
    fn set_lr(&mut self, lr: f32) {
        for g in &mut self.groups {
            g.optimizer.set_lr(lr);
        }
    }
    fn rates(&self) -> Vec<f32> {
        self.groups.iter().flat_map(|g| g.optimizer.rates()).collect()
    }
    fn set_rates(&mut self, mut rates: &[f32]) {
        for g in &mut self.groups {
            let (own, rest) = rates.split_at(g.optimizer.rates().len());
            g.optimizer.set_rates(own);
            rates = rest;
        }
        assert!(rates.is_empty(), "{} rates too many", rates.len());
    }
    /// Every group's state. Keys of a group's optimizer that are not about one parameter get
    /// `groups.{i}.` in front.
    fn state(&self) -> BTreeMap<String, Tensor> {
        let mut out = BTreeMap::new();
        for (i, g) in self.groups.iter().enumerate() {
            for (k, t) in g.optimizer.state() {
                out.insert(self.outer_key(i, &k), t);
            }
        }
        out
    }
    fn load_state(&mut self, state: &BTreeMap<String, Tensor>) -> Result<()> {
        let mut parts = vec![BTreeMap::new(); self.groups.len()];
        for (k, t) in state {
            let own = (0..self.groups.len()).find_map(|i| {
                let inner = k.strip_prefix(&format!("groups.{i}."));
                inner.map(|inner| (i, inner.to_string()))
            });
            let by_name = || {
                let owners =
                    (0..self.groups.len()).filter_map(|i| Some((self.owner_name(i, k)?, i)));
                owners.max().map(|(_, i)| (i, k.clone()))
            };
            let Some((i, key)) = own.or_else(by_name) else {
                return Err(Error::Format(format!(
                    "optimizer state has unknown tensor {k}"
                )));
            };
            parts[i].insert(key, t.clone());
        }
        // Nothing may change on an error, so groups already loaded go back to what they had.
        let before: Vec<_> = self.groups.iter().map(|g| g.optimizer.state()).collect();
        for i in 0..self.groups.len() {
            if let Err(e) = self.groups[i].optimizer.load_state(&parts[i]) {
                for (g, old) in self.groups[..i].iter_mut().zip(&before) {
                    g.optimizer
                        .load_state(old)
                        .expect("restoring a state it gave");
                }
                return Err(e);
            }
        }
        Ok(())
    }
}
