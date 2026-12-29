//! Optimizer-state sharding between processes.

use super::Group;
use crate::nn::Param;
use crate::optim::ParameterWiseOptimizer;
use crate::{DType, Device, Error, Grads, Result, Tensor};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

const META: &str = "__forja_shard";
const STATE_META: &str = "__forja_shard_entries";
const OPTIM: &str = "optimizer.";

fn invalid(message: impl Into<String>) -> Error {
    Error::Format(message.into())
}

/// ZeRO stage 1: each process updates a subset of whole parameters and owns only their optimizer
/// state. Gradients and model parameters remain replicated. A single parameter is never split.
/// It is for loops by hand: `Learner::shard_optimizer` of `forja-train` does the same there.
///
/// Construct and call `step` collectively in the same order on every process, with identical
/// model layouts and optimizer configuration. Models must be synchronized first. Learning rates
/// are checked between processes, but other optimizer settings must be kept identical by the caller.
/// Changing parameter shapes, types or frozen status requires constructing a new instance.
/// [`Group::reduce`] combines local mean gradients using `samples`, so its loss-scaling rules
/// apply. In particular, see [`crate::nn::SyncBatchNorm`] for uneven batches.
///
/// Save `local_state` separately for every rank together with the replicated model, optimizer
/// configuration, and any training/RNG state. Restore each rank's own state collectively using
/// `load_local_state`; changing the process count, parameter layout or optimizer type is rejected.
/// A communication failure during `step` can leave parameters partially updated: discard the
/// optimizer and group and resume all processes from a checkpoint.
pub struct ShardedOptimizer<O> {
    group: Arc<Group>,
    params: Vec<(String, Param)>,
    owners: Vec<usize>,
    layout: Vec<u8>,
    optimizer: O,
    failed: bool,
}

fn layout(params: &[(String, Param)]) -> Vec<u8> {
    let entries: Vec<_> = params
        .iter()
        .map(|(name, p)| {
            let t = p.get();
            (
                name,
                t.shape().to_vec(),
                format!("{:?}", t.dtype()),
                p.requires_grad(),
                p.quantized().is_some(),
            )
        })
        .collect();
    serde_json::to_vec(&entries).expect("serializing a parameter layout")
}

fn state_layout(state: &BTreeMap<String, Tensor>) -> Vec<u8> {
    let entries: Vec<_> = state
        .iter()
        .map(|(name, t)| (name, t.shape().to_vec(), format!("{:?}", t.dtype())))
        .collect();
    serde_json::to_vec(&entries).expect("serializing optimizer state layout")
}

fn validate(params: &[(String, Param)]) -> Result<()> {
    let mut names = BTreeSet::new();
    for (i, (name, param)) in params.iter().enumerate() {
        if !names.insert(name) {
            return Err(invalid(format!("duplicate parameter name {name}")));
        }
        if params[..i].iter().any(|(_, other)| param.same(other)) {
            return Err(invalid(format!(
                "parameter {name} is listed more than once"
            )));
        }
        if param.quantized().is_some() || param.get().dtype().is_quantized() {
            return Err(invalid(format!(
                "quantized parameter {name} is not supported"
            )));
        }
    }
    Ok(())
}

impl Group {
    /// The process that takes the optimizer step of each parameter when they are shared out whole,
    /// about as many elements each: the same answer in all of them, which have to call it together.
    /// An error if their parameters differ, or if one is quantized or listed twice.
    pub fn share_out(&self, params: &[(String, Param)]) -> Result<Vec<usize>> {
        let valid = validate(params);
        if self.any(valid.is_err())? {
            return Err(valid
                .err()
                .unwrap_or_else(|| invalid("another process has invalid parameters")));
        }
        let layout = layout(params);
        if self.gather_bytes(&layout)?.iter().any(|l| l != &layout) {
            return Err(invalid("parameter layouts differ between processes"));
        }
        let mut order: Vec<usize> = (0..params.len()).collect();
        order.sort_by_key(|&i| std::cmp::Reverse(params[i].1.get().len()));
        let mut loads = vec![0usize; self.size()];
        let mut owners = vec![0; params.len()];
        for i in order {
            let owner = (0..loads.len())
                .min_by_key(|&r| loads[r])
                .expect("a process");
            owners[i] = owner;
            loads[owner] = loads[owner]
                .checked_add(params[i].1.get().len())
                .expect("parameter count overflow");
        }
        Ok(owners)
    }
}

impl<O: ParameterWiseOptimizer> ShardedOptimizer<O> {
    /// `make` is called once per process with its parameters, including an empty list if needed.
    pub fn new(
        group: Arc<Group>,
        params: Vec<(String, Param)>,
        make: impl FnOnce(Vec<(String, Param)>) -> O,
    ) -> Result<Self> {
        let owners = group.share_out(&params)?;
        let kind = std::any::type_name::<O>().as_bytes();
        if group.gather_bytes(kind)?.iter().any(|k| k != kind) {
            return Err(invalid("optimizer types differ between processes"));
        }
        let layout = layout(&params);
        let own = params
            .iter()
            .zip(&owners)
            .filter(|(_, owner)| **owner == group.rank())
            .map(|(param, _)| param.clone())
            .collect();
        let made = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| make(own)));
        let optimizer = match made {
            Ok(optimizer) => optimizer,
            Err(panic) => {
                group.abandon();
                std::panic::resume_unwind(panic);
            }
        };
        Ok(Self {
            group,
            params,
            owners,
            layout,
            optimizer,
            failed: false,
        })
    }

    /// The process that owns each parameter, in the order supplied to `new`.
    pub fn owners(&self) -> &[usize] {
        &self.owners
    }

    /// The optimizer for this rank's parameters.
    pub fn local_optimizer(&self) -> &O {
        &self.optimizer
    }

    /// Changes the rate on this rank. Every rank must set the same rates before `step`.
    pub fn set_lr(&mut self, lr: f32) {
        self.optimizer.set_lr(lr);
    }

    /// Changes the rates on this rank. Every rank must set the same rates before `step`.
    pub fn set_rates(&mut self, rates: &[f32]) {
        self.optimizer.set_rates(rates);
    }

    fn ready(&self) -> Result<()> {
        if self.failed {
            Err(invalid(
                "sharded optimizer cannot be used after a communication failure",
            ))
        } else {
            Ok(())
        }
    }

    fn metadata(&self) -> Vec<u8> {
        serde_json::to_vec(&(
            1u32,
            self.group.size(),
            self.group.rank(),
            std::any::type_name::<O>(),
            &self.layout,
        ))
        .expect("serializing optimizer shard metadata")
    }

    fn check_layout(&mut self) -> Result<()> {
        let current = layout(&self.params);
        let rates: Vec<_> = self
            .optimizer
            .rates()
            .into_iter()
            .map(f32::to_bits)
            .collect();
        let check = serde_json::to_vec(&(&current, &rates)).expect("serializing optimizer layout");
        let checks = match self.group.gather_bytes(&check) {
            Ok(checks) => checks,
            Err(error) => {
                self.failed = true;
                return Err(error);
            }
        };
        if current != self.layout || checks.iter().any(|other| other != &check) {
            return Err(invalid(
                "parameter layout or learning rates changed inconsistently",
            ));
        }
        Ok(())
    }

    /// This rank's checkpoint state. The map can be serialized with [`crate::io::to_bytes`].
    pub fn local_state(&self) -> Result<BTreeMap<String, Tensor>> {
        self.ready()?;
        if layout(&self.params) != self.layout {
            return Err(invalid("parameter layout changed"));
        }
        let local = self.optimizer.state();
        let entries = state_layout(&local);
        let mut state: BTreeMap<_, _> = local
            .into_iter()
            .map(|(name, value)| (format!("{OPTIM}{name}"), value))
            .collect();
        let meta = self.metadata();
        state.insert(
            META.into(),
            Tensor::from_bytes(&meta, &[meta.len()], DType::U8, &Device::cpu()),
        );
        state.insert(
            STATE_META.into(),
            Tensor::from_bytes(&entries, &[entries.len()], DType::U8, &Device::cpu()),
        );
        Ok(state)
    }

    /// Restores every rank's shard together. On invalid state, successful local restores are
    /// rolled back. Optimizer settings such as learning rate and momentum are supplied by `make`.
    pub fn load_local_state(&mut self, state: &BTreeMap<String, Tensor>) -> Result<()> {
        self.ready()?;
        self.check_layout()?;
        let old = self.optimizer.state();
        let result = (|| {
            let meta = state
                .get(META)
                .ok_or_else(|| invalid("missing optimizer shard metadata"))?;
            if meta.dtype() != DType::U8
                || meta.shape() != [self.metadata().len()]
                || meta.to_bytes() != self.metadata()
            {
                return Err(invalid(
                    "optimizer shard belongs to a different rank, layout or optimizer",
                ));
            }
            let mut local = BTreeMap::new();
            for (key, tensor) in state {
                if key == META || key == STATE_META {
                    continue;
                }
                let name = key
                    .strip_prefix(OPTIM)
                    .ok_or_else(|| invalid(format!("unknown optimizer shard entry {key}")))?;
                local.insert(name.to_string(), tensor.clone());
            }
            let entries = state
                .get(STATE_META)
                .ok_or_else(|| invalid("missing optimizer shard entry list"))?;
            if entries.dtype() != DType::U8
                || entries.rank() != 1
                || entries.to_bytes() != state_layout(&local)
            {
                return Err(invalid(
                    "optimizer shard entries do not match their metadata",
                ));
            }
            self.optimizer.load_state(&local)
        })();
        let consensus = self.group.sum(&[u64::from(result.is_err())]);
        let rollback = result.is_ok() && !matches!(&consensus, Ok(v) if v[0] == 0);
        if rollback && let Err(error) = self.optimizer.load_state(&old) {
            self.failed = true;
            return Err(invalid(format!(
                "could not roll back optimizer state: {error}"
            )));
        }
        match consensus {
            Err(error) => {
                self.failed = true;
                Err(error)
            }
            Ok(failures) if failures[0] > 0 => Err(result
                .err()
                .unwrap_or_else(|| invalid("another process rejected its optimizer shard"))),
            Ok(_) => result,
        }
    }

    /// Reduces gradients, updates each owner's parameters, then broadcasts those parameters.
    /// Returns the total number of samples.
    pub fn step(&mut self, grads: &mut Grads, samples: usize) -> Result<usize> {
        self.ready()?;
        self.check_layout()?;
        if self.group.size() == 1 && samples == 0 {
            return Err(invalid("a batch without samples in any process"));
        }
        self.failed = true;
        let leaves: Vec<Tensor> = self.params.iter().map(|(_, p)| p.get()).collect();
        let mut flags = vec![samples as u64];
        flags.extend(
            leaves
                .iter()
                .map(|p| u64::from(samples > 0 && grads.get(p).is_some())),
        );
        let totals = self.group.sum(&flags)?;
        if totals[0] == 0 {
            self.failed = false;
            return Err(invalid("a batch without samples in any process"));
        }
        let touched: Vec<bool> = totals[1..].iter().map(|&n| n > 0).collect();
        for (leaf, &updated) in leaves.iter().zip(&touched) {
            if !updated {
                grads.remove(leaf);
            }
        }
        let total = self.group.reduce(&self.params, grads, samples)?;
        let result =
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| self.optimizer.step(grads)));
        if let Err(panic) = result {
            self.group.abandon();
            std::panic::resume_unwind(panic);
        }
        for (((_, param), &owner), &updated) in self.params.iter().zip(&self.owners).zip(&touched) {
            if updated {
                let value = self.group.broadcast(&param.get(), owner)?;
                if self.group.rank() != owner {
                    param.set(&value);
                }
            }
        }
        self.failed = false;
        Ok(total)
    }
}
