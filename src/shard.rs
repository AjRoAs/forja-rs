//! Tensors split over several devices (tensor parallelism), for layers that do not fit in one, or
//! that several compute sooner.
//!
//! [`Device::sharded`] makes one device of several. Models, gradients and optimizers run on it as
//! on any other: a tensor made there is whole on every member, and [`Tensor::shard`] or
//! [`Param::shard`] splits it. An operation on split tensors runs on every member with its part.
//! Where that is not enough, the members first exchange what they lack: the result is right in any
//! case, and [`Device::exchanged`] tells what it cost.
//!
//! ```
//! use forja::nn::{Linear, Module};
//! use forja::{Device, Rng, Sharding, Tensor};
//! # fn main() -> forja::Result<()> {
//! // Here the CPU twice; usually `[Device::open("cuda:0")?, Device::open("cuda:1")?]`.
//! let both = Device::sharded(&[Device::cpu(), Device::cpu()])?;
//! let mut rng = Rng::new(0);
//! let up = Linear::new(8, 32, true, &mut rng, &both);
//! let down = Linear::new(32, 8, false, &mut rng, &both);
//! // A weight is `[outputs, inputs]`: the first layer splits what it gives, and the second what it
//! // takes, so nothing is exchanged between them.
//! up.weight.shard(Sharding::Split { axis: 0 })?;
//! up.bias.as_ref().unwrap().shard(Sharding::Split { axis: 0 })?;
//! down.weight.shard(Sharding::Split { axis: 1 })?;
//!
//! let x = Tensor::randn(&[4, 8], &mut rng, &both);
//! let y = down.forward(&up.forward(&x).relu());
//! assert_eq!(y.sharding(), Some(Sharding::Sum));
//! let grads = y.square().mean().backward();
//! let weight = grads.get(&up.weight.get()).unwrap();
//! assert_eq!(weight.sharding(), Some(Sharding::Split { axis: 0 }));
//! # Ok(())
//! # }
//! ```
//!
//! What stays split: operations by elements, products, reductions, softmax and normalization along
//! other axes, permutations, slices and padding along others, tables of embeddings by columns,
//! `conv2d` and pooling by images or by channels, attention by heads, and optimizers, which keep
//! the split of each parameter. The rest gathers.
//!
//! The members may be of different kinds, but then every exchange goes through the host, and what
//! each one computes whole may differ in the last digits.

use crate::backend::shard::{Cut, Exchanged, Layout, Shard};
use crate::collective::piece;
use crate::nn::Param;
use crate::{DType, Device, Error, Result, Tensor, no_grad};
use std::sync::atomic::Ordering;

/// How a tensor lies on a [`Device::sharded`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Sharding {
    /// Every member has all of it.
    Whole,
    /// Member `i` has the [`piece`](fn@crate::collective::piece) `i` of `axis`.
    Split {
        /// The axis that is cut.
        axis: usize,
    },
    /// Cut into `groups` pieces, each for as many neighbouring members: two heads of keys for four
    /// members, say.
    Shared {
        /// The axis that is cut.
        axis: usize,
        /// How many pieces there are.
        groups: usize,
    },
    /// Each member has a term of a sum that has not been needed yet. Only operations give it.
    Sum,
}

fn bad(why: String) -> Error {
    Error::Device(why)
}

/// The bytes that `len` elements in a row take, if they are whole.
fn row_bytes(dtype: DType, len: usize) -> Option<usize> {
    let (elements, bytes) = dtype.block();
    len.is_multiple_of(elements).then(|| len / elements * bytes)
}

impl Sharding {
    /// The layout of a buffer, for a tensor on `members` devices.
    fn layout(self, shape: &[usize], dtype: DType, members: usize) -> Result<Layout> {
        let (axis, groups) = match self {
            Sharding::Whole => return Ok(Layout::Whole),
            Sharding::Sum if dtype == DType::F32 => return Ok(Layout::Sum),
            Sharding::Sum => return Err(bad(format!("a sum of {dtype:?} parts: only of F32"))),
            Sharding::Split { axis } => (axis, members),
            Sharding::Shared { axis, groups } => (axis, groups),
        };
        let len = *shape
            .get(axis)
            .ok_or_else(|| bad(format!("shape {shape:?} has no axis {axis} to split")))?;
        if groups == 0 || !members.is_multiple_of(groups) || len < groups {
            return Err(bad(format!(
                "cannot cut axis {axis} of {shape:?} into {groups} pieces for {members} devices"
            )));
        }
        if groups == 1 {
            return Ok(Layout::Whole);
        }
        let inner: usize = shape[axis + 1..].iter().product();
        // Where a cut falls has to be the start of a word.
        let word = |at: usize| match row_bytes(dtype, at * inner) {
            Some(bytes) if bytes.is_multiple_of(4) => Ok(bytes / 4),
            _ => Err(bad(format!(
                "axis {axis} of {shape:?} {dtype:?} cut at {at}: that is not a whole block or word"
            ))),
        };
        let range = |member: usize| {
            let own = piece(len, groups, member / (members / groups));
            Ok((word(own.start)?, word(own.end)?))
        };
        let ranges = (0..members).map(range).collect::<Result<_>>()?;
        Ok(Layout::Split(Cut {
            row: word(len)?,
            ranges,
        }))
    }
}

impl Device {
    /// One device made of several, for [tensors split over them](crate::shard). A device may be
    /// there twice. Every call makes another one, so keep it: tensors of two do not mix.
    pub fn sharded(members: &[Device]) -> Result<Device> {
        if members.is_empty() {
            return Err(bad("a sharded device needs members".into()));
        }
        if members.iter().any(|m| Shard::of(m).is_some()) {
            return Err(bad(
                "a member of a sharded device cannot be another one".into()
            ));
        }
        Ok(Device(std::sync::Arc::new(Shard::new(members))))
    }

    /// The devices of [`Device::sharded`], in order.
    pub fn members(&self) -> Option<&[Device]> {
        Shard::of(self).map(|s| &s.members[..])
    }

    /// Makes operations fail that need a split tensor whole, instead of gathering it, to find them.
    /// Reading a tensor and adding up a sum are still allowed. Only for [`Device::sharded`]; returns
    /// what it was.
    pub fn refuse_gathers(&self, refuse: bool) -> bool {
        Shard::of(self).is_some_and(|s| s.strict.swap(refuse, Ordering::Relaxed))
    }

    /// What the members have exchanged since the last call, by operation. Empty for other devices.
    pub fn exchanged(&self) -> Vec<Exchanged> {
        let all = Shard::of(self).map(|s| std::mem::take(&mut *crate::failure::lock(&s.exchanged)));
        all.unwrap_or_default()
    }
}

impl Tensor {
    /// The tensor on a [`Device::sharded`], split over its members. Each gets only its part, so the
    /// whole never has to fit in one. From the same device, it changes how it is split. Gradients
    /// cross it.
    pub fn shard(&self, device: &Device, how: Sharding) -> Result<Tensor> {
        let group = Shard::of(device)
            .ok_or_else(|| bad(format!("{} is not made of several", device.name())))?;
        if how == Sharding::Sum {
            return Err(bad("a tensor cannot be turned into a sum".into()));
        }
        let layout = how.layout(self.shape(), self.dtype(), group.members.len())?;
        let words = self.dtype().words(self.len());
        let buf = if self.device() == device {
            group.rearranged("shard", self.buffer(), &layout)
        } else if let Layout::Split(cut) = &layout {
            let rows = Tensor::of_buffer(
                self.device(),
                self.buffer().clone(),
                &[words / cut.row, cut.row],
                DType::I32,
            );
            let own = |(m, r): (&Device, &(usize, usize))| {
                no_grad(|| rows.narrow(1, r.0, r.1 - r.0).to_device(m).buffer().clone())
            };
            let bufs = group.members.iter().zip(&cut.ranges).map(own).collect();
            Shard::wrap(bufs, layout, words)
        } else {
            return Ok(self.to_device(device));
        };
        Ok(self.moved(buf, device))
    }

    /// A tensor of a [`Device::sharded`] from the part of each member, on its device. The first ones
    /// are one longer along a split axis that does not divide.
    pub fn from_shards(parts: &[Tensor], how: Sharding, device: &Device) -> Result<Tensor> {
        let group = Shard::of(device)
            .ok_or_else(|| bad(format!("{} is not made of several", device.name())))?;
        let members = group.members.len();
        if parts.len() != members {
            return Err(bad(format!("{} parts for {members} devices", parts.len())));
        }
        let (dtype, mut shape) = (parts[0].dtype(), parts[0].shape().to_vec());
        let cut = match how {
            Sharding::Split { axis } => Some((axis, members)),
            Sharding::Shared { axis, groups } if groups > 0 && members.is_multiple_of(groups) => {
                Some((axis, groups))
            }
            Sharding::Shared { .. } => return Err(bad(format!("{how:?} over {members} devices"))),
            Sharding::Whole | Sharding::Sum => None,
        };
        if let Some((axis, groups)) = cut {
            let lengths = parts
                .iter()
                .step_by(members / groups)
                .map(|p| p.shape().get(axis));
            shape[axis.min(parts[0].rank().saturating_sub(1))] = lengths
                .sum::<Option<usize>>()
                .ok_or_else(|| bad(format!("shape {:?} has no axis {axis}", parts[0].shape())))?;
        }
        let layout = how.layout(&shape, dtype, members)?;
        for (i, (part, member)) in parts.iter().zip(&group.members).enumerate() {
            let mut own = shape.clone();
            if let Some((axis, groups)) = cut {
                own[axis] = piece(shape[axis], groups, i / (members / groups)).len();
            }
            if part.device() != member || part.dtype() != dtype || part.shape() != own {
                return Err(bad(format!(
                    "part {i} is {part:?}, and has to be {own:?} {dtype:?} on {}",
                    member.name()
                )));
            }
        }
        let bufs = parts.iter().map(|p| p.buffer().clone()).collect();
        let words = dtype.words(shape.iter().product());
        Ok(Tensor::of_buffer(
            device,
            Shard::wrap(bufs, layout, words),
            &shape,
            dtype,
        ))
    }

    /// How the tensor lies on its [`Device::sharded`]. `None` on other devices, and for a cut that
    /// is not along one axis, as after joining two in a reshape.
    pub fn sharding(&self) -> Option<Sharding> {
        let members = self.device().members()?.len();
        let cut = match Shard::layout(self.buffer()) {
            Layout::Whole => return Some(Sharding::Whole),
            Layout::Sum => return Some(Sharding::Sum),
            Layout::Split(cut) => cut,
        };
        // The only candidates: one group per different range.
        let mut starts: Vec<usize> = cut.ranges.iter().map(|r| r.0).collect();
        starts.dedup();
        let groups = starts.len();
        let how = |axis| match groups == members {
            true => Sharding::Split { axis },
            false => Sharding::Shared { axis, groups },
        };
        let same = |how: &Sharding| {
            let layout = how.layout(self.shape(), self.dtype(), members);
            layout.is_ok_and(|l| l == Layout::Split(cut.clone()))
        };
        (0..self.rank()).map(how).find(same)
    }

    /// The part of each member, on its device, for a tensor whose [`Tensor::sharding`] is known.
    pub fn shards(&self) -> Option<Vec<Tensor>> {
        let (how, members) = (self.sharding()?, self.device().members()?);
        let part = |(i, m): (usize, &Device)| {
            let mut shape = self.shape().to_vec();
            let cut = match how {
                Sharding::Split { axis } => Some((axis, members.len())),
                Sharding::Shared { axis, groups } => Some((axis, groups)),
                _ => None,
            };
            if let Some((axis, groups)) = cut {
                shape[axis] = piece(shape[axis], groups, i / (members.len() / groups)).len();
            }
            Tensor::of_buffer(
                m,
                Shard::bufs(self.buffer())[i].clone(),
                &shape,
                self.dtype(),
            )
        };
        Some(members.iter().enumerate().map(part).collect())
    }

    /// The same values without history, split as `other` if both are on one sharded device. So a
    /// parameter keeps its split, whatever its gradient or the file it is read from has.
    pub(crate) fn split_as(&self, other: &Tensor) -> Tensor {
        let same = self.device() == other.device()
            && (self.shape(), self.dtype()) == (other.shape(), other.dtype());
        let Some(group) = Shard::of(self.device()).filter(|_| same) else {
            return self.detach();
        };
        let layout = match Shard::layout(other.buffer()) {
            Layout::Sum => &Layout::Whole,
            layout => layout,
        };
        self.with_buffer(group.rearranged("parameter", self.buffer(), layout))
    }
}

impl Param {
    /// Splits the parameter over the members of its [`Device::sharded`]. It stays so when its value
    /// changes. Do it before making the optimizer, whose state is then split too.
    pub fn shard(&self, how: Sharding) -> Result<()> {
        let value = self.get().detach();
        let split = value.shard(value.device(), how)?;
        self.replace_whole(&split);
        Ok(())
    }
}
