//! What crosses between the blocks of a model, what each one weighs and how long it takes on each
//! device, and the best way to share them out.
//!
//! [`Flow::measure`] runs a model written in Rust a block at a time, and [`Flow::graph`] an ONNX
//! one. With the [`Links`](crate::links::Links) between the devices, [`Flow::best`] finds the fastest [`Plan`] with room
//! for everything, [`Flow::estimate`] says what another one would take, and [`Plan::bottleneck`]
//! what holds it back.
//!
//! ```
//! use forja::flow::{Flow, Goal, Part, weights};
//! use forja::nn::{Linear, Module};
//! use forja::{Device, Rng, Tensor, links::Links};
//!
//! let devices = [Device::cpu()]; // Usually several.
//! let x = Tensor::ones(&[2, 64], &devices[0]);
//! let flow = Flow::measure(&devices, &[x], 3, |i, device| {
//!     let layer = Linear::new(64, 64, true, &mut Rng::new(i as u64), device);
//!     Ok(Part::new(weights(&layer), move |x| vec![layer.forward(&x[0]).tanh()]))
//! })?;
//! assert_eq!(flow.crosses, [2 * 64 * 4; 4]);
//! let plan = flow.best(&Links::measure(&devices)?, Goal::Latency)?;
//! println!("{flow}\n{plan}");
//! # Ok::<(), forja::Error>(())
//! ```
//!
//! [`Plan::devices`] is what [`Setup::place`](crate::Setup::place) and
//! [`Session::split`](crate::graph::Session::split) take to load the model that way, and
//! [`Pipeline`](crate::parallel::Pipeline) keeps all the devices at work.
//!
//! - **Only what a block takes and returns** crosses: a tensor that jumps over several blocks has to
//!   go through each of them, as in a [`Pipeline`](crate::parallel::Pipeline).
//! - **By token or by batch:** the numbers are those of one pass with the input given. For the tokens
//!   that a language model writes one by one, give it one token; [`Flow::items`] then says how many
//!   each pass has.
//! - **Only the forward pass** is timed.
//! - **A plan is an estimate.** The blocks are timed one by one, and a device can be faster with
//!   several in a row.

use crate::links::{size, time, wake};
use crate::nn::Module;
use crate::placement::{Devices, Size, seats, shortest};
use crate::{Device, Error, Result, Tensor, attempt, no_grad};
use std::fmt;

#[path = "flow/plan.rs"]
mod plan;
pub use plan::{Bottleneck, Goal, Plan, Stage, share};

/// Bytes kept free on every device to compute, unless [`Flow::work`] is changed.
const WORK: usize = 512 << 20;

type Run<'a> = Box<dyn FnMut(&[Tensor]) -> Vec<Tensor> + 'a>;

/// A block of a model, loaded on a device.
pub struct Part<'a> {
    weights: usize,
    memory: Size,
    run: Run<'a>,
}

impl<'a> Part<'a> {
    /// A block with weights of these bytes, which `run` computes. It takes what the block before
    /// returned, on its device. It runs many times with the same input, and has to do the same work
    /// every time: a cache that grows does not.
    pub fn new(
        weights: impl IntoIterator<Item = usize>,
        run: impl FnMut(&[Tensor]) -> Vec<Tensor> + 'a,
    ) -> Part<'a> {
        let part = Part {
            weights: 0,
            memory: Size::default(),
            run: Box::new(run),
        };
        let weights: Vec<usize> = weights.into_iter().collect();
        Part {
            weights: weights.iter().sum(),
            ..part.state(weights)
        }
    }

    /// The bytes of each other tensor that the block keeps, such as its cache.
    pub fn state(mut self, tensors: impl IntoIterator<Item = usize>) -> Part<'a> {
        for bytes in tensors {
            self.memory.add(Size::of(bytes));
        }
        self
    }
}

/// The bytes of each parameter of a layer, for [`Part::new`].
pub fn weights(layer: &dyn Module) -> Vec<usize> {
    let bytes = |t: Tensor| t.dtype().bytes(t.len());
    layer.params().iter().map(|(_, p)| bytes(p.get())).collect()
}

/// A block of a [`Flow`].
#[derive(Clone, Debug, PartialEq)]
pub struct FlowBlock {
    /// Bytes of its weights. Those that several blocks share count in each.
    pub weights: usize,
    /// Bytes that a device needs to hold it: the weights, as large as its buffers are, and the state.
    pub memory: usize,
    /// Seconds that it takes on each device. `None` where it does not run, for lack of memory say.
    pub seconds: Vec<Option<f64>>,
}

/// What each block of a model costs, and what goes from one to the next. The fields may be changed,
/// to ask what would happen with more memory, say. `{}` prints it as a table.
#[derive(Clone, Debug)]
pub struct Flow {
    /// Those that the blocks were timed on.
    pub devices: Vec<Device>,
    /// In the order they compute.
    pub blocks: Vec<FlowBlock>,
    /// Bytes that enter each block, and those that leave the last one: one more than the blocks.
    pub crosses: Vec<usize>,
    /// The bytes free on each device. `None` if it does not tell, and then anything fits.
    pub room: Vec<Option<usize>>,
    /// Whether each device uses the memory of this machine, which all of them share.
    pub host: Vec<bool>,
    /// Bytes kept free on every device to compute. 512 MiB in [`Flow::measure`].
    pub work: usize,
    /// The position of the device where the input is and the output has to be. `None` leaves out
    /// those copies.
    pub home: Option<usize>,
    /// How many tokens or samples a pass has, to print costs for each one. 1 unless changed.
    pub items: usize,
}

fn bytes(tensors: &[Tensor]) -> usize {
    tensors.iter().map(|t| t.dtype().bytes(t.len())).sum()
}

/// Waits until a device has computed these tensors. The CPU leaves some copies for whoever reads
/// them, which would count in no block.
/// shortcut: that of another machine still leaves them, until its server can be told to make them.
pub(crate) fn finish<'a>(device: &Device, made: impl IntoIterator<Item = &'a Tensor>) -> Result<()> {
    for t in made {
        device.0.host(t.buffer());
    }
    device.sync()
}

/// Seconds that a block takes. The difference between many runs and one leaves out the wait for the
/// device, which a model waits for once.
fn block_time(part: &mut Part, x: &[Tensor], device: &Device) -> f64 {
    const REPEAT: usize = 4;
    let mut run = |count: usize| {
        shortest(3, || {
            // Held until the end: what nobody holds may never be computed.
            let all: Vec<Vec<Tensor>> = (0..count).map(|_| (part.run)(x)).collect();
            finish(device, all.iter().flatten()).unwrap_or_else(|e| panic!("{e}"));
            drop(all);
        })
    };
    let (one, many) = (run(1), run(1 + REPEAT));
    // Noise can hide a short block, which takes some time all the same.
    let least = many / (10 * (1 + REPEAT)) as f64;
    ((many - one) / REPEAT as f64).max(least)
}

impl Flow {
    /// Times `count` blocks on each device with this input. `load` loads block `i` on a device; only
    /// one block is loaded at a time. It takes about half a second for each block and device.
    ///
    /// A block that fails on a device cannot go there. An error if it fails on all of them.
    pub fn measure<'a>(
        devices: &[Device],
        input: &[Tensor],
        count: usize,
        load: impl Fn(usize, &Device) -> Result<Part<'a>>,
    ) -> Result<Flow> {
        let mut flow = Flow::on(devices, WORK)?;
        flow.home = input
            .first()
            .and_then(|x| devices.iter().position(|d| d == x.device()));
        flow.crosses.push(bytes(input));
        let cpu = Device::cpu();
        let mut x: Vec<Tensor> = input.iter().map(|x| x.detach().to_device(&cpu)).collect();
        for i in 0..count {
            let mut block = FlowBlock {
                weights: 0,
                memory: 0,
                seconds: Vec::new(),
            };
            let (mut next, mut why) = (None, None);
            for device in devices {
                let one = attempt(|| {
                    no_grad(|| -> Result<_> {
                        let mut part = load(i, device)?;
                        let x: Vec<Tensor> = x.iter().map(|x| x.to_device(device)).collect();
                        wake(&[device])?;
                        let seconds = block_time(&mut part, &x, device);
                        let y = match next {
                            Some(_) => None,
                            None => {
                                let y = (part.run)(&x);
                                Some(y.iter().map(|y| y.to_device(&cpu)).collect::<Vec<_>>())
                            }
                        };
                        Ok((seconds, part.weights, part.memory, y))
                    })
                });
                match one.and_then(|r| r) {
                    Ok((seconds, weights, memory, y)) => {
                        block.weights = weights;
                        block.memory = memory.largest();
                        block.seconds.push(Some(seconds));
                        next = next.or(y);
                    }
                    Err(e) => {
                        block.seconds.push(None);
                        why = Some(e);
                    }
                }
                // Buffers of this block that another device may need, if they share memory.
                device.release_memory()?;
            }
            x = next.ok_or_else(|| {
                let why = why.map_or("there are no devices".into(), |e| e.to_string());
                Error::Device(format!("block {i} runs on no device: {why}"))
            })?;
            flow.crosses.push(bytes(&x));
            flow.blocks.push(block);
        }
        Ok(flow)
    }

    /// A flow without blocks, with the memory that the devices have now.
    pub(crate) fn on(devices: &[Device], work: usize) -> Result<Flow> {
        let list = Devices::new(devices.iter().map(|d| (d.clone(), None)))?;
        let seats = seats(&list);
        Ok(Flow {
            devices: devices.to_vec(),
            blocks: Vec::new(),
            crosses: Vec::new(),
            room: seats.iter().map(|s| s.room).collect(),
            host: seats.iter().map(|s| s.host).collect(),
            work,
            home: None,
            items: 1,
        })
    }
}

impl fmt::Display for Flow {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for (i, d) in self.devices.iter().enumerate() {
            let room = self.room[i].map_or("unknown".into(), |r| size(r as f64));
            writeln!(f, "{i}  {}, {room} free", d.name())?;
        }
        let items = self.items.max(1) as f64;
        if self.items > 1 {
            writeln!(f, "for each of the {} items of a pass:", self.items)?;
        }
        write!(f, "{:>7} {:>10} {:>10}", "block", "weights", "enters")?;
        (0..self.devices.len()).try_for_each(|i| write!(f, " {:>10}", format!("on {i}")))?;
        writeln!(f)?;
        for (i, b) in self.blocks.iter().enumerate() {
            let enters = size(self.crosses[i] as f64 / items);
            write!(f, "{i:>7} {:>10} {enters:>10}", size(b.weights as f64))?;
            for s in &b.seconds {
                let s = s.map_or("-".into(), |s| time(s / items));
                write!(f, " {s:>10}")?;
            }
            writeln!(f)?;
        }
        let leaves = self.crosses.last().map_or(0.0, |&b| b as f64);
        write!(f, "{:>7} {:>10} {:>10}", "output", "", size(leaves / items))
    }
}
