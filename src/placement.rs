//! One model on several devices: which one holds each block, and the copies between them.
//!
//! A model that is a run of equal blocks, as a transformer, is cut between blocks: only the state
//! that goes from one block to the next crosses from a device to another. [`Setup::place`] decides
//! the cuts from the user's `--device`, and [`Weights`] then reads each tensor to its device. For
//! models made of different networks, see [`Setup::part`] and [`crate::parallel::stage`], and for
//! graphs, which have no names to go by, [`Session::split`](crate::graph::Session::split).
//!
//! To train it, count its memory with [`Blocks::training`] and move the state between runs of blocks
//! with [`Tensor::to_device`], which gradients cross; [`crate::parallel::Pipeline`] keeps every
//! device at work, with a part for each of [`Placement::runs`].
//!
//! [`Setup::place`]: crate::Setup::place
//! [`Setup::part`]: crate::Setup::part

use crate::io::Weights;
use crate::links::wake;
use crate::{Device, DeviceKind, Error, Result, Tensor, no_grad};
use std::ops::Range;
use std::time::{Duration, Instant};

const GIB: f64 = (1u64 << 30) as f64;
/// A split must beat the best device alone by this much, since the times it is chosen by have noise.
const MARGIN: f64 = 0.95;

fn bad(why: String) -> Error {
    Error::Device(why)
}

// ---- what the user asks for ----

/// The devices of a model or of a part of it, as a user writes them.
///
/// | Text | Meaning |
/// |---|---|
/// | `cuda:0` | That one |
/// | `cuda:0+cpu` | The first one until its memory is full, and then the next |
/// | `20@cuda:0+cpu` | The last 20 blocks and the output on the first, the rest on the second |
/// | `auto` | Those of this machine that run the model fastest, by measuring it |
///
/// The first device gets the end of the model, as in llama.cpp, whose `-ngl 21` is `20@` here: the
/// output is not a block. What comes before the blocks, such as the table of embeddings, is only
/// looked up, so it can stay on the CPU at no cost.
#[derive(Clone, Debug)]
pub struct Devices {
    /// Devices in the order they are filled, with the number of blocks if it is given.
    list: Vec<(Device, Option<usize>)>,
    auto: bool,
}

impl From<&Device> for Devices {
    fn from(device: &Device) -> Devices {
        Devices {
            list: vec![(device.clone(), None)],
            auto: false,
        }
    }
}

impl Devices {
    /// The devices in the order they are filled, each with the number of blocks that goes there or
    /// `None` for as many as fit. An error without devices, or if one is twice.
    pub fn new(list: impl IntoIterator<Item = (Device, Option<usize>)>) -> Result<Devices> {
        let list: Vec<_> = list.into_iter().collect();
        if list.is_empty() {
            return Err(bad("no devices for the model".into()));
        }
        for (i, (device, _)) in list.iter().enumerate() {
            if list[..i].iter().any(|(d, _)| d == device) {
                return Err(bad(format!("{} is twice among the devices", device.name())));
            }
        }
        Ok(Devices { list, auto: false })
    }

    /// Reads the text and opens the devices.
    pub fn parse(text: &str) -> Result<Devices> {
        if text == "auto" {
            return Devices::auto();
        }
        let mut list: Vec<(Device, Option<usize>)> = Vec::new();
        for item in text.split('+') {
            let (count, id) = match item.split_once('@') {
                Some((n, id)) => {
                    let n = n.parse().map_err(|_| {
                        bad(format!("{item:?}: write the number of blocks before the @"))
                    })?;
                    (Some(n), id)
                }
                None => (None, item),
            };
            let device = Device::open(id)?;
            if list.iter().any(|(d, _)| *d == device) {
                return Err(bad(format!("{text:?} has {id} twice")));
            }
            list.push((device, count));
        }
        Ok(Devices { list, auto: false })
    }

    /// The CPU and every GPU, once each, the fastest first.
    fn auto() -> Result<Devices> {
        let all = Device::list();
        let mut list: Vec<(Device, f64)> = Vec::new();
        let mut seen: Vec<(String, String)> = Vec::new();
        // The vendors' APIs first: their kernels are the faster ones here.
        for api in ["cuda", "hip", "gpu", "opencl", "cpu"] {
            for info in &all {
                let real = !matches!(info.kind, DeviceKind::Npu | DeviceKind::SoftwareGpu);
                let (this, _) = info.id.split_once(':').unwrap_or((&info.id, ""));
                // The name without the API and the driver, in parentheses.
                let name = info.name.split(" (").next().unwrap_or_default();
                let other_api = seen.iter().any(|(a, n)| a != api && n == name);
                if this != api || !real || other_api {
                    continue;
                }
                // One that does not open, for want of its compiler, say, is as if it was not there.
                if let Ok(device) = Device::open(&info.id) {
                    seen.push((api.into(), name.into()));
                    let time = product_time(&device);
                    list.push((device, time));
                }
            }
        }
        list.sort_by(|a, b| a.1.total_cmp(&b.1));
        Ok(Devices {
            list: list.into_iter().map(|(d, _)| (d, None)).collect(),
            auto: true,
        })
    }

    /// The device for whatever is not split: the first one, which for `auto` is the one with the
    /// fastest products.
    pub fn main(&self) -> &Device {
        &self.list[0].0
    }

    /// All of them, in the order they are filled.
    pub fn iter(&self) -> impl Iterator<Item = &Device> {
        self.list.iter().map(|(d, _)| d)
    }

    /// Whether a model may end up on more than one.
    pub fn is_split(&self) -> bool {
        self.list.len() > 1
    }

    /// Whether the machine chooses, instead of the user.
    pub fn is_auto(&self) -> bool {
        self.auto
    }
}

/// Seconds of a matrix product of a size usual in models, for a first order of the devices.
fn product_time(device: &Device) -> f64 {
    no_grad(|| {
        let a = Tensor::ones(&[1024, 1024], device);
        let run = || {
            let mut x = a.clone();
            for _ in 0..4 {
                x = x.matmul(&a) * (1.0 / 1024.0);
            }
            x.narrow(0, 0, 1).to_vec();
        };
        // After the first run, which compiles: the device may rest meanwhile. Without room to wake it, it is timed as it is.
        run();
        let _ = wake(&[device]);
        shortest(3, run)
    })
}

/// The shortest run, after one that is not counted: other programs only add time. There are at least
/// `rounds`, and enough to outlast a moment of work of another program.
pub(crate) fn shortest(rounds: usize, mut f: impl FnMut()) -> f64 {
    const LEAST: Duration = Duration::from_millis(100);
    f();
    let all = Instant::now();
    let (mut best, mut done) = (Duration::MAX, 0);
    while done < rounds || all.elapsed() < LEAST {
        let start = Instant::now();
        f();
        best = best.min(start.elapsed());
        done += 1;
    }
    best.as_secs_f64()
}

// ---- what the model is made of ----

/// How a model is made: which of its weights belong to each block, and the memory it needs besides.
///
/// ```
/// use forja::placement::Blocks;
/// // The names that llama.cpp gives: `blk.0.attn_q.weight`, `output.weight`, `token_embd.weight`.
/// let blocks = Blocks::new("blk.").output(["output.", "output_norm."]).state([4096 * 1024 * 4; 2]);
/// ```
#[derive(Clone, Debug)]
pub struct Blocks {
    prefix: String,
    output: Vec<String>,
    tied: Option<String>,
    state: Vec<usize>,
    work: usize,
    /// Tensors of the size of each weight, itself included.
    copies: usize,
    host: Vec<String>,
    /// The weights of a block that can stay on the CPU, by their names inside of it.
    apart: Option<fn(&str) -> bool>,
    /// In how many blocks, the first ones. `None` for as few as possible.
    apart_blocks: Option<usize>,
}

impl Blocks {
    /// The weights of block `i` have names that start with `prefix`, the number `i` and a dot.
    pub fn new(prefix: &str) -> Blocks {
        Blocks {
            prefix: prefix.into(),
            output: Vec::new(),
            tied: None,
            state: Vec::new(),
            work: 512 << 20,
            copies: 1,
            host: Vec::new(),
            apart: None,
            apart_blocks: None,
        }
    }
    /// The weights of a block that compute on the CPU from their file or its memory while the rest of the block is on
    /// another device, such as the experts of which each token uses a few. `which` gets the name without the prefix, the
    /// number and the dot.
    ///
    /// They leave the first `blocks` blocks or, with `None` and devices like `cuda:0+cpu`, only as many as needed for all the
    /// rest to fit in the ones before the CPU. The block has to take its state there and back: [`Placement::device_of`]
    /// tells where each weight is, and [`Placement::block`] where the rest of the block is.
    pub fn apart(mut self, which: fn(&str) -> bool, blocks: Option<usize>) -> Blocks {
        (self.apart, self.apart_blocks) = (Some(which), blocks);
        self
    }
    /// How the names of the weights used after the blocks start. All others are used before them.
    pub fn output<S: Into<String>>(mut self, prefixes: impl IntoIterator<Item = S>) -> Blocks {
        self.output = prefixes.into_iter().map(Into::into).collect();
        self
    }
    /// A weight used both before and after the blocks. A device apart needs a copy of it, which
    /// [`Weights::weight_on`] with [`Placement::output`] reads.
    pub fn tied(mut self, name: &str) -> Blocks {
        self.tied = Some(name.into());
        self
    }
    /// Weights used before the blocks that are read to the memory of the host wherever the blocks are, with
    /// [`Weights::tensor_on`], such as a table of which a step uses a few rows. They take no memory of the devices.
    pub fn host<S: Into<String>>(mut self, names: impl IntoIterator<Item = S>) -> Blocks {
        self.host = names.into_iter().map(Into::into).collect();
        self
    }
    /// The bytes of each tensor that a block keeps besides its weights, such as its cache.
    pub fn state(mut self, tensors: impl IntoIterator<Item = usize>) -> Blocks {
        self.state = tensors.into_iter().collect();
        self
    }
    /// For a model to train: every weight also needs a gradient and the `states` tensors of its size
    /// that the optimizer keeps, 2 in Adam. The activations that a block keeps for its backward pass
    /// go in [`Blocks::state`]. `auto` still chooses by the times of the forward pass.
    pub fn training(mut self, states: usize) -> Blocks {
        self.copies = 2 + states;
        self
    }
    /// The bytes that computing needs, left free on every device. 512 MiB unless told.
    pub fn work(mut self, bytes: usize) -> Blocks {
        self.work = bytes;
        self
    }

    fn part(&self, name: &str) -> Part {
        let number = || {
            let (digits, _) = name.strip_prefix(&self.prefix)?.split_once('.')?;
            digits.parse().ok()
        };
        match number() {
            Some(i) => Part::Block(i),
            None if self.output.iter().any(|p| name.starts_with(p)) => Part::Output,
            None => Part::Input,
        }
    }

    /// Whether a weight is one of those of [`Blocks::apart`], in the first `blocks` blocks.
    fn is_apart(&self, name: &str, blocks: usize) -> bool {
        let inside = || name.strip_prefix(&self.prefix)?.split_once('.').map(|(_, rest)| rest);
        matches!(self.part(name), Part::Block(i) if i < blocks) && self.apart.zip(inside()).is_some_and(|(which, n)| which(n))
    }

    /// Without the weights that are apart in the first `apart` blocks.
    fn sizes(&self, weights: &Weights, apart: usize) -> Result<Sizes> {
        let mut s = Sizes::default();
        let count = weights.names().count();
        for name in weights.names() {
            let size = Size::of(weights.bytes(name).unwrap_or(0));
            let tied = self.tied.as_deref() == Some(name);
            let slot = match self.part(name) {
                Part::Input if tied || self.host.iter().any(|n| n == name) => continue,
                Part::Input => &mut s.input,
                Part::Output => &mut s.output,
                Part::Block(i) => {
                    if i >= count {
                        return Err(Error::Format(format!("{name}: there are fewer blocks")));
                    }
                    if i >= s.blocks.len() {
                        s.blocks.resize(i + 1, Size::default());
                    }
                    &mut s.blocks[i]
                }
            };
            if !self.is_apart(name, apart) {
                (0..self.copies).for_each(|_| slot.add(size));
            }
        }
        if s.blocks.is_empty() {
            return Err(Error::Format(format!(
                "no weights named {}0.*",
                self.prefix
            )));
        }
        for bytes in &self.state {
            s.blocks.iter_mut().for_each(|b| b.add(Size::of(*bytes)));
        }
        if let Some(name) = &self.tied
            && let Some(bytes) = weights.bytes(name)
            && self.part(name) == Part::Input
        {
            let mut size = Size::default();
            (0..self.copies).for_each(|_| size.add(Size::of(bytes)));
            s.shared.push(Shared {
                size,
                parts: vec![0, s.blocks.len() + 1],
            });
        }
        s.work = self.work;
        Ok(s)
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Part {
    Input,
    Block(usize),
    Output,
}

/// Bytes in host memory, and on a GPU, whose buffers come in fixed sizes.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct Size {
    pub host: usize,
    gpu: usize,
}

impl Size {
    pub fn of(bytes: usize) -> Size {
        #[cfg(any(feature = "gpu", feature = "native"))]
        let gpu = crate::backend::size_class(bytes as u64) as usize;
        #[cfg(not(any(feature = "gpu", feature = "native")))]
        let gpu = bytes;
        Size { host: bytes, gpu }
    }
    pub fn add(&mut self, other: Size) {
        self.host += other.host;
        self.gpu += other.gpu;
    }
    /// What it takes on any device.
    pub fn largest(self) -> usize {
        self.host.max(self.gpu)
    }
}

/// A weight that several parts of a model use: each device with any of them holds it once.
#[derive(Clone, Debug)]
pub(crate) struct Shared {
    pub size: Size,
    /// 0 is the input, `i + 1` is block `i`, and the output comes after the last one.
    pub parts: Vec<usize>,
}

/// The memory of each part of a model.
#[derive(Clone, Debug, Default)]
pub(crate) struct Sizes {
    pub input: Size,
    pub blocks: Vec<Size>,
    pub output: Size,
    pub shared: Vec<Shared>,
    /// Kept free on every device to compute.
    pub work: usize,
}

impl Sizes {
    /// What part `p` has for itself, numbered as in [`Shared::parts`].
    fn own(&self, p: usize) -> Size {
        match p {
            0 => self.input,
            p if p > self.blocks.len() => self.output,
            p => self.blocks[p - 1],
        }
    }
    /// Bytes of the blocks of `run` together.
    pub fn of_blocks(&self, run: Range<usize>, exact: bool) -> usize {
        let mut all = Size::default();
        self.blocks[run.clone()].iter().for_each(|b| all.add(*b));
        for s in &self.shared {
            if s.parts
                .iter()
                .any(|p| (run.start + 1..run.end + 1).contains(p))
            {
                all.add(s.size);
            }
        }
        if exact { all.host } else { all.gpu }
    }
    /// The whole model on one device.
    pub fn total(&self) -> Size {
        let own = (0..self.blocks.len() + 2).map(|p| self.own(p));
        let mut all = Size::default();
        own.chain(self.shared.iter().map(|s| s.size))
            .for_each(|size| all.add(size));
        all
    }
    /// The model from its end to its start.
    fn reversed(&self) -> Sizes {
        let last = self.blocks.len() + 1;
        let turned = self.shared.iter().map(|s| Shared {
            size: s.size,
            parts: s.parts.iter().map(|p| last - p).collect(),
        });
        Sizes {
            input: self.output,
            blocks: self.blocks.iter().rev().copied().collect(),
            output: self.input,
            shared: turned.collect(),
            work: self.work,
        }
    }
}

// ---- where each block goes ----

/// What `auto` measured on a device.
#[derive(Clone, Debug)]
pub struct Measured {
    /// The device that was measured.
    pub device: Device,
    /// Computing one block.
    pub block: Duration,
    /// Bringing the state from the host and taking it back.
    pub copy: Duration,
}

/// The device of each block of a model, and of what comes before and after them.
#[derive(Clone, Debug)]
pub struct Placement {
    measured: Vec<Measured>,
    model: Blocks,
    input: Device,
    blocks: Vec<Device>,
    output: Device,
    /// How many of the first blocks have some weights on the CPU.
    apart: usize,
}

impl Placement {
    /// Where block `i` goes.
    pub fn block(&self, i: usize) -> &Device {
        &self.blocks[i]
    }
    /// Where what comes before the blocks goes.
    pub fn input(&self) -> &Device {
        &self.input
    }
    /// Where what comes after the blocks goes.
    pub fn output(&self) -> &Device {
        &self.output
    }
    /// The times that `auto` chose by, on the devices with room for a block. Empty otherwise.
    pub fn measured(&self) -> &[Measured] {
        &self.measured
    }
    /// How many blocks there are.
    pub fn len(&self) -> usize {
        self.blocks.len()
    }
    /// Whether the model has no blocks.
    pub fn is_empty(&self) -> bool {
        self.blocks.is_empty()
    }
    /// Where a weight goes, by its name.
    pub fn device_of(&self, name: &str) -> &Device {
        if self.model.is_apart(name, self.apart) {
            static CPU: std::sync::OnceLock<Device> = std::sync::OnceLock::new();
            return CPU.get_or_init(Device::cpu);
        }
        match self.model.part(name) {
            Part::Input => &self.input,
            Part::Output => &self.output,
            Part::Block(i) => self.blocks.get(i).unwrap_or(&self.output),
        }
    }
    /// How many of the first blocks have the weights of [`Blocks::apart`] on the CPU.
    pub fn apart(&self) -> usize {
        self.apart
    }
    /// The runs of neighbouring blocks on one device, in the order they compute.
    pub fn runs(&self) -> Vec<(Device, Range<usize>)> {
        let mut out: Vec<(Device, Range<usize>)> = Vec::new();
        for (i, d) in self.blocks.iter().enumerate() {
            match out.last_mut() {
                Some((last, run)) if last == d => run.end = i + 1,
                _ => out.push((d.clone(), i..i + 1)),
            }
        }
        out
    }
    /// Whether everything is on one device.
    pub fn is_single(&self) -> bool {
        self.input == self.output && self.blocks.iter().all(|d| *d == self.output)
    }
}

/// `input and blocks 0-15 on CPU; blocks 16-35 and output on RTX`.
impl std::fmt::Display for Placement {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let apart = match self.apart {
            0 => String::new(),
            1 => format!("; part of block 0 on {}", Device::cpu().name()),
            n => format!("; part of blocks 0-{} on {}", n - 1, Device::cpu().name()),
        };
        if self.is_single() {
            return write!(f, "{}{apart}", self.output.name());
        }
        let mut parts: Vec<(Device, String)> = vec![(self.input.clone(), "input".into())];
        let runs = self.runs().into_iter().map(|(d, r)| match r.len() {
            1 => (d, format!("block {}", r.start)),
            _ => (d, format!("blocks {}-{}", r.start, r.end - 1)),
        });
        for (d, what) in runs.chain([(self.output.clone(), "output".into())]) {
            match parts.last_mut() {
                Some((last, text)) if *last == d => *text += &format!(", {what}"),
                _ => parts.push((d, what)),
            }
        }
        let parts: Vec<String> = parts
            .iter()
            .map(|(d, what)| format!("{what} on {}", d.name()))
            .collect();
        write!(f, "{}{apart}", parts.join("; "))
    }
}

/// What a device offers to [`fill`] and [`rank`].
#[derive(Clone, Debug)]
pub(crate) struct Seat {
    /// The bytes free, if known. A CPU without a number takes all that is left, whatever the others use of its memory.
    pub room: Option<usize>,
    /// Uses the memory of the host, which such devices share.
    pub host: bool,
    /// Buffers are as long as asked for.
    pub exact: bool,
    /// How many blocks the user wants here.
    pub count: Option<usize>,
}

/// Which seat each part takes.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Seating {
    pub input: usize,
    pub blocks: Vec<usize>,
    pub output: usize,
}

impl Seating {
    pub fn is_single(&self) -> bool {
        self.input == self.output && self.blocks.iter().all(|&d| d == self.output)
    }
}

/// The devices as [`fill`] and [`rank`] see them, with their free memory now.
pub(crate) fn seats(devices: &Devices) -> Vec<Seat> {
    // The host's memory is counted once for all the devices that use it.
    let host = Device::cpu().free_memory().map(|m| m.free as usize);
    let seat = |(device, count): &(Device, Option<usize>)| Seat {
        room: match on_host(device) {
            true => host,
            false => device.free_memory().map(|m| m.free as usize),
        },
        host: on_host(device) || device.0.shares_memory(),
        exact: on_host(device),
        count: *count,
    };
    devices.list.iter().map(seat).collect()
}

/// The seating that the user asked for, with an error for the user if there is none.
pub(crate) fn as_told(s: &Sizes, devices: &Devices, seats: &[Seat]) -> Result<Seating> {
    let gib = |bytes: usize| bytes as f64 / GIB;
    let name = |i: usize| devices.list[i].0.name();
    let last = seats.len() - 1;
    if let Some(i) = (0..last).find(|&i| seats[i].room.is_none() && seats[i].count.is_none()) {
        return Err(bad(format!(
            "{} does not tell its free memory: write how many blocks go there, as in 20@ID",
            name(i)
        )));
    }
    fill(s, seats).map_err(|(at, bytes)| {
        let (name, work) = (name(at), gib(s.work));
        match (seats[at].count, seats[at].room) {
            (None, Some(room)) => bad(format!(
                "the rest of the model does not fit in {name}: a part of {:.2} GiB is left, of the {:.1} GiB free at the start, of which {work:.1} are kept to compute",
                gib(bytes), gib(room)
            )),
            _ => bad(format!("{} blocks are more than those placed: leave out the number of {name}", s.blocks.len())),
        }
    })
}

/// The error of a model that `auto` finds no place for.
pub(crate) fn no_room(s: &Sizes) -> Error {
    bad(format!(
        "the model needs {:.1} GiB, more than all the devices have free",
        s.total().host as f64 / GIB
    ))
}

/// Fills the seats in order from the end of the model: the output, the blocks from the last to the
/// first, and the input. The error is the seat that lacks memory and the bytes that did not fit.
pub(crate) fn fill(s: &Sizes, seats: &[Seat]) -> std::result::Result<Seating, (usize, usize)> {
    let n = s.blocks.len();
    let host = seats.iter().filter(|s| s.host).filter_map(|s| s.room).max();
    let mut host = host.map(|room| room.saturating_sub(s.work));
    let mut out = Seating {
        input: 0,
        blocks: vec![0; n],
        output: 0,
    };
    // The last seat that got each shared weight.
    let mut held: Vec<Option<usize>> = vec![None; s.shared.len()];
    // The next part to place: 0 is the output, `i` is block `n - i` and `n + 1` is the input.
    let mut next = 0;
    for (at, seat) in seats.iter().enumerate() {
        let last = at + 1 == seats.len();
        let bytes = |size: Size| if seat.exact { size.host } else { size.gpu };
        let mut own = seat.room.map(|room| room.saturating_sub(s.work));
        let mut takes = |bytes: usize| {
            let fits = |left: Option<usize>| left.is_none_or(|left| bytes <= left);
            let counted = seat.host && seat.room.is_some();
            let ok = fits(own) && (!counted || fits(host));
            if ok {
                own = own.map(|left| left - bytes);
                if counted {
                    host = host.map(|left| left - bytes);
                }
            }
            ok
        };
        if next == 0 && seat.count.is_none() && takes(bytes(s.total())) {
            return Ok(Seating {
                input: at,
                blocks: vec![at; n],
                output: at,
            });
        }
        let mut blocks = 0;
        while next <= n + 1 {
            let part = n + 1 - next;
            let mut size = bytes(s.own(part));
            for (shared, held) in s.shared.iter().zip(&held) {
                if *held != Some(at) && shared.parts.contains(&part) {
                    size += bytes(shared.size);
                }
            }
            // The user's number of blocks decides, whatever the memory says.
            let wanted = match seat.count {
                Some(_) if next == 0 => true,
                Some(count) if next <= n => blocks < count,
                Some(_) => last,
                None => takes(size),
            };
            if !wanted {
                if last {
                    return Err((at, size));
                }
                break;
            }
            for (shared, held) in s.shared.iter().zip(&mut held) {
                if shared.parts.contains(&part) {
                    *held = Some(at);
                }
            }
            match next {
                0 => out.output = at,
                i if i == n + 1 => out.input = at,
                i => {
                    out.blocks[n - i] = at;
                    blocks += 1;
                }
            }
            next += 1;
        }
    }
    Ok(out)
}

/// A seating and the seconds of one pass with it.
pub(crate) type Timed = (f64, Seating);

/// The fastest seating on one device and the fastest on several, among those with room, by the
/// seconds that `time` gives. `order` has the seats from the fastest to the slowest: the first ones
/// are filled first, from the end of the model and, with `both_ends`, also from the start, for models
/// whose blocks differ.
pub(crate) fn rank(
    s: &Sizes,
    seats: &[Seat],
    order: &[usize],
    both_ends: bool,
    time: impl Fn(&Seating) -> f64,
) -> (Option<Timed>, Option<Timed>) {
    let turned = both_ends.then(|| s.reversed());
    let (mut single, mut split) = (None::<Timed>, None::<Timed>);
    for set in 1u32..1 << seats.len().min(12) {
        let members: Vec<usize> = order
            .iter()
            .copied()
            .filter(|&i| set >> i & 1 == 1)
            .collect();
        let chosen: Vec<Seat> = members.iter().map(|&i| seats[i].clone()).collect();
        let from_end = fill(s, &chosen).ok();
        let from_start = turned
            .as_ref()
            .and_then(|s| fill(s, &chosen).ok())
            .map(|t| Seating {
                input: t.output,
                blocks: t.blocks.into_iter().rev().collect(),
                output: t.input,
            });
        for t in from_end.into_iter().chain(from_start) {
            let t = Seating {
                input: members[t.input],
                blocks: t.blocks.iter().map(|&i| members[i]).collect(),
                output: members[t.output],
            };
            let best = if t.is_single() {
                &mut single
            } else {
                &mut split
            };
            let time = time(&t);
            if best.as_ref().is_none_or(|(b, _)| time < *b) {
                *best = Some((time, t));
            }
        }
    }
    (single, split)
}

/// Whether to split a model that takes `split` seconds that way, and `single` on one device.
pub(crate) fn worth(split: f64, single: f64) -> bool {
    split < single * MARGIN
}

/// The seating with the shortest time for one pass, from the seconds a block takes on each seat and
/// those of a copy of the state from the host and back. `None` if the model fits nowhere.
fn choose(s: &Sizes, seats: &[Seat], block: &[f64], copy: &[f64]) -> Option<Seating> {
    let mean = s.blocks.iter().map(|b| b.host as f64).sum::<f64>() / s.blocks.len() as f64;
    // The output is as slow as its bytes, compared with those of a block.
    let last = s.blocks.len() + 1;
    let tied = s.shared.iter().filter(|s| s.parts.contains(&last));
    let output = s.output.host + tied.map(|s| s.size.host).sum::<usize>();
    let time = |t: &Seating| {
        let mut used = vec![false; seats.len()];
        used[t.input] = true;
        used[t.output] = true;
        let mut total = block[t.output] * output as f64 / mean.max(1.0);
        for &d in &t.blocks {
            total += block[d];
            used[d] = true;
        }
        let copies = used.iter().zip(copy).filter(|(u, _)| **u);
        total + copies.map(|(_, c)| c).sum::<f64>()
    };
    let mut order: Vec<usize> = (0..seats.len()).collect();
    order.sort_by(|&a, &b| block[a].total_cmp(&block[b]));
    match rank(s, seats, &order, false, time) {
        (Some(one), Some(two)) if worth(two.0, one.0) => Some(two.1),
        (Some(one), _) => Some(one.1),
        (None, two) => two.map(|t| t.1),
    }
}

/// A block of the model, loaded, that takes the state and returns it changed.
pub type Block = Box<dyn FnMut(&Tensor) -> Tensor>;

/// Whether tensors of the device are in host memory: the CPU and the NPUs.
fn on_host(device: &Device) -> bool {
    device.0.computes_64()
}

/// Decides where each part of the model of `weights` goes, and gives them back ready to read there.
pub(crate) fn place(
    mut weights: Weights,
    devices: &Devices,
    model: &Blocks,
    state: &[usize],
    load: impl Fn(&Weights) -> Result<Block>,
) -> Result<(Weights, Placement)> {
    let list: Vec<Device> = devices.iter().cloned().collect();
    let mut measured = Vec::new();
    let count = model.sizes(&weights, 0)?.blocks.len();
    let mut apart = model.apart_blocks.unwrap_or(0).min(count);
    let seating = if let [_] = list[..] {
        let n = count;
        Seating {
            input: 0,
            blocks: vec![0; n],
            output: 0,
        }
    } else {
        let mut sizes = model.sizes(&weights, apart)?;
        let mut seats = seats(devices);
        // Weights that the CPU reads from their file need no memory: what does not fit is read again in every pass.
        let endless = weights.is_mapped() && model.copies == 1 && list.last() == Some(&Device::cpu());
        if devices.auto {
            let mut usable = Vec::new();
            let (mut block, mut copy) = (Vec::new(), Vec::new());
            for (i, device) in list.iter().enumerate() {
                let need = sizes.work + sizes.blocks[0].gpu;
                if seats[i].room.is_some_and(|room| room < need) {
                    continue;
                }
                weights = weights.to(device);
                let times = no_grad(|| measure(&weights, device, state, &load))?;
                usable.push(i);
                block.push(times.0);
                copy.push(times.1);
            }
            let times = usable
                .iter()
                .zip(block.iter().zip(&copy))
                .map(|(&i, (&b, &c))| Measured {
                    device: list[i].clone(),
                    block: Duration::from_secs_f64(b),
                    copy: Duration::from_secs_f64(c),
                });
            measured = times.collect();
            // The buffers of the measurements, on devices that may not be chosen.
            list.iter().try_for_each(Device::release_memory)?;
            let of: Vec<Seat> = usable.iter().map(|&i| seats[i].clone()).collect();
            let more = || {
                let last = of.len().checked_sub(1).filter(|&i| endless && usable[i] + 1 == list.len())?;
                let mut of = of.clone();
                of[last].room = None;
                choose(&sizes, &of, &block, &copy)
            };
            let t = choose(&sizes, &of, &block, &copy).or_else(more).ok_or_else(|| no_room(&sizes))?;
            Seating {
                input: usable[t.input],
                blocks: t.blocks.iter().map(|&i| usable[i]).collect(),
                output: usable[t.output],
            }
        } else {
            if endless {
                seats[list.len() - 1].room = None;
            }
            let (cpu, rest) = seats.split_last().unwrap();
            let free = seats.iter().all(|s| s.count.is_none()) && rest.iter().all(|s| s.room.is_some());
            if model.apart.is_some() && model.apart_blocks.is_none() && free && cpu.host && list.last() == Some(&Device::cpu()) {
                // One more block at a time, until the rest fits without the CPU. If not even then, whole blocks go there too.
                while apart < count && fill(&sizes, rest).is_err() {
                    apart += 1;
                    sizes = model.sizes(&weights, apart)?;
                }
            }
            as_told(&sizes, devices, &seats)?
        }
    };
    let placement = Placement {
        measured,
        model: model.clone(),
        input: list[seating.input].clone(),
        blocks: seating.blocks.iter().map(|&i| list[i].clone()).collect(),
        output: list[seating.output].clone(),
        // On the CPU they are with the rest of their block.
        apart: if list.iter().all(|d| *d == Device::cpu()) { 0 } else { apart },
    };
    // What is apart is not in the sizes: if it is copied, it has to fit too.
    let copied = weights.names().filter(|n| !weights.is_mapped() && model.is_apart(n, placement.apart));
    let copied: usize = copied.filter_map(|n| weights.bytes(n)).sum();
    if let Some(m) = Device::cpu().free_memory().filter(|m| (m.free as usize) < copied) {
        let gib = |bytes: usize| bytes as f64 / GIB;
        return Err(bad(format!("{:.2} GiB of weights stay on the CPU, which has {:.2} free", gib(copied), gib(m.free as usize))));
    }
    Ok((
        weights.to(devices.main()).place(placement.clone()),
        placement,
    ))
}

/// Seconds that a block takes on a device, and those of bringing the state from the host and back.
fn measure(
    weights: &Weights,
    device: &Device,
    state: &[usize],
    load: &impl Fn(&Weights) -> Result<Block>,
) -> Result<(f64, f64)> {
    const REPEAT: usize = 8;
    let mut block = load(weights)?;
    let host = Tensor::full(0.01, state, &Device::cpu());
    let x = host.to_device(device);
    // As in `product_time`.
    block(&x).to_vec();
    let _ = wake(&[device]);
    let copy = shortest(8, || {
        host.to_device(device).to_vec();
    });
    // Reading the result waits for the device and copies, whatever the number of blocks: the
    // difference between many and one leaves it out.
    let mut time = |count: usize| {
        shortest(5, || {
            let mut y = block(&x);
            for _ in 1..count {
                y = block(&x);
            }
            y.to_vec();
        })
    };
    let (one, many) = (time(1), time(1 + REPEAT));
    // Noise can hide a block that is much shorter than the reading, but it takes some time.
    let least = many / (10 * (1 + REPEAT)) as f64;
    Ok((((many - one) / REPEAT as f64).max(least), copy))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sizes(input: usize, blocks: usize, output: usize, tied: usize) -> Sizes {
        let size = |n| Size { host: n, gpu: n };
        Sizes {
            input: size(input - tied),
            blocks: vec![size(10); blocks],
            output: size(output),
            shared: vec![Shared {
                size: size(tied),
                parts: vec![0, blocks + 1],
            }],
            work: 5,
        }
    }
    fn gpu(room: usize) -> Seat {
        Seat {
            room: Some(room),
            host: false,
            exact: false,
            count: None,
        }
    }
    fn cpu(room: usize) -> Seat {
        Seat {
            host: true,
            exact: true,
            ..gpu(room)
        }
    }
    fn counted(count: usize, seat: Seat) -> Seat {
        Seat {
            count: Some(count),
            ..seat
        }
    }

    #[test]
    fn fills_from_the_end() {
        let s = sizes(7, 4, 3, 0);
        // All of it is 50 bytes, and 5 are kept.
        let all = Seating {
            input: 0,
            blocks: vec![0; 4],
            output: 0,
        };
        assert_eq!(fill(&s, &[gpu(55), cpu(1000)]), Ok(all));
        // Without the input it is 43.
        let t = fill(&s, &[gpu(54), cpu(1000)]).unwrap();
        assert_eq!(
            (t.input, &t.blocks[..], t.output),
            (1, &[0, 0, 0, 0][..], 0)
        );
        let t = fill(&s, &[gpu(48), cpu(1000)]).unwrap();
        assert_eq!(
            (t.input, &t.blocks[..], t.output),
            (1, &[0, 0, 0, 0][..], 0)
        );
        let t = fill(&s, &[gpu(47), cpu(1000)]).unwrap();
        assert_eq!(
            (t.input, &t.blocks[..], t.output),
            (1, &[1, 0, 0, 0][..], 0)
        );
        let t = fill(&s, &[gpu(18), gpu(28), cpu(1000)]).unwrap();
        assert_eq!(
            (t.input, &t.blocks[..], t.output),
            (2, &[2, 1, 1, 0][..], 0)
        );
        // No room for anything: the next one takes it all.
        let t = fill(&s, &[gpu(7), cpu(1000)]).unwrap();
        assert_eq!((t.input, &t.blocks[..], t.output), (1, &[1; 4][..], 1));
        assert_eq!(fill(&s, &[gpu(28), cpu(20)]), Err((1, 10)));
    }

    #[test]
    fn training_counts_gradients_and_states() {
        let weights = |name: &str| (name.to_string(), Tensor::zeros(&[1024], &Device::cpu()));
        let all = ["table", "h.0.w", "h.1.w", "head"].map(weights).into();
        let file = crate::io::to_bytes(&all).unwrap();
        let weights = Weights::from_bytes(file).unwrap();
        let blocks = Blocks::new("h.").output(["head"]).tied("table");
        let one = blocks.sizes(&weights, 0).unwrap();
        let s = blocks.training(2).sizes(&weights, 0).unwrap();
        assert_eq!(one.blocks[1].host, 4096);
        // The table is used at both ends.
        assert_eq!((s.input.host, &s.shared[0].parts[..]), (0, &[0, 3][..]));
        let table = one.shared[0].size;
        for size in [s.shared[0].size, s.blocks[0], s.blocks[1], s.output] {
            assert_eq!((size.host, size.gpu), (4 * table.host, 4 * table.gpu));
        }
    }

    #[test]
    fn weights_of_the_host_take_nothing() {
        let weights = |name: &str| (name.to_string(), Tensor::zeros(&[1024], &Device::cpu()));
        let all = ["table", "other", "h.0.w"].map(weights).into();
        let weights = Weights::from_bytes(crate::io::to_bytes(&all).unwrap()).unwrap();
        let s = Blocks::new("h.").host(["table"]).sizes(&weights, 0).unwrap();
        assert_eq!((s.input.host, s.blocks[0].host), (4096, 4096));
    }

    #[test]
    fn a_tied_weight_is_copied_only_when_split() {
        let s = sizes(7, 4, 3, 7);
        assert!(fill(&s, &[gpu(55), cpu(1000)]).unwrap().is_single());
        // 3 + 7 of the output and 40 of the blocks.
        let t = fill(&s, &[gpu(54), cpu(1000)]).unwrap();
        assert_eq!(
            (t.input, &t.blocks[..], t.output),
            (1, &[1, 0, 0, 0][..], 0)
        );
    }

    #[test]
    fn a_weight_shared_by_blocks_counts_once_per_device() {
        let mut s = sizes(0, 4, 0, 0);
        s.shared = vec![Shared {
            size: Size { host: 20, gpu: 20 },
            // Blocks 0, 2 and 3.
            parts: vec![1, 3, 4],
        }];
        // 40 of the blocks, 20 shared and 5 to compute.
        assert!(fill(&s, &[gpu(65), cpu(0)]).unwrap().is_single());
        // The last two and the weight take 45, block 1 the other 10; block 0 needs its own copy.
        let t = fill(&s, &[gpu(55), cpu(35)]).unwrap();
        assert_eq!(t.blocks, [1, 0, 0, 0]);
        assert_eq!(fill(&s, &[gpu(55), cpu(34)]), Err((1, 30)));
        assert_eq!(fill(&s, &[gpu(34), cpu(1000)]).unwrap().blocks, [1; 4]);
    }

    #[test]
    fn shared_weights_count_from_both_ends() {
        let mut s = sizes(0, 4, 0, 0);
        // Of blocks 0 and 1.
        s.shared = vec![Shared {
            size: Size { host: 20, gpu: 20 },
            parts: vec![1, 2],
        }];
        let of = |run| s.of_blocks(run, true);
        assert_eq!([of(0..1), of(1..2), of(0..2), of(2..4)], [30, 30, 40, 20]);
        // Block 0 is slow away from the fast one, where it takes 30 of the 35 bytes.
        let time = |t: &Seating| if t.blocks[0] == 0 { 1.0 } else { 9.0 };
        let (_, split) = rank(&s, &[gpu(40), cpu(1000)], &[0, 1], true, time);
        assert_eq!(split.unwrap().1.blocks, [0, 1, 1, 1]);
    }

    #[test]
    fn blocks_that_differ_can_go_first_on_the_fast_device() {
        // As a convolutional network: work at the start, weights at the end.
        let size = |n| Size { host: n, gpu: n };
        let mut s = sizes(0, 4, 0, 0);
        s.blocks = [1, 2, 10, 40].map(size).to_vec();
        let fast = [8.0, 4.0, 2.0, 1.0];
        let time = |t: &Seating| -> f64 {
            let one = |(&d, f): (&usize, f64)| if d == 0 { f } else { 10.0 * f };
            t.blocks.iter().zip(fast).map(one).sum()
        };
        let seats = [gpu(50), cpu(1000)];
        let (single, split) = rank(&s, &seats, &[0, 1], false, time);
        assert_eq!(single.unwrap().1.blocks, [1; 4]);
        assert_eq!(split.unwrap().0, 141.0);
        let (_, split) = rank(&s, &seats, &[0, 1], true, time);
        assert_eq!(
            split.unwrap(),
            (
                24.0,
                Seating {
                    input: 0,
                    blocks: vec![0, 0, 0, 1],
                    output: 1
                }
            )
        );
    }

    #[test]
    fn the_number_of_blocks_wins_over_memory() {
        let s = sizes(7, 4, 3, 0);
        let t = fill(&s, &[counted(3, gpu(0)), cpu(1000)]).unwrap();
        assert_eq!(
            (t.input, &t.blocks[..], t.output),
            (1, &[1, 0, 0, 0][..], 0)
        );
        let t = fill(&s, &[counted(9, gpu(0)), cpu(1000)]).unwrap();
        assert_eq!((t.input, &t.blocks[..], t.output), (1, &[0; 4][..], 0));
        let t = fill(&s, &[counted(0, gpu(0)), counted(4, cpu(0))]).unwrap();
        assert_eq!((t.input, &t.blocks[..], t.output), (1, &[1; 4][..], 0));
        assert!(fill(&s, &[counted(1, gpu(0)), counted(2, cpu(0))]).is_err());
    }

    #[test]
    fn devices_in_host_memory_share_it() {
        let s = sizes(0, 4, 0, 0);
        let shared = Seat {
            host: true,
            ..gpu(25)
        };
        // 40 bytes free after what is kept: 20 for the first and 20 for the second.
        assert!(fill(&s, &[shared.clone(), cpu(45)]).is_ok());
        assert!(fill(&s, &[shared.clone(), cpu(44)]).is_err());
        // What the CPU reads from a file takes no memory, but the first one still has the same.
        let t = fill(&s, &[shared, Seat { room: None, ..cpu(0) }]).unwrap();
        assert_eq!((&t.blocks[..], t.input), (&[1, 1, 0, 0][..], 1));
    }

    #[test]
    fn auto_takes_the_shortest_time() {
        let s = sizes(0, 4, 0, 0);
        let seats = [gpu(1000), cpu(1000)];
        // The GPU alone, the CPU alone when copies cost more than they save.
        assert_eq!(
            choose(&s, &seats, &[1.0, 9.0], &[1.0, 0.0]).unwrap().blocks,
            [0; 4]
        );
        assert_eq!(
            choose(&s, &seats, &[1.0, 2.0], &[9.0, 0.0]).unwrap().blocks,
            [1; 4]
        );
        // Half fits: worth it only if the copy is cheap.
        let seats = [gpu(25), cpu(1000)];
        assert_eq!(
            choose(&s, &seats, &[1.0, 9.0], &[1.0, 0.0]).unwrap().blocks,
            [1, 1, 0, 0]
        );
        assert_eq!(
            choose(&s, &seats, &[1.0, 2.0], &[3.0, 0.0]).unwrap().blocks,
            [1; 4]
        );
        // A gain within the noise is not worth a split: 7.7 against 8.
        assert_eq!(
            choose(&s, &seats, &[1.0, 2.0], &[1.7, 0.0]).unwrap().blocks,
            [1; 4]
        );
        // Neither alone has room.
        let seats = [gpu(25), cpu(25)];
        assert_eq!(
            choose(&s, &seats, &[1.0, 2.0], &[99.0, 0.0])
                .unwrap()
                .blocks,
            [1, 1, 0, 0]
        );
        assert_eq!(
            choose(&s, &[gpu(25), cpu(24)], &[1.0, 2.0], &[1.0, 0.0]),
            None
        );
        // The second GPU is not worth its copy, and then it is.
        let seats = [gpu(25), gpu(1000), cpu(1000)];
        assert_eq!(
            choose(&s, &seats, &[1.0, 5.0, 6.0], &[1.0, 4.0, 0.0])
                .unwrap()
                .blocks,
            [2, 2, 0, 0]
        );
        assert_eq!(
            choose(&s, &seats, &[1.0, 2.0, 6.0], &[1.0, 1.0, 0.0])
                .unwrap()
                .blocks,
            [1, 1, 0, 0]
        );
    }

    #[test]
    fn names_tell_the_part() {
        let b = Blocks::new("blk.").output(["output.", "output_norm."]);
        assert_eq!(b.part("blk.12.attn_q.weight"), Part::Block(12));
        assert_eq!(b.part("blk.x.attn_q.weight"), Part::Input);
        assert_eq!(b.part("output_norm.weight"), Part::Output);
        assert_eq!(b.part("token_embd.weight"), Part::Input);
    }
}
