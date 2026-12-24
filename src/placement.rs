//! One model on several devices: which one holds each block, and the copies between them.
//!
//! A model that is a run of equal blocks, as a transformer, is cut between blocks: only the state
//! that goes from one block to the next crosses from a device to another. [`Setup::place`] decides
//! the cuts from the user's `--device`, and [`Weights`] then reads each tensor to its device. For
//! models made of different networks, see [`Setup::part`] and [`crate::parallel::stage`].
//!
//! To train it, count its memory with [`Blocks::training`] and move the state between runs of blocks
//! with [`Tensor::to_device`], which gradients cross; [`crate::parallel::Pipeline`] keeps every
//! device at work, with a part for each of [`Placement::runs`].
//!
//! [`Setup::place`]: crate::Setup::place
//! [`Setup::part`]: crate::Setup::part

use crate::io::Weights;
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
        shortest(3, || {
            let mut x = a.clone();
            for _ in 0..4 {
                x = x.matmul(&a) * (1.0 / 1024.0);
            }
            x.narrow(0, 0, 1).to_vec();
        })
    })
}

/// The shortest run, after one that is not counted: other programs only add time. There are at least
/// `rounds`, and enough to outlast a moment of work of another program.
fn shortest(rounds: usize, mut f: impl FnMut()) -> f64 {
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
        }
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

    fn sizes(&self, weights: &Weights) -> Result<Sizes> {
        let mut s = Sizes::default();
        let count = weights.names().count();
        for name in weights.names() {
            let size = Size::of(weights.bytes(name).unwrap_or(0));
            let slot = match self.part(name) {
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
            (0..self.copies).for_each(|_| slot.add(size));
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
        if let Some(bytes) = self.tied.as_ref().and_then(|n| weights.bytes(n)) {
            (0..self.copies).for_each(|_| s.tied.add(Size::of(bytes)));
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
struct Size {
    host: usize,
    gpu: usize,
}

impl Size {
    fn of(bytes: usize) -> Size {
        #[cfg(any(feature = "gpu", feature = "native"))]
        let gpu = crate::backend::size_class(bytes as u64) as usize;
        #[cfg(not(any(feature = "gpu", feature = "native")))]
        let gpu = bytes;
        Size { host: bytes, gpu }
    }
    fn add(&mut self, other: Size) {
        self.host += other.host;
        self.gpu += other.gpu;
    }
}

#[derive(Clone, Debug, Default)]
struct Sizes {
    input: Size,
    blocks: Vec<Size>,
    output: Size,
    /// The part of `input` that the output needs too.
    tied: Size,
    work: usize,
}

// ---- where each block goes ----

/// What `auto` measured on a device.
#[derive(Clone, Debug)]
pub struct Measured {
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
    pub fn is_empty(&self) -> bool {
        self.blocks.is_empty()
    }
    /// Where a weight goes, by its name.
    pub fn device_of(&self, name: &str) -> &Device {
        match self.model.part(name) {
            Part::Input => &self.input,
            Part::Output => &self.output,
            Part::Block(i) => self.blocks.get(i).unwrap_or(&self.output),
        }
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
        if self.is_single() {
            return f.write_str(&self.output.name());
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
        f.write_str(&parts.join("; "))
    }
}

/// What a device offers to [`fill`] and [`choose`].
#[derive(Clone, Debug)]
struct Seat {
    /// The bytes free, if known.
    room: Option<usize>,
    /// Uses the memory of the host, which such devices share.
    host: bool,
    /// Buffers are as long as asked for.
    exact: bool,
    /// How many blocks the user wants here.
    count: Option<usize>,
}

/// Which seat each part takes.
#[derive(Clone, Debug, PartialEq)]
struct Seating {
    input: usize,
    blocks: Vec<usize>,
    output: usize,
}

/// Fills the seats in order from the end of the model: the output, the blocks from the last to the
/// first, and the input. The error is the seat that lacks memory and the bytes that did not fit.
fn fill(s: &Sizes, seats: &[Seat]) -> std::result::Result<Seating, (usize, usize)> {
    let n = s.blocks.len();
    let host = seats.iter().filter(|s| s.host).filter_map(|s| s.room).max();
    let mut host = host.map(|room| room.saturating_sub(s.work));
    let mut out = Seating {
        input: 0,
        blocks: vec![0; n],
        output: 0,
    };
    // The next part to place: 0 is the output, `i` is block `n - i` and `n + 1` is the input.
    let mut next = 0;
    let mut output_at = 0;
    for (at, seat) in seats.iter().enumerate() {
        let last = at + 1 == seats.len();
        let bytes = |size: Size| if seat.exact { size.host } else { size.gpu };
        let mut own = seat.room.map(|room| room.saturating_sub(s.work));
        // A single seat holds the tied weight once, and the input brings it.
        let mut takes = |bytes: usize| {
            let fits = |left: Option<usize>| left.is_none_or(|left| bytes <= left);
            let ok = fits(own) && (!seat.host || fits(host));
            if ok {
                own = own.map(|left| left - bytes);
                if seat.host {
                    host = host.map(|left| left - bytes);
                }
            }
            ok
        };
        if next == 0 && seat.count.is_none() {
            let all = [s.input, s.output]
                .into_iter()
                .chain(s.blocks.iter().copied());
            if takes(all.map(bytes).sum()) {
                return Ok(Seating {
                    input: at,
                    blocks: vec![at; n],
                    output: at,
                });
            }
        }
        let mut blocks = 0;
        while next <= n + 1 {
            let size = match next {
                0 => bytes(s.output) + bytes(s.tied),
                i if i == n + 1 => {
                    bytes(s.input).saturating_sub(if output_at == at { bytes(s.tied) } else { 0 })
                }
                i => bytes(s.blocks[n - i]),
            };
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
            match next {
                0 => (out.output, output_at) = (at, at),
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

/// The seating with the shortest time for one pass, from the seconds a block takes on each seat and
/// those of a copy of the state from the host and back. `None` if the model fits nowhere.
fn choose(s: &Sizes, seats: &[Seat], block: &[f64], copy: &[f64]) -> Option<Seating> {
    let weigh = |size: Size| size.host as f64;
    let mean = s.blocks.iter().copied().map(weigh).sum::<f64>() / s.blocks.len() as f64;
    // The output is as slow as its bytes, compared with those of a block.
    let output = weigh(s.output) + weigh(s.tied);
    let time = |t: &Seating| {
        let mut used = vec![false; seats.len()];
        used[t.input] = true;
        used[t.output] = true;
        let mut total = block[t.output] * output / mean.max(1.0);
        for &d in &t.blocks {
            total += block[d];
            used[d] = true;
        }
        let copies = used.iter().zip(copy).filter(|(u, _)| **u);
        total + copies.map(|(_, c)| c).sum::<f64>()
    };
    let mut order: Vec<usize> = (0..seats.len()).collect();
    order.sort_by(|&a, &b| block[a].total_cmp(&block[b]));
    let (mut single, mut split) = (None::<(f64, Seating)>, None::<(f64, Seating)>);
    for set in 1u32..1 << seats.len().min(12) {
        let members: Vec<usize> = order
            .iter()
            .copied()
            .filter(|&i| set >> i & 1 == 1)
            .collect();
        let chosen: Vec<Seat> = members.iter().map(|&i| seats[i].clone()).collect();
        let Ok(t) = fill(s, &chosen) else { continue };
        let t = Seating {
            input: members[t.input],
            blocks: t.blocks.iter().map(|&i| members[i]).collect(),
            output: members[t.output],
        };
        let one = t.input == t.output && t.blocks.iter().all(|&d| d == t.output);
        let best = if one { &mut single } else { &mut split };
        let time = time(&t);
        if best.as_ref().is_none_or(|(b, _)| time < *b) {
            *best = Some((time, t));
        }
    }
    match (single, split) {
        (Some(one), Some(two)) if two.0 < one.0 * MARGIN => Some(two.1),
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
    let seating = if let [_] = list[..] {
        let n = model.sizes(&weights)?.blocks.len();
        Seating {
            input: 0,
            blocks: vec![0; n],
            output: 0,
        }
    } else {
        let sizes = model.sizes(&weights)?;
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
        let seats: Vec<Seat> = devices.list.iter().map(seat).collect();
        let gib = |bytes: usize| bytes as f64 / GIB;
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
            let t = choose(&sizes, &of, &block, &copy).ok_or_else(|| {
                let total: usize = sizes.blocks.iter().map(|b| b.host).sum();
                bad(format!(
                    "the model needs {:.1} GiB, more than all the devices have free",
                    gib(total)
                ))
            })?;
            Seating {
                input: usable[t.input],
                blocks: t.blocks.iter().map(|&i| usable[i]).collect(),
                output: usable[t.output],
            }
        } else {
            let last = seats.len() - 1;
            if let Some(i) =
                (0..last).find(|&i| seats[i].room.is_none() && seats[i].count.is_none())
            {
                let name = list[i].name();
                return Err(bad(format!(
                    "{name} does not tell its free memory: write how many blocks go there, as in 20@ID"
                )));
            }
            fill(&sizes, &seats).map_err(|(at, bytes)| {
                let (name, work) = (list[at].name(), gib(sizes.work));
                match (seats[at].count, seats[at].room) {
                    (None, Some(room)) => bad(format!(
                        "the rest of the model does not fit in {name}: a part of {:.2} GiB is left, of the {:.1} GiB free at the start, of which {work:.1} are kept to compute",
                        gib(bytes), gib(room)
                    )),
                    _ => bad(format!("{} blocks are more than those placed: leave out the number of {name}", sizes.blocks.len())),
                }
            })?
        }
    };
    let placement = Placement {
        measured,
        model: model.clone(),
        input: list[seating.input].clone(),
        blocks: seating.blocks.iter().map(|&i| list[i].clone()).collect(),
        output: list[seating.output].clone(),
    };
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
    let copy = shortest(8, || {
        host.to_device(device).to_vec();
    });
    let x = host.to_device(device);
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
            input: size(input),
            blocks: vec![size(10); blocks],
            output: size(output),
            tied: size(tied),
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
        let one = blocks.sizes(&weights).unwrap();
        let s = blocks.training(2).sizes(&weights).unwrap();
        assert_eq!(one.blocks[1].host, 4096);
        for size in [s.input, s.blocks[0], s.blocks[1], s.output, s.tied] {
            assert_eq!((size.host, size.gpu), (4 * one.input.host, 4 * one.input.gpu));
        }
    }

    #[test]
    fn a_tied_weight_is_copied_only_when_split() {
        let s = sizes(7, 4, 3, 7);
        let one = |t: Seating| t.input == t.output && t.blocks.iter().all(|&d| d == t.output);
        assert!(one(fill(&s, &[gpu(55), cpu(1000)]).unwrap()));
        // 3 + 7 of the output and 40 of the blocks.
        let t = fill(&s, &[gpu(54), cpu(1000)]).unwrap();
        assert_eq!(
            (t.input, &t.blocks[..], t.output),
            (1, &[1, 0, 0, 0][..], 0)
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
        assert!(fill(&s, &[shared, cpu(44)]).is_err());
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
