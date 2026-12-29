//! Several processes that train one model, on one machine or on several: each has a copy, works on
//! its share of the batch, and [`Group::reduce`] gives all of them the same gradient.
//!
//! [`launch`] starts the processes of a program on this machine. Across machines, start one on each
//! device with the variables that `torchrun` sets: `RANK`, `WORLD_SIZE`, `MASTER_ADDR` and
//! `MASTER_PORT`.
//!
//! ```no_run
//! use forja::nn::{Linear, Module};
//! use forja::optim::AdamW;
//! use forja::{Device, Rng, Tensor, process};
//! # fn main() -> forja::Result<()> {
//! // The first process only waits for the others, and gets `None`.
//! let Some(group) = process::launch(2)? else { return Ok(()) };
//! let device = Device::open(&format!("cuda:{}", group.rank()))?;
//! let model = Linear::new(4, 1, true, &mut Rng::new(0), &device);
//! group.sync(&model.params())?;
//! let mut optimizer = AdamW::new(model.params(), 1e-3, 0.01);
//! for step in 0..100 {
//!     // Other samples in each process.
//!     let mut rng = Rng::new(1000 * step + group.rank() as u64);
//!     let x = Tensor::randn(&[32, 4], &mut rng, &device);
//!     let mut grads = model.forward(&x).square().mean().backward();
//!     group.reduce(&model.params(), &mut grads, 32)?;
//!     optimizer.step(&grads);
//! }
//! # Ok(())
//! # }
//! ```
//!
//! The processes talk over TCP, each with every other. Tensors on CUDA or HIP go through NCCL or
//! RCCL where every process has it and a card of its own, and through the host otherwise. Nothing is
//! encrypted and nobody proves who they are, as in PyTorch: use it only in networks that you trust.
//!
//! All the processes have to call the same operations in the same order. One that does not, or that
//! ends, makes the others fail instead of waiting for ever; the group cannot be used after an
//! error.

use crate::collective::{Combine, piece};
use crate::nn::Param;
use crate::{DType, Device, Error, Grads, Result, Tensor, no_grad};
use std::io::{Read, Write};
use std::net::{IpAddr, SocketAddr, TcpListener, TcpStream, ToSocketAddrs};
use std::sync::Mutex;
use std::time::{Duration, Instant};

#[path = "process_zero.rs"]
mod zero;
pub use zero::ShardedOptimizer;

const MAGIC: u64 = 0x666f_726a_6167_7270;
/// Time to find each other.
const MEETING: Duration = Duration::from_secs(300);
/// Longest silence of a process in the middle of an operation.
const SILENCE: Duration = Duration::from_secs(1800);
/// Messages up to this long fit in the buffers of a socket, so sending them does not wait.
const SHORT: usize = 4 << 10;
/// Elements of the gradients that travel together.
const BUCKET: usize = 1 << 24;

fn bad(why: impl Into<String>) -> Error {
    Error::Device(why.into())
}

/// The processes that work together, seen from one of them.
pub struct Group {
    rank: usize,
    links: Vec<Option<TcpStream>>,
    state: Mutex<State>,
}

#[derive(Default)]
struct State {
    calls: u64,
    broken: bool,
    #[cfg(feature = "native")]
    cards: Vec<(Device, Option<crate::backend::native::Comm>)>,
}

fn send(mut to: &TcpStream, data: &[u8]) -> Result<()> {
    Ok(to.write_all(data)?)
}

fn receive(mut from: &TcpStream, len: usize) -> Result<Vec<u8>> {
    let mut data = vec![0; len];
    from.read_exact(&mut data)?;
    Ok(data)
}

/// Receives into `values`, or adds to them. In parts that stay in the cache until they are added.
fn receive_into<T: bytemuck::Pod + std::ops::Add<Output = T>>(
    mut from: &TcpStream,
    values: &mut [T],
    adds: bool,
) -> Result<()> {
    if !adds {
        return Ok(from.read_exact(bytemuck::cast_slice_mut(values))?);
    }
    const PART: usize = 1 << 17;
    let mut part = vec![T::zeroed(); values.len().min(PART / size_of::<T>())];
    for values in values.chunks_mut(PART / size_of::<T>()) {
        let part = &mut part[..values.len()];
        from.read_exact(bytemuck::cast_slice_mut(part))?;
        values.iter_mut().zip(part).for_each(|(v, p)| *v = *v + *p);
    }
    Ok(())
}

fn numbers<const N: usize>(from: &TcpStream) -> Result<[u64; N]> {
    let data = receive(from, 8 * N)?;
    let mut words = data
        .as_chunks::<8>()
        .0
        .iter()
        .map(|c| u64::from_le_bytes(*c));
    Ok(std::array::from_fn(|_| words.next().unwrap()))
}

fn bytes_of(values: &[u64]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// Waits for a connection until `end`.
fn accept(listener: &TcpListener, end: Instant) -> Result<TcpStream> {
    listener.set_nonblocking(true)?;
    loop {
        match listener.accept() {
            Ok((stream, _)) => {
                stream.set_nonblocking(false)?;
                return ready(stream);
            }
            Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {}
            Err(e) => return Err(e.into()),
        }
        if Instant::now() > end {
            return Err(bad("a process of the group did not come"));
        }
        std::thread::sleep(Duration::from_millis(5));
    }
}

/// Connects to a process that may not be listening yet.
fn reach(address: impl ToSocketAddrs + std::fmt::Debug, end: Instant) -> Result<TcpStream> {
    loop {
        match TcpStream::connect(&address) {
            Ok(stream) => return ready(stream),
            Err(e) if Instant::now() > end => {
                return Err(bad(format!("no process of the group at {address:?}: {e}")));
            }
            Err(_) => std::thread::sleep(Duration::from_millis(20)),
        }
    }
}

fn ready(stream: TcpStream) -> Result<TcpStream> {
    stream.set_nodelay(true)?;
    stream.set_read_timeout(Some(SILENCE))?;
    stream.set_write_timeout(Some(SILENCE))?;
    Ok(stream)
}

/// What tells an operation from another one, to find processes that are not at the same point.
fn tag(what: &str, shape: &[usize], dtype: DType, more: usize) -> u64 {
    crate::backend::hash(&format!("{what} {shape:?} {dtype:?} {more}"))
}

impl Group {
    /// A group of one process, for programs that take any number of them.
    pub fn alone() -> Group {
        Group {
            rank: 0,
            links: vec![None],
            state: Mutex::default(),
        }
    }

    /// Joins as number `rank` of `size` processes. The one with number 0 listens at `address`
    /// (`host:port`), where the others look for it, for up to five minutes.
    pub fn connect(rank: usize, size: usize, address: &str) -> Result<Group> {
        if rank >= size {
            return Err(bad(format!("process {rank} of a group of {size}")));
        }
        if size == 1 {
            return Ok(Group::alone());
        }
        let end = Instant::now() + MEETING;
        let mut links: Vec<Option<TcpStream>> = (0..size).map(|_| None).collect();
        if rank == 0 {
            let listener = TcpListener::bind(address)?;
            let mut places: Vec<Option<SocketAddr>> = vec![None; size];
            for _ in 1..size {
                let stream = accept(&listener, end)?;
                let [magic, theirs, other, port] = numbers(&stream)?;
                let (other, port) = (other as usize, port as u16);
                if magic != MAGIC
                    || theirs != size as u64
                    || other == 0
                    || other >= size
                    || links[other].is_some()
                {
                    return Err(bad(format!(
                        "process {other} of a group of {theirs} came to one of {size}, or came twice"
                    )));
                }
                places[other] = Some(SocketAddr::new(stream.peer_addr()?.ip(), port));
                links[other] = Some(stream);
            }
            let table: Vec<String> = places.iter().flatten().map(SocketAddr::to_string).collect();
            let table = table.join(" ");
            for link in links.iter().flatten() {
                send(link, &bytes_of(&[table.len() as u64]))?;
                send(link, table.as_bytes())?;
            }
            return Ok(Group {
                rank,
                links,
                state: Mutex::default(),
            });
        }
        let first = reach(address, end)?;
        // On the interface that leads to the first one.
        let here: IpAddr = first.local_addr()?.ip();
        let listener = TcpListener::bind((here, 0))?;
        let port = u64::from(listener.local_addr()?.port());
        send(&first, &bytes_of(&[MAGIC, size as u64, rank as u64, port]))?;
        let [len] = numbers(&first)?;
        if len > 1 << 20 {
            return Err(bad(format!("{address} is not a process of a group")));
        }
        let table = String::from_utf8_lossy(&receive(&first, len as usize)?).into_owned();
        let places: Vec<&str> = table.split(' ').collect();
        links[0] = Some(first);
        for (other, link) in links.iter_mut().enumerate().take(rank).skip(1) {
            let place = places
                .get(other - 1)
                .ok_or_else(|| bad("an incomplete group"))?;
            let stream = reach(*place, end)?;
            send(&stream, &bytes_of(&[MAGIC, rank as u64]))?;
            *link = Some(stream);
        }
        for _ in rank + 1..size {
            let stream = accept(&listener, end)?;
            let [magic, other] = numbers(&stream)?;
            let other = other as usize;
            if magic != MAGIC || other <= rank || other >= size || links[other].is_some() {
                return Err(bad("a stranger connected to the group"));
            }
            links[other] = Some(stream);
        }
        Ok(Group {
            rank,
            links,
            state: Mutex::default(),
        })
    }

    /// Joins the group that `RANK`, `WORLD_SIZE`, `MASTER_ADDR` and `MASTER_PORT` describe, as
    /// `torchrun` and [`launch`] set them. A group of one without `RANK`.
    pub fn from_env() -> Result<Group> {
        let Ok(rank) = std::env::var("RANK") else {
            return Ok(Group::alone());
        };
        let get = |name: &str| {
            std::env::var(name).map_err(|_| bad(format!("RANK is set, but not {name}")))
        };
        let number = |name: &str, v: String| {
            v.parse()
                .map_err(|_| bad(format!("{name}={v:?} is not a number")))
        };
        let size = number("WORLD_SIZE", get("WORLD_SIZE")?)?;
        Group::connect(
            number("RANK", rank)?,
            size,
            &format!("{}:{}", get("MASTER_ADDR")?, get("MASTER_PORT")?),
        )
    }

    /// The number of this process, from 0.
    pub fn rank(&self) -> usize {
        self.rank
    }
    /// How many processes there are.
    pub fn size(&self) -> usize {
        self.links.len()
    }

    /// Closes the connections, so that the others stop with an error instead of waiting for this
    /// process. For one that goes on after a failure; ending the process does the same.
    pub fn abandon(&self) {
        crate::failure::lock(&self.state).broken = true;
        for link in self.links.iter().flatten() {
            // It may be closed already.
            let _ = link.shutdown(std::net::Shutdown::Both);
        }
    }

    fn link(&self, other: usize) -> &TcpStream {
        self.links[other]
            .as_ref()
            .expect("a link to every other process")
    }

    /// Sends to one process while receiving from another.
    fn swap(&self, to: usize, data: &[u8], from: usize, len: usize) -> Result<Vec<u8>> {
        let (to, from) = (self.link(to), self.link(from));
        if data.len() <= SHORT {
            send(to, data)?;
            return receive(from, len);
        }
        std::thread::scope(|s| {
            let sent = s.spawn(|| send(to, data));
            let got = receive(from, len);
            sent.join().expect("sending does not panic")?;
            got
        })
    }

    /// Runs one operation at a time, after checking that all the processes are in the same one.
    fn call<T>(&self, tag: u64, f: impl FnOnce(&mut State) -> Result<T>) -> Result<T> {
        let mut state = crate::failure::lock(&self.state);
        if state.broken {
            return Err(bad("the group of processes failed before"));
        }
        if self.size() == 1 {
            return f(&mut state);
        }
        // Until it ends well.
        state.broken = true;
        let calls = state.calls;
        let (next, previous) = (
            (self.rank + 1) % self.size(),
            (self.rank + self.size() - 1) % self.size(),
        );
        let mine = bytes_of(&[MAGIC, calls, tag]);
        let run = || -> Result<T> {
            let theirs = self.swap(next, &mine, previous, mine.len())?;
            if theirs != mine {
                return Err(bad(format!(
                    "process {previous} is in another operation than this one, or its tensor has another shape"
                )));
            }
            f(&mut state)
        };
        let out = run().map_err(|e| match e {
            Error::Io(e) => bad(format!(
                "a process of the group ended or does not answer: {e}"
            )),
            e => e,
        })?;
        state.calls += 1;
        state.broken = false;
        Ok(out)
    }

    /// Whether tensors on `device` have gone through NCCL or RCCL. Known after the first operation
    /// with one.
    pub fn uses_vendor_library(&self, _device: &Device) -> bool {
        #[cfg(feature = "native")]
        return crate::failure::lock(&self.state)
            .cards
            .iter()
            .any(|(d, c)| d == _device && c.is_some());
        #[cfg(not(feature = "native"))]
        false
    }

    // ---- values of the host ----

    /// Adds up `values` over the processes, in place: each adds a piece on its way around the ring,
    /// and then the totals go around.
    fn add_up<T: bytemuck::Pod + std::ops::Add<Output = T> + Send + Sync>(
        &self,
        values: &mut [T],
    ) -> Result<()> {
        let n = self.size();
        let (next, previous) = ((self.rank + 1) % n, (self.rank + n - 1) % n);
        let ranges: Vec<_> = (0..n).map(|i| piece(values.len(), n, i)).collect();
        for step in 0..2 * (n - 1) {
            // The piece that came in the last step goes on.
            let out = ranges[(self.rank + 2 * n - step) % n].clone();
            let own = ranges[(self.rank + 2 * n - step - 1) % n].clone();
            let (sent, got): (&[T], &mut [T]) = if out.end <= own.start {
                let (low, high) = values.split_at_mut(own.start);
                (&low[out], &mut high[..own.len()])
            } else {
                let (low, high) = values.split_at_mut(out.start);
                (&high[..out.len()], &mut low[own])
            };
            let (to, from) = (self.link(next), self.link(previous));
            let adds = step < n - 1;
            if size_of_val(sent) <= SHORT {
                send(to, bytemuck::cast_slice(sent))?;
                receive_into(from, got, adds)?;
                continue;
            }
            std::thread::scope(|s| {
                let sent = s.spawn(|| send(to, bytemuck::cast_slice(sent)));
                let got = receive_into(from, got, adds);
                if got.is_err() {
                    // Or the thread that sends might wait for ever.
                    let _ = to.shutdown(std::net::Shutdown::Both);
                }
                sent.join().expect("sending does not panic").and(got)
            })?;
        }
        Ok(())
    }

    /// What each process gives, in order.
    fn collect(&self, own: &[u8]) -> Result<Vec<Vec<u8>>> {
        let n = self.size();
        let mut all: Vec<Vec<u8>> = vec![Vec::new(); n];
        for step in 1..n {
            let (to, from) = ((self.rank + step) % n, (self.rank + n - step) % n);
            let len = self.swap(to, &bytes_of(&[own.len() as u64]), from, 8)?;
            let len = u64::from_le_bytes(len.try_into().unwrap()) as usize;
            all[from] = self.swap(to, own, from, len)?;
        }
        all[self.rank] = own.to_vec();
        Ok(all)
    }

    /// The bytes of every process, in order. Their lengths may differ.
    pub fn gather_bytes(&self, own: &[u8]) -> Result<Vec<Vec<u8>>> {
        self.call(tag("gather_bytes", &[], DType::U8, 0), |_| {
            self.collect(own)
        })
    }

    /// The sum over the processes of each of these numbers.
    pub fn sum(&self, values: &[u64]) -> Result<Vec<u64>> {
        let mut out = values.to_vec();
        self.call(tag("sum", &[values.len()], DType::U64, 0), |_| {
            self.add_up(&mut out)
        })?;
        Ok(out)
    }

    /// Whether it is true in any process.
    pub fn any(&self, value: bool) -> Result<bool> {
        Ok(self.sum(&[value as u64])?[0] > 0)
    }

    /// Waits for every process to get here.
    pub fn barrier(&self) -> Result<()> {
        self.sum(&[0]).map(drop)
    }

    // ---- tensors ----

    /// Every process gets the sum or the mean of the tensors of all, the same bits.
    pub fn all_reduce(&self, t: &Tensor, how: Combine) -> Result<Tensor> {
        let n = self.size();
        let dtype = t.dtype();
        let wide = t.detach().to_dtype(sum_type(dtype)?);
        let sum = self.call(tag("all_reduce", t.shape(), dtype, 0), |state| {
            if n == 1 || t.is_empty() {
                return Ok(wide.clone());
            }
            if let Some(sum) = self.on_cards(state, &wide, t.shape(), Collective::Sum)? {
                return Ok(sum);
            }
            Ok(match wide.dtype() {
                DType::F64 => {
                    let mut values = wide.to_vec_f64();
                    self.add_up(&mut values)?;
                    Tensor::from_f64(values, t.shape(), t.device())
                }
                DType::F32 => {
                    let mut values = wide.to_vec();
                    self.add_up(&mut values)?;
                    Tensor::from_vec(values, t.shape(), t.device())
                }
                _ => {
                    let mut values = wide.to_vec_i32();
                    self.add_up(bytemuck::cast_slice_mut::<_, Wrapping>(&mut values))?;
                    Tensor::from_i32(values, t.shape(), t.device())
                }
            })
        })?;
        Ok(no_grad(|| how.finish(sum, n).to_dtype(dtype)))
    }

    /// Every process gets the tensor of process `root`. The others give one of the same shape and
    /// type, whose values do not matter.
    pub fn broadcast(&self, t: &Tensor, root: usize) -> Result<Tensor> {
        assert!(root < self.size(), "process {root} of {}", self.size());
        self.call(tag("broadcast", t.shape(), t.dtype(), root), |state| {
            if self.size() == 1 || t.is_empty() {
                return Ok(t.detach());
            }
            if let Some(out) = self.on_cards(state, t, t.shape(), Collective::From(root))? {
                return Ok(out);
            }
            if self.rank != root {
                let bytes = receive(self.link(root), t.dtype().bytes(t.len()))?;
                return Ok(Tensor::from_bytes(&bytes, t.shape(), t.dtype(), t.device()));
            }
            let bytes = t.to_bytes();
            std::thread::scope(|s| {
                let bytes = &bytes;
                let sends: Vec<_> = self
                    .links
                    .iter()
                    .flatten()
                    .map(|to| s.spawn(move || send(to, bytes)))
                    .collect();
                sends
                    .into_iter()
                    .try_for_each(|s| s.join().expect("sending does not panic"))
            })?;
            Ok(t.detach())
        })
    }

    /// Every process gets the tensors of all, one after another along `axis`.
    pub fn all_gather(&self, t: &Tensor, axis: isize) -> Result<Tensor> {
        let axis = axis_of(t, axis);
        self.call(tag("all_gather", t.shape(), t.dtype(), axis), |state| {
            let n = self.size();
            if n == 1 || t.is_empty() {
                return Ok(t.detach());
            }
            let stacked = [&[n], t.shape()].concat();
            // Types of fewer bits may leave a gap at the end of each part.
            if t.dtype().bits() >= Some(32)
                && let Some(all) = self.on_cards(state, t, &stacked, Collective::Gather)?
            {
                let mut order: Vec<usize> = (1..=t.rank()).collect();
                order.insert(axis, 0);
                let mut shape = t.shape().to_vec();
                shape[axis] *= n;
                return Ok(all.permute(&order).reshape(&shape));
            }
            let all = self.collect(&t.to_bytes())?;
            self.joined(t, &all, t.shape(), axis)
        })
    }

    /// The process with number `i` gets [`piece`] `i` of `axis` of the sum or the mean of all.
    pub fn reduce_scatter(&self, t: &Tensor, axis: isize, how: Combine) -> Result<Tensor> {
        let (axis, dtype) = (axis_of(t, axis), t.dtype());
        let wide = sum_type(dtype)?;
        let sum = self.exchange("reduce_scatter", t, axis, wide, |parts| {
            let add = |a: Tensor, b: Tensor| (&a + &b).to_dtype(wide);
            Ok(no_grad(|| parts.into_iter().reduce(add)).expect("a process"))
        })?;
        Ok(no_grad(|| {
            how.finish(sum.to_device(t.device()), self.size())
                .to_dtype(dtype)
        }))
    }

    /// The process with number `i` gets [`piece`] `i` along `split` of the tensors of all, one after
    /// another along `join`.
    pub fn all_to_all(&self, t: &Tensor, split: isize, join: isize) -> Result<Tensor> {
        let (split, join) = (axis_of(t, split), axis_of(t, join));
        let out = self.exchange("all_to_all", t, split, t.dtype(), |parts| {
            Ok(no_grad(|| {
                Tensor::cat(&parts.iter().collect::<Vec<_>>(), join as isize)
            }))
        })?;
        Ok(out.to_device(t.device()))
    }

    /// Sends piece `i` along `axis` to process `i`, as `dtype`, and gives `f` those received, in
    /// order and on the CPU.
    fn exchange(
        &self,
        what: &str,
        t: &Tensor,
        axis: usize,
        dtype: DType,
        f: impl FnOnce(Vec<Tensor>) -> Result<Tensor>,
    ) -> Result<Tensor> {
        let (n, len) = (self.size(), t.shape()[axis]);
        assert!(
            len >= n,
            "{what}: axis {axis} of {:?} over {n} processes",
            t.shape()
        );
        self.call(tag(what, t.shape(), t.dtype(), axis), |_| {
            let cpu = Device::cpu();
            let host = t.detach().to_device(&cpu).to_dtype(dtype);
            let part = |i: usize| {
                let own = piece(len, n, i);
                host.narrow(axis as isize, own.start, own.len())
            };
            let own = part(self.rank);
            let mut parts = vec![own.clone(); n];
            for step in 1..n {
                let (to, from) = ((self.rank + step) % n, (self.rank + n - step) % n);
                let bytes = self.swap(to, &part(to).to_bytes(), from, dtype.bytes(own.len()))?;
                parts[from] = Tensor::from_bytes(&bytes, own.shape(), dtype, &cpu);
            }
            f(parts)
        })
    }

    fn joined(&self, t: &Tensor, all: &[Vec<u8>], shape: &[usize], axis: usize) -> Result<Tensor> {
        let part = |bytes: &Vec<u8>| Tensor::from_bytes(bytes, shape, t.dtype(), &Device::cpu());
        let parts: Vec<Tensor> = all.iter().map(part).collect();
        let whole = no_grad(|| Tensor::cat(&parts.iter().collect::<Vec<_>>(), axis as isize));
        Ok(whole.to_device(t.device()))
    }

    // ---- models ----

    /// Gives the parameters the values that they have in process 0. Call it before training, and
    /// after loading weights in that process only.
    pub fn sync(&self, params: &[(String, Param)]) -> Result<()> {
        for (_, p) in params {
            p.set(&self.broadcast(&p.get(), 0)?);
        }
        Ok(())
    }

    /// Changes the gradients of a mean over `count` samples, those of this process, into the
    /// gradients of the mean over the samples of all, and returns how many those are. It is what
    /// one process would compute with the whole batch. `count` may be 0, and then `grads` does not
    /// count. A parameter without gradient in some processes gets the mean with 0 for them.
    ///
    /// Parameters that no gradient reaches but that change while training, such as the running
    /// statistics of `BatchNorm`, take the values of process 0.
    pub fn reduce(
        &self,
        params: &[(String, Param)],
        grads: &mut Grads,
        count: usize,
    ) -> Result<usize> {
        if self.size() == 1 {
            return Ok(count);
        }
        let leaves: Vec<Tensor> = params.iter().map(|(_, p)| p.get()).collect();
        let has = |p: &Tensor| (count > 0 && grads.get(p).is_some()) as u64;
        let mut flags = vec![count as u64];
        flags.extend(leaves.iter().map(has));
        let flags = self.sum(&flags)?;
        let total = flags[0] as usize;
        if total == 0 {
            return Err(bad("a batch without samples in any process"));
        }
        let share = count as f32 / total as f32;
        let mut bucket: Vec<(Tensor, Tensor)> = Vec::new();
        let mut size = 0;
        for ((p, (_, param)), has) in leaves.iter().zip(params).zip(&flags[1..]) {
            if *has == 0 {
                if param.requires_grad() {
                    param.set(&self.broadcast(p, 0)?);
                }
                continue;
            }
            let own = grads.get(p).filter(|_| count > 0);
            let g = no_grad(|| match own {
                Some(g) => &g.to_float() * share,
                None => Tensor::zeros(p.shape(), p.device()).to_dtype(p.float_lane()),
            });
            let fits = |(_, last): &(Tensor, Tensor)| {
                size + g.len() <= BUCKET && (last.device(), last.dtype()) == (g.device(), g.dtype())
            };
            if bucket.last().is_some_and(|last| !fits(last)) {
                self.reduce_bucket(std::mem::take(&mut bucket), grads)?;
                size = 0;
            }
            size += g.len();
            bucket.push((p.clone(), g));
        }
        self.reduce_bucket(bucket, grads)?;
        Ok(total)
    }

    /// Adds up gradients in a single message.
    fn reduce_bucket(&self, bucket: Vec<(Tensor, Tensor)>, grads: &mut Grads) -> Result<()> {
        if bucket.is_empty() {
            return Ok(());
        }
        let flat: Vec<Tensor> =
            no_grad(|| bucket.iter().map(|(_, g)| g.reshape(&[g.len()])).collect());
        let flat = no_grad(|| Tensor::cat(&flat.iter().collect::<Vec<_>>(), 0));
        let sum = self.all_reduce(&flat, Combine::Sum)?;
        let mut at = 0;
        for (p, _) in &bucket {
            let g = no_grad(|| {
                sum.narrow(0, at, p.len())
                    .reshape(p.shape())
                    .to_dtype(p.dtype())
            });
            at += p.len();
            grads.insert(p, g);
        }
        Ok(())
    }

    // ---- NCCL and RCCL ----

    #[cfg(not(feature = "native"))]
    fn on_cards(
        &self,
        _: &mut State,
        _: &Tensor,
        _: &[usize],
        _: Collective,
    ) -> Result<Option<Tensor>> {
        Ok(None)
    }

    /// The operation through the library of the vendor, with a result of `shape`. `None` if some
    /// process cannot.
    #[cfg(feature = "native")]
    fn on_cards(
        &self,
        state: &mut State,
        t: &Tensor,
        shape: &[usize],
        what: Collective,
    ) -> Result<Option<Tensor>> {
        use crate::backend::native::Exchange;
        if !state.cards.iter().any(|(d, _)| d == t.device()) {
            let comm = self.meet(t.device())?;
            state.cards.push((t.device().clone(), comm));
        }
        let comm = state
            .cards
            .iter()
            .find(|(d, _)| d == t.device())
            .and_then(|(_, c)| c.as_ref());
        let (Some(comm), Some(card)) = (comm, t.device().native()) else {
            return Ok(None);
        };
        let what = match what {
            Collective::Sum => Exchange::Sum(t.dtype()),
            Collective::Gather => Exchange::Gather,
            Collective::From(root) => Exchange::From(root),
        };
        let buf = t.device().settled(t.buffer());
        let out = card.exchange(comm, what, &buf, t.dtype().words(t.len()))?;
        Ok(Some(Tensor::of_buffer(t.device(), out, shape, t.dtype())))
    }

    /// Makes a group of the cards of all the processes, if every one has the library for them.
    #[cfg(feature = "native")]
    fn meet(&self, device: &Device) -> Result<Option<crate::backend::native::Comm>> {
        let card = device.native().filter(|c| c.has_ccl());
        // CUDA and HIP do not mix.
        let api = card.map_or(0, |_| 1 + device.name().ends_with("(HIP)") as u8);
        let apis = self.collect(&[api])?;
        if api == 0 || apis.iter().any(|a| *a != [api]) {
            return Ok(None);
        }
        let card = card.expect("a card with an API");
        // The library wants a card for each.
        let places = self.collect(&card.place(self.rank))?;
        if (1..places.len()).any(|i| places[..i].contains(&places[i])) {
            return Ok(None);
        }
        // Every step ends with all of them knowing whether it went well.
        let id = if self.rank == 0 {
            card.new_group().ok()
        } else {
            None
        };
        let all = self.collect(id.as_ref().map_or(&[][..], |id| &id[..]))?;
        let Ok(id) = all[0].as_slice().try_into() else {
            return Ok(None);
        };
        let comm = card.join_group(id, self.rank, self.size()).ok();
        let joined = self.collect(&[comm.is_some() as u8])?;
        Ok(comm.filter(|_| joined.iter().all(|j| *j == [1])))
    }
}

#[derive(Clone, Copy)]
#[cfg_attr(not(feature = "native"), allow(dead_code))]
enum Collective {
    Sum,
    Gather,
    From(usize),
}

/// Integers that wrap around, as they do in tensors.
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(transparent)]
struct Wrapping(i32);

impl std::ops::Add for Wrapping {
    type Output = Wrapping;
    fn add(self, other: Wrapping) -> Wrapping {
        Wrapping(self.0.wrapping_add(other.0))
    }
}

/// The type in which tensors of `dtype` are added up.
fn sum_type(dtype: DType) -> Result<DType> {
    match dtype {
        DType::F64 => Ok(DType::F64),
        t if t.is_float() => Ok(DType::F32),
        t if t.bits().is_some_and(|b| b <= 32) && !t.is_small_float() && t != DType::U32 => {
            Ok(DType::I32)
        }
        t => Err(bad(format!("no sum of {t:?} tensors among processes"))),
    }
}

fn axis_of(t: &Tensor, axis: isize) -> usize {
    let d = if axis < 0 {
        axis + t.rank() as isize
    } else {
        axis
    };
    assert!(
        (0..t.rank() as isize).contains(&d),
        "axis {axis} of shape {:?}",
        t.shape()
    );
    d as usize
}

/// Starts `count` processes of this program on this machine, with the same arguments, and joins
/// them. In each of them it returns the [`Group`]. In the first process, which started them, it
/// waits until they end and returns `None`; an error if one failed, and then it stops the others.
///
/// Where `RANK` is already set, as under `torchrun`, it only joins that group.
pub fn launch(count: usize) -> Result<Option<Group>> {
    if std::env::var_os("RANK").is_some() || count <= 1 {
        return Group::from_env().map(Some);
    }
    let program = std::env::current_exe()?;
    let arguments: Vec<_> = std::env::args_os().skip(1).collect();
    let mut command = std::process::Command::new(program);
    command.args(arguments);
    wait_for(start(command, count)?).map(|()| None)
}

/// Starts `count` copies of a program with the variables that [`Group::from_env`] reads.
fn start(mut command: std::process::Command, count: usize) -> Result<Vec<std::process::Child>> {
    // Free now; nobody else on this machine is likely to take it before process 0 does.
    let port = TcpListener::bind(("127.0.0.1", 0))?.local_addr()?.port();
    command
        .env("WORLD_SIZE", count.to_string())
        .env("MASTER_ADDR", "127.0.0.1")
        .env("MASTER_PORT", port.to_string());
    let mut all = Vec::with_capacity(count);
    for rank in 0..count {
        match command
            .env("RANK", rank.to_string())
            .env("LOCAL_RANK", rank.to_string())
            .spawn()
        {
            Ok(child) => all.push(child),
            Err(e) => {
                stop(&mut all);
                return Err(e.into());
            }
        }
    }
    Ok(all)
}

fn stop(children: &mut [std::process::Child]) {
    for c in children {
        // Those that have ended give an error that does not matter.
        let _ = c.kill();
        let _ = c.wait();
    }
}

fn wait_for(mut children: Vec<std::process::Child>) -> Result<()> {
    let mut done = vec![false; children.len()];
    while done.contains(&false) {
        for rank in 0..children.len() {
            if done[rank] {
                continue;
            }
            if let Some(status) = children[rank].try_wait()? {
                done[rank] = true;
                if !status.success() {
                    // The rest notice it too, but may be in the middle of something long.
                    std::thread::sleep(Duration::from_millis(200));
                    stop(&mut children);
                    return Err(bad(format!(
                        "process {rank} of the group ended with {status}"
                    )));
                }
            }
        }
        std::thread::sleep(Duration::from_millis(20));
    }
    Ok(())
}
