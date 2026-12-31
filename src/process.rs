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
//!     let loss = model.forward(&x).square().mean();
//!     let (grads, _) = group.backward(&model.params(), Some(&loss), 32)?;
//!     optimizer.step(&grads);
//! }
//! # Ok(())
//! # }
//! ```
//!
//! The processes talk over TCP, each with every other. Tensors on CUDA or HIP go through NCCL or
//! RCCL where every process has it and a card of its own, and through the host otherwise. Nothing is
//! encrypted and nobody proves who they are, as in PyTorch: use it only in networks that you trust.
//! `forja_remote::group` makes a group whose processes prove that they know a token, with
//! [`Group::connect_guarded`].
//!
//! [`Group::links`] measures the network between the processes.
//!
//! All the processes have to call the same operations in the same order. One that does not, or that
//! ends, makes the others fail instead of waiting for ever; the group cannot be used after an
//! error.

use crate::collective::{Combine, piece};
use crate::links::{Link, Route, SIZES, samples};
use crate::nn::Param;
use crate::tensor::Leaves;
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
/// The same in [`Group::backward`]: fewer, for the first ones to leave soon.
const EARLY_BUCKET: usize = 1 << 22;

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

/// Decides whether whoever is at the other end may join. The flag says whether they came here.
type Guard<'a> = &'a dyn Fn(&TcpStream, bool) -> Result<()>;

/// Waits until `end` for a connection that the guard lets in.
fn accept(listener: &TcpListener, end: Instant, guard: Guard) -> Result<TcpStream> {
    listener.set_nonblocking(true)?;
    loop {
        match listener.accept() {
            Ok((stream, _)) => {
                stream.set_nonblocking(false)?;
                // A stranger does not stop those who are still to come.
                if guard(&stream, true).is_ok() {
                    return ready(stream);
                }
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
fn reach(address: impl ToSocketAddrs + std::fmt::Debug, end: Instant, guard: Guard) -> Result<TcpStream> {
    loop {
        match TcpStream::connect(&address) {
            Ok(stream) => {
                guard(&stream, false)?;
                return ready(stream);
            }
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
        Group::connect_guarded(rank, size, address, |_, _| Ok(()))
    }

    /// [`Group::connect`] where `guard` looks at every connection before anything else goes through
    /// it, to find out who is there. The flag is `true` for the side that listens, and both sides
    /// have to agree on what they say. A connection that comes and gives an error is closed, and the
    /// group goes on waiting; going to a process that gives one is an error. The guard has to give up
    /// by itself on one that says nothing: meanwhile nobody else enters.
    pub fn connect_guarded(
        rank: usize,
        size: usize,
        address: &str,
        guard: impl Fn(&TcpStream, bool) -> Result<()>,
    ) -> Result<Group> {
        let guard: Guard = &guard;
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
                let stream = accept(&listener, end, guard)?;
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
        let first = reach(address, end, guard)?;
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
            let stream = reach(*place, end, guard)?;
            send(&stream, &bytes_of(&[MAGIC, rank as u64]))?;
            *link = Some(stream);
        }
        for _ in rank + 1..size {
            let stream = accept(&listener, end, guard)?;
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

    /// How fast data goes from each process to every other, by the numbers of both; `None` from one
    /// to itself. All of them get the same. The pairs are measured one after another, in about half
    /// a second each, and more on a slow network. Tensors on cards with NCCL or RCCL may go faster.
    pub fn links(&self) -> Result<Vec<Vec<Option<Link>>>> {
        let n = self.size();
        let all = self.call(tag("links", &[], DType::U8, 0), |_| {
            let mut own = Vec::new();
            for a in 0..n {
                for b in a + 1..n {
                    if self.rank == a {
                        for (from, to) in [(a, b), (b, a)] {
                            let samples = ping(self.link(b), from == a)?;
                            own.extend([from as u64, to as u64, samples.len() as u64]);
                            own.extend(samples.iter().flat_map(|s| [s.0 as u64, s.1.to_bits()]));
                        }
                        send(self.link(b), &bytes_of(&[STOP, 0]))?;
                    } else if self.rank == b {
                        pong(self.link(a))?;
                    }
                    // The next pair waits for this one.
                    self.add_up(&mut [0u64])?;
                }
            }
            self.collect(&bytes_of(&own))
        })?;
        let mut table = vec![vec![None; n]; n];
        for theirs in all {
            let words = theirs.as_chunks::<8>().0.iter();
            let mut words = words.map(|w| u64::from_le_bytes(*w));
            while let Some(from) = words.next() {
                let read = (|| {
                    let (to, count) = (words.next()? as usize, words.next()?);
                    let sample = |_| Some((words.next()? as usize, f64::from_bits(words.next()?)));
                    let samples = (0..count).map(sample).collect::<Option<Vec<_>>>()?;
                    let right = samples.iter().all(|s| s.1 > 0.0 && s.1.is_finite());
                    let sizes = samples.windows(2).all(|w| w[0].0 < w[1].0);
                    (right && sizes && count > 1 && (from as usize) < n && to < n)
                        .then_some((to, samples))
                })();
                let (to, samples) = read.ok_or_else(|| bad("times of the network that make no sense"))?;
                table[from as usize][to] = Some(Link::fit(samples, Route::Network));
            }
        }
        Ok(table)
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
        let has = |p: &Tensor| count > 0 && grads.get(p).is_some();
        let (total, _, has) = self.census(count, false, leaves.iter().map(has))?;
        let share = count as f32 / total as f32;
        self.follow(params, &leaves, &has)?;
        for bucket in buckets(&leaves, 0..leaves.len(), &has, BUCKET) {
            let own = |&i: &usize| {
                let g = grads.get(&leaves[i]).filter(|_| count > 0);
                (leaves[i].clone(), scaled(&leaves[i], g, share))
            };
            for (p, g) in self.reduce_bucket(bucket.iter().map(own).collect())? {
                grads.insert(&p, g);
            }
        }
        Ok(total)
    }

    /// `loss.backward()` and [`Group::reduce`] at once: each gradient travels while those of the layers before it are
    /// calculated. Returns the gradients of the mean over the samples of all, and how many those are.
    ///
    /// All the processes call it at the same point, with the loss of their own samples, or `None` and a `count` of 0
    /// without any. The numbers are those of `reduce` but for the last digits, with one difference: a parameter that the
    /// loss is made with, and that gets no gradient, has zeros.
    ///
    /// With custom operations in the graph, such as [`SyncBatchNorm`](crate::nn::SyncBatchNorm), which may talk to the
    /// others while going back, the gradients wait until the end. The functions of [`Tensor::on_gradient`] must not use the
    /// group.
    pub fn backward(
        &self,
        params: &[(String, Param)],
        loss: Option<&Tensor>,
        count: usize,
    ) -> Result<(Grads, usize)> {
        if self.size() == 1 {
            return Ok((loss.map(Tensor::backward).unwrap_or_default(), count));
        }
        let leaves: Vec<Tensor> = params.iter().map(|(_, p)| p.get()).collect();
        let reached = loss.map(Leaves::of);
        let mine = |p: &Tensor| count > 0 && reached.as_ref().is_some_and(|r| r.contains(p));
        let mine: Vec<bool> = leaves.iter().map(mine).collect();
        let foreign = reached.as_ref().is_some_and(|r| r.foreign);
        let (total, foreign, has) = self.census(count, foreign, mine.iter().copied())?;
        let share = count as f32 / total as f32;
        let plan = buckets(&leaves, (0..leaves.len()).rev(), &has, EARLY_BUCKET);
        let (sender, receiver) = std::sync::mpsc::channel::<Option<(Tensor, Tensor)>>();
        let (own, sums) = std::thread::scope(|s| {
            let sums = s.spawn(|| {
                let receiver = receiver;
                let (mut here, mut all) = (Grads::new(), false);
                let mut sums = Vec::new();
                for bucket in &plan {
                    while !all && bucket.iter().any(|&i| mine[i] && here.get(&leaves[i]).is_none()) {
                        match receiver.recv() {
                            Ok(Some((leaf, grad))) => here.insert(&leaf, grad),
                            Ok(None) => all = true,
                            // The pass did not end, and zeros in its place would be wrong gradients for the others.
                            Err(_) => {
                                self.abandon();
                                return Err(bad("the backward pass of this process failed"));
                            }
                        }
                    }
                    let own = |&i: &usize| {
                        let g = here.remove(&leaves[i]);
                        (leaves[i].clone(), scaled(&leaves[i], g.as_ref(), share))
                    };
                    sums.extend(self.reduce_bucket(bucket.iter().map(own).collect())?);
                }
                Ok(sums)
            });
            let sender = sender;
            let known: std::collections::HashSet<u64> = (leaves.iter().zip(&mine)).filter(|(_, m)| **m).map(|(p, _)| p.id()).collect();
            let mut waiting = Vec::new();
            let mut tell = |leaf: &Tensor, grad: &Tensor| {
                if !known.contains(&leaf.id()) {
                    return;
                }
                let message = Some((leaf.clone(), grad.clone()));
                // Nobody receives after an error, which `sums` has.
                if foreign { waiting.push(message) } else { drop(sender.send(message)) }
            };
            let own = match (loss, reached) {
                (Some(loss), Some(reached)) => loss.backward_telling(reached, &mut tell),
                _ => Grads::new(),
            };
            waiting.into_iter().chain([None]).for_each(|m| drop(sender.send(m)));
            (own, sums.join())
        });
        let sums = sums.unwrap_or_else(|panic| std::panic::resume_unwind(panic))?;
        // Those of leaves that are not parameters stay, as in `reduce`.
        let mut grads = if count > 0 { own } else { Grads::new() };
        sums.into_iter().for_each(|(p, g)| grads.insert(&p, g));
        self.follow(params, &leaves, &has)?;
        Ok((grads, total))
    }

    /// The samples of all, whether something is true in any process, and which parameters have a gradient in some.
    fn census(&self, count: usize, any: bool, has: impl Iterator<Item = bool>) -> Result<(usize, bool, Vec<bool>)> {
        let flags: Vec<u64> = [count as u64, any as u64].into_iter().chain(has.map(u64::from)).collect();
        let flags = self.sum(&flags)?;
        if flags[0] == 0 {
            return Err(bad("a batch without samples in any process"));
        }
        Ok((flags[0] as usize, flags[1] > 0, flags[2..].iter().map(|&n| n > 0).collect()))
    }

    /// Takes from process 0 what no gradient reaches and changes while training.
    fn follow(&self, params: &[(String, Param)], leaves: &[Tensor], has: &[bool]) -> Result<()> {
        for (((_, param), p), has) in params.iter().zip(leaves).zip(has) {
            if !has && param.requires_grad() {
                param.set(&self.broadcast(p, 0)?);
            }
        }
        Ok(())
    }

    /// Adds up gradients in a single message.
    fn reduce_bucket(&self, bucket: Vec<(Tensor, Tensor)>) -> Result<Vec<(Tensor, Tensor)>> {
        let flat: Vec<Tensor> =
            no_grad(|| bucket.iter().map(|(_, g)| g.reshape(&[g.len()])).collect());
        let flat = no_grad(|| Tensor::cat(&flat.iter().collect::<Vec<_>>(), 0));
        let sum = self.all_reduce(&flat, Combine::Sum)?;
        let mut at = 0;
        let part = |(p, _): (Tensor, Tensor)| {
            let g = no_grad(|| {
                sum.narrow(0, at, p.len())
                    .reshape(p.shape())
                    .to_dtype(p.dtype())
            });
            at += p.len();
            (p, g)
        };
        Ok(bucket.into_iter().map(part).collect())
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

/// What a process asks another for while it measures the way between them, with a number of bytes.
const TAKE: u64 = 0;
const GIVE: u64 = 1;
const STOP: u64 = 2;

/// Bytes, and the seconds that they take to the other process or from it.
fn ping(link: &TcpStream, there: bool) -> Result<Vec<(usize, f64)>> {
    let data = vec![1u8; SIZES[SIZES.len() - 1]];
    let ask = |bytes: usize| -> Result<Duration> {
        let start = Instant::now();
        if there {
            send(link, &bytes_of(&[TAKE, bytes as u64]))?;
            send(link, &data[..bytes])?;
            numbers::<1>(link)?;
        } else {
            send(link, &bytes_of(&[GIVE, bytes as u64]))?;
            receive(link, bytes)?;
        }
        Ok(start.elapsed())
    };
    let mut all = samples(&SIZES, ask)?;
    // The shortest is a trip there and back, and the others have one half of it too many.
    let half = all[0].1 / 2.0;
    all.iter_mut().for_each(|s| s.1 = (s.1 - half).max(1e-9));
    Ok(all)
}

/// Does what the other one asks for in [`ping`].
fn pong(link: &TcpStream) -> Result<()> {
    let most = SIZES[SIZES.len() - 1];
    loop {
        let [what, bytes] = numbers(link)?;
        let bytes = usize::try_from(bytes).ok().filter(|b| *b <= most);
        match (what, bytes) {
            (STOP, _) => return Ok(()),
            (TAKE, Some(bytes)) => {
                receive(link, bytes)?;
                send(link, &bytes_of(&[0]))?;
            }
            (GIVE, Some(bytes)) => send(link, &vec![1; bytes])?,
            _ => return Err(bad("another process is not measuring the network")),
        }
    }
}

#[derive(Clone, Copy)]
#[cfg_attr(not(feature = "native"), allow(dead_code))]
enum Collective {
    Sum,
    Gather,
    From(usize),
}

/// The parameters of each message, by their numbers, with up to `limit` elements unless one alone has more. All the
/// processes get the same, since it does not depend on their gradients.
fn buckets(leaves: &[Tensor], order: impl Iterator<Item = usize>, has: &[bool], limit: usize) -> Vec<Vec<usize>> {
    let mut out: Vec<Vec<usize>> = Vec::new();
    let (mut size, mut seen) = (0, std::collections::HashSet::new());
    // Two layers may share a parameter.
    for i in order.filter(|&i| has[i] && seen.insert(leaves[i].id())) {
        let (p, kind) = (&leaves[i], |p: &Tensor| (p.device().clone(), p.float_lane()));
        match out.last_mut() {
            Some(last) if size + p.len() <= limit && kind(&leaves[last[0]]) == kind(p) => last.push(i),
            _ => {
                out.push(vec![i]);
                size = 0;
            }
        }
        size += p.len();
    }
    out
}

/// What this process adds to the gradient of `p`.
fn scaled(p: &Tensor, g: Option<&Tensor>, share: f32) -> Tensor {
    no_grad(|| match g {
        Some(g) => &g.to_float() * share,
        None => Tensor::zeros(p.shape(), p.device()).to_dtype(p.float_lane()),
    })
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
