//! A client that is connected: one thread reads what it asks, and another one for each device does
//! it, in order.

use crate::call::{Call, Code};
use crate::check::{Groups, Kind, group, row_words, rows_in_range, writable};
use crate::auth::Nonce;
use crate::link::{Traffic, lock};
use crate::loan::{self, Loan};
use crate::message::*;
use crate::server::Rules;
use crate::socket::{Socket, Writer};
use crate::wire::{Input, Wire, malformed, put_words};
use forja::backend::{Backend, Buf, Kernel, Step, View, Wgsl, caught, known_kernel};
use forja::{Device, Error};
use std::collections::{HashMap, VecDeque};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, PoisonError, Weak};

/// Bytes of requests that wait for a device before the client has to.
const WAITING: usize = 64 << 20;
/// Kernels that clients may leave in a server.
const FOREIGN: usize = 1024;

/// What a client calls by a number.
enum Held {
    Words {
        buf: Buf,
        words: usize,
    },
    Groups {
        groups: Groups,
        count: usize,
        rows: usize,
    },
    /// What it should be could not be computed, and neither can what needs it.
    Failed(Failure),
}

impl Held {
    fn bytes(&self) -> u64 {
        match self {
            Held::Words { words, .. } => 4 * *words as u64,
            Held::Groups { count, rows, .. } => 4 * (count + rows) as u64,
            Held::Failed(_) => 0,
        }
    }
}

/// The tensors of a client on one device.
pub struct Shelf<'a> {
    rules: &'a Rules,
    device: &'a Device,
    host: bool,
    held: HashMap<u64, Held>,
    /// Tensors of which only a part has come, with the words that they will have.
    coming: HashMap<u64, (Vec<u32>, usize)>,
    /// The tensors that other servers have not taken yet, with their bytes.
    lent: Vec<(u64, u64, Weak<Loan>)>,
    used: u64,
    peak: u64,
    limit: u64,
    /// The first failure that the client does not know of.
    failure: Option<Failure>,
}

/// Runs what a device does, which must not take the server with it.
fn guarded<T>(f: impl FnOnce() -> T) -> Result<T, Failure> {
    match catch_unwind(AssertUnwindSafe(|| caught(f))) {
        Ok(done) => done.map_err(Failure::from),
        Err(panic) => {
            let text = panic.downcast_ref::<String>().cloned();
            let text = text.or_else(|| panic.downcast_ref::<&str>().map(|s| s.to_string()));
            let text = text.unwrap_or_else(|| "it panicked".into());
            Err(Failure::new(format!("the device refused: {text}")))
        }
    }
}

impl<'a> Shelf<'a> {
    pub fn for_each(rules: &'a Rules) -> Vec<Shelf<'a>> {
        let shelf = |(device, offer): (&'a Device, &Offer)| {
            let total = || device.free_memory().map_or(8 << 30, |m| m.total / 5 * 4);
            Shelf {
                rules,
                device,
                host: offer.host,
                held: HashMap::new(),
                coming: HashMap::new(),
                lent: Vec::new(),
                used: 0,
                peak: 0,
                limit: rules.limits.memory.unwrap_or_else(total),
                failure: None,
            }
        };
        rules.devices.iter().zip(&rules.offers).map(shelf).collect()
    }

    fn backend(&self) -> &'a dyn Backend {
        self.device.backend()
    }

    /// Bytes of the lent tensors that the client has freed, and that are still there.
    fn owed(&self) -> u64 {
        let loans = self.lent.iter().filter_map(|(id, bytes, loan)| Some((id, bytes, loan.upgrade()?)));
        let freed = loans.filter(|(id, _, loan)| match self.held.get(id) {
            Some(Held::Words { buf, .. }) => !Arc::ptr_eq(buf, &loan.buf),
            _ => true,
        });
        freed.map(|(_, bytes, _)| bytes).sum()
    }

    /// Lends a tensor to whoever comes with the permit.
    fn lend(&mut self, id: u64, words: usize) -> Result<Nonce, Failure> {
        self.lent.retain(|(_, _, loan)| loan.strong_count() > 0);
        if self.lent.len() >= self.rules.limits.tensors {
            return Err(Failure::new("too many tensors wait for other servers"));
        }
        let (device, buf) = (self.device.clone(), self.tensor(id, words)?.clone());
        let loan = Arc::new(Loan { device, buf, words });
        let bytes = self.held[&id].bytes();
        self.lent.push((id, bytes, Arc::downgrade(&loan)));
        self.rules.loans.lend(loan).map_err(Failure::from)
    }

    /// Brings a tensor from another server.
    fn fetch(&self, address: &str, permit: Nonce, words: usize) -> Result<Held, Failure> {
        if !self.rules.peers.iter().any(|p| p == address) {
            return Err(Failure::new(format!("this server does not connect to {address}")));
        }
        self.room(words)?;
        let data = loan::fetch(address, permit, words)?;
        let buf = guarded(|| self.backend().upload(data))?;
        Ok(Held::Words { buf, words })
    }

    /// Whether so many words more fit in what the client may take.
    fn room(&self, words: usize) -> Result<(), Failure> {
        if self.used + self.owed() + 4 * words as u64 > self.limit {
            let why = format!(
                "{} bytes more than the {} that the server lends to each client, with {} in use",
                4 * words,
                self.limit,
                self.used
            );
            return Err(Failure { memory: true, why });
        }
        if self.held.len() >= self.rules.limits.tensors {
            let most = self.rules.limits.tensors;
            let why = format!("the server keeps {most} tensors for each client, and no more");
            return Err(Failure { memory: true, why });
        }
        Ok(())
    }

    fn keep(&mut self, id: u64, held: Held) {
        // Nobody asks for number 0.
        if id == 0 {
            return;
        }
        self.used += held.bytes();
        self.peak = self.peak.max(self.used);
        if let Some(old) = self.held.insert(id, held) {
            self.used -= old.bytes();
        }
    }

    /// Keeps a result, or its failure for whoever needs it and for the next [`Request::Sync`].
    fn settle(&mut self, id: u64, result: Result<Held, Failure>) {
        let held = result.unwrap_or_else(|failure| {
            self.failure.get_or_insert_with(|| failure.clone());
            Held::Failed(failure)
        });
        self.keep(id, held);
    }

    fn find(&self, id: u64) -> Result<&Held, Failure> {
        match self.held.get(&id) {
            Some(Held::Failed(f)) => Err(f.clone()),
            Some(held) => Ok(held),
            None => Err(Failure::new("no tensor with that number")),
        }
    }

    /// A tensor of at least so many words.
    fn tensor(&self, id: u64, at_least: usize) -> Result<&Buf, Failure> {
        match self.find(id)? {
            Held::Words { buf, words } if *words >= at_least => Ok(buf),
            _ => Err(Failure::new("a tensor shorter than what is asked of it")),
        }
    }

    /// Runs an operation. `None` if the device does not have it.
    fn run(&self, inputs: &[u64], call: &Call) -> Result<Option<Held>, Failure> {
        let held: Vec<&Held> = inputs
            .iter()
            .map(|id| self.find(*id))
            .collect::<Result<_, _>>()?;
        let kind = |h: &&Held| match h {
            Held::Words { words, .. } => Kind::Words(*words),
            Held::Groups { count, rows, .. } => Kind::Groups {
                count: *count,
                rows: *rows,
            },
            Held::Failed(_) => unreachable!("these are not found"),
        };
        let kinds: Vec<Kind> = held.iter().map(kind).collect();
        let gives = call.check(&kinds).ok_or_else(|| {
            let mut told = format!("{call:?}");
            told.truncate(told.char_indices().nth(200).map_or(told.len(), |c| c.0));
            Failure::new(format!(
                "an operation that does not fit its tensors: {told}"
            ))
        })?;
        self.room(match gives {
            Kind::Words(words) => words,
            Kind::Groups { count, rows } => count + rows,
        })?;
        let bufs: Vec<&Buf> = held
            .iter()
            .filter_map(|h| {
                if let Held::Words { buf, .. } = h {
                    Some(buf)
                } else {
                    None
                }
            })
            .collect();
        let b = self.backend();
        let words = |i: usize| match kinds[i] {
            Kind::Words(n) => n,
            Kind::Groups { .. } => 0,
        };
        match (call, gives) {
            (Call::Group { .. }, Kind::Groups { count, rows }) => {
                let groups = guarded(|| group(b, bufs[0], count, rows))?;
                Ok(Some(Held::Groups {
                    groups,
                    count,
                    rows,
                }))
            }
            (&Call::ReduceGroups { op, rows, width }, Kind::Words(words)) => {
                let Held::Groups { groups, .. } = held[1] else {
                    unreachable!("checked");
                };
                let buf = guarded(|| match groups {
                    Groups::Device(g) => b.reduce_groups(op, bufs[0], g, rows, width),
                    Groups::Host(idx) => b.select_reduce(op, bufs[0], idx, rows, width),
                })?;
                Ok(Some(Held::Words { buf, words }))
            }
            (
                Call::Custom {
                    name, params, code, ..
                },
                Kind::Words(out),
            ) => {
                let sizes: Vec<usize> = (0..kinds.len()).map(words).collect();
                let kernel = self.kernel(name, code.as_ref(), &sizes, params, out)?;
                let run = |k: Kernel| guarded(|| b.custom(&k, &bufs, params, out));
                let buf = kernel.map(run).transpose()?.flatten();
                Ok(buf.map(|buf| Held::Words { buf, words: out }))
            }
            (call, Kind::Words(out)) => {
                let buf = guarded(|| call.run(b, &bufs, words))?;
                Ok(buf.map(|buf| Held::Words { buf, words: out }))
            }
            _ => unreachable!("only a group gives groups"),
        }
    }

    /// The kernel with a name, after checking that the launch stays inside its buffers, if the
    /// server has it or takes the code.
    fn kernel(
        &self,
        name: &str,
        code: Option<&Code>,
        inputs: &[usize],
        params: &[u32],
        out: usize,
    ) -> Result<Option<Kernel>, Failure> {
        let own = known_kernel(name);
        let (kernel, fits) = if let Some(k) = &own {
            // One that this device has no form for is not refused: it is not there.
            let missing = if self.host {
                k.kernel.cpu.is_none()
            } else {
                k.kernel.c.is_none()
            };
            if missing {
                return Ok(None);
            }
            (k.kernel, k.fits(inputs, params, out, self.host))
        } else if let Some((kernel, fits)) = self.rules.known.get(name) {
            (kernel, fits(inputs, params, out))
        } else {
            return self.foreign(name, code);
        };
        if !fits {
            let why = format!("a launch of {name} that does not fit its tensors");
            return Err(Failure::new(why));
        }
        Ok(Some(kernel.clone()))
    }

    /// A kernel of a client.
    fn foreign(&self, name: &str, code: Option<&Code>) -> Result<Option<Kernel>, Failure> {
        if !self.rules.trusting {
            return Ok(None);
        }
        let mut all = lock(&self.rules.foreign);
        let Some(code) = code else {
            return Ok(all.get(name).cloned());
        };
        if let Some(k) = all.get(name) {
            // The device would run the first one.
            if Code::of(k) != *code {
                let why = format!("the server has another kernel called {name}: rename it");
                return Err(Failure::new(why));
            }
            return Ok(Some(k.clone()));
        }
        if all.len() >= FOREIGN {
            return Err(Failure::new("the server has as many kernels as it takes"));
        }
        let wgsl = code
            .wgsl
            .clone()
            .map(|(output, inputs, body, functions)| Wgsl {
                output,
                inputs,
                body,
                functions,
            });
        let kernel = Kernel {
            name: name.into(),
            cpu: None,
            wgsl,
            c: code.c.clone(),
            ptx: code.ptx.clone(),
        };
        all.insert(name.into(), kernel.clone());
        Ok(Some(kernel))
    }

    /// Writes over a tensor. False if the device cannot, which leaves the tensor as it was.
    fn write(&mut self, to: u64, from: u64, view: &View) -> Result<bool, Failure> {
        let &Held::Words { words, .. } = self.find(to)? else {
            return Err(Failure::new("only a tensor can be written"));
        };
        let wrong = || Failure::new("a write that does not fit its tensors");
        let src = self
            .tensor(from, writable(view, words).ok_or_else(wrong)?)?
            .clone();
        let b = self.backend();
        self.overwrite(to, words, |dst| b.write(dst, &src, view))
    }

    /// The same for some rows, whose places are in the tensor `at`.
    fn write_rows(&mut self, [to, from, at]: [u64; 3], sizes: [usize; 4]) -> Result<bool, Failure> {
        let &Held::Words { words, .. } = self.find(to)? else {
            return Err(Failure::new("only a tensor can be written"));
        };
        let wrong = || Failure::new("a write that does not fit its tensors");
        let [whole, rows, places] = row_words(sizes).ok_or_else(wrong)?;
        if whole > words {
            return Err(wrong());
        }
        let src = self.tensor(from, rows)?.clone();
        let at = self.tensor(at, places)?.clone();
        let b = self.backend();
        let at = guarded(|| rows_in_range(b, &at, sizes[1], sizes[2]))?;
        self.overwrite(to, words, |dst| b.write_rows(dst, &src, &at, sizes))
    }

    /// Whether the device has a step of an optimizer, tried on tensors of its own.
    fn optimizes(&self, step: &Step) -> Result<bool, Failure> {
        let b = self.backend();
        guarded(|| {
            let one = || b.upload(vec![1f32.to_bits(); 2]);
            let mut states: Vec<Buf> = (0..step.states()).map(|_| one()).collect();
            b.optimize(step, &mut one(), &mut states.iter_mut().collect::<Vec<_>>(), &one(), 2)
        })
    }

    /// One step over `len` weights. If it fails, so do the weights and the state from then on.
    fn optimize(
        &mut self,
        step: &Step,
        [to, from, g]: [u64; 3],
        states: &[u64],
        len: usize,
    ) -> Result<(), Failure> {
        let mut written = states.to_vec();
        written.push(to);
        written.sort_unstable();
        let twice = written.windows(2).any(|w| w[0] == w[1]) || states.contains(&from);
        if twice || len == 0 || states.len() != step.states() {
            return Err(Failure::new("a step of an optimizer that does not fit its tensors"));
        }
        for &id in states.iter().chain([&from, &g]) {
            self.tensor(id, len)?;
        }
        if to != from {
            self.room(len)?;
        }
        let g = self.tensor(g, len)?.clone();
        let mut w = self.tensor(from, len)?.clone();
        // Out of the shelf, so that the device sees that nobody else has them.
        let mut lift = |id: u64| {
            let held = self.held.remove(&id).expect("it was found");
            self.used -= held.bytes();
            let Held::Words { buf, words } = held else { unreachable!("it was found") };
            (buf, words)
        };
        if to == from {
            w = lift(from).0;
        }
        let mut lifted: Vec<(Buf, usize)> = states.iter().map(|&id| lift(id)).collect();
        let b = self.backend();
        let done = guarded(|| {
            // One that the device shares, as it does with single words, becomes a copy.
            let mut own: Vec<&mut Buf> = lifted.iter_mut().map(|s| &mut s.0).collect();
            if !b.optimize(step, &mut w, &mut own, &g, len) {
                std::panic::panic_any(String::from("the device does not have this optimizer any more"));
            }
            (w, lifted)
        });
        match done {
            Ok((w, lifted)) => {
                for (&id, (buf, words)) in states.iter().zip(lifted) {
                    self.keep(id, Held::Words { buf, words });
                }
                // A new buffer has room for just the weights.
                self.keep(to, Held::Words { buf: w, words: len });
                Ok(())
            }
            Err(f) => {
                states.iter().for_each(|&id| self.keep(id, Held::Failed(f.clone())));
                Err(f)
            }
        }
    }

    /// Lets `write` change a tensor of so many words.
    fn overwrite(
        &mut self,
        to: u64,
        words: usize,
        write: impl Fn(&mut Buf) -> bool,
    ) -> Result<bool, Failure> {
        let Some(Held::Words { mut buf, .. }) = self.held.remove(&to) else {
            unreachable!("it was found");
        };
        self.used -= 4 * words as u64;
        let b = self.backend();
        let done = guarded(|| {
            if write(&mut buf) {
                return (buf, true);
            }
            // The device may share it, as it does with single words, or keep it for a kernel
            // that it has not launched. The client has the only handle, so a copy is as good.
            let whole = View {
                offset: 0,
                sizes: vec![words],
                strides: vec![1],
            };
            let mut copy = b.gather(&buf, &whole);
            let written = write(&mut copy);
            (if written { copy } else { buf }, written)
        });
        match done {
            Ok((buf, written)) => {
                self.keep(to, Held::Words { buf, words });
                Ok(written)
            }
            Err(f) => {
                self.keep(to, Held::Failed(f.clone()));
                Err(f)
            }
        }
    }

    fn part(&mut self, id: u64, data: Vec<u32>) -> forja::Result<()> {
        // The rest of a tensor that had no room.
        let Some((words, len)) = self.coming.get_mut(&id) else {
            return if self.held.contains_key(&id) {
                Ok(())
            } else {
                Err(malformed())
            };
        };
        if data.is_empty() && *len > 0 || words.len() + data.len() > *len {
            return Err(malformed());
        }
        if words.is_empty() {
            *words = data;
        } else {
            words.extend(data);
        }
        if words.len() == *len {
            let (words, len) = self.coming.remove(&id).expect("it is there");
            self.used -= 4 * len as u64;
            let b = self.backend();
            let done = guarded(|| b.upload(words));
            self.settle(id, done.map(|buf| Held::Words { buf, words: len }));
        }
        Ok(())
    }

    /// Does what a client asks. An error is of a client that does not follow the protocol.
    fn attend(&mut self, request: Request, line: &Line) -> forja::Result<()> {
        let done = |ask: u32, result: Result<Reply, Failure>| {
            line.send(&result.unwrap_or_else(|failure| Reply::Failed { ask, failure }))
        };
        match request {
            Request::Upload {
                to, words, data, ..
            } => match self.room(words) {
                Ok(()) => {
                    // From now on, so that several at once do not go over it.
                    self.used += 4 * words as u64;
                    self.peak = self.peak.max(self.used);
                    self.coming.insert(to, (Vec::new(), words));
                    self.part(to, data.0)?;
                }
                Err(f) => self.settle(to, Err(f)),
            },
            Request::More { id, data, .. } => self.part(id, data.0)?,
            Request::Free { id, .. } => {
                if let Some(old) = self.held.remove(&id) {
                    self.used -= old.bytes();
                }
            }
            Request::Run {
                to,
                inputs,
                ask,
                call,
                ..
            } => {
                let result = self.run(&inputs, &call);
                if ask == 0 {
                    let gone = || {
                        let name = format!("{call:?}");
                        let name = name.split([' ', '{', '(']).next().unwrap_or_default();
                        Failure::new(format!("the device does not have the operation {name} any more"))
                    };
                    self.settle(to, result.and_then(|held| held.ok_or_else(gone)));
                    return Ok(());
                }
                let has = result.map(|held| {
                    let yes = held.is_some();
                    if let Some(held) = held {
                        self.keep(to, held);
                    }
                    Reply::Has { ask, yes }
                });
                done(ask, has)?;
            }
            Request::Write {
                to,
                from,
                view,
                ask,
                ..
            } => {
                let result = self.write(to, from, &view);
                if ask != 0 {
                    done(ask, result.map(|yes| Reply::Has { ask, yes }))?;
                } else if let Err(f) = result {
                    self.settle(to, Err(f));
                }
            }
            Request::WriteRows {
                to,
                from,
                at,
                sizes,
                ask,
                ..
            } => {
                let result = self.write_rows([to, from, at], sizes);
                if ask != 0 {
                    done(ask, result.map(|yes| Reply::Has { ask, yes }))?;
                } else if let Err(f) = result {
                    self.settle(to, Err(f));
                }
            }
            Request::Optimize {
                update,
                to,
                from,
                states,
                g,
                len,
                ask,
                ..
            } => {
                let step = update.into();
                if ask != 0 {
                    done(ask, self.optimizes(&step).map(|yes| Reply::Has { ask, yes }))?;
                } else if let Err(f) = self.optimize(&step, [to, from, g], &states, len) {
                    self.settle(to, Err(f));
                }
            }
            Request::Read { id, words, ask, .. } => {
                let b = self.backend();
                let data = self
                    .tensor(id, words)
                    .and_then(|buf| guarded(|| b.download(buf, words)));
                match data {
                    Ok(data) => line.data(ask, &data)?,
                    Err(f) => {
                        // The client knows now.
                        self.failure.take_if(|first| *first == f);
                        done(ask, Err(f))?;
                    }
                }
            }
            Request::Sync { ask, .. } => {
                let b = self.backend();
                let result = guarded(|| b.sync()).and_then(|r| r.map_err(Failure::from));
                let result = self.failure.take().map_or(result, Err);
                done(ask, result.map(|()| Reply::Done { ask }))?;
            }
            Request::Flush { .. } => {
                let b = self.backend();
                let result = guarded(|| b.flush()).and_then(|r| r.map_err(Failure::from));
                if let Err(f) = result {
                    self.failure.get_or_insert(f);
                }
            }
            Request::Release { ask, .. } => {
                let b = self.backend();
                let result = guarded(|| b.release_memory()).and_then(|r| r.map_err(Failure::from));
                done(ask, result.map(|()| Reply::Done { ask }))?;
            }
            Request::Memory { ask, .. } => {
                let own = self.limit - self.used.min(self.limit);
                let memory = guarded(|| self.device.free_memory()).map(|m| Reply::Memory {
                    ask,
                    memory: m.map(|m| [m.total, m.free.min(own)]),
                });
                done(ask, memory)?;
            }
            Request::Usage { ask, .. } => {
                let usage = [self.used, self.peak, self.limit];
                line.send(&Reply::Usage { ask, usage })?;
            }
            Request::Half { ty, ask, .. } => {
                let b = self.backend();
                let has = guarded(|| b.half_products(ty));
                done(ask, has.map(|yes| Reply::Has { ask, yes }))?;
            }
            Request::Lend { id, words, ask, .. } => {
                let permit = self.lend(id, words);
                done(ask, permit.map(|permit| Reply::Permit { ask, permit }))?;
            }
            Request::Fetch {
                to,
                words,
                address,
                permit,
                ..
            } => {
                let result = self.fetch(&address, permit, words);
                self.settle(to, result);
            }
            Request::Copy { .. } | Request::Ping { .. } => unreachable!("not for a device"),
        }
        Ok(())
    }
}

/// What a session answers through.
struct Line {
    to: Mutex<Writer>,
    sent: AtomicU64,
    /// Why it ended, if it was for something wrong.
    why: Mutex<Option<String>>,
    ended: AtomicBool,
}

impl Line {
    fn frame(&self, bytes: &[u8]) -> forja::Result<()> {
        lock(&self.to).write(bytes)?;
        self.sent
            .fetch_add(bytes.len() as u64 + 4, Ordering::Relaxed);
        Ok(())
    }
    fn send(&self, reply: &Reply) -> forja::Result<()> {
        self.frame(&encoded(reply))
    }
    fn data(&self, ask: u32, words: &[u32]) -> forja::Result<()> {
        let part = |words: &[u32]| {
            // `Reply::Data`, without copying the words first.
            let mut bytes = Vec::with_capacity(4 * words.len() + 16);
            bytes.push(2);
            ask.put(&mut bytes);
            put_words(words, &mut bytes);
            self.frame(&bytes)
        };
        if words.is_empty() {
            return part(words);
        }
        words.chunks(PART).try_for_each(part)
    }
    /// Closes the connection for something that the client did wrong or that broke it.
    fn end(&self, e: Error) {
        if self.ended.swap(true, Ordering::AcqRel) {
            return;
        }
        let why = e.to_string();
        *lock(&self.why) = Some(why.clone());
        let failure = Failure::new(why);
        let _ = self.send(&Reply::Failed { ask: 0, failure });
        lock(&self.to).close();
    }
}

/// A tensor on its way from one device to another of the server.
#[derive(Default)]
struct Passing {
    tensor: Mutex<Option<Result<Buf, Failure>>>,
    came: Condvar,
}

// They wait in a queue that is seldom long, so their size does not matter.
#[allow(clippy::large_enum_variant)]
enum Job {
    Request(Request),
    Give {
        id: u64,
        words: usize,
        to: Arc<Passing>,
    },
    Take {
        from: usize,
        words: usize,
        what: Arc<Passing>,
        to: u64,
    },
}

#[derive(Default)]
struct Pending {
    /// With the bytes that each one takes.
    jobs: VecDeque<(Job, usize)>,
    bytes: usize,
    closed: bool,
}

/// What waits for a device.
#[derive(Default)]
struct Queue {
    jobs: Mutex<Pending>,
    changed: Condvar,
}

impl Queue {
    fn push(&self, job: Job, bytes: usize) {
        let mut jobs = lock(&self.jobs);
        while jobs.bytes > WAITING {
            jobs = self
                .changed
                .wait(jobs)
                .unwrap_or_else(PoisonError::into_inner);
        }
        jobs.jobs.push_back((job, bytes));
        jobs.bytes += bytes;
        self.changed.notify_all();
    }
    fn close(&self) {
        lock(&self.jobs).closed = true;
        self.changed.notify_all();
    }
    /// `None` once it is closed and empty.
    fn pop(&self) -> Option<Job> {
        let mut jobs = lock(&self.jobs);
        loop {
            if let Some((job, bytes)) = jobs.jobs.pop_front() {
                jobs.bytes -= bytes;
                // Only somebody who waits for room needs to know.
                if jobs.bytes <= WAITING && jobs.bytes + bytes > WAITING {
                    self.changed.notify_all();
                }
                return Some(job);
            }
            if jobs.closed {
                return None;
            }
            jobs = self
                .changed
                .wait(jobs)
                .unwrap_or_else(PoisonError::into_inner);
        }
    }
}

/// Does the jobs of one device until the session ends.
fn work(mut shelf: Shelf, queue: &Queue, line: &Line, devices: &[Device]) {
    while let Some(job) = queue.pop() {
        let ended = line.ended.load(Ordering::Acquire);
        match job {
            Job::Request(request) => {
                if !ended && let Err(e) = shelf.attend(request, line) {
                    line.end(e);
                }
            }
            // These also when it ends, because another device may be waiting.
            Job::Give { id, words, to } => {
                *lock(&to.tensor) = Some(shelf.tensor(id, words).cloned());
                to.came.notify_all();
            }
            Job::Take {
                from,
                words,
                what,
                to,
            } => {
                let mut tensor = lock(&what.tensor);
                let buf = loop {
                    if let Some(buf) = tensor.take() {
                        break buf;
                    }
                    tensor = what
                        .came
                        .wait(tensor)
                        .unwrap_or_else(PoisonError::into_inner);
                };
                let copy = |buf: Buf| {
                    shelf.room(words)?;
                    let buf = guarded(|| shelf.device.receive(&devices[from], &buf, words))?;
                    Ok(Held::Words { buf, words })
                };
                let done = buf.and_then(copy);
                shelf.settle(to, done);
            }
        }
    }
}

/// The queue of a request and roughly what it takes there.
fn place(request: &Request) -> Option<(usize, usize)> {
    let (device, bytes) = match request {
        Request::Upload { device, data, .. } | Request::More { device, data, .. } => {
            (device, 4 * data.0.len())
        }
        Request::Run { device, call, .. } => (
            device,
            match call {
                Call::Select { idx, .. } | Call::SelectReduce { idx, .. } => 4 * idx.len(),
                _ => 0,
            },
        ),
        Request::Free { device, .. }
        | Request::Write { device, .. }
        | Request::WriteRows { device, .. }
        | Request::Optimize { device, .. }
        | Request::Read { device, .. }
        | Request::Sync { device, .. }
        | Request::Flush { device }
        | Request::Release { device, .. }
        | Request::Memory { device, .. }
        | Request::Usage { device, .. }
        | Request::Half { device, .. }
        | Request::Lend { device, .. }
        | Request::Fetch { device, .. } => (device, 0),
        Request::Copy { .. } | Request::Ping { .. } => return None,
    };
    Some((*device as usize, bytes + 256))
}

/// Sends the tensor of a permit to another server. Its bytes, or why not.
pub fn give(socket: Socket, rules: &Rules, permit: &Nonce) -> Result<u64, String> {
    let line = Line {
        to: Mutex::new(socket.split().1),
        sent: AtomicU64::new(0),
        why: Mutex::default(),
        ended: AtomicBool::new(false),
    };
    let data = rules.loans.claim(permit).ok_or_else(|| Failure::new("a permit that is not good any more"));
    let data = data.and_then(|loan| guarded(|| loan.device.backend().download(&loan.buf, loan.words)));
    match data {
        Ok(data) => line.data(1, &data).map(|()| 4 * data.len() as u64).map_err(|e| e.to_string()),
        Err(failure) => {
            let why = failure.why.clone();
            let _ = line.send(&Reply::Failed { ask: 1, failure });
            Err(why)
        }
    }
}

/// Serves a client until it leaves. What has gone through, and why it ended if something was wrong.
pub fn run(socket: Socket, rules: &Rules, shelves: Vec<Shelf>) -> (Traffic, Option<String>) {
    let (mut from, to) = socket.split();
    let line = Line {
        to: Mutex::new(to),
        sent: AtomicU64::new(0),
        why: Mutex::default(),
        ended: AtomicBool::new(false),
    };
    let queues: Vec<Queue> = shelves.iter().map(|_| Queue::default()).collect();
    let mut traffic = Traffic::default();
    std::thread::scope(|s| {
        for (shelf, queue) in shelves.into_iter().zip(&queues) {
            let line = &line;
            s.spawn(move || work(shelf, queue, line, &rules.devices));
        }
        let mut read = || -> forja::Result<()> {
            let mut pong = |data: &[u8]| lock(&line.to).pong(data);
            while let Some(frame) = from.next(&mut pong)? {
                traffic.received_bytes += frame.len() as u64 + 4;
                let mut input = Input(&frame);
                while !input.0.is_empty() {
                    let request = Request::take(&mut input)?;
                    traffic.requests += 1;
                    match request {
                        Request::Ping { ask } => line.send(&Reply::Done { ask })?,
                        Request::Copy {
                            device,
                            id,
                            words,
                            other,
                            to,
                        } => {
                            let (from, other) = (device as usize, other as usize);
                            let here = queues.get(from).zip(queues.get(other));
                            let (source, target) = here.ok_or_else(malformed)?;
                            // The one that gives comes first, so nobody waits for what is behind.
                            let what = Arc::new(Passing::default());
                            let give = Job::Give {
                                id,
                                words,
                                to: what.clone(),
                            };
                            source.push(give, 256);
                            let take = Job::Take {
                                from,
                                words,
                                what,
                                to,
                            };
                            target.push(take, 256);
                        }
                        request => {
                            let (device, bytes) = place(&request).expect("it is for a device");
                            let queue = queues.get(device).ok_or_else(malformed)?;
                            queue.push(Job::Request(request), bytes);
                        }
                    }
                }
            }
            Ok(())
        };
        let ended = read();
        match ended {
            // One that closes its connection leaves; there is nobody to tell anything.
            Err(e) if !matches!(e, Error::Io(_)) => line.end(e),
            Err(e) => {
                if !line.ended.swap(true, Ordering::AcqRel) {
                    *lock(&line.why) = Some(e.to_string());
                }
            }
            Ok(()) => line.ended.store(true, Ordering::Release),
        }
        queues.iter().for_each(Queue::close);
    });
    traffic.sent_bytes = line.sent.load(Ordering::Relaxed);
    let why = lock(&line.why).take();
    (traffic, why)
}

/// Clients that do not follow the rules, which only somebody inside can write.
#[cfg(test)]
mod tests {
    use super::*;
    use crate::tcp::{read_frame, write_frame};
    use crate::wire::Words;
    use crate::{Host, Limits, Options, Server, Serving};
    use forja::backend::{Binary, Conv, MatMul, Reduce, Unary};
    use forja::{DType, Rng, Tensor};
    use std::io::{Read, Write};
    use std::net::TcpStream;

    fn serve() -> Serving {
        let limits = Limits {
            memory: Some(64 << 20),
            tensors: 100,
            ..Limits::default()
        };
        // The devices of the tests, or the CPU.
        let ids = std::env::var("FORJA_TEST_DEVICES").unwrap_or("cpu".into());
        let devices = ids.split(',').map(|id| Device::open(id).unwrap());
        let server = Server::new(devices).unwrap().limits(limits);
        server
            .origin("https://example.org")
            .listen("127.0.0.1:0")
            .unwrap()
    }

    /// A connection where the test writes every byte.
    struct Raw {
        stream: TcpStream,
        web: bool,
    }

    impl Raw {
        fn new(serving: &Serving, web: bool) -> Raw {
            let mut stream = TcpStream::connect(serving.address()).unwrap();
            stream
                .set_read_timeout(Some(std::time::Duration::from_secs(60)))
                .unwrap();
            if web {
                let request = "GET / HTTP/1.1\r\nUpgrade: websocket\r\nOrigin: https://example.org\r\n\
                               Sec-WebSocket-Version: 13\r\nSec-WebSocket-Key: abc\r\n\r\n";
                stream.write_all(request.as_bytes()).unwrap();
                let mut answer = Vec::new();
                while !answer.ends_with(b"\r\n\r\n") {
                    let mut b = [0];
                    stream.read_exact(&mut b).unwrap();
                    answer.push(b[0]);
                }
                assert!(answer.starts_with(b"HTTP/1.1 101"));
            } else {
                stream.write_all(&MAGIC).unwrap();
            }
            let mut raw = Raw { stream, web };
            raw.send(&encoded(&Hello::New {
                version: VERSION,
                name: "raw".into(),
                nonce: [0; 32],
            }));
            let hello: Greeting = decoded(&raw.receive().unwrap()).unwrap();
            assert!(matches!(hello, Greeting::Challenge { token: false, .. }));
            raw.send(&encoded(&Proof::Mac { mac: [0; 32] }));
            assert!(matches!(
                decoded(&raw.receive().unwrap()).unwrap(),
                Welcome::Come { kernels: false, .. }
            ));
            raw
        }

        fn send(&mut self, frame: &[u8]) {
            if !self.web {
                // The server may have closed it.
                let _ = write_frame(&mut self.stream, frame);
                return;
            }
            let mut all = vec![0x82, 255];
            all.extend((frame.len() as u64).to_be_bytes());
            let mask = [9, 8, 7, 6];
            all.extend(mask);
            all.extend(frame.iter().enumerate().map(|(i, b)| b ^ mask[i % 4]));
            let _ = self.stream.write_all(&all);
        }

        fn receive(&mut self) -> Option<Vec<u8>> {
            if !self.web {
                return read_frame(&mut self.stream, FRAME).ok().flatten();
            }
            let mut head = [0; 2];
            self.stream.read_exact(&mut head).ok()?;
            assert_eq!(head[0], 0x82);
            let len = match head[1] {
                126 => {
                    let mut l = [0; 2];
                    self.stream.read_exact(&mut l).ok()?;
                    u16::from_be_bytes(l) as usize
                }
                127 => {
                    let mut l = [0; 8];
                    self.stream.read_exact(&mut l).ok()?;
                    u64::from_be_bytes(l) as usize
                }
                l => l as usize,
            };
            let mut data = vec![0; len];
            self.stream.read_exact(&mut data).ok()?;
            Some(data)
        }

        fn ask(&mut self, request: &Request) -> Option<Reply> {
            self.send(&encoded(request));
            Some(decoded(&self.receive()?).unwrap())
        }

        fn upload(&mut self, to: u64, words: Vec<u32>) {
            let (device, len) = (0, words.len());
            let data = Words(words);
            self.send(&encoded(&Request::Upload {
                device,
                to,
                words: len,
                data,
            }));
        }

        fn run(&mut self, to: u64, inputs: &[u64], call: Call) {
            let inputs = inputs.to_vec();
            self.send(&encoded(&Request::Run {
                device: 0,
                to,
                inputs,
                ask: 0,
                call,
            }));
        }

        fn read(&mut self, id: u64, words: usize) -> Result<Vec<u32>, String> {
            match self.ask(&Request::Read {
                device: 0,
                id,
                words,
                ask: 5,
            }) {
                Some(Reply::Data { ask: 5, data }) => Ok(data.0),
                Some(Reply::Failed { ask: 5, failure }) => Err(failure.why),
                other => panic!("{other:?}"),
            }
        }
    }

    #[test]
    fn a_browser_speaks_the_same() {
        let serving = serve();
        let mut raw = Raw::new(&serving, true);
        // Longer than what one of its frames says in 7 and in 16 bits.
        for n in [3, 300, 100_000] {
            raw.upload(1, (0..n).collect());
            let len = n as usize;
            raw.run(
                2,
                &[1, 1],
                Call::Binary {
                    ty: DType::I32,
                    op: Binary::Add,
                    shape: vec![len],
                    sa: vec![1],
                    sb: vec![1],
                },
            );
            assert_eq!(
                raw.read(2, len).unwrap(),
                (0..n).map(|v| 2 * v).collect::<Vec<_>>()
            );
        }
    }

    #[test]
    fn what_does_not_fit_is_refused_and_the_rest_goes_on() {
        let serving = serve();
        let mut raw = Raw::new(&serving, false);
        raw.upload(1, vec![1f32.to_bits(); 8]);
        let d = MatMul {
            batch: 1,
            m: 1000,
            k: 1000,
            n: 1000,
            ta: false,
            tb: false,
        };
        let wrong = [
            (
                vec![1],
                Call::Unary {
                    op: Unary::Exp,
                    len: 9,
                },
            ),
            (vec![1, 1], Call::MatMul { d }),
            (
                vec![1],
                Call::Select {
                    idx: vec![8],
                    width: 1,
                },
            ),
            (
                vec![],
                Call::Unary {
                    op: Unary::Exp,
                    len: 1,
                },
            ),
            (
                vec![77],
                Call::Unary {
                    op: Unary::Exp,
                    len: 1,
                },
            ),
            // 256 MiB of zeros from nothing.
            (
                vec![1],
                Call::Reduce {
                    ty: DType::F32,
                    op: Reduce::Sum,
                    outer: 1 << 26,
                    n: 0,
                    inner: 1,
                },
            ),
        ];
        for (inputs, call) in wrong {
            let told = format!("{call:?}");
            raw.run(2, &inputs, call);
            assert!(raw.read(2, 1).is_err(), "{told}");
            // Nor what is computed from it.
            raw.run(
                3,
                &[2],
                Call::Unary {
                    op: Unary::Neg,
                    len: 1,
                },
            );
            assert!(raw.read(3, 1).is_err(), "{told}");
        }
        assert!(raw.read(1, 9).is_err() && raw.read(4, 1).is_err());
        let view = |size, stride| View {
            offset: 0,
            sizes: vec![size],
            strides: vec![stride],
        };
        for (to, from, view) in [
            (1, 1, view(9, 1)),
            (1, 1, view(8, 2)),
            (1, 1, view(2, 0)),
            (9, 1, view(1, 1)),
        ] {
            let told = format!("{view:?}");
            let write = Request::Write {
                device: 0,
                to,
                from,
                view,
                ask: 7,
            };
            assert!(
                matches!(raw.ask(&write), Some(Reply::Failed { ask: 7, .. })),
                "{told}"
            );
        }
        assert_eq!(raw.read(1, 8).unwrap(), [1f32.to_bits(); 8]);
    }

    #[test]
    fn indices_out_of_range_read_the_nearest_row() {
        let serving = serve();
        let mut raw = Raw::new(&serving, false);
        raw.upload(1, vec![10, 11, 12]);
        raw.upload(2, vec![1, 3, 1 << 30, u32::MAX, i32::MIN as u32]);
        raw.run(3, &[1, 2], Call::SelectIndexed { count: 5, width: 1 });
        assert_eq!(raw.read(3, 5).unwrap(), [11, 12, 12, 10, 10]);
        raw.run(4, &[2], Call::LastWriter { count: 5, rows: 3 });
        assert_eq!(raw.read(4, 3).unwrap(), [7, 3, 5]);
        let ones = vec![1f32.to_bits(); 5];
        raw.upload(5, ones);
        raw.run(6, &[2], Call::Group { count: 5, rows: 3 });
        raw.run(
            7,
            &[5, 6],
            Call::ReduceGroups {
                op: Reduce::Sum,
                rows: 3,
                width: 1,
            },
        );
        assert_eq!(raw.read(7, 3).unwrap(), [2f32, 1.0, 2.0].map(f32::to_bits));
        // A tensor is no group, nor the other way round.
        raw.run(
            8,
            &[5, 2],
            Call::ReduceGroups {
                op: Reduce::Sum,
                rows: 3,
                width: 1,
            },
        );
        assert!(raw.read(8, 1).is_err() && raw.read(6, 1).is_err());
    }

    #[test]
    fn optimizer_steps_stay_inside_their_tensors() {
        let serving = serve();
        let mut raw = Raw::new(&serving, false);
        let floats = |v: f32, n: usize| vec![v.to_bits(); n];
        let update = Update::Momentum { lr: 0.5, decay: 0.0, momentum: 0.5, gain: 1.0, nesterov: false };
        let step = |to, from, states: &[u64], g, len, ask| Request::Optimize {
            device: 0,
            update,
            to,
            from,
            states: states.into(),
            g,
            len,
            ask,
        };
        let fill = |raw: &mut Raw| {
            raw.upload(1, floats(3.0, 8));
            raw.upload(2, floats(2.0, 8));
            raw.upload(3, floats(1.0, 8));
            raw.upload(4, floats(1.0, 5));
        };
        fill(&mut raw);
        let Some(Reply::Has { yes: true, .. }) = raw.ask(&step(1, 1, &[2], 3, 8, 9)) else {
            panic!("the CPU has it");
        };
        assert_eq!(raw.read(1, 8).unwrap(), floats(3.0, 8), "a question changes nothing");
        // Too long, nothing, short states and gradients, the same tensor twice, too few and too many states,
        // and tensors that do not exist.
        let wrong = [
            step(1, 1, &[2], 3, 9, 0),
            step(1, 1, &[2], 3, 0, 0),
            step(1, 1, &[4], 3, 8, 0),
            step(1, 1, &[2], 4, 8, 0),
            step(1, 1, &[2], 3, usize::MAX, 0),
            step(1, 1, &[1], 3, 8, 0),
            step(2, 1, &[2], 3, 8, 0),
            step(7, 2, &[2], 3, 8, 0),
            step(1, 1, &[], 3, 8, 0),
            step(1, 1, &[2, 3], 3, 8, 0),
            step(1, 1, &[2], 99, 8, 0),
            step(1, 99, &[2], 3, 8, 0),
        ];
        for request in wrong {
            fill(&mut raw);
            raw.send(&encoded(&request));
            let Request::Optimize { to, .. } = request else { unreachable!() };
            assert!(raw.read(to, 1).is_err(), "{request:?}");
            assert_eq!(raw.read(3, 8).unwrap(), floats(1.0, 8), "{request:?}");
        }
        // v = 0.5 * 2 + 1 = 2 and w = 3 - 0.5 * 2, in place and in a new tensor, also from the state itself.
        fill(&mut raw);
        raw.send(&encoded(&step(1, 1, &[2], 3, 8, 0)));
        assert_eq!(raw.read(1, 8).unwrap(), floats(2.0, 8));
        assert_eq!(raw.read(2, 8).unwrap(), floats(2.0, 8));
        raw.send(&encoded(&step(5, 1, &[2], 3, 6, 0)));
        assert_eq!(raw.read(5, 6).unwrap(), floats(1.0, 6));
        assert!(raw.read(5, 7).is_err(), "no more than it has");
        assert_eq!(raw.read(1, 8).unwrap(), floats(2.0, 8), "the old weights stay");
    }

    #[test]
    fn rows_out_of_range_are_put_inside() {
        let serving = serve();
        let mut raw = Raw::new(&serving, false);
        // Room for 4 rows of 4 values, and three queries: one right, and two far outside.
        let float = |v: &[f32]| v.iter().map(|v| v.to_bits()).collect::<Vec<u32>>();
        let wild = [1, 2, 1 << 30, 1 << 30, i32::MIN as u32, u32::MAX];
        raw.upload(1, float(&[0.0; 16]));
        raw.upload(
            2,
            float(&[1.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 2.0, 3.0, 3.0, 3.0, 3.0]),
        );
        raw.upload(3, wild.to_vec());
        let write = |from, sizes| Request::WriteRows {
            device: 0,
            to: 1,
            from,
            at: 3,
            sizes,
            ask: 4,
        };
        // Too many heads, rows, places and values, and nothing at all.
        for sizes in [
            [2, 3, 4, 4],
            [1, 3, 5, 4],
            [1, 4, 4, 3],
            [1, 3, 4, 5],
            [1, 0, 4, 4],
        ] {
            let answer = raw.ask(&write(2, sizes));
            assert!(
                matches!(answer, Some(Reply::Failed { ask: 4, .. })),
                "{sizes:?} {answer:?}"
            );
        }
        let Some(Reply::Has { yes, .. }) = raw.ask(&write(2, [1, 3, 4, 4])) else {
            panic!("no answer");
        };
        // The last rows that they see are now 2, 3 and 0.
        let row = |v: f32| [v.to_bits(); 4];
        let want = [row(3.0), row(0.0), row(1.0), row(2.0)].concat();
        if yes {
            assert_eq!(raw.read(1, 16).unwrap(), want);
        }
        let a = forja::backend::RowAttention {
            heads: 1,
            kv_heads: 1,
            n: 3,
            room: 4,
            d: 4,
            scale: 0.0,
            dtype: DType::F32,
        };
        raw.upload(5, want);
        let run = Request::Run {
            device: 0,
            to: 6,
            inputs: vec![2, 5, 5, 3],
            ask: 4,
            call: Call::AttentionRows { a },
        };
        // Where a device has it: the mean of the rows 1 and 2, the last one and the first one.
        if let Some(Reply::Has { yes: true, .. }) = raw.ask(&run) {
            let got = raw.read(6, 12).unwrap();
            assert_eq!(got, [row(0.5), row(2.0), row(3.0)].concat());
        }
    }

    #[test]
    fn tensors_have_a_limit_in_number_and_in_size() {
        let serving = serve();
        let mut raw = Raw::new(&serving, false);
        (1..=100).for_each(|id| raw.upload(id, vec![7]));
        raw.upload(101, vec![7]);
        assert!(raw.read(101, 1).unwrap_err().contains("100 tensors"));
        (1..=101).for_each(|id| raw.send(&encoded(&Request::Free { device: 0, id })));
        // Announced, none of them sent, and each within the limit.
        for to in 1..=3 {
            let data = Words(vec![1]);
            raw.send(&encoded(&Request::Upload {
                device: 0,
                to,
                words: 6 << 20,
                data,
            }));
        }
        assert!(raw.read(3, 1).unwrap_err().contains("in use"));
        let Some(Reply::Usage { usage, .. }) = raw.ask(&Request::Usage { device: 0, ask: 1 })
        else {
            panic!("no usage");
        };
        assert_eq!(usage[0], 2 * (6 << 22));
    }

    #[test]
    fn a_tensor_is_lent_once_and_counts_until_it_goes() {
        let serving = serve();
        let mut raw = Raw::new(&serving, false);
        // 40 of the 64 MiB that a client has.
        let words = 10 << 20;
        let big = |raw: &mut Raw, to: u64| {
            let part = |n: u32| Words(vec![n; PART]);
            raw.send(&encoded(&Request::Upload { device: 0, to, words, data: part(0) }));
            (1..10).for_each(|n| raw.send(&encoded(&Request::More { device: 0, id: to, data: part(n) })));
        };
        big(&mut raw, 1);
        let lend = |id, words| Request::Lend { device: 0, id, words, ask: 7 };
        assert!(matches!(raw.ask(&lend(1, words + 1)), Some(Reply::Failed { ask: 7, .. })));
        assert!(matches!(raw.ask(&lend(9, 1)), Some(Reply::Failed { ask: 7, .. })));
        let Some(Reply::Permit { ask: 7, permit }) = raw.ask(&lend(1, words)) else {
            panic!("no permit");
        };
        // Freed, but still there for the other server.
        raw.send(&encoded(&Request::Free { device: 0, id: 1 }));
        big(&mut raw, 2);
        let e = raw.read(2, 1).unwrap_err();
        assert!(e.contains("lends to each client"), "{e}");
        let address = serving.address().to_string();
        assert!(loan::fetch(&address, [0; 32], words).is_err());
        let got = loan::fetch(&address, permit, words).unwrap();
        assert!(got.chunks(PART).enumerate().all(|(n, c)| c.iter().all(|w| *w == n as u32)));
        let e = loan::fetch(&address, permit, words).unwrap_err().to_string();
        assert!(e.contains("permit"), "{e}");
        // Whoever sent it lets it go a moment after the last byte.
        let start = std::time::Instant::now();
        while !serving.lends_nothing() {
            assert!(start.elapsed() < std::time::Duration::from_secs(60));
            std::thread::yield_now();
        }
        big(&mut raw, 3);
        assert_eq!(raw.read(3, 1).unwrap(), [0]);
        // It is in no list, so nobody connects there.
        let to = Request::Fetch { device: 0, to: 4, words: 1, address, permit };
        raw.send(&encoded(&to));
        let e = raw.read(4, 1).unwrap_err();
        assert!(e.contains("does not connect"), "{e}");
    }

    #[test]
    fn messages_that_make_no_sense_end_the_connection() {
        let serving = serve();
        let host = Host::connect(&serving.address().to_string(), &Options::new()).unwrap();
        let x = Tensor::ones(&[4], &host.devices()[0]);
        let data = || Words(vec![1, 2]);
        let wrong = [
            vec![200],
            encoded(&Request::Flush { device: 99 }),
            encoded(&Request::Copy {
                device: 0,
                id: 1,
                words: 1,
                other: 99,
                to: 1,
            }),
            encoded(&Request::More {
                device: 0,
                id: 1,
                data: data(),
            }),
            encoded(&Request::Upload {
                device: 0,
                to: 1,
                words: 1,
                data: data(),
            }),
            encoded(&Request::Upload {
                device: 0,
                to: 1,
                words: 3,
                data: Words(vec![]),
            }),
        ];
        for bytes in wrong {
            let mut raw = Raw::new(&serving, false);
            raw.send(&bytes);
            match raw.receive().map(|f| decoded(&f).unwrap()) {
                Some(Reply::Failed { ask: 0, .. }) | None => {}
                other => panic!("{bytes:?}: {other:?}"),
            }
            assert!(raw.receive().is_none(), "{bytes:?}");
        }
        assert_eq!((&x + 1.0).to_vec(), [2.0; 4]);
    }

    /// `forja-remote` does not send code to a server that does not take it, but others might.
    #[test]
    fn code_that_nobody_asked_for_does_not_run() {
        let serving = serve();
        let mut raw = Raw::new(&serving, false);
        raw.upload(1, vec![0; 4]);
        // Two of the same name, which a server that keeps them tells apart with an error.
        for value in ["1.0f", "2.0f"] {
            let c = format!(
                "KERNEL remote_foreign(GLOBAL float* o, GLOBAL const float* a, Params p) {{ ITEM; o[i] = {value}; }}"
            );
            let code = Code {
                c: Some(c),
                ptx: None,
                wgsl: None,
            };
            let run = Request::Run {
                device: 0,
                to: 2,
                inputs: vec![1],
                ask: 9,
                call: Call::Custom {
                    name: "remote_foreign".into(),
                    params: vec![0],
                    out: 4,
                    code: Some(code),
                },
            };
            let answer = raw.ask(&run);
            assert!(
                matches!(answer, Some(Reply::Has { ask: 9, yes: false })),
                "{answer:?}"
            );
        }
        assert!(raw.read(2, 1).is_err());
    }

    /// Somebody who took the address of the server, and asks for the token without knowing it.
    #[test]
    fn a_false_server_gets_nothing() {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap().to_string();
        let server = std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            stream.read_exact(&mut [0; MAGIC.len()]).unwrap();
            read_frame(&mut stream, FRAME).unwrap().unwrap();
            let challenge = Greeting::Challenge {
                nonce: [1; 32],
                token: true,
            };
            write_frame(&mut stream, &encoded(&challenge)).unwrap();
            let Proof::Mac { mac } =
                decoded(&read_frame(&mut stream, FRAME).unwrap().unwrap()).unwrap();
            // It sends back the proof of the client, which is all it has.
            let come = Welcome::Come {
                peers: Vec::new(),
                mac,
                devices: vec![],
                kernels: false,
            };
            write_frame(&mut stream, &encoded(&come)).unwrap();
            // Nothing else comes.
            read_frame(&mut stream, FRAME).unwrap()
        });
        let options = Options::new().token(crate::Token::new("a token of 16 or more").unwrap());
        let e = Host::connect(&address, &options).unwrap_err().to_string();
        assert!(e.contains("does not know the token"), "{e}");
        assert!(server.join().unwrap().is_none());
    }

    /// Requests of a real program with bytes changed at random. Whatever they ask, the server goes
    /// on, and so do the others.
    #[test]
    fn a_server_outlives_random_requests() {
        let serving = serve();
        let host = Host::connect(&serving.address().to_string(), &Options::new()).unwrap();
        let x = Tensor::ones(&[64], &host.devices()[0]);
        let c = Conv {
            n: 1,
            c: 1,
            h: 8,
            w: 8,
            out: 1,
            kh: 3,
            kw: 3,
            stride: 1,
            padding: 0,
        };
        let square = MatMul {
            batch: 1,
            m: 8,
            k: 8,
            n: 8,
            ta: false,
            tb: false,
        };
        let view = View {
            offset: 1,
            sizes: vec![3, 4],
            strides: vec![16, 2],
        };
        let calls = [
            (
                vec![1],
                Call::Unary {
                    op: Unary::Exp,
                    len: 64,
                },
            ),
            (vec![1, 1], Call::MatMul { d: square }),
            (vec![1, 1], Call::Conv2d { c }),
            (vec![1, 1], Call::Conv2dInputGrad { c }),
            (vec![1], Call::Gather { view: view.clone() }),
            (vec![1], Call::Scatter { view, len: 64 }),
            (
                vec![1],
                Call::Softmax {
                    outer: 4,
                    n: 4,
                    inner: 4,
                    log: false,
                },
            ),
            (vec![1, 1], Call::SelectIndexed { count: 9, width: 4 }),
            (vec![1], Call::ArgSort { lines: 4, n: 16 }),
            (
                vec![1, 1, 1, 1],
                Call::Lstm {
                    s: forja::backend::Sequence {
                        batch: 1,
                        time: 2,
                        hidden: 2,
                        reverse: false,
                        dirs: 1,
                    },
                },
            ),
        ];
        let mut rng = Rng::new(11);
        for round in 0..300 {
            let mut raw = Raw::new(&serving, false);
            raw.upload(1, (0..64).map(|i| (i as f32).to_bits()).collect());
            let mut frame = Vec::new();
            for (i, (inputs, call)) in calls.iter().enumerate() {
                let (inputs, call) = (inputs.clone(), call.clone());
                let to = i as u64 + 2;
                Request::Run {
                    device: 0,
                    to,
                    inputs,
                    ask: 0,
                    call,
                }
                .put(&mut frame);
            }
            for _ in 0..1 + rng.next_u64() % 4 {
                let at = rng.next_u64() as usize % frame.len();
                frame[at] = rng.next_u64() as u8;
            }
            raw.send(&frame);
            // Either it still answers, or it ended the connection.
            let _ = raw.ask(&Request::Sync { device: 0, ask: 3 });
            if round % 50 == 0 {
                assert_eq!((&x + 1.0).sum().item(), 128.0);
            }
        }
        assert_eq!(x.to_vec(), [1.0; 64]);
    }
}
