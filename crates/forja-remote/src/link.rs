//! The connection of a client: what waits to be sent and who waits for an answer. How bytes travel
//! is in `tcp.rs`, and for browsers in `web.rs`.

use crate::call::Call;
use crate::message::{FRAME, Reply, Request};
use crate::platform::Carrier;
use crate::wire::{Input, Wire};
use forja::{Error, Result};
use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::task::{Context, Poll, Waker};

/// Small requests that travel together.
const TOGETHER: usize = 64 << 10;
/// Bytes that may wait to be sent before those who send have to wait.
#[cfg(not(target_arch = "wasm32"))]
const WAITING: usize = 64 << 20;
/// Room that a frame leaves for its length.
pub const HEAD: usize = 4;

/// Nothing here is left half done by a panic.
pub fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

/// What has gone through a connection.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Traffic {
    /// Bytes sent.
    pub sent_bytes: u64,
    /// Bytes received.
    pub received_bytes: u64,
    /// Operations, tensors sent and everything else that was asked of the server.
    pub requests: u64,
    /// Times that the program had to wait for an answer.
    pub waits: u64,
}

/// What has gone through a connection for one kind of request.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct Operation {
    /// The operation (`MatMul`, `Softmax`...) or what else was asked of the server: `Upload` and
    /// `More` for the first part of a tensor and the rest, `Read`, `Free`...
    pub name: &'static str,
    /// Times that it was asked.
    pub requests: u64,
    /// Bytes of the requests.
    pub sent_bytes: u64,
    /// Bytes of the answers.
    pub received_bytes: u64,
}

#[derive(Default)]
struct Tally {
    requests: AtomicU64,
    sent: AtomicU64,
    received: AtomicU64,
}

pub struct Counters {
    pub sent: AtomicU64,
    pub received: AtomicU64,
    waits: AtomicU64,
    /// By [`kind`].
    kinds: Vec<Tally>,
}

impl Default for Counters {
    fn default() -> Counters {
        let last = Call::NAMES.iter().map(|(code, _)| RUN + *code as usize).max();
        Counters {
            sent: AtomicU64::new(0),
            received: AtomicU64::new(0),
            waits: AtomicU64::new(0),
            kinds: (0..=last.unwrap_or(RUN)).map(|_| Tally::default()).collect(),
        }
    }
}

/// Where operations begin among the kinds of requests; the other requests come before.
const RUN: usize = 64;
const _: () = assert!(Request::NAMES.len() <= RUN);

/// The place of a request in [`Counters::kinds`].
fn kind(request: &Request) -> usize {
    match request {
        Request::Run { call, .. } => running(call.code()),
        other => other.code() as usize,
    }
}

/// The same for an operation, from the first byte of its [`Call`].
pub fn running(code: u8) -> usize {
    RUN + code as usize
}

/// Frames that have not been sent, each with room for its length.
#[derive(Default)]
pub struct Outbox {
    pub frames: VecDeque<Vec<u8>>,
    pub bytes: usize,
}

/// An answer that comes in one or more replies.
#[derive(Default)]
pub struct Slot {
    state: Mutex<Answer>,
    came: Condvar,
}

#[derive(Default)]
struct Answer {
    /// Words that are still to come.
    missing: usize,
    words: Vec<u32>,
    done: Option<Result<Reply>>,
    waker: Option<Waker>,
}

enum Waiter {
    Slot(Arc<Slot>),
    /// Writes down whether the device has an operation.
    #[cfg_attr(not(target_arch = "wasm32"), allow(dead_code))]
    Learn(Vec<u8>),
}

impl Slot {
    fn finish(&self, result: Result<Reply>) {
        let mut a = lock(&self.state);
        if a.done.is_none() {
            a.done = Some(result);
        }
        if let Some(w) = a.waker.take() {
            w.wake();
        }
        self.came.notify_all();
    }

    /// Takes a reply, and says whether it was the last one.
    fn receive(&self, reply: Reply) -> bool {
        let result = match reply {
            Reply::Failed { failure, .. } => Err(failure.error()),
            Reply::Data { ask, data } => {
                let mut a = lock(&self.state);
                if data.0.len() > a.missing {
                    drop(a);
                    let why = "the server sent more than it was asked for";
                    self.finish(Err(Error::Device(why.into())));
                    return true;
                }
                a.missing -= data.0.len();
                if a.words.is_empty() {
                    a.words = data.0;
                } else {
                    a.words.extend(data.0);
                }
                if a.missing > 0 {
                    return false;
                }
                Ok(Reply::Done { ask })
            }
            other => Ok(other),
        };
        self.finish(result);
        true
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn wait(&self) -> Result<(Reply, Vec<u32>)> {
        let mut a = lock(&self.state);
        loop {
            if let Some(done) = a.done.take() {
                return done.map(|r| (r, std::mem::take(&mut a.words)));
            }
            a = self.came.wait(a).unwrap_or_else(PoisonError::into_inner);
        }
    }

    pub fn poll(&self, cx: &mut Context) -> Poll<Result<(Reply, Vec<u32>)>> {
        let mut a = lock(&self.state);
        match a.done.take() {
            Some(done) => Poll::Ready(done.map(|r| (r, std::mem::take(&mut a.words)))),
            None => {
                a.waker = Some(cx.waker().clone());
                Poll::Pending
            }
        }
    }
}

/// What the program and the threads that send and receive share.
pub struct Shared {
    pub out: Mutex<Outbox>,
    /// There is something to send, or the connection ended.
    pub ready: Condvar,
    /// There is room to send more, or the connection ended.
    pub room: Condvar,
    /// With the kind of the request.
    waiting: Mutex<HashMap<u32, (usize, Waiter)>>,
    /// Which operations each device has, by the bytes of the request. `None` while it is asked.
    known: Mutex<HashMap<Vec<u8>, Option<bool>>>,
    ended: AtomicBool,
    why: Mutex<String>,
    pub counters: Counters,
}

impl Shared {
    pub fn new() -> Shared {
        Shared {
            out: Mutex::default(),
            ready: Condvar::new(),
            room: Condvar::new(),
            waiting: Mutex::default(),
            known: Mutex::default(),
            ended: AtomicBool::new(false),
            why: Mutex::default(),
            counters: Counters::default(),
        }
    }

    pub fn has_ended(&self) -> bool {
        self.ended.load(Ordering::Acquire)
    }

    pub fn error(&self) -> Error {
        Error::Device(lock(&self.why).clone())
    }

    /// Ends the connection for everybody. The first reason stays.
    pub fn end(&self, why: &str) {
        {
            let mut reason = lock(&self.why);
            if reason.is_empty() {
                *reason = why.into();
            }
            self.ended.store(true, Ordering::Release);
        }
        let waiting = std::mem::take(&mut *lock(&self.waiting));
        for (_, w) in waiting.into_values() {
            if let Waiter::Slot(s) = w {
                s.finish(Err(self.error()));
            }
        }
        // With the lock, so that nobody is between looking and waiting.
        let mut out = lock(&self.out);
        *out = Outbox::default();
        self.ready.notify_all();
        self.room.notify_all();
    }

    /// The replies in a frame. An error ends the connection.
    pub fn received(&self, frame: &[u8]) -> Result<()> {
        let count = (frame.len() + HEAD) as u64;
        self.counters.received.fetch_add(count, Ordering::Relaxed);
        let mut input = Input(frame);
        while !input.0.is_empty() {
            let before = input.0.len();
            let reply = Reply::take(&mut input)?;
            let bytes = before - input.0.len();
            let ask = reply.ask();
            if ask == 0 {
                let Reply::Failed { failure, .. } = reply else {
                    return Err(crate::wire::malformed());
                };
                return Err(failure.error());
            }
            let mut waiting = lock(&self.waiting);
            if let Some((kind, _)) = waiting.get(&ask) {
                let received = &self.counters.kinds[*kind].received;
                received.fetch_add(bytes as u64, Ordering::Relaxed);
            }
            match waiting.get(&ask).map(|w| &w.1) {
                Some(Waiter::Slot(slot)) => {
                    let slot = slot.clone();
                    drop(waiting);
                    if slot.receive(reply) {
                        lock(&self.waiting).remove(&ask);
                    }
                }
                Some(Waiter::Learn(_)) => {
                    let Some((_, Waiter::Learn(key))) = waiting.remove(&ask) else {
                        unreachable!("it was there");
                    };
                    drop(waiting);
                    match reply {
                        Reply::Has { yes, .. } => self.learn(key, Some(yes)),
                        // No answer: the next one asks again.
                        _ => drop(lock(&self.known).remove(&key)),
                    }
                }
                None => return Err(crate::wire::malformed()),
            }
        }
        Ok(())
    }

    pub fn learn(&self, key: Vec<u8>, yes: Option<bool>) {
        const MOST: usize = 1 << 14;
        let mut known = lock(&self.known);
        if known.len() >= MOST {
            known.clear();
        }
        known.insert(key, yes);
    }
}

pub struct Link {
    pub shared: Arc<Shared>,
    pub carrier: Carrier,
    pub address: String,
    /// The servers from which this one takes tensors.
    pub peers: Vec<String>,
    next_id: AtomicU64,
    next_ask: AtomicU32,
}

impl Link {
    pub fn new(shared: Arc<Shared>, carrier: Carrier, address: &str, peers: Vec<String>) -> Link {
        Link {
            shared,
            carrier,
            address: address.into(),
            peers,
            next_id: AtomicU64::new(1),
            next_ask: AtomicU32::new(1),
        }
    }

    /// A number for a result.
    pub fn id(&self) -> u64 {
        self.next_id.fetch_add(1, Ordering::Relaxed)
    }

    fn ask(&self) -> u32 {
        loop {
            // 0 is nobody's, also after 2^32 questions.
            let ask = self.next_ask.fetch_add(1, Ordering::Relaxed);
            if ask != 0 {
                return ask;
            }
        }
    }

    pub fn traffic(&self) -> Traffic {
        let c = &self.shared.counters;
        let get = |v: &AtomicU64| v.load(Ordering::Relaxed);
        Traffic {
            sent_bytes: get(&c.sent),
            received_bytes: get(&c.received),
            requests: c.kinds.iter().map(|k| get(&k.requests)).sum(),
            waits: get(&c.waits),
        }
    }

    /// The kinds of requests that there were, those of more bytes first.
    pub fn operations(&self) -> Vec<Operation> {
        let get = |v: &AtomicU64| v.load(Ordering::Relaxed);
        let others = Request::NAMES.iter().map(|&(code, name)| (code as usize, name));
        let calls = Call::NAMES.iter().map(|&(code, name)| (running(code), name));
        let mut all: Vec<Operation> = others
            .chain(calls)
            .map(|(kind, name)| {
                let k = &self.shared.counters.kinds[kind];
                Operation {
                    name,
                    requests: get(&k.requests),
                    sent_bytes: get(&k.sent),
                    received_bytes: get(&k.received),
                }
            })
            .filter(|o| o.requests > 0)
            .collect();
        all.sort_by_key(|o| std::cmp::Reverse(o.sent_bytes + o.received_bytes));
        all
    }

    /// Leaves a request of a [`kind`] to be sent, in order. `put` writes it.
    pub fn put(&self, kind: usize, put: impl FnOnce(&mut Vec<u8>)) -> Result<()> {
        let shared = &*self.shared;
        let mut out = lock(&shared.out);
        #[cfg(not(target_arch = "wasm32"))]
        while out.bytes > WAITING && !shared.has_ended() {
            out = shared
                .room
                .wait(out)
                .unwrap_or_else(PoisonError::into_inner);
        }
        if shared.has_ended() {
            drop(out);
            return Err(shared.error());
        }
        if out.frames.back().is_none_or(|f| f.len() > TOGETHER) {
            out.frames.push_back(vec![0; HEAD]);
        }
        let frame = out.frames.back_mut().expect("just made");
        let before = frame.len();
        put(frame);
        let after = frame.len();
        if after > FRAME {
            // Only a list or a program of the caller is that long; tensors go in parts.
            frame.truncate(before);
            let why = format!(
                "{} bytes in one request to {}",
                after - before,
                self.address
            );
            return Err(Error::Device(why));
        }
        out.bytes += after - before;
        let tally = &shared.counters.kinds[kind];
        tally.requests.fetch_add(1, Ordering::Relaxed);
        tally.sent.fetch_add((after - before) as u64, Ordering::Relaxed);
        drop(out);
        shared.ready.notify_one();
        self.carrier.offer(shared);
        Ok(())
    }

    pub fn send(&self, request: &Request) -> Result<()> {
        self.put(kind(request), |to| request.put(to))
    }

    /// Sends a request that has an answer of `words` words, or a short one.
    pub fn question(
        &self,
        words: usize,
        request: impl FnOnce(u32) -> Request,
    ) -> Result<Arc<Slot>> {
        let slot = Arc::new(Slot::default());
        lock(&slot.state).missing = words;
        self.expect(Waiter::Slot(slot.clone()), request)?;
        Ok(slot)
    }

    fn expect(&self, waiter: Waiter, request: impl FnOnce(u32) -> Request) -> Result<()> {
        let ask = self.ask();
        let request = request(ask);
        lock(&self.shared.waiting).insert(ask, (kind(&request), waiter));
        let sent = self.send(&request);
        if sent.is_err() || self.shared.has_ended() {
            // Whoever ended it may have looked before this one was there.
            lock(&self.shared.waiting).remove(&ask);
            sent?;
            return Err(self.shared.error());
        }
        Ok(())
    }

    /// Sends everything now, because the program is about to wait.
    pub fn push(&self) {
        self.shared.counters.waits.fetch_add(1, Ordering::Relaxed);
        self.carrier.push(&self.shared);
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn wait(&self, slot: &Slot) -> Result<(Reply, Vec<u32>)> {
        self.push();
        slot.wait()
    }

    /// Whether the device has what `key` describes: from memory, or by sending `request`. A browser
    /// cannot wait for the answer, so there it is `None` until it comes.
    pub fn knows(&self, key: &[u8], request: impl FnOnce(u32) -> Request) -> Result<Option<bool>> {
        if let Some(&yes) = lock(&self.shared.known).get(key) {
            return Ok(yes);
        }
        #[cfg(target_arch = "wasm32")]
        {
            self.shared.learn(key.to_vec(), None);
            self.expect(Waiter::Learn(key.to_vec()), request)?;
            Ok(None)
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            let slot = self.question(0, request)?;
            let (reply, _) = self.wait(&slot)?;
            let Reply::Has { yes, .. } = reply else {
                return Err(crate::wire::malformed());
            };
            self.shared.learn(key.to_vec(), Some(yes));
            Ok(Some(yes))
        }
    }
}

impl Drop for Link {
    fn drop(&mut self) {
        self.shared.end("the program closed the connection");
        self.carrier.close();
    }
}
