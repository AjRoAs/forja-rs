//! The client: a [`Host`] is a connection to a server, and each of its devices is a [`Backend`] that
//! sends its operations there.

use crate::auth::{Meeting, Nonce, Side, Token};
use crate::call::{Call, Code};
use crate::link::{Link, Operation, Traffic, running};
use crate::message::*;
use crate::wire::{Wire, put_words};
use forja::backend::*;
use forja::{DType, Device, DeviceMemory, Error, MemoryUsage, Result};
use std::any::Any;
use std::sync::Arc;
use std::time::Duration;

/// Indices from which they travel once, as a tensor.
const MANY: usize = 1 << 20;

/// How to connect.
#[derive(Clone, Debug)]
pub struct Options {
    pub(crate) name: String,
    pub(crate) token: Option<Token>,
    pub(crate) patience: Duration,
}

impl Default for Options {
    /// Without a token, and waiting up to 10 seconds for the server.
    fn default() -> Options {
        Options {
            name: "forja".into(),
            token: None,
            patience: Duration::from_secs(10),
        }
    }
}

impl Options {
    /// The same as `default`: without a token, and waiting up to 10 seconds.
    pub fn new() -> Options {
        Options::default()
    }
    /// The token that the server expects.
    pub fn token(mut self, token: Token) -> Options {
        self.token = Some(token);
        self
    }
    /// How this program calls itself, for the server to tell its clients apart.
    pub fn name(mut self, name: &str) -> Options {
        self.name = name.chars().take(64).collect();
        self
    }
    /// How long to wait for a server that does not answer while connecting.
    pub fn patience(mut self, longest: Duration) -> Options {
        self.patience = longest;
        self
    }

    /// The token to prove, for a server that asks for one or not.
    pub(crate) fn proof_for(&self, address: &str, asked: bool) -> Result<Option<&Token>> {
        match (&self.token, asked) {
            (None, true) => Err(Error::Device(format!(
                "{address} asks for a token: Options::token or FORJA_REMOTE_TOKEN"
            ))),
            // One that should know the token and does not ask may be somebody else.
            (Some(_), false) => Err(Error::Device(format!(
                "{address} has no token, and this program expects it to: is it the right server?"
            ))),
            (token, _) => Ok(token.as_ref()),
        }
    }

    /// Whether the server knows the token as well.
    pub(crate) fn check(&self, address: &str, meeting: &Meeting, mac: &Nonce) -> Result<()> {
        match &self.token {
            Some(t) if !meeting.proves(t, Side::Server, mac) => Err(Error::Device(format!(
                "{address} does not know the token: it is not the right server"
            ))),
            _ => Ok(()),
        }
    }
}

/// A connection to a server, with the devices that it offers. Cloning it is cheap. It is closed
/// when this, its devices and their tensors are gone.
#[derive(Clone)]
pub struct Host {
    link: Arc<Link>,
    offers: Vec<Offer>,
    devices: Vec<Device>,
}

impl Host {
    /// Connects to a server at `host:port`.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn connect(address: &str, options: &Options) -> Result<Host> {
        crate::tcp::connect(address, options).map(Host::new)
    }

    /// Connects from a browser, to `ws://host:port` or, through something that adds TLS,
    /// `wss://host`. The server has to [allow](crate::Server::origin) the page.
    #[cfg(target_arch = "wasm32")]
    pub async fn connect(url: &str, options: &Options) -> Result<Host> {
        crate::web::connect(url, options).await.map(Host::new)
    }

    fn new((link, offers, kernels): (Link, Vec<Offer>, bool)) -> Host {
        let link = Arc::new(link);
        let device = |(i, offer): (usize, &Offer)| {
            Device::external(Remote {
                link: link.clone(),
                device: i as u32,
                name: format!("{} at {}", offer.name, link.address),
                kernels,
            })
        };
        let devices = offers.iter().enumerate().map(device).collect();
        Host {
            link,
            offers,
            devices,
        }
    }

    /// What the server offers, in the order of [`Host::devices`].
    pub fn offers(&self) -> &[Offer] {
        &self.offers
    }
    /// The devices of the server, open and in its order.
    pub fn devices(&self) -> &[Device] {
        &self.devices
    }
    /// The device with this id in the server, such as `cuda:0`, or this number.
    pub fn device(&self, id: &str) -> Result<Device> {
        let at = self.offers.iter().position(|o| o.id == id);
        let at = at.or_else(|| id.parse().ok().filter(|i| *i < self.devices.len()));
        at.map(|i| self.devices[i].clone()).ok_or_else(|| {
            let all: Vec<_> = self.offers.iter().map(|o| o.id.as_str()).collect();
            let all = all.join(", ");
            Error::Device(format!(
                "no device {id} at {}: it has {all}",
                self.link.address
            ))
        })
    }

    /// Whether the connection still works. Once it does not, every operation on its devices fails.
    pub fn is_connected(&self) -> bool {
        !self.link.shared.has_ended()
    }
    /// What has gone through the connection so far.
    pub fn traffic(&self) -> Traffic {
        self.link.traffic()
    }
    /// The same for each operation and each other thing that was asked of the server, those of more
    /// bytes first. The lengths of the frames, 4 bytes each, are only in [`Host::traffic`].
    pub fn operations(&self) -> Vec<Operation> {
        self.link.operations()
    }
    /// The time that a question and its answer take, which every read of a tensor costs.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn round_trip(&self) -> Result<Duration> {
        let start = std::time::Instant::now();
        let slot = self.link.question(0, |ask| Request::Ping { ask })?;
        self.link.wait(&slot)?;
        Ok(start.elapsed())
    }
}

impl std::fmt::Debug for Host {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} with {:?}", self.link.address, self.devices)
    }
}

/// A device of the server.
struct Remote {
    link: Arc<Link>,
    device: u32,
    name: String,
    /// Whether the server takes the code of kernels.
    kernels: bool,
}

/// A tensor of the server, which forgets it when nobody has this any more.
struct Held {
    link: Arc<Link>,
    device: u32,
    id: u64,
}

impl Drop for Held {
    fn drop(&mut self) {
        let (device, id) = (self.device, self.id);
        // If the connection is gone, so is the tensor.
        let _ = self.link.send(&Request::Free { device, id });
    }
}

fn sent(result: Result<()>) {
    if let Err(e) = result {
        fail(e);
    }
}

impl Remote {
    fn id(&self, b: &Buf) -> u64 {
        let held: &Held = b
            .downcast_ref()
            .expect("buffer does not belong to this device");
        assert!(
            held.device == self.device && Arc::ptr_eq(&held.link, &self.link),
            "a tensor of another remote device"
        );
        held.id
    }

    fn held(&self, id: u64) -> Buf {
        Arc::new(Held {
            link: self.link.clone(),
            device: self.device,
            id,
        })
    }

    fn put_run(&self, to: &mut Vec<u8>, id: u64, inputs: &[u64], ask: u32, call: &[u8]) {
        // `Request::Run`, whose last field is the call.
        to.push(3);
        self.device.put(to);
        id.put(to);
        inputs.len().put(to);
        inputs.iter().for_each(|i| i.put(to));
        ask.put(to);
        to.extend(call);
    }

    fn ids(&self, inputs: &[&Buf]) -> Vec<u64> {
        inputs.iter().map(|b| self.id(b)).collect()
    }

    /// Runs an operation that every device has.
    fn run(&self, inputs: &[&Buf], call: Call) -> Buf {
        self.launch(&self.ids(inputs), &encoded(&call))
    }

    fn launch(&self, inputs: &[u64], call: &[u8]) -> Buf {
        let id = self.link.id();
        sent(self.link.put(running(call[0]), |to| self.put_run(to, id, inputs, 0, call)));
        self.held(id)
    }

    /// Runs one that the device may not have, asking the first time.
    fn ask(&self, inputs: &[&Buf], call: Call) -> Option<Buf> {
        let bytes = encoded(&call);
        let mut key = encoded(&(self.device as usize));
        inputs.len().put(&mut key);
        key.extend(&bytes);
        self.ask_with(inputs, &key, &bytes, || call)
    }

    /// The same for a pass of an operation of which a device has all or none: they share the question
    /// of `forward`. Any may come first, since the gradients can be asked for by themselves, and in a
    /// browser the answer may come between two of them.
    fn ask_pass(&self, inputs: &[&Buf], forward: Call, call: Call) -> Option<Buf> {
        let mut key = encoded(&(self.device as usize));
        inputs.len().put(&mut key);
        key.extend(encoded(&forward));
        let bytes = encoded(&call);
        self.ask_with(inputs, &key, &bytes, || call)
    }

    /// The same for an operation that is remembered as `key`, and that the question tells in more
    /// detail than later launches do.
    fn ask_with(
        &self,
        inputs: &[&Buf],
        key: &[u8],
        bytes: &[u8],
        question: impl FnOnce() -> Call,
    ) -> Option<Buf> {
        let ids = self.ids(inputs);
        // The answer comes with the result, so asking costs a wait but no second operation. A
        // browser does not know yet whether there will be one.
        let to = if cfg!(target_arch = "wasm32") {
            0
        } else {
            self.link.id()
        };
        let mut asked = false;
        let known = self.link.knows(key, |ask| {
            asked = true;
            Request::Run {
                device: self.device,
                to,
                inputs: ids.clone(),
                ask,
                call: question(),
            }
        });
        match known {
            Err(e) => fail(e),
            Ok(Some(true)) if asked => Some(self.held(to)),
            Ok(Some(true)) => Some(self.launch(&ids, bytes)),
            Ok(_) => None,
        }
    }

    /// Asks for something to be written over `dst`. Whether the device can is remembered with
    /// `kind`, a number that no operation begins with.
    fn overwrite(&self, dst: &mut Buf, kind: u8, write: impl Fn(u32) -> Request) -> bool {
        // What was sent before still reads the old values: the server works in order.
        if Arc::get_mut(dst).is_none() {
            return false;
        }
        let key = [&[kind][..], &encoded(&(self.device as usize))].concat();
        let mut asked = false;
        let known = self.link.knows(&key, |ask| {
            asked = true;
            write(ask)
        });
        match known {
            Err(e) => fail(e),
            Ok(Some(true)) => {
                if !asked {
                    sent(self.link.send(&write(0)));
                }
                true
            }
            // In a browser, the server may have written: the same values that the caller is
            // about to copy there.
            Ok(_) => false,
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn answer(&self, request: impl FnOnce(u32) -> Request) -> Result<Reply> {
        let slot = self.link.question(0, request)?;
        Ok(self.link.wait(&slot)?.0)
    }
    /// A browser cannot wait.
    #[cfg(target_arch = "wasm32")]
    fn answer(&self, _: impl FnOnce(u32) -> Request) -> Result<Reply> {
        Err(Error::Device(
            "a browser cannot wait for a server: use the _async reads".into(),
        ))
    }

    fn read(&self, a: &Buf, words: usize) -> Result<Arc<crate::link::Slot>> {
        let (device, id) = (self.device, self.id(a));
        self.link.question(words, |ask| Request::Read {
            device,
            id,
            words,
            ask,
        })
    }
}

impl Remote {
    /// Whether the server of this device takes tensors from that of the other by itself.
    fn fetches(&self, other: &Remote) -> bool {
        // A browser cannot wait for the permit.
        !cfg!(target_arch = "wasm32") && self.link.peers.contains(&other.link.address)
    }
    /// A tensor of another server, brought by this one if it is allowed to connect there. It costs a
    /// trip to the other one, for the permit.
    fn fetch(&self, other: &Remote, id: u64, words: usize) -> Option<Buf> {
        if !self.fetches(other) {
            return None;
        }
        let address = &other.link.address;
        let device = other.device;
        let permit = match other.answer(|ask| Request::Lend { device, id, words, ask }) {
            Ok(Reply::Permit { permit, .. }) => permit,
            Ok(_) => fail(crate::wire::malformed()),
            Err(e) => fail(e),
        };
        let to = self.link.id();
        let (device, address) = (self.device, address.clone());
        sent(self.link.send(&Request::Fetch { device, to, words, address, permit }));
        Some(self.held(to))
    }

    /// The two results of `len` words that came as one.
    fn halves(&self, both: &Buf, len: usize) -> [Buf; 2] {
        [0, len].map(|offset| self.gather(both, &View { offset, sizes: vec![len], strides: vec![1] }))
    }
}

impl Backend for Remote {
    fn name(&self) -> String {
        self.name.clone()
    }
    fn as_any(&self) -> Option<&dyn Any> {
        Some(self)
    }
    fn memory(&self) -> Option<DeviceMemory> {
        let device = self.device;
        match self.answer(|ask| Request::Memory { device, ask }) {
            Ok(Reply::Memory { memory, .. }) => crate::message::memory(memory),
            _ => None,
        }
    }
    /// Of this connection, and the limit that the server has for it.
    fn usage(&self) -> Option<MemoryUsage> {
        let device = self.device;
        match self.answer(|ask| Request::Usage { device, ask }) {
            Ok(Reply::Usage {
                usage: [used, peak, limit],
                ..
            }) => Some(MemoryUsage {
                used,
                idle: 0,
                peak,
                limit: Some(limit),
            }),
            _ => None,
        }
    }
    fn release_memory(&self) -> Result<()> {
        let device = self.device;
        self.answer(|ask| Request::Release { device, ask })
            .map(drop)
    }
    fn flush(&self) -> Result<()> {
        let device = self.device;
        self.link.send(&Request::Flush { device })?;
        self.link.carrier.push(&self.link.shared);
        Ok(())
    }
    fn sync(&self) -> Result<()> {
        let device = self.device;
        self.answer(|ask| Request::Sync { device, ask }).map(drop)
    }

    fn upload(&self, words: Vec<u32>) -> Buf {
        let (device, id) = (self.device, self.link.id());
        let first = &words[..words.len().min(PART)];
        // `Request::Upload` and `Request::More`, without copying the words first.
        sent(self.link.put(0, |to| {
            to.push(0);
            device.put(to);
            id.put(to);
            words.len().put(to);
            put_words(first, to);
        }));
        let buf = self.held(id);
        for part in words[first.len()..].chunks(PART) {
            sent(self.link.put(1, |to| {
                to.push(1);
                device.put(to);
                id.put(to);
                put_words(part, to);
            }));
        }
        buf
    }
    #[cfg(not(target_arch = "wasm32"))]
    fn download(&self, a: &Buf, words: usize) -> Vec<u32> {
        self.download_many(&[(a, words)]).swap_remove(0)
    }
    #[cfg(target_arch = "wasm32")]
    fn download(&self, _: &Buf, _: usize) -> Vec<u32> {
        fail(self.answer(|ask| Request::Ping { ask }).unwrap_err())
    }
    fn download_async(&self, a: &Buf, words: usize) -> Download {
        if words == 0 {
            return Box::pin(std::future::ready(Ok(Vec::new())));
        }
        let slot = match self.read(a, words) {
            Ok(slot) => slot,
            Err(e) => return Box::pin(std::future::ready(Err(e))),
        };
        self.link.push();
        // The connection has to last until the answer comes.
        let link = self.link.clone();
        Box::pin(async move {
            let (_, words) = std::future::poll_fn(|cx| slot.poll(cx)).await?;
            drop(link);
            Ok(words)
        })
    }
    #[cfg(not(target_arch = "wasm32"))]
    fn download_many(&self, parts: &[(&Buf, usize)]) -> Vec<Vec<u32>> {
        // All the questions first, so that they cost one round trip.
        let ask = |&(a, words): &(&Buf, usize)| (words > 0).then(|| self.read(a, words));
        let asked: Vec<_> = parts.iter().map(ask).collect();
        self.link.push();
        let get = |slot: Option<Result<Arc<crate::link::Slot>>>| {
            slot.map_or(Ok(Vec::new()), |slot| Ok(slot?.wait()?.1))
        };
        let all: Vec<Result<_>> = asked.into_iter().map(get).collect();
        all.into_iter()
            .map(|w| w.unwrap_or_else(|e| fail(e)))
            .collect()
    }
    fn receive(&self, from: &Device, a: &Buf, words: usize) -> Option<Buf> {
        let other: &Remote = from.backend().as_any()?.downcast_ref()?;
        if !Arc::ptr_eq(&self.link, &other.link) {
            return self.fetch(other, other.id(a), words);
        }
        let to = self.link.id();
        sent(self.link.send(&Request::Copy {
            device: other.device,
            id: other.id(a),
            words,
            other: self.device,
            to,
        }));
        Some(self.held(to))
    }
    fn reaches(&self, from: &Device) -> bool {
        let other: Option<&Remote> = from.backend().as_any().and_then(|a| a.downcast_ref());
        other.is_some_and(|o| Arc::ptr_eq(&self.link, &o.link) || self.fetches(o))
    }

    fn cast(&self, a: &Buf, from: DType, to: DType, len: usize) -> Buf {
        self.run(&[a], Call::Cast { from, to, len })
    }
    fn unary(&self, op: Unary, a: &Buf, len: usize) -> Buf {
        self.run(&[a], Call::Unary { op, len })
    }
    fn binary(
        &self,
        ty: DType,
        op: Binary,
        a: &Buf,
        b: &Buf,
        shape: &[usize],
        sa: &[usize],
        sb: &[usize],
    ) -> Buf {
        let (shape, sa, sb) = (shape.into(), sa.into(), sb.into());
        let call = Call::Binary {
            ty,
            op,
            shape,
            sa,
            sb,
        };
        self.run(&[a, b], call)
    }
    fn reduce(&self, ty: DType, op: Reduce, a: &Buf, outer: usize, n: usize, inner: usize) -> Buf {
        let call = Call::Reduce {
            ty,
            op,
            outer,
            n,
            inner,
        };
        self.run(&[a], call)
    }
    fn arg_extreme(
        &self,
        ty: DType,
        a: &Buf,
        outer: usize,
        n: usize,
        inner: usize,
        min: bool,
    ) -> Option<Buf> {
        let call = Call::ArgExtreme {
            ty,
            outer,
            n,
            inner,
            min,
        };
        self.ask(&[a], call)
    }
    fn gather(&self, a: &Buf, view: &View) -> Buf {
        self.run(&[a], Call::Gather { view: view.clone() })
    }
    fn scatter(&self, a: &Buf, view: &View, len: usize) -> Buf {
        let view = view.clone();
        self.run(&[a], Call::Scatter { view, len })
    }
    fn matmul(&self, a: &Buf, b: &Buf, d: MatMul) -> Buf {
        self.run(&[a, b], Call::MatMul { d })
    }
    fn select(&self, a: &Buf, idx: &[u32], width: usize) -> Buf {
        if idx.len() >= MANY && width > 0 {
            let count = idx.len();
            let idx = self.upload(idx.into());
            return self.run(&[a, &idx], Call::SelectIndexed { count, width });
        }
        let idx = idx.into();
        self.run(&[a], Call::Select { idx, width })
    }
    // The server always has these four: without a kernel it computes them itself, which is sooner
    // than sending the indices here.
    fn select_indexed(&self, a: &Buf, idx: &Buf, count: usize, width: usize) -> Option<Buf> {
        // The server asks for a row at least, to put the indices inside, and there may be none.
        (width > 0).then(|| match count {
            0 => self.select(a, &[], width),
            _ => self.run(&[a, idx], Call::SelectIndexed { count, width }),
        })
    }
    fn group(&self, idx: &Buf, count: usize, rows: usize) -> Option<Buf> {
        (count > 0 && rows > 0).then(|| self.run(&[idx], Call::Group { count, rows }))
    }
    fn last_writer(&self, idx: &Buf, count: usize, rows: usize) -> Option<Buf> {
        (count > 0 && rows > 0).then(|| self.run(&[idx], Call::LastWriter { count, rows }))
    }
    fn argsort(&self, keys: &Buf, lines: usize, n: usize) -> Option<Buf> {
        Some(self.run(&[keys], Call::ArgSort { lines, n }))
    }
    fn select_reduce(&self, op: Reduce, a: &Buf, idx: &[u32], rows: usize, width: usize) -> Buf {
        if idx.len() >= MANY && rows > 0 {
            let count = idx.len();
            let idx = self.upload(idx.into());
            let groups = self.run(&[&idx], Call::Group { count, rows });
            return self.reduce_groups(op, a, &groups, rows, width);
        }
        let idx = idx.into();
        let call = Call::SelectReduce {
            op,
            idx,
            rows,
            width,
        };
        self.run(&[a], call)
    }
    fn reduce_groups(&self, op: Reduce, a: &Buf, groups: &Buf, rows: usize, width: usize) -> Buf {
        self.run(&[a, groups], Call::ReduceGroups { op, rows, width })
    }
    fn sort(&self, a: &Buf, s: &Sort) -> Option<[Buf; 2]> {
        let both = self.ask(&[a], Call::Sort { s: *s })?;
        Some(self.halves(&both, s.lines * s.count))
    }
    fn number_runs(&self, ty: DType, sorted: &Buf, n: usize) -> Option<Buf> {
        self.ask(&[sorted], Call::NumberRuns { ty, n })
    }
    fn undo_sort(&self, order: &Buf, run: &Buf, n: usize, runs: usize) -> Option<[Buf; 2]> {
        let both = self.ask(&[order, run], Call::UndoSort { n, runs })?;
        let part = |offset, len| self.gather(&both, &View { offset, sizes: vec![len], strides: vec![1] });
        Some([part(0, n), part(n, runs)])
    }
    fn scan(&self, a: &Buf, s: &Scan) -> Option<Buf> {
        self.ask(&[a], Call::Scan { s: *s })
    }
    fn running_extreme(&self, ty: DType, a: &Buf, shape: [usize; 3], min: bool) -> Option<[Buf; 2]> {
        let both = self.ask(&[a], Call::RunningExtreme { ty, shape, min })?;
        Some(self.halves(&both, shape.iter().product()))
    }
    fn fold(&self, a: &Buf, f: Fold) -> Buf {
        self.run(&[a], Call::Fold { f })
    }

    fn matmul_packed(&self, a: &Buf, w: &Buf, ty: DType, mkn: [usize; 3]) -> Option<Buf> {
        self.ask(&[a, w], Call::MatMulPacked { ty, mkn })
    }
    fn half_products(&self, ty: DType) -> bool {
        let device = self.device;
        // No operation begins with this number.
        let key = [&[255][..], &encoded(&(device as usize)), &encoded(&ty)].concat();
        let known = self
            .link
            .knows(&key, |ask| Request::Half { device, ty, ask });
        matches!(known, Ok(Some(true)))
    }
    fn matmul_half(&self, a: &Buf, b: &Buf, types: [DType; 2], d: MatMul) -> Option<Buf> {
        self.ask(&[a, b], Call::MatMulHalf { types, d })
    }
    fn conv(
        &self,
        a: &Buf,
        b: &Buf,
        types: [DType; 2],
        c: &Convolution,
        pass: Pass,
    ) -> Option<Buf> {
        self.ask(&[a, b], Call::Conv { types, c: *c, pass })
    }
    fn softmax(&self, a: &Buf, outer: usize, n: usize, inner: usize, log: bool) -> Option<Buf> {
        let call = Call::Softmax {
            outer,
            n,
            inner,
            log,
        };
        self.ask(&[a], call)
    }
    fn conv2d(&self, x: &Buf, weight: &Buf, c: Conv) -> Option<Buf> {
        self.ask(&[x, weight], Call::Conv2d { c })
    }
    fn conv2d_input_grad(&self, g: &Buf, weight: &Buf, c: Conv) -> Option<Buf> {
        self.ask(&[g, weight], Call::Conv2dInputGrad { c })
    }
    fn conv2d_weight_grad(&self, g: &Buf, x: &Buf, c: Conv) -> Option<Buf> {
        self.ask(&[g, x], Call::Conv2dWeightGrad { c })
    }
    fn max_pool2d(&self, x: &Buf, w: Windows) -> Option<Buf> {
        self.ask(&[x], Call::MaxPool2d { w })
    }
    fn max_pool2d_grad(&self, x: &Buf, y: &Buf, g: &Buf, w: Windows) -> Option<Buf> {
        // A device that pools has it. In a browser, the answer about the pooling may come
        // between the two.
        Some(self.run(&[x, y, g], Call::MaxPool2dGrad { w }))
    }
    fn concat(&self, a: &Buf, b: &Buf, outer: usize, na: usize, nb: usize) -> Option<Buf> {
        self.ask(&[a, b], Call::Concat { outer, na, nb })
    }
    fn normalize(&self, a: &Buf, rows: usize, n: usize, eps: f32) -> Option<Buf> {
        self.ask(&[a], Call::Normalize { rows, n, eps })
    }
    fn normalize_scaled(
        &self,
        a: &Buf,
        rows: usize,
        n: usize,
        eps: f32,
        s: Scaling,
    ) -> Option<Buf> {
        let mut inputs = vec![a, s.scale];
        inputs.extend(s.shift);
        let call = Call::NormalizeScaled {
            rows,
            n,
            eps,
            channels: s.channels,
            inner: s.inner,
        };
        self.ask(&inputs, call)
    }
    fn depthwise(&self, a: &Buf, b: &Buf, f: Fold, pass: Pass) -> Option<Buf> {
        let call = |pass| Call::Depthwise { f, pass };
        self.ask_pass(&[a, b], call(Pass::Forward), call(pass))
    }
    fn convolve(
        &self,
        a: &Buf,
        b: &Buf,
        f: Fold,
        out_groups: [usize; 2],
        pass: Pass,
    ) -> Option<Buf> {
        let call = |pass| Call::Convolve {
            f,
            out_groups,
            pass,
        };
        match pass {
            // This one may be missing.
            Pass::InputGrad => self.ask(&[a, b], call(pass)),
            _ => self.ask_pass(&[a, b], call(Pass::Forward), call(pass)),
        }
    }
    fn convolution(&self, a: &Buf, b: &Buf, c: &Convolution, pass: Pass) -> Option<Buf> {
        let call = |pass| Call::Convolution { c: *c, pass };
        self.ask_pass(&[a, b], call(Pass::Forward), call(pass))
    }
    fn resample(&self, a: &Buf, planes: usize, axes: [&Taps; 2], factor: f32) -> Option<Buf> {
        let axes = axes.map(Clone::clone);
        self.ask(
            &[a],
            Call::Resample {
                planes,
                axes,
                factor,
            },
        )
    }
    fn lstm_cell(
        &self,
        gates: &Buf,
        c: &Buf,
        peephole: Option<&Buf>,
        batch: usize,
        hidden: usize,
    ) -> Option<Buf> {
        let mut inputs = vec![gates, c];
        inputs.extend(peephole);
        self.ask(&inputs, Call::LstmCell { batch, hidden })
    }
    fn lstm(&self, gates: &Buf, w: &Buf, [h, c]: [&Buf; 2], s: Sequence) -> Option<Buf> {
        self.ask(&[gates, w, h, c], Call::Lstm { s })
    }
    fn recurrent(&self, gates: &Buf, w: &Buf, bias: &Buf, [h, c]: [&Buf; 2], r: Recurrence) -> Option<Buf> {
        self.ask(&[gates, w, bias, h, c], Call::Recurrent { r })
    }
    fn recurrent_grad(&self, kept: &Buf, w: &Buf, grad: &Buf, r: Recurrence) -> Option<Buf> {
        self.ask(&[kept, w, grad], Call::RecurrentGrad { r })
    }
    fn write(&self, dst: &mut Buf, src: &Buf, view: &View) -> bool {
        let (device, to, from) = (self.device, self.id(dst), self.id(src));
        self.overwrite(dst, 254, |ask| Request::Write {
            device,
            to,
            from,
            view: view.clone(),
            ask,
        })
    }
    fn attention_rows(&self, q: &Buf, k: &Buf, v: &Buf, at: &Buf, a: &RowAttention) -> Option<Buf> {
        self.ask(&[q, k, v, at], Call::AttentionRows { a: *a })
    }
    fn write_rows(&self, dst: &mut Buf, src: &Buf, at: &Buf, sizes: [usize; 4]) -> bool {
        let (device, to, from, at) = (self.device, self.id(dst), self.id(src), self.id(at));
        self.overwrite(dst, 252, |ask| Request::WriteRows {
            device,
            to,
            from,
            at,
            sizes,
            ask,
        })
    }
    fn optimize(&self, s: &Step, w: &mut Buf, states: &mut [&mut Buf], g: &Buf, len: usize) -> bool {
        for b in states.iter_mut() {
            if Arc::get_mut(b).is_none() {
                **b = self.gather(b, &View::whole(len));
            }
        }
        let (device, from, g) = (self.device, self.id(w), self.id(g));
        let states: Vec<u64> = states.iter().map(|b| self.id(b)).collect();
        let request = |to, ask| Request::Optimize {
            device,
            update: (*s).into(),
            to,
            from,
            states: states.clone(),
            g,
            len,
            ask,
        };
        // The question changes nothing: a browser goes on without the answer and does the step itself.
        let key = [&[251, states.len() as u8][..], &encoded(&(device as usize))].concat();
        match self.link.knows(&key, |ask| request(from, ask)) {
            Err(e) => fail(e),
            Ok(Some(true)) => {}
            Ok(_) => return false,
        }
        // Whoever holds the old weights keeps them.
        let to = if Arc::get_mut(w).is_some() { from } else { self.link.id() };
        sent(self.link.send(&request(to, 0)));
        if to != from {
            *w = self.held(to);
        }
        true
    }
    fn attention(&self, q: &Buf, k: &Buf, v: &Buf, a: &Attention) -> Option<Buf> {
        self.ask(&[q, k, v], Call::Attention { a: *a })
    }
    fn rms_norm(
        &self,
        x: &Buf,
        scale: Option<&Buf>,
        rows: usize,
        n: usize,
        eps: f32,
    ) -> Option<Buf> {
        let mut inputs = vec![x];
        inputs.extend(scale);
        self.ask(&inputs, Call::RmsNorm { rows, n, eps })
    }
    fn aggregate(&self, a: &Buf, s: &Aggregate) -> Option<Buf> {
        // Known here, which spares a trip.
        if !s.is_defined() {
            return None;
        }
        self.ask(&[a], Call::Aggregate { s: *s })
    }
    fn norm_rows(&self, a: &Buf, s: &RowNorm) -> Option<Buf> {
        let mut inputs = vec![a];
        inputs.extend(s.scale);
        inputs.extend(s.shift);
        let call = Call::NormRows {
            kind: s.kind,
            ty: s.ty,
            rows: s.rows,
            n: s.n,
            eps: s.eps,
            scale: s.scale.is_some(),
            shift: s.shift.is_some(),
            weights: s.weights,
        };
        self.ask(&inputs, call)
    }
    fn rope(&self, x: &Buf, cos: &Buf, sin: &Buf, r: &Rotary) -> Option<Buf> {
        self.ask(&[x, cos, sin], Call::Rope { r: *r })
    }
    fn compare(&self, ty: DType, how: Relation, xy: [&Buf; 2], shape: &[usize], sa: &[usize], sb: &[usize]) -> Option<Buf> {
        let (shape, sa, sb) = (shape.to_vec(), sa.to_vec(), sb.to_vec());
        self.ask(&xy, Call::Compare { ty, how, shape, sa, sb })
    }
    fn choose(&self, c: &Buf, [a, b]: [&Buf; 2], shape: &[usize], strides: [&[usize]; 3]) -> Option<Buf> {
        let (shape, strides) = (shape.to_vec(), strides.map(<[usize]>::to_vec));
        self.ask(&[c, a, b], Call::Choose { shape, strides })
    }
    fn curve(&self, c: Bent, x: &Buf, g: Option<&Buf>, len: usize) -> Option<Buf> {
        let inputs: Vec<&Buf> = std::iter::once(x).chain(g).collect();
        // A device that has the curves has their slopes: no need to ask.
        if g.is_some() {
            return Some(self.run(&inputs, Call::Curve { c, len }));
        }
        self.ask(&inputs, Call::Curve { c, len })
    }
    fn pair(&self, f: Pair, xy: [&Buf; 2], at: [usize; 2], shape: &[usize], sa: &[usize], sb: &[usize]) -> Option<Buf> {
        let (shape, sa, sb) = (shape.to_vec(), sa.to_vec(), sb.to_vec());
        self.ask(&xy, Call::Pair { f, at, shape, sa, sb })
    }
    fn halves(&self, f: Small, ty: DType, x: &Buf, y: Option<&Buf>, len: usize) -> Option<Buf> {
        let inputs: Vec<&Buf> = std::iter::once(x).chain(y).collect();
        self.ask(&inputs, Call::Halves { f, ty, len })
    }
    fn swiglu(&self, gate: &Buf, up: &Buf, len: usize) -> Option<Buf> {
        self.ask(&[gate, up], Call::SwiGlu { len })
    }
    fn gated_delta(&self, qkv: [&Buf; 3], gates: [&Buf; 2], state: &Buf, d: Delta) -> Option<Buf> {
        let ([q, k, v], [decay, gain]) = (qkv, gates);
        self.ask(&[q, k, v, decay, gain, state], Call::GatedDelta { d })
    }
    fn selective_scan(&self, [u, delta, b, c]: [&Buf; 4], a: &Buf, state: &Buf, s: Selective) -> Option<Buf> {
        self.ask(&[u, delta, b, c, a, state], Call::SelectiveScan { s })
    }
    /// By name: the kernels of forja and those that the server knows. The code goes only to a
    /// server that takes it, the first time.
    fn custom(&self, k: &Kernel, inputs: &[&Buf], params: &[u32], out_words: usize) -> Option<Buf> {
        let call = |code| Call::Custom {
            name: k.name.clone(),
            params: params.into(),
            out: out_words,
            code,
        };
        // Whether a device runs it does not depend on the parameters.
        let device = encoded(&(self.device as usize));
        let key = [&[253][..], &device, k.name.as_bytes()].concat();
        let code = || self.kernels.then(|| Code::of(k));
        self.ask_with(inputs, &key, &encoded(&call(None)), || call(code()))
    }
}

#[cfg(test)]
mod tests {
    /// A method left out gives its default: a slower path, with no wrong result to show it.
    #[test]
    fn every_method_reaches_the_server() {
        // What belongs to the process of the device. `dispatch` is a kernel in WGSL alone, for
        // which callers have another way, and `computes_64` is in the documentation of the crate.
        // `binary_into` gives the same values and only saves a buffer, which the server reuses.
        // TF32 holds for the whole device: one client would take digits from the others.
        const OWN: [&str; 32] = [
            // `recurrent`, its gradient and the copies that these save go to the server.
            "recurrent_kept",
            "recurrent_kept_grad",
            // The kernels one by one go to the server.
            "max_positions",
            "matmul_packed_each",
            "matmul_packed_swiglu",
            "halves_turned",
            // The operations one by one go to the server, whose device may join them.
            "attention_step",
            "attends_prompts",
            // Without it they are opened first.
            "attends_blocks",
            "add_rms_norm",
            // Uploaded each time: the server cannot know which one it is.
            "table",
            // The view is made on the server.
            "download_part",
            // What it writes goes through the network whole.
            "upload_with",
            "upload_bytes",
            "upload_mapped",
            // What every GPU has: kernels that travel cannot count on more.
            "group_memory",
            "shared_memory",
            "set_tf32",
            "tf32",
            "binary_into",
            "shares_memory",
            "limit_memory",
            "clock",
            "computes_64",
            "host",
            "dispatch",
            "fusion_limits",
            "compile",
            "fused",
            "fuser",
            "tape",
            "graph_engine",
        ];
        let methods = |source: &'static str, start: &str| -> Vec<&'static str> {
            let body = source.split_once(start).expect("the block").1;
            let body = body.split_once("\n}").expect("its end").0;
            let names = body.lines().filter_map(|l| l.strip_prefix("    fn "));
            names.map(|l| l.split(['(', '<']).next().unwrap()).collect()
        };
        let all = methods(
            include_str!("../../../src/backend/mod.rs"),
            "\npub trait Backend",
        );
        let here = methods(include_str!("client.rs"), "\nimpl Backend for Remote");
        assert!(all.len() > 40, "{all:?}");
        let known = |m: &&str| here.contains(m) || OWN.contains(m);
        let lost: Vec<_> = all.into_iter().filter(|m| !known(m)).collect();
        assert!(lost.is_empty(), "`Remote` does not forward {lost:?}");
    }
}
