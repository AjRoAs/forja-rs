//! Where the time of a model goes: by layer and by kernel, on the clock of the device.
//!
//! ```
//! use forja::nn::{Linear, Module};
//! use forja::profile::Profile;
//! use forja::{Device, Rng, Tensor};
//!
//! let device = Device::cpu();
//! let layer = Linear::new(64, 64, true, &mut Rng::new(0), &device);
//! let x = Tensor::ones(&[32, 64], &device);
//! let profile = Profile::new(&device).layer("layer", &layer);
//! let (loss, report) = profile.run(|| {
//!     let loss = layer.forward(&x).square().mean();
//!     loss.backward();
//!     loss.item()
//! })?;
//! println!("{report}");
//! assert!(loss.is_finite() && report.busy <= report.wall);
//! # Ok::<(), forja::Error>(())
//! ```
//!
//! - **Layers** of [`crate::nn`] say when they run. Give the model to [`Profile::model`] and they
//!   take the names of its parameters (`blocks.0.attn.qkv`); without it they are called by their
//!   type. [`layer`] and [`scope`] mark code outside `nn`.
//! - **Gradients** are charged to the layer that made the tensor they go through.
//! - **Kernels** are timed by the device: events of CUDA, HIP and OpenCL, timestamps of Vulkan.
//!   Nothing waits between them, so the program launches what it always does. On the CPU, and for
//!   an NPU, a kernel is one operation of the backend.
//! - **[Fused](crate::Fusion) operations** of several layers run in one kernel, `chain of N`. Each
//!   layer gets the part of its time that its operations are of the N, and the launch counts for
//!   the last one.
//! - **Precision:** on CUDA each time leaves out what the events add, about 2 us, which is measured at
//!   the start. Next to NVIDIA's own profiler, the kernels of a transformer added up to 3 % less, and
//!   to 14 % and 25 % more while other programs used the GPU.
//! - **The program runs slower** while it is profiled, up to 3 times on Vulkan with small kernels:
//!   that is time without kernels, [`Report::idle`]. [`Report::clean`] has the time to look at.
//! - Work that forja does on the host for a GPU, such as a singular value decomposition, is idle time
//!   too.
//! - Only the thread that calls [`Profile::run`] is watched, and only on that device.
//!
//! Without a profile running, every mark is one read of a thread-local value.
//!
//! [`Profile::measure`] also times the program without marks, and the device itself ([`Peaks`]), to
//! say how close each layer comes to what its products and reads would take at full speed.

use crate::backend::Backend;
use crate::nn::Module;
use crate::{Device, Result};
use std::borrow::Cow;
use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::marker::PhantomData;
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::Instant;

#[path = "profile/peaks.rs"]
mod peaks;
#[path = "profile/report.rs"]
mod report;

pub use peaks::Peaks;
#[cfg(all(test, feature = "native"))]
pub(crate) use peaks::source as peak_source;
pub use report::{KernelTime, LayerTime, Report};

/// Which pass of a model a kernel belongs to.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Phase {
    /// Computing the output.
    Forward,
    /// Computing gradients.
    Backward,
}

/// What a kernel was launched for. A [`Clock`] keeps it next to the times of the kernel.
#[derive(Clone, Copy, Debug)]
pub struct Mark {
    session: u32,
    scope: u32,
    phase: Phase,
}

/// A kernel that ran, from `start` to `end` in seconds of the clock of the device, whatever its
/// origin.
#[derive(Clone, Debug)]
pub struct Span {
    /// What it was launched for.
    pub mark: Mark,
    /// Its name.
    pub kernel: Cow<'static, str>,
    /// When it started.
    pub start: f64,
    /// When it ended.
    pub end: f64,
}

/// The part of a [`Backend`] that times kernels. Before each launch it asks `mark` whether
/// somebody wants to know.
pub trait Clock {
    /// Called with `true` before a profile and with `false` after it. Profiles may overlap.
    fn watch(&self, on: bool) -> Result<()>;
    /// Waits for the kernels launched with a mark of `session`, and returns them.
    fn collect(&self, session: u32) -> Result<Vec<Span>>;
}

impl Mark {
    /// Which of the profiles that are running asked for it.
    pub fn session(&self) -> u32 {
        self.session
    }
}

/// Whether a [`Profile`] runs in this thread.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
pub(crate) fn running() -> bool {
    HERE.get().is_some()
}

/// The address of the clock that a session listens to: 0 for the host.
pub(crate) fn address<T: ?Sized>(clock: &T) -> usize {
    std::ptr::from_ref(clock).cast::<()>() as usize
}

#[derive(Clone, Copy)]
struct Here {
    session: u32,
    clock: usize,
    scope: u32,
    phase: Phase,
}

thread_local! {
    static HERE: Cell<Option<Here>> = const { Cell::new(None) };
    static SESSION: RefCell<Option<Session>> = const { RefCell::new(None) };
}

/// A layer or a named part of the program, below another one. Number 0 is the whole program.
#[derive(Default)]
struct Scope {
    name: String,
    /// The type of a layer.
    kind: String,
    parent: u32,
    calls: u64,
    /// Made by [`scope`]: layers inside start their names from here.
    base: bool,
}

/// What an operation needs at least: see [`work`].
struct Work {
    scope: u32,
    phase: Phase,
    flops: u64,
    bytes: u64,
}

struct Session {
    /// Paths of the layers of the model by address and type: a layer and its first field start at
    /// the same address.
    names: HashMap<(usize, String), String>,
    scopes: Vec<Scope>,
    by_name: HashMap<(u32, String), u32>,
    by_address: HashMap<(u32, usize, String), u32>,
    host: Vec<Span>,
    work: Vec<Work>,
    /// Who asked for each operation of a kernel that is not all of one layer, and its number.
    shares: HashMap<Vec<(u32, Phase)>, usize>,
    started: Instant,
}

impl Session {
    fn child(&mut self, parent: u32, name: &str) -> u32 {
        if let Some(&s) = self.by_name.get(&(parent, name.to_string())) {
            return s;
        }
        self.scopes.push(Scope {
            name: name.to_string(),
            parent,
            ..Scope::default()
        });
        let new = self.scopes.len() as u32 - 1;
        self.by_name.insert((parent, name.to_string()), new);
        new
    }

    /// The scope of a layer that runs inside `at`.
    fn layer(&mut self, at: u32, address: usize, kind: String) -> u32 {
        let found = if let Some(path) = self.names.get(&(address, kind.clone())).cloned() {
            let mut from = at;
            while from != 0 && !self.scopes[from as usize].base {
                from = self.scopes[from as usize].parent;
            }
            path.split('.')
                .filter(|p| !p.is_empty())
                .fold(from, |s, part| self.child(s, part))
        } else if at != 0 && self.scopes[at as usize].kind == kind {
            // One form of a layer calls another, or a wrapper calls what it wraps.
            at
        } else if let Some(&s) = self.by_address.get(&(at, address, kind.clone())) {
            s
        } else {
            let name = (1..)
                .map(|i| {
                    if i == 1 {
                        kind.clone()
                    } else {
                        format!("{kind} {i}")
                    }
                })
                .find(|n| !self.by_name.contains_key(&(at, n.clone())))
                .unwrap();
            let new = self.child(at, &name);
            self.by_address.insert((at, address, kind.clone()), new);
            new
        };
        // A part without a name of its own, such as a flattened feed-forward, is its parent.
        let known = &mut self.scopes[found as usize].kind;
        if known.is_empty() {
            *known = kind;
        }
        found
    }
}

/// Goes back to the scope from before when dropped.
#[must_use = "the scope ends when this is dropped"]
pub struct Scoped {
    before: Option<Here>,
    /// The scope belongs to its thread.
    _here: PhantomData<*const ()>,
}

impl Scoped {
    const NONE: Scoped = Scoped {
        before: None,
        _here: PhantomData,
    };
    fn enter(from: Here, to: Here) -> Scoped {
        HERE.set(Some(to));
        Scoped {
            before: Some(from),
            _here: PhantomData,
        }
    }
}

impl Drop for Scoped {
    fn drop(&mut self) {
        if self.before.is_some() {
            HERE.set(self.before);
        }
    }
}

/// Charges the kernels launched until the result is dropped to `layer`. The layers of
/// [`crate::nn`] start with it; one written outside may do the same in its `forward`.
#[inline]
pub fn layer<M: Module + ?Sized>(layer: &M) -> Scoped {
    match HERE.get() {
        None => Scoped::NONE,
        Some(here) => enter(here, |s| s.layer(here.scope, address(layer), layer.kind())),
    }
}

/// Runs `f` as a part of the program called `name`, inside the one that is running.
pub fn scope<T>(name: &str, f: impl FnOnce() -> T) -> T {
    let _scope = named(name);
    f()
}

/// [`scope`] until the result is dropped.
#[inline]
pub fn named(name: &str) -> Scoped {
    match HERE.get() {
        None => Scoped::NONE,
        Some(here) => enter(here, |s| {
            let new = s.child(here.scope, name);
            s.scopes[new as usize].base = true;
            new
        }),
    }
}

#[cold]
fn enter(here: Here, find: impl FnOnce(&mut Session) -> u32) -> Scoped {
    let scope = SESSION.with_borrow_mut(|s| {
        let s = s.as_mut().expect("a mark without its session");
        let scope = find(s);
        s.scopes[scope as usize].calls += u64::from(scope != here.scope);
        scope
    });
    Scoped::enter(here, Here { scope, ..here })
}

/// The running scope, for the tensors made in it. 0 without a profile.
#[inline]
pub(crate) fn origin() -> u64 {
    HERE.get()
        .map_or(0, |h| u64::from(h.session) << 32 | u64::from(h.scope))
}

/// Charges what follows to the gradients of the scope that `origin` returned.
#[inline]
pub(crate) fn gradients(origin: u64) -> Scoped {
    let Some(here) = HERE.get() else {
        return Scoped::NONE;
    };
    // A tensor from before this profile has no scope in it.
    let scope = if (origin >> 32) as u32 == here.session {
        origin as u32
    } else {
        0
    };
    let phase = Phase::Backward;
    Scoped::enter(
        here,
        Here {
            scope,
            phase,
            ..here
        },
    )
}

/// Who asked for an operation that runs later. Nobody without a profile.
#[derive(Clone, Copy)]
pub(crate) struct Place(Option<(u32, u32, Phase)>);

#[inline]
pub(crate) fn place() -> Place {
    Place(HERE.get().map(|h| (h.session, h.scope, h.phase)))
}

/// Set in [`Mark::scope`] when the rest of it is a position in [`Session::shares`].
const SHARED: u32 = 1 << 31;

/// Charges the kernels launched until the result is dropped to those who asked for its operations,
/// in equal parts. What was asked for outside this profile goes to the whole program.
#[inline]
pub(crate) fn charge(places: impl IntoIterator<Item = Place>) -> Scoped {
    match HERE.get() {
        None => Scoped::NONE,
        Some(here) => split(here, places.into_iter().collect()),
    }
}

#[cold]
fn split(here: Here, places: Vec<Place>) -> Scoped {
    let known = |p: &Place| match p.0 {
        Some((session, scope, phase)) if session == here.session => (scope, phase),
        _ => (0, Phase::Forward),
    };
    let list: Vec<(u32, Phase)> = places.iter().map(known).collect();
    let (scope, phase) = *list.last().expect("a kernel has operations");
    if list.iter().all(|p| *p == (scope, phase)) {
        return Scoped::enter(here, Here { scope, phase, ..here });
    }
    let at = SESSION.with_borrow_mut(|s| {
        let s = s.as_mut().expect("a mark without its session");
        let next = s.shares.len();
        *s.shares.entry(list).or_insert(next)
    });
    let scope = SHARED | at as u32;
    Scoped::enter(here, Here { scope, phase, ..here })
}

/// The mark for a kernel that the backend at `clock` is about to launch, if somebody is timing it.
#[inline]
#[cfg_attr(not(any(feature = "native", feature = "gpu")), allow(dead_code))]
pub(crate) fn mark(clock: usize) -> Option<Mark> {
    HERE.get().filter(|h| h.clock == clock).map(|h| Mark {
        session: h.session,
        scope: h.scope,
        phase: h.phase,
    })
}

/// Notes that the running scope needs `flops` operations on `F32` and to read or write `bytes`, for
/// the comparison with [`Peaks`].
#[inline]
pub fn work(flops: usize, bytes: usize) {
    if let Some(h) = HERE.get() {
        SESSION.with_borrow_mut(|s| {
            if let Some(s) = s {
                s.work.push(Work {
                    scope: h.scope,
                    phase: h.phase,
                    flops: flops as u64,
                    bytes: bytes as u64,
                });
            }
        });
    }
}

/// Times an operation on the host until it is dropped. One inside another does not count.
pub(crate) struct HostSpan(Option<(&'static str, Here, f64)>);

#[inline]
pub(crate) fn host(kernel: &'static str) -> HostSpan {
    match HERE.get() {
        Some(here) if here.clock == 0 => open_host(kernel, here),
        _ => HostSpan(None),
    }
}

/// No clock has this address: it stands for the inside of an operation of the host.
const INSIDE: usize = usize::MAX;

#[cold]
fn open_host(kernel: &'static str, here: Here) -> HostSpan {
    HERE.set(Some(Here {
        clock: INSIDE,
        ..here
    }));
    HostSpan(Some((kernel, here, now())))
}

fn now() -> f64 {
    SESSION.with_borrow(|s| {
        s.as_ref()
            .map_or(0.0, |s| s.started.elapsed().as_secs_f64())
    })
}

impl Drop for HostSpan {
    fn drop(&mut self) {
        let Some((kernel, here, start)) = self.0.take() else {
            return;
        };
        let end = now();
        HERE.set(Some(here));
        let mark = Mark {
            session: here.session,
            scope: here.scope,
            phase: here.phase,
        };
        SESSION.with_borrow_mut(|s| {
            if let Some(s) = s {
                s.host.push(Span {
                    mark,
                    kernel: kernel.into(),
                    start,
                    end,
                });
            }
        });
    }
}

/// A session of this thread, which ends when dropped.
struct Watch<'a> {
    clock: Option<&'a dyn Clock>,
    before: (Option<Here>, Option<Session>),
}

impl Drop for Watch<'_> {
    fn drop(&mut self) {
        HERE.set(self.before.0);
        SESSION.replace(self.before.1.take());
        if let Some(c) = self.clock {
            // A device that fails here has failed in the program too.
            let _ = c.watch(false);
        }
    }
}

/// Times programs on one device. See [the module](self).
pub struct Profile<'a> {
    device: Device,
    names: Vec<(usize, String, String)>,
    _model: PhantomData<&'a dyn Module>,
}

impl<'a> Profile<'a> {
    /// A profile of programs that run on `device`.
    pub fn new(device: &Device) -> Profile<'a> {
        Profile {
            device: device.clone(),
            names: Vec::new(),
            _model: PhantomData,
        }
    }

    /// Calls the layers of `model` by their names in it.
    pub fn model(self, model: &'a dyn Module) -> Profile<'a> {
        self.layer("", model)
    }

    /// Calls a layer `name`, and those inside `name.` and their names in it.
    pub fn layer(mut self, name: &str, layer: &'a dyn Module) -> Profile<'a> {
        self.names
            .push((address(layer), layer.kind(), name.to_string()));
        for (child, m) in layer.children() {
            let path = if name.is_empty() {
                child
            } else {
                format!("{name}.{child}")
            };
            self = self.layer(&path, m);
        }
        self
    }

    /// Runs `f` once and says where its time went. The first run of a program also compiles
    /// kernels: run it before, or use [`Profile::measure`].
    ///
    /// Tensors that `f` returns are finished. Not for browsers, which have no such clocks.
    pub fn run<T>(&self, f: impl FnOnce() -> T) -> Result<(T, Report)> {
        static NEXT: AtomicU32 = AtomicU32::new(1);
        let backend: &dyn Backend = &*self.device.0;
        let clock = backend.clock();
        let on_host = clock.is_none() && backend.host(&backend.upload(vec![0])).is_some();
        let session = NEXT.fetch_add(1, Ordering::Relaxed);
        self.device.sync()?;
        if let Some(c) = clock {
            c.watch(true)?;
        }
        let started = Instant::now();
        let new = Session {
            names: (self.names.iter().cloned())
                .map(|(at, kind, path)| ((at, kind), path))
                .collect(),
            scopes: vec![Scope::default()],
            by_name: HashMap::new(),
            by_address: HashMap::new(),
            host: Vec::new(),
            work: Vec::new(),
            shares: HashMap::new(),
            started,
        };
        let here = Here {
            session,
            // Without a clock nothing matches the last one, and the report has no kernels.
            clock: clock.map_or(if on_host { 0 } else { INSIDE }, address),
            scope: 0,
            phase: Phase::Forward,
        };
        let watch = Watch {
            clock,
            before: (HERE.replace(Some(here)), SESSION.replace(Some(new))),
        };
        let out = f();
        self.device.sync()?;
        let wall = started.elapsed().as_secs_f64();
        let mut done = SESSION.replace(None).expect("the session of this profile");
        // Collecting may use the device, which is not part of the program.
        HERE.set(None);
        let spans = match clock {
            Some(c) => c.collect(session)?,
            None => std::mem::take(&mut done.host),
        };
        drop(watch);
        Ok((out, Report::new(self.device.name(), wall, done, spans)))
    }

    /// Runs `f` twice to warm up, once without marks for [`Report::clean`] and once with them, and
    /// measures the [`Peaks`] of the device. `f` has to do the same work every time.
    pub fn measure(&self, mut f: impl FnMut()) -> Result<Report> {
        for _ in 0..2 {
            f();
        }
        self.device.sync()?;
        let start = Instant::now();
        f();
        self.device.sync()?;
        let clean = start.elapsed().as_secs_f64();
        let ((), mut report) = self.run(f)?;
        report.clean = Some(clean);
        report.peaks = Some(Peaks::measure(&self.device)?);
        Ok(report)
    }
}

impl Report {
    fn new(device: String, wall: f64, session: Session, mut spans: Vec<Span>) -> Report {
        spans.sort_by(|a, b| a.start.total_cmp(&b.start));
        // Two kernels that ran at once share the time: it goes to the first.
        let mut until = f64::NEG_INFINITY;
        let mut rows: HashMap<(u32, Phase, Cow<'static, str>), (u64, f64)> = HashMap::new();
        let mut shares: Vec<(Vec<(u32, Phase)>, usize)> = session.shares.into_iter().collect();
        shares.sort_by_key(|s| s.1);
        for s in spans {
            let seconds = (s.end - s.start.max(until)).max(0.0);
            until = until.max(s.end);
            let alone = [(s.mark.scope, s.mark.phase)];
            let places = match s.mark.scope & SHARED {
                0 => &alone[..],
                _ => &shares[(s.mark.scope ^ SHARED) as usize].0,
            };
            for (i, &(scope, phase)) in places.iter().enumerate() {
                let row = rows.entry((scope, phase, s.kernel.clone())).or_default();
                // Launched once, for its last operation.
                row.0 += u64::from(i + 1 == places.len());
                row.1 += seconds / places.len() as f64;
            }
        }
        let mut work: HashMap<(u32, Phase, u64, u64), u64> = HashMap::new();
        for w in session.work {
            *work
                .entry((w.scope, w.phase, w.flops, w.bytes))
                .or_default() += 1;
        }
        report::build(device, wall, &session.scopes, rows, work)
    }
}
