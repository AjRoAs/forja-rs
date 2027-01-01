//! Automatic fusion: a [`Backend`] around another one that puts element-by-element operations off
//! until something needs their values, and then runs a whole chain of them in one generated kernel.
//!
//! There is no queue. A pending result is a buffer that remembers its operation and its operands,
//! so a chain is found by walking back from the buffer that is needed, and a result that is dropped
//! before anybody reads it is never computed. Inside a chain, a result that somebody else still
//! holds is written too, by the same kernel. Everything else (products, convolutions, reads...)
//! first computes its operands and then goes straight to the backend inside.
//!
//! Tensors never change once made, so the order in which chains run does not matter. The exception,
//! [`Backend::write`], needs the only handle to its buffer, and a pending result that reads the
//! buffer holds another.
//!
//! What is pending also runs when somebody waits for the device or wants its failures:
//! [`Backend::sync`], [`Backend::flush`] and [`attempt`](crate::attempt).

mod kernels;
mod program;
use kernels::Kernels;
#[cfg(any(feature = "gpu", feature = "native"))]
pub(crate) use program::{Language, label};
pub use program::{Limits, Program, Step};

use super::*;
use crate::failure::{caught, lock};
use crate::profile::{Place, charge, place};
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::{Mutex, OnceLock, Weak};

/// Operations in one kernel. Longer chains are cut.
const MAX_STEPS: usize = 32;
/// Pending operations behind a result, in one kernel or more.
const MAX_PENDING: usize = 64;
/// Pending results listed before looking for those that are gone.
const LISTED: usize = 256;

#[derive(Clone, Copy, Debug)]
enum Op {
    Unary(Unary),
    Binary(DType, Binary),
    /// Not a slope: its product with the gradient is another operation.
    Curve(Bent),
    Pair(Pair),
    /// To `F32` from `I32`, or the other way round.
    Cast(DType),
    /// A view of the only operand.
    Copy,
    /// Of `[outer, n, inner]`, with `outer` last.
    Reduce(Aggregate),
    /// The kernel `move_turn` for elements of 16 bits: only [`Backend::halves`] joins it.
    Turn([u32; 12]),
}

struct Arg {
    buf: Buf,
    /// `None` reads the operand element by element.
    view: Option<View>,
}

impl Arg {
    /// The operand, if it is pending and joins the kernel of its user. Results read out of order
    /// and those of reductions and turns get a kernel of their own.
    fn inline(&self) -> Option<Arc<Expr>> {
        let pending = lazy(&self.buf).filter(|_| self.view.is_none()).and_then(Lazy::pending);
        pending.filter(|e| self.takes(e))
    }
    /// The same for an operand that is known to be pending.
    fn takes(&self, e: &Expr) -> bool {
        self.view.is_none() && !matches!(e.op, Op::Reduce(..) | Op::Turn(..))
    }
}

/// An operation that has not run.
struct Expr {
    op: Op,
    args: Vec<Arg>,
    /// Operations and buffers of the kernel that would compute it, at most.
    steps: usize,
    buffers: usize,
    /// Pending operations, also those of other kernels that have to run before.
    pending: usize,
    /// Hash of the operations of that kernel and of how they read their operands.
    tree: u64,
    /// Who asked for it, for a profile.
    place: Place,
}

/// The result of an operation that may not have run yet.
struct Lazy {
    len: usize,
    expr: Mutex<Option<Arc<Expr>>>,
    ready: OnceLock<Buf>,
}

impl Lazy {
    fn pending(&self) -> Option<Arc<Expr>> {
        if self.ready.get().is_some() {
            return None;
        }
        lock(&self.expr).clone()
    }
    fn finish(&self, buf: Buf) {
        let _ = self.ready.set(buf);
        // Lets go of the operands, once the lock is free.
        let expr = lock(&self.expr).take();
        drop(expr);
    }
}

/// One more number in a hash.
fn mix(h: u64, v: u64) -> u64 {
    (h.rotate_left(5) ^ v).wrapping_mul(0x517c_c1b7_2722_0a95)
}

impl Op {
    fn hash(self) -> u64 {
        let int = |ty: DType| (ty == DType::I32) as u64;
        let [kind, ty, code] = match self {
            Op::Unary(op) => [1, 0, op.code().0 as u64],
            Op::Binary(ty, op) => [2, int(ty), op as u64],
            Op::Cast(to) => [3, int(to), 0],
            Op::Copy => [4, 0, 0],
            Op::Reduce(f) => [5, int(f.from), f.op as u64],
            Op::Curve(c) => [6, 0, c.curve as u64],
            Op::Pair(f) => [7, 0, f as u64],
            Op::Turn(..) => [8, 0, 0],
        };
        mix(mix(kind, ty), code)
    }
}

/// How a kernel reads an operand: what makes it another kernel, and not the numbers it is given.
fn way(view: Option<&View>) -> u64 {
    view.map_or(6, |v| v.strides.iter().fold(7 + (v.offset > 0) as u64, |h, &s| mix(h, s.min(2) as u64)))
}

fn lazy(b: &Buf) -> Option<&Lazy> {
    b.downcast_ref::<Lazy>()
}

fn address(b: &Buf) -> *const u8 {
    Arc::as_ptr(b).cast()
}

/// How a device runs chains of element-by-element operations. The values are the same.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fusion {
    /// Every operation on its own, when it is called.
    Off,
    /// In one kernel, once it has run unfused enough times to make building it worth while.
    On,
    /// In one kernel from the first time, waiting while it is built.
    Wait,
}

/// What has run so far, for tests and measurements.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Counts {
    /// Kernels that ran several operations, and how many operations those were.
    pub kernels: usize,
    /// Operations that ran in those kernels.
    pub fused: usize,
    /// Operations that waited and then ran alone.
    pub single: usize,
}

/// The layer around a backend that fuses its operations.
pub struct Fuser {
    inner: Arc<dyn Backend>,
    limits: Limits,
    /// A [`Fusion`].
    mode: AtomicU8,
    kernels: Kernels,
    /// Held while a chain runs, so that two threads do not run the same one.
    running: Mutex<Counts>,
    /// Results that may be pending, the oldest first, and how many to list before dropping those
    /// that are not.
    listed: Mutex<(Vec<Weak<Lazy>>, usize)>,
}

/// The layers of all open devices.
static FUSERS: Mutex<Vec<Weak<Fuser>>> = Mutex::new(Vec::new());

/// Runs what is pending on every device.
pub(crate) fn settle_all() {
    let all: Vec<Arc<Fuser>> = lock(&FUSERS).iter().filter_map(Weak::upgrade).collect();
    all.iter().for_each(|f| f.settle());
}

impl Fuser {
    /// Wraps `inner` if kernels can be generated for it.
    pub(crate) fn wrap(inner: Arc<dyn Backend>) -> Arc<dyn Backend> {
        let Some(limits) = inner.fusion_limits() else {
            return inner;
        };
        let mode = match std::env::var("FORJA_FUSION").as_deref() {
            Ok("off") => Fusion::Off,
            Ok("wait") => Fusion::Wait,
            _ => Fusion::On,
        };
        let fuser = Arc::new(Fuser {
            inner,
            limits,
            mode: AtomicU8::new(mode as u8),
            kernels: Kernels::default(),
            running: Default::default(),
            listed: Default::default(),
        });
        let mut all = lock(&FUSERS);
        all.retain(|f| f.strong_count() > 0);
        all.push(Arc::downgrade(&fuser));
        fuser
    }

    /// Changes the mode and returns what it was. What is pending stays so.
    pub fn set(&self, mode: Fusion) -> Fusion {
        let old = self.mode.swap(mode as u8, Ordering::Relaxed);
        [Fusion::Off, Fusion::On, Fusion::Wait][old as usize]
    }
    /// What has run since the device was opened.
    pub fn counts(&self) -> Counts {
        *lock(&self.running)
    }
    /// Whether to put the operation at hand off.
    fn on(&self) -> bool {
        match self.mode.load(Ordering::Relaxed) {
            m if m == Fusion::Off as u8 => false,
            m if m == Fusion::Wait as u8 => true,
            _ => self.kernels.looking(),
        }
    }

    /// Runs `p` as one kernel, if it can be built.
    fn fused(&self, p: &Program, inputs: &[Buf], places: impl IntoIterator<Item = Place>) -> Option<Vec<Buf>> {
        // The kernels of reductions have parameters of their own.
        let own = if p.fold.is_some() { crate::backend::aggregate::PARAMS } else { 0 };
        if inputs.len() >= self.limits.buffers || p.params().len() + own > self.limits.params {
            return None;
        }
        let key = p.key();
        if !self.kernels.ready(&self.inner, &key, p) {
            return None;
        }
        let _place = charge(places);
        self.inner.fused(&key, p, &inputs.iter().collect::<Vec<_>>())
    }

    /// Computes every pending result that somebody still holds.
    fn settle(&self) {
        // The newest first: they take those before them into their kernels. Without the lock while
        // one runs, and leaving the rest listed if it fails.
        loop {
            let last = lock(&self.listed).0.pop();
            let Some(last) = last else { return };
            if let Some(b) = last.upgrade() {
                self.force(&(b as Buf));
            }
        }
    }

    /// The buffer of the backend inside, computed now if it was pending.
    pub(crate) fn force(&self, b: &Buf) -> Buf {
        match lazy(b).map(|l| l.ready.get()) {
            None => b.clone(),
            Some(Some(done)) => done.clone(),
            Some(None) => self.resolved(b, &mut lock(&self.running)),
        }
    }

    /// Takes the wrapper off a buffer that is about to be written, so that the backend sees whether
    /// this is the only handle. False if there are others.
    fn own(&self, b: &mut Buf) -> bool {
        if lazy(b).is_some() {
            if Arc::strong_count(b) > 1 {
                return false;
            }
            *b = self.force(b);
        }
        true
    }

    /// [`Fuser::force`] for who holds the lock.
    fn resolved(&self, b: &Buf, counts: &mut Counts) -> Buf {
        match lazy(b).map(|l| l.ready.get()) {
            None => b.clone(),
            Some(Some(done)) => done.clone(),
            Some(None) => self.run(b, counts),
        }
    }

    fn defer(&self, op: Op, mut args: Vec<Arg>, len: usize) -> Buf {
        let mut expr = Expr { op, args: Vec::new(), steps: 1, buffers: 1, pending: 1, tree: 0, place: place() };
        let measure = |expr: &mut Expr, args: &[Arg]| {
            (expr.steps, expr.buffers, expr.pending, expr.tree) = (1, 1, 1, op.hash());
            for a in args {
                let pending = lazy(&a.buf).and_then(Lazy::pending);
                expr.pending += pending.as_ref().map_or(0, |e| e.pending);
                let tree = match pending.filter(|e| a.takes(e)) {
                    Some(e) => {
                        expr.steps += e.steps;
                        expr.buffers += e.buffers;
                        e.tree
                    }
                    None => {
                        expr.buffers += 1;
                        way(a.view.as_ref())
                    }
                };
                expr.tree = mix(expr.tree, tree);
            }
        };
        measure(&mut expr, &args);
        if expr.steps > MAX_STEPS || expr.buffers > self.limits.buffers || expr.pending > MAX_PENDING {
            args.iter_mut().for_each(|a| a.buf = self.force(&a.buf));
            measure(&mut expr, &args);
        }
        expr.args = args;
        let new = Arc::new(Lazy { len, expr: Mutex::new(Some(Arc::new(expr))), ready: OnceLock::new() });
        let mut listed = lock(&self.listed);
        let (all, most) = &mut *listed;
        if all.len() >= LISTED.max(*most) {
            all.retain(|l| l.upgrade().is_some_and(|l| l.ready.get().is_none()));
            *most = 2 * all.len();
        }
        all.push(Arc::downgrade(&new));
        new
    }

    /// The normalization of a sum that has not been computed, and the sum with it.
    fn sum_and_norm(&self, x: &Buf, scale: Option<&Buf>, rows: usize, n: usize, eps: f32) -> Option<Buf> {
        let node = lazy(x)?;
        node.pending()?;
        let mut counts = lock(&self.running);
        // Again: another thread may have computed it since.
        let expr = node.pending()?;
        let (Op::Binary(DType::F32, Binary::Add), [a, b]) = (expr.op, &expr.args[..]) else {
            return None;
        };
        if a.view.is_some() || b.view.is_some() || node.len != rows * n {
            return None;
        }
        let bufs = [a, b].map(|a| self.resolved(&a.buf, &mut counts));
        let [sum, y] = {
            let _place = charge([expr.place, place()]);
            self.inner.add_rms_norm(bufs.each_ref(), scale, rows, n, eps)?
        };
        node.finish(sum);
        counts.kernels += 1;
        counts.fused += 2;
        // There is nothing to build, so from now on putting operations off pays.
        self.kernels.paid();
        Some(y)
    }

    /// An operand read through strides over `shape`, which has `len` elements.
    fn arg(&self, b: &Buf, shape: &[usize], strides: &[usize], len: usize) -> Arg {
        // The usual case, without the work of the other one.
        let mut next = 1;
        let dense = shape.iter().zip(strides).rev().all(|(&n, &s)| {
            let fits = n == 1 || s == next;
            next *= n;
            fits
        });
        if dense && lazy(b).is_none_or(|l| l.len == len) {
            return Arg { buf: b.clone(), view: None };
        }
        let (sizes, [strides]) = collapse(shape, [strides]);
        let in_order = sizes.len() == 1 && (strides[0] == 1 || len == 1);
        let whole = in_order && lazy(b).is_none_or(|l| l.len == len);
        if whole {
            return Arg { buf: b.clone(), view: None };
        }
        // Of a run of a buffer that has not been copied, like a statistic per channel among others, the kernel reads
        // the buffer. If that one is pending too, it is not time to compute it yet.
        let ready = |b: &Buf| lazy(b).is_none_or(|l| l.ready.get().is_some());
        let run = lazy(b).and_then(Lazy::pending).filter(|e| matches!(e.op, Op::Copy) && ready(&e.args[0].buf));
        let from = run.and_then(|_| self.in_place(b));
        let (buf, offset) = from.unwrap_or_else(|| (b.clone(), 0));
        Arg { buf, view: Some(View { offset, sizes, strides }) }
    }

    /// Where the values of a view that has not been copied are, if they are next to each other.
    fn in_place(&self, b: &Buf) -> Option<(Buf, usize)> {
        let expr = lazy(b)?.pending().filter(|e| matches!(e.op, Op::Copy))?;
        let from = &expr.args[0];
        let view = from.view.as_ref().filter(|v| in_a_row(&v.sizes, &v.strides))?;
        Some((self.force(&from.buf), view.offset))
    }

    /// A buffer that starts with the values of `b`, for kernels that are told how many to read: the first
    /// ones of another buffer are not copied. Reading a number of a `Bool` or an `F16` took a kernel more.
    fn start_of(&self, b: &Buf) -> Buf {
        match self.in_place(b) {
            Some((from, 0)) => from,
            _ => self.force(b),
        }
    }

    /// Computes `root`, which is pending, and what others hold of the chain that leads to it.
    fn run(&self, root: &Buf, counts: &mut Counts) -> Buf {
        let node = lazy(root).expect("only pending results run");
        let expr = node.pending().expect("only pending results run");
        let wait = self.mode.load(Ordering::Relaxed) == Fusion::Wait as u8;
        if expr.steps == 1 || !(wait || self.kernels.pays(expr.tree, expr.steps, self.elements(&expr, node))) {
            return self.alone(node, &expr, counts);
        }
        let Op::Reduce(f) = expr.op else {
            return self.chain(root, None, counts).unwrap_or_else(|| self.alone(node, &expr, counts));
        };
        // Somebody may have needed the operand since.
        let first = expr.args[0].inline().and_then(|_| self.chain(&expr.args[0].buf, Some((f, expr.place)), counts));
        let Some(y) = first else {
            // The operand may still get a kernel of its own.
            self.resolved(&expr.args[0].buf, counts);
            return self.alone(node, &expr, counts);
        };
        node.finish(y.clone());
        y
    }

    /// The elements that the operations of a chain go over.
    fn elements(&self, e: &Expr, node: &Lazy) -> usize {
        if let Op::Reduce(f) = e.op { node.len * f.n } else { node.len }
    }

    /// Computes `node`, whose operation is `e`, and the pending results it needs one by one, as
    /// without fusion.
    fn alone(&self, node: &Lazy, e: &Expr, counts: &mut Counts) -> Buf {
        if let Some(done) = self.sloped(e, node.len, counts) {
            node.finish(done.clone());
            return done;
        }
        // Alone, only copies and pairs start reading further on.
        let anywhere = matches!(e.op, Op::Copy | Op::Pair(..));
        let bufs = e.args.iter().map(|a| match (self.operand(a, counts), &a.view) {
            (b, Some(v)) if v.offset > 0 && !anywhere => {
                let last: usize = v.sizes.iter().zip(&v.strides).map(|(n, s)| (n - 1) * s).sum();
                self.inner.gather(&b, &View { offset: v.offset, sizes: vec![last + 1], strides: vec![1] })
            }
            (b, _) => b,
        });
        let bufs: Vec<Buf> = bufs.collect();
        counts.single += 1;
        let done = self.single(e, node.len, &bufs);
        node.finish(done.clone());
        done
    }

    fn operand(&self, a: &Arg, counts: &mut Counts) -> Buf {
        match (lazy(&a.buf), a.inline()) {
            (Some(node), Some(e)) => self.alone(node, &e, counts),
            _ => self.resolved(&a.buf, counts),
        }
    }

    /// The product of a slope that nobody else holds and a gradient, which have a kernel together.
    fn sloped(&self, e: &Expr, len: usize, counts: &mut Counts) -> Option<Buf> {
        let (Op::Binary(DType::F32, Binary::Mul), [slope, g]) = (e.op, &e.args[..]) else {
            return None;
        };
        let inner = slope.inline().filter(|_| g.view.is_none() && Arc::strong_count(&slope.buf) == 1)?;
        let Op::Curve(c) = inner.op else { return None };
        if !c.curve.is_slope() {
            return None;
        }
        // A slope never reads its operand through a view.
        let (x, g) = (self.operand(&inner.args[0], counts), self.operand(g, counts));
        counts.single += 2;
        let _place = charge([inner.place, e.place]);
        self.inner.curve(c, &x, Some(&g), len)
    }

    /// Runs the chain that ends in `root` in one kernel, if there can be one. With `fold`, returns
    /// that reduction and stores nothing else, so then there is no kernel either if somebody holds a
    /// part of the chain.
    fn chain(&self, root: &Buf, fold: Option<(Aggregate, Place)>, counts: &mut Counts) -> Option<Buf> {
        let mut order: Vec<Link> = Vec::new();
        self.visit(root, &mut order, counts);
        // Handles to a result: one in `order`, one per use in the chain, and those of others. The
        // use of the root is the reduction, or the caller.
        let shared: Vec<bool> = order.iter().map(|l| Arc::strong_count(&l.buf) > 1 + l.uses).collect();
        let last = order.len() - 1;
        if fold.is_some() && shared.contains(&true) || fold.is_none() && order.len() == 1 {
            return None;
        }

        let mut p = Program { len: lazy(root)?.len, fold: fold.map(|f| f.0), ..Program::default() };
        let mut inputs: Vec<Buf> = Vec::new();
        // The steps of the results in `order`.
        let mut at: Vec<usize> = Vec::with_capacity(order.len());
        for l in &order {
            let mut operands = [0; 2];
            for (slot, a) in operands.iter_mut().zip(&l.expr.args) {
                let known = order[..at.len()].iter().position(|l| address(&l.buf) == address(&a.buf));
                *slot = match known.filter(|_| a.view.is_none()) {
                    Some(k) => at[k],
                    None => p.read(&mut inputs, settled(&a.buf), a.view.as_ref()),
                };
            }
            let [x, y] = operands;
            at.push(match l.expr.op {
                Op::Unary(op) => p.push(Step::Unary(op, x)),
                Op::Binary(ty, op) => p.push(Step::Binary(ty, op, x, y)),
                Op::Curve(c) => p.push(Step::Curve(c, x)),
                Op::Pair(f) => p.push(Step::Pair(f, x, y)),
                Op::Cast(to) => p.push(Step::Cast(to, x)),
                Op::Copy => x,
                Op::Reduce(..) | Op::Turn(..) => unreachable!("they have kernels of their own"),
            });
        }
        let mut outputs = vec![last];
        if fold.is_none() {
            let room = self.limits.buffers.saturating_sub(inputs.len() + 1);
            outputs.extend((0..last).filter(|&i| shared[i]).take(room));
        }
        p.outputs = outputs.iter().map(|&i| at[i]).collect();
        if let Some(f) = p.fold {
            p.len = f.lines();
        }
        let places = order.iter().map(|l| l.expr.place).chain(fold.map(|f| f.1));
        let done = self.fused(&p, &inputs, places)?;
        counts.kernels += 1;
        counts.fused += order.len() + fold.is_some() as usize;
        if fold.is_none() {
            for (&i, d) in outputs.iter().zip(&done) {
                lazy(&order[i].buf)?.finish(d.clone());
            }
        }
        done.into_iter().next()
    }

    /// Appends to `order` the pending results that belong in the kernel of `b` and then `b`, once
    /// each. Runs the operands that need a kernel of their own.
    fn visit(&self, b: &Buf, order: &mut Vec<Link>, counts: &mut Counts) {
        if let Some(l) = order.iter_mut().find(|l| address(&l.buf) == address(b)) {
            l.uses += 1;
            return;
        }
        let expr = lazy(b).and_then(Lazy::pending).expect("part of a chain");
        for a in expr.args.iter().filter(|a| a.inline().is_none()) {
            self.resolved(&a.buf, counts);
        }
        // What ran just now may have stored some of these.
        for a in expr.args.iter().filter(|a| a.inline().is_some()) {
            self.visit(&a.buf, order, counts);
        }
        order.push(Link { buf: b.clone(), expr, uses: 1 });
    }

    /// One operation on the backend inside.
    fn single(&self, e: &Expr, len: usize, bufs: &[Buf]) -> Buf {
        let _place = charge([e.place]);
        match e.op {
            Op::Unary(op) => self.inner.unary(op, &bufs[0], len),
            Op::Cast(to) => {
                let from = if to == DType::I32 { DType::F32 } else { DType::I32 };
                self.inner.cast(&bufs[0], from, to, len)
            }
            Op::Copy => {
                let view = e.args[0].view.as_ref().expect("a copy has a view");
                self.inner.gather(&bufs[0], view)
            }
            Op::Binary(ty, op) => {
                let [a, b] = [0, 1].map(|k| e.args[k].view.as_ref());
                if a.is_none() && b.is_none() {
                    return self.inner.binary(ty, op, &bufs[0], &bufs[1], &[len], &[1], &[1]);
                }
                let dense = View { offset: 0, sizes: vec![len], strides: vec![1] };
                let (sizes, sa, sb) = common_axes(a.unwrap_or(&dense), b.unwrap_or(&dense));
                self.inner.binary(ty, op, &bufs[0], &bufs[1], &sizes, &sa, &sb)
            }
            Op::Curve(c) if c.curve.is_slope() => {
                let one = self.inner.upload(vec![1f32.to_bits()]);
                let ones = self.inner.gather(&one, &View { offset: 0, sizes: vec![len], strides: vec![0] });
                self.inner.curve(c, &bufs[0], Some(&ones), len).expect("a deferred curve has a kernel")
            }
            Op::Curve(c) => self.inner.curve(c, &bufs[0], None, len).expect("a deferred curve has a kernel"),
            Op::Pair(f) => {
                let dense = View { offset: 0, sizes: vec![len], strides: vec![1] };
                let [a, b] = [0, 1].map(|k| e.args[k].view.as_ref().unwrap_or(&dense));
                let (sizes, sa, sb) = common_axes(a, b);
                let out = self.inner.pair(f, [&bufs[0], &bufs[1]], [a.offset, b.offset], &sizes, &sa, &sb);
                out.expect("a deferred pair has a kernel")
            }
            Op::Reduce(f) => self.inner.aggregate(&bufs[0], &f).expect("a GPU has every statistic"),
            Op::Turn(p) => {
                let turn = crate::backend::movement::turn();
                self.inner.custom(turn, &[&bufs[0]], &p, len).expect("a deferred turn has a kernel")
            }
        }
    }
}

/// A result in a chain, and how many operands of the chain it is.
struct Link {
    buf: Buf,
    expr: Arc<Expr>,
    uses: usize,
}

/// Whether a view with these joined axes is a run of its buffer.
fn in_a_row(sizes: &[usize], strides: &[usize]) -> bool {
    matches!((sizes, strides), ([], _) | ([1], _) | ([_], [1]))
}

/// The buffer inside one that is not pending.
fn settled(b: &Buf) -> Buf {
    match lazy(b) {
        Some(l) => l.ready.get().expect("an operand outside the chain is ready").clone(),
        None => b.clone(),
    }
}

/// Sizes and both strides of two views of as many elements, over axes that fit the two.
fn common_axes(a: &View, b: &View) -> (Vec<usize>, Vec<usize>, Vec<usize>) {
    let axes = |v: &View| -> Vec<(usize, usize)> {
        v.sizes.iter().copied().zip(v.strides.iter().copied()).collect()
    };
    let (mut a, mut b) = (axes(a), axes(b));
    let mut out = (Vec::new(), Vec::new(), Vec::new());
    // From the innermost axis outwards, cutting the longer one of each pair.
    while let (Some((na, ta)), Some((nb, tb))) = (a.pop(), b.pop()) {
        let n = na.min(nb);
        assert!(na % n == 0 && nb % n == 0, "views of one shape");
        out.0.push(n);
        out.1.push(ta);
        out.2.push(tb);
        if na > n {
            a.push((na / n, ta * n));
        }
        if nb > n {
            b.push((nb / n, tb * n));
        }
    }
    out.0.reverse();
    out.1.reverse();
    out.2.reverse();
    out
}

impl Program {
    /// The step that already does the same, or a new one.
    fn push(&mut self, s: Step) -> usize {
        // 0 and -0 are equal, but not the same constant.
        let bits = |s: &Step| match s {
            Step::Unary(op, _) => [op.code().1.unwrap_or(0.0).to_bits(), 0, 0],
            Step::Curve(c, _) => c.k.map(f32::to_bits),
            _ => [0; 3],
        };
        let same = |t: &Step| *t == s && bits(t) == bits(&s);
        self.steps.iter().position(same).unwrap_or_else(|| {
            self.steps.push(s);
            self.steps.len() - 1
        })
    }

    fn read(&mut self, inputs: &mut Vec<Buf>, b: Buf, view: Option<&View>) -> usize {
        let found = inputs.iter().position(|i| address(i) == address(&b));
        let input = found.unwrap_or_else(|| {
            inputs.push(b);
            inputs.len() - 1
        });
        let grid = view.map(|v| {
            let same = |g: &View| (g.offset, &g.sizes, &g.strides) == (v.offset, &v.sizes, &v.strides);
            self.grids.iter().position(same).unwrap_or_else(|| {
                self.grids.push(v.clone());
                self.grids.len() - 1
            })
        });
        self.push(Step::Read { input, grid })
    }
}

impl Backend for Fuser {
    fn name(&self) -> String {
        self.inner.name()
    }
    fn fuser(&self) -> Option<&Fuser> {
        Some(self)
    }
    fn as_any(&self) -> Option<&dyn Any> {
        self.inner.as_any()
    }
    fn shared_memory(&self) -> Option<u32> {
        self.inner.shared_memory()
    }
    fn upload(&self, words: Vec<u32>) -> Buf {
        self.inner.upload(words)
    }
    fn upload_bytes(&self, bytes: &[u8]) -> Option<Buf> {
        self.inner.upload_bytes(bytes)
    }
    fn upload_mapped(
        &self,
        map: &Arc<crate::io::Mapping>,
        offset: usize,
        bytes: usize,
    ) -> Option<Buf> {
        self.inner.upload_mapped(map, offset, bytes)
    }
    fn upload_with(&self, bytes: usize, fill: Fill) -> Option<Result<Buf>> {
        self.inner.upload_with(bytes, fill)
    }
    fn table(&self, key: [u32; 4], make: &dyn Fn() -> Vec<u32>) -> Buf {
        self.inner.table(key, make)
    }
    fn download(&self, a: &Buf, words: usize) -> Vec<u32> {
        let part = self.in_place(a).filter(|_| words > 0);
        let part = part.and_then(|(from, at)| self.inner.download_part(&from, at, words));
        part.unwrap_or_else(|| self.inner.download(&self.force(a), words))
    }
    fn download_part(&self, a: &Buf, at: usize, words: usize) -> Option<Vec<u32>> {
        self.inner.download_part(&self.force(a), at, words)
    }
    fn download_async(&self, a: &Buf, words: usize) -> Download {
        match caught(|| self.force(a)) {
            Ok(a) => self.inner.download_async(&a, words),
            Err(e) => Box::pin(std::future::ready(Err(e))),
        }
    }
    fn memory(&self) -> Option<crate::DeviceMemory> {
        self.inner.memory()
    }
    /// The buffer belongs to the other device, which knows what it has pending.
    fn receive(&self, from: &crate::Device, a: &Buf, words: usize) -> Option<Buf> {
        self.inner.receive(from, a, words)
    }
    fn reaches(&self, from: &crate::Device) -> bool {
        self.inner.reaches(from)
    }
    fn shares_memory(&self) -> bool {
        self.inner.shares_memory()
    }
    fn group_memory(&self) -> u32 {
        self.inner.group_memory()
    }
    fn usage(&self) -> Option<crate::MemoryUsage> {
        self.inner.usage()
    }
    fn limit_memory(&self, bytes: Option<u64>) -> bool {
        self.inner.limit_memory(bytes)
    }
    fn release_memory(&self) -> Result<()> {
        self.inner.release_memory()
    }
    fn flush(&self) -> Result<()> {
        caught(|| self.settle())?;
        self.inner.flush()
    }
    fn sync(&self) -> Result<()> {
        caught(|| self.settle())?;
        self.inner.sync()
    }
    fn clock(&self) -> Option<&dyn crate::profile::Clock> {
        self.inner.clock()
    }
    fn download_many(&self, parts: &[(&Buf, usize)]) -> Vec<Vec<u32>> {
        let bufs: Vec<Buf> = parts.iter().map(|p| self.force(p.0)).collect();
        let parts: Vec<_> = bufs.iter().zip(parts).map(|(b, p)| (b, p.1)).collect();
        self.inner.download_many(&parts)
    }
    fn computes_64(&self) -> bool {
        self.inner.computes_64()
    }
    /// GPUs have no host memory, so a pending result needs no computing for the answer.
    fn host<'a>(&self, a: &'a Buf) -> Option<&'a [u32]> {
        if lazy(a).is_some() { None } else { self.inner.host(a) }
    }
    fn cast(&self, a: &Buf, from: DType, to: DType, len: usize) -> Buf {
        let words = matches!((from, to), (DType::F32, DType::I32) | (DType::I32, DType::F32));
        if !self.on() || !words || len == 0 {
            let narrow = matches!(from, DType::F16 | DType::BF16 | DType::U8 | DType::Bool);
            let a = if narrow { self.start_of(a) } else { self.force(a) };
            return self.inner.cast(&a, from, to, len);
        }
        self.defer(Op::Cast(to), vec![self.arg(a, &[len], &[1], len)], len)
    }
    fn unary(&self, op: Unary, a: &Buf, len: usize) -> Buf {
        if !self.on() || len == 0 {
            return self.inner.unary(op, &self.force(a), len);
        }
        self.defer(Op::Unary(op), vec![self.arg(a, &[len], &[1], len)], len)
    }
    fn binary(&self, ty: DType, op: Binary, a: &Buf, b: &Buf, shape: &[usize], sa: &[usize], sb: &[usize]) -> Buf {
        let len: usize = shape.iter().product();
        if !self.on() || len == 0 || self.limits.alone.contains(&op) {
            return self.inner.binary(ty, op, &self.force(a), &self.force(b), shape, sa, sb);
        }
        let args = vec![self.arg(a, shape, sa, len), self.arg(b, shape, sb, len)];
        self.defer(Op::Binary(ty, op), args, len)
    }
    fn reduce(&self, ty: DType, op: Reduce, a: &Buf, outer: usize, n: usize, inner: usize) -> Buf {
        let len = outer * n * inner;
        let pending = lazy(a).is_some_and(|l| l.len == len && l.pending().is_some());
        if !self.on() || !pending || len == 0 {
            return self.inner.reduce(ty, op, &self.force(a), outer, n, inner);
        }
        self.aggregate(a, &Aggregate::of(ty, op, [outer, n, inner])).expect("a reduction")
    }
    // A `Bool` is no value of a chain, so these are their own kernels.
    fn compare(&self, ty: DType, how: Relation, [x, y]: [&Buf; 2], shape: &[usize], sx: &[usize], sy: &[usize]) -> Option<Buf> {
        self.inner.compare(ty, how, [&self.force(x), &self.force(y)], shape, sx, sy)
    }
    fn choose(&self, c: &Buf, [a, b]: [&Buf; 2], shape: &[usize], strides: [&[usize]; 3]) -> Option<Buf> {
        self.inner.choose(&self.force(c), [&self.force(a), &self.force(b)], shape, strides)
    }
    fn curve(&self, c: Bent, x: &Buf, g: Option<&Buf>, len: usize) -> Option<Buf> {
        if !self.on() || len == 0 || self.limits.curves_alone.contains(&c.curve) {
            let g = g.map(|g| self.force(g));
            return self.inner.curve(c, &self.force(x), g.as_ref(), len);
        }
        let y = self.defer(Op::Curve(c), vec![self.arg(x, &[len], &[1], len)], len);
        Some(match g {
            Some(g) => {
                let args = vec![Arg { buf: y, view: None }, self.arg(g, &[len], &[1], len)];
                self.defer(Op::Binary(DType::F32, Binary::Mul), args, len)
            }
            None => y,
        })
    }
    fn pair(&self, f: Pair, [a, b]: [&Buf; 2], at: [usize; 2], shape: &[usize], sa: &[usize], sb: &[usize]) -> Option<Buf> {
        let len: usize = shape.iter().product();
        if !self.on() || len == 0 || self.limits.pairs_alone.contains(&f) {
            return self.inner.pair(f, [&self.force(a), &self.force(b)], at, shape, sa, sb);
        }
        let arg = |b: &Buf, offset: usize, strides: &[usize]| {
            if offset == 0 {
                return self.arg(b, shape, strides, len);
            }
            let (sizes, [strides]) = collapse(shape, [strides]);
            Arg { buf: b.clone(), view: Some(View { offset, sizes, strides }) }
        };
        Some(self.defer(Op::Pair(f), vec![arg(a, at[0], sa), arg(b, at[1], sb)], len))
    }
    fn arg_extreme(&self, ty: DType, a: &Buf, outer: usize, n: usize, inner: usize, min: bool) -> Option<Buf> {
        self.inner.arg_extreme(ty, &self.force(a), outer, n, inner, min)
    }
    fn aggregate(&self, a: &Buf, s: &Aggregate) -> Option<Buf> {
        let len = s.lines() * s.n;
        let pending = lazy(a).is_some_and(|l| l.len == len && l.pending().is_some());
        let one = matches!(s.from, DType::F32 | DType::I32) && s.to == s.from && !s.both;
        if !self.on() || !pending || !one || !s.is_defined() {
            return self.inner.aggregate(&self.force(a), s);
        }
        // Not now: by the time somebody needs the result, nobody else may hold the operand.
        let arg = Arg { buf: a.clone(), view: None };
        Some(self.defer(Op::Reduce(*s), vec![arg], s.lines()))
    }
    fn gather(&self, a: &Buf, view: &View) -> Buf {
        let (sizes, [strides]) = collapse(&view.sizes, [&view.strides]);
        // A run of the buffer waits whatever is being fused: reading it or joining it to others needs no copy.
        let run = in_a_row(&sizes, &strides) && self.mode.load(Ordering::Relaxed) != Fusion::Off as u8;
        if view.is_empty() || !run && !self.on() {
            return self.inner.gather(&self.force(a), view);
        }
        let arg = Arg { buf: a.clone(), view: Some(View { offset: view.offset, sizes, strides }) };
        self.defer(Op::Copy, vec![arg], view.len())
    }
    fn scatter(&self, a: &Buf, view: &View, len: usize) -> Buf {
        self.inner.scatter(&self.force(a), view, len)
    }
    fn matmul(&self, a: &Buf, b: &Buf, d: MatMul) -> Buf {
        self.inner.matmul(&self.force(a), &self.force(b), d)
    }
    fn select(&self, a: &Buf, idx: &[u32], width: usize) -> Buf {
        self.inner.select(&self.force(a), idx, width)
    }
    fn select_indexed(&self, a: &Buf, idx: &Buf, count: usize, width: usize) -> Option<Buf> {
        self.inner.select_indexed(&self.force(a), &self.force(idx), count, width)
    }
    fn select_reduce(&self, op: Reduce, a: &Buf, idx: &[u32], rows: usize, width: usize) -> Buf {
        self.inner.select_reduce(op, &self.force(a), idx, rows, width)
    }
    fn group(&self, idx: &Buf, count: usize, rows: usize) -> Option<Buf> {
        self.inner.group(&self.force(idx), count, rows)
    }
    fn reduce_groups(&self, op: Reduce, a: &Buf, groups: &Buf, rows: usize, width: usize) -> Buf {
        self.inner.reduce_groups(op, &self.force(a), &self.force(groups), rows, width)
    }
    fn last_writer(&self, idx: &Buf, count: usize, rows: usize) -> Option<Buf> {
        self.inner.last_writer(&self.force(idx), count, rows)
    }
    fn argsort(&self, keys: &Buf, lines: usize, n: usize) -> Option<Buf> {
        self.inner.argsort(&self.force(keys), lines, n)
    }
    fn sort(&self, a: &Buf, s: &Sort) -> Option<[Buf; 2]> {
        self.inner.sort(&self.force(a), s)
    }
    fn number_runs(&self, ty: DType, sorted: &Buf, n: usize) -> Option<Buf> {
        self.inner.number_runs(ty, &self.force(sorted), n)
    }
    fn undo_sort(&self, order: &Buf, run: &Buf, n: usize, runs: usize) -> Option<[Buf; 2]> {
        self.inner.undo_sort(&self.force(order), &self.force(run), n, runs)
    }
    fn scan(&self, a: &Buf, s: &Scan) -> Option<Buf> {
        self.inner.scan(&self.force(a), s)
    }
    fn running_extreme(&self, ty: DType, a: &Buf, shape: [usize; 3], min: bool) -> Option<[Buf; 2]> {
        self.inner.running_extreme(ty, &self.force(a), shape, min)
    }
    fn fold(&self, a: &Buf, f: Fold) -> Buf {
        self.inner.fold(&self.force(a), f)
    }
    fn matmul_packed(&self, a: &Buf, w: &Buf, ty: DType, mkn: [usize; 3]) -> Option<Buf> {
        self.inner.matmul_packed(&self.force(a), &self.force(w), ty, mkn)
    }
    fn matmul_packed_each(&self, a: &Buf, ws: &[&Buf], ty: DType, mk: [usize; 2], rows: &[usize]) -> Option<Vec<Buf>> {
        let ws: Vec<Buf> = ws.iter().map(|w| self.force(w)).collect();
        self.inner.matmul_packed_each(&self.force(a), &ws.iter().collect::<Vec<_>>(), ty, mk, rows)
    }
    fn matmul_packed_swiglu(&self, a: &Buf, gate: &Buf, up: &Buf, ty: DType, mkn: [usize; 3]) -> Option<Buf> {
        self.inner.matmul_packed_swiglu(&self.force(a), &self.force(gate), &self.force(up), ty, mkn)
    }
    fn softmax(&self, a: &Buf, outer: usize, n: usize, inner: usize, log: bool) -> Option<Buf> {
        self.inner.softmax(&self.force(a), outer, n, inner, log)
    }
    fn conv2d(&self, x: &Buf, weight: &Buf, c: Conv) -> Option<Buf> {
        self.inner.conv2d(&self.force(x), &self.force(weight), c)
    }
    fn conv2d_input_grad(&self, g: &Buf, weight: &Buf, c: Conv) -> Option<Buf> {
        self.inner.conv2d_input_grad(&self.force(g), &self.force(weight), c)
    }
    fn conv2d_weight_grad(&self, g: &Buf, x: &Buf, c: Conv) -> Option<Buf> {
        self.inner.conv2d_weight_grad(&self.force(g), &self.force(x), c)
    }
    fn max_positions(&self, a: &Buf, windows: &[u32; 12], len: usize) -> Option<[Buf; 2]> {
        self.inner.max_positions(&self.force(a), windows, len)
    }
    fn max_pool2d(&self, x: &Buf, w: Windows) -> Option<Buf> {
        self.inner.max_pool2d(&self.force(x), w)
    }
    fn max_pool2d_grad(&self, x: &Buf, y: &Buf, g: &Buf, w: Windows) -> Option<Buf> {
        self.inner.max_pool2d_grad(&self.force(x), &self.force(y), &self.force(g), w)
    }
    fn concat(&self, a: &Buf, b: &Buf, outer: usize, na: usize, nb: usize) -> Option<Buf> {
        let [x, y] = [a, b].map(|b| self.in_place(b));
        if (x.is_some() || y.is_some()) && outer * (na + nb) > 0 {
            let [(x, at), (y, by)] = [(x, a), (y, b)].map(|(part, b)| part.unwrap_or_else(|| (self.force(b), 0)));
            if let [Ok(n), Ok(m), Ok(at), Ok(by)] = [na, nb, at, by].map(u32::try_from) {
                let join = crate::backend::movement::join();
                if let Some(y) = self.inner.custom(join, &[&x, &y], &[n, m, at, by], outer * (na + nb)) {
                    return Some(y);
                }
            }
        }
        self.inner.concat(&self.force(a), &self.force(b), outer, na, nb)
    }
    fn dispatch(
        &self,
        s: &Shader,
        inputs: &[&Buf],
        params: &[u32],
        out_words: usize,
        groups: [u32; 3],
    ) -> Option<Buf> {
        let bufs: Vec<Buf> = inputs.iter().map(|b| self.force(b)).collect();
        self.inner.dispatch(s, &bufs.iter().collect::<Vec<_>>(), params, out_words, groups)
    }
    fn norm_rows(&self, a: &Buf, s: &RowNorm) -> Option<Buf> {
        let [scale, shift] = [s.scale, s.shift].map(|b| b.map(|b| self.force(b)));
        self.inner.norm_rows(&self.force(a), &RowNorm { scale: scale.as_ref(), shift: shift.as_ref(), ..*s })
    }
    fn normalize(&self, a: &Buf, rows: usize, n: usize, eps: f32) -> Option<Buf> {
        self.inner.normalize(&self.force(a), rows, n, eps)
    }
    fn normalize_scaled(&self, a: &Buf, rows: usize, n: usize, eps: f32, s: Scaling) -> Option<Buf> {
        let (scale, shift) = (self.force(s.scale), s.shift.map(|b| self.force(b)));
        let s = Scaling { scale: &scale, shift: shift.as_ref(), ..s };
        self.inner.normalize_scaled(&self.force(a), rows, n, eps, s)
    }
    fn half_products(&self, ty: DType) -> bool {
        self.inner.half_products(ty)
    }
    fn set_tf32(&self, on: bool) -> bool {
        self.inner.set_tf32(on)
    }
    fn tf32(&self) -> bool {
        self.inner.tf32()
    }
    fn matmul_half(&self, a: &Buf, b: &Buf, types: [DType; 2], d: MatMul) -> Option<Buf> {
        self.inner.matmul_half(&self.force(a), &self.force(b), types, d)
    }
    fn conv(&self, a: &Buf, b: &Buf, types: [DType; 2], c: &Convolution, pass: Pass) -> Option<Buf> {
        self.inner.conv(&self.force(a), &self.force(b), types, c, pass)
    }
    fn convolve(&self, a: &Buf, b: &Buf, f: Fold, out_groups: [usize; 2], pass: Pass) -> Option<Buf> {
        self.inner.convolve(&self.force(a), &self.force(b), f, out_groups, pass)
    }
    fn convolution(&self, a: &Buf, b: &Buf, c: &Convolution, pass: Pass) -> Option<Buf> {
        self.inner.convolution(&self.force(a), &self.force(b), c, pass)
    }
    fn resample(&self, a: &Buf, planes: usize, axes: [&Taps; 2], factor: f32) -> Option<Buf> {
        self.inner.resample(&self.force(a), planes, axes, factor)
    }
    fn lstm(&self, gates: &Buf, w: &Buf, state: [&Buf; 2], s: Sequence) -> Option<Buf> {
        let [h, c] = state.map(|b| self.force(b));
        self.inner.lstm(&self.force(gates), &self.force(w), [&h, &c], s)
    }
    fn recurrent(&self, z: &Buf, w: &Buf, bias: &Buf, state: [&Buf; 2], r: Recurrence) -> Option<Buf> {
        let [h, c] = state.map(|b| self.force(b));
        self.inner.recurrent(&self.force(z), &self.force(w), &self.force(bias), [&h, &c], r)
    }
    fn recurrent_grad(&self, kept: &Buf, w: &Buf, grad: &Buf, r: Recurrence) -> Option<Buf> {
        self.inner.recurrent_grad(&self.force(kept), &self.force(w), &self.force(grad), r)
    }
    fn recurrent_kept(&self, z: &Buf, w: &Buf, bias: &Buf, state: [&Buf; 2], r: Recurrence) -> Option<[Buf; 2]> {
        let [h, c] = state.map(|b| self.force(b));
        self.inner.recurrent_kept(&self.force(z), &self.force(w), &self.force(bias), [&h, &c], r)
    }
    fn recurrent_kept_grad(&self, kept: &Buf, w: &Buf, grad: &Buf, r: Recurrence) -> Option<[Buf; 3]> {
        self.inner.recurrent_kept_grad(&self.force(kept), &self.force(w), &self.force(grad), r)
    }
    fn depthwise(&self, a: &Buf, b: &Buf, f: Fold, pass: Pass) -> Option<Buf> {
        self.inner.depthwise(&self.force(a), &self.force(b), f, pass)
    }
    fn lstm_cell(&self, gates: &Buf, c: &Buf, peephole: Option<&Buf>, batch: usize, hidden: usize) -> Option<Buf> {
        let peephole = peephole.map(|p| self.force(p));
        self.inner.lstm_cell(&self.force(gates), &self.force(c), peephole.as_ref(), batch, hidden)
    }
    fn write(&self, dst: &mut Buf, src: &Buf, view: &View) -> bool {
        let src = self.force(src);
        self.own(dst) && self.inner.write(dst, &src, view)
    }
    fn optimize(&self, s: &optimize::Step, w: &mut Buf, states: &mut [&mut Buf], g: &Buf, len: usize) -> bool {
        let g = self.force(g);
        for b in states.iter_mut().map(|b| &mut **b).chain([&mut *w]) {
            if !self.own(b) {
                // The wrapper keeps the buffer, so the backend sees that it is shared.
                *b = self.force(b);
            }
        }
        self.inner.optimize(s, w, states, &g, len)
    }
    fn write_rows(&self, dst: &mut Buf, src: &Buf, at: &Buf, sizes: [usize; 4]) -> bool {
        let (src, at) = (self.force(src), self.force(at));
        self.own(dst) && self.inner.write_rows(dst, &src, &at, sizes)
    }
    fn attention_rows(&self, q: &Buf, k: &Buf, v: &Buf, at: &Buf, a: &RowAttention) -> Option<Buf> {
        self.inner.attention_rows(&self.force(q), &self.force(k), &self.force(v), &self.force(at), a)
    }
    fn attends_blocks(&self, dtype: DType) -> bool {
        self.inner.attends_blocks(dtype)
    }
    fn attends_prompts(&self, n: usize, d: usize, cache: DType) -> bool {
        self.inner.attends_prompts(n, d, cache)
    }
    fn attention_step(&self, s: &AttentionStep, [keys, values]: [&mut Buf; 2]) -> Option<Buf> {
        if !self.own(keys) || !self.own(values) {
            return None;
        }
        let qkv = s.qkv.map(|b| self.force(b));
        let places = if let Places::Each(at) = s.at { Some(self.force(at)) } else { None };
        let biases = s.biases.map(|b| b.map(|b| self.force(b)));
        let norms = s.norms.map(|(w, eps)| (w.map(|b| self.force(b)), eps));
        let tables = s.rope.map(|r| r.tables.map(|b| self.force(b)));
        let ready = AttentionStep {
            rows: s.rows,
            qkv: qkv.each_ref(),
            at: places.as_ref().map_or(s.at, Places::Each),
            biases: biases.as_ref().map(|b| b.each_ref()),
            norms: norms.as_ref().map(|(w, eps)| (w.each_ref(), *eps)),
            rope: s.rope.zip(tables.as_ref()).map(|(r, t)| RowRope { tables: t.each_ref(), ..r }),
        };
        self.inner.attention_step(&ready, [keys, values])
    }
    fn add_rms_norm(&self, ab: [&Buf; 2], scale: Option<&Buf>, rows: usize, n: usize, eps: f32) -> Option<[Buf; 2]> {
        let (ab, scale) = (ab.map(|b| self.force(b)), scale.map(|s| self.force(s)));
        self.inner.add_rms_norm(ab.each_ref(), scale.as_ref(), rows, n, eps)
    }
    fn attention(&self, q: &Buf, k: &Buf, v: &Buf, a: &Attention) -> Option<Buf> {
        self.inner.attention(&self.force(q), &self.force(k), &self.force(v), a)
    }
    fn rms_norm(&self, x: &Buf, scale: Option<&Buf>, rows: usize, n: usize, eps: f32) -> Option<Buf> {
        let scale = scale.map(|s| self.force(s));
        if let Some(y) = self.sum_and_norm(x, scale.as_ref(), rows, n, eps) {
            return Some(y);
        }
        self.inner.rms_norm(&self.force(x), scale.as_ref(), rows, n, eps)
    }
    fn rope(&self, x: &Buf, cos: &Buf, sin: &Buf, r: &Rotary) -> Option<Buf> {
        self.inner.rope(&self.force(x), &self.force(cos), &self.force(sin), r)
    }
    fn halves(&self, f: Small, ty: DType, x: &Buf, y: Option<&Buf>, len: usize) -> Option<Buf> {
        let y = y.map(|y| self.force(y));
        // Also if somebody else needs what was turned: this takes no longer than turning it alone.
        if y.is_none()
            && let Some(e) = lazy(x).and_then(Lazy::pending)
            && let Op::Turn(turn) = e.op
            && let Some(out) = {
                let _place = charge([e.place, place()]);
                self.inner.halves_turned(f, ty, &e.args[0].buf, &turn, len)
            }
        {
            let mut counts = lock(&self.running);
            counts.kernels += 1;
            counts.fused += 2;
            self.kernels.paid();
            return Some(out);
        }
        self.inner.halves(f, ty, &self.force(x), y.as_ref(), len)
    }
    /// Only this layer puts turns off.
    fn halves_turned(&self, _f: Small, _ty: DType, _x: &Buf, _turn: &[u32; 12], _len: usize) -> Option<Buf> {
        None
    }
    fn swiglu(&self, gate: &Buf, up: &Buf, len: usize) -> Option<Buf> {
        self.inner.swiglu(&self.force(gate), &self.force(up), len)
    }
    fn gated_delta(&self, qkv: [&Buf; 3], gates: [&Buf; 2], state: &Buf, d: Delta) -> Option<Buf> {
        let (qkv, gates) = (qkv.map(|b| self.force(b)), gates.map(|b| self.force(b)));
        self.inner.gated_delta(qkv.each_ref(), gates.each_ref(), &self.force(state), d)
    }
    fn selective_scan(&self, udbc: [&Buf; 4], a: &Buf, state: &Buf, s: Selective) -> Option<Buf> {
        let udbc = udbc.map(|b| self.force(b));
        self.inner.selective_scan(udbc.each_ref(), &self.force(a), &self.force(state), s)
    }
    fn custom(&self, k: &Kernel, inputs: &[&Buf], params: &[u32], out_words: usize) -> Option<Buf> {
        if std::ptr::eq(k, crate::backend::flags::to_floats()) {
            return self.inner.custom(k, &[&self.start_of(inputs[0])], params, out_words);
        }
        let bufs: Vec<Buf> = inputs.iter().map(|b| self.force(b)).collect();
        if k.name == "move_turn" && params[0] == 16 && self.on() {
            let args = vec![Arg { buf: bufs[0].clone(), view: None }];
            return Some(self.defer(Op::Turn(params.try_into().expect("its parameters")), args, out_words));
        }
        self.inner.custom(k, &bufs.iter().collect::<Vec<_>>(), params, out_words)
    }
    fn graph_engine(&self) -> Option<&dyn crate::graph::Engine> {
        self.inner.graph_engine()
    }
}

#[cfg(test)]
mod tests {
    /// A method left out would give the default `None`, so the device would lose that fast path
    /// without any wrong result to show it.
    #[test]
    fn every_method_reaches_the_backend() {
        // What only the layer itself calls, and what no GPU has: fusion joins the operations of the
        // last one, and forwarding it would run what is pending.
        const OWN: [&str; 5] = ["fusion_limits", "compile", "fused", "tape", "binary_into"];
        let methods = |source: &'static str, start: &str| -> Vec<&'static str> {
            let body = source.split_once(start).expect("the block").1;
            let body = body.split_once("\n}").expect("its end").0;
            let names = body.lines().filter_map(|l| l.strip_prefix("    fn "));
            names.map(|l| l.split(['(', '<']).next().unwrap()).collect()
        };
        let all = methods(include_str!("mod.rs"), "\npub trait Backend");
        let here = methods(include_str!("fusion.rs"), "\nimpl Backend for Fuser");
        assert!(all.len() > 40, "{all:?}");
        let lost: Vec<_> = all.into_iter().filter(|m| !here.contains(m) && !OWN.contains(m)).collect();
        assert!(lost.is_empty(), "`Fuser` does not forward {lost:?}");
    }

    /// The driver of CUDA may compile a chain with another NVRTC than the one that made the PTX of
    /// the kernels, with other formulas: those functions go in `alone` of `cuda_hip.rs`.
    #[test]
    fn curves_and_pairs_keep_their_bits_in_a_chain() {
        use crate::backend::{Bent, Curve, Pair, Unary};
        use crate::{Device, Fusion, Status};
        let ids: Vec<String> = match std::env::var("FORJA_TEST_DEVICES") {
            Ok(only) => only.split(',').map(String::from).collect(),
            Err(_) => (Device::list().into_iter())
                .filter(|d| d.status != Status::DetectedOnly)
                .map(|d| d.id)
                .collect(),
        };
        // Every sign and exponent, and what is near 0.
        let mut x: Vec<u32> = (0..60_000u32).map(|i| i.wrapping_mul(71_581)).collect();
        x.extend((-20_000..20_000).map(|i| (i as f32 * 0.0007).to_bits()));
        let n = x.len();
        let y: Vec<u32> = (0..n).map(|i| x[(i * 7919 + 13) % n]).collect();
        for id in ids {
            let d = Device::open(&id).unwrap();
            if d.fusion_counts().is_none() {
                continue;
            }
            let b = &d.0;
            let (x, y) = (b.upload(x.clone()), b.upload(y.clone()));
            let run = |mode: Fusion, f: &dyn Fn() -> super::Buf| -> Vec<u32> {
                let old = d.set_fusion(mode);
                // Another operation, so that there is a chain.
                let out = b.download(&b.unary(Unary::Neg, &f(), n), n);
                d.set_fusion(old);
                let nan = |w: u32| f32::from_bits(w).is_nan();
                out.into_iter().map(|w| if nan(w) { 0x7fc0_0000 } else { w }).collect()
            };
            let mut differ = Vec::new();
            let mut check = |name: String, f: &dyn Fn() -> super::Buf| {
                let (alone, fused) = (run(Fusion::Off, f), run(Fusion::Wait, f));
                let count = alone.iter().zip(&fused).filter(|(a, b)| a != b).count();
                if count > 0 {
                    differ.push(format!("{name} ({count})"));
                }
            };
            for &curve in Curve::ALL {
                let c = Bent { curve, k: [0.7, 1.1, 0.9] };
                let g = curve.is_slope().then_some(&y);
                check(format!("{curve:?}"), &|| b.curve(c, &x, g, n).unwrap());
            }
            for &f in Pair::ALL {
                check(format!("{f:?}"), &|| b.pair(f, [&x, &y], [0, 0], &[n], &[1], &[1]).unwrap());
            }
            assert!(differ.is_empty(), "on {id}: {}", differ.join(", "));
        }
    }
}
