//! A device made of several, over which tensors are split: what [`Device::sharded`] opens.
//!
//! A backend sees buffers without shapes, so a split is described on the buffer: it is a list of
//! rows of so many words, and each member holds a range of every row ([`Cut`]). Any split along an
//! axis is one, and a reshape changes nothing. Each operation finds the axis of its own geometry
//! where the cut falls. If it can work on each part alone, every member runs it on what it holds;
//! if not, the members first exchange what they lack, and each computes the whole result.
//!
//! The third way for a buffer to be is as a sum that nobody has added up yet: each member holds a
//! term. It is what a product gives when its inner axis is split.

use super::*;
use crate::collective::{self, Combine};
use crate::failure::{fail, lock};
use crate::{Device, Error, Tensor, no_grad};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, OnceLock};

/// Rows of `row` words, of which each member holds the range `ranges[member]`. Several members may
/// hold the same one.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Cut {
    pub row: usize,
    pub ranges: Vec<(usize, usize)>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Layout {
    /// Every member holds all of it.
    Whole,
    Split(Cut),
    /// The values, in `F32`, are the sums of what the members hold.
    Sum,
}

impl Cut {
    /// Words that a member holds of `words`.
    pub fn part(&self, member: usize, words: usize) -> usize {
        let (start, end) = self.ranges[member];
        words / self.row * (end - start)
    }

    fn scaled(&self, by: usize) -> Cut {
        let ranges = self.ranges.iter().map(|r| (r.0 * by, r.1 * by));
        Cut {
            row: self.row * by,
            ranges: ranges.collect(),
        }
    }

    /// The different ranges, in order.
    fn pieces(&self) -> Vec<(usize, usize)> {
        let mut all = self.ranges.clone();
        all.dedup();
        all
    }

    /// Whether each element is in one member only.
    fn is_partition(&self) -> bool {
        self.pieces().len() == self.ranges.len()
    }

    /// The axis of a strided window that this cuts, and the cut of its positions.
    pub fn axis(&self, sizes: &[usize], strides: &[usize]) -> Option<(usize, Cut)> {
        let cuts = |(&n, &s): (&usize, &usize)| {
            let whole = |v: usize| v.is_multiple_of(s);
            n > 1
                && s > 0
                && s < self.row
                && whole(self.row)
                && (n * s).is_multiple_of(self.row)
                && self.ranges.iter().all(|r| whole(r.0) && whole(r.1))
        };
        let d = sizes.iter().zip(strides).position(cuts)?;
        let (by, div) = (strides[d], |r: &(usize, usize)| {
            (r.0 / strides[d], r.1 / strides[d])
        });
        Some((
            d,
            Cut {
                row: self.row / by,
                ranges: self.ranges.iter().map(div).collect(),
            },
        ))
    }

    /// The same for a view that may leave out parts of the buffer: only if every member can read or
    /// write its share of the window in what it holds.
    fn axis_of(&self, v: &View) -> Option<(usize, Cut)> {
        let (d, cut) = self.axis(&v.sizes, &v.strides)?;
        // Inside a step of the axis: the start, and how far the axes within go.
        let mut within = v.offset % self.row;
        for (e, (&n, &s)) in v.sizes.iter().zip(&v.strides).enumerate() {
            if e != d && n > 1 && !s.is_multiple_of(self.row) {
                within += (n - 1) * s;
            }
        }
        (within < v.strides[d]).then_some((d, cut))
    }

    /// A stride or an offset in the part of a member. Those within a row are the same there.
    fn step(&self, member: usize, s: usize) -> usize {
        self.part(member, s - s % self.row) + s % self.row
    }

    /// The share of a member in a view, given the axis that this cuts.
    fn view(&self, member: usize, v: &View, (d, axis): &(usize, Cut)) -> View {
        let mut sizes = v.sizes.clone();
        sizes[*d] = axis.part(member, sizes[*d]);
        View {
            offset: self.step(member, v.offset),
            sizes,
            strides: v.strides.iter().map(|&s| self.step(member, s)).collect(),
        }
    }
}

/// Strides of a dense buffer.
fn dense(sizes: &[usize]) -> Vec<usize> {
    let mut st = vec![1; sizes.len()];
    for d in (0..sizes.len().saturating_sub(1)).rev() {
        st[d] = st[d + 1] * sizes[d + 1];
    }
    st
}

/// The layout of a dense buffer of `sizes` whose axis `d` is cut.
fn split(sizes: &[usize], d: usize, axis: &Cut) -> Layout {
    Layout::Split(axis.scaled(sizes[d + 1..].iter().product()))
}

/// A buffer of the device.
struct Parts {
    /// One per member.
    bufs: Vec<Buf>,
    layout: Layout,
    /// Of the whole.
    words: usize,
    /// The total of a [`Layout::Sum`], once somebody needs it.
    total: OnceLock<Vec<Buf>>,
}

fn parts(b: &Buf) -> &Parts {
    b.downcast_ref()
        .expect("buffer does not belong to this kind of device")
}

fn put(bufs: Vec<Buf>, layout: Layout, words: usize) -> Buf {
    Arc::new(Parts {
        bufs,
        layout,
        words,
        total: OnceLock::new(),
    })
}

/// An exchange between members: the operation that needed it, the layout that it had, how often, and
/// the bytes of the whole tensors.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Exchanged {
    pub operation: &'static str,
    /// Whether it was split, and not a sum to add up.
    pub split: bool,
    pub count: usize,
    pub bytes: usize,
}

pub(crate) struct Shard {
    pub members: Vec<Device>,
    /// Split tensors may not be gathered.
    pub strict: AtomicBool,
    pub exchanged: Mutex<Vec<Exchanged>>,
}

impl Shard {
    pub fn new(members: &[Device]) -> Shard {
        Shard {
            members: members.to_vec(),
            strict: AtomicBool::new(false),
            exchanged: Mutex::default(),
        }
    }

    pub fn of(device: &Device) -> Option<&Shard> {
        device.0.as_any()?.downcast_ref()
    }

    pub fn layout(b: &Buf) -> &Layout {
        &parts(b).layout
    }

    pub fn bufs(b: &Buf) -> &[Buf] {
        &parts(b).bufs
    }

    pub fn wrap(bufs: Vec<Buf>, layout: Layout, words: usize) -> Buf {
        put(bufs, layout, words)
    }

    /// A buffer of another device, whole on every member.
    pub fn replicate(&self, from: &Device, buf: &Buf, words: usize) -> Buf {
        let t = no_grad(|| Tensor::of_buffer(from, buf.clone(), &[words], DType::I32));
        put(
            buffers(&collective::broadcast(&t, &self.members)),
            Layout::Whole,
            words,
        )
    }

    /// All of a buffer on one member: `near`, if it is one.
    pub fn whole_near(&self, near: &Device, b: &Buf) -> (Device, Buf) {
        let i = self.members.iter().position(|m| m == near).unwrap_or(0);
        let p = parts(b);
        let buf = match &p.layout {
            Layout::Split(cut) => self.gathered(p, cut, &self.members[i..=i]).swap_remove(0),
            _ => self.whole("to_device", b).swap_remove(i),
        };
        (self.members[i].clone(), buf)
    }

    fn note(&self, operation: &'static str, split: bool, words: usize) {
        let mut all = lock(&self.exchanged);
        let bytes = 4 * words;
        match all
            .iter_mut()
            .find(|e| (e.operation, e.split) == (operation, split))
        {
            Some(e) => (e.count, e.bytes) = (e.count + 1, e.bytes + bytes),
            None => all.push(Exchanged {
                operation,
                split,
                count: 1,
                bytes,
            }),
        }
    }

    /// The pieces of a split buffer put together on each of `devices`.
    fn gathered(&self, p: &Parts, cut: &Cut, devices: &[Device]) -> Vec<Buf> {
        let rows = p.words / cut.row;
        let mut holders = Vec::new();
        for (i, r) in cut.ranges.iter().enumerate() {
            if !cut.ranges[..i].contains(r) {
                let shape = [rows, r.1 - r.0];
                holders.push(Tensor::of_buffer(
                    &self.members[i],
                    p.bufs[i].clone(),
                    &shape,
                    DType::I32,
                ));
            }
        }
        let even = holders.iter().all(|t| t.shape() == holders[0].shape());
        no_grad(
            || match even && holders.len() == devices.len() && *devices == self.members[..] {
                true => buffers(&collective::all_gather(&holders, 1)),
                false => buffers(&collective::join(&holders, devices, 1)),
            },
        )
    }

    /// The whole buffer on every member.
    fn whole(&self, operation: &'static str, b: &Buf) -> Vec<Buf> {
        let p = parts(b);
        match &p.layout {
            Layout::Whole => p.bufs.clone(),
            Layout::Sum => {
                let add = || {
                    self.note(operation, false, p.words);
                    let terms = self.tensors(&p.bufs, &[p.words]);
                    no_grad(|| buffers(&collective::all_reduce(&terms, Combine::Sum)))
                };
                p.total.get_or_init(add).clone()
            }
            Layout::Split(cut) => {
                self.note(operation, true, p.words);
                if self.strict.load(Ordering::Relaxed) {
                    fail(Error::Device(format!(
                        "{operation} needs a split tensor whole, and Device::refuse_gathers forbids it"
                    )));
                }
                self.gathered(p, cut, &self.members)
            }
        }
    }

    /// `F32` tensors around one buffer of each member.
    fn tensors(&self, bufs: &[Buf], shape: &[usize]) -> Vec<Tensor> {
        let wrap = |(d, b): (&Device, &Buf)| Tensor::of_buffer(d, b.clone(), shape, DType::F32);
        self.members.iter().zip(bufs).map(wrap).collect()
    }

    /// What each member needs for the buffer to be in `layout`.
    fn arranged(&self, operation: &'static str, b: &Buf, layout: &Layout) -> Vec<Buf> {
        let p = parts(b);
        if p.layout == *layout {
            return p.bufs.clone();
        }
        let Layout::Split(cut) = layout else {
            assert!(*layout == Layout::Whole, "only an operation gives a sum");
            return self.whole(operation, b);
        };
        let rows = p.words / cut.row;
        let slice = |i: usize| {
            let (start, end) = cut.ranges[i];
            View {
                offset: start,
                sizes: vec![rows, end - start],
                strides: vec![cut.row, 1],
            }
        };
        if p.layout == Layout::Sum && p.total.get().is_none() {
            // Each adds up only what it needs.
            self.note(operation, false, p.words);
            let terms = self.tensors(&p.bufs, &[rows, cut.row]);
            let piece = |(i, to): (usize, &Device)| {
                let (start, end) = cut.ranges[i];
                let cut = terms.iter().map(|t| t.narrow(1, start, end - start));
                collective::sum_on(cut, to).buffer().clone()
            };
            return no_grad(|| self.members.iter().enumerate().map(piece).collect());
        }
        let whole = self.whole(operation, b);
        let each = whole.iter().zip(&self.members).enumerate();
        each.map(|(i, (b, m))| m.0.gather(b, &slice(i))).collect()
    }

    /// The buffer in another layout.
    pub fn rearranged(&self, operation: &'static str, b: &Buf, layout: &Layout) -> Buf {
        put(
            self.arranged(operation, b, layout),
            layout.clone(),
            parts(b).words,
        )
    }

    /// `f` on every member, with its part of each input. `None` if some member has no such
    /// operation.
    fn each(
        &self,
        inputs: &[Vec<Buf>],
        f: impl Fn(usize, &dyn Backend, &[&Buf]) -> Option<Buf>,
    ) -> Option<Vec<Buf>> {
        let run = |(i, m): (usize, &Device)| {
            let own: Vec<&Buf> = inputs.iter().map(|b| &b[i]).collect();
            f(i, &*m.0, &own)
        };
        self.members.iter().enumerate().map(run).collect()
    }

    /// An operation without a rule: with its inputs whole, all of it on every member.
    fn everywhere(
        &self,
        operation: &'static str,
        inputs: &[&Buf],
        words: usize,
        f: impl Fn(&dyn Backend, &[&Buf]) -> Option<Buf>,
    ) -> Option<Buf> {
        let inputs: Vec<_> = inputs.iter().map(|b| self.whole(operation, b)).collect();
        Some(put(
            self.each(&inputs, |_, m, b| f(m, b))?,
            Layout::Whole,
            words,
        ))
    }

    /// An operation on buffers of `shape` that treats each index of the axes in `free` apart, and
    /// gives one of the same shape. `f` gets the member and its sizes.
    fn along(
        &self,
        operation: &'static str,
        inputs: &[&Buf],
        shape: &[usize],
        free: &[usize],
        f: impl Fn(usize, &dyn Backend, &[&Buf], &[usize]) -> Option<Buf>,
    ) -> Option<Buf> {
        let words = shape.iter().product();
        let cut = |b: &&Buf| match &parts(b).layout {
            Layout::Split(cut) => cut
                .axis(shape, &dense(shape))
                .filter(|(d, _)| free.contains(d)),
            _ => None,
        };
        let Some((d, axis)) = inputs.iter().find_map(cut) else {
            let whole: Vec<_> = inputs.iter().map(|b| self.whole(operation, b)).collect();
            return Some(put(
                self.each(&whole, |i, m, b| f(i, m, b, shape))?,
                Layout::Whole,
                words,
            ));
        };
        let layout = split(shape, d, &axis);
        let own: Vec<_> = inputs
            .iter()
            .map(|b| self.arranged(operation, b, &layout))
            .collect();
        let out = self.each(&own, |i, m, b| {
            let mut local = shape.to_vec();
            local[d] = axis.part(i, shape[d]);
            f(i, m, b, &local)
        })?;
        Some(put(out, layout, words))
    }
}

impl Shard {
    /// [`Shard::along`] for one input and two results, whose axis `changed.0` has size `changed.1`.
    fn pair_along(
        &self,
        operation: &'static str,
        a: &Buf,
        shape: &[usize],
        free: &[usize],
        changed: (usize, usize),
        f: impl Fn(&dyn Backend, &Buf, &[usize]) -> Option<[Buf; 2]>,
    ) -> Option<[Buf; 2]> {
        let mut to = shape.to_vec();
        to[changed.0] = changed.1;
        let words = to.iter().product();
        let cut = match &parts(a).layout {
            Layout::Split(cut) => cut.axis(shape, &dense(shape)).filter(|(d, _)| free.contains(d)),
            _ => None,
        };
        let (own, layout) = match &cut {
            Some((d, axis)) => (self.arranged(operation, a, &split(shape, *d, axis)), split(&to, *d, axis)),
            None => (self.whole(operation, a), Layout::Whole),
        };
        let (mut one, mut two) = (Vec::new(), Vec::new());
        for (i, (m, a)) in self.members.iter().zip(&own).enumerate() {
            let mut local = shape.to_vec();
            if let Some((d, axis)) = &cut {
                local[*d] = axis.part(i, shape[*d]);
            }
            let [x, y] = f(&*m.0, a, &local)?;
            one.push(x);
            two.push(y);
        }
        Some([one, two].map(|bufs| put(bufs, layout.clone(), words)))
    }
}

fn buffers(tensors: &[Tensor]) -> Vec<Buf> {
    tensors.iter().map(|t| t.buffer().clone()).collect()
}

/// Which axis of a product is split: a stack of `[batch, own, k]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Role {
    Batch,
    /// The rows of the first operand, or the columns of the second.
    Own,
    Inner,
}

impl Shard {
    /// A function of each element by itself. The parts of a sum are added first, unless `linear`.
    fn by_element(
        &self,
        name: &'static str,
        a: &Buf,
        len: usize,
        linear: bool,
        f: impl Fn(&dyn Backend, &Buf, usize) -> Option<Buf> + Sync,
    ) -> Option<Buf> {
        let p = parts(a);
        let (bufs, layout) = match &p.layout {
            Layout::Sum if !linear => (self.whole(name, a), Layout::Whole),
            layout => (p.bufs.clone(), layout.clone()),
        };
        let own = |i: usize| match &layout {
            Layout::Split(c) => c.part(i, len),
            _ => len,
        };
        let out = self.each(&[bufs], |i, m, b| f(m, b[0], own(i)))?;
        Some(put(out, layout, len))
    }

    /// `f` of two operands read through strides, which may repeat them.
    fn zipped(
        &self,
        name: &'static str,
        [a, b]: [&Buf; 2],
        shape: &[usize],
        [sa, sb]: [&[usize]; 2],
        f: impl Fn(&dyn Backend, &[&Buf], &[usize], &[usize], &[usize]) -> Option<Buf>,
    ) -> Option<Buf> {
        let len = shape.iter().product();
        let run = |a, b, shapes: &dyn Fn(usize) -> [Vec<usize>; 3], layout| {
            let out = self.each(&[a, b], |i, m, own| {
                let [shape, sa, sb] = shapes(i);
                f(m, own, &shape, &sa, &sb)
            });
            Some(put(out?, layout, len))
        };
        // The first operand that is split decides, and the other one follows.
        for (x, sx, y, sy, swapped) in [(a, sa, b, sb, false), (b, sb, a, sa, true)] {
            let Layout::Split(cut) = &parts(x).layout else {
                continue;
            };
            let Some((d, axis)) = cut.axis(shape, sx) else {
                continue;
            };
            // An operand that repeats along the axis is needed whole.
            let other = (sy[d] > 0).then(|| axis.scaled(sy[d]));
            let layout = other.clone().map_or(Layout::Whole, Layout::Split);
            let bufs = [parts(x).bufs.clone(), self.arranged(name, y, &layout)];
            let local = |i: usize| {
                let mut shape = shape.to_vec();
                shape[d] = axis.part(i, shape[d]);
                let sx = sx.iter().map(|&s| cut.step(i, s)).collect();
                let sy = sy
                    .iter()
                    .map(|&s| other.as_ref().map_or(s, |c| c.step(i, s)))
                    .collect();
                if swapped {
                    [shape, sy, sx]
                } else {
                    [shape, sx, sy]
                }
            };
            let [x, y] = bufs;
            let (a, b) = if swapped { (y, x) } else { (x, y) };
            return run(a, b, &local, split(shape, d, &axis));
        }
        run(
            self.whole(name, a),
            self.whole(name, b),
            &|_: usize| [shape.to_vec(), sa.to_vec(), sb.to_vec()],
            Layout::Whole,
        )
    }
}

impl Backend for Shard {
    fn name(&self) -> String {
        let names: Vec<String> = self.members.iter().map(Device::name).collect();
        names.join(" + ")
    }
    fn as_any(&self) -> Option<&dyn Any> {
        Some(self)
    }
    fn memory(&self) -> Option<crate::DeviceMemory> {
        let all: Vec<_> = self
            .members
            .iter()
            .map(Device::free_memory)
            .collect::<Option<_>>()?;
        let sum = |f: fn(&crate::DeviceMemory) -> u64| all.iter().map(f).sum();
        Some(crate::DeviceMemory {
            total: sum(|m| m.total),
            free: sum(|m| m.free),
        })
    }
    fn shares_memory(&self) -> bool {
        self.members.iter().any(|m| m.0.shares_memory())
    }
    fn group_memory(&self) -> u32 {
        self.members.iter().map(|m| m.0.group_memory()).min().unwrap_or(0)
    }
    fn usage(&self) -> Option<crate::MemoryUsage> {
        let all: Vec<_> = self
            .members
            .iter()
            .map(Device::memory_usage)
            .collect::<Option<_>>()?;
        let sum = |f: fn(&crate::MemoryUsage) -> u64| all.iter().map(f).sum();
        let limits: Option<Vec<u64>> = all.iter().map(|u| u.limit).collect();
        Some(crate::MemoryUsage {
            used: sum(|u| u.used),
            idle: sum(|u| u.idle),
            peak: sum(|u| u.peak),
            limit: limits.map(|l| l.iter().sum()),
        })
    }
    fn release_memory(&self) -> Result<()> {
        self.members.iter().try_for_each(Device::release_memory)
    }
    fn flush(&self) -> Result<()> {
        self.members.iter().try_for_each(Device::flush)
    }
    fn sync(&self) -> Result<()> {
        self.members.iter().try_for_each(Device::sync)
    }

    fn upload(&self, words: Vec<u32>) -> Buf {
        let len = words.len();
        let (last, first) = self.members.split_last().expect("a device has members");
        let mut bufs: Vec<Buf> = first.iter().map(|m| m.0.upload(words.clone())).collect();
        bufs.push(last.0.upload(words));
        put(bufs, Layout::Whole, len)
    }
    fn download(&self, a: &Buf, words: usize) -> Vec<u32> {
        let p = parts(a);
        let Layout::Split(cut) = &p.layout else {
            return self.members[0].0.download(&self.whole("read", a)[0], words);
        };
        let mut out = vec![0; p.words];
        for (i, &(start, end)) in cut.ranges.iter().enumerate() {
            if cut.ranges[..i].contains(&(start, end)) || p.words == 0 {
                continue;
            }
            let own = self.members[i].0.download(&p.bufs[i], cut.part(i, p.words));
            for (row, own) in out
                .chunks_exact_mut(cut.row)
                .zip(own.chunks_exact(end - start))
            {
                row[start..end].copy_from_slice(own);
            }
        }
        out.truncate(words);
        out
    }

    fn cast(&self, a: &Buf, from: DType, to: DType, len: usize) -> Buf {
        // Elements of `from` and `to` in a word: a cut has to leave whole words on both sides.
        let per = |t: DType| t.bits().filter(|b| *b <= 32).map(|b| 32 / b);
        let words = to.words(len);
        if let (Layout::Split(cut), Some(f), Some(t)) = (&parts(a).layout, per(from), per(to)) {
            let elements = cut.scaled(f);
            let whole = |v: usize| v.is_multiple_of(t);
            if whole(elements.row) && elements.ranges.iter().all(|r| whole(r.0) && whole(r.1)) {
                let out = self.each(std::slice::from_ref(&parts(a).bufs), |i, m, b| {
                    Some(m.cast(b[0], from, to, elements.part(i, len)))
                });
                let ranges = elements.ranges.iter().map(|r| (r.0 / t, r.1 / t)).collect();
                let cut = Cut {
                    row: elements.row / t,
                    ranges,
                };
                return put(
                    out.expect("every backend converts"),
                    Layout::Split(cut),
                    words,
                );
            }
        }
        self.everywhere("cast", &[a], words, |m, b| {
            Some(m.cast(b[0], from, to, len))
        })
        .expect("every backend converts")
    }

    fn unary(&self, op: Unary, a: &Buf, len: usize) -> Buf {
        let linear = matches!(op, Unary::Neg | Unary::MulScalar(_));
        let out = self.by_element("unary", a, len, linear, |m, a, len| Some(m.unary(op, a, len)));
        out.expect("every backend has it")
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
        let len = shape.iter().product();
        let layouts = (&parts(a).layout, &parts(b).layout);
        // What distributes over the terms of a sum works on each.
        let stays = ty == DType::F32
            && match op {
                Binary::Add | Binary::Sub => layouts == (&Layout::Sum, &Layout::Sum),
                Binary::Mul => {
                    layouts == (&Layout::Sum, &Layout::Whole)
                        || layouts == (&Layout::Whole, &Layout::Sum)
                }
                Binary::Div => layouts == (&Layout::Sum, &Layout::Whole),
                _ => false,
            };
        if stays {
            let own = [a, b].map(|x| parts(x).bufs.clone());
            let out = self.each(&own, |_, m, x| Some(m.binary(ty, op, x[0], x[1], shape, sa, sb)));
            return put(out.expect("every backend has it"), Layout::Sum, len);
        }
        let f = |m: &dyn Backend, x: &[&Buf], shape: &[usize], sa: &[usize], sb: &[usize]| {
            Some(m.binary(ty, op, x[0], x[1], shape, sa, sb))
        };
        self.zipped("binary", [a, b], shape, [sa, sb], f).expect("every backend has it")
    }

    fn curve(&self, c: Bent, x: &Buf, g: Option<&Buf>, len: usize) -> Option<Buf> {
        let Some(g) = g else {
            return self.by_element("curve", x, len, false, |m, x, len| m.curve(c, x, None, len));
        };
        let layout = match &parts(x).layout {
            Layout::Sum => Layout::Whole,
            own => own.clone(),
        };
        let own = |i: usize| match &layout {
            Layout::Split(c) => c.part(i, len),
            _ => len,
        };
        let inputs = [x, g].map(|b| self.arranged("curve", b, &layout));
        let out = self.each(&inputs, |i, m, b| m.curve(c, b[0], Some(b[1]), own(i)))?;
        Some(put(out, layout, len))
    }

    fn pair(&self, f: Pair, xy: [&Buf; 2], at: [usize; 2], shape: &[usize], sx: &[usize], sy: &[usize]) -> Option<Buf> {
        // A part of a buffer that is itself split has no rule: the caller cuts it first.
        if at != [0, 0] {
            return None;
        }
        let f = |m: &dyn Backend, x: &[&Buf], shape: &[usize], sx: &[usize], sy: &[usize]| {
            m.pair(f, [x[0], x[1]], [0, 0], shape, sx, sy)
        };
        self.zipped("pair", xy, shape, [sx, sy], f)
    }

    fn reduce(&self, ty: DType, op: Reduce, a: &Buf, outer: usize, n: usize, inner: usize) -> Buf {
        let (sizes, len) = ([outer, n, inner], outer * inner);
        let sums = op == Reduce::Sum && ty == DType::F32;
        let p = parts(a);
        let run = |bufs, own: &dyn Fn(usize) -> [usize; 3], layout| {
            let out = self.each(&[bufs], |i, m, b| {
                let [outer, n, inner] = own(i);
                Some(m.reduce(ty, op, b[0], outer, n, inner))
            });
            put(out.expect("every backend has it"), layout, len)
        };
        match &p.layout {
            Layout::Sum if sums => return run(p.bufs.clone(), &|_| sizes, Layout::Sum),
            Layout::Split(cut) => {
                if let Some((d, axis)) = cut.axis(&sizes, &dense(&sizes))
                    && (d != 1 || sums && axis.is_partition())
                {
                    let own = |i| {
                        let mut own = sizes;
                        own[d] = axis.part(i, sizes[d]);
                        own
                    };
                    let layout = match d {
                        1 => Layout::Sum,
                        d => split(&[outer, inner], d / 2, &axis),
                    };
                    return run(p.bufs.clone(), &own, layout);
                }
            }
            _ => {}
        }
        run(self.whole("reduce", a), &|_| sizes, Layout::Whole)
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
        let (sizes, len) = ([outer, n, inner], outer * inner);
        if let Layout::Split(cut) = &parts(a).layout
            && let Some((d, axis)) = cut.axis(&sizes, &dense(&sizes))
            && d != 1
        {
            let out = self.each(std::slice::from_ref(&parts(a).bufs), |i, m, b| {
                let mut own = sizes;
                own[d] = axis.part(i, sizes[d]);
                m.arg_extreme(ty, b[0], own[0], n, own[2], min)
            })?;
            return Some(put(out, split(&[outer, inner], d / 2, &axis), len));
        }
        self.everywhere("argmax", &[a], len, |m, b| m.arg_extreme(ty, b[0], outer, n, inner, min))
    }

    fn aggregate(&self, a: &Buf, s: &Aggregate) -> Option<Buf> {
        let words = [s.from, s.to].iter().all(|t| t.bits() == Some(32));
        // `reduce` leaves a sum along the cut in parts, without an exchange.
        if words && matches!(s.op, Statistic::Sum | Statistic::Max | Statistic::Min | Statistic::Prod) {
            return None;
        }
        let sizes = [s.outer, s.n, s.inner];
        if words
            && !s.both
            && let Layout::Split(cut) = &parts(a).layout
            && let Some((d, axis)) = cut.axis(&sizes, &dense(&sizes))
            && d != 1
        {
            let out = self.each(std::slice::from_ref(&parts(a).bufs), |i, m, b| {
                let mut own = sizes;
                own[d] = axis.part(i, sizes[d]);
                m.aggregate(b[0], &Aggregate { outer: own[0], inner: own[2], ..*s })
            })?;
            return Some(put(out, split(&[s.outer, s.inner], d / 2, &axis), s.lines()));
        }
        self.everywhere("aggregate", &[a], s.words(), |m, b| m.aggregate(b[0], s))
    }

    fn gather(&self, a: &Buf, view: &View) -> Buf {
        let p = parts(a);
        let found = match &p.layout {
            Layout::Split(cut) => cut.axis_of(view).map(|axis| (cut, axis)),
            // Moving the terms moves their sum.
            Layout::Sum => {
                let out = self.each(std::slice::from_ref(&p.bufs), |_, m, b| Some(m.gather(b[0], view)));
                return put(out.expect("every backend has it"), Layout::Sum, view.len());
            }
            Layout::Whole => None,
        };
        let Some((cut, axis)) = found else {
            let out = self.everywhere("gather", &[a], view.len(), |m, b| {
                Some(m.gather(b[0], view))
            });
            return out.expect("every backend has it");
        };
        let out = self.each(std::slice::from_ref(&p.bufs), |i, m, b| {
            Some(m.gather(b[0], &cut.view(i, view, &axis)))
        });
        put(
            out.expect("every backend has it"),
            split(&view.sizes, axis.0, &axis.1),
            view.len(),
        )
    }

    fn scatter(&self, a: &Buf, view: &View, len: usize) -> Buf {
        let p = parts(a);
        let run = |bufs, layout: Layout, own: &dyn Fn(usize) -> (View, usize)| {
            let out = self.each(&[bufs], |i, m, b| {
                let (view, len) = own(i);
                Some(m.scatter(b[0], &view, len))
            });
            put(out.expect("every backend has it"), layout, len)
        };
        match &p.layout {
            Layout::Sum => return run(p.bufs.clone(), Layout::Sum, &|_| (view.clone(), len)),
            Layout::Split(cut) => {
                // The axis of the values, and with it how the result would be cut.
                let source = dense(&view.sizes);
                if let Some((d, axis)) = cut.axis(&view.sizes, &source)
                    && view.strides[d] > 0
                    && let to = axis.scaled(view.strides[d])
                    && len.is_multiple_of(to.row)
                    && to.axis_of(view).is_some()
                {
                    let own = |i| (to.view(i, view, &(d, axis.clone())), to.part(i, len));
                    return run(p.bufs.clone(), Layout::Split(to.clone()), &own);
                }
            }
            Layout::Whole => {}
        }
        run(self.whole("scatter", a), Layout::Whole, &|_| {
            (view.clone(), len)
        })
    }

    fn concat(&self, a: &Buf, b: &Buf, outer: usize, na: usize, nb: usize) -> Option<Buf> {
        let len = outer * (na + nb);
        let cut = |x: &Buf, n: usize| match &parts(x).layout {
            Layout::Split(cut) => cut.axis(&[outer, n], &[n, 1]),
            _ => None,
        };
        let Some((d, axis)) = cut(a, na).or_else(|| cut(b, nb)) else {
            return self.everywhere("concat", &[a, b], len, |m, x| {
                m.concat(x[0], x[1], outer, na, nb)
            });
        };
        // Inside the rows, each row of the cut has to come from one of the two.
        let fits = d == 0 || na.is_multiple_of(axis.row) && nb.is_multiple_of(axis.row);
        if !fits {
            return self.everywhere("concat", &[a, b], len, |m, x| {
                m.concat(x[0], x[1], outer, na, nb)
            });
        }
        let layout = |n: usize| split(&[outer, n], d, &axis);
        let own = [
            self.arranged("concat", a, &layout(na)),
            self.arranged("concat", b, &layout(nb)),
        ];
        let out = self.each(&own, |i, m, x| match d {
            0 => m.concat(x[0], x[1], axis.part(i, outer), na, nb),
            _ => m.concat(x[0], x[1], outer, axis.part(i, na), axis.part(i, nb)),
        })?;
        Some(put(out, layout(na + nb), len))
    }

    fn matmul(&self, a: &Buf, b: &Buf, d: MatMul) -> Buf {
        let MatMul {
            batch,
            m,
            k,
            n,
            ta,
            tb,
        } = d;
        let (sa, sb) = (
            if ta { [batch, k, m] } else { [batch, m, k] },
            if tb { [batch, n, k] } else { [batch, k, n] },
        );
        // `inner` is where that axis is in the buffer.
        let role = |b: &Buf, sizes: &[usize; 3], inner: usize| match &parts(b).layout {
            Layout::Split(cut) => cut.axis(sizes, &dense(sizes)).map(|(d, cut)| match d {
                0 => (Role::Batch, cut),
                d if d == inner => (Role::Inner, cut),
                _ => (Role::Own, cut),
            }),
            _ => None,
        };
        let (ka, kb) = (if ta { 1 } else { 2 }, if tb { 2 } else { 1 });
        let (ra, rb) = (role(a, &sa, ka), role(b, &sb, kb));
        let axis = |r: Role, inner: usize| match r {
            Role::Batch => 0,
            Role::Inner => inner,
            Role::Own => 3 - inner,
        };
        let sums = |c: &Cut| c.is_partition();
        // The axis that each operand is split along, `None` for whole.
        let (cut, wa, wb) = match (ra, rb) {
            (Some((Role::Batch, c)), _) | (_, Some((Role::Batch, c))) => {
                (c, Some(Role::Batch), Some(Role::Batch))
            }
            (Some((Role::Own, c)), _) => (c, Some(Role::Own), None),
            (_, Some((Role::Own, c))) => (c, None, Some(Role::Own)),
            (Some((Role::Inner, c)), _) | (_, Some((Role::Inner, c))) if sums(&c) => {
                (c, Some(Role::Inner), Some(Role::Inner))
            }
            _ => {
                let out = self.everywhere("matmul", &[a, b], batch * m * n, |x, o| {
                    Some(x.matmul(o[0], o[1], d))
                });
                return out.expect("every backend has it");
            }
        };
        let layout = |w: Option<Role>, sizes: &[usize; 3], inner: usize| match w {
            Some(r) => split(sizes, axis(r, inner), &cut),
            None => Layout::Whole,
        };
        let own = [
            self.arranged("matmul", a, &layout(wa, &sa, ka)),
            self.arranged("matmul", b, &layout(wb, &sb, kb)),
        ];
        let out = self.each(&own, |i, x, o| {
            let mut d = d;
            match (wa, wb) {
                (Some(Role::Batch), _) => d.batch = cut.part(i, batch),
                (Some(Role::Own), _) => d.m = cut.part(i, m),
                (_, Some(Role::Own)) => d.n = cut.part(i, n),
                _ => d.k = cut.part(i, k),
            }
            Some(x.matmul(o[0], o[1], d))
        });
        let to = match (wa, wb) {
            (Some(Role::Batch), _) => split(&[batch, m, n], 0, &cut),
            (Some(Role::Own), _) => split(&[batch, m, n], 1, &cut),
            (_, Some(Role::Own)) => split(&[batch, m, n], 2, &cut),
            _ => Layout::Sum,
        };
        put(out.expect("every backend has it"), to, batch * m * n)
    }

    /// Splits only by the rows of the weight, which are whole blocks.
    fn matmul_packed(&self, a: &Buf, w: &Buf, ty: DType, [m, k, n]: [usize; 3]) -> Option<Buf> {
        let width = parts(w).words / n.max(1);
        let rows = match &parts(w).layout {
            Layout::Split(cut) => cut.axis(&[n, width], &[width, 1]).filter(|(d, _)| *d == 0),
            _ => None,
        };
        let Some((_, axis)) = rows else {
            return self.everywhere("matmul_packed", &[a, w], m * n, |x, o| {
                x.matmul_packed(o[0], o[1], ty, [m, k, n])
            });
        };
        let own = [self.whole("matmul_packed", a), parts(w).bufs.clone()];
        let out = self.each(&own, |i, x, o| {
            x.matmul_packed(o[0], o[1], ty, [m, k, axis.part(i, n)])
        })?;
        Some(put(out, split(&[m, n], 1, &axis), m * n))
    }

    fn select(&self, a: &Buf, idx: &[u32], width: usize) -> Buf {
        let len = idx.len() * width;
        self.rows_apart(a, width, len, |m, b, width| Some(m.select(b, idx, width)))
            .or_else(|| {
                self.everywhere("select", &[a], len, |m, b| Some(m.select(b[0], idx, width)))
            })
            .expect("every backend has it")
    }
    fn select_indexed(&self, a: &Buf, idx: &Buf, count: usize, width: usize) -> Option<Buf> {
        let len = count * width;
        if let Layout::Split(cut) = &parts(a).layout
            && let Some((1, axis)) = cut.axis(&[parts(a).words / width, width], &[width, 1])
        {
            let own = [parts(a).bufs.clone(), self.whole("select", idx)];
            let run = |i: usize, m: &dyn Backend, b: &[&Buf]| {
                m.select_indexed(b[0], b[1], count, axis.part(i, width))
            };
            return Some(put(self.each(&own, run)?, Layout::Split(axis.clone()), len));
        }
        self.everywhere("select", &[a, idx], len, |m, b| {
            m.select_indexed(b[0], b[1], count, width)
        })
    }
    fn select_reduce(&self, op: Reduce, a: &Buf, idx: &[u32], rows: usize, width: usize) -> Buf {
        let (len, p) = (rows * width, parts(a));
        if let Layout::Split(cut) = &p.layout
            && op == Reduce::Sum
            && let Some((0, axis)) = cut.axis(&[idx.len(), width], &[width, 1])
            && axis.is_partition()
        {
            // Each member adds up the rows that it holds.
            let out = self.each(std::slice::from_ref(&p.bufs), |i, m, b| {
                let (start, end) = axis.ranges[i];
                let own = |(at, _): &(usize, &u32)| (start..end).contains(&(at % axis.row));
                let idx: Vec<u32> = idx
                    .iter()
                    .enumerate()
                    .filter(own)
                    .map(|(_, &r)| r)
                    .collect();
                Some(m.select_reduce(op, b[0], &idx, rows, width))
            });
            return put(out.expect("every backend has it"), Layout::Sum, len);
        }
        if op != Reduce::Sum && p.layout == Layout::Sum {
            let out = self.everywhere("select_reduce", &[a], len, |m, b| {
                Some(m.select_reduce(op, b[0], idx, rows, width))
            });
            return out.expect("every backend has it");
        }
        self.rows_apart(a, width, len, |m, b, width| {
            Some(m.select_reduce(op, b, idx, rows, width))
        })
        .or_else(|| {
            let whole =
                |m: &dyn Backend, b: &[&Buf]| Some(m.select_reduce(op, b[0], idx, rows, width));
            self.everywhere("select_reduce", &[a], len, whole)
        })
        .expect("every backend has it")
    }
    // What these give is only for the member that made it, so its length does not matter.
    fn group(&self, idx: &Buf, count: usize, rows: usize) -> Option<Buf> {
        self.everywhere("group", &[idx], 0, |m, b| m.group(b[0], count, rows))
    }
    fn reduce_groups(&self, op: Reduce, a: &Buf, groups: &Buf, rows: usize, width: usize) -> Buf {
        let whole =
            |m: &dyn Backend, b: &[&Buf]| Some(m.reduce_groups(op, b[0], b[1], rows, width));
        self.everywhere("reduce_groups", &[a, groups], rows * width, whole)
            .expect("it grouped them")
    }
    fn last_writer(&self, idx: &Buf, count: usize, rows: usize) -> Option<Buf> {
        self.everywhere("last_writer", &[idx], rows, |m, b| {
            m.last_writer(b[0], count, rows)
        })
    }
    fn argsort(&self, keys: &Buf, lines: usize, n: usize) -> Option<Buf> {
        self.along("argsort", &[keys], &[lines, n], &[0], |_, m, b, s| {
            m.argsort(b[0], s[0], n)
        })
    }
    fn sort(&self, a: &Buf, s: &Sort) -> Option<[Buf; 2]> {
        self.pair_along("sort", a, &[s.lines, s.n], &[0], (1, s.count), |m, a, sizes| {
            m.sort(a, &Sort { lines: sizes[0], ..*s })
        })
    }
    fn number_runs(&self, ty: DType, sorted: &Buf, n: usize) -> Option<Buf> {
        self.everywhere("number_runs", &[sorted], n, |m, b| m.number_runs(ty, b[0], n))
    }
    fn undo_sort(&self, order: &Buf, run: &Buf, n: usize, runs: usize) -> Option<[Buf; 2]> {
        let inputs = [order, run].map(|b| self.whole("undo_sort", b));
        let (mut one, mut two) = (Vec::new(), Vec::new());
        for (i, m) in self.members.iter().enumerate() {
            let [x, y] = m.0.undo_sort(&inputs[0][i], &inputs[1][i], n, runs)?;
            one.push(x);
            two.push(y);
        }
        Some([put(one, Layout::Whole, n), put(two, Layout::Whole, runs)])
    }
    fn scan(&self, a: &Buf, s: &Scan) -> Option<Buf> {
        self.along("scan", &[a], &[s.outer, s.n, s.inner], &[0, 2], |_, m, b, sizes| {
            m.scan(b[0], &Scan { outer: sizes[0], inner: sizes[2], ..*s })
        })
    }
    fn running_extreme(&self, ty: DType, a: &Buf, shape: [usize; 3], min: bool) -> Option<[Buf; 2]> {
        self.pair_along("running_extreme", a, &shape, &[0, 2], (1, shape[1]), |m, a, sizes| {
            m.running_extreme(ty, a, [sizes[0], shape[1], sizes[2]], min)
        })
    }
    fn fold(&self, a: &Buf, f: Fold) -> Buf {
        self.everywhere("fold", &[a], f.len(), |m, b| Some(m.fold(b[0], f)))
            .expect("every backend has it")
    }

    fn softmax(&self, a: &Buf, outer: usize, n: usize, inner: usize, log: bool) -> Option<Buf> {
        self.along(
            "softmax",
            &[a],
            &[outer, n, inner],
            &[0, 2],
            |_, m, b, s| m.softmax(b[0], s[0], n, s[2], log),
        )
    }
    fn normalize(&self, a: &Buf, rows: usize, n: usize, eps: f32) -> Option<Buf> {
        self.along("normalize", &[a], &[rows, n], &[0], |_, m, b, s| {
            m.normalize(b[0], s[0], n, eps)
        })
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
        self.everywhere("normalize", &inputs, rows * n, |m, b| {
            m.normalize_scaled(
                b[0],
                rows,
                n,
                eps,
                Scaling {
                    scale: b[1],
                    shift: b.get(2).copied(),
                    ..s
                },
            )
        })
    }
    fn swiglu(&self, gate: &Buf, up: &Buf, len: usize) -> Option<Buf> {
        // As one row for each that the cut has.
        let row = [gate, up].iter().find_map(|b| match &parts(b).layout {
            Layout::Split(cut) => Some(cut.row),
            _ => None,
        });
        let row = row.unwrap_or(len);
        self.along(
            "swiglu",
            &[gate, up],
            &[len / row.max(1), row],
            &[0, 1],
            |_, m, b, s| m.swiglu(b[0], b[1], s[0] * s[1]),
        )
    }
    fn rms_norm(
        &self,
        x: &Buf,
        scale: Option<&Buf>,
        rows: usize,
        n: usize,
        eps: f32,
    ) -> Option<Buf> {
        let scale = scale.map(|s| self.whole("rms_norm", s));
        self.along("rms_norm", &[x], &[rows, n], &[0], |i, m, b, s| {
            m.rms_norm(b[0], scale.as_ref().map(|s| &s[i]), s[0], n, eps)
        })
    }
    fn norm_rows(&self, a: &Buf, s: &RowNorm) -> Option<Buf> {
        let whole = |b: Option<&Buf>| b.map(|b| self.whole("norm_rows", b));
        let (scale, shift) = (whole(s.scale), whole(s.shift));
        // Rows of whole words can be apart.
        let words = s.ty.words(s.n);
        let free: &[usize] = if s.ty.words(2 * s.n) == 2 * words { &[0] } else { &[] };
        self.along("norm_rows", &[a], &[s.ty.words(s.rows * s.n).div_ceil(words.max(1)), words], free, |i, m, b, sizes| {
            let rows = if free.is_empty() { s.rows } else { sizes[0] };
            let [scale, shift] = [&scale, &shift].map(|w| w.as_ref().map(|w| &w[i]));
            m.norm_rows(b[0], &RowNorm { rows, scale, shift, ..*s })
        })
    }
    fn rope(&self, x: &Buf, cos: &Buf, sin: &Buf, r: &Rotary) -> Option<Buf> {
        let (cos, sin) = (self.whole("rope", cos), self.whole("rope", sin));
        self.along("rope", &[x], &[r.outer, r.time, r.d], &[0], |i, m, b, s| {
            m.rope(b[0], &cos[i], &sin[i], &Rotary { outer: s[0], ..*r })
        })
    }
    fn attention(&self, q: &Buf, k: &Buf, v: &Buf, a: &Attention) -> Option<Buf> {
        let shape = [a.batch, a.heads, a.tq, a.d];
        let keys = [a.batch, a.kv_heads, a.room, a.d];
        let cut = |b: &Buf, sizes: &[usize; 4]| match &parts(b).layout {
            Layout::Split(cut) => cut.axis(sizes, &dense(sizes)),
            _ => None,
        };
        // Split by heads: every member needs the keys that its queries read, and in the same order.
        if a.dtype == DType::F32
            && let (Some((1, cq)), Some((1, ck)), Some((1, cv))) =
                (cut(q, &shape), cut(k, &keys), cut(v, &keys))
            && ck == cv
            && (cq.row, ck.row) == (a.heads, a.kv_heads)
        {
            let ratio = a.heads / a.kv_heads;
            let fits = cq.ranges.iter().zip(&ck.ranges).all(|(q, k)| {
                let (heads, kv) = (q.1 - q.0, k.1 - k.0);
                heads.is_multiple_of(kv)
                    && (0..heads).all(|h| (q.0 + h) / ratio == k.0 + h / (heads / kv))
            });
            if fits {
                let own = [q, k, v].map(|b| parts(b).bufs.clone());
                let out = self.each(&own, |i, m, b| {
                    let (heads, kv_heads) = (cq.part(i, a.heads), ck.part(i, a.kv_heads));
                    m.attention(
                        b[0],
                        b[1],
                        b[2],
                        &Attention {
                            heads,
                            kv_heads,
                            ..*a
                        },
                    )
                })?;
                return Some(put(out, split(&shape, 1, &cq), shape.iter().product()));
            }
        }
        self.everywhere("attention", &[q, k, v], shape.iter().product(), |m, b| {
            m.attention(b[0], b[1], b[2], a)
        })
    }
    fn attention_rows(&self, q: &Buf, k: &Buf, v: &Buf, at: &Buf, a: &RowAttention) -> Option<Buf> {
        let words = a.heads * a.n * a.d;
        self.everywhere("attention_rows", &[q, k, v, at], words, |m, b| {
            m.attention_rows(b[0], b[1], b[2], b[3], a)
        })
    }

    // A convolution is a product of images by kernels: it splits as one.
    fn conv2d(&self, x: &Buf, weight: &Buf, c: Conv) -> Option<Buf> {
        let out = [c.n, c.out, c.lh() * c.lw()];
        let [images, kernels] = conv_shapes(&c);
        self.convolved(
            "conv2d",
            [x, weight],
            [&images, &kernels],
            &out,
            [Some(0), None, Some(0)],
            [None, Some(0), Some(1)],
            |m, b, n, o| m.conv2d(b[0], b[1], Conv { n, out: o, ..c }),
            [c.n, c.out],
        )
    }
    fn conv2d_input_grad(&self, g: &Buf, weight: &Buf, c: Conv) -> Option<Buf> {
        let out = [c.n, c.out, c.lh() * c.lw()];
        let [images, kernels] = conv_shapes(&c);
        self.convolved(
            "conv2d",
            [g, weight],
            [&out, &kernels],
            &images,
            [Some(0), None, Some(0)],
            [Some(1), Some(0), None],
            |m, b, n, o| m.conv2d_input_grad(b[0], b[1], Conv { n, out: o, ..c }),
            [c.n, c.out],
        )
    }
    fn conv2d_weight_grad(&self, g: &Buf, x: &Buf, c: Conv) -> Option<Buf> {
        let out = [c.n, c.out, c.lh() * c.lw()];
        let [images, kernels] = conv_shapes(&c);
        self.convolved(
            "conv2d",
            [g, x],
            [&out, &images],
            &kernels,
            [Some(0), Some(0), None],
            [Some(1), None, Some(0)],
            |m, b, n, o| m.conv2d_weight_grad(b[0], b[1], Conv { n, out: o, ..c }),
            [c.n, c.out],
        )
    }
    fn max_pool2d(&self, x: &Buf, w: Windows) -> Option<Buf> {
        let (shape, out) = ([w.n, w.c * w.h * w.w], [w.n, w.c * w.lh() * w.lw()]);
        let len = out.iter().product();
        if let Layout::Split(cut) = &parts(x).layout
            && let Some((0, axis)) = cut.axis(&shape, &dense(&shape))
        {
            let run = |i: usize, m: &dyn Backend, b: &[&Buf]| {
                m.max_pool2d(
                    b[0],
                    Windows {
                        n: axis.part(i, w.n),
                        ..w
                    },
                )
            };
            let bufs = self.each(std::slice::from_ref(&parts(x).bufs), run)?;
            return Some(put(bufs, split(&out, 0, &axis), len));
        }
        self.everywhere("max_pool2d", &[x], len, |m, b| m.max_pool2d(b[0], w))
    }
    fn max_pool2d_grad(&self, x: &Buf, y: &Buf, g: &Buf, w: Windows) -> Option<Buf> {
        let (shape, out) = ([w.n, w.c * w.h * w.w], [w.n, w.c * w.lh() * w.lw()]);
        let len = shape.iter().product();
        if let Layout::Split(cut) = &parts(x).layout
            && let Some((0, axis)) = cut.axis(&shape, &dense(&shape))
        {
            let results = split(&out, 0, &axis);
            let own = [
                parts(x).bufs.clone(),
                self.arranged("max_pool2d", y, &results),
                self.arranged("max_pool2d", g, &results),
            ];
            let run = |i: usize, m: &dyn Backend, b: &[&Buf]| {
                m.max_pool2d_grad(
                    b[0],
                    b[1],
                    b[2],
                    Windows {
                        n: axis.part(i, w.n),
                        ..w
                    },
                )
            };
            return Some(put(self.each(&own, run)?, parts(x).layout.clone(), len));
        }
        self.everywhere("max_pool2d", &[x, y, g], len, |m, b| {
            m.max_pool2d_grad(b[0], b[1], b[2], w)
        })
    }

    fn convolve(
        &self,
        a: &Buf,
        b: &Buf,
        f: Fold,
        [out, groups]: [usize; 2],
        pass: Pass,
    ) -> Option<Buf> {
        let len = match pass {
            Pass::Forward => f.n * out * f.windows().iter().product::<usize>(),
            Pass::InputGrad => f.len(),
            Pass::WeightGrad => out * f.c / groups * f.kernel.iter().product::<usize>(),
        };
        self.everywhere("convolve", &[a, b], len, |m, x| {
            m.convolve(x[0], x[1], f, [out, groups], pass)
        })
    }
    fn depthwise(&self, a: &Buf, b: &Buf, f: Fold, pass: Pass) -> Option<Buf> {
        let len = match pass {
            Pass::Forward => f.n * f.c * f.windows().iter().product::<usize>(),
            Pass::InputGrad => f.len(),
            Pass::WeightGrad => f.c * f.kernel.iter().product::<usize>(),
        };
        self.everywhere("depthwise", &[a, b], len, |m, x| {
            m.depthwise(x[0], x[1], f, pass)
        })
    }
    fn convolution(&self, a: &Buf, b: &Buf, c: &Convolution, pass: Pass) -> Option<Buf> {
        let [x, w, y] = c.lens();
        let rows = |len: usize, n: usize| [n, len / n.max(1)];
        let (x, w, y) = (rows(x, c.n), rows(w, c.out), [c.n, c.out, y / (c.n * c.out).max(1)]);
        // Filters of a group go with its channels, so that only a single one can be split by them.
        let own = |axes: [Option<usize>; 3]| if c.groups == 1 { axes } else { [None; 3] };
        let run = |m: &dyn Backend, b: &[&Buf], n: usize, out: usize| {
            m.convolution(b[0], b[1], &Convolution { n, out, ..*c }, pass)
        };
        let (shapes, out, images, kernels): ([&[usize]; 2], &[usize], _, _) = match pass {
            Pass::Forward => ([&x, &w], &y, [Some(0), None, Some(0)], own([None, Some(0), Some(1)])),
            Pass::InputGrad => ([&y, &w], &x, [Some(0), None, Some(0)], own([Some(1), Some(0), None])),
            Pass::WeightGrad => ([&y, &x], &w, [Some(0), Some(0), None], own([Some(1), None, Some(0)])),
        };
        self.convolved("convolution", [a, b], shapes, out, images, kernels, run, [c.n, c.out])
    }
    fn resample(&self, a: &Buf, planes: usize, axes: [&Taps; 2], factor: f32) -> Option<Buf> {
        let [h, w] = axes.map(|t| t.input);
        let [oh, ow] = axes.map(|t| t.first.len());
        let (shape, out) = ([planes, h * w], [planes, oh * ow]);
        let len = planes * oh * ow;
        if let Layout::Split(cut) = &parts(a).layout
            && let Some((0, axis)) = cut.axis(&shape, &dense(&shape))
        {
            let run = |i: usize, m: &dyn Backend, b: &[&Buf]| m.resample(b[0], axis.part(i, planes), axes, factor);
            let bufs = self.each(std::slice::from_ref(&parts(a).bufs), run)?;
            return Some(put(bufs, split(&out, 0, &axis), len));
        }
        self.everywhere("resample", &[a], len, |m, b| m.resample(b[0], planes, axes, factor))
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
        self.everywhere("lstm", &inputs, 2 * batch * hidden, |m, b| {
            m.lstm_cell(b[0], b[1], b.get(2).copied(), batch, hidden)
        })
    }
    fn lstm(&self, gates: &Buf, w: &Buf, [h, c]: [&Buf; 2], s: Sequence) -> Option<Buf> {
        let len = s.dirs * s.batch * s.hidden * (s.time + 2);
        self.everywhere("lstm", &[gates, w, h, c], len, |m, b| {
            m.lstm(b[0], b[1], [b[2], b[3]], s)
        })
    }
    fn recurrent(&self, z: &Buf, w: &Buf, bias: &Buf, [h, c]: [&Buf; 2], r: Recurrence) -> Option<Buf> {
        self.everywhere("recurrent", &[z, w, bias, h, c], r.words(), |m, b| {
            m.recurrent(b[0], b[1], b[2], [b[3], b[4]], r)
        })
    }
    fn recurrent_grad(&self, kept: &Buf, w: &Buf, grad: &Buf, r: Recurrence) -> Option<Buf> {
        self.everywhere("recurrent", &[kept, w, grad], r.grad_words(), |m, b| {
            m.recurrent_grad(b[0], b[1], b[2], r)
        })
    }
    fn gated_delta(&self, qkv: [&Buf; 3], gates: [&Buf; 2], state: &Buf, d: Delta) -> Option<Buf> {
        let ([q, k, v], [decay, gain]) = (qkv, gates);
        let len = d.heads * (d.time + d.dk) * d.dv;
        self.everywhere("gated_delta", &[q, k, v, decay, gain, state], len, |m, b| {
            m.gated_delta([b[0], b[1], b[2]], [b[3], b[4]], b[5], d)
        })
    }
    /// Only of what every member holds: joining a split one is not worth it, since most devices have
    /// no kernel for this and compose it, which leaves the parts apart.
    fn selective_scan(&self, [u, delta, b, c]: [&Buf; 4], a: &Buf, state: &Buf, s: Selective) -> Option<Buf> {
        let inputs = [u, delta, b, c, a, state];
        if inputs.iter().any(|b| parts(b).layout != Layout::Whole) {
            return None;
        }
        let len = s.batch * s.dim * (s.time + s.n);
        self.everywhere("selective_scan", &inputs, len, |m, x| {
            m.selective_scan([x[0], x[1], x[2], x[3]], x[4], x[5], s)
        })
    }
    fn custom(&self, k: &Kernel, inputs: &[&Buf], params: &[u32], out_words: usize) -> Option<Buf> {
        // Composed from basic operations, these stay split.
        if super::paired::has(k) || super::activations::has(k) {
            return None;
        }
        self.everywhere("custom", inputs, out_words, |m, b| {
            m.custom(k, b, params, out_words)
        })
    }
    fn dispatch(
        &self,
        s: &Shader,
        inputs: &[&Buf],
        params: &[u32],
        out_words: usize,
        groups: [u32; 3],
    ) -> Option<Buf> {
        self.everywhere("dispatch", inputs, out_words, |m, b| {
            m.dispatch(s, b, params, out_words, groups)
        })
    }
}

/// Images and kernels of a convolution, with the axis that is split first.
fn conv_shapes(c: &Conv) -> [[usize; 2]; 2] {
    [[c.n, c.c * c.h * c.w], [c.out, c.c * c.kh * c.kw]]
}

impl Shard {
    /// What only moves or adds up rows of `width`, for a buffer whose rows are split or that is a sum.
    fn rows_apart(
        &self,
        a: &Buf,
        width: usize,
        len: usize,
        f: impl Fn(&dyn Backend, &Buf, usize) -> Option<Buf>,
    ) -> Option<Buf> {
        let p = parts(a);
        let (axis, layout) = match &p.layout {
            Layout::Whole => return None,
            Layout::Sum => (None, Layout::Sum),
            Layout::Split(cut) => match cut.axis(&[p.words / width.max(1), width], &[width, 1])? {
                (1, axis) => (Some(axis.clone()), Layout::Split(axis)),
                _ => return None,
            },
        };
        let own = |i: usize| axis.as_ref().map_or(width, |c| c.part(i, width));
        let out = self.each(std::slice::from_ref(&p.bufs), |i, m, b| f(m, b[0], own(i)))?;
        Some(put(out, layout, len))
    }

    /// A pass of a convolution. `images` and `kernels` say which axis of the two inputs and of the
    /// result holds each of them, `None` for one that has none: a result without it is a sum over
    /// them. `f` gets how many of each the member has.
    #[allow(clippy::too_many_arguments)]
    fn convolved(
        &self,
        operation: &'static str,
        inputs: [&Buf; 2],
        shapes: [&[usize]; 2],
        out: &[usize],
        images: [Option<usize>; 3],
        kernels: [Option<usize>; 3],
        f: impl Fn(&dyn Backend, &[&Buf], usize, usize) -> Option<Buf>,
        [n, filters]: [usize; 2],
    ) -> Option<Buf> {
        let len = out.iter().product();
        for (axes, by_image) in [(images, true), (kernels, false)] {
            let found = (0..2).find_map(|i| match &parts(inputs[i]).layout {
                Layout::Split(cut) => {
                    let (d, axis) = cut.axis(shapes[i], &dense(shapes[i]))?;
                    (Some(d) == axes[i]).then_some(axis)
                }
                _ => None,
            });
            let Some(axis) = found.filter(|c| axes[2].is_some() || c.is_partition()) else {
                continue;
            };
            let layout = |i: usize| axes[i].map_or(Layout::Whole, |d| split(shapes[i], d, &axis));
            let own = [0, 1].map(|i| self.arranged(operation, inputs[i], &layout(i)));
            let bufs = self.each(&own, |i, m, b| match by_image {
                true => f(m, b, axis.part(i, n), filters),
                false => f(m, b, n, axis.part(i, filters)),
            })?;
            return Some(put(
                bufs,
                axes[2].map_or(Layout::Sum, |d| split(out, d, &axis)),
                len,
            ));
        }
        self.everywhere(operation, &inputs, len, |m, b| f(m, b, n, filters))
    }
}

#[cfg(test)]
mod tests {
    /// One that is missing would work, but never as fast as on the members alone.
    #[test]
    fn every_method_reaches_the_members() {
        // What is of a single device, and half precision, which a sharded one computes in `F32`.
        const OWN: [&str; 42] = [
            // `recurrent`, its gradient and the copies that these save are forwarded.
            "recurrent_kept",
            "recurrent_kept_grad",
            // Its kernels one by one are forwarded.
            "max_positions",
            "matmul_packed_each",
            "matmul_packed_swiglu",
            "halves_turned",
            // Their operations one by one are forwarded.
            "attention_step",
            "attends_prompts",
            // Without it they are opened first.
            "attends_blocks",
            "add_rms_norm",
            // Uploaded to every member each time.
            "table",
            "upload_bytes",
            "upload_mapped",
            "upload_with",
            // `Device::receive` splits what arrives before asking.
            "shared_memory",
            "receive",
            "reaches",
            "limit_memory",
            "clock",
            "download_async",
            "download_part",
            "download_many",
            "computes_64",
            "half_products",
            "matmul_half",
            "halves",
            "conv",
            "set_tf32",
            "tf32",
            "host",
            "write",
            "write_rows",
            "binary_into",
            "optimize",
            "fusion_limits",
            "compile",
            "fused",
            "fuser",
            "tape",
            "graph_engine",
            // Four conditions share a word, which a cut may fall into: conversions take care of it.
            "compare",
            "choose",
        ];
        let methods = |source: &'static str, start: &str| -> Vec<&'static str> {
            let body = source.split_once(start).expect("the block").1;
            let body = body.split_once("\n}").expect("its end").0;
            let names = body.lines().filter_map(|l| l.strip_prefix("    fn "));
            names.map(|l| l.split(['(', '<']).next().unwrap()).collect()
        };
        let all = methods(include_str!("mod.rs"), "\npub trait Backend");
        let here = methods(include_str!("shard.rs"), "\nimpl Backend for Shard");
        let known = |m: &&str| here.contains(m) || OWN.contains(m);
        let lost: Vec<_> = all.into_iter().filter(|m| !known(m)).collect();
        assert!(lost.is_empty(), "`Shard` does not forward {lost:?}");
    }
}
