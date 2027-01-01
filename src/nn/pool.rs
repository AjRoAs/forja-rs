//! Keys and values of several sequences in the same tensors, so that a step which adds one position
//! to each of them takes as many operations as a step of a single one.

use super::sequence::row_bytes;
use super::{AttentionOptions, KvCache, Projected, attention_with, attention_with_sinks};
use crate::backend::Places;
use crate::{Device, Tensor};
use std::prelude::v1::*;

/// Room for a sequence that starts, at least.
const LEAST: usize = 64;

/// Where the rows of a sequence are.
#[derive(Clone, Copy, Debug)]
struct Stretch {
    base: usize,
    room: usize,
    len: usize,
}

/// The caches of the sequences that are being generated together, for all the attention layers of a
/// model.
///
/// A sequence reads its prompt with a [`KvCache`] for each layer, and [`KvPool::insert`] brings them
/// here. From then on [`KvPool::step`] adds one position to any of the sequences, whatever their
/// lengths, and [`KvPool::attention`] computes each layer for all of them at once. Each sequence sees
/// only its own positions, and gets the values that its [`KvCache`] alone would give.
///
/// Every sequence has a stretch of the rows, half as long again each time that it fills up, so the
/// memory is in proportion to what they hold together.
///
/// If the memory ends inside [`attempt`](crate::attempt), the sequences keep what they had: see
/// [`KvPool::truncate`] and [`KvPool::trim`].
///
/// After an operation cut short, for example by [`attempt`](crate::attempt), the layers may have
/// different positions: only [`KvPool::clear`] is left.
#[derive(Clone, Debug, Default)]
pub struct KvPool {
    /// Keys and values `[1, kv_heads, rows, head]` of each layer.
    layers: Vec<[Tensor; 2]>,
    rows: usize,
    /// Room for each sequence that enters, at least.
    least: usize,
    /// By the number of the sequence.
    stretches: Vec<Option<Stretch>>,
    /// While some tensors are not as `stretches` says: the first row of each sequence in each of them.
    moving: Option<Vec<Vec<Option<usize>>>>,
    /// The last sequence that came, and its rows for each tensor that does not have them yet.
    entering: Option<(usize, Vec<Option<Tensor>>)>,
}

/// One more position of some sequences: see [`KvPool::step`].
pub struct PoolStep {
    /// For each query, the first row of its sequence and how many there are with the new one.
    at: Vec<[usize; 2]>,
    /// The same on each device of the layers, for all the positions, and for those that a window
    /// lets see.
    on: Vec<(Device, Option<usize>, Tensor)>,
    /// Whether a sequence has several positions, so that some see the rows of others.
    several: bool,
}

impl PoolStep {
    /// The position in its sequence of each query.
    pub fn positions(&self) -> impl Iterator<Item = usize> + '_ {
        self.at.iter().map(|[_, len]| len - 1)
    }

    /// The first row and how many, for each query.
    fn seen(&self, window: Option<usize>) -> impl Iterator<Item = [usize; 2]> + '_ {
        self.at.iter().map(move |&[base, len]| {
            let seen = window.map_or(len, |w| w.min(len));
            [base + len - seen, seen]
        })
    }

    fn tensor(&mut self, device: &Device, window: Option<usize>) -> Tensor {
        if let Some((.., t)) = self.on.iter().find(|(d, w, _)| d == device && *w == window) {
            return t.clone();
        }
        let all = self.seen(window).flatten().map(|v| v as i32).collect();
        let t = Tensor::from_i32(all, &[self.at.len(), 2], device);
        self.on.push((device.clone(), window, t.clone()));
        t
    }
}

/// Rows `at..` of `t` become `rows`, in place if the backend can.
fn put(t: &mut Tensor, at: usize, rows: &Tensor) {
    if !t.write_rows(at, rows) {
        let end = at + rows.shape()[2];
        *t = Tensor::cat(&[&t.narrow(2, 0, at), rows, &t.narrow(2, end, t.shape()[2] - end)], 2);
    }
}

/// `rows` rows, with the ones of `t` first.
fn widened(t: &Tensor, rows: usize) -> Tensor {
    t.with_room(rows).unwrap_or_else(|| {
        let mut shape = t.shape().to_vec();
        shape[2] = rows - shape[2];
        Tensor::cat(&[t, &Tensor::zeros(&shape, t.device()).to_dtype(t.dtype())], 2)
    })
}

impl KvPool {
    /// A pool without sequences.
    pub fn new() -> KvPool {
        KvPool::default()
    }

    /// Makes room for `len` positions of each sequence that enters from now on, when their number is
    /// known. Without it the sequences are moved to a larger place as they grow.
    pub fn reserve(&mut self, len: usize) {
        self.least = len;
    }

    fn stretch(&self, id: usize) -> Stretch {
        let found = self.stretches.get(id).copied().flatten();
        found.unwrap_or_else(|| panic!("the pool has no sequence {id}"))
    }

    /// Positions of a sequence.
    pub fn len(&self, id: usize) -> usize {
        self.stretch(id).len
    }

    /// Whether it has no sequences.
    pub fn is_empty(&self) -> bool {
        self.stretches.iter().all(Option::is_none)
    }

    /// Takes in a sequence, with a cache for each layer that must have something in it and all in the
    /// same type, and returns its number. Numbers of sequences that left are used again.
    ///
    /// The rows are copied at the next [`KvPool::step`], one tensor after another. If `caches` and its clones are
    /// dropped before, the memory of each tensor is free once it has been copied, and the sequence is never twice in it.
    pub fn insert(&mut self, caches: &[KvCache]) -> usize {
        self.settle();
        let len = caches.first().expect("a cache for each layer").len();
        assert!(self.layers.is_empty() || self.layers.len() == caches.len(), "caches of another model");
        assert!(caches.iter().all(|c| c.len() == len), "layers of different lengths");
        let held: Vec<[Tensor; 2]> = caches.iter().map(|c| c.whole().expect("a cache with something in it")).collect();
        for (i, t) in held.iter().flatten().enumerate() {
            assert!(t.rank() == 4 && t.shape()[0] == 1, "a cache of one sequence, not {:?}", t.shape());
            let same = |l: &[Tensor; 2]| l[i % 2].dtype() == t.dtype();
            assert!(self.layers.get(i / 2).is_none_or(same), "caches of different types");
        }
        if self.layers.is_empty() {
            // A row, for the shape.
            let row = |t: &Tensor| {
                let shape = [1, t.shape()[1], 1, t.shape()[3]];
                Tensor::zero_bits(&shape, t.dtype(), t.device())
            };
            self.layers = held.iter().map(|kv| kv.each_ref().map(row)).collect();
        }
        let room = (len + len / 4 + 1).max(LEAST).max(self.least);
        let id = self.stretches.iter().position(Option::is_none).unwrap_or(self.stretches.len());
        if id == self.stretches.len() {
            self.stretches.push(None);
        }
        self.start_moving();
        let base = self.gap(room).unwrap_or_else(|| {
            let rooms = self.rooms();
            // A quarter more than needed, for the next ones.
            let used: usize = rooms.iter().flatten().sum();
            self.arrange(&rooms, if used == 0 { room } else { (used + room) * 5 / 4 });
            used
        });
        self.stretches[id] = Some(Stretch { base, room, len });
        self.entering = Some((id, held.into_iter().flatten().map(Some).collect()));
        id
    }

    /// A copy of the first `len` positions of a sequence, with a cache for each layer.
    pub fn get(&self, id: usize, len: usize) -> Vec<KvCache> {
        self.copies(id, len, |t| t)
    }

    /// [`KvPool::get`] on another device, a layer at a time: the device of the pool only needs memory
    /// for the copy of one.
    pub fn get_on(&self, id: usize, len: usize, device: &Device) -> Vec<KvCache> {
        self.copies(id, len, |t| t.to_device(device))
    }

    fn copies(&self, id: usize, len: usize, to: impl Fn(Tensor) -> Tensor) -> Vec<KvCache> {
        let Stretch { base, len: held, .. } = self.stretch(id);
        assert!((1..=held).contains(&len), "{len} positions of a sequence of {held}");
        let rows = |at: usize, t: &Tensor| {
            if let Some(t) = self.outside(id, at) {
                return to(t.rows(0, len));
            }
            let now = self.moving.as_ref().and_then(|of| of[at].get(id).copied().flatten());
            to(t.rows(now.unwrap_or(base), len))
        };
        let layers = self.layers.iter().enumerate();
        layers.map(|(i, [k, v])| KvCache::of(rows(2 * i, k), rows(2 * i + 1, v))).collect()
    }

    /// The rows of a sequence that tensor `at` does not have yet.
    fn outside(&self, id: usize, at: usize) -> Option<&Tensor> {
        self.entering.as_ref().filter(|(new, _)| *new == id).and_then(|(_, rows)| rows[at].as_ref())
    }

    /// Bytes of the positions of a sequence, without the room for more.
    pub fn bytes(&self, id: usize) -> usize {
        let len = self.len(id);
        self.layers.iter().flatten().map(|t| row_bytes(t) * len).sum()
    }

    /// Keeps the first `len` positions of a sequence, at least one: after a [`KvPool::step`] that did not get to
    /// the end, those there were before.
    pub fn truncate(&mut self, id: usize, len: usize) {
        assert!(len > 0, "a sequence without positions: remove it");
        let stretch = self.stretch(id);
        self.stretches[id] = Some(Stretch { len: stretch.len.min(len), ..stretch });
    }

    /// Gives back the memory that no sequence uses, but for some room to go on. It needs some for a while: a copy
    /// of a tensor.
    pub fn trim(&mut self) {
        if self.is_empty() {
            return self.clear();
        }
        let room = |s: Stretch| s.room.min((s.len + s.len / 4 + 1).max(LEAST));
        let rooms: Vec<_> = self.stretches.iter().map(|s| s.map(room)).collect();
        let rows = rooms.iter().flatten().sum();
        if rows < self.rows {
            self.arrange(&rooms, rows);
        }
        self.settle();
    }

    /// Forgets a sequence. Its rows are for others.
    pub fn remove(&mut self, id: usize) {
        self.stretch(id);
        self.stretches[id] = None;
        self.entering.take_if(|(new, _)| *new == id);
    }

    /// Forgets all of them and gives the memory back.
    pub fn clear(&mut self) {
        *self = KvPool { least: self.least, ..KvPool::new() };
    }

    /// Where `room` rows are free.
    fn gap(&self, room: usize) -> Option<usize> {
        let mut all: Vec<Stretch> = self.stretches.iter().flatten().copied().collect();
        all.sort_by_key(|s| s.base);
        let mut start = 0;
        for s in all {
            if s.base - start >= room {
                return Some(start);
            }
            start = s.base + s.room;
        }
        (self.rows - start >= room).then_some(start)
    }

    fn rooms(&self) -> Vec<Option<usize>> {
        self.stretches.iter().map(|s| s.map(|s| s.room)).collect()
    }

    fn start_moving(&mut self) {
        let now = || self.stretches.iter().map(|s| s.map(|s| s.base)).collect();
        if self.moving.is_none() {
            self.moving = Some((0..2 * self.layers.len()).map(|_| now()).collect());
        }
    }

    /// Room for the sequences one after another, in tensors of `rows` rows: [`KvPool::settle`] makes them.
    fn arrange(&mut self, rooms: &[Option<usize>], rows: usize) {
        self.start_moving();
        let mut base = 0;
        for (stretch, room) in self.stretches.iter_mut().zip(rooms) {
            if let (Some(s), Some(room)) = (stretch, room) {
                *s = Stretch { base, room: *room, len: s.len };
                base += *room;
            }
        }
        assert!(base <= rows, "{rows} rows for {base}");
        self.rows = rows;
    }

    /// Makes the tensors as the stretches say. Where the memory ends, the ones left stay as they were.
    fn settle(&mut self) {
        let (Some(moving), rows) = (&mut self.moving, self.rows) else { return };
        let bases: Vec<_> = self.stretches.iter().map(|s| s.map(|s| s.base)).collect();
        // One tensor at a time: only its rows are twice in memory.
        for (i, t) in self.layers.iter_mut().flatten().enumerate() {
            // Without those that left since.
            let held = moving[i].iter().zip(&self.stretches).filter_map(|(from, to)| from.zip(*to));
            let mut fresh = self.entering.as_mut().and_then(|(id, rows)| self.stretches[*id].zip(Some(&mut rows[i])));
            if t.shape()[2] != rows || held.clone().any(|(from, to)| from != to.base) {
                let mut new: Option<Tensor> = None;
                let empty = || {
                    let mut shape = t.shape().to_vec();
                    shape[2] = rows;
                    Tensor::zero_bits(&shape, t.dtype(), t.device())
                };
                let mut add = |to: Stretch, kept: Tensor| {
                    if new.is_none() && to.base == 0 {
                        new = Some(widened(&kept, rows));
                    } else {
                        put(new.get_or_insert_with(empty), to.base, &kept);
                    }
                };
                held.for_each(|(from, to)| add(to, t.rows(from, to.len)));
                if let Some((to, Some(kept))) = &fresh {
                    add(*to, kept.rows(0, to.len));
                }
                *t = new.unwrap_or_else(empty);
            } else if let Some((to, Some(kept))) = &fresh {
                put(t, to.base, &kept.rows(0, to.len));
            }
            if let Some((_, kept)) = &mut fresh {
                **kept = None;
            }
            moving[i].clone_from(&bases);
        }
        self.moving = None;
        self.entering = None;
    }

    /// Adds a position to each of these sequences: one after another to a sequence that is there several times, each
    /// of which sees those before. [`KvPool::attention`] must then run once for every layer.
    pub fn step(&mut self, ids: &[usize]) -> PoolStep {
        self.settle();
        let mut rooms = self.rooms();
        let mut full = false;
        let mut more = vec![0; rooms.len()];
        for &id in ids {
            let s = self.stretch(id);
            more[id] += 1;
            if s.len + more[id] > s.room {
                rooms[id] = Some((s.room + s.room / 2).max(s.len + more[id]));
                full = true;
            }
        }
        if full {
            let used: usize = rooms.iter().flatten().sum();
            self.arrange(&rooms, used * 5 / 4);
            self.settle();
        }
        let mut one = |&id: &usize| {
            let s = self.stretches[id].as_mut().expect("seen above");
            s.len += 1;
            [s.base, s.len]
        };
        PoolStep { at: ids.iter().map(&mut one).collect(), on: Vec::new(), several: more.iter().any(|&n| n > 1) }
    }

    /// [`KvPool::attention`] from what the products give, as `[n, heads * head]`.
    pub fn attention_of(&mut self, layer: usize, step: &mut PoolStep, p: &Projected, o: &AttentionOptions) -> Tensor {
        let n = step.at.len();
        assert!(p.q.shape()[0] == n && p.k.shape()[0] == n, "{n} sequences in the step, queries {:?}", p.q.shape());
        // In one launch nobody can see the rows that the others write.
        if o.softcap.is_none() && !step.several {
            // The new row is the last one with a window and without.
            let at = step.tensor(p.q.device(), o.window);
            let [k, v] = &mut self.layers[layer];
            if let Some(y) = Tensor::attend_step(p, [k, v], Places::Each(at.buffer()), p.scale(o)) {
                return y;
            }
        }
        let [q, k, v] = p.split();
        p.join(&self.attention(layer, step, &q, &k, &v, o))
    }

    /// Stores the keys and values `[1, kv_heads, n, head]` of the new positions of a layer, in the
    /// order of the sequences of `step`, and returns the attention of their queries
    /// `[1, heads, n, head]`, each over its sequence: [`KvCache::attention_with`] of every one. Of the
    /// options, causality changes nothing here.
    pub fn attention(
        &mut self,
        layer: usize,
        step: &mut PoolStep,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        o: &AttentionOptions,
    ) -> Tensor {
        self.attention_or_sinks(layer, step, [q, k, v], None, o)
    }

    /// [`KvPool::attention`] with the sinks of [`attention_with_sinks`](super::attention_with_sinks).
    pub fn attention_with_sinks(
        &mut self,
        layer: usize,
        step: &mut PoolStep,
        qkv: [&Tensor; 3],
        sinks: &Tensor,
        o: &AttentionOptions,
    ) -> Tensor {
        self.attention_or_sinks(layer, step, qkv, Some(sinks), o)
    }

    fn attention_or_sinks(
        &mut self,
        layer: usize,
        step: &mut PoolStep,
        [q, k, v]: [&Tensor; 3],
        sinks: Option<&Tensor>,
        o: &AttentionOptions,
    ) -> Tensor {
        let n = step.at.len();
        assert!(q.shape()[2] == n && k.shape()[2] == n, "{n} sequences in the step, queries {:?}", q.shape());
        let last = step.tensor(q.device(), None);
        for (t, new) in self.layers[layer].iter_mut().zip([k, v]) {
            let new = new.detach().stored_as(t.dtype());
            if !t.write_last_rows(&new, &last) {
                for (i, &[base, len]) in step.at.iter().enumerate() {
                    put(t, base + len - 1, &new.narrow(2, i, 1));
                }
            }
        }
        self.over(layer, step, q, sinks, o)
    }

    /// [`KvPool::attention`] of more queries of the positions of `step`, over what `layer` already has of them. For the
    /// layers that read the keys and values of another one, as in Gemma 4: a pool has only those of the others.
    pub fn attention_over(&self, layer: usize, step: &mut PoolStep, q: &Tensor, o: &AttentionOptions) -> Tensor {
        assert!(q.shape()[2] == step.at.len(), "{} sequences in the step, queries {:?}", step.at.len(), q.shape());
        self.over(layer, step, q, None, o)
    }

    fn over(&self, layer: usize, step: &mut PoolStep, q: &Tensor, sinks: Option<&Tensor>, o: &AttentionOptions) -> Tensor {
        let [k, v] = &self.layers[layer];
        if o.softcap.is_none() && sinks.is_none() {
            let at = step.tensor(q.device(), o.window);
            let scale = o.scale.unwrap_or(1.0 / (*q.shape().last().unwrap() as f32).sqrt());
            if let Some(y) = q.attend_rows(k, v, &at, scale) {
                return y;
            }
        }
        // The window is already in the rows.
        let rest = AttentionOptions { window: None, ..*o };
        let one = |(i, [first, seen]): (usize, [usize; 2])| {
            let (q, k, v) = (q.narrow(2, i, 1), k.rows(first, seen), v.rows(first, seen));
            match sinks {
                Some(sinks) => attention_with_sinks(&q, &k, &v, sinks, &rest),
                None => attention_with(&q, &k, &v, None, &rest),
            }
        };
        let all: Vec<Tensor> = step.seen(o.window).enumerate().map(one).collect();
        Tensor::cat(&all.iter().collect::<Vec<_>>(), 2)
    }
}
