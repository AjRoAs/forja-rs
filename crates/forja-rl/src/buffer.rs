//! The memory of past transitions.

use crate::PolicyState;
use forja::{DType, Device, Rng, Tensor, no_grad};

/// A value that goes into a batched tensor, such as an observation or an action.
///
/// The memory keeps the values as they are and builds a tensor only when a batch is drawn. So
/// observations of numbers stay on the host and go to the device once per batch, while those that
/// are already tensors stay on their device. Implement it for observations with several parts, an
/// image and some numbers for example, with a `Batch` of several tensors.
pub trait Batchable: Clone + Send + 'static {
    /// What several of them become: a tensor, or several.
    type Batch;
    /// The batch of `items`, of which there is at least one, on `device`.
    fn batch(items: &[&Self], device: &Device) -> Self::Batch;
    /// Writes `items` into `out`, in tensors whose names start with `name`, for a checkpoint of the memory. By default
    /// it writes nothing and says so with `false`: a memory of these values cannot be saved.
    fn save(_items: &[&Self], _name: &str, _out: &mut PolicyState) -> bool {
        false
    }
    /// What [`Batchable::save`] wrote, or `None` if it is not there or is something else.
    fn load(_name: &str, _state: &PolicyState) -> Option<Vec<Self>> {
        None
    }
}

/// [`Batchable::save`] of those whose batch is a tensor.
fn save_batch<T: Batchable<Batch = Tensor>>(items: &[&T], name: &str, out: &mut PolicyState) -> bool {
    out.insert(name.into(), T::batch(items, &Device::cpu()));
    true
}

/// The rows of the matrix called `name`.
fn load_rows(name: &str, state: &PolicyState) -> Option<Vec<Vec<f32>>> {
    let t = state.get(name).filter(|t| t.rank() == 2 && t.dtype() == DType::F32)?;
    let (values, width) = (t.to_vec(), t.shape()[1]);
    Some((0..t.shape()[0]).map(|i| values[i * width..][..width].to_vec()).collect())
}

fn rows<'a>(items: impl Iterator<Item = &'a [f32]>, n: usize, device: &Device) -> Tensor {
    let mut data = Vec::new();
    let mut width = None;
    for row in items {
        assert_eq!(
            *width.get_or_insert(row.len()),
            row.len(),
            "rows of one batch have different lengths"
        );
        data.extend_from_slice(row);
    }
    Tensor::from_vec(data, &[n, width.unwrap_or(0)], device)
}

/// `[n, N]`.
impl<const N: usize> Batchable for [f32; N] {
    type Batch = Tensor;
    fn batch(items: &[&Self], device: &Device) -> Tensor {
        rows(items.iter().map(|i| i.as_slice()), items.len(), device)
    }
    fn save(items: &[&Self], name: &str, out: &mut PolicyState) -> bool {
        save_batch(items, name, out)
    }
    fn load(name: &str, state: &PolicyState) -> Option<Vec<Self>> {
        load_rows(name, state)?.into_iter().map(|row| row.try_into().ok()).collect()
    }
}

/// `[n, len]`; all of the same length.
impl Batchable for Vec<f32> {
    type Batch = Tensor;
    fn batch(items: &[&Self], device: &Device) -> Tensor {
        rows(items.iter().map(|i| i.as_slice()), items.len(), device)
    }
    fn save(items: &[&Self], name: &str, out: &mut PolicyState) -> bool {
        save_batch(items, name, out)
    }
    fn load(name: &str, state: &PolicyState) -> Option<Vec<Self>> {
        load_rows(name, state)
    }
}

/// A discrete action: `[n]`, in `I32`.
impl Batchable for usize {
    type Batch = Tensor;
    fn batch(items: &[&Self], device: &Device) -> Tensor {
        let data = items
            .iter()
            .map(|&&i| i32::try_from(i).expect("an action that fits in I32"));
        Tensor::from_i32(data.collect(), &[items.len()], device)
    }
    fn save(items: &[&Self], name: &str, out: &mut PolicyState) -> bool {
        save_batch(items, name, out)
    }
    fn load(name: &str, state: &PolicyState) -> Option<Vec<Self>> {
        let t = state.get(name).filter(|t| t.rank() == 1 && t.dtype() == DType::I32)?;
        t.to_vec_i32().into_iter().map(|a| a.try_into().ok()).collect()
    }
}

/// `[n, ..]`, stacked on `device`. Those of a checkpoint come back in the memory of the host.
impl Batchable for Tensor {
    type Batch = Tensor;
    fn batch(items: &[&Self], device: &Device) -> Tensor {
        let moved: Vec<Tensor> = items.iter().map(|t| t.detach().to_device(device)).collect();
        Tensor::stack(&moved.iter().collect::<Vec<_>>(), 0)
    }
    fn save(items: &[&Self], name: &str, out: &mut PolicyState) -> bool {
        save_batch(items, name, out)
    }
    fn load(name: &str, state: &PolicyState) -> Option<Vec<Self>> {
        let t = state.get(name).filter(|t| t.rank() > 0)?;
        // Copies, or a single one would keep the whole memory alive.
        let row = |i| t.index_select(0, &[i as u32]).reshape(&t.shape()[1..]);
        Some(no_grad(|| (0..t.shape()[0]).map(row).collect()))
    }
}

impl<A: Batchable, B: Batchable> Batchable for (A, B) {
    type Batch = (A::Batch, B::Batch);
    fn batch(items: &[&Self], device: &Device) -> Self::Batch {
        let a: Vec<&A> = items.iter().map(|i| &i.0).collect();
        let b: Vec<&B> = items.iter().map(|i| &i.1).collect();
        (A::batch(&a, device), B::batch(&b, device))
    }
    fn save(items: &[&Self], name: &str, out: &mut PolicyState) -> bool {
        let a: Vec<&A> = items.iter().map(|i| &i.0).collect();
        let b: Vec<&B> = items.iter().map(|i| &i.1).collect();
        A::save(&a, &format!("{name}.0"), out) && B::save(&b, &format!("{name}.1"), out)
    }
    fn load(name: &str, state: &PolicyState) -> Option<Vec<Self>> {
        let a = A::load(&format!("{name}.0"), state)?;
        let b = B::load(&format!("{name}.1"), state)?;
        (a.len() == b.len()).then(|| a.into_iter().zip(b).collect())
    }
}

/// One step: from `state`, `action` gave `reward` and led to `next_state`.
#[derive(Clone, Debug, PartialEq)]
pub struct Transition<O, A> {
    /// What the agent saw.
    pub state: O,
    /// What it saw after acting.
    pub next_state: O,
    /// What it did.
    pub action: A,
    /// What it got for it.
    pub reward: f32,
    /// Nothing comes after `next_state`. A cut by length is not one: see
    /// [`StepResult::truncated`](crate::StepResult::truncated).
    pub done: bool,
}

/// Several transitions as tensors.
pub struct TransitionBatch<O: Batchable, A: Batchable> {
    /// What the agent saw.
    pub states: O::Batch,
    /// What it saw after acting.
    pub next_states: O::Batch,
    /// What it did.
    pub actions: A::Batch,
    /// `[n]`.
    pub rewards: Tensor,
    /// `[n]`: 1 where [`Transition::done`], 0 elsewhere.
    pub dones: Tensor,
    /// `[n]`: how much the error of each counts, from a memory with a [`Priority`]. All the same without them.
    pub weights: Option<Tensor>,
    /// Where each is in the memory it was drawn from, for [`TransitionBuffer::set_errors`]; empty if from none.
    pub rows: Vec<usize>,
    /// How many transitions there are.
    pub len: usize,
}

impl<O: Batchable, A: Batchable> TransitionBatch<O, A> {
    /// The batch of `transitions` on `device`.
    pub fn new(transitions: &[&Transition<O, A>], device: &Device) -> Self {
        let n = transitions.len();
        let states: Vec<&O> = transitions.iter().map(|t| &t.state).collect();
        let next: Vec<&O> = transitions.iter().map(|t| &t.next_state).collect();
        let actions: Vec<&A> = transitions.iter().map(|t| &t.action).collect();
        let rewards = transitions.iter().map(|t| t.reward).collect();
        let dones = transitions.iter().map(|t| f32::from(u8::from(t.done)));
        TransitionBatch {
            states: O::batch(&states, device),
            next_states: O::batch(&next, device),
            actions: A::batch(&actions, device),
            rewards: Tensor::from_vec(rewards, &[n], device),
            dones: Tensor::from_vec(dones.collect(), &[n], device),
            weights: None,
            rows: Vec::new(),
            len: n,
        }
    }
}

/// Draws more often the transitions whose value was predicted worse (prioritized experience replay, Schaul et al. 2015,
/// in proportion to the error). Their errors then count less, for the mean to tend to that of drawing them evenly.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Priority {
    /// How much the errors count when drawing: the probability goes with `(|error| + epsilon)^alpha`. 0 draws evenly.
    pub alpha: f64,
    /// How much of the uneven drawing the weights undo at the start, from 0, nothing, to 1, all.
    pub beta: f64,
    /// Transitions added until `beta` has grown to 1, in a straight line.
    pub beta_steps: usize,
    /// Added to the errors, for those of 0 to be drawn again.
    pub epsilon: f64,
}

impl Default for Priority {
    /// The numbers of the paper for its proportional variant.
    fn default() -> Priority {
        Priority { alpha: 0.6, beta: 0.4, beta_steps: 100_000, epsilon: 1e-6 }
    }
}

/// The priorities as the leaves of two trees, of the sums and of the smallest.
#[derive(Clone, Debug)]
struct Tree {
    config: Priority,
    /// Of 1 to `leaves`, the nodes, each with its children at twice its number; and from there the leaves.
    nodes: Vec<(f64, f64)>,
    /// The largest priority so far, which new transitions get to be drawn at least once.
    largest: f64,
    /// Transitions added so far.
    added: usize,
}

impl Tree {
    fn new(config: Priority, capacity: usize) -> Tree {
        let positive = |v: f64| v.is_finite() && v >= 0.0;
        assert!(
            positive(config.alpha) && positive(config.epsilon) && (0.0..=1.0).contains(&config.beta),
            "wrong priorities: {config:?}"
        );
        let nodes = vec![(0.0, f64::INFINITY); 2 * capacity.next_power_of_two()];
        Tree { config, nodes, largest: 1.0, added: 0 }
    }

    fn leaves(&self) -> usize {
        self.nodes.len() / 2
    }

    fn set(&mut self, row: usize, priority: f64) {
        let mut at = row + self.leaves();
        self.nodes[at] = (priority, priority);
        while at > 1 {
            at /= 2;
            let (a, b) = (self.nodes[2 * at], self.nodes[2 * at + 1]);
            self.nodes[at] = (a.0 + b.0, a.1.min(b.1));
        }
    }

    fn get(&self, row: usize) -> f64 {
        self.nodes[row + self.leaves()].0
    }

    /// The first whose priority, added to those before, goes over `sum`.
    fn find(&self, mut sum: f64) -> usize {
        let mut at = 1;
        while at < self.leaves() {
            at *= 2;
            // Rounding may leave a sum past the last one.
            if sum >= self.nodes[at].0 && self.nodes[at + 1].0 > 0.0 {
                sum -= self.nodes[at].0;
                at += 1;
            }
        }
        at - self.leaves()
    }

    fn beta(&self) -> f64 {
        let part = self.added as f64 / self.config.beta_steps.max(1) as f64;
        self.config.beta + (1.0 - self.config.beta) * part.min(1.0)
    }
}

/// The last `capacity` transitions, from which batches are drawn with repetition: uniformly, or by a [`Priority`].
#[derive(Clone, Debug)]
pub struct TransitionBuffer<O, A> {
    items: Vec<Transition<O, A>>,
    capacity: usize,
    /// Where the next one goes once it is full.
    head: usize,
    priorities: Option<Tree>,
}

impl<O: Batchable, A: Batchable> TransitionBuffer<O, A> {
    /// Without transitions. Once it has `capacity`, each new one replaces the oldest.
    pub fn new(capacity: usize) -> Self {
        assert!(capacity > 0, "a memory of no transitions");
        TransitionBuffer {
            items: Vec::new(),
            capacity,
            head: 0,
            priorities: None,
        }
    }

    /// [`TransitionBuffer::new`] that draws by the errors that [`TransitionBuffer::set_errors`] tells. Panics if a number
    /// of `priority` is negative or not finite, or its `beta` is over 1.
    pub fn prioritized(capacity: usize, priority: Priority) -> Self {
        let mut buffer = Self::new(capacity);
        buffer.priorities = Some(Tree::new(priority, capacity));
        buffer
    }

    /// Adds a transition, over the oldest one if it is full.
    pub fn push(&mut self, transition: Transition<O, A>) {
        let row = if self.items.len() < self.capacity {
            self.items.push(transition);
            self.items.len() - 1
        } else {
            let row = self.head;
            self.items[row] = transition;
            self.head = (row + 1) % self.capacity;
            row
        };
        if let Some(tree) = &mut self.priorities {
            tree.set(row, tree.largest);
            tree.added += 1;
        }
    }

    /// How many transitions it has.
    pub fn len(&self) -> usize {
        self.items.len()
    }

    /// Whether it has no transitions.
    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }

    /// How many transitions fit.
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// What it holds, the oldest first.
    pub fn iter(&self) -> impl Iterator<Item = &Transition<O, A>> {
        let (new, old) = self.items.split_at(self.head);
        old.iter().chain(new)
    }

    /// `count` transitions drawn at random. With priorities, one from each of `count` equal parts of their sum, and with
    /// the weights `(p / smallest p)^-beta`, of which that of the least likely transition of the memory is 1.
    pub fn sample(&self, count: usize, rng: &mut Rng, device: &Device) -> TransitionBatch<O, A> {
        assert!(!self.items.is_empty(), "sampling an empty memory");
        assert!(count > 0, "a batch of no transitions");
        let rows: Vec<usize> = match &self.priorities {
            None => (0..count).map(|_| rng.below(self.items.len())).collect(),
            Some(tree) => {
                let part = tree.nodes[1].0 / count as f64;
                (0..count).map(|i| tree.find((i as f64 + rng.uniform() as f64) * part)).collect()
            }
        };
        let drawn: Vec<&Transition<O, A>> = rows.iter().map(|&i| &self.items[i]).collect();
        let mut batch = TransitionBatch::new(&drawn, device);
        batch.weights = self.priorities.as_ref().map(|tree| {
            let (smallest, beta) = (tree.nodes[1].1, tree.beta());
            let weight = |&row: &usize| (tree.get(row) / smallest).powf(-beta) as f32;
            Tensor::from_vec(rows.iter().map(weight).collect(), &[count], device)
        });
        batch.rows = rows;
        batch
    }

    /// Tells the errors of the transitions at `rows` of the last batch, before adding others. Without priorities it does
    /// nothing. Panics if one is not finite: a network that no longer gives numbers would spoil the memory.
    pub fn set_errors(&mut self, rows: &[usize], errors: &[f64]) {
        assert_eq!(rows.len(), errors.len(), "an error for each transition");
        let Some(tree) = &mut self.priorities else { return };
        for (&row, &error) in rows.iter().zip(errors) {
            assert!(error.is_finite(), "the error of a transition is {error}");
            assert!(row < self.items.len(), "transition {row} of {}", self.items.len());
            // One of 0 could never be drawn again, and its weight would have no limit.
            let priority = (error.abs() + tree.config.epsilon).powf(tree.config.alpha).max(f64::MIN_POSITIVE);
            tree.largest = tree.largest.max(priority);
            tree.set(row, priority);
        }
    }

    /// Everything it holds as tensors, with their priorities, or `None` if its observations or its actions do not say how
    /// they are saved: [`Batchable::save`].
    pub fn save(&self) -> Option<PolicyState> {
        let all: Vec<&Transition<O, A>> = self.iter().collect();
        let mut out = PolicyState::new();
        if all.is_empty() {
            return Some(out);
        }
        let (n, cpu) = (all.len(), Device::cpu());
        let states: Vec<&O> = all.iter().map(|t| &t.state).collect();
        let next: Vec<&O> = all.iter().map(|t| &t.next_state).collect();
        let actions: Vec<&A> = all.iter().map(|t| &t.action).collect();
        let whole = O::save(&states, "states", &mut out)
            && O::save(&next, "next_states", &mut out)
            && A::save(&actions, "actions", &mut out);
        if !whole {
            return None;
        }
        let rewards = all.iter().map(|t| t.reward).collect();
        let dones = all.iter().map(|t| i32::from(t.done)).collect();
        out.insert("rewards".into(), Tensor::from_vec(rewards, &[n], &cpu));
        out.insert("dones".into(), Tensor::from_i32(dones, &[n], &cpu));
        if let Some(tree) = &self.priorities {
            let priorities = (0..n).map(|i| tree.get((self.head + i) % n)).collect();
            out.insert("priorities".into(), Tensor::from_f64(priorities, &[n], &cpu));
            let numbers = vec![tree.largest, tree.added as f64];
            out.insert("largest_and_added".into(), Tensor::from_f64(numbers, &[2], &cpu));
        }
        Some(out)
    }

    /// Replaces what it holds with what [`TransitionBuffer::save`] gave: the newest that fit. Those saved without
    /// priorities get that of a new one. On an error nothing changes.
    pub fn load(&mut self, state: &PolicyState) -> forja::Result<()> {
        let wrong = |what: &str| forja::Error::Format(format!("the saved memory has no {what}, or of another kind"));
        let mut new = match &self.priorities {
            Some(tree) => Self::prioritized(self.capacity, tree.config),
            None => Self::new(self.capacity),
        };
        if state.is_empty() {
            *self = new;
            return Ok(());
        }
        let states = O::load("states", state).ok_or_else(|| wrong("states"))?;
        let n = states.len();
        let next = O::load("next_states", state).filter(|v| v.len() == n).ok_or_else(|| wrong("next states"))?;
        let actions = A::load("actions", state).filter(|v| v.len() == n).ok_or_else(|| wrong("actions"))?;
        let numbers = |name: &str, n: usize| state.get(name).filter(|t| t.shape() == [n]).map(Tensor::to_vec_f64);
        let rewards = numbers("rewards", n).ok_or_else(|| wrong("rewards"))?;
        let dones = numbers("dones", n).ok_or_else(|| wrong("ends"))?;
        let skip = n.saturating_sub(self.capacity);
        for (i, ((state, next_state), action)) in states.into_iter().zip(next).zip(actions).enumerate().skip(skip) {
            let (reward, done) = (rewards[i] as f32, dones[i] != 0.0);
            new.push(Transition { state, next_state, action, reward, done });
        }
        if let (Some(tree), Some(priorities)) = (&mut new.priorities, numbers("priorities", n)) {
            let good = |p: &f64| p.is_finite() && *p > 0.0;
            let numbers = numbers("largest_and_added", 2).filter(|v| good(&v[0]) && v[1] >= 0.0);
            let numbers = numbers.filter(|_| priorities.iter().all(good)).ok_or_else(|| wrong("priorities"))?;
            priorities[skip..].iter().enumerate().for_each(|(row, &p)| tree.set(row, p));
            (tree.largest, tree.added) = (numbers[0], numbers[1] as usize);
        }
        *self = new;
        Ok(())
    }
}
