//! The memory of past transitions.

use forja::{Device, Rng, Tensor};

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
}

/// `[n, len]`; all of the same length.
impl Batchable for Vec<f32> {
    type Batch = Tensor;
    fn batch(items: &[&Self], device: &Device) -> Tensor {
        rows(items.iter().map(|i| i.as_slice()), items.len(), device)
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
}

/// `[n, ..]`, stacked on `device`.
impl Batchable for Tensor {
    type Batch = Tensor;
    fn batch(items: &[&Self], device: &Device) -> Tensor {
        let moved: Vec<Tensor> = items.iter().map(|t| t.detach().to_device(device)).collect();
        Tensor::stack(&moved.iter().collect::<Vec<_>>(), 0)
    }
}

impl<A: Batchable, B: Batchable> Batchable for (A, B) {
    type Batch = (A::Batch, B::Batch);
    fn batch(items: &[&Self], device: &Device) -> Self::Batch {
        let a: Vec<&A> = items.iter().map(|i| &i.0).collect();
        let b: Vec<&B> = items.iter().map(|i| &i.1).collect();
        (A::batch(&a, device), B::batch(&b, device))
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
            len: n,
        }
    }
}

/// The last `capacity` transitions, from which batches are drawn uniformly, with repetition.
#[derive(Clone, Debug)]
pub struct TransitionBuffer<O, A> {
    items: Vec<Transition<O, A>>,
    capacity: usize,
    /// Where the next one goes once it is full.
    head: usize,
}

impl<O: Batchable, A: Batchable> TransitionBuffer<O, A> {
    /// Without transitions. Once it has `capacity`, each new one replaces the oldest.
    pub fn new(capacity: usize) -> Self {
        assert!(capacity > 0, "a memory of no transitions");
        TransitionBuffer {
            items: Vec::new(),
            capacity,
            head: 0,
        }
    }

    /// Adds a transition, over the oldest one if it is full.
    pub fn push(&mut self, transition: Transition<O, A>) {
        if self.items.len() < self.capacity {
            self.items.push(transition);
        } else {
            self.items[self.head] = transition;
            self.head = (self.head + 1) % self.capacity;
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

    /// `count` transitions drawn at random.
    pub fn sample(&self, count: usize, rng: &mut Rng, device: &Device) -> TransitionBatch<O, A> {
        assert!(!self.items.is_empty(), "sampling an empty memory");
        assert!(count > 0, "a batch of no transitions");
        let drawn: Vec<&Transition<O, A>> = (0..count)
            .map(|_| &self.items[rng.below(self.items.len())])
            .collect();
        TransitionBatch::new(&drawn, device)
    }
}
