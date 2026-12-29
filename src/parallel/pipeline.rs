//! A model cut by layers over several devices, with all of them working at once.

use super::stage;
use crate::tensor::inherit_modes;
use crate::{Device, Grads, Tensor, no_grad};
use std::any::Any;
use std::collections::VecDeque;
use std::panic::resume_unwind;
use std::sync::mpsc::{Receiver, Sender, channel};
use std::thread::ScopedJoinHandle;

/// In which order each part of a [`Pipeline`] trains on the pieces of a batch.
///
/// With `p` parts and `m` pieces both leave each part idle for the same `(p - 1) / (m + p - 1)` of
/// a step, if copies cost nothing.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Order {
    /// Every forward pass, and then every backward one (GPipe). A part keeps the activations of all
    /// the pieces.
    ForwardFirst,
    /// Each part runs ahead only to feed those after it, and then alternates (1F1B): it keeps those
    /// of as many pieces as parts there are from it to the end, however many pieces there are.
    #[default]
    Alternate,
}

/// What a part does next with a piece of the batch, by its number.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pass {
    /// Computes its output.
    Forward(usize),
    /// Computes its gradients.
    Backward(usize),
}

impl Order {
    /// The passes of part `part` of `parts` over `pieces` pieces.
    pub fn passes(self, part: usize, parts: usize, pieces: usize) -> Vec<Pass> {
        let ahead = match self {
            Order::ForwardFirst => pieces,
            Order::Alternate => (parts - part).min(pieces),
        };
        let mut out: Vec<Pass> = (0..ahead).map(Pass::Forward).collect();
        for i in 0..pieces {
            out.push(Pass::Backward(i));
            if ahead + i < pieces {
                out.push(Pass::Forward(ahead + i));
            }
        }
        out
    }
}

type Run<'a> = Box<dyn Fn(&[Tensor]) -> Vec<Tensor> + Send + Sync + 'a>;

/// A model as a run of parts, each with its layers on one device and in a thread of its own, so
/// that one works on a piece of the batch while the next works on the piece before. For a model
/// that does not fit in one device; if it does, [`DataParallel`](super::DataParallel) is faster.
///
/// ```
/// use forja::nn::{Linear, Module};
/// use forja::parallel::{Order, Pipeline};
/// use forja::{Device, Rng, Tensor, optim::Sgd};
/// let (first, second) = (Device::cpu(), Device::cpu()); // Usually two GPUs.
/// let mut rng = Rng::new(0);
/// let (a, b) = (Linear::new(4, 8, true, &mut rng, &first), Linear::new(8, 1, true, &mut rng, &second));
/// let model = Pipeline::new()
///     .then(&first, |x| vec![a.forward(&x[0]).relu()])
///     .then(&second, |x| vec![b.forward(&x[0])]);
/// let params = [a.params(), b.params()].concat(); // With unique names, for a checkpoint.
/// let mut optimizer = Sgd::new(params, 0.1, 0.0);
///
/// // A batch of 8 in 4 pieces of 2.
/// let x = Tensor::randn(&[8, 4], &mut rng, &first);
/// let pieces: Vec<_> = x.chunk(4, 0).into_iter().map(|x| (vec![x], 2)).collect();
/// let (loss, grads) = model.backward(Order::Alternate, pieces, |_, y| y[0].square().mean());
/// optimizer.step(&grads);
/// ```
///
/// Layers may also be on several devices without this: with [`Tensor::to_device`] between them, any
/// model trains, one device at a time. [`Placement`](crate::placement::Placement) says where each
/// block goes.
#[derive(Default)]
pub struct Pipeline<'a> {
    parts: Vec<(Device, Run<'a>)>,
}

impl<'a> Pipeline<'a> {
    /// Without parts, to add them in order.
    pub fn new() -> Pipeline<'a> {
        Pipeline { parts: Vec::new() }
    }

    /// Adds a part, whose layers are on `device`. `f` gets what the part before returns, already
    /// there: one tensor or more, such as a state and a mask. Gradients go through those of
    /// floats.
    pub fn then(
        mut self,
        device: &Device,
        f: impl Fn(&[Tensor]) -> Vec<Tensor> + Send + Sync + 'a,
    ) -> Self {
        self.parts.push((device.clone(), Box::new(f)));
        self
    }

    /// How many parts it has.
    pub fn len(&self) -> usize {
        self.parts.len()
    }
    /// Whether it has no parts.
    pub fn is_empty(&self) -> bool {
        self.parts.is_empty()
    }

    /// The model on one input, one part after another. Gradients cross the devices.
    pub fn forward(&self, input: &[Tensor]) -> Vec<Tensor> {
        self.parts
            .iter()
            .fold(input.to_vec(), |x, (device, f)| f(&moved(&x, device)))
    }

    /// The model on many inputs without gradients, with all the parts at work. The results are in
    /// order.
    pub fn run(
        &self,
        inputs: impl IntoIterator<Item = Vec<Tensor>, IntoIter: Send>,
    ) -> Vec<Vec<Tensor>> {
        no_grad(|| {
            std::thread::scope(|s| {
                let mut signal: Box<dyn Iterator<Item = Vec<Tensor>> + Send + '_> =
                    Box::new(inputs.into_iter());
                for (i, (device, f)) in self.parts.iter().enumerate() {
                    // Copying to the next device is work of this one, which waits for its results.
                    let next = self.parts.get(i + 1).map(|p| &p.0);
                    let work = move |x: Vec<Tensor>| {
                        let y = f(&moved(&x, device));
                        next.map_or(y.clone(), |next| moved(&y, next))
                    };
                    signal = Box::new(stage(s, signal, work));
                }
                signal.collect()
            })
        })
    }

    /// The gradients of a batch cut into pieces: the inputs of each, and how many samples its loss
    /// is a mean over. `loss` gets the number of a piece and what the last part returns for it, and
    /// gives that mean. Returns the mean over the whole batch, on the last device, and its
    /// gradients, each on the device of its parameter: the same as with the batch in one piece,
    /// except for what depends on the batch, such as `BatchNorm`.
    pub fn backward(
        &self,
        order: Order,
        pieces: Vec<(Vec<Tensor>, usize)>,
        loss: impl Fn(usize, &[Tensor]) -> Tensor + Sync,
    ) -> (Tensor, Grads) {
        assert!(!self.parts.is_empty(), "a pipeline without parts");
        let total: usize = pieces.iter().map(|p| p.1).sum();
        assert!(total > 0, "a pipeline needs samples");
        let shares: Vec<f32> = pieces.iter().map(|p| p.1 as f32 / total as f32).collect();
        let mut inputs: Vec<Vec<Tensor>> = pieces.into_iter().map(|p| p.0).collect();
        let sum = |losses: Vec<Tensor>| {
            no_grad(|| losses.into_iter().reduce(|a, b| &a + &b)).expect("a piece")
        };
        // One device has nothing to overlap, and a browser has no threads.
        let one = self.parts.iter().all(|p| p.0 == self.parts[0].0);
        if one || cfg!(target_arch = "wasm32") {
            let (mut grads, mut losses) = (Grads::new(), Vec::new());
            for (i, x) in inputs.iter().enumerate() {
                let x: Vec<Tensor> = x.iter().map(Tensor::detach).collect();
                let l = &loss(i, &self.forward(&x)) * shares[i];
                grads.add(&l.backward());
                losses.push(l.detach());
            }
            return (sum(losses), grads);
        }
        let count = self.parts.len();
        let (loss, shares) = (&loss, &shares[..]);
        let results = std::thread::scope(|s| {
            let mut threads = Vec::with_capacity(count);
            let mut before: Option<Link> = None;
            for (i, (device, f)) in self.parts.iter().enumerate() {
                let passes = order.passes(i, count, shares.len());
                let (after, link) = match self.parts.get(i + 1) {
                    Some((next, _)) => {
                        let (there, back) = (channel(), channel());
                        let after = Link {
                            to: there.0,
                            from: back.1,
                            device: next.clone(),
                        };
                        (
                            Some(after),
                            Some(Link {
                                to: back.0,
                                from: there.1,
                                device: device.clone(),
                            }),
                        )
                    }
                    None => (None, None),
                };
                let inputs = if i == 0 {
                    std::mem::take(&mut inputs)
                } else {
                    Vec::new()
                };
                let worker = Worker {
                    device,
                    f,
                    before: before.take(),
                    after,
                    inputs,
                    loss,
                    shares,
                };
                before = link;
                let modes = inherit_modes();
                threads.push(s.spawn(move || {
                    modes();
                    worker.run(&passes)
                }));
            }
            join(threads)
        });
        let mut grads = Grads::new();
        let mut losses = Vec::new();
        for (own, l) in results {
            grads.add(&own);
            losses.extend(l);
        }
        (sum(losses), grads)
    }
}

fn moved(x: &[Tensor], device: &Device) -> Vec<Tensor> {
    x.iter().map(|x| x.to_device(device)).collect()
}

/// How a part ends when the one that it waits for has failed.
struct Stopped;

/// The results of all, or the panic that stopped them.
fn join<T>(threads: Vec<ScopedJoinHandle<'_, T>>) -> Vec<T> {
    let (mut out, mut panic) = (Vec::new(), None::<Box<dyn Any + Send>>);
    for t in threads {
        match t.join() {
            Ok(v) => out.push(v),
            Err(e) if panic.as_ref().is_none_or(|p| p.is::<Stopped>()) => panic = Some(e),
            Err(_) => {}
        }
    }
    match panic {
        Some(e) => resume_unwind(e),
        None => out,
    }
}

/// The end of a part that touches a neighbour: values go one way and their gradients the other.
/// Without a limit, since a part that waited to send could block the order; that is what bounds how
/// many wait.
struct Link {
    to: Sender<Vec<Option<Tensor>>>,
    from: Receiver<Vec<Option<Tensor>>>,
    /// Of the neighbour. Who sends also copies, right after computing.
    device: Device,
}

impl Link {
    fn send(&self, values: impl Iterator<Item = Option<Tensor>>) {
        let there = values.map(|v| v.map(|v| no_grad(|| v.to_device(&self.device))));
        // Nobody receives if the neighbour has failed, and then its panic is what counts.
        let _ = self.to.send(there.collect());
    }
    fn receive(&self) -> Vec<Option<Tensor>> {
        self.from
            .recv()
            .unwrap_or_else(|_| resume_unwind(Box::new(Stopped)))
    }
}

/// One part during a step.
struct Worker<'s, 'a, L> {
    device: &'s Device,
    f: &'s Run<'a>,
    before: Option<Link>,
    after: Option<Link>,
    /// For the first part.
    inputs: Vec<Vec<Tensor>>,
    loss: &'s L,
    shares: &'s [f32],
}

impl<L: Fn(usize, &[Tensor]) -> Tensor> Worker<'_, '_, L> {
    /// The gradients of its parameters, and for the last part the loss of each piece by its share.
    fn run(mut self, passes: &[Pass]) -> (Grads, Vec<Tensor>) {
        let (mut grads, mut losses) = (Grads::new(), Vec::new());
        // The inputs and outputs of the pieces that wait for their backward pass.
        let mut waiting: VecDeque<(Vec<Tensor>, Vec<Tensor>)> = VecDeque::new();
        for pass in passes {
            match *pass {
                Pass::Forward(i) => {
                    let x: Vec<Tensor> = match &self.before {
                        // As leaves, to know their gradients.
                        Some(before) => {
                            let leaf = |x: Tensor| {
                                if x.dtype().is_float() {
                                    x.requires_grad()
                                } else {
                                    x
                                }
                            };
                            before.receive().into_iter().flatten().map(leaf).collect()
                        }
                        None => {
                            let own = std::mem::take(&mut self.inputs[i]);
                            own.iter()
                                .map(|x| x.detach().to_device(self.device))
                                .collect()
                        }
                    };
                    let y = (self.f)(&x);
                    let y = match &self.after {
                        Some(after) => {
                            after.send(y.iter().map(|y| Some(y.detach())));
                            y
                        }
                        None => {
                            let loss = &(self.loss)(i, &y) * self.shares[i];
                            losses.push(loss.detach());
                            vec![loss]
                        }
                    };
                    waiting.push_back((x, y));
                }
                Pass::Backward(_) => {
                    let (x, y) = waiting
                        .pop_front()
                        .expect("a forward pass before each backward one");
                    let given = match &self.after {
                        Some(after) => after.receive(),
                        None => vec![Some(Tensor::ones(y[0].shape(), y[0].device()))],
                    };
                    let pairs = y
                        .iter()
                        .zip(&given)
                        .filter_map(|(y, g)| Some((y, g.as_ref()?)));
                    let mut own = Tensor::backward_all(&pairs.collect::<Vec<_>>());
                    let back: Vec<Option<Tensor>> = x.iter().map(|x| own.remove(x)).collect();
                    if let Some(before) = &self.before {
                        before.send(back.into_iter());
                    }
                    grads.add(&own);
                }
            }
        }
        (grads, losses)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_order_runs_each_piece_once_and_keeps_few() {
        for (parts, pieces) in (1..=5).flat_map(|p| (1..=9).map(move |m| (p, m))) {
            for order in [Order::ForwardFirst, Order::Alternate] {
                for part in 0..parts {
                    let passes = order.passes(part, parts, pieces);
                    assert_eq!(passes.len(), 2 * pieces);
                    let (mut kept, mut most) = (0usize, 0);
                    let (mut next, mut back) = (0, 0);
                    for p in passes {
                        match p {
                            Pass::Forward(i) => {
                                assert_eq!(i, next);
                                (next, kept) = (next + 1, kept + 1);
                            }
                            Pass::Backward(i) => {
                                assert_eq!(i, back);
                                (back, kept) = (back + 1, kept.checked_sub(1).unwrap());
                            }
                        }
                        most = most.max(kept);
                    }
                    let want = if order == Order::Alternate {
                        (parts - part).min(pieces)
                    } else {
                        pieces
                    };
                    assert_eq!(
                        most, want,
                        "{order:?}, part {part} of {parts}, {pieces} pieces"
                    );
                }
            }
        }
    }
}
