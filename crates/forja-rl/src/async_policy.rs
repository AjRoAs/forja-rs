//! A policy on a thread of its own, shared by the threads that run environments.

use crate::{ActionContext, Policy, PolicyState};
use forja::{Device, Tensor, no_grad};
use std::sync::mpsc::{Receiver, RecvTimeoutError, Sender, channel};
use std::thread;
use std::time::Duration;

/// How long a request waits for others to share its pass.
const LINGER: Duration = Duration::from_micros(200);

const GONE: &str = "the inference thread failed; its own panic says why";

enum Message<P: Policy> {
    Act {
        observations: Vec<P::Observation>,
        deterministic: bool,
        reply: Sender<Vec<ActionContext<P::Action, P::Context>>>,
    },
    Forward {
        observations: Vec<P::Observation>,
        reply: Sender<Tensor>,
    },
    Update(PolicyState),
    State(Sender<PolicyState>),
    ToDevice(Device),
    Resume(usize),
}

/// A handle to a policy that lives on an inference thread. Requests that arrive together are served
/// in one pass (autobatching), up to a number of observations. Clones share the thread, which ends
/// with the last of them.
///
/// A request never waits for a given number of others, only a fraction of a millisecond, so there
/// is nothing to tell about how many agents there are.
pub struct AsyncPolicy<P: Policy> {
    sender: Sender<Message<P>>,
}

impl<P: Policy> Clone for AsyncPolicy<P> {
    fn clone(&self) -> Self {
        AsyncPolicy {
            sender: self.sender.clone(),
        }
    }
}

impl<P: Policy> AsyncPolicy<P> {
    /// Serves `policy`, gathering up to `autobatch` observations in a pass.
    pub fn new(autobatch: usize, policy: P) -> AsyncPolicy<P> {
        let (sender, receiver) = channel();
        thread::Builder::new()
            .name("forja-inference".into())
            .spawn(move || serve(policy, receiver, autobatch.max(1)))
            .expect("cannot start a thread");
        AsyncPolicy { sender }
    }

    fn send(&self, message: Message<P>) {
        assert!(self.sender.send(message).is_ok(), "{GONE}");
    }

    fn ask<T>(&self, message: impl FnOnce(Sender<T>) -> Message<P>) -> T {
        let (reply, answer) = channel();
        self.send(message(reply));
        answer.recv().expect(GONE)
    }
}

impl<P: Policy> Policy for AsyncPolicy<P> {
    type Observation = P::Observation;
    type Action = P::Action;
    type Context = P::Context;

    fn forward(&mut self, observations: &[P::Observation]) -> Tensor {
        let observations = observations.to_vec();
        self.ask(|reply| Message::Forward {
            observations,
            reply,
        })
    }

    fn act(
        &mut self,
        observations: &[P::Observation],
        deterministic: bool,
    ) -> Vec<ActionContext<P::Action, P::Context>> {
        let observations = observations.to_vec();
        self.ask(|reply| Message::Act {
            observations,
            deterministic,
            reply,
        })
    }

    fn update(&mut self, state: PolicyState) {
        self.send(Message::Update(state));
    }

    fn state(&self) -> PolicyState {
        self.ask(Message::State)
    }

    fn to_device(&mut self, device: &Device) {
        self.send(Message::ToDevice(device.clone()));
    }

    fn resume(&mut self, steps: usize) {
        self.send(Message::Resume(steps));
    }
}

/// A request that can share a pass with others of its kind.
struct Waiting<O, T> {
    observations: Vec<O>,
    reply: Sender<T>,
}

fn serve<P: Policy>(mut policy: P, receiver: Receiver<Message<P>>, autobatch: usize) {
    let mut held = None;
    loop {
        let message = match held.take() {
            Some(message) => message,
            None => match receiver.recv() {
                Ok(message) => message,
                Err(_) => return,
            },
        };
        // Whatever changes the policy goes in the order it was sent, between passes.
        match message {
            Message::Update(state) => policy.update(state),
            Message::State(reply) => drop(reply.send(policy.state())),
            Message::ToDevice(device) => policy.to_device(&device),
            Message::Resume(steps) => policy.resume(steps),
            Message::Act {
                observations,
                deterministic,
                reply,
            } => {
                let first = Waiting {
                    observations,
                    reply,
                };
                let (waiting, next) =
                    gather(first, &receiver, autobatch, |message| match message {
                        Message::Act {
                            observations,
                            deterministic: d,
                            reply,
                        } if d == deterministic => Ok(Waiting {
                            observations,
                            reply,
                        }),
                        other => Err(other),
                    });
                held = next;
                let (all, parts) = join(waiting);
                let mut actions = no_grad(|| policy.act(&all, deterministic)).into_iter();
                for (count, reply) in parts {
                    // A client that left has no use for it.
                    let _ = reply.send(actions.by_ref().take(count).collect());
                }
            }
            Message::Forward {
                observations,
                reply,
            } => {
                let first = Waiting {
                    observations,
                    reply,
                };
                let (waiting, next) =
                    gather(first, &receiver, autobatch, |message| match message {
                        Message::Forward {
                            observations,
                            reply,
                        } => Ok(Waiting {
                            observations,
                            reply,
                        }),
                        other => Err(other),
                    });
                held = next;
                let (all, parts) = join(waiting);
                let out = no_grad(|| policy.forward(&all));
                let mut start = 0;
                for (count, reply) in parts {
                    let _ = reply.send(out.narrow(0, start, count));
                    start += count;
                }
            }
        }
    }
}

/// The requests of one kind that arrive in time, and the first message of another kind, if one did.
fn gather<O, T, M>(
    first: Waiting<O, T>,
    receiver: &Receiver<M>,
    autobatch: usize,
    same: impl Fn(M) -> Result<Waiting<O, T>, M>,
) -> (Vec<Waiting<O, T>>, Option<M>) {
    let mut count = first.observations.len();
    let mut waiting = vec![first];
    while count < autobatch {
        let message = match receiver.recv_timeout(LINGER) {
            Ok(message) => message,
            Err(RecvTimeoutError::Timeout | RecvTimeoutError::Disconnected) => break,
        };
        match same(message) {
            Ok(request) => {
                count += request.observations.len();
                waiting.push(request);
            }
            Err(other) => return (waiting, Some(other)),
        }
    }
    (waiting, None)
}

/// How many observations each request had, and where to answer it.
type Parts<T> = Vec<(usize, Sender<T>)>;

fn join<O, T>(waiting: Vec<Waiting<O, T>>) -> (Vec<O>, Parts<T>) {
    let mut all = Vec::new();
    let mut parts = Vec::with_capacity(waiting.len());
    for request in waiting {
        parts.push((request.observations.len(), request.reply));
        all.extend(request.observations);
    }
    (all, parts)
}
