//! Several devices at once: a pipeline of networks with [`stage`], and training with data
//! parallelism. To cut one network into parts, see [`crate::placement`].
//!
//! # Data parallelism
//!
//! Each device holds a full copy of the model and works on its own share of the batch, in a
//! thread of its own. The gradients are averaged on the first device, where the optimizer steps,
//! and [`DataParallel::sync`] copies the new weights to the others. Devices may be of different
//! kinds (a CUDA card and a Vulkan one, say): the exchange goes through the host.

use crate::nn::{Module, Param};
use crate::tensor::inherit_modes;
use crate::{Device, Grads, Tensor, no_grad};
use std::thread::Scope;

/// One step of a pipeline: runs `f` over `input` in a thread of its own and hands on the results in
/// order. While the next step works on an item, this one gets the following item ready, so the
/// networks of a program, each on its device, work at the same time.
///
/// At most one result waits for the next step, which bounds the memory. `f` should return tensors
/// that are already on the device of the next step: [`Tensor::to_device`] is also what makes this
/// thread wait for its GPU. [`no_grad`] and [`crate::autocast`] hold in the thread if they hold
/// here. A panic in `f` ends the results and reappears at the end of the scope.
///
/// In a browser, which has no threads here, every step runs when its result is asked for.
///
/// ```
/// use forja::{Device, Tensor, parallel::stage};
/// let (first, second) = (Device::cpu(), Device::cpu());
/// let sums: Vec<f32> = std::thread::scope(|s| {
///     let inputs = (1..4).map(|i| Tensor::full(i as f32, &[2], &first));
///     let encoded = stage(s, inputs, |x| (&x * 2.0).to_device(&second));
///     encoded.map(|x| x.sum().item()).collect()
/// });
/// assert_eq!(sums, [4.0, 8.0, 12.0]);
/// ```
pub fn stage<'s, T: 's, U: Send + 's>(
    scope: &'s Scope<'s, '_>,
    input: impl Iterator<Item = T> + Send + 's,
    mut f: impl FnMut(T) -> U + Send + 's,
) -> impl Iterator<Item = U> + Send + 's {
    if cfg!(target_arch = "wasm32") {
        let results: Box<dyn Iterator<Item = U> + Send + 's> = Box::new(input.map(f));
        return results;
    }
    let (send, receive) = std::sync::mpsc::sync_channel(0);
    let modes = inherit_modes();
    scope.spawn(move || {
        modes();
        for item in input {
            // Nobody wants the rest once the receiver is gone.
            if send.send(f(item)).is_err() {
                break;
            }
        }
    });
    Box::new(receive.into_iter())
}

pub struct DataParallel<M> {
    replicas: Vec<Replica<M>>,
}

struct Replica<M> {
    device: Device,
    model: M,
    params: Vec<(String, Param)>,
}

/// A model on one device, for code that takes any number of them.
impl<M: Module> From<M> for DataParallel<M> {
    fn from(model: M) -> DataParallel<M> {
        let params = model.params();
        let device = params.first().map(|(_, p)| p.get().device().clone());
        DataParallel {
            replicas: vec![Replica {
                device: device.unwrap_or_else(Device::cpu),
                model,
                params,
            }],
        }
    }
}

impl<M: Module + Sync> DataParallel<M> {
    /// Builds one copy of the model per device with `build`, then gives them all the weights of
    /// the first.
    pub fn new(devices: &[Device], build: impl Fn(&Device) -> M) -> DataParallel<M> {
        assert!(!devices.is_empty(), "DataParallel needs a device");
        let replicas = devices
            .iter()
            .map(|d| {
                let model = build(d);
                let params = model.params();
                Replica {
                    device: d.clone(),
                    model,
                    params,
                }
            })
            .collect();
        let dp = DataParallel { replicas };
        dp.sync();
        dp
    }

    /// The copy on the first device: give its parameters to the optimizer, save and evaluate it.
    pub fn model(&self) -> &M {
        &self.replicas[0].model
    }

    /// The copy on the first device, dropping the others.
    pub fn into_model(mut self) -> M {
        self.replicas.swap_remove(0).model
    }

    /// Every copy, in the order of the devices.
    pub fn models(&self) -> impl Iterator<Item = &M> {
        self.replicas.iter().map(|r| &r.model)
    }

    /// Switches every copy between training and evaluation: see [`Module::set_training`].
    pub fn set_training(&mut self, training: bool) {
        for r in &mut self.replicas {
            r.model.set_training(training);
        }
    }

    pub fn params(&self) -> Vec<(String, Param)> {
        self.replicas[0].params.clone()
    }

    pub fn devices(&self) -> Vec<Device> {
        self.replicas.iter().map(|r| r.device.clone()).collect()
    }

    /// Copies the parameters of the first copy to the others. Call it after every optimizer step,
    /// and after loading weights. Buffers kept as parameters, such as the running statistics of
    /// `BatchNorm`, are copied too: the first device's win.
    pub fn sync(&self) {
        let (first, rest) = self.replicas.split_first().unwrap();
        for r in rest {
            for ((_, from), (_, to)) in first.params.iter().zip(&r.params) {
                to.set(&from.get().to_device(&r.device));
            }
        }
    }

    /// Calls `f(i, model, device)` for every copy at once, each in its own thread, and returns the
    /// results in the order of the devices. A panic is the `Err` of its copy, and does not stop the
    /// others.
    pub fn run<T: Send>(
        &self,
        f: impl Fn(usize, &M, &Device) -> T + Sync,
    ) -> Vec<std::thread::Result<T>> {
        let run = |i: usize, r: &Replica<M>| {
            let call = std::panic::AssertUnwindSafe(|| f(i, &r.model, &r.device));
            std::panic::catch_unwind(call)
        };
        let run = &run;
        // One copy runs on the calling thread, which also saves a thread on a single device.
        std::thread::scope(|s| {
            let others: Vec<_> = (self.replicas.iter().enumerate().skip(1))
                .map(|(i, r)| s.spawn(move || run(i, r)))
                .collect();
            let first = run(0, &self.replicas[0]);
            let others = others.into_iter().map(|t| t.join().and_then(|r| r));
            std::iter::once(first).chain(others).collect()
        })
    }

    /// The gradients of [`DataParallel::params`] from those that the copies got, given as `(copy,
    /// gradients of a mean over samples, number of samples)`: their mean weighted by the numbers,
    /// on the first device. Copies may be missing. Panics if there are no samples.
    pub fn reduce(&self, parts: &[(usize, Grads, usize)]) -> Grads {
        let total: usize = parts.iter().map(|p| p.2).sum();
        assert!(total > 0, "DataParallel: empty batch");
        let device = &self.replicas[0].device;
        let mut out = Grads::new();
        no_grad(|| {
            for (i, (_, p)) in self.replicas[0].params.iter().enumerate() {
                let own = parts.iter().filter_map(|(r, grads, n)| {
                    let g = grads.get(&self.replicas[*r].params[i].1.get())?;
                    Some(share(g.to_device(device), *n, total))
                });
                if let Some(g) = own.reduce(|a, b| &a + &b) {
                    out.insert(&p.get(), g);
                }
            }
        });
        out
    }

    /// Runs `f(i, model, device)` for every copy at once, each in its own thread. `f` returns the
    /// mean loss over its share of the batch and the size of that share. The result is the mean
    /// loss over the whole batch, on the first device, and the gradients of
    /// [`DataParallel::params`]: the mean of the copies' gradients weighted by those sizes, which
    /// is what one device would compute for the whole batch.
    pub fn backward(
        &self,
        f: impl Fn(usize, &M, &Device) -> (Tensor, usize) + Sync,
    ) -> (Tensor, Grads) {
        let results = self.run(|i, model, device| {
            let (loss, count) = f(i, model, device);
            (loss.backward(), loss.detach(), count)
        });
        let (mut parts, mut losses) = (Vec::new(), Vec::new());
        for (i, r) in results.into_iter().enumerate() {
            let (grads, loss, count) = r.unwrap_or_else(|e| std::panic::resume_unwind(e));
            parts.push((i, grads, count));
            losses.push((loss, count));
        }
        let grads = self.reduce(&parts);
        let total = losses.iter().map(|l| l.1).sum();
        let device = &self.replicas[0].device;
        let losses = losses
            .into_iter()
            .map(|(l, n)| share(l.to_device(device), n, total));
        let loss = no_grad(|| losses.reduce(|a, b| &a + &b)).unwrap();
        (loss, grads)
    }
}

/// `x` times `n / total`.
fn share(x: Tensor, n: usize, total: usize) -> Tensor {
    match n == total {
        true => x,
        false => x * (n as f32 / total as f32),
    }
}
