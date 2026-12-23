//! Training on several devices at once: data parallelism.
//!
//! Each device holds a full copy of the model and works on its own share of the batch, in a
//! thread of its own. The gradients are averaged on the first device, where the optimizer steps,
//! and [`DataParallel::sync`] copies the new weights to the others. Devices may be of different
//! kinds (a CUDA card and a Vulkan one, say): the exchange goes through the host.

use crate::nn::{Module, Param};
use crate::{Device, Grads, Tensor, no_grad};

pub struct DataParallel<M> {
    replicas: Vec<Replica<M>>,
}

struct Replica<M> {
    device: Device,
    model: M,
    params: Vec<(String, Param)>,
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

    /// Runs `f(i, model, device)` for every copy at once, each in its own thread. `f` returns the
    /// mean loss over its share of the batch and the size of that share. The result is the mean
    /// loss over the whole batch, on the first device, and the gradients of
    /// [`DataParallel::params`]: the mean of the copies' gradients weighted by those sizes, which
    /// is what one device would compute for the whole batch.
    pub fn backward(
        &self,
        f: impl Fn(usize, &M, &Device) -> (Tensor, usize) + Sync,
    ) -> (Tensor, Grads) {
        let f = &f;
        let device = &self.replicas[0].device;
        // One copy runs on the calling thread, which also saves a thread on a single device.
        let run = |i: usize, r: &Replica<M>| {
            let (loss, count) = f(i, &r.model, &r.device);
            let grads = loss.backward();
            let leaves = r.params.iter().map(|(_, p)| grads.get(&p.get()).cloned());
            (loss.detach(), count, leaves.collect::<Vec<_>>())
        };
        let results = std::thread::scope(|s| {
            let others: Vec<_> = (self.replicas.iter().enumerate().skip(1))
                .map(|(i, r)| s.spawn(move || run(i, r)))
                .collect();
            let first = run(0, &self.replicas[0]);
            let others = others.into_iter().map(|t| t.join().unwrap());
            std::iter::once(first).chain(others).collect::<Vec<_>>()
        });
        let total: usize = results.iter().map(|r| r.1).sum();
        assert!(total > 0, "DataParallel::backward: empty batch");
        let share = |g: Tensor, n: usize| match n == total {
            true => g,
            false => g * (n as f32 / total as f32),
        };
        let add = |sum: Option<Tensor>, g: Tensor| match sum {
            Some(s) => Some(&s + &g),
            None => Some(g),
        };
        let mut grads = Grads::new();
        let loss = no_grad(|| {
            for (i, (_, p)) in self.replicas[0].params.iter().enumerate() {
                let mut sum = None;
                for (_, n, leaves) in &results {
                    if let Some(g) = &leaves[i] {
                        sum = add(sum, share(g.to_device(device), *n));
                    }
                }
                if let Some(g) = sum {
                    grads.insert(&p.get(), g);
                }
            }
            let losses = results
                .iter()
                .map(|(l, n, _)| share(l.to_device(device), *n));
            losses.fold(None, add).unwrap()
        });
        (loss, grads)
    }
}
