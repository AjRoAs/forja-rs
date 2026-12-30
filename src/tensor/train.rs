//! Training at scale: editing gradients and recomputing activations instead of keeping them.

use super::*;
use std::collections::HashSet;

/// The leaves that a gradient reaches, for a pass that tells when each has all of its own.
#[cfg_attr(not(feature = "std"), allow(dead_code))]
pub(crate) struct Leaves {
    /// How many times the graph uses each.
    uses: HashMap<u64, usize>,
    /// Whether the graph runs code from outside when going back.
    #[cfg(feature = "std")]
    pub foreign: bool,
}

#[cfg(feature = "std")]
impl Leaves {
    pub(crate) fn of(y: &Tensor) -> Leaves {
        let mut out = Leaves { uses: HashMap::new(), foreign: false };
        let (mut seen, mut stack) = (HashSet::new(), vec![y]);
        while let Some(t) = stack.pop() {
            let Some(backward) = t.0.backward.as_ref().filter(|_| t.0.requires_grad && seen.insert(t.0.id)) else {
                continue;
            };
            out.foreign |= backward.foreign();
            for p in t.0.parents.iter().filter(|p| p.0.requires_grad) {
                match p.0.backward {
                    Some(_) => stack.push(p),
                    None => *out.uses.entry(p.0.id).or_default() += 1,
                }
            }
        }
        out
    }
    pub(crate) fn contains(&self, leaf: &Tensor) -> bool {
        self.uses.contains_key(&leaf.0.id)
    }
}

#[cfg(feature = "std")]
impl Tensor {
    /// What tells it from any other, and its clones share.
    pub(crate) fn id(&self) -> u64 {
        self.0.id
    }
}

/// See [`Tensor::propagate`].
pub(super) struct Ready<'a> {
    leaves: Leaves,
    pub tell: &'a mut dyn FnMut(&Tensor, &Tensor),
}

impl Ready<'_> {
    pub fn last_use(&mut self, t: &Tensor) -> bool {
        let Some(left) = self.leaves.uses.get_mut(&t.0.id) else { return false };
        *left -= 1;
        *left == 0
    }
}

/// The operation of a checkpoint, which also knows whether what it repeats is foreign.
struct Repeated<R>(R, bool);

impl<R: BackwardFn> BackwardFn for Repeated<R> {
    fn name(&self) -> &str {
        self.0.name()
    }
    fn foreign(&self) -> bool {
        self.1
    }
    fn apply(&self, x: &[Tensor], y: &Tensor, g: &Tensor) -> Vec<Option<Tensor>> {
        self.0.apply(x, y, g)
    }
    fn check_graph(&self) -> Result<()> {
        self.0.check_graph()
    }
    fn apply_graph(&self, x: &[Tensor], y: &Tensor, g: &Tensor) -> Result<Vec<Option<Tensor>>> {
        self.0.apply_graph(x, y, g)
    }
}

impl Grads {
    /// Without any gradient, to fill with [`Grads::insert`].
    pub fn new() -> Grads {
        Grads::default()
    }
    /// How many tensors have a gradient.
    pub fn len(&self) -> usize {
        self.0.len()
    }
    /// Whether no tensor has a gradient.
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
    /// Sets the gradient of `leaf`, replacing any previous one.
    pub fn insert(&mut self, leaf: &Tensor, grad: Tensor) {
        assert_eq!(leaf.shape(), grad.shape(), "gradient shape");
        self.0.insert(leaf.0.id, grad.detach());
    }
    /// Takes the gradient of `leaf` out.
    pub fn remove(&mut self, leaf: &Tensor) -> Option<Tensor> {
        self.0.remove(&leaf.0.id)
    }
    /// Adds the gradients of another backward pass, as when accumulating several micro-batches.
    pub fn add(&mut self, other: &Grads) {
        no_grad(|| {
            for (id, g) in &other.0 {
                let sum = match self.0.get(id) {
                    Some(old) => old + &g.to_device(old.device()),
                    None => g.clone(),
                };
                self.0.insert(*id, sum);
            }
        })
    }
    /// Multiplies every gradient by `factor`.
    pub fn scale(&mut self, factor: f32) {
        no_grad(|| {
            for g in self.0.values_mut() {
                *g = &*g * factor;
            }
        })
    }
    /// Every gradient on `device`. Optimizers take them from any, so this only serves to free the
    /// memory of one.
    pub fn to_device(&self, device: &Device) -> Grads {
        self.map(|g| g.to_device(device))
    }
    /// Every gradient through `f`.
    pub(crate) fn map(&self, f: impl Fn(&Tensor) -> Tensor) -> Grads {
        no_grad(|| Grads(self.0.iter().map(|(id, g)| (*id, f(g))).collect()))
    }
    /// Whether no gradient holds an infinity or NaN. Reads one number from the device.
    pub fn is_finite(&self) -> bool {
        no_grad(|| {
            // `x * 0` is 0 for finite x and NaN otherwise; the sum keeps a NaN.
            let zeros = self.0.values().map(|g| (&g.to_float() * 0.0).sum());
            let Some(total) = zeros.reduce(|a, b| &a + &b.to_device(a.device())) else {
                return true;
            };
            total.item() == 0.0
        })
    }
}

/// The nodes of a graph between its outputs and the tensors whose gradients are wanted.
pub(super) struct Needed {
    targets: HashSet<u64>,
    passes: HashSet<u64>,
}

impl Needed {
    pub(super) fn new(output: &Tensor, targets: &[&Tensor]) -> Needed {
        let targets: HashSet<u64> = targets.iter().map(|t| t.0.id).collect();
        // Parents have smaller ids, so in this order they come before their children.
        let (mut nodes, mut stack) = (BTreeMap::new(), vec![output]);
        while let Some(t) = stack.pop() {
            if t.0.requires_grad && nodes.insert(t.0.id, t).is_none() {
                stack.extend(&t.0.parents);
            }
        }
        let mut passes = HashSet::new();
        for (id, t) in nodes {
            if targets.contains(&id) || t.0.parents.iter().any(|p| passes.contains(&p.0.id)) {
                passes.insert(id);
            }
        }
        Needed { targets, passes }
    }
    pub(super) fn passes(&self, t: &Tensor) -> bool {
        self.passes.contains(&t.0.id)
    }
    pub(super) fn is_target(&self, t: &Tensor) -> bool {
        self.targets.contains(&t.0.id)
    }
}

/// Runs `f` recording a graph, even inside [`no_grad`].
pub(super) fn with_grad<T>(f: impl FnOnce() -> T) -> T {
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            NO_GRAD.set(self.0);
        }
    }
    let _restore = Restore(NO_GRAD.replace(false));
    f()
}

/// A leaf of its own for an input that needs gradients, so they can be told apart.
fn fresh(x: &Tensor) -> Tensor {
    if x.0.requires_grad {
        x.detach().requires_grad()
    } else {
        x.clone()
    }
}

impl Tensor {
    /// Like [`Tensor::backward`], but records the gradients themselves. Apply `backward`
    /// to a function of one or more of them for second derivatives. Constant gradients
    /// have no history. A detached operand remains a constant.
    ///
    /// An error with the name of the operation where one has no second derivative, before computing
    /// anything: [`loss::Ctc`](crate::loss), `Rnnt` and a [`CustomOp`](crate::custom::CustomOp) that
    /// does not declare one. Also where a matrix has none, such as `svd` or `eigh` with two equal
    /// values.
    ///
    /// The gradients are those of [`Tensor::backward`] but for rounding, since they come from formulas
    /// and not from one kernel each, and in two cases that follow PyTorch here. Of the elements that tie
    /// in a maximum pooling the first one takes all the gradient, where [`Tensor::backward`] shares it; and
    /// binary cross-entropy has no gradient at a probability of exactly 0 or 1 that is right.
    ///
    /// The graph of the gradients holds their intermediate results, which takes more memory than
    /// [`Tensor::backward`].
    pub fn backward_graph(&self) -> Result<Grads> {
        assert_eq!(self.len(), 1, "backward_graph() needs a scalar");
        self.backward_graph_with(&Tensor::ones(self.shape(), self.device()))
    }

    /// As [`Tensor::backward_graph`], starting with `grad` of the output's shape.
    /// Its history too is kept: a second pass can differentiate with respect to it.
    /// Each operation computes in the type that it does in [`Tensor::backward`], but products do
    /// not follow [`autocast`](crate::autocast) here. Records even inside [`no_grad`].
    pub fn backward_graph_with(&self, grad: &Tensor) -> Result<Grads> {
        assert_eq!(grad.shape(), self.shape(), "backward_graph_with: gradient shape");
        if !self.is_tracked() {
            return Err(unsupported("output without history"));
        }
        Self::check_rules(vec![self, grad], None)?;
        with_grad(|| autocast::autocast(DType::F32, || Tensor::propagate::<true>(&[(self, grad)], None, None)))
    }

    fn check_rules(mut stack: Vec<&Tensor>, mut local: Option<&mut Needed>) -> Result<()> {
        // Check every branch before invoking even one closure. A missing gradient
        // must not make an unsupported ancestor invisible to the check.
        let mut seen = HashSet::new();
        while let Some(t) = stack.pop() {
            if !seen.insert(t.0.id) {
                continue;
            }
            if let Some(n) = local.as_mut() {
                n.passes.insert(t.0.id);
                if n.is_target(t) {
                    continue;
                }
            }
            if let Some(rule) = &t.0.backward {
                rule.check_graph()?;
                stack.extend(&t.0.parents);
            }
        }
        Ok(())
    }

    /// Give each input its own edge, not a fresh leaf: two occurrences need
    /// distinct partials, but both must lead back to the original in pass two.
    pub(super) fn replay(
        parents: &[Tensor], n: usize, g: &Tensor, f: impl FnOnce(&[Tensor]) -> Tensor,
    ) -> Result<Vec<Option<Tensor>>> {
        let xs: Vec<_> = parents[..n].iter().map(|x| {
            Self::rule::<TWICE>(x.0.buf.clone(), x.shape().to_vec(), x.dtype(), &[x],
                                |_, _, g| vec![Some(g.clone())])
        }).collect();
        let y = f(&xs);
        let own = xs.iter().chain(&parents[n..]);
        let targets = own.clone().map(|x| x.0.id).collect();
        let mut local = Needed { targets, passes: HashSet::new() };
        Self::check_rules(vec![&y], Some(&mut local))?;
        let grads = Self::propagate::<true>(&[(&y, g)], Some(&local), None)?;
        Ok(own.map(|x| grads.get(x).cloned()).collect())
    }

    /// Gradients of this scalar with respect to `targets` alone, as `torch.autograd.grad`. What
    /// only other leaves need is not computed: the gradient of an image next to that of the kernel,
    /// or the layers before the first target. Targets may also be results inside of the graph. One
    /// that this tensor does not depend on has no gradient.
    pub fn backward_to(&self, targets: &[&Tensor]) -> Grads {
        assert_eq!(self.len(), 1, "backward_to() needs a scalar, got shape {:?}", self.shape());
        let needed = Needed::new(self, targets);
        Tensor::walk_back(&[(self, &Tensor::ones(self.shape(), self.device()))], Some(&needed))
    }

    /// [`Tensor::backward`] that tells `ready` every leaf and its gradient as soon as it has all of it.
    #[cfg(feature = "std")]
    pub(crate) fn backward_telling(&self, leaves: Leaves, ready: &mut dyn FnMut(&Tensor, &Tensor)) -> Grads {
        assert_eq!(self.len(), 1, "backward() needs a scalar, got shape {:?}", self.shape());
        let one = Tensor::ones(self.shape(), self.device()).to_dtype(self.dtype());
        let ready = Ready { leaves, tell: ready };
        no_grad(|| Tensor::propagate::<false>(&[(self, &one)], None, Some(ready)).expect("ordinary backward is infallible"))
    }

    /// The same tensor, for the operations that follow, which tells `f` its gradient: once in each
    /// backward pass, when all of what comes after it has added its part. `f` may look at it, or return
    /// another one of its shape to go on with, such as a clipped one. PyTorch's
    /// `Tensor.register_hook`, but for the tensor that this returns and not for `self`:
    ///
    /// ```
    /// use forja::{Device, Tensor};
    /// let x = Tensor::ones(&[2], &Device::cpu()).requires_grad();
    /// let y = x.on_gradient(|g| Some(g * 0.5));
    /// let grads = (&y * 3.0).sum().backward();
    /// assert_eq!(grads.get(&x).unwrap().to_vec(), [1.5, 1.5]);
    /// ```
    ///
    /// Without a gradient to compute, `f` is not called. In [`Tensor::backward_graph`] it gets a
    /// gradient with history, and what it returns is derived again too. The second pass calls it again
    /// if it goes through this tensor, as in PyTorch.
    pub fn on_gradient(&self, f: impl Fn(&Tensor) -> Option<Tensor> + Send + Sync + 'static) -> Tensor {
        let (buf, shape) = (self.0.buf.clone(), self.0.shape.clone());
        Tensor::rule::<TWICE>(buf, shape, self.dtype(), &[self], move |x, _, g| {
            let Some(other) = f(g) else {
                return vec![Some(g.clone())];
            };
            assert_eq!(other.shape(), x[0].shape(), "a gradient of another shape from on_gradient");
            vec![Some(other.to_dtype(g.dtype()))]
        })
    }

    /// `f(inputs)` without keeping its intermediate results: the backward pass runs `f` again to
    /// get them (gradient checkpointing). Memory drops from all the activations inside `f` to its
    /// output, for one more forward pass of `f`.
    ///
    /// Parameters that `f` reads, such as those of a layer it calls, get their gradients as usual.
    /// `f` must compute the same thing both times: no random numbers drawn inside it (draw a
    /// dropout mask outside and pass it as an input), and parameters must not change between the
    /// forward and backward pass.
    pub fn checkpoint(
        inputs: &[&Tensor],
        f: impl Fn(&[Tensor]) -> Tensor + Send + Sync + 'static,
    ) -> Tensor {
        let xs: Vec<Tensor> = inputs.iter().map(|x| fresh(x)).collect();
        let y = f(&xs);
        if NO_GRAD.get() || !y.0.requires_grad {
            return y;
        }
        // The leaves of the graph, other than the inputs, are the parameters `f` reads.
        let inner: HashSet<u64> = xs.iter().map(|x| x.0.id).collect();
        let (mut seen, mut stack, mut leaves) = (HashSet::new(), vec![y.clone()], Vec::new());
        let mut foreign = false;
        while let Some(t) = stack.pop() {
            if !t.0.requires_grad || !seen.insert(t.0.id) {
                continue;
            }
            foreign |= t.0.backward.as_ref().is_some_and(|b| b.foreign());
            if t.0.backward.is_none() {
                if !inner.contains(&t.0.id) {
                    leaves.push(t);
                }
                continue;
            }
            stack.extend(t.0.parents.iter().cloned());
        }
        drop(stack);
        let n = inputs.len();
        let parents: Vec<&Tensor> = inputs.iter().copied().chain(&leaves).collect();
        let f = Arc::new(f);
        let again = f.clone();
        let rule = Linked(
            move |parents: &[Tensor], _: &Tensor, grad: &Tensor| {
                let xs: Vec<Tensor> = parents[..n].iter().map(fresh).collect();
                let grads = with_grad(|| f(&xs)).backward_with(grad);
                let own = xs.iter().chain(&parents[n..]);
                own.map(|t| grads.get(t).cloned()).collect()
            },
            move |parents: &[Tensor], _: &Tensor, grad: &Tensor| Tensor::replay(parents, n, grad, |xs| again(xs)),
        );
        Tensor::op_on(
            parents[0].device(),
            y.0.buf.clone(),
            y.0.shape.clone(),
            y.dtype(),
            &parents,
            Repeated(rule, foreign),
        )
    }

    /// Number of tensors that this one's graph keeps alive, itself included.
    #[cfg(test)]
    fn graph_size(&self) -> usize {
        let (mut seen, mut stack) = (HashSet::new(), vec![self.clone()]);
        while let Some(t) = stack.pop() {
            if seen.insert(t.0.id) {
                stack.extend(t.0.parents.iter().cloned());
            }
        }
        seen.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn checkpoint_keeps_only_inputs_and_parameters() {
        let dev = Device::cpu();
        let mut rng = Rng::new(5);
        let w = Tensor::randn(&[8, 8], &mut rng, &dev).requires_grad();
        let x = Tensor::randn(&[4, 8], &mut rng, &dev).requires_grad();
        let deep = |x: &Tensor, w: &Tensor| {
            let mut h = x.clone();
            for _ in 0..10 {
                h = h.matmul(w).tanh();
            }
            h
        };
        let plain = deep(&x, &w);
        let wc = w.clone();
        let saved = Tensor::checkpoint(&[&x], move |xs| deep(&xs[0], &wc));
        // y, x and w, against two nodes per layer.
        assert_eq!(saved.graph_size(), 3);
        assert!(plain.graph_size() > 20);
        assert_eq!(saved.to_vec(), plain.to_vec());
        let (gp, gs) = (plain.sum().backward(), saved.sum().backward());
        for t in [&x, &w] {
            assert_eq!(gp.get(t).unwrap().to_vec(), gs.get(t).unwrap().to_vec());
        }
    }
}
