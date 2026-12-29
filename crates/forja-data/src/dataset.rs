use std::sync::Arc;

use crate::{Error, Result};

/// A collection of items with a known size and random access.
pub trait Dataset: Send + Sync {
    /// What it gives for each index.
    type Item;

    /// How many items there are.
    fn len(&self) -> usize;

    /// The item at `index`; [`Error::OutOfBounds`] if `index >= len()`.
    fn get(&self, index: usize) -> Result<Self::Item>;

    /// Several items at once. Sources where a batched read is cheaper override this.
    fn get_many(&self, indices: &[usize]) -> Result<Vec<Self::Item>> {
        indices.iter().map(|&i| self.get(i)).collect()
    }

    /// Whether there are no items.
    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// All the items in order, each as a `Result`.
    fn iter(&self) -> Iter<'_, Self>
    where
        Self: Sized,
    {
        Iter {
            dataset: self,
            next: 0,
        }
    }

    /// Fails like [`Dataset::get`] would.
    fn check(&self, index: usize) -> Result<()> {
        match index < self.len() {
            true => Ok(()),
            false => Err(Error::OutOfBounds {
                index,
                len: self.len(),
            }),
        }
    }
}

/// The items of a dataset, in order.
pub struct Iter<'a, D> {
    dataset: &'a D,
    next: usize,
}

impl<D: Dataset> Iterator for Iter<'_, D> {
    type Item = Result<D::Item>;

    fn next(&mut self) -> Option<Self::Item> {
        (self.next < self.dataset.len()).then(|| {
            self.next += 1;
            self.dataset.get(self.next - 1)
        })
    }
}

macro_rules! forward {
    ($($ty:ty),*) => {$(
        impl<D: Dataset + ?Sized> Dataset for $ty {
            type Item = D::Item;
            fn len(&self) -> usize {
                (**self).len()
            }
            fn get(&self, index: usize) -> Result<D::Item> {
                (**self).get(index)
            }
            fn get_many(&self, indices: &[usize]) -> Result<Vec<D::Item>> {
                (**self).get_many(indices)
            }
        }
    )*};
}
forward!(Arc<D>, Box<D>, &D);

/// Items held in memory.
pub struct InMemory<I> {
    items: Vec<I>,
}

impl<I> InMemory<I> {
    /// The items in this order.
    pub fn new(items: Vec<I>) -> Self {
        InMemory { items }
    }

    /// Reads every item of `dataset` into memory.
    pub fn from_dataset(dataset: &impl Dataset<Item = I>) -> Result<Self> {
        Ok(InMemory::new(dataset.iter().collect::<Result<_>>()?))
    }

    /// All the items.
    pub fn items(&self) -> &[I] {
        &self.items
    }
}

impl<I: Clone + Send + Sync> Dataset for InMemory<I> {
    type Item = I;

    fn len(&self) -> usize {
        self.items.len()
    }

    fn get(&self, index: usize) -> Result<I> {
        self.check(index)?;
        Ok(self.items[index].clone())
    }
}

/// Items computed from their index, for synthetic data.
pub struct FromFn<F> {
    len: usize,
    f: F,
}

impl<I, F: Fn(usize) -> I + Send + Sync> FromFn<F> {
    /// `len` items: the one at `i` is `f(i)`.
    pub fn new(len: usize, f: F) -> Self {
        FromFn { len, f }
    }
}

impl<I, F: Fn(usize) -> I + Send + Sync> Dataset for FromFn<F> {
    type Item = I;

    fn len(&self) -> usize {
        self.len
    }

    fn get(&self, index: usize) -> Result<I> {
        self.check(index)?;
        Ok((self.f)(index))
    }
}
