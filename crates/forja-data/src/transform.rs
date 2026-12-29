//! Lazy views over datasets.
//!
//! Every random choice is made when the view is built, from a seed: `get(i)` then always returns
//! the same item, from any thread and in any order. To draw again each epoch, let the
//! [`DataLoader`](crate::DataLoader) shuffle or sample.

use std::ops::Range;

use forja::Rng;

use crate::{Dataset, Result};

/// The indices `0..len`.
pub fn iota(len: usize) -> Vec<usize> {
    (0..len).collect()
}

/// The indices `0..len` in a random order.
pub fn shuffled_indices(len: usize, rng: &mut Rng) -> Vec<usize> {
    let mut indices = iota(len);
    rng.shuffle(&mut indices);
    indices
}

/// `size` indices into `0..len`. Without replacement every index appears `size / len` times,
/// or once more; the result is shuffled.
pub(crate) fn sample_indices(
    len: usize,
    size: usize,
    replacement: bool,
    rng: &mut Rng,
) -> Vec<usize> {
    if len == 0 {
        return Vec::new();
    }
    if replacement {
        return (0..size).map(|_| rng.below(len)).collect();
    }
    let mut indices: Vec<usize> = (0..size / len).flat_map(|_| 0..len).collect();
    let mut rest = shuffled_indices(len, rng);
    rest.truncate(size % len);
    indices.extend(rest);
    rng.shuffle(&mut indices);
    indices
}

/// How large a sample is, relative to the dataset it comes from.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum SizeConfig {
    /// As large as the dataset.
    #[default]
    Source,
    /// A multiple of the dataset's size.
    Ratio(f64),
    /// This many items.
    Fixed(usize),
}

impl SizeConfig {
    /// How many items that is, for a dataset of `source`.
    pub fn resolve(self, source: usize) -> usize {
        match self {
            SizeConfig::Source => source,
            SizeConfig::Ratio(r) => {
                assert!(r >= 0.0, "the ratio must not be negative, got {r}");
                (source as f64 * r) as usize
            }
            SizeConfig::Fixed(n) => n,
        }
    }
}

/// The items of `dataset` passed through `f`.
pub struct Mapped<D, F> {
    dataset: D,
    f: F,
}

impl<D: Dataset, O, F: Fn(D::Item) -> O + Send + Sync> Dataset for Mapped<D, F> {
    type Item = O;

    fn len(&self) -> usize {
        self.dataset.len()
    }

    fn get(&self, index: usize) -> Result<O> {
        self.dataset.get(index).map(&self.f)
    }

    fn get_many(&self, indices: &[usize]) -> Result<Vec<O>> {
        Ok(self
            .dataset
            .get_many(indices)?
            .into_iter()
            .map(&self.f)
            .collect())
    }
}

/// Chosen items of a dataset, repeats allowed: shuffles, samples and subsets.
pub struct Selection<D> {
    dataset: D,
    indices: Vec<usize>,
}

impl<D: Dataset> Selection<D> {
    /// Panics if an index is out of bounds.
    pub fn new(dataset: D, indices: Vec<usize>) -> Self {
        let len = dataset.len();
        if let Some(i) = indices.iter().find(|&&i| i >= len) {
            panic!("index {i} out of bounds for a dataset of {len} items");
        }
        Selection { dataset, indices }
    }

    /// The indices into the wrapped dataset.
    pub fn indices(&self) -> &[usize] {
        &self.indices
    }
}

impl<D: Dataset> Dataset for Selection<D> {
    type Item = D::Item;

    fn len(&self) -> usize {
        self.indices.len()
    }

    fn get(&self, index: usize) -> Result<D::Item> {
        self.check(index)?;
        self.dataset.get(self.indices[index])
    }

    fn get_many(&self, indices: &[usize]) -> Result<Vec<D::Item>> {
        let mut inner = Vec::with_capacity(indices.len());
        for &i in indices {
            self.check(i)?;
            inner.push(self.indices[i]);
        }
        self.dataset.get_many(&inner)
    }
}

/// A contiguous range of a dataset.
pub struct Sliced<D> {
    dataset: D,
    range: Range<usize>,
}

impl<D: Dataset> Dataset for Sliced<D> {
    type Item = D::Item;

    fn len(&self) -> usize {
        self.range.len()
    }

    fn get(&self, index: usize) -> Result<D::Item> {
        self.check(index)?;
        self.dataset.get(self.range.start + index)
    }

    fn get_many(&self, indices: &[usize]) -> Result<Vec<D::Item>> {
        let mut inner = Vec::with_capacity(indices.len());
        for &i in indices {
            self.check(i)?;
            inner.push(self.range.start + i);
        }
        self.dataset.get_many(&inner)
    }
}

/// Several datasets one after another.
pub struct Concat<D> {
    datasets: Vec<D>,
    /// Where each one ends.
    ends: Vec<usize>,
}

impl<D: Dataset> Concat<D> {
    /// One dataset after another.
    pub fn new(datasets: Vec<D>) -> Self {
        let ends = datasets
            .iter()
            .scan(0, |end, d| {
                *end += d.len();
                Some(*end)
            })
            .collect();
        Concat { datasets, ends }
    }
}

impl<D: Dataset> Dataset for Concat<D> {
    type Item = D::Item;

    fn len(&self) -> usize {
        self.ends.last().copied().unwrap_or(0)
    }

    fn get(&self, index: usize) -> Result<D::Item> {
        self.check(index)?;
        let which = self.ends.partition_point(|&end| end <= index);
        let start = if which == 0 { 0 } else { self.ends[which - 1] };
        self.datasets[which].get(index - start)
    }
}

/// Every run of `size` consecutive items, overlapping.
pub struct Windows<D> {
    dataset: D,
    size: usize,
}

impl<D: Dataset> Dataset for Windows<D> {
    type Item = Vec<D::Item>;

    fn len(&self) -> usize {
        (self.dataset.len() + 1).saturating_sub(self.size)
    }

    fn get(&self, index: usize) -> Result<Self::Item> {
        self.check(index)?;
        let indices: Vec<usize> = (index..index + self.size).collect();
        self.dataset.get_many(&indices)
    }
}

/// The lazy views, on every dataset.
pub trait Transform: Dataset + Sized {
    /// Each item through `f`, when it is asked for.
    fn map<O, F: Fn(Self::Item) -> O + Send + Sync>(self, f: F) -> Mapped<Self, F> {
        Mapped { dataset: self, f }
    }

    /// The items at `indices`, repeats allowed. Panics if one is out of bounds.
    fn select(self, indices: Vec<usize>) -> Selection<Self> {
        Selection::new(self, indices)
    }

    /// The items in a random order, always the same for one `seed`.
    fn shuffled(self, seed: u64) -> Selection<Self> {
        let indices = shuffled_indices(self.len(), &mut Rng::new(seed));
        Selection::new(self, indices)
    }

    /// Items taken at random, always the same for one `seed`. With `replacement` an item may come
    /// several times.
    fn sample(self, size: SizeConfig, replacement: bool, seed: u64) -> Selection<Self> {
        let size = size.resolve(self.len());
        let indices = sample_indices(self.len(), size, replacement, &mut Rng::new(seed));
        Selection::new(self, indices)
    }

    /// Panics if the range does not fit.
    fn slice(self, range: Range<usize>) -> Sliced<Self> {
        let len = self.len();
        assert!(
            range.start <= range.end && range.end <= len,
            "range {range:?} does not fit a dataset of {len} items"
        );
        Sliced {
            dataset: self,
            range,
        }
    }

    /// `parts` consecutive slices whose sizes differ by at most one, sharing the dataset.
    fn split(self, parts: usize) -> Vec<Sliced<std::sync::Arc<Self>>> {
        assert!(parts > 0, "cannot split into 0 parts");
        let len = self.len();
        let shared = std::sync::Arc::new(self);
        (0..parts)
            .map(|i| Sliced {
                dataset: shared.clone(),
                range: len * i / parts..len * (i + 1) / parts,
            })
            .collect()
    }

    /// Panics if `size` is 0.
    fn windows(self, size: usize) -> Windows<Self> {
        assert!(size > 0, "the window size must not be 0");
        Windows {
            dataset: self,
            size,
        }
    }
}

impl<D: Dataset> Transform for D {}
