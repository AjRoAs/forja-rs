//! Rayon's loops on one thread: the iterators of `core` under Rayon's names.

use core::slice::{Chunks, ChunksMut, Iter, IterMut};

pub fn current_num_threads() -> usize {
    1
}

pub mod prelude {
    pub use super::{IntoParallelIterator, ParallelIterator, ParallelSlice};
}

pub trait IntoParallelIterator: IntoIterator + Sized {
    fn into_par_iter(self) -> Self::IntoIter {
        self.into_iter()
    }
}
impl<I: IntoIterator> IntoParallelIterator for I {}

/// The methods that Rayon has and `Iterator` lacks.
pub trait ParallelIterator: Iterator + Sized {
    fn with_min_len(self, _: usize) -> Self {
        self
    }
    fn for_each_init<T>(self, init: impl FnOnce() -> T, mut f: impl FnMut(&mut T, Self::Item)) {
        let mut memory = init();
        self.for_each(|x| f(&mut memory, x));
    }
}
impl<I: Iterator> ParallelIterator for I {}

pub trait ParallelSlice<T> {
    fn par_iter(&self) -> Iter<'_, T>;
    fn par_iter_mut(&mut self) -> IterMut<'_, T>;
    fn par_chunks(&self, size: usize) -> Chunks<'_, T>;
    fn par_chunks_mut(&mut self, size: usize) -> ChunksMut<'_, T>;
    fn par_sort_by(&mut self, compare: impl FnMut(&T, &T) -> core::cmp::Ordering);
}
impl<T> ParallelSlice<T> for [T] {
    fn par_iter(&self) -> Iter<'_, T> {
        self.iter()
    }
    fn par_iter_mut(&mut self) -> IterMut<'_, T> {
        self.iter_mut()
    }
    fn par_chunks(&self, size: usize) -> Chunks<'_, T> {
        self.chunks(size)
    }
    fn par_chunks_mut(&mut self, size: usize) -> ChunksMut<'_, T> {
        self.chunks_mut(size)
    }
    fn par_sort_by(&mut self, compare: impl FnMut(&T, &T) -> core::cmp::Ordering) {
        self.sort_by(compare)
    }
}
