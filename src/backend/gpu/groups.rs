//! Bind groups kept for the next time that a kernel runs on the same buffers.
//!
//! Making one takes about 0.8 us, a quarter of what the program spends on a small operation. The pool gives
//! the same buffers out in the same order when a program repeats what it does, so most are found again.
//! A group keeps its buffers alive: those of a buffer that is given up go with it.
//!
//! Only what is asked for twice is kept. The step of an optimizer has other parameters each time, and what the
//! host sends is always in a new buffer: keeping those groups took longer than making them.

use super::WEB;
use std::collections::{HashMap, HashSet};
use std::hash::{BuildHasher, RandomState};

/// Groups kept, and those asked for once, before all of them go.
const MOST: usize = 2048;

struct Kept<P, B, G> {
    pipeline: P,
    buffers: Vec<B>,
    group: G,
}

/// Groups `G` of buffers `B` for pipelines `P`.
pub(super) struct Groups<P = wgpu::ComputePipeline, B = wgpu::Buffer, G = wgpu::BindGroup> {
    kept: HashMap<u64, Kept<P, B, G>>,
    /// The keys of the groups made with each buffer, also of some that are gone.
    of: HashMap<B, Vec<u64>>,
    /// The keys of groups that were asked for once.
    once: HashSet<u64>,
    hasher: RandomState,
}

impl<P, B, G> Default for Groups<P, B, G> {
    fn default() -> Self {
        Groups { kept: HashMap::new(), of: HashMap::new(), once: HashSet::new(), hasher: RandomState::new() }
    }
}

impl<P: std::hash::Hash + Eq + Clone, B: std::hash::Hash + Eq + Clone, G: Clone> Groups<P, B, G> {
    /// The group of `buffers`, in the order of their bindings, for `pipeline`, which `make` makes if there is none.
    pub(super) fn get(&mut self, pipeline: &P, buffers: &[&B], make: impl FnOnce() -> G) -> G {
        if WEB {
            // Buffers are destroyed by hand there.
            return make();
        }
        let key = self.hasher.hash_one((pipeline, buffers));
        if let Some(k) = self.kept.get(&key)
            && k.pipeline == *pipeline
            && k.buffers.iter().eq(buffers.iter().copied())
        {
            return k.group.clone();
        }
        if !self.once.remove(&key) {
            if self.once.len() >= MOST {
                self.once.clear();
            }
            self.once.insert(key);
            return make();
        }
        if self.kept.len() >= MOST || self.of.len() >= MOST {
            self.clear();
        }
        let group = make();
        for &b in buffers {
            self.of.entry(b.clone()).or_default().push(key);
        }
        let buffers = buffers.iter().map(|&b| b.clone()).collect();
        self.kept.insert(key, Kept { pipeline: pipeline.clone(), buffers, group: group.clone() });
        group
    }

    /// Lets go of a buffer that nobody will use again.
    pub(super) fn forget(&mut self, buffer: &B) {
        // Going through all the groups would take longer than most uploads.
        for key in self.of.remove(buffer).unwrap_or_default() {
            self.kept.remove(&key);
        }
    }

    pub(super) fn clear(&mut self) {
        self.once.clear();
        self.of.clear();
        self.kept.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    #[test]
    fn groups_are_made_once_and_go_with_their_buffers() {
        let made = Cell::new(0);
        let mut groups: Groups<u8, u32, u32> = Groups::default();
        let get = |groups: &mut Groups<u8, u32, u32>, pipeline: u8, buffers: &[&u32]| {
            groups.get(&pipeline, buffers, || {
                made.set(made.get() + 1);
                made.get()
            })
        };
        // Kept from the second time on.
        assert_eq!([(); 4].map(|()| get(&mut groups, 0, &[&1, &2, &3])), [1, 2, 2, 2]);
        // Another order, another pipeline, or fewer buffers are others.
        assert_eq!([(); 3].map(|()| get(&mut groups, 0, &[&2, &1, &3])), [3, 4, 4]);
        assert_eq!([(); 3].map(|()| get(&mut groups, 1, &[&1, &2, &3])), [5, 6, 6]);
        assert_eq!([(); 3].map(|()| get(&mut groups, 0, &[&1, &2])), [7, 8, 8]);
        groups.forget(&3);
        assert_eq!(groups.kept.len(), 1);
        assert_eq!(get(&mut groups, 0, &[&1, &2]), 8);
        assert_eq!(get(&mut groups, 0, &[&1, &2, &3]), 9);
        for b in 0..3 * MOST as u32 {
            get(&mut groups, 0, &[&b]);
            assert!(groups.kept.len() <= 2 && groups.once.len() <= MOST);
        }
        for b in 0..3 * MOST as u32 {
            get(&mut groups, 0, &[&b]);
            get(&mut groups, 0, &[&b]);
            assert!(groups.kept.len() <= MOST && groups.of.len() <= MOST);
        }
        groups.clear();
        assert!(groups.kept.is_empty() && groups.of.is_empty());
    }
}
