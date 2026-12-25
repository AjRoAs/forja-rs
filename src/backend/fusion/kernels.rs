//! Which generated kernels exist, and when it pays to build one.
//!
//! Building one takes from 1 ms, if the driver has it in its disk cache, to 1 s with HIP the first
//! time. Running it instead of its operations saves some microseconds. So a chain runs unfused,
//! which gives the same bits, until the time lost that way would have paid for the kernel. A program
//! that ends early builds nothing, and one that goes on ends up with them all.
//!
//! Putting an operation off costs some 0.2 us even if it then runs alone, up to 8% of a program of
//! small tensors. So until the first kernel pays only a part of the operations are put off, in
//! bursts, and count for the rest.
//!
//! Not on another thread, which would hide the wait. The drivers of NVIDIA tear themselves down
//! when the process ends without waiting for such a thread, and nothing can be made to run before
//! that. With a cold driver cache, 27 of 90 short programs crashed or hung on OpenCL, and some left
//! broken kernels in the disk cache of the driver, which made later programs fail.

use super::{Backend, Program, mix};
use crate::failure::lock;
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

/// What one operation more is taken to cost: launching it, and going over each element. A launch
/// costs about 2 us on CUDA and HIP and 4 on Vulkan. This is less than half of it, so that a
/// program that ends soon after building its kernels has not lost much with them.
const LAUNCH_US: f32 = 1.5;
const ELEMENT_US: f32 = 1.5e-5;
/// What building a kernel is taken to cost until one has been.
const BUILD_US: f32 = 1e4;
/// The least it is taken to cost, for those that come from a cache.
const LEAST_BUILD_US: f32 = 2e3;

/// Operations in a burst, and how many bursts there are for each one looked at.
const BURST: u64 = 64;
const SPARSE: u64 = 4;
/// Instead of the number of operations so far, when some kernel has paid.
const PAID: u64 = u64::MAX;

#[derive(Default)]
pub(super) struct Kernels {
    table: Mutex<Table>,
    seen: AtomicU64,
}

#[derive(Default)]
struct Table {
    /// Microseconds that chains have lost so far by running unfused, by [`super::Expr::tree`]. That
    /// is known without going over the chain, so waiting costs next to nothing.
    missed: HashMap<u64, f32>,
    /// By [`Program::key`]: false if the device cannot build it.
    built: HashMap<String, bool>,
    /// What the last kernel took to build. The next one will be alike, from a cache or not.
    build_us: Option<f32>,
}

impl Kernels {
    /// Whether to put off the operation that comes now.
    pub(super) fn looking(&self) -> bool {
        let seen = self.seen.load(Ordering::Relaxed);
        if seen == PAID {
            return true;
        }
        // Two threads may count one operation, or go on after it has paid: the next chain that
        // pays says so again.
        self.seen.store(seen + 1, Ordering::Relaxed);
        // Not every fourth burst, since a loop could always show the same part of itself.
        (mix(mix(1, seen / BURST), 1) >> 32).is_multiple_of(SPARSE)
    }

    /// Notes that some operations ran together.
    pub(super) fn paid(&self) {
        if self.seen.load(Ordering::Relaxed) != PAID {
            self.seen.store(PAID, Ordering::Relaxed);
        }
    }

    /// Whether to run this chain of `steps` operations over `len` elements in a kernel. Notes the
    /// time that it loses if not.
    pub(super) fn pays(&self, tree: u64, steps: usize, len: usize) -> bool {
        let each = if self.seen.load(Ordering::Relaxed) == PAID { 1 } else { SPARSE };
        let mut table = lock(&self.table);
        let build_us = table.build_us.map_or(BUILD_US, |us| us.max(LEAST_BUILD_US));
        let missed = table.missed.entry(tree).or_default();
        if *missed < f32::INFINITY {
            *missed += (each as usize * (steps - 1)) as f32 * (LAUNCH_US + len as f32 * ELEMENT_US);
            if *missed >= build_us {
                *missed = f32::INFINITY;
                self.seen.store(PAID, Ordering::Relaxed);
            }
        }
        *missed == f32::INFINITY
    }

    /// Whether the kernel of `p` can run, after building it the first time.
    pub(super) fn ready(&self, inner: &Arc<dyn Backend>, key: &str, p: &Program) -> bool {
        let mut table = lock(&self.table);
        if let Some(&built) = table.built.get(key) {
            return built;
        }
        #[cfg(not(target_arch = "wasm32"))]
        let start = std::time::Instant::now();
        let built = inner.compile(key, p).unwrap_or_else(|e| {
            eprintln!("forja: a chain of operations runs unfused on {}: {e}", inner.name());
            false
        });
        #[cfg(not(target_arch = "wasm32"))]
        {
            table.build_us = Some(start.elapsed().as_secs_f32() * 1e6);
        }
        table.built.insert(key.into(), built);
        built
    }
}
