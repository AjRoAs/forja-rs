//! Memory of a device kept for reuse. Allocating and freeing wait for the GPU, so doing it for
//! every tensor costs more than the work itself.

use super::super::size_class;
use std::collections::{BTreeMap, BTreeSet};

/// Idle bytes kept for reuse, at least: twice as many as were ever in use at once are kept too.
pub(super) const POOL_BYTES: usize = 512 << 20;
/// What the addresses given out are a multiple of.
const ALIGN: usize = 512;
/// Buffers up to this long have segments of their own: a small one that lives long would keep a
/// large segment from being whole again.
const SMALL: usize = 1 << 20;
const SMALL_SEGMENT: usize = 2 << 20;
/// Large buffers up to an eighth of this share segments of this size.
const SEGMENT: usize = 64 << 20;
/// Longer ones have a segment of their own, which is a multiple of this: what drivers round to.
const PAGE: usize = 2 << 20;

/// Buffers cut from segments, which are what the driver allocates. A released buffer joins its idle
/// neighbours, so later ones of any size fit in. If the driver's buffers are handles instead of
/// addresses, a segment is one buffer and serves only its own size.
pub(super) struct Pool {
    addresses: bool,
    /// By address, with whether they are for small buffers.
    segments: BTreeMap<u64, (usize, bool)>,
    /// Idle blocks by address. Two in a row are never of the same segment.
    idle: BTreeMap<u64, usize>,
    /// The same as (of a small segment, size, address).
    by_size: BTreeSet<(bool, usize, u64)>,
    pub idle_bytes: usize,
    pub used_bytes: usize,
    /// The largest `used_bytes` so far.
    pub peak_bytes: usize,
    /// Bytes in use and idle that may not be exceeded.
    pub limit: Option<u64>,
    /// The same, for a driver that takes any allocation.
    capacity: Option<u64>,
}

impl Pool {
    pub fn new(addresses: bool, capacity: Option<u64>) -> Pool {
        Pool {
            addresses,
            segments: BTreeMap::new(),
            idle: BTreeMap::new(),
            by_size: BTreeSet::new(),
            idle_bytes: 0,
            used_bytes: 0,
            peak_bytes: 0,
            limit: None,
            capacity,
        }
    }
    /// The size of the buffer for `bytes`.
    pub fn round(&self, bytes: usize) -> usize {
        if self.addresses {
            bytes.max(1).next_multiple_of(ALIGN)
        } else {
            size_class(bytes as u64) as usize
        }
    }
    /// The size of the segment to allocate for a buffer of `size` that finds no idle block.
    pub fn segment(&self, size: usize) -> usize {
        match size {
            _ if !self.addresses => size,
            ..=SMALL => SMALL_SEGMENT,
            _ if size <= SEGMENT / 8 => SEGMENT,
            _ => size.next_multiple_of(PAGE),
        }
    }
    /// Whether a new segment of `size` would exceed the limit.
    pub fn exceeds(&self, size: usize) -> bool {
        self.over(self.used_bytes + self.idle_bytes + size)
    }
    fn over(&self, bytes: usize) -> bool {
        [self.limit, self.capacity]
            .iter()
            .flatten()
            .any(|&most| bytes as u64 > most)
    }
    /// The segment that `mem` is in: its start, its size and whether it is for small buffers.
    fn home(&self, mem: u64) -> (u64, usize, bool) {
        let (&base, &(size, small)) = self
            .segments
            .range(..=mem)
            .next_back()
            .expect("a block of the pool");
        (base, size, small)
    }
    fn small(&self, size: usize) -> bool {
        self.addresses && size <= SMALL
    }
    fn insert(&mut self, mem: u64, size: usize) {
        self.by_size.insert((self.home(mem).2, size, mem));
        self.idle.insert(mem, size);
        self.idle_bytes += size;
    }
    fn remove(&mut self, mem: u64) -> usize {
        let size = self.idle.remove(&mem).expect("an idle block");
        self.by_size.remove(&(self.home(mem).2, size, mem));
        self.idle_bytes -= size;
        size
    }
    /// Notes a segment that the driver has allocated for a buffer of `wanted`, all of it idle.
    pub fn grow(&mut self, base: u64, size: usize, wanted: usize) {
        self.segments.insert(base, (size, self.small(wanted)));
        self.insert(base, size);
    }
    /// A buffer of `size`, as [`Pool::round`] gives it, from the smallest idle block where it fits.
    /// `None` also if it would exceed the limit, which may be less than the segments already hold.
    pub fn take(&mut self, size: usize) -> Option<u64> {
        if self.over(self.used_bytes + size) {
            return None;
        }
        let small = self.small(size);
        let &(of_small, found, mem) = self.by_size.range((small, size, 0)..).next()?;
        if of_small != small || !self.addresses && found != size {
            return None;
        }
        self.remove(mem);
        if found > size {
            self.insert(mem + size as u64, found - size);
        }
        self.used_bytes += size;
        self.peak_bytes = self.peak_bytes.max(self.used_bytes);
        Some(mem)
    }
    /// Takes a buffer back. Returns the segments to free: when there is too much idle, all the
    /// others that are whole. A loop that repeats may need more idle bytes than it ever uses at
    /// once where a buffer only serves its own size: 1.2 times in the training that showed it, which
    /// otherwise freed and allocated everything in each step.
    pub fn keep(&mut self, size: usize, mem: u64) -> Vec<u64> {
        self.used_bytes -= size;
        let full = self.idle_bytes + size > (2 * self.peak_bytes).max(POOL_BYTES);
        let old = if full { self.clear() } else { Vec::new() };
        let (base, len, _) = self.home(mem);
        let (mut start, mut end) = (mem, mem + size as u64);
        // Segments may be next to each other, but are freed one by one: only join within this one.
        if end < base + len as u64 && self.idle.contains_key(&end) {
            end += self.remove(end) as u64;
        }
        let before = self
            .idle
            .range(base..mem)
            .next_back()
            .map(|(&at, &n)| (at, n));
        if let Some((at, _)) = before.filter(|&(at, n)| at + n as u64 == mem) {
            self.remove(at);
            start = at;
        }
        self.insert(start, (end - start) as usize);
        old
    }
    /// Forgets the segments without a buffer in use and returns them, to be freed.
    pub fn clear(&mut self) -> Vec<u64> {
        let whole = |(base, (size, _)): (&u64, &(usize, bool))| {
            (self.idle.get(base) == Some(size)).then_some(*base)
        };
        let old: Vec<u64> = self.segments.iter().filter_map(whole).collect();
        for base in &old {
            self.remove(*base);
            self.segments.remove(base);
        }
        old
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Takes a buffer, from a new segment at `*next` if none is idle.
    fn get(pool: &mut Pool, bytes: usize, next: &mut u64) -> (u64, usize) {
        let size = pool.round(bytes);
        let mem = pool.take(size).unwrap_or_else(|| {
            let segment = pool.segment(size);
            pool.grow(*next, segment, size);
            *next += segment as u64;
            pool.take(size).unwrap()
        });
        (mem, size)
    }

    #[test]
    fn handles_serve_their_own_size() {
        let mut pool = Pool::new(false, None);
        let size = POOL_BYTES / 3;
        for mem in 0..4 {
            pool.grow(mem, size, size);
        }
        // Four buffers of a third of the least it keeps, in use at once: all of them are kept.
        let all: Vec<u64> = (0..4).map(|_| pool.take(size).unwrap()).collect();
        assert_eq!(pool.take(size), None);
        assert!(all.iter().all(|&m| pool.keep(size, m).is_empty()));
        assert_eq!((pool.take(size - 1), pool.take(1)), (None, None));
        // As many of another size, used after those: a loop over both allocates nothing more.
        let other = size + 1;
        for mem in 4..8 {
            pool.grow(mem, other, other);
            pool.take(other).unwrap();
        }
        assert!((4..8).all(|m| pool.keep(other, m).is_empty()));
        // A third size does not fit: the old ones go, not the one that comes back.
        pool.grow(9, size + 2, size + 2);
        assert_eq!(pool.take(size + 2), Some(9));
        assert_eq!(pool.keep(size + 2, 9), [0, 1, 2, 3, 4, 5, 6, 7]);
        assert_eq!((pool.take(size), pool.take(size + 2)), (None, Some(9)));
        assert_eq!((pool.idle_bytes, pool.used_bytes), (0, size + 2));
    }

    #[test]
    fn released_neighbours_serve_a_larger_buffer() {
        let (mut pool, mut next) = (Pool::new(true, None), PAGE as u64);
        let big = get(&mut pool, 40 << 20, &mut next);
        pool.keep(big.1, big.0);
        let parts: Vec<_> = (0..4)
            .map(|_| get(&mut pool, 10 << 20, &mut next))
            .collect();
        assert_eq!(pool.segments.len(), 1);
        // Released out of order, so that a block joins the one after, the one before and both.
        for i in [1, 0, 3, 2] {
            assert!(pool.keep(parts[i].1, parts[i].0).is_empty());
        }
        assert_eq!(pool.idle.len(), 1);
        assert_eq!(get(&mut pool, 40 << 20, &mut next), big);
        assert_eq!(pool.segments.len(), 1);
    }

    #[test]
    fn segments_side_by_side_stay_apart() {
        let (mut pool, mut next) = (Pool::new(true, None), PAGE as u64);
        let [a, b] = [(); 2].map(|_| get(&mut pool, 40 << 20, &mut next));
        assert_eq!(a.0 + a.1 as u64, b.0);
        pool.keep(a.1, a.0);
        pool.keep(b.1, b.0);
        assert_eq!(pool.take(80 << 20), None);
        assert_eq!(pool.clear(), [a.0, b.0]);
        assert_eq!((pool.idle_bytes, pool.used_bytes), (0, 0));
    }

    #[test]
    fn a_segment_in_use_is_not_freed() {
        let (mut pool, mut next) = (Pool::new(true, None), PAGE as u64);
        let small = get(&mut pool, 4, &mut next);
        let [a, b] = [(); 2].map(|_| get(&mut pool, 3 << 20, &mut next));
        // The small buffer does not pin the segment of the large ones.
        assert_eq!(pool.segments.len(), 2);
        pool.keep(a.1, a.0);
        assert!(pool.clear().is_empty());
        pool.keep(b.1, b.0);
        assert_eq!(pool.clear().len(), 1);
        assert_eq!(pool.used_bytes, small.1);
        assert_eq!(pool.idle_bytes, SMALL_SEGMENT - small.1);
    }

    /// Near the limit a segment is as long as the buffer, whatever that is.
    #[test]
    fn a_segment_as_long_as_its_buffer() {
        let mut pool = Pool::new(true, None);
        for (base, size) in [
            (PAGE as u64, ALIGN),
            (1 << 30, SMALL),
            (2 << 30, SMALL + ALIGN),
            (3 << 30, 9 << 20),
        ] {
            pool.grow(base, size, size);
            assert_eq!(pool.take(size), Some(base));
            assert_eq!(pool.idle_bytes, 0);
        }
    }

    /// A limit below what the segments hold: the room left in them does not count as free.
    #[test]
    fn the_limit_holds_inside_a_segment() {
        let mut pool = Pool::new(true, None);
        pool.grow(PAGE as u64, SEGMENT, 4 << 20);
        let first = pool.take(4 << 20).unwrap();
        pool.limit = Some(6 << 20);
        assert_eq!(pool.take(4 << 20), None);
        assert!(pool.exceeds(4 << 20));
        assert!(pool.take(2 << 20).is_some());
        pool.keep(4 << 20, first);
        assert!(pool.take(4 << 20).is_some());
    }

    /// Random requests: buffers in use never overlap, and the counts add up.
    #[test]
    fn buffers_in_use_never_overlap() {
        for addresses in [true, false] {
            let (mut pool, mut next, mut seed) = (Pool::new(addresses, None), PAGE as u64, 7u64);
            let mut random = |n: u64| {
                seed = seed
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                (seed >> 33) % n
            };
            let mut live: Vec<(u64, usize)> = Vec::new();
            for step in 0..20_000 {
                if live.len() < 40 && random(5) < 3 {
                    let bytes = 1 << random(28);
                    live.push(get(
                        &mut pool,
                        bytes + random(bytes as u64) as usize,
                        &mut next,
                    ));
                } else if !live.is_empty() {
                    let (mem, size) = live.swap_remove(random(live.len() as u64) as usize);
                    pool.keep(size, mem);
                }
                if step % 500 == 0 {
                    pool.clear();
                }
                let mut blocks: Vec<_> = live
                    .iter()
                    .copied()
                    .chain(pool.idle.iter().map(|(&m, &n)| (m, n)))
                    .collect();
                blocks.sort();
                assert!(blocks.windows(2).all(|w| w[0].0 + w[0].1 as u64 <= w[1].0));
                let held: usize = pool.segments.values().map(|s| s.0).sum();
                assert_eq!(held, blocks.iter().map(|b| b.1).sum::<usize>());
                assert_eq!(held, pool.used_bytes + pool.idle_bytes);
                assert_eq!(pool.by_size.len(), pool.idle.len());
            }
            live.drain(..)
                .for_each(|(mem, size)| drop(pool.keep(size, mem)));
            pool.clear();
            assert_eq!(
                (pool.segments.len(), pool.idle_bytes, pool.used_bytes),
                (0, 0, 0)
            );
        }
    }
}
