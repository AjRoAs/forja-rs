//! Portable CPU backend: Rayon for threads, `gemm` for runtime-dispatched SIMD products.

use super::*;
use crate::profile::host;
use crate::quant;
use bytemuck::Pod;
use half::{bf16, f16, slice::HalfFloatSliceExt};
use crate::rayon::prelude::*;
use std::collections::BTreeMap;
use std::sync::Mutex;
use pending::Source;
use std::sync::atomic::{AtomicUsize, Ordering};

#[path = "cpu_activations.rs"]
pub(crate) mod activations;
#[path = "cpu_aggregate.rs"]
mod aggregate;
#[path = "cpu_arg.rs"]
mod arg;
#[path = "cpu_choice.rs"]
mod choice;
#[path = "cpu_cross.rs"]
pub(crate) mod cross;
#[path = "cpu_curve.rs"]
pub(crate) mod curve;
#[path = "cpu_fused.rs"]
mod fused;
#[path = "cpu_halves.rs"]
mod halves;
#[path = "cpu_whole.rs"]
mod whole;
#[path = "cpu_groups.rs"]
mod groups;
#[path = "cpu_resample.rs"]
mod resample;
#[path = "cpu_conv.rs"]
mod conv;
#[path = "cpu_depthwise.rs"]
mod depthwise;
#[path = "cpu_pending.rs"]
mod pending;
#[path = "cpu_scan.rs"]
mod scan;
#[path = "cpu_sort.rs"]
pub(crate) mod sort;
#[cfg(target_arch = "x86_64")]
#[path = "cpu_extremes.rs"]
mod extremes;
#[path = "cpu_norms.rs"]
mod norms;
pub(crate) use norms::{channel_affine, channel_slope, channel_slope_sums};
#[path = "cpu_sequence.rs"]
pub(super) mod sequence;
#[cfg(target_arch = "x86_64")]
#[path = "cpu_softmax.rs"]
mod wide_softmax;
#[path = "cpu_wide.rs"]
pub(crate) mod wide;
#[path = "cpu_wide_curve.rs"]
pub(crate) mod wide_curve;
#[cfg(feature = "std")]
#[path = "cpu_winograd.rs"]
mod winograd;

/// Below this many elements threads cost more than they save.
const PAR: usize = 32 * 1024;
const CHUNK: usize = 8 * 1024;
/// Words that do not fit in the caches.
const UNCACHED: usize = 8 << 20;
/// From this many values a softmax writes its result past the caches: together with what it reads
/// that is 40 MiB, more than they hold, so every line of the result would first be brought from
/// memory to be overwritten. Swept on 34 MiB of caches: slower at 4 M values, faster at 6 M.
const SOFTMAX_STREAM: usize = 5 << 20;

/// The backend of the host: every operation, on all the types. The other backends are compared with
/// it.
pub struct Cpu;

/// A CPU buffer. Large results are kept when freed, because memory fresh from the system has to
/// be zeroed, which takes longer than most operations. Memory that the caller allocated goes back
/// to its allocator: the pool would fill up with it, since nothing here takes it out again.
struct Data {
    values: Vec<f32>,
    pooled: bool,
}

/// Free buffers by length.
struct Pool {
    values: usize,
    free: BTreeMap<usize, Vec<Vec<f32>>>,
}
static POOL: Mutex<Pool> = Mutex::new(Pool {
    values: 0,
    free: BTreeMap::new(),
});
const POOL_MIN: usize = 32 * 1024;
/// In values; 512 MiB unless [`set_cpu_cache`] says otherwise. Past it everything is released, so
/// sizes that are no longer used do not pile up.
static POOL_MAX: AtomicUsize = AtomicUsize::new(1 << 27);

/// Limits the memory that the CPU device keeps for reuse after its tensors are freed. For programs
/// whose allocator already does that.
pub fn set_cpu_cache(bytes: usize) {
    POOL_MAX.store(bytes / 4, Ordering::Relaxed);
    if let Ok(mut pool) = POOL.lock() {
        pool.free.clear();
        pool.values = 0;
    }
}

impl Drop for Data {
    fn drop(&mut self) {
        let v = std::mem::take(&mut self.values);
        if v.len() < POOL_MIN || !self.pooled {
            return;
        }
        let Ok(mut pool) = POOL.lock() else { return };
        let max = POOL_MAX.load(Ordering::Relaxed);
        if pool.values + v.len() > max {
            pool.free.clear();
            pool.values = 0;
        }
        if v.len() > max {
            return;
        }
        pool.values += v.len();
        pool.free.entry(v.len()).or_default().push(v);
    }
}

/// A read-only slice of a memory-mapped file: shared across processes with no heap copy.
#[cfg(feature = "std")]
struct Mapped {
    map: Arc<crate::io::Mapping>,
    offset: usize,
    words: usize,
}

#[cfg(feature = "std")]
impl Mapped {
    fn values(&self) -> &[f32] {
        let bytes = &self.map.as_bytes()[self.offset..self.offset + self.words * 4];
        bytemuck::cast_slice(bytes)
    }
}

#[cfg(feature = "std")]
pub(crate) fn is_mapped(b: &Buf) -> bool {
    b.is::<Mapped>()
}

/// The file that a buffer is a part of, and which part, in bytes.
#[cfg(feature = "std")]
pub(crate) fn mapped(b: &Buf) -> Option<(&Arc<crate::io::Mapping>, std::ops::Range<usize>)> {
    let m = b.downcast_ref::<Mapped>()?;
    Some((&m.map, m.offset..m.offset + m.words * 4))
}

pub(crate) fn buf(data: Vec<f32>) -> Buf {
    Arc::new(Data {
        values: data,
        pooled: true,
    })
}

pub(crate) fn data(b: &Buf) -> &[f32] {
    if let Some(d) = b.downcast_ref::<Data>() {
        return &d.values;
    }
    #[cfg(feature = "std")]
    if let Some(m) = b.downcast_ref::<Mapped>() {
        return m.values();
    }
    pending::values(b)
}

/// The contents as values of another type.
fn view<T: Pod>(b: &Buf) -> &[T] {
    bytemuck::cast_slice(data(b))
}

/// A free buffer of `len` values, if there is one.
fn reused(len: usize) -> Option<Vec<f32>> {
    if len < POOL_MIN {
        return None;
    }
    let mut pool = POOL.lock().ok()?;
    let v = pool.free.get_mut(&len)?.pop()?;
    pool.values -= len;
    Some(v)
}

/// `len` values with arbitrary contents, for results that are written in full.
pub(crate) fn scratch(len: usize) -> Vec<f32> {
    reused(len).unwrap_or_else(|| vec![0.0; len])
}

/// [`scratch`] for results whose length depends on the values, seldom the same twice: a free buffer up
/// to an eighth longer also serves. Fresh memory costs more than finding the elements, and above
/// 32 MiB the allocator of Linux asks the system for it every time.
pub(crate) fn scratch_near(len: usize) -> Vec<f32> {
    reused_near(len).unwrap_or_else(|| vec![0.0; len])
}

pub(crate) fn reused_near(len: usize) -> Option<Vec<f32>> {
    if len < POOL_MIN {
        return None;
    }
    let most = len + len / 8;
    let mut pool = POOL.lock().ok()?;
    // By capacity: a buffer cut short again and again would hold ever more than it counts for.
    let fits = |v: &Vec<f32>| v.capacity() <= most;
    let (&found, free) = pool.free.range_mut(len..=most).find(|(_, free)| free.last().is_some_and(fits))?;
    let mut v = free.pop()?;
    if free.is_empty() {
        // Lengths that never come back must not pile up.
        pool.free.remove(&found);
    }
    pool.values -= found;
    v.truncate(len);
    Some(v)
}

/// `values` in a buffer of `device`, which holds `like`. On the CPU their memory, from [`scratch`] or
/// [`scratch_near`], is used again after it.
pub(crate) fn beside(device: &dyn Backend, like: &Buf, values: Vec<f32>) -> Buf {
    #[cfg(feature = "std")]
    let mapped = like.is::<Mapped>();
    #[cfg(not(feature = "std"))]
    let mapped = false;
    if like.is::<Data>() || like.is::<pending::Pending>() || mapped {
        buf(values)
    } else {
        device.upload(bytemuck::cast_vec(values))
    }
}

fn zeroed(len: usize) -> Vec<f32> {
    match reused(len) {
        Some(mut v) => {
            v.fill(0.0);
            v
        }
        None => vec![0.0; len],
    }
}

/// A result of `len` values of some 4-byte type, all of which `fill` writes.
pub(super) fn typed<T: Pod>(len: usize, fill: impl FnOnce(&mut [T])) -> Buf {
    let mut out = scratch(len);
    fill(bytemuck::cast_slice_mut(&mut out));
    buf(out)
}

/// A result of `len` values in `to`, `BF16` or `F32`. `f` calls what it gets with a place and the sums from there on,
/// once for every value and from any thread.
#[cfg(all(target_arch = "x86_64", feature = "std"))]
fn kept_sums(to: DType, len: usize, f: impl FnOnce(&(dyn Fn(usize, &[f32]) + Sync))) -> Buf {
    let mut out = scratch(to.words(len));
    if let Some(last) = out.last_mut() {
        // With an odd number of halves, a part of it stays empty.
        *last = 0.0;
    }
    let at = Ptr(out.as_mut_ptr());
    f(&|from, sums| {
        assert!(from + sums.len() <= len);
        // SAFETY: inside the result, and every value of it is kept once.
        unsafe {
            if to == DType::BF16 {
                let halves: Ptr<bf16> = Ptr(at.get().cast());
                halves::round_bf16(sums, halves.part(from, sums.len()));
            } else {
                at.part(from, sums.len()).copy_from_slice(sums);
            }
        }
    });
    buf(out)
}

/// Calls `f(start, chunk)` over consecutive chunks of whole `row`-sized rows.
pub(super) fn for_rows<T: Send>(out: &mut [T], row: usize, f: impl Fn(usize, &mut [T]) + Sync) {
    if out.is_empty() {
        return;
    }
    if out.len() < PAR {
        return f(0, out);
    }
    let size = CHUNK.div_ceil(row) * row;
    near_chunks(out, size, |i, c| f(i * size, c));
}

/// [`for_rows`] for loops over a few million elements that hardly do more than write: they end before Rayon has woken all
/// of its threads.
pub(super) fn for_rows_awake<T: Send>(out: &mut [T], row: usize, f: impl Fn(usize, &mut [T]) + Sync) {
    if out.len() < PAR || out.len() > 1 << 23 {
        return for_rows(out, row, f);
    }
    let size = CHUNK.div_ceil(row) * row;
    let (len, out) = (out.len(), Ptr(out.as_mut_ptr()));
    threads::run(len.div_ceil(size), |i| {
        let at = i * size;
        // SAFETY: each task has its own part of `out`.
        f(at, unsafe { out.part(at, size.min(len - at)) })
    });
}

/// Work of a loop with fewer than [`PAR`] elements from which threads that are awake take part, and
/// least work of each part, in picoseconds of one core.
const WORTH: usize = 5_000_000;
const SHARE: usize = 2_000_000;

/// [`for_rows`] where an element takes about `cost` picoseconds: a function of a few thousand of them
/// is already worth several threads.
pub(super) fn for_rows_worth<T: Send>(out: &mut [T], row: usize, cost: usize, f: impl Fn(usize, &mut [T]) + Sync) {
    let (len, work) = (out.len(), out.len().saturating_mul(cost));
    if len >= PAR || work < WORTH {
        return for_rows(out, row, f);
    }
    // Parts end at a cache line, if the rows let them.
    let size = len.div_ceil(work / SHARE).next_multiple_of(16).div_ceil(row) * row;
    let out = Ptr(out.as_mut_ptr());
    threads::few(len.div_ceil(size), |i| {
        let at = i * size;
        // SAFETY: each task has its own part of `out`.
        f(at, unsafe { out.part(at, size.min(len - at)) })
    });
}

/// Calls `f(i, chunk i)` for the chunks of `size` elements. Each thread starts at its own part of the
/// chunks, the same one every time: an operation that is repeated, or follows another over the same
/// values, finds them in the caches of its core.
fn near_chunks<T: Send>(out: &mut [T], size: usize, f: impl Fn(usize, &mut [T]) + Sync) {
    let (len, out) = (out.len(), Ptr(out.as_mut_ptr()));
    let task = |i: usize| {
        let at = i * size;
        // SAFETY: each task has its own chunk of `out`.
        f(i, unsafe { out.part(at, size.min(len - at)) })
    };
    threads::spread(len.div_ceil(size), task);
}

/// [`near_chunks`] for cheap loops that read `words`. Above what the caches hold only the memory counts: a thread per
/// core asks for it faster than two, and those that wait for the next loop start sooner than Rayon's.
fn read_chunks<T: Send>(words: usize, out: &mut [T], size: usize, f: impl Fn(usize, &mut [T]) + Sync) {
    if words < UNCACHED {
        return near_chunks(out, size, f);
    }
    let (len, out) = (out.len(), Ptr(out.as_mut_ptr()));
    // SAFETY: each task has its own chunk of `out`.
    threads::run(len.div_ceil(size), |i| f(i, unsafe { out.part(i * size, size.min(len - i * size)) }));
}

/// Asks for the memory 1 KiB after `x`, a line of the cache at a time. The processor also does it by itself, but not far
/// enough: the sum of 2^24 numbers by 10 threads takes 0.60 ms instead of 0.72, the same from 512 to 2048 bytes ahead.
/// In what the caches hold it only costs.
#[inline(always)]
fn ask_ahead<T>(x: &[T]) {
    #[cfg(target_arch = "x86_64")]
    for at in (0..size_of_val(x)).step_by(64) {
        use std::arch::x86_64::{_MM_HINT_T0, _mm_prefetch};
        // SAFETY: every x86-64 has SSE, and an address that cannot be read is not an error for this instruction.
        unsafe { _mm_prefetch::<_MM_HINT_T0>(x.as_ptr().cast::<i8>().wrapping_add(at + 1024)) };
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = x;
}

/// Converts `len` elements between types of `size_of` 1, 2 or 4, in chunks.
fn convert<A: Pod + Sync, B: Pod + Send>(
    a: &Buf,
    len: usize,
    f: impl Fn(&[A], &mut [B]) + Sync,
) -> Buf {
    let a = &view::<A>(a)[..len];
    typed((len * size_of::<B>()).div_ceil(4), |words: &mut [u32]| {
        if let Some(last) = words.last_mut() {
            *last = 0;
        }
        let out = &mut bytemuck::cast_slice_mut(words)[..len];
        curve::for_blocks(out, 1, |s, c| f(&a[s..s + c.len()], c))
    })
}

fn fold_i32(
    a: &Buf,
    [outer, n, inner]: [usize; 3],
    first: i32,
    f: impl Fn(i32, i32) -> i32 + Sync,
) -> Buf {
    let a = view::<i32>(a);
    let far = a.len() >= UNCACHED;
    // `first` changes nothing, so every lane may start from it.
    let line = |x: &[i32]| {
        let mut all = [first; 16];
        let (blocks, rest) = x.as_chunks::<64>();
        for block in blocks {
            if far {
                ask_ahead(block);
            }
            for part in block.as_chunks::<16>().0 {
                all.iter_mut().zip(part).for_each(|(m, &x)| *m = f(*m, x));
            }
        }
        let one = rest.iter().fold(first, |m, &x| f(m, x));
        all.into_iter().fold(one, &f)
    };
    typed(outer * inner, |out: &mut [i32]| {
        if out.is_empty() {
            return;
        }
        let body = |start: usize, c: &mut [i32]| {
            if inner == 1 {
                for (i, o) in c.iter_mut().enumerate() {
                    *o = line(&a[(start + i) * n..][..n]);
                }
                return;
            }
            for (i, out) in c.chunks_mut(inner).enumerate() {
                let o = start / inner + i;
                out.fill(first);
                for line in a[o * n * inner..][..n * inner].chunks_exact(inner) {
                    out.iter_mut().zip(line).for_each(|(o, &x)| *o = f(*o, x));
                }
            }
        };
        // A task for every row costs far more than folding a short one.
        if outer * n * inner < PAR {
            return body(0, out);
        }
        if inner == 1 && n >= 2 * CHUNK {
            // Long lines in parts, whose results fold in the same way.
            let parts = n.div_ceil(CHUNK);
            let mut each = vec![first; outer * parts];
            read_chunks(outer * n, &mut each, 1, |i, y| {
                let line = &a[i / parts * n..][..n];
                y[0] = line[i % parts * CHUNK..].iter().take(CHUNK).fold(first, |m, &x| f(m, x));
            });
            let lines = out.iter_mut().zip(each.chunks_exact(parts));
            return lines.for_each(|(o, each)| *o = each.iter().fold(first, |m, &x| f(m, x)));
        }
        let size = (CHUNK / (n * inner).max(1)).max(1) * inner;
        read_chunks(outer * n * inner, out, size, |i, c| body(i * size, c));
    })
}

/// Offset of row `r` when `sizes` lists every axis except the innermost.
fn row_offset(mut r: usize, sizes: &[usize], strides: &[usize]) -> usize {
    let mut off = 0;
    for d in (0..sizes.len()).rev() {
        off += (r % sizes[d]) * strides[d];
        r /= sizes[d];
    }
    off
}

fn zip<T: Pod + Send + Sync>(
    a: &Buf,
    b: &Buf,
    shape: &[usize],
    sa: &[usize],
    sb: &[usize],
    f: impl Fn(T, T) -> T + Sync,
) -> Buf {
    let len = shape.iter().product();
    if let Some(o) = pending::operands([a, b], shape, [sa, sb]) {
        let [x, y] = [0, 1].map(|k| &view(&o.bufs[k])[o.offsets[k]..]);
        return typed(len, |out| zip_into(x, y, out, &o.shape, &o.strides[0], &o.strides[1], f));
    }
    typed(len, |out| zip_into(view(a), view(b), out, shape, sa, sb, f))
}

fn zip_into<T: Pod + Send + Sync>(
    a: &[T],
    b: &[T],
    out: &mut [T],
    shape: &[usize],
    sa: &[usize],
    sb: &[usize],
    f: impl Fn(T, T) -> T + Sync,
) {
    curve::strided(a, b, out, shape, sa, sb, |x, ia, y, ib, out| strip(x, ia, y, ib, out, &f))
}

/// `f` of `x` and `y`, `ia` and `ib` apart, with the widest registers of this CPU if there are few: from rows
/// far apart, more of them are then on their way from memory at once. Whole blocks of large tensors were 6 % slower.
fn strip<T: Pod>(x: &[T], ia: usize, y: &[T], ib: usize, out: &mut [T], f: &impl Fn(T, T) -> T) {
    #[cfg(target_arch = "x86_64")]
    if out.len() < curve::BLOCK {
        #[target_feature(enable = "avx512f")]
        fn wide<T: Pod>(x: &[T], ia: usize, y: &[T], ib: usize, out: &mut [T], f: &impl Fn(T, T) -> T) {
            strip_in(x, ia, y, ib, out, f)
        }
        #[target_feature(enable = "avx2")]
        fn half<T: Pod>(x: &[T], ia: usize, y: &[T], ib: usize, out: &mut [T], f: &impl Fn(T, T) -> T) {
            strip_in(x, ia, y, ib, out, f)
        }
        if is_x86_feature_detected!("avx512f") {
            // SAFETY: the CPU has the instruction set.
            return unsafe { wide(x, ia, y, ib, out, f) };
        }
        if is_x86_feature_detected!("avx2") {
            // SAFETY: as above.
            return unsafe { half(x, ia, y, ib, out, f) };
        }
    }
    strip_in(x, ia, y, ib, out, f)
}

#[inline(always)]
fn strip_in<T: Pod>(x: &[T], ia: usize, y: &[T], ib: usize, out: &mut [T], f: &impl Fn(T, T) -> T) {
    match (ia, ib) {
        (1, 1) => out.iter_mut().zip(x).zip(y).for_each(|((o, &x), &y)| *o = f(x, y)),
        (1, 0) => out.iter_mut().zip(x).for_each(|(o, &x)| *o = f(x, y[0])),
        (0, 1) => out.iter_mut().zip(y).for_each(|(o, &y)| *o = f(x[0], y)),
        _ => out.iter_mut().enumerate().for_each(|(j, o)| *o = f(x[j * ia], y[j * ib])),
    }
}

/// `a = f(a, b)` with `b` through the strides `sb`.
fn update(a: &mut [f32], b: &[f32], shape: &[usize], sb: &[usize], f: impl Fn(f32, f32) -> f32 + Sync) {
    let (sizes, [sb]) = collapse(shape, [sb]);
    let last = sizes.len() - 1;
    let (row, step) = (sizes[last], sb[last]);
    if last == 0 && step == 1 {
        return for_rows(a, 1, |s, c| {
            let n = c.len();
            c.iter_mut().zip(&b[s..s + n]).for_each(|(o, &y)| *o = f(*o, y));
        });
    }
    for_rows(a, row, |s, c| {
        for (i, line) in c.chunks_mut(row).enumerate() {
            let b = &b[row_offset(s / row + i, &sizes[..last], &sb[..last])..];
            match step {
                1 => line.iter_mut().zip(b).for_each(|(o, &y)| *o = f(*o, y)),
                0 => line.iter_mut().for_each(|o| *o = f(*o, b[0])),
                _ => line.iter_mut().zip(b.iter().step_by(step)).for_each(|(o, &y)| *o = f(*o, y)),
            }
        }
    });
}

/// Blocked sum: vectorizes, and keeps the rounding error far below a running sum.
pub(super) fn sum(x: &[f32]) -> f32 {
    x.chunks(1024)
        .map(|block| {
            let mut lanes = [0.0f32; 16];
            let (chunks, tail) = block.as_chunks::<16>();
            let tail: f32 = tail.iter().sum();
            for c in chunks {
                for (l, &v) in lanes.iter_mut().zip(c) {
                    *l += v;
                }
            }
            lanes.iter().sum::<f32>() + tail
        })
        .sum()
}

/// `e^x` for `x <= 0` to about 1e-7 relative. Results below the smallest normal number are 0 and
/// NaN stays NaN. Branch-free so that the loops around it vectorize.
#[inline(always)]
pub(super) fn exp_neg(x: f32) -> f32 {
    // Adding 1.5 * 2^23 rounds to an integer, which is then also in the low bits of the sum.
    const MAGIC: f32 = 12_582_912.0;
    let c = if x < -87.0 { -87.0 } else { x };
    let t = c * std::f32::consts::LOG2_E + MAGIC;
    let n = t - MAGIC;
    let r = c - n * 0.693_359_4 - n * -2.121_944_4e-4;
    let p = 1.987_569_1e-4;
    let p = p * r + 1.398_199_9e-3;
    let p = p * r + 8.333_452e-3;
    let p = p * r + 4.166_579_6e-2;
    let p = p * r + 1.666_666_5e-1;
    let p = p * r + 0.5;
    let p = p * r * r + r + 1.0;
    let n = t.to_bits().wrapping_sub(MAGIC.to_bits());
    let scale = f32::from_bits(n.wrapping_add(127) << 23);
    if x < -87.0 { 0.0 } else { p * scale }
}

/// Maximum that ignores NaN, in lanes so that it vectorizes.
fn max(x: &[f32]) -> f32 {
    let (chunks, tail) = x.as_chunks::<16>();
    let mut lanes = [f32::NEG_INFINITY; 16];
    for c in chunks {
        for (l, &v) in lanes.iter_mut().zip(c) {
            *l = if v > *l { v } else { *l };
        }
    }
    lanes
        .iter()
        .chain(tail)
        .copied()
        .fold(f32::NEG_INFINITY, f32::max)
}

/// `ln(sum)` from the sum of the terms below the maximum and the count of maxima: the 1 of each
/// maximum is left out of the sum, so that small terms keep their digits in `ln_1p`.
fn log_sum(rest: f32, ties: f32) -> f32 {
    (rest + (ties - 1.0)).ln_1p()
}

/// Softmax over the middle axis of `[outer, n, inner]`, shifted by the maximum as usual.
#[inline(always)]
fn softmax(x: &[f32], out: &mut [f32], n: usize, inner: usize, log: bool) {
    if inner == 1 {
        for (x, out) in x.chunks_exact(n).zip(out.chunks_exact_mut(n)) {
            let m = max(x);
            let mut lanes = [0.0f32; 16];
            let mut tie_lanes = [0.0f32; 16];
            let (xs, x_tail) = x.as_chunks::<16>();
            let (os, o_tail) = out.as_chunks_mut::<16>();
            for (o, x) in os.iter_mut().zip(xs) {
                for i in 0..16 {
                    o[i] = exp_neg(x[i] - m);
                    let tie = x[i] == m;
                    lanes[i] += if tie { 0.0 } else { o[i] };
                    tie_lanes[i] += tie as u8 as f32;
                }
            }
            let mut rest: f32 = lanes.iter().sum();
            let mut ties: f32 = tie_lanes.iter().sum();
            for (o, &x) in o_tail.iter_mut().zip(x_tail) {
                *o = exp_neg(x - m);
                if x == m {
                    ties += 1.0;
                } else {
                    rest += *o;
                }
            }
            if log {
                let l = log_sum(rest, ties);
                out.iter_mut().zip(x).for_each(|(o, &x)| *o = x - m - l);
            } else {
                let s = rest + ties;
                out.iter_mut().for_each(|o| *o /= s);
            }
        }
        return;
    }
    let block = n * inner;
    for (x, out) in x.chunks_exact(block).zip(out.chunks_exact_mut(block)) {
        let mut m = x[..inner].to_vec();
        for line in x.chunks_exact(inner).skip(1) {
            for (m, &v) in m.iter_mut().zip(line) {
                *m = if v > *m { v } else { *m };
            }
        }
        let (mut s, mut ties) = (vec![0.0f32; inner], vec![0.0f32; inner]);
        for (o, x) in out.chunks_exact_mut(inner).zip(x.chunks_exact(inner)) {
            for j in 0..inner {
                o[j] = exp_neg(x[j] - m[j]);
                let tie = x[j] == m[j];
                s[j] += if tie { 0.0 } else { o[j] };
                ties[j] += tie as u8 as f32;
            }
        }
        for (s, &t) in s.iter_mut().zip(&ties) {
            *s = if log { log_sum(*s, t) } else { *s + t };
        }
        for (o, x) in out.chunks_exact_mut(inner).zip(x.chunks_exact(inner)) {
            for j in 0..inner {
                o[j] = if log { x[j] - m[j] - s[j] } else { o[j] / s[j] };
            }
        }
    }
}

// The compiler only vectorizes for instruction sets it is told about, so the wide ones get a copy.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
fn softmax_avx2(x: &[f32], out: &mut [f32], n: usize, inner: usize, log: bool) {
    softmax(x, out, n, inner, log)
}
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
fn softmax_avx512(x: &[f32], out: &mut [f32], n: usize, inner: usize, log: bool) {
    softmax(x, out, n, inner, log)
}

fn softmax_best(x: &[f32], out: &mut [f32], n: usize, inner: usize, log: bool) {
    softmax_to(x, out, n, inner, log, false)
}

/// [`softmax_best`], writing past the cache with `stream` where the processor can: for results
/// that do not fit in it anyway.
fn softmax_to(x: &[f32], out: &mut [f32], n: usize, inner: usize, log: bool, stream: bool) {
    let _ = stream;
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx512f") {
            if inner == 1 {
                // SAFETY: the CPU has the instruction set, and both hold the same rows.
                return unsafe { wide_softmax::rows(x, out, n, log, stream) };
            }
            // SAFETY: the CPU has the instruction set.
            return unsafe { softmax_avx512(x, out, n, inner, log) };
        }
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            // SAFETY: as above.
            return unsafe { softmax_avx2(x, out, n, inner, log) };
        }
    }
    softmax(x, out, n, inner, log)
}

/// Zeros that start at a cache line, for 64-byte loads not to straddle two.
pub(super) struct Aligned<T> {
    lines: Vec<Line>,
    len: usize,
    kind: std::marker::PhantomData<T>,
}
#[derive(Clone, Copy)]
#[repr(align(64))]
struct Line(#[allow(dead_code)] [u8; 64]);

impl<T: Pod> Aligned<T> {
    pub fn zeros(len: usize) -> Aligned<T> {
        let lines = (len * size_of::<T>()).div_ceil(64);
        Aligned {
            lines: vec![Line([0; 64]); lines],
            len,
            kind: std::marker::PhantomData,
        }
    }
}
impl<T: Pod> std::ops::Deref for Aligned<T> {
    type Target = [T];
    // Kernels ask for it in their innermost loops, where a call also saves every register.
    #[inline(always)]
    fn deref(&self) -> &[T] {
        // SAFETY: `len` values fit in the lines, which are initialized, and any bytes are a `T`.
        unsafe { std::slice::from_raw_parts(self.lines.as_ptr().cast(), self.len) }
    }
}
impl<T: Pod> std::ops::DerefMut for Aligned<T> {
    #[inline(always)]
    fn deref_mut(&mut self) -> &mut [T] {
        // SAFETY: as above.
        unsafe { std::slice::from_raw_parts_mut(self.lines.as_mut_ptr().cast(), self.len) }
    }
}

/// Windows are packed for about this many values at a time, to stay in the cache. Without `std` the
/// memory is likely to be scarcer than any cache.
const CONV_BLOCK: usize = if cfg!(feature = "std") { 64 * 1024 } else { 1024 };

pub(super) struct Ptr<T = f32>(pub *mut T);
unsafe impl<T: Send> Send for Ptr<T> {}
unsafe impl<T: Send> Sync for Ptr<T> {}
impl<T> Ptr<T> {
    #[inline(always)]
    pub fn get(&self) -> *mut T {
        self.0
    }
    /// # Safety
    /// The elements exist, and no other task uses them meanwhile.
    #[allow(clippy::mut_from_ref)]
    pub unsafe fn part(&self, at: usize, len: usize) -> &mut [T] {
        unsafe { std::slice::from_raw_parts_mut(self.0.add(at), len) }
    }
}

/// Output rows per packed block when windows have `k` values, and the number of blocks.
fn conv_rows(c: &Conv, k: usize) -> (usize, usize) {
    let rows = (CONV_BLOCK / (k * c.lw()).max(1)).clamp(1, c.lh());
    (rows, c.lh().div_ceil(rows))
}

/// Walks line `r` (kernel value `(ch, ky, kx)`) of the windows of `rows` output rows from `y0`:
/// `f(dy, lo, hi, src)` says that output columns `lo..hi` of row `y0 + dy` read the image from
/// offset `src` on, one stride apart, and that the other columns read padding.
#[inline(always)]
fn conv_line(
    c: &Conv,
    r: usize,
    y0: usize,
    rows: usize,
    mut f: impl FnMut(usize, usize, usize, usize),
) {
    let lw = c.lw();
    let (ch, ky, kx) = (r / (c.kh * c.kw), r / c.kw % c.kh, r % c.kw);
    let lo = c.padding.saturating_sub(kx).div_ceil(c.stride).min(lw);
    let hi = (c.w + c.padding)
        .checked_sub(kx + 1)
        .map_or(0, |last| last / c.stride + 1)
        .clamp(lo, lw);
    for dy in 0..rows {
        let iy = (y0 + dy) * c.stride + ky;
        if iy < c.padding || iy >= c.h + c.padding || lo == hi {
            f(dy, 0, 0, 0);
        } else {
            f(
                dy,
                lo,
                hi,
                (ch * c.h + iy - c.padding) * c.w + lo * c.stride + kx - c.padding,
            );
        }
    }
}

/// Packs lines `lines` of the windows of output rows `y0..y0 + rows` of one image as
/// `[lines, rows * lw]` into `cols`.
fn conv_pack(
    c: &Conv,
    img: &[f32],
    y0: usize,
    rows: usize,
    lines: std::ops::Range<usize>,
    cols: &mut [f32],
) {
    let (lw, s) = (c.lw(), c.stride);
    // Kernels one column wide read whole rows, so that a line is one run of the image. Copying it
    // row by row is slow when rows are short, as in a 1-D convolution with time in the rows.
    if c.kw == 1 && s == 1 && c.padding == 0 {
        for (r, line) in lines.zip(cols.chunks_exact_mut(rows * lw)) {
            let from = (r / c.kh * c.h + y0 + r % c.kh) * c.w;
            line.copy_from_slice(&img[from..][..rows * lw]);
        }
        return;
    }
    for (r, line) in lines.zip(cols.chunks_exact_mut(rows * lw)) {
        conv_line(c, r, y0, rows, |dy, lo, hi, src| {
            let dst = &mut line[dy * lw..][..lw];
            dst[..lo].fill(0.0);
            dst[hi..].fill(0.0);
            if s == 1 {
                dst[lo..hi].copy_from_slice(&img[src..][..hi - lo]);
            } else {
                conv::take_every(&mut dst[lo..hi], &img[src.min(img.len())..], s);
            }
        });
    }
}

/// Adjoint of [`conv_pack`]: adds the packed lines back into the image, of which `img` starts at
/// offset `base`.
fn conv_unpack_add(
    c: &Conv,
    img: &mut [f32],
    base: usize,
    y0: usize,
    rows: usize,
    lines: std::ops::Range<usize>,
    cols: &[f32],
) {
    let (lw, s) = (c.lw(), c.stride);
    for (r, line) in lines.zip(cols.chunks_exact(rows * lw)) {
        conv_line(c, r, y0, rows, |dy, lo, hi, src| {
            let from = &line[dy * lw + lo..dy * lw + hi];
            if lo == hi {
                return;
            }
            let dst = &mut img[src - base..];
            if s == 1 {
                dst.iter_mut().zip(from).for_each(|(d, &v)| *d += v);
            } else {
                conv::add_every(dst, from, s);
            }
        });
    }
}

/// Calls `f(window, offset of its first value)` for every window of one `h x w` plane.
#[inline(always)]
fn pool_windows(w: &Windows, mut f: impl FnMut(usize, usize)) {
    let lw = w.lw();
    for y in 0..w.lh() {
        for x in 0..lw {
            f(y * lw + x, y * w.stride * w.w + x * w.stride);
        }
    }
}

/// Taylor coefficients of `erf(x) / x` in powers of `x^2`, highest first, for `|x| < 0.5`.
pub(crate) const ERF_SMALL: [f32; 7] = [
    -1.0 / 75600.0 * std::f32::consts::FRAC_2_SQRT_PI,
    1.0 / 9360.0 * std::f32::consts::FRAC_2_SQRT_PI,
    -1.0 / 1320.0 * std::f32::consts::FRAC_2_SQRT_PI,
    1.0 / 216.0 * std::f32::consts::FRAC_2_SQRT_PI,
    -1.0 / 42.0 * std::f32::consts::FRAC_2_SQRT_PI,
    1.0 / 10.0 * std::f32::consts::FRAC_2_SQRT_PI,
    -1.0 / 3.0 * std::f32::consts::FRAC_2_SQRT_PI,
];
/// Chebyshev fit of `erfc` (Numerical Recipes' `erfcc`), relative error below 1.2e-7: with
/// `t = 1 / (1 + z / 2)`, `erfc(z) = t exp(-z^2 + sum c[k] t^k)`, highest power first.
pub(crate) const ERFC: [f32; 10] = [
    0.170_872_77,
    -0.822_152_23,
    1.488_515_9,
    -1.135_204,
    0.278_868_07,
    -0.186_288_06,
    0.096_784_18,
    0.374_091_96,
    1.000_023_7,
    -1.265_512_2,
];

pub(crate) const GELU_A: f32 = 0.797_884_6; // sqrt(2 / pi)
pub(crate) const GELU_B: f32 = 0.044715;

/// Unlike `f32::max`, NaN if either is.
fn larger(x: f32, y: f32) -> f32 {
    if x > y || x.is_nan() { x } else { y }
}
fn smaller(x: f32, y: f32) -> f32 {
    if x < y || x.is_nan() { x } else { y }
}
fn pow_int(x: i32, y: i32) -> i32 {
    match (x, y) {
        (_, 0..) => x.wrapping_pow(y as u32),
        (1, _) => 1,
        (-1, _) => 1 - 2 * (y & 1),
        _ => 0,
    }
}

/// [`Backend::matmul`] in `f32` or `f64`, whose `zero` and `one` it is given, writing all of `out`.
fn product<T: Pod + Send + Sync>(a: &[T], b: &[T], out: &mut [T], d: MatMul, zero: T, one: T) {
    let MatMul {
        batch,
        m,
        k,
        n,
        ta,
        tb,
    } = d;
    assert!(a.len() >= batch * m * k && b.len() >= batch * k * n && out.len() == batch * m * n);
    if k == 0 {
        return out.fill(zero);
    }
    let (a_rs, a_cs) = if ta { (1, m) } else { (k, 1) };
    let (b_rs, b_cs) = if tb { (1, k) } else { (n, 1) };
    let ptr = Ptr(out.as_mut_ptr());
    let run = |i: usize, par: crate::gemm::Parallelism| {
        // SAFETY: the assert above bounds both inputs; batches write disjoint m*n blocks of `out`.
        unsafe {
            crate::gemm::gemm(
                m,
                n,
                k,
                ptr.get().add(i * m * n),
                1,
                n as isize,
                false,
                a.as_ptr().add(i * m * k),
                a_cs as isize,
                a_rs as isize,
                b.as_ptr().add(i * k * n),
                b_cs as isize,
                b_rs as isize,
                zero,
                one,
                false,
                false,
                false,
                par,
            )
        }
    };
    let work = m * n * k;
    if batch >= 4 && batch * work > PAR {
        (0..batch)
            .into_par_iter()
            .for_each(|i| run(i, crate::gemm::Parallelism::None));
    } else {
        let par = if work > 64 * PAR / 8 {
            crate::gemm::Parallelism::Rayon(0)
        } else {
            crate::gemm::Parallelism::None
        };
        (0..batch).for_each(|i| run(i, par));
    }
}

/// Values of the inner axis for each task of [`product_by_inner`].
const INNER: usize = 4096;

/// A small result from a long inner axis, which has too few rows and columns to share out: each task multiplies a
/// part of that axis, and the parts are added in order, so that the threads do not change the bits.
fn product_by_inner(a: &[f32], b: &[f32], d: &MatMul, out: &mut [f32]) {
    let &MatMul { m, k, n, ta, tb, .. } = d;
    assert!(a.len() >= m * k && b.len() >= k * n && out.len() == m * n);
    let tasks = k.div_ceil(INNER);
    let mut parts = vec![0.0f32; tasks * m * n];
    let to = Ptr(parts.as_mut_ptr());
    // Between columns, between rows, and from one place of the inner axis to the next.
    let (ac, ar, ak) = if ta { (m, 1, m) } else { (1, k, 1) };
    let (bc, br, bk) = if tb { (k, 1, 1) } else { (1, n, n) };
    threads::spread(tasks, |t| {
        let from = t * INNER;
        // SAFETY: the assert bounds everything; each task has a result of its own.
        unsafe {
            crate::gemm::gemm(
                m,
                n,
                INNER.min(k - from),
                to.get().add(t * m * n),
                1,
                n as isize,
                false,
                a.as_ptr().add(from * ak),
                ac as isize,
                ar as isize,
                b.as_ptr().add(from * bk),
                bc as isize,
                br as isize,
                0.0,
                1.0,
                false,
                false,
                false,
                crate::gemm::Parallelism::None,
            )
        }
    });
    out.copy_from_slice(&parts[..m * n]);
    for part in parts.chunks_exact(m * n).skip(1) {
        out.iter_mut().zip(part).for_each(|(o, v)| *o += v);
    }
}

/// `A W^T` for `m` rows of `k` values and `n` rows of weights: some rows of weights for each task, which
/// packs only those, instead of a product that all threads share.
fn product_by_parts(a: &[f32], w: &[f32], [m, k, n]: [usize; 3], out: &mut [f32]) {
    assert!(a.len() == m * k && w.len() == n * k && out.len() == m * n);
    let threads = crate::rayon::current_num_threads();
    let part = n.div_ceil(threads * 2).clamp(16, 256);
    let to = Ptr(out.as_mut_ptr());
    let run = |t: usize| {
        let rows = part.min(n - t * part);
        // SAFETY: the assert above bounds everything; each task writes the columns of its own weights.
        unsafe {
            crate::gemm::gemm(
                m,
                rows,
                k,
                to.get().add(t * part),
                1,
                n as isize,
                false,
                a.as_ptr(),
                1,
                k as isize,
                w.as_ptr().add(t * part * k),
                k as isize,
                1,
                0.0,
                1.0,
                false,
                false,
                false,
                crate::gemm::Parallelism::None,
            )
        }
    };
    (0..n.div_ceil(part)).into_par_iter().for_each(run);
}

/// [`Backend::gather`] for elements of any size, with `collapse`d axes.
pub(super) fn gather_into<T: Pod + Send + Sync>(a: &[T], sizes: &[usize], st: &[usize], out: &mut [T]) {
    for_rows(out, sizes[sizes.len() - 1], |s, c| gather_rows(a, sizes, st, s, c));
}

/// Transposes: element `c` of row `r` of `out` is `a[c * step + r]`.
fn turn<T: Pod>(a: &[T], step: usize, out: &mut [T], row: usize) {
    fn few<T: Pod, const N: usize>(a: &[T], step: usize, out: &mut [T]) {
        let rows = out.len() / N;
        let from: [&[T]; N] = std::array::from_fn(|c| &a[c * step..][..rows]);
        for (r, line) in out.as_chunks_mut::<N>().0.iter_mut().enumerate() {
            for (o, a) in line.iter_mut().zip(from) {
                *o = a[r];
            }
        }
    }
    match row {
        2 => return few::<T, 2>(a, step, out),
        3 => return few::<T, 3>(a, step, out),
        4 => return few::<T, 4>(a, step, out),
        _ => {}
    }
    // Lines a power of two apart fall in the same few places of the cache, so each is read once, into
    // a block next to the others.
    const N: usize = 16;
    let mut block = [T::zeroed(); N * N];
    for (r, lines) in out.chunks_mut(N * row).enumerate() {
        let rows = lines.len() / row;
        for c in (0..row).step_by(N) {
            let columns = N.min(row - c);
            for k in 0..columns {
                block[k * N..][..rows].copy_from_slice(&a[(c + k) * step + r * N..][..rows]);
            }
            for (i, line) in lines.chunks_exact_mut(row).enumerate() {
                let line = &mut line[c..c + columns];
                line.iter_mut().zip(block[i..].iter().step_by(N)).for_each(|(o, &x)| *o = x);
            }
        }
    }
}

/// The rows of [`gather_into`] from element `s` on.
fn gather_rows<T: Pod>(a: &[T], sizes: &[usize], st: &[usize], s: usize, out: &mut [T]) {
    let last = sizes.len() - 1;
    let (row, step) = (sizes[last], st[last]);
    if last > 0 && st[last - 1] == 1 && step > 1 {
        // Consecutive rows are the columns of the source.
        let (mut line, mut rest) = (s / row, out);
        while !rest.is_empty() {
            let run = (sizes[last - 1] - line % sizes[last - 1]).min(rest.len() / row);
            let (part, after) = rest.split_at_mut(run * row);
            turn(&a[row_offset(line, &sizes[..last], &st[..last])..], step, part, row);
            line += run;
            rest = after;
        }
        return;
    }
    for (i, line) in out.chunks_mut(row).enumerate() {
        let src = &a[row_offset(s / row + i, &sizes[..last], &st[..last])..];
        match step {
            1 => line.copy_from_slice(&src[..row]),
            0 => line.fill(src[0]),
            _ => line
                .iter_mut()
                .zip(src.iter().step_by(step))
                .for_each(|(o, &x)| *o = x),
        }
    }
}

/// [`Backend::fold`] in `f32` or `f64`.
fn fold_into<T: Pod + Send + Sync + std::ops::AddAssign>(a: &[T], out: &mut [T], f: Fold) {
    let [l0, l1, l2] = f.windows();
    let [k0, k1, k2] = f.kernel;
    let ([_, h, w], [s0, s1, s2], [d0, d1, d2]) = (f.size, f.stride, f.dilation);
    let (plane, window) = (h * w * f.size[0], k0 * k1 * k2);
    out.fill(T::zeroed());
    if out.is_empty() {
        return;
    }
    // One task per channel of an image, so that writes never overlap.
    out.par_chunks_mut(plane).enumerate().for_each(|(p, img)| {
        let (n, ch) = (p / f.c, p % f.c);
        for a0 in 0..l0 {
            for a1 in 0..l1 {
                for a2 in 0..l2 {
                    let win = ((n * l0 + a0) * l1 + a1) * l2 + a2;
                    let src = &a[(win * f.c + ch) * window..][..window];
                    for (r, row) in src.chunks_exact(k2).enumerate() {
                        let (y, x) = (a0 * s0 + r / k1 * d0, a1 * s1 + r % k1 * d1);
                        let base = (y * h + x) * w + a2 * s2;
                        for (b, &v) in row.iter().enumerate() {
                            img[base + b * d2] += v;
                        }
                    }
                }
            }
        }
    });
}

#[cfg(all(feature = "std", not(windows)))]
fn linux_memory() -> Option<crate::DeviceMemory> {
    let text = std::fs::read_to_string("/proc/meminfo").ok()?;
    let read = |key: &str| {
        let line = text.lines().find_map(|l| l.strip_prefix(key))?;
        Some(line.split_whitespace().next()?.parse::<u64>().ok()? << 10)
    };
    let (mut total, mut free) = (read("MemTotal:")?, read("MemAvailable:")?);
    let groups = std::fs::read_to_string("/proc/self/cgroup").unwrap_or_default();
    for (limit, left) in group_limits(&groups, std::path::Path::new("/sys/fs/cgroup")) {
        (total, free) = (total.min(limit), free.min(left));
    }
    Some(crate::DeviceMemory { total, free })
}

/// What containers and services let this process use: for each limit on its groups, the bytes and how many are left. The
/// files in the page cache count as free, as in `MemAvailable`. `groups` is `/proc/self/cgroup` and `root` where the
/// groups are mounted.
#[cfg(all(feature = "std", not(windows)))]
fn group_limits(groups: &str, root: &std::path::Path) -> Vec<(u64, u64)> {
    let mut found = Vec::new();
    for line in groups.lines() {
        let mut parts = line.splitn(3, ':').skip(1);
        let (Some(kind), Some(path)) = (parts.next(), parts.next()) else { continue };
        // The names of the second version, whose groups have no kind, and those of the first one.
        let (root, limit, used, cached) = match kind {
            "" => (root.to_path_buf(), "memory.max", "memory.current", ["active_file ", "inactive_file "]),
            k if k.split(',').any(|k| k == "memory") => {
                let names = ["total_active_file ", "total_inactive_file "];
                (root.join("memory"), "memory.limit_in_bytes", "memory.usage_in_bytes", names)
            }
            _ => continue,
        };
        // Inside a container the path may be that of the host, which is not there: then the root is its own group.
        let own = root.join(path.trim_start_matches('/'));
        for dir in own.ancestors().take_while(|dir| dir.starts_with(&root)) {
            let read = |name: &str| std::fs::read_to_string(dir.join(name)).ok();
            let number = |name: &str| read(name)?.trim().parse::<u64>().ok();
            let (Some(limit), Some(used)) = (number(limit), number(used)) else { continue };
            let stat = read("memory.stat").unwrap_or_default();
            let value = |key: &str| stat.lines().find_map(|l| l.strip_prefix(key)?.trim().parse::<u64>().ok());
            let cached: u64 = cached.iter().filter_map(|key| value(key)).sum();
            found.push((limit, limit.saturating_sub(used.saturating_sub(cached))));
        }
    }
    found
}

#[cfg(all(feature = "std", windows))]
fn windows_memory() -> Option<crate::DeviceMemory> {
    /// `MEMORYSTATUSEX` of `sysinfoapi.h`.
    #[repr(C)]
    #[derive(Default)]
    struct Status {
        length: u32,
        load: u32,
        total: u64,
        available: u64,
        others: [u64; 5],
    }
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GlobalMemoryStatusEx(status: *mut Status) -> i32;
    }
    let mut status = Status { length: size_of::<Status>() as u32, ..Default::default() };
    // SAFETY: the struct has the layout and the length that the function asks for.
    let known = unsafe { GlobalMemoryStatusEx(&mut status) } != 0;
    known.then_some(crate::DeviceMemory { total: status.total, free: status.available })
}

impl Backend for Cpu {
    fn computes_64(&self) -> bool {
        true
    }
    fn name(&self) -> String {
        format!(
            "CPU ({}, {} threads)",
            std::env::consts::ARCH,
            crate::rayon::current_num_threads()
        )
    }
    #[cfg(feature = "std")]
    fn memory(&self) -> Option<crate::DeviceMemory> {
        #[cfg(windows)]
        return windows_memory();
        // Without the file, on other systems, nobody knows.
        #[cfg(not(windows))]
        linux_memory()
    }
    fn upload(&self, words: Vec<u32>) -> Buf {
        Arc::new(Data {
            values: bytemuck::cast_vec(words),
            pooled: false,
        })
    }
    #[cfg(feature = "std")]
    fn upload_mapped(
        &self,
        map: &Arc<crate::io::Mapping>,
        offset: usize,
        bytes: usize,
    ) -> Option<Buf> {
        if bytes == 0 {
            return Some(Arc::new(Data {
                values: Vec::new(),
                pooled: false,
            }));
        }
        let end = offset.checked_add(bytes)?;
        if end > map.len() || !bytes.is_multiple_of(4) || !offset.is_multiple_of(4) {
            return None;
        }
        let addr = (map.as_bytes().as_ptr() as usize).checked_add(offset)?;
        if !addr.is_multiple_of(4) {
            return None;
        }
        Some(Arc::new(Mapped {
            map: map.clone(),
            offset,
            words: bytes / 4,
        }))
    }
    fn host<'a>(&self, a: &'a Buf) -> Option<&'a [u32]> {
        Some(view(a))
    }
    fn concat(&self, a: &Buf, b: &Buf, outer: usize, na: usize, nb: usize) -> Option<Buf> {
        let _span = host("concat");
        let (a, b) = (data(a), data(b));
        let row = na + nb;
        let mut out = scratch(outer * row);
        for_rows(&mut out, row.max(1), |s, c| {
            for (i, line) in c.chunks_exact_mut(row).enumerate() {
                let (x, y) = line.split_at_mut(na);
                x.copy_from_slice(&a[(s / row + i) * na..][..na]);
                y.copy_from_slice(&b[(s / row + i) * nb..][..nb]);
            }
        });
        Some(buf(out))
    }
    fn download(&self, a: &Buf, words: usize) -> Vec<u32> {
        view(a)[..words].to_vec()
    }

    fn cast(&self, a: &Buf, from: DType, to: DType, len: usize) -> Buf {
        let _span = host("cast");
        use DType::*;
        if from.bits() == Some(64) || to.bits() == Some(64) {
            return wide::cast(a, from, to, len);
        }
        match (from, to) {
            (F32, I32) => convert(a, len, |x: &[f32], y: &mut [i32]| {
                y.iter_mut().zip(x).for_each(|(y, &x)| *y = x as i32)
            }),
            (I32, F32) => convert(a, len, |x: &[i32], y: &mut [f32]| {
                y.iter_mut().zip(x).for_each(|(y, &x)| *y = x as f32)
            }),
            (F16, F32) => convert(a, len, |x: &[f16], y| x.convert_to_f32_slice(y)),
            (F32, F16) => convert(a, len, curve::to_half),
            (BF16, F32) => convert(a, len, |x: &[bf16], y| x.convert_to_f32_slice(y)),
            (F32, BF16) => convert(a, len, |x, y: &mut [bf16]| y.convert_from_f32_slice(x)),
            (U8 | Bool, I32) => convert(a, len, |x: &[u8], y: &mut [i32]| {
                y.iter_mut().zip(x).for_each(|(y, &x)| *y = x as i32)
            }),
            (I32, U8) => convert(a, len, |x: &[i32], y: &mut [u8]| {
                y.iter_mut().zip(x).for_each(|(y, &x)| *y = x as u8)
            }),
            (I32, Bool) => convert(a, len, |x: &[i32], y: &mut [u8]| {
                y.iter_mut().zip(x).for_each(|(y, &x)| *y = (x != 0) as u8)
            }),
            (U32, I32) => convert(a, len, |x: &[u32], y: &mut [i32]| {
                y.iter_mut()
                    .zip(x)
                    .for_each(|(y, &x)| *y = x.min(i32::MAX as u32) as i32)
            }),
            (I32, U32) => convert(a, len, |x: &[u32], y: &mut [u32]| y.copy_from_slice(x)),
            (_, F32 | I32) if from.bits().is_some_and(|b| b < 32) => {
                let bits = from.bits().unwrap();
                let codes = view::<u32>(a);
                typed(len, |out: &mut [u32]| {
                    for_rows(out, 1, |s, c| {
                        for (k, o) in c.iter_mut().enumerate() {
                            let at = (s + k) * bits;
                            let code = codes[at / 32] >> (at % 32) & (u32::MAX >> (32 - bits));
                            *o = elements::widen(from, code);
                        }
                    })
                })
            }
            (F32 | I32, _) if to.bits().is_some_and(|b| b < 32) => {
                let bits = to.bits().unwrap();
                let per = 32 / bits;
                let x = &view::<u32>(a)[..len];
                typed(to.words(len), |out: &mut [u32]| {
                    for_rows(out, 1, |s, c| {
                        for (k, o) in c.iter_mut().enumerate() {
                            let first = (s + k) * per;
                            let part = &x[first.min(len)..(first + per).min(len)];
                            *o = part
                                .iter()
                                .enumerate()
                                .fold(0, |w, (e, &v)| w | elements::narrow(to, v) << (e * bits));
                        }
                    })
                })
            }
            (_, F32) if from.is_quantized() => {
                let (block, size) = from.block();
                let bytes = &view::<u8>(a)[..from.bytes(len)];
                typed(len, |out| {
                    for_rows(out, block, |s, c| {
                        let bytes = &bytes[s / block * size..][..c.len() / block * size];
                        quant::dequantize(from, bytes, c)
                    })
                })
            }
            _ => unreachable!("no direct conversion from {from:?} to {to:?}"),
        }
    }

    fn unary(&self, op: Unary, a: &Buf, len: usize) -> Buf {
        let _span = host("unary");
        curve::unary(op, Source::of(a, len))
    }

    fn compare(&self, ty: DType, how: Relation, xy: [&Buf; 2], shape: &[usize], sx: &[usize], sy: &[usize]) -> Option<Buf> {
        let _span = host("compare");
        Some(choice::compare(ty, how, xy, shape, sx, sy))
    }

    fn choose(&self, c: &Buf, ab: [&Buf; 2], shape: &[usize], strides: [&[usize]; 3]) -> Option<Buf> {
        let _span = host("choose");
        Some(choice::choose(c, ab, shape, strides))
    }

    fn curve(&self, c: Bent, a: &Buf, g: Option<&Buf>, len: usize) -> Option<Buf> {
        let _span = host("curve");
        Some(match g {
            Some(g) => curve::slope(c, &data(a)[..len], data(g)),
            None => curve::curve(c, Source::of(a, len)),
        })
    }

    fn halves(&self, f: Small, ty: DType, x: &Buf, y: Option<&Buf>, len: usize) -> Option<Buf> {
        let _span = host("halves");
        Some(halves::halves(f, ty, x, y, len))
    }

    fn pair(
        &self,
        f: Pair,
        [a, b]: [&Buf; 2],
        at: [usize; 2],
        shape: &[usize],
        sa: &[usize],
        sb: &[usize],
    ) -> Option<Buf> {
        let _span = host("pair");
        Some(curve::pair(f, &data(a)[at[0]..], &data(b)[at[1]..], shape, sa, sb))
    }

    fn binary(
        &self,
        ty: DType,
        op: Binary,
        a: &Buf,
        b: &Buf,
        shape: &[usize],
        sa: &[usize],
        sb: &[usize],
    ) -> Buf {
        let _span = host("binary");
        if ty.bits() == Some(64) {
            return wide::binary(ty, op, a, b, shape, sa, sb);
        }
        if ty == DType::I32 {
            return match op {
                Binary::Add => zip(a, b, shape, sa, sb, i32::wrapping_add),
                Binary::Sub => zip(a, b, shape, sa, sb, i32::wrapping_sub),
                Binary::Mul => zip(a, b, shape, sa, sb, i32::wrapping_mul),
                Binary::Eq => zip(a, b, shape, sa, sb, |x: i32, y| (x == y) as i32),
                Binary::Lt => zip(a, b, shape, sa, sb, |x: i32, y| (x < y) as i32),
                Binary::Le => zip(a, b, shape, sa, sb, |x: i32, y| (x <= y) as i32),
                Binary::Max => zip(a, b, shape, sa, sb, i32::max),
                Binary::Min => zip(a, b, shape, sa, sb, i32::min),
                Binary::Keep => zip(a, b, shape, sa, sb, |x: i32, y| if y != 0 { x } else { 0 }),
                Binary::Pow => zip(a, b, shape, sa, sb, pow_int),
                Binary::Rem | Binary::Quotient | Binary::Modulo => whole::divide(op, a, b, shape, sa, sb),
                Binary::And => zip(a, b, shape, sa, sb, |x: i32, y| x & y),
                Binary::Or => zip(a, b, shape, sa, sb, |x: i32, y| x | y),
                Binary::Xor => zip(a, b, shape, sa, sb, |x: i32, y| x ^ y),
                Binary::Shl => zip(a, b, shape, sa, sb, |x: i32, y: i32| x.checked_shl(y as u32).unwrap_or(0)),
                Binary::Shr => zip(a, b, shape, sa, sb, |x: i32, y: i32| x >> (y as u32).min(31)),
                Binary::Div | Binary::Atan2 => unreachable!("integers {op:?} as floats"),
            };
        }
        let one = |yes: bool| if yes { 1.0 } else { 0.0 };
        match op {
            Binary::Add => zip(a, b, shape, sa, sb, |x: f32, y| x + y),
            Binary::Sub => zip(a, b, shape, sa, sb, |x: f32, y| x - y),
            Binary::Mul => zip(a, b, shape, sa, sb, |x: f32, y| x * y),
            Binary::Div => zip(a, b, shape, sa, sb, |x: f32, y| x / y),
            Binary::Eq => zip(a, b, shape, sa, sb, |x: f32, y| one(x == y)),
            Binary::Lt => zip(a, b, shape, sa, sb, |x: f32, y| one(x < y)),
            Binary::Le => zip(a, b, shape, sa, sb, |x: f32, y| one(x <= y)),
            Binary::Max => zip(a, b, shape, sa, sb, larger),
            Binary::Min => zip(a, b, shape, sa, sb, smaller),
            Binary::Pow | Binary::Atan2 | Binary::Rem => curve::binary(op, data(a), data(b), shape, sa, sb),
            Binary::Keep => zip(a, b, shape, sa, sb, |x: f32, y| if y != 0.0 { x } else { 0.0 }),
            Binary::And | Binary::Or | Binary::Xor | Binary::Shl | Binary::Shr | Binary::Quotient | Binary::Modulo => {
                unreachable!("{op:?} of floats")
            }
        }
    }

    fn optimize(&self, s: &super::Step, w: &mut Buf, states: &mut [&mut Buf], g: &Buf, len: usize) -> bool {
        let _span = host("optimize");
        let mut own: Vec<&mut [f32]> = Vec::with_capacity(states.len());
        for b in states {
            if Arc::get_mut(b).is_none_or(|b| !b.is::<Data>()) {
                let mut copy = scratch(len);
                gather_into(&data(b)[..len], &[len], &[1], &mut copy);
                **b = buf(copy);
            }
            let own_data = Arc::get_mut(b).and_then(|b| b.downcast_mut::<Data>());
            own.push(&mut own_data.expect("a buffer made here").values[..len]);
        }
        let g = &data(g)[..len];
        if let Some(w) = Arc::get_mut(w).and_then(|w| w.downcast_mut::<Data>()) {
            super::optimize::on_host(s, &mut w.values[..len], None, &mut own, g);
            return true;
        }
        let mut new = scratch(len);
        super::optimize::on_host(s, &mut new, Some(&data(w)[..len]), &mut own, g);
        *w = buf(new);
        true
    }

    fn binary_into(&self, op: Binary, a: &mut Buf, b: &Buf, shape: &[usize], sb: &[usize]) -> bool {
        let _span = host("binary");
        let Some(a) = Arc::get_mut(a).and_then(|a| a.downcast_mut::<Data>()) else {
            return false;
        };
        let (a, b) = (&mut a.values[..shape.iter().product()], data(b));
        match op {
            Binary::Add => update(a, b, shape, sb, |x, y| x + y),
            Binary::Sub => update(a, b, shape, sb, |x, y| x - y),
            Binary::Mul => update(a, b, shape, sb, |x, y| x * y),
            Binary::Div => update(a, b, shape, sb, |x, y| x / y),
            _ => return false,
        }
        true
    }

    fn reduce(&self, ty: DType, op: Reduce, a: &Buf, outer: usize, n: usize, inner: usize) -> Buf {
        let _span = host("reduce");
        if ty.bits() == Some(64) {
            return wide::reduce(ty, op, a, [outer, n, inner]);
        }
        if ty == DType::I32 {
            return match op {
                Reduce::Sum => fold_i32(a, [outer, n, inner], 0, i32::wrapping_add),
                Reduce::Max => fold_i32(a, [outer, n, inner], i32::MIN, i32::max),
                Reduce::Min => fold_i32(a, [outer, n, inner], i32::MAX, i32::min),
                Reduce::Prod => fold_i32(a, [outer, n, inner], 1, i32::wrapping_mul),
            };
        }
        if let Some(y) = aggregate::aggregate(a, &Aggregate::of(ty, op, [outer, n, inner])) {
            return y;
        }
        // Lines without elements.
        let empty = match op {
            Reduce::Sum => 0.0,
            Reduce::Max => f32::NEG_INFINITY,
            Reduce::Min => f32::INFINITY,
            Reduce::Prod => 1.0,
        };
        buf(vec![empty; outer * inner])
    }

    fn aggregate(&self, a: &Buf, s: &Aggregate) -> Option<Buf> {
        let _span = host("aggregate");
        aggregate::aggregate(a, s)
    }

    fn arg_extreme(&self, ty: DType, a: &Buf, outer: usize, n: usize, inner: usize, min: bool) -> Option<Buf> {
        let _span = host("arg_extreme");
        let len = outer * n * inner;
        fn run<T: Pod + PartialOrd + Send + Sync>(a: &[T], out: &mut [u32], dims: [usize; 2], min: bool) {
            if min {
                arg::arg_extreme::<true, T>(a, out, dims)
            } else {
                arg::arg_extreme::<false, T>(a, out, dims)
            }
        }
        Some(typed(outer * inner, |out: &mut [u32]| match ty {
            DType::F32 => run(&data(a)[..len], out, [n, inner], min),
            DType::I32 => run(&view::<i32>(a)[..len], out, [n, inner], min),
            DType::F64 => run(&wide::read::<f64>(a, len), out, [n, inner], min),
            DType::I64 => run(&wide::read::<i64>(a, len), out, [n, inner], min),
            DType::U64 => run(&wide::read::<u64>(a, len), out, [n, inner], min),
            _ => unreachable!("{ty:?} is not a type operations compute in"),
        }))
    }

    fn gather(&self, a: &Buf, v: &View) -> Buf {
        let _span = host("gather");
        let (mut sizes, [mut st]) = collapse(&v.sizes, [&v.strides]);
        let pairs = wide::is_pairs(&sizes, &st, v.offset);
        if !pairs && let Some(later) = pending::gather(a, v, sizes.clone(), st.clone()) {
            return later;
        }
        let a = &data(a)[v.offset..];
        let mut out = scratch(v.len());
        if pairs {
            sizes.pop();
            st.pop();
            st.iter_mut().for_each(|s| *s /= 2);
            let pairs = a.as_chunks::<2>().0;
            gather_into(pairs, &sizes, &st, out.as_chunks_mut::<2>().0);
        } else {
            gather_into(a, &sizes, &st, &mut out);
        }
        buf(out)
    }

    fn scatter(&self, a: &Buf, v: &View, len: usize) -> Buf {
        let _span = host("scatter");
        let a = data(a);
        let (sizes, [st]) = collapse(&v.sizes, [&v.strides]);
        let last = sizes.len() - 1;
        let (row, step) = (sizes[last], st[last]);
        let mut out = zeroed(len);
        if !v.is_empty() {
            for (r, src) in a[..v.len()].chunks(row).enumerate() {
                let dst = &mut out[v.offset + row_offset(r, &sizes[..last], &st[..last])..];
                if step == 1 {
                    dst[..row].copy_from_slice(src);
                } else {
                    src.iter().enumerate().for_each(|(j, &x)| dst[j * step] = x);
                }
            }
        }
        buf(out)
    }

    fn matmul(&self, a: &Buf, b: &Buf, d: MatMul) -> Buf {
        let _span = host("matmul");
        let (a, b) = (data(a), data(b));
        let mkn = [d.m, d.k, d.n];
        if d.batch * d.m * d.n == 1 {
            return buf(vec![cpu_vector::dot(&a[..d.k], &b[..d.k])]);
        }
        let mut out = scratch(d.batch * d.m * d.n);
        if d.batch == 1 && d.k >= 4 * INNER && d.m * d.n <= INNER && d.m * d.n * d.k >= 1 << 22 {
            product_by_inner(a, b, &d, &mut out);
        } else if d.batch == 1 && !d.ta && d.tb && cpu_float::wins(mkn) {
            cpu_float::product(&a[..d.m * d.k], b, mkn, &mut out);
        } else if d.batch == 1 && !d.ta && d.tb && d.m * d.k * d.n > 8 * PAR {
            product_by_parts(&a[..d.m * d.k], &b[..d.n * d.k], mkn, &mut out);
        } else {
            product(a, b, &mut out, d, 0.0, 1.0);
        }
        buf(out)
    }

    /// Only `BF16`, where the CPU has instructions for it; [`Backend::half_products`] stays false, so that
    /// `autocast` goes on in `F32`, which keeps more digits.
    #[cfg(all(target_arch = "x86_64", feature = "std"))]
    fn matmul_half(&self, a: &Buf, b: &Buf, [of, to]: [DType; 2], d: MatMul) -> Option<Buf> {
        if of != DType::BF16 || !super::cpu_brain::wins(&d) {
            return None;
        }
        let _span = host("matmul_half");
        let [left, right, len] = [d.m * d.k, d.k * d.n, d.m * d.n];
        let (a, b) = (&view::<bf16>(a)[..d.batch * left], &view::<bf16>(b)[..d.batch * right]);
        Some(kept_sums(to, d.batch * len, |keep| {
            for i in 0..d.batch {
                let (a, b) = (&a[i * left..][..left], &b[i * right..][..right]);
                super::cpu_brain::product(a, b, &d, |from, sums| keep(i * len + from, sums));
            }
        }))
    }
    #[cfg(all(target_arch = "x86_64", feature = "std"))]
    fn conv(&self, a: &Buf, b: &Buf, [of, to]: [DType; 2], c: &Convolution, pass: Pass) -> Option<Buf> {
        if of != DType::BF16 || pass != Pass::Forward || !super::cpu_brain::conv_wins(c) {
            return None;
        }
        let _span = host("conv");
        let [image, kernel, result] = c.lens();
        let (x, w) = (&view::<bf16>(a)[..image], &view::<bf16>(b)[..kernel]);
        Some(kept_sums(to, result, |keep| super::cpu_brain::conv(x, w, c, keep)))
    }

    fn select(&self, a: &Buf, idx: &[u32], width: usize) -> Buf {
        let _span = host("select");
        let a = data(a);
        let mut out = scratch(idx.len() * width);
        if width == 1 {
            for_rows(&mut out, 1, |s, c| c.iter_mut().zip(&idx[s..]).for_each(|(o, &i)| *o = a[i as usize]));
        } else {
            for_rows(&mut out, width.max(1), |s, c| {
                for (line, &i) in c.chunks_mut(width).zip(&idx[s / width..]) {
                    line.copy_from_slice(&a[i as usize * width..][..width]);
                }
            });
        }
        buf(out)
    }

    fn select_indexed(&self, a: &Buf, idx: &Buf, count: usize, width: usize) -> Option<Buf> {
        let _span = host("select_indexed");
        Some(self.select(a, &view::<u32>(idx)[..count], width))
    }

    fn select_reduce(&self, op: Reduce, a: &Buf, idx: &[u32], rows: usize, width: usize) -> Buf {
        let _span = host("select_reduce");
        fn run(a: &[f32], idx: &[u32], out: &mut [f32], width: usize, f: impl Fn(f32, f32) -> f32 + Sync) {
            let rows = out.len() / width;
            assert!(idx.iter().all(|&i| (i as usize) < rows), "a row out of the {rows}");
            // Each task owns some rows and looks for them in all the indices, which pays if the rows
            // are long. The entries of a row are combined in order.
            let tasks = if a.len() < PAR || width < 16 { 1 } else { crate::rayon::current_num_threads() };
            let per = rows.div_ceil(tasks);
            out.par_chunks_mut(per * width).enumerate().for_each(|(t, out)| {
                let own = t * per..t * per + out.len() / width;
                for (src, &i) in a.chunks(width).zip(idx).filter(|(_, i)| own.contains(&(**i as usize))) {
                    let out = &mut out[(i as usize - own.start) * width..][..width];
                    out.iter_mut().zip(src).for_each(|(o, &x)| *o = f(*o, x));
                }
            });
        }
        let a = data(a);
        let mut out = vec![op.identity(); rows * width];
        if out.is_empty() {
            return buf(out);
        }
        let o = &mut out[..];
        match op {
            Reduce::Sum => run(a, idx, o, width, |x, y| x + y),
            Reduce::Prod => run(a, idx, o, width, |x, y| x * y),
            Reduce::Max => run(a, idx, o, width, |x, y| if y > x || y.is_nan() { y } else { x }),
            Reduce::Min => run(a, idx, o, width, |x, y| if y < x || y.is_nan() { y } else { x }),
        }
        buf(out)
    }

    fn argsort(&self, keys: &Buf, lines: usize, n: usize) -> Option<Buf> {
        let _span = host("argsort");
        let s = Sort { ty: DType::I32, lines, n, first: 0, count: n, descending: false };
        let [_, order] = sort::sort(keys, &s, false);
        Some(order)
    }

    fn sort(&self, a: &Buf, s: &Sort) -> Option<[Buf; 2]> {
        let _span = host("sort");
        Some(sort::sort(a, s, true))
    }

    fn number_runs(&self, ty: DType, sorted: &Buf, n: usize) -> Option<Buf> {
        let _span = host("number_runs");
        Some(sort::number_runs(ty, sorted, n))
    }
    fn undo_sort(&self, order: &Buf, run: &Buf, n: usize, runs: usize) -> Option<[Buf; 2]> {
        let _span = host("undo_sort");
        let (order, run) = (&view::<u32>(order)[..n], &view::<u32>(run)[..n]);
        let (mut each, mut starts) = (vec![0u32; n], vec![0u32; runs]);
        for (i, (&at, &r)) in order.iter().zip(run).enumerate() {
            each[at as usize] = r;
            if i == 0 || run[i - 1] != r {
                starts[r as usize] = i as u32;
            }
        }
        Some([each, starts].map(|words| self.upload(words)))
    }

    fn scan(&self, a: &Buf, s: &Scan) -> Option<Buf> {
        let _span = host("scan");
        Some(scan::scan(a, s))
    }

    fn running_extreme(&self, ty: DType, a: &Buf, shape: [usize; 3], min: bool) -> Option<[Buf; 2]> {
        let _span = host("running_extreme");
        Some(scan::running_extreme(ty, a, shape, min))
    }

    fn fold(&self, a: &Buf, f: Fold) -> Buf {
        let _span = host("fold");
        let mut out = scratch(f.len());
        fold_into(data(a), &mut out, f);
        buf(out)
    }

    fn custom(&self, k: &Kernel, inputs: &[&Buf], params: &[u32], out_words: usize) -> Option<Buf> {
        // Into memory that need not be 0 first.
        if let Some(draw) = super::random::Draw::of(k) {
            let input = inputs.first().map(|b| view::<u32>(b)).unwrap_or_default();
            return Some(super::random::on_host(draw, input, params, out_words));
        }
        let _span = host("custom");
        let f = k.cpu.as_ref()?;
        let inputs: Vec<&[u32]> = inputs.iter().map(|b| view::<u32>(b)).collect();
        // Only trusted, full writers may see recycled storage.
        let own = match k.name.split_once('_') {
            Some(("move", _)) => super::movement::named(&k.name).is_some_and(|v| std::ptr::eq(v, k)),
            Some(("paired", _)) => super::paired::has(k),
            Some(("act", _)) => super::activations::has(k),
            Some(("channel", _)) => [channel_affine(), channel_slope(), channel_slope_sums()].iter().any(|v| std::ptr::eq(*v, k)),
            _ => super::sequences::own(k) || super::flags::is_own(k),
        };
        // The system gives pages that are 0 already, and larger results leave the cache anyway: zeros
        // of 2^24 values and a sum with them take 4.6 ms, against 10.8 writing them. Up to 2^21 it is
        // faster to write memory that was used before.
        if own && k.name == "move_line" && params == [0, 0] && out_words >= 1 << 22 {
            return Some(buf(vec![0.0; out_words]));
        }
        if own {
            return Some(typed(out_words, |out| f(&inputs, params, out)));
        }
        let mut out = vec![0u32; out_words];
        f(&inputs, params, &mut out);
        Some(buf(bytemuck::cast_vec(out)))
    }

    fn matmul_packed(&self, a: &Buf, w: &Buf, ty: DType, mkn: [usize; 3]) -> Option<Buf> {
        let _span = host("matmul_packed");
        let [m, k, n] = mkn;
        let a = &data(a)[..m * k];
        Some(typed(m * n, |out| match ty {
            DType::F16 => cpu_float::product::<f16>(a, view(w), mkn, out),
            DType::BF16 => cpu_float::product::<bf16>(a, view(w), mkn, out),
            _ => cpu_packed::quantized(ty, a, view(w), mkn, out),
        }))
    }

    fn norm_rows(&self, a: &Buf, s: &RowNorm) -> Option<Buf> {
        let _span = host("norm_rows");
        norms::norm_rows(a, s)
    }
    fn normalize_scaled(&self, a: &Buf, rows: usize, n: usize, eps: f32, s: Scaling) -> Option<Buf> {
        let _span = host("normalize_scaled");
        Some(norms::normalize_scaled(data(a), rows, n, eps, s))
    }
    fn normalize(&self, a: &Buf, rows: usize, n: usize, eps: f32) -> Option<Buf> {
        let _span = host("normalize");
        Some(fused::normalize(data(a), rows, n, eps))
    }

    fn depthwise(&self, a: &Buf, b: &Buf, f: Fold, pass: Pass) -> Option<Buf> {
        let _span = host("depthwise");
        Some(fused::depthwise(data(a), data(b), f, pass))
    }

    fn lstm_cell(&self, gates: &Buf, c: &Buf, peephole: Option<&Buf>, batch: usize, hidden: usize) -> Option<Buf> {
        let _span = host("lstm_cell");
        Some(fused::lstm_cell(data(gates), data(c), peephole.map(data), batch, hidden))
    }

    fn recurrent(&self, z: &Buf, w: &Buf, bias: &Buf, [h, c]: [&Buf; 2], r: Recurrence) -> Option<Buf> {
        let _span = host("recurrent");
        Some(super::cpu_recurrent::recurrent(data(z), data(w), data(bias), [data(h), data(c)], r, None))
    }
    fn recurrent_kept(&self, z: &Buf, w: &Buf, bias: &Buf, [h, c]: [&Buf; 2], r: Recurrence) -> Option<[Buf; 2]> {
        let _span = host("recurrent");
        Some(super::cpu_recurrent::recurrent_kept(data(z), data(w), data(bias), [data(h), data(c)], r))
    }
    fn recurrent_kept_grad(&self, kept: &Buf, w: &Buf, grad: &Buf, r: Recurrence) -> Option<[Buf; 3]> {
        let _span = host("recurrent_grad");
        Some(super::cpu_recurrent::recurrent_kept_grad(data(kept), data(w), data(grad), r))
    }
    fn recurrent_grad(&self, kept: &Buf, w: &Buf, grad: &Buf, r: Recurrence) -> Option<Buf> {
        let _span = host("recurrent_grad");
        Some(super::cpu_recurrent::recurrent_grad(data(kept), data(w), data(grad), r, None))
    }

    fn write(&self, dst: &mut Buf, src: &Buf, v: &View) -> bool {
        let _span = host("write");
        let Some(dst) = Arc::get_mut(dst).and_then(|d| d.downcast_mut::<Data>()) else {
            return false;
        };
        let src = &data(src)[..v.len()];
        let (sizes, [st]) = collapse(&v.sizes, [&v.strides]);
        let last = sizes.len() - 1;
        let (row, step) = (sizes[last], st[last]);
        for (r, src) in src.chunks_exact(row.max(1)).enumerate() {
            let dst = &mut dst.values[v.offset + row_offset(r, &sizes[..last], &st[..last])..];
            if step == 1 {
                dst[..row].copy_from_slice(src);
            } else {
                src.iter().enumerate().for_each(|(j, &x)| dst[j * step] = x);
            }
        }
        true
    }

    fn attention(&self, q: &Buf, k: &Buf, v: &Buf, a: &Attention) -> Option<Buf> {
        let _span = host("attention");
        sequence::attention(q, k, v, a)
    }

    fn attends_blocks(&self, dtype: DType) -> bool {
        dtype == DType::Q8_0
    }

    fn attention_rows(&self, q: &Buf, k: &Buf, v: &Buf, at: &Buf, a: &RowAttention) -> Option<Buf> {
        let _span = host("attention_rows");
        Some(sequence::attention_rows(q, k, v, view(at), a))
    }

    fn write_rows(&self, dst: &mut Buf, src: &Buf, at: &Buf, [heads, n, room, width]: [usize; 4]) -> bool {
        let _span = host("write_rows");
        let Some(dst) = Arc::get_mut(dst).and_then(|d| d.downcast_mut::<Data>()) else {
            return false;
        };
        let at: &[i32] = view(at);
        for (r, src) in data(src)[..heads * n * width].chunks_exact(width.max(1)).enumerate() {
            let last = at[2 * (r % n)] + at[2 * (r % n) + 1] - 1;
            dst.values[(r / n * room + last as usize) * width..][..width].copy_from_slice(src);
        }
        true
    }

    fn rms_norm(&self, x: &Buf, scale: Option<&Buf>, rows: usize, n: usize, eps: f32) -> Option<Buf> {
        let _span = host("rms_norm");
        Some(sequence::rms_norm(data(x), scale.map(data), rows, n, eps))
    }

    fn rope(&self, x: &Buf, cos: &Buf, sin: &Buf, r: &Rotary) -> Option<Buf> {
        let _span = host("rope");
        Some(sequence::rope(data(x), data(cos), data(sin), r))
    }

    fn swiglu(&self, gate: &Buf, up: &Buf, len: usize) -> Option<Buf> {
        let _span = host("swiglu");
        Some(sequence::swiglu(data(gate), data(up), len))
    }

    fn gated_delta(&self, qkv: [&Buf; 3], gates: [&Buf; 2], state: &Buf, d: Delta) -> Option<Buf> {
        let _span = host("gated_delta");
        Some(sequence::gated_delta(qkv.map(data), gates.map(data), data(state), d))
    }

    fn selective_scan(&self, udbc: [&Buf; 4], a: &Buf, state: &Buf, s: Selective) -> Option<Buf> {
        let _span = host("selective_scan");
        Some(sequence::selective_scan(udbc.map(data), data(a), data(state), s))
    }

    fn softmax(&self, a: &Buf, outer: usize, n: usize, inner: usize, log: bool) -> Option<Buf> {
        let _span = host("softmax");
        let a = &data(a)[..outer * n * inner];
        let mut out = scratch(a.len());
        let stream = a.len() >= SOFTMAX_STREAM;
        for_rows_worth(&mut out, n * inner, 400, |s, c| {
            softmax_to(&a[s..s + c.len()], c, n, inner, log, stream)
        });
        Some(buf(out))
    }

    fn convolve(&self, a: &Buf, b: &Buf, f: Fold, [out, groups]: [usize; 2], pass: Pass) -> Option<Buf> {
        let _span = host("convolve");
        groups::convolve(data(a), data(b), f, out, groups, pass)
    }

    fn convolution(&self, a: &Buf, b: &Buf, c: &Convolution, pass: Pass) -> Option<Buf> {
        let _span = host(match pass {
            Pass::Forward => "convolution",
            Pass::InputGrad => "convolution_input_grad",
            Pass::WeightGrad => "convolution_weight_grad",
        });
        conv::convolution(a, b, c, pass).or_else(|| depthwise::convolution(data(a), data(b), c, pass))
    }

    fn conv2d(&self, x: &Buf, weight: &Buf, c: Conv) -> Option<Buf> {
        let _span = host("conv2d");
        let (x, weight) = (data(x), data(weight));
        let (lh, lw) = (c.lh(), c.lw());
        let (image, k, l) = (c.c * c.h * c.w, c.c * c.kh * c.kw, lh * lw);
        assert!(x.len() >= c.n * image && weight.len() >= c.out * k);
        if k == 0 {
            return Some(buf(vec![0.0; c.n * c.out * l]));
        }
        #[cfg(feature = "std")]
        if winograd::pays(&c) {
            return Some(winograd::conv2d(&x[..c.n * image], &weight[..c.out * k], &c));
        }
        let mut out = scratch(c.n * c.out * l);
        // A block is a few output rows of one image. Its windows are packed as `[k, positions]`,
        // and their product with the kernel lands directly in the `[out, lh, lw]` layout. Read as
        // column-major matrices all three are contiguous, which is what `gemm` is fastest on.
        let (rows, blocks) = conv_rows(&c, k);
        let ptr = Ptr(out.as_mut_ptr());
        (0..c.n * blocks).into_par_iter().for_each_init(
            || vec![0.0f32; k * rows * lw],
            |cols, b| {
                let (i, y0) = (b / blocks, b % blocks * rows);
                let p = rows.min(lh - y0) * lw;
                let img = &x[i * image..][..image];
                conv_pack(&c, img, y0, p / lw, 0..k, &mut cols[..k * p]);
                // SAFETY: the assert above bounds the kernel, `cols` holds `k * p` values, and
                // blocks write disjoint `out x p` parts of `out`.
                unsafe {
                    crate::gemm::gemm(
                        p,
                        c.out,
                        k,
                        ptr.get().add(i * c.out * l + y0 * lw),
                        l as isize,
                        1,
                        false,
                        cols.as_ptr(),
                        p as isize,
                        1,
                        weight.as_ptr(),
                        k as isize,
                        1,
                        0.0,
                        1.0,
                        false,
                        false,
                        false,
                        crate::gemm::Parallelism::None,
                    )
                }
            },
        );
        Some(buf(out))
    }

    fn conv2d_input_grad(&self, g: &Buf, weight: &Buf, c: Conv) -> Option<Buf> {
        let _span = host("conv2d_input_grad");
        let (g, weight) = (data(g), data(weight));
        let (lh, lw) = (c.lh(), c.lw());
        let (plane, kk, l) = (c.h * c.w, c.kh * c.kw, lh * lw);
        let k = c.c * kk;
        assert!(g.len() >= c.n * c.out * l && weight.len() >= c.out * k);
        let mut out = scratch(c.n * c.c * plane);
        if out.is_empty() {
            return Some(buf(out));
        }
        // A task owns some channels of one image, so tasks write disjoint planes; images alone
        // would leave threads idle on small batches. A block of output rows multiplies its part
        // of the gradient by the kernel, `[lines, positions] = W^T G`, and adds the windows back
        // into the image. Blocks of one image overlap, so they run in order.
        let groups = (2 * crate::rayon::current_num_threads())
            .div_ceil(c.n)
            .clamp(1, c.c);
        let per = c.c.div_ceil(groups);
        let groups = c.c.div_ceil(per);
        let (rows, blocks) = conv_rows(&c, per * kk);
        let ptr = Ptr(out.as_mut_ptr());
        (0..c.n * groups).into_par_iter().for_each_init(
            || vec![0.0f32; per * kk * rows * lw],
            |cols, t| {
                let (i, ch0) = (t / groups, t % groups * per);
                let ch1 = (ch0 + per).min(c.c);
                let base = ch0 * plane;
                // SAFETY: tasks own disjoint channel ranges of `out`.
                let img = unsafe {
                    std::slice::from_raw_parts_mut(
                        ptr.get().add(i * c.c * plane + base),
                        (ch1 - ch0) * plane,
                    )
                };
                img.fill(0.0);
                let lines = ch0 * kk..ch1 * kk;
                let gi = &g[i * c.out * l..][..c.out * l];
                for y0 in (0..blocks).map(|b| b * rows) {
                    let p = rows.min(lh - y0) * lw;
                    let cols = &mut cols[..lines.len() * p];
                    // SAFETY: the assert above bounds `g` and the kernel; `cols` holds
                    // `lines * p` values.
                    unsafe {
                        crate::gemm::gemm(
                            p,
                            lines.len(),
                            c.out,
                            cols.as_mut_ptr(),
                            p as isize,
                            1,
                            false,
                            gi.as_ptr().add(y0 * lw),
                            l as isize,
                            1,
                            weight.as_ptr().add(lines.start),
                            1,
                            k as isize,
                            0.0,
                            1.0,
                            false,
                            false,
                            false,
                            crate::gemm::Parallelism::None,
                        )
                    }
                    conv_unpack_add(&c, img, base, y0, p / lw, lines.clone(), cols);
                }
            },
        );
        Some(buf(out))
    }

    fn conv2d_weight_grad(&self, g: &Buf, x: &Buf, c: Conv) -> Option<Buf> {
        let _span = host("conv2d_weight_grad");
        let (g, x) = (data(g), data(x));
        let (lh, lw) = (c.lh(), c.lw());
        let (image, k, l) = (c.c * c.h * c.w, c.c * c.kh * c.kw, lh * lw);
        assert!(g.len() >= c.n * c.out * l && x.len() >= c.n * image);
        let size = c.out * k;
        if size == 0 || c.n * l == 0 {
            return Some(buf(vec![0.0; size]));
        }
        // `gw^T [k, out]` is the sum over blocks of `cols [k, positions] G^T`, accumulated per
        // part. Parts are fixed runs of blocks, so the sum does not depend on scheduling.
        let (rows, blocks) = conv_rows(&c, k);
        let items = c.n * blocks;
        let parts = crate::rayon::current_num_threads()
            .min(items)
            .min((1 << 24) / size)
            .max(1);
        let per = items.div_ceil(parts);
        let parts = items.div_ceil(per);
        let par = if parts == 1 {
            crate::gemm::Parallelism::Rayon(0)
        } else {
            crate::gemm::Parallelism::None
        };
        let partial: Vec<Buf> = (0..parts)
            .into_par_iter()
            .map(|part| {
                let mut acc = scratch(size);
                let mut cols = scratch(k * rows * lw);
                for (j, b) in (part * per..((part + 1) * per).min(items)).enumerate() {
                    let (i, y0) = (b / blocks, b % blocks * rows);
                    let p = rows.min(lh - y0) * lw;
                    let img = &x[i * image..][..image];
                    conv_pack(&c, img, y0, p / lw, 0..k, &mut cols[..k * p]);
                    // SAFETY: the assert above bounds `g`; `acc` holds `out * k` values and
                    // `cols` `k * p`. The first block overwrites `acc`, the others add to it.
                    unsafe {
                        crate::gemm::gemm(
                            k,
                            c.out,
                            p,
                            acc.as_mut_ptr(),
                            k as isize,
                            1,
                            j > 0,
                            cols.as_ptr(),
                            1,
                            p as isize,
                            g.as_ptr().add(i * c.out * l + y0 * lw),
                            l as isize,
                            1,
                            1.0,
                            1.0,
                            false,
                            false,
                            false,
                            par,
                        )
                    }
                }
                drop(buf(cols));
                buf(acc)
            })
            .collect();
        let rest: Vec<&[f32]> = partial[1..].iter().map(data).collect();
        let mut out = scratch(size);
        let first = data(&partial[0]);
        for_rows(&mut out, 1, |s, chunk| {
            chunk.copy_from_slice(&first[s..s + chunk.len()]);
            for r in &rest {
                chunk.iter_mut().zip(&r[s..]).for_each(|(o, &v)| *o += v);
            }
        });
        Some(buf(out))
    }

    fn resample(&self, a: &Buf, planes: usize, axes: [&Taps; 2], factor: f32) -> Option<Buf> {
        let _span = host("resample");
        Some(resample::resample(data(a), planes, axes, factor))
    }

    fn max_pool2d(&self, x: &Buf, w: Windows) -> Option<Buf> {
        let _span = host("max_pool2d");
        let x = data(x);
        let (plane, l) = (w.h * w.w, w.lh() * w.lw());
        assert!(x.len() >= w.n * w.c * plane);
        let mut out = scratch(w.n * w.c * l);
        // NaN wins, as on the other devices and in PyTorch.
        let larger = |m: f32, v: f32| if v <= m || m.is_nan() { m } else { v };
        let (lw, stride) = (w.lw(), w.stride);
        // The rows of a window go into one, and then its columns, so that both loops vectorize and
        // neighbouring windows share the first.
        for_rows(&mut out, l.max(1), |s, chunk| {
            let mut line = vec![0.0f32; w.w];
            for (j, y) in chunk.chunks_exact_mut(l).enumerate() {
                let img = &x[(s / l + j) * plane..][..plane];
                for (ly, y) in y.chunks_exact_mut(lw).enumerate() {
                    let mut rows = img[ly * stride * w.w..].chunks_exact(w.w).take(w.kh);
                    line.copy_from_slice(rows.next().expect("a window has rows"));
                    for row in rows {
                        line.iter_mut().zip(row).for_each(|(m, &v)| *m = larger(*m, v));
                    }
                    if stride == 1 {
                        y.copy_from_slice(&line[..lw]);
                        for k in 1..w.kw {
                            y.iter_mut().zip(&line[k..]).for_each(|(m, &v)| *m = larger(*m, v));
                        }
                    } else {
                        for (m, window) in y.iter_mut().zip(line.windows(w.kw).step_by(stride)) {
                            *m = window[1..].iter().fold(window[0], |m, &v| larger(m, v));
                        }
                    }
                }
            }
        });
        Some(buf(out))
    }

    fn max_pool2d_grad(&self, x: &Buf, y: &Buf, g: &Buf, w: Windows) -> Option<Buf> {
        let _span = host("max_pool2d_grad");
        let (x, y, g) = (data(x), data(y), data(g));
        let (plane, l) = (w.h * w.w, w.lh() * w.lw());
        assert!(x.len() >= w.n * w.c * plane && y.len().min(g.len()) >= w.n * w.c * l);
        let mut out = scratch(w.n * w.c * plane);
        for_rows(&mut out, plane.max(1), |s, chunk| {
            for (j, gx) in chunk.chunks_exact_mut(plane).enumerate() {
                let at_plane = s / plane + j;
                let img = &x[at_plane * plane..][..plane];
                let (y, g) = (&y[at_plane * l..][..l], &g[at_plane * l..][..l]);
                gx.fill(0.0);
                pool_windows(&w, |o, at| {
                    let rows = (0..w.kh).map(|r| at + r * w.w);
                    let ties: usize = rows
                        .clone()
                        .map(|i| img[i..i + w.kw].iter().filter(|&&v| v == y[o]).count())
                        .sum();
                    if ties == 0 {
                        return;
                    }
                    let share = g[o] / ties as f32;
                    for i in rows {
                        for (d, &v) in gx[i..i + w.kw].iter_mut().zip(&img[i..i + w.kw]) {
                            if v == y[o] {
                                *d += share;
                            }
                        }
                    }
                });
            }
        });
        Some(buf(out))
    }
}

#[cfg(all(test, feature = "std", not(windows)))]
mod tests {
    use super::group_limits;

    #[test]
    fn the_limits_of_the_groups_count() {
        let root = std::env::temp_dir().join(format!("forja-groups-{}", std::process::id()));
        let write = |dir: &str, name: &str, text: &str| {
            std::fs::create_dir_all(root.join(dir)).unwrap();
            std::fs::write(root.join(dir).join(name), text).unwrap();
        };
        // The second version: the group and the ones above it have limits, or none.
        write("a/b", "memory.max", "1000\n");
        write("a/b", "memory.current", "700\n");
        write("a/b", "memory.stat", "anon 100\ninactive_file 400\nactive_file 200\n");
        write("a", "memory.max", "max\n");
        write("a", "memory.current", "900\n");
        assert_eq!(group_limits("0::/a/b\n", &root), [(1000, 900)]);
        assert_eq!(group_limits("0::/a\n", &root), []);
        // The first one, seen from inside a container, whose own group is the root.
        write("memory", "memory.limit_in_bytes", "500\n");
        write("memory", "memory.usage_in_bytes", "450\n");
        write("memory", "memory.stat", "total_active_file 50\ntotal_inactive_file 60\n");
        assert_eq!(group_limits("5:cpu,memory:/docker/0123\n4:pids:/x\n0::/\n", &root), [(500, 160)]);
        std::fs::remove_dir_all(&root).unwrap();
    }
}
