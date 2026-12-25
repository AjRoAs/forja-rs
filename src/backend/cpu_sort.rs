//! Sorting on the CPU: by digits, or only as far as the elements that are asked for.
//!
//! An element travels as its key, an unsigned integer in the order wanted, with its position below:
//! no two are equal, so any way of sorting them keeps the order of equal keys.

use super::scan::Shared;
use super::*;

/// Lines up to this long are sorted by comparisons.
const SHORT: usize = 96;
/// Lines from this on are sorted by all the threads together, unless there are enough lines.
const LONG: usize = 1 << 17;
const DIGITS: usize = 256;

/// How the bits of a type become keys.
#[derive(Clone, Copy)]
struct Order {
    float: bool,
    signed: bool,
    flip: u32,
}

impl Order {
    fn new(s: &Sort) -> Order {
        Order {
            float: s.ty == DType::F32,
            signed: s.ty == DType::I32,
            flip: if s.descending { u32::MAX } else { 0 },
        }
    }
    /// Both zeros are equal, and all NaN, which are above infinity.
    #[inline(always)]
    fn key(self, bits: u32) -> u32 {
        const TOP: u32 = 1 << 31;
        const INFINITY: u32 = f32::INFINITY.to_bits();
        let size = bits & !TOP;
        let negative = TOP.wrapping_sub(size);
        let positive = TOP + size;
        let float = if size > INFINITY {
            TOP + INFINITY + 1
        } else if bits >= TOP {
            negative
        } else {
            positive
        };
        let whole = if self.signed { bits ^ TOP } else { bits };
        (if self.float { float } else { whole }) ^ self.flip
    }
}

#[inline(always)]
fn digit(item: u64, pass: usize) -> usize {
    (item >> (32 + 8 * pass)) as usize % DIGITS
}

/// Starts of the digits from how many there are of each, or `None` if all are the same.
fn starts(counts: &[u32; DIGITS], len: usize) -> Option<[u32; DIGITS]> {
    let mut at = 0;
    let starts = counts.map(|c| {
        at += c;
        at - c
    });
    (!counts.contains(&(len as u32))).then_some(starts)
}

/// Sorts `items`, with `spare` of the same length to move them through.
fn sort_items<'a>(items: &'a mut [u64], spare: &'a mut [u64]) -> &'a [u64] {
    if items.len() <= SHORT {
        items.sort_unstable();
        return items;
    }
    let mut counts = [[0u32; DIGITS]; 4];
    for &v in &*items {
        for (pass, counts) in counts.iter_mut().enumerate() {
            counts[digit(v, pass)] += 1;
        }
    }
    let (mut from, mut to) = (items, spare);
    for (pass, counts) in counts.iter().enumerate() {
        let Some(mut next) = starts(counts, from.len()) else {
            continue;
        };
        for &v in &*from {
            let place = &mut next[digit(v, pass)];
            to[*place as usize] = v;
            *place += 1;
        }
        std::mem::swap(&mut from, &mut to);
    }
    from
}

/// The same with all the threads. Each counts and moves a part of the items.
fn sort_together(items: &mut Vec<u64>) {
    let len = items.len();
    let part = len.div_ceil(crate::rayon::current_num_threads()).max(1);
    let mut spare = vec![0u64; len];
    for pass in 0..4 {
        let count = |part: &[u64]| {
            let mut counts = [0u32; DIGITS];
            part.iter().for_each(|&v| counts[digit(v, pass)] += 1);
            counts
        };
        let mut places: Vec<[u32; DIGITS]> = items.par_chunks(part).map(count).collect();
        let mut at = 0;
        let mut most = 0;
        for d in 0..DIGITS {
            let before = at;
            for p in &mut places {
                at += std::mem::replace(&mut p[d], at);
            }
            most = most.max(at - before);
        }
        if most as usize == len {
            continue;
        }
        let to = Shared(spare.as_mut_ptr());
        let parts = items.par_chunks(part).zip(places.par_iter_mut());
        parts.for_each(|(part, next)| {
            for &v in part {
                let place = &mut next[digit(v, pass)];
                // SAFETY: the counts give every item of every part a place of its own below `len`.
                unsafe { to.set(*place as usize, v) };
                *place += 1;
            }
        });
        std::mem::swap(items, &mut spare);
    }
}

/// Leaves the `k` smallest items first, and returns the largest of them. Beyond [`SHORT`] they stay
/// in the order they were in, which sorting them by digits needs.
fn keep_best(items: &mut [u64], k: usize, spare: &mut Vec<u64>) -> u64 {
    if k <= SHORT {
        return *items.select_nth_unstable(k - 1).1;
    }
    spare.clear();
    spare.extend_from_slice(items);
    let last = *spare.select_nth_unstable(k - 1).1;
    let mut to = 0;
    for i in 0..items.len() {
        let item = items[i];
        items[to] = item;
        to += (item <= last) as usize;
        if to == k {
            break;
        }
    }
    last
}

/// Leaves in `best` the `k` smallest items of a line, as [`keep_best`] does. `k > 0`.
#[inline(always)]
fn select(line: &[u32], k: usize, order: Order, best: &mut Vec<u64>, spare: &mut Vec<u64>) {
    const STEP: usize = 32;
    let most = 2 * k + 2 * STEP;
    best.clear();
    best.resize(most + STEP, 0);
    // No item from here on can be among them.
    let (mut len, mut limit) = (0, u64::MAX);
    for (i, block) in line.chunks(STEP).enumerate() {
        let mut keys = [0; STEP];
        keys.iter_mut()
            .zip(block)
            .for_each(|(k, &bits)| *k = order.key(bits));
        // An equal key comes later, so it is not better either.
        let top = (limit >> 32) as u32;
        if limit != u64::MAX
            && !keys[..block.len()]
                .iter()
                .fold(false, |any, &k| any | (k < top))
        {
            continue;
        }
        for (j, &key) in keys[..block.len()].iter().enumerate() {
            let item = u64::from(key) << 32 | (i * STEP + j) as u64;
            best[len] = item;
            len += (item < limit) as usize;
        }
        if len >= most {
            limit = keep_best(&mut best[..len], k, spare);
            len = k;
        }
    }
    best.truncate(len);
    if len > k {
        keep_best(best, k, spare);
        best.truncate(k);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
fn select_wide(line: &[u32], k: usize, order: Order, best: &mut Vec<u64>, spare: &mut Vec<u64>) {
    select(line, k, order, best, spare)
}
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn select_narrow(line: &[u32], k: usize, order: Order, best: &mut Vec<u64>, spare: &mut Vec<u64>) {
    select(line, k, order, best, spare)
}

fn select_best(line: &[u32], k: usize, order: Order, best: &mut Vec<u64>, spare: &mut Vec<u64>) {
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    {
        if is_x86_feature_detected!("avx512bw") && is_x86_feature_detected!("avx512vl") {
            // SAFETY: the CPU has the instruction set.
            return unsafe { select_wide(line, k, order, best, spare) };
        }
        if is_x86_feature_detected!("avx2") {
            // SAFETY: as above.
            return unsafe { select_narrow(line, k, order, best, spare) };
        }
    }
    select(line, k, order, best, spare)
}

/// Memory of a thread.
#[derive(Default)]
struct Work {
    items: Vec<u64>,
    spare: Vec<u64>,
}

impl Work {
    /// The items of a line that are asked for, in order.
    fn line(&mut self, line: &[u32], order: Order, first: usize, count: usize) -> &[u64] {
        let end = first + count;
        // Selecting costs more the more there are.
        if end <= line.len() / 4 || count == 1 && line.len() > SHORT {
            if count == 1 && end > line.len() / 4 {
                fill(&mut self.items, line, order);
                let (_, item, _) = self.items.select_nth_unstable(first);
                return std::slice::from_ref(item);
            }
            select_best(line, end, order, &mut self.items, &mut self.spare);
            self.spare.resize(self.items.len(), 0);
            return &sort_items(&mut self.items, &mut self.spare)[first..end];
        }
        fill(&mut self.items, line, order);
        self.spare.resize(line.len(), 0);
        &sort_items(&mut self.items, &mut self.spare)[first..end]
    }
}

fn fill(items: &mut Vec<u64>, line: &[u32], order: Order) {
    items.clear();
    items.extend(
        line.iter()
            .zip(0u64..)
            .map(|(&bits, i)| u64::from(order.key(bits)) << 32 | i),
    );
}

pub(super) fn sort(a: &Buf, s: &Sort, values: bool) -> [Buf; 2] {
    let Sort {
        lines,
        n,
        first,
        count,
        ..
    } = *s;
    let (x, order) = (&view::<u32>(a)[..lines * n], Order::new(s));
    let mut at = None;
    // Without values their buffer is empty.
    let sizes = if values { count } else { 0 };
    let put = |line: &[u32], items: &[u64], values: &mut [u32], at: &mut [u32]| {
        at.iter_mut().zip(items).for_each(|(o, &v)| *o = v as u32);
        values
            .iter_mut()
            .zip(items)
            .for_each(|(o, &v)| *o = line[v as u32 as usize]);
    };
    let together = n >= LONG
        && lines < crate::rayon::current_num_threads()
        && first + count > n / 4
        && count > 1;
    let out = typed(lines * sizes, |out: &mut [u32]| {
        at = Some(typed(lines * count, |at: &mut [u32]| {
            if count == 0 || lines == 0 {
                return;
            }
            if together {
                for (i, at) in at.chunks_mut(count).enumerate() {
                    let line = &x[i * n..][..n];
                    let mut items = vec![0u64; n];
                    let parts = items
                        .par_chunks_mut(CHUNK)
                        .zip(line.par_chunks(CHUNK))
                        .enumerate();
                    parts.for_each(|(p, (items, line))| {
                        let pairs = items.iter_mut().zip(line).zip((p * CHUNK) as u64..);
                        pairs.for_each(|((o, &bits), i)| *o = u64::from(order.key(bits)) << 32 | i);
                    });
                    sort_together(&mut items);
                    let items = &items[first..first + count];
                    at.par_chunks_mut(CHUNK)
                        .zip(items.par_chunks(CHUNK))
                        .for_each(|(at, items)| {
                            at.iter_mut().zip(items).for_each(|(o, &v)| *o = v as u32);
                        });
                    if values {
                        let out = out[i * count..][..count]
                            .par_chunks_mut(CHUNK)
                            .zip(items.par_chunks(CHUNK));
                        out.for_each(|(out, items)| {
                            out.iter_mut()
                                .zip(items)
                                .for_each(|(o, &v)| *o = line[v as u32 as usize]);
                        });
                    }
                }
                return;
            }
            // Whole lines for each task, about as many elements as elsewhere.
            let each = CHUNK.div_ceil(n);
            let shared = Shared(out.as_mut_ptr());
            let run = |work: &mut Work, (t, at): (usize, &mut [u32])| {
                for (i, at) in at.chunks_mut(count).enumerate() {
                    let i = t * each + i;
                    let line = &x[i * n..][..n];
                    // SAFETY: the values of line `i`, which only this task writes; none if they are
                    // not wanted.
                    let values = unsafe { shared.part(i * sizes, sizes) };
                    put(line, work.line(line, order, first, count), values, at);
                }
            };
            if x.len() < PAR {
                let mut work = Work::default();
                at.chunks_mut(each * count)
                    .enumerate()
                    .for_each(|p| run(&mut work, p));
            } else {
                at.par_chunks_mut(each * count)
                    .enumerate()
                    .for_each_init(Work::default, run);
            }
        }));
    });
    [out, at.expect("made with the values")]
}

/// The positions that sort every line of `n` keys, for types that have no 32-bit key.
pub(crate) fn sort_wide(keys: &[i64], n: usize, descending: bool) -> Vec<i32> {
    let mut order = vec![0i32; keys.len()];
    if n == 0 {
        return order;
    }
    let sort = |(at, line): (&mut [i32], &[i64])| {
        let ends = |part: &[i64]| {
            part.iter()
                .fold((i64::MAX, i64::MIN), |(l, h), &k| (l.min(k), h.max(k)))
        };
        // Without `std` there is no `reduce` of Rayon, so the parts are joined here.
        let parts: Vec<(i64, i64)> = line.par_chunks(CHUNK).map(ends).collect();
        let ends = parts
            .iter()
            .fold((i64::MAX, i64::MIN), |a, b| (a.0.min(b.0), a.1.max(b.1)));
        // Keys that span less than 32 bits, as small integers do, sort by digits.
        if let Ok(span) = u32::try_from(ends.1.wrapping_sub(ends.0) as u64) {
            let key = |k: i64| {
                let up = k.wrapping_sub(ends.0) as u32;
                u64::from(if descending { span - up } else { up }) << 32
            };
            let mut items = vec![0u64; n];
            let parts = items
                .par_chunks_mut(CHUNK)
                .zip(line.par_chunks(CHUNK))
                .enumerate();
            parts.for_each(|(p, (items, line))| {
                let pairs = items.iter_mut().zip(line).zip((p * CHUNK) as u64..);
                pairs.for_each(|((o, &k), i)| *o = key(k) | i);
            });
            if n >= LONG {
                sort_together(&mut items);
                return at
                    .par_iter_mut()
                    .zip(&items)
                    .for_each(|(o, &v)| *o = v as u32 as i32);
            }
            let mut spare = vec![0u64; n];
            let items = sort_items(&mut items, &mut spare);
            return at
                .iter_mut()
                .zip(items)
                .for_each(|(o, &v)| *o = v as u32 as i32);
        }
        at.iter_mut().zip(0..).for_each(|(o, i)| *o = i);
        if descending {
            at.par_sort_by(|&a, &b| line[b as usize].cmp(&line[a as usize]));
        } else {
            at.par_sort_by(|&a, &b| line[a as usize].cmp(&line[b as usize]));
        }
    };
    order
        .par_chunks_mut(n)
        .zip(keys.par_chunks(n))
        .for_each(sort);
    order
}

pub(super) fn number_runs(ty: DType, sorted: &Buf, n: usize) -> Buf {
    let order = Order::new(&Sort {
        ty,
        lines: 1,
        n,
        first: 0,
        count: n,
        descending: false,
    });
    typed(n, |out: &mut [u32]| {
        let (mut run, mut before) = (0, None);
        for (o, &bits) in out.iter_mut().zip(&view::<u32>(sorted)[..n]) {
            let key = order.key(bits);
            run += before.is_some_and(|b| b != key) as u32;
            before = Some(key);
            *o = run;
        }
    })
}

/// The distinct elements of a line.
pub(crate) struct Distinct {
    /// Where each first appears.
    pub firsts: Vec<u32>,
    pub counts: Vec<u32>,
    /// Which one each element of the line is.
    pub inverse: Vec<u32>,
}

/// The [`Distinct`] ones of a line of `F32`, `I32` or `U32`, in order or as they appear.
pub(crate) fn distinct(line: &[u32], ty: DType, sorted: bool) -> Distinct {
    let order = Order::new(&Sort {
        ty,
        lines: 1,
        n: line.len(),
        first: 0,
        count: line.len(),
        descending: false,
    });
    if ty != DType::F32 {
        let ends = |part: &[u32]| {
            let keys = part.iter().map(|&bits| order.key(bits));
            keys.fold((u32::MAX, 0), |(l, h), k| (l.min(k), h.max(k)))
        };
        let parts: Vec<(u32, u32)> = line.par_chunks(CHUNK).map(ends).collect();
        let (low, high) = parts
            .iter()
            .fold((u32::MAX, 0), |a, b| (a.0.min(b.0), a.1.max(b.1)));
        let span = high.wrapping_sub(low) as usize;
        if span < line.len() / 8 {
            return tabled(
                line,
                |bits| (order.key(bits) - low) as usize,
                span + 1,
                sorted,
            );
        }
    }
    sorted_runs(line, order, sorted)
}

/// Numbers the distinct ones, of which `firsts` says where each appears: in order as they are, or
/// else as they appear. Gives which goes in each place, and the place of each.
fn numbered(firsts: &[u32], sorted: bool) -> (Vec<u32>, Vec<u32>) {
    let mut by: Vec<u32> = (0..firsts.len() as u32).collect();
    if !sorted {
        by.sort_unstable_by_key(|&r| firsts[r as usize]);
    }
    let mut rank = vec![0; firsts.len()];
    by.iter().zip(0..).for_each(|(&r, i)| rank[r as usize] = i);
    (by, rank)
}

/// Without sorting: `key` is below `keys`, few for the length of the line.
fn tabled(line: &[u32], key: impl Fn(u32) -> usize + Sync, keys: usize, sorted: bool) -> Distinct {
    // How many there are of each key and where the first is, in each part of the line.
    let part = line
        .len()
        .div_ceil(crate::rayon::current_num_threads())
        .max(keys);
    let count = |(p, line): (usize, &[u32])| {
        let mut table = vec![(0u32, u32::MAX); keys];
        for (&bits, i) in line.iter().zip((p * part) as u32..) {
            let entry = &mut table[key(bits)];
            entry.0 += 1;
            entry.1 = entry.1.min(i);
        }
        table
    };
    let tables: Vec<Vec<(u32, u32)>> = line.par_chunks(part).enumerate().map(count).collect();
    let (mut firsts, mut counts, mut found) = (Vec::new(), Vec::new(), vec![0u32; keys]);
    for (k, found) in found.iter_mut().enumerate() {
        let all = tables
            .iter()
            .fold((0, u32::MAX), |a, t| (a.0 + t[k].0, a.1.min(t[k].1)));
        if all.0 > 0 {
            *found = firsts.len() as u32;
            counts.push(all.0);
            firsts.push(all.1);
        }
    }
    let (by, rank) = numbered(&firsts, sorted);
    found
        .iter_mut()
        .for_each(|f| *f = rank.get(*f as usize).copied().unwrap_or(0));
    let mut inverse = vec![0u32; line.len()];
    let parts = inverse.par_chunks_mut(CHUNK).zip(line.par_chunks(CHUNK));
    parts.for_each(|(to, line)| {
        to.iter_mut()
            .zip(line)
            .for_each(|(o, &bits)| *o = found[key(bits)])
    });
    Distinct {
        firsts: by.iter().map(|&r| firsts[r as usize]).collect(),
        counts: by.iter().map(|&r| counts[r as usize]).collect(),
        inverse,
    }
}

fn sorted_runs(line: &[u32], order: Order, sorted: bool) -> Distinct {
    let n = line.len();
    let mut items = vec![0u64; n];
    let parts = items
        .par_chunks_mut(CHUNK)
        .zip(line.par_chunks(CHUNK))
        .enumerate();
    parts.for_each(|(p, (items, line))| {
        let pairs = items.iter_mut().zip(line).zip((p * CHUNK) as u64..);
        pairs.for_each(|((o, &bits), i)| *o = u64::from(order.key(bits)) << 32 | i);
    });
    if n >= LONG {
        sort_together(&mut items);
    } else {
        items.sort_unstable();
    }
    // Where the runs of equal ones start. The first of a run is where its value first appears.
    let new = |i: usize| i == 0 || items[i] >> 32 != items[i - 1] >> 32;
    let parts: Vec<Vec<u32>> = (0..n.div_ceil(CHUNK))
        .into_par_iter()
        .map(|p| {
            (p * CHUNK..((p + 1) * CHUNK).min(n))
                .filter(|&i| new(i))
                .map(|i| i as u32)
                .collect()
        })
        .collect();
    let starts = parts.concat();
    let firsts: Vec<u32> = starts.iter().map(|&s| items[s as usize] as u32).collect();
    let (by, rank) = numbered(&firsts, sorted);
    let mut inverse = vec![0u32; n];
    let to = Shared(inverse.as_mut_ptr());
    items.par_chunks(CHUNK).enumerate().for_each(|(p, items)| {
        // The run that the part begins in.
        let mut run = starts.partition_point(|&s| s as usize <= p * CHUNK) - 1;
        for (i, &item) in (p * CHUNK..).zip(items) {
            if starts.get(run + 1).is_some_and(|&s| s as usize == i) {
                run += 1;
            }
            // SAFETY: the items have every position below `n` once.
            unsafe { to.set(item as u32 as usize, rank[run]) };
        }
    });
    let size = |r: u32| starts.get(r as usize + 1).map_or(n as u32, |&s| s) - starts[r as usize];
    Distinct {
        firsts: by.iter().map(|&r| firsts[r as usize]).collect(),
        counts: by.iter().map(|&r| size(r)).collect(),
        inverse,
    }
}
