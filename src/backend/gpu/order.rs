//! Running totals and sorting, with the shaders of `order_shaders.rs`. The launches are those of
//! `native/order.rs`.

use super::*;
use shaders::{
    BLOCK, CREW, DIGIT_BLOCK, DIGITS, Extreme, GROUP as ITEMS, PART, RUN, Shape, Step, Total,
};
use shaders::{DOWN, FIRST, FLOATS, KEYS, LAST, PLACES, SIGNED, STRIP, VALUES};

#[path = "order_shaders.rs"]
mod shaders;

/// How the names of these shaders begin: they write the memory of a group before they read it, so
/// nobody has to clear it for them.
pub(super) const ORDER: &str = "order_";
/// Elements that a group of these shaders goes through, more or less: from 1024 to 4096.
pub(super) const ELEMENTS: usize = DIGIT_BLOCK;

/// Lines along a stride from which each takes a work item. Fewer leave most of the GPU idle, so they
/// are laid out as rows first.
const COLUMNS: usize = 4096;
/// Lines up to this long are sorted by merging blocks, which takes fewer dispatches than the digits.
const MERGED: usize = 8 * BLOCK;
/// Where the shaders find the number of groups.
const GROUPS: usize = 15;

/// Whether a device has room for these shaders, which not all browsers give.
pub(super) fn fits(l: &wgpu::Limits) -> bool {
    let items = ITEMS as u32;
    l.max_compute_workgroup_storage_size >= shaders::MEMORY
        && l.max_compute_invocations_per_workgroup >= items
        && l.max_compute_workgroup_size_x >= items
        && l.max_storage_buffers_per_shader_stage >= 7
}

/// Whether the groups of a dispatch start in order and go on while later ones wait for them. No API
/// promises it, but sorting programs rely on it on these cards.
pub(super) fn takes_turns(info: &wgpu::AdapterInfo) -> bool {
    const NVIDIA: u32 = 0x10de;
    const AMD: u32 = 0x1002;
    info.backend == wgpu::Backend::Vulkan && [NVIDIA, AMD].contains(&info.vendor)
}

fn total(s: &Scan) -> Total {
    match (s.op, s.ty) {
        (Accumulate::Sum, DType::I32) => Total::SumI32,
        (Accumulate::Prod, DType::I32) => Total::ProdI32,
        (Accumulate::Sum, _) => Total::SumF32,
        (Accumulate::Prod, _) => Total::ProdF32,
        (Accumulate::LogSumExp, _) => Total::LogF32,
    }
}

/// How the elements become keys.
fn order_flags(ty: DType, down: bool) -> u32 {
    let kind = match ty {
        DType::F32 => FLOATS,
        DType::I32 => SIGNED,
        _ => 0,
    };
    kind | if down { DOWN } else { 0 }
}

impl Gpu {
    /// Runs `groups` groups over the output `bufs[0]`, the inputs and the other outputs.
    fn order(
        &self,
        name: &str,
        source: impl FnOnce() -> String,
        bufs: &[&Buf],
        params: &[usize],
        groups: usize,
    ) {
        let across = groups.min(MAX_GROUPS);
        let mut p = vec![0; GROUPS + 1];
        p[0] = across as u32;
        p[1..=params.len()]
            .iter_mut()
            .zip(params)
            .for_each(|(p, &v)| *p = v as u32);
        p[GROUPS] = groups as u32;
        let size = [across as u32, groups.div_ceil(across) as u32, 1];
        assert!(
            size[1] as usize <= MAX_GROUPS,
            "{groups} workgroups are too many for one dispatch"
        );
        let inputs: Vec<&wgpu::Buffer> = bufs[1..].iter().map(|b| raw(b)).collect();
        self.run_into(
            &format!("{ORDER}{name}"),
            source,
            raw(bufs[0]),
            &inputs,
            p,
            size,
        );
    }

    fn room(&self, len: usize) -> Buf {
        Arc::new(self.alloc(len))
    }

    fn zeros(&self, len: usize) -> Buf {
        let size = grid(len);
        let clear = || elementwise("u32", &[], "o[i] = 0u;");
        let params = vec![size[0] * GROUP as u32, len as u32];
        self.run("clear", clear, &[], params, len, size)
    }

    /// Runs `f` on `[outer, inner, n]` as rows, for few lines along a stride, and puts what it gives
    /// back in place.
    fn as_rows<const N: usize>(
        &self,
        a: &Buf,
        [outer, n, inner]: [usize; 3],
        f: impl FnOnce(&Buf) -> [Buf; N],
    ) -> [Buf; N] {
        let turned = |x: &Buf, rows: usize, columns: usize| {
            let strides = vec![rows * columns, 1, columns];
            self.gather(
                x,
                &View {
                    offset: 0,
                    sizes: vec![outer, columns, rows],
                    strides,
                },
            )
        };
        f(&turned(a, n, inner)).map(|y| turned(&y, inner, n))
    }

    /// Work items for each line and groups, as in `native/order.rs`.
    pub(super) fn teams(lines: usize, n: usize) -> (usize, usize) {
        if n > PART {
            return (ITEMS, lines * n.div_ceil(PART));
        }
        let team = n.div_ceil(RUN);
        (team, lines.div_ceil(ITEMS / team))
    }

    pub(super) fn scan_lines(&self, a: &Buf, s: &Scan) -> Buf {
        let Scan {
            outer,
            n,
            inner,
            exclusive,
            reverse,
            ..
        } = *s;
        let (lines, op) = (outer * inner, total(s));
        if inner > 1 && lines < COLUMNS {
            let rows = Scan {
                outer: lines,
                inner: 1,
                ..*s
            };
            let [y] = self.as_rows(a, [outer, n, inner], |x| [self.scan_lines(x, &rows)]);
            return y;
        }
        let out = self.room(lines * n);
        if inner > 1 {
            // Fewer items keep an integrated GPU busy, and it reads whole vectors faster.
            let fours = self.integrated && inner.is_multiple_of(4) && lines / 4 >= COLUMNS;
            let of = if fours { 4 } else { 1 };
            let name = format!("columns_{op:?}_{exclusive}_{reverse}_{fours}");
            // Beside what the lines and columns take, what no element gives.
            let nothing = f32::NEG_INFINITY.to_bits() as usize;
            let p = [lines / of, n, inner / of, 0, 0, nothing];
            let source = || shaders::columns(op, exclusive, reverse, fours);
            self.order(&name, source, &[&out, a], &p, (lines / of).div_ceil(ITEMS));
            return out;
        }
        let shape = Shape {
            exclusive,
            reverse,
            fours: !reverse && n.is_multiple_of(4),
        };
        let parts = n.div_ceil(PART);
        let (team, groups) = Gpu::teams(lines, n);
        let p = [
            lines,
            n,
            parts,
            team,
            0,
            f32::NEG_INFINITY.to_bits() as usize,
        ];
        let run = |step: Step, bufs: &[&Buf]| {
            let name = format!("{op:?}_{step:?}_{exclusive}_{reverse}_{}", shape.fours);
            self.order(&name, || shaders::scan(op, step, shape), bufs, &p, groups);
        };
        if parts == 1 {
            run(Step::Rows, &[&out, a]);
        } else if self.turns {
            let words = 2 * lines * (parts + parts.div_ceil(CREW));
            let told = self.zeros(words);
            run(Step::Line, &[&out, a, &told]);
        } else {
            let totals = self.room(lines * parts);
            run(Step::Totals, &[&totals, a]);
            let starts = Scan {
                outer: lines,
                n: parts,
                exclusive: true,
                reverse: false,
                ..*s
            };
            run(Step::Parts, &[&out, a, &self.scan_lines(&totals, &starts)]);
        }
        out
    }

    pub(super) fn extreme_lines(
        &self,
        ty: DType,
        a: &Buf,
        [outer, n, inner]: [usize; 3],
        min: bool,
    ) -> [Buf; 2] {
        let (lines, flags) = (outer * inner, order_flags(ty, min));
        if inner > 1 && lines < COLUMNS {
            return self.as_rows(a, [outer, n, inner], |x| {
                self.extreme_lines(ty, x, [lines, n, 1], min)
            });
        }
        let (values, at) = (self.room(lines * n), self.room(lines * n));
        if inner > 1 {
            let name = format!("extreme_columns_{flags}");
            let p = [lines, n, inner];
            self.order(
                &name,
                || shaders::extreme_columns(flags),
                &[&values, a, &at],
                &p,
                lines.div_ceil(ITEMS),
            );
            return [values, at];
        }
        let parts = n.div_ceil(PART);
        let (team, groups) = Gpu::teams(lines, n);
        let p = [lines, n, parts, team];
        let fours = n.is_multiple_of(4);
        let run = |step: Extreme, bufs: &[&Buf]| {
            let name = format!("extreme_{flags}_{step:?}_{fours}");
            self.order(
                &name,
                || shaders::extremes(flags, step, fours),
                bufs,
                &p,
                groups,
            );
        };
        if parts == 1 {
            run(Extreme::Rows, &[&values, a, &at]);
            return [values, at];
        }
        let (keys, places) = (self.room(lines * parts), self.room(lines * parts));
        run(Extreme::Totals, &[&keys, a, &places]);
        // The keys are in order as they are.
        let [best, which] = self.extreme_lines(DType::U32, &keys, [lines, parts, 1], false);
        run(Extreme::Parts, &[&values, a, &best, &which, &places, &at]);
        [values, at]
    }

    /// [`Backend::arg_extreme`] of whole rows.
    pub(super) fn arg_lines(&self, ty: DType, a: &Buf, lines: usize, n: usize, min: bool) -> Buf {
        let (flags, fours) = (order_flags(ty, min), n.is_multiple_of(4));
        let parts = n.div_ceil(PART);
        let (team, groups) = Gpu::teams(lines, n);
        let p = [lines, n, parts, team];
        let name = format!("arg_{flags}_{}_{fours}", parts > 1);
        let source = || shaders::arg_extremes(flags, parts > 1, fours);
        let places = self.room(lines * parts);
        if parts == 1 {
            self.order(&name, source, &[&places, a], &p, groups);
            return places;
        }
        let keys = self.room(lines * parts);
        self.order(&name, source, &[&places, a, &keys], &p, groups);
        // The first of the best parts has the first of the best elements.
        let which = self.arg_lines(DType::U32, &keys, lines, parts, false);
        let out = self.room(lines);
        let bufs = [&out, &which, &places];
        self.order(
            "arg_of_parts",
            shaders::arg_of_parts,
            &bufs,
            &[lines, parts],
            lines.div_ceil(ITEMS),
        );
        out
    }

    pub(super) fn run_numbers(&self, ty: DType, sorted: &Buf, n: usize) -> Buf {
        let (marks, flags) = (self.room(n), order_flags(ty, false));
        let source = || shaders::run_marks(flags);
        let name = format!("marks_{flags}");
        self.order(&name, source, &[&marks, sorted], &[n], n.div_ceil(ITEMS));
        let line = Scan {
            ty: DType::I32,
            op: Accumulate::Sum,
            outer: 1,
            n,
            inner: 1,
            exclusive: false,
            reverse: false,
        };
        self.scan_lines(&marks, &line)
    }

    pub(super) fn run_places(&self, order: &Buf, run: &Buf, n: usize, runs: usize) -> [Buf; 2] {
        // Zeros first: numbers from another program may leave places out, which must not show what
        // the memory held before.
        let [each, starts] = [n, runs].map(|len| self.zeros(len));
        let bufs = [&each, order, run, &starts];
        self.order(
            "undo_sort",
            shaders::undo_sort,
            &bufs,
            &[n, runs],
            n.div_ceil(ITEMS),
        );
        [each, starts]
    }

    /// [`Backend::sort`], and [`Backend::argsort`] without `values`, whose buffer is then empty.
    pub(super) fn sort_lines(&self, a: &Buf, s: &Sort, values: bool) -> [Buf; 2] {
        self.sort_digits(a, s, values, 4)
    }

    /// The same for keys that only differ in their `digits` lowest bytes, 2 or more.
    pub(super) fn sort_digits(&self, a: &Buf, s: &Sort, values: bool, digits: usize) -> [Buf; 2] {
        let Sort {
            ty,
            lines,
            mut n,
            first,
            count,
            descending,
        } = *s;
        let flags = order_flags(ty, descending) | if values { VALUES } else { 0 };
        let end = first + count;
        // What is left of the lines, and where its elements were.
        let mut left: Option<[Buf; 2]> = None;
        let run =
            |left: &Option<[Buf; 2]>, n: usize, [first, count, kept]: [usize; 3], flags: u32| {
                let blocks = n.div_ceil(BLOCK);
                let room = if blocks > 1 {
                    BLOCK
                } else {
                    n.next_power_of_two().max(BLOCK / ITEMS)
                };
                let groups = if blocks > 1 {
                    lines * blocks
                } else {
                    lines.div_ceil(BLOCK / room)
                };
                let len = lines * kept;
                let wanted = flags & VALUES != 0;
                let (v, o) = (self.room(if wanted { len } else { 0 }), self.room(len));
                let flags = flags | if left.is_some() { PLACES } else { 0 };
                let mut bufs = vec![&o];
                match left {
                    Some([x, places]) => bufs.extend([x, places]),
                    None => bufs.push(a),
                }
                if wanted {
                    bufs.push(&v);
                }
                let p = [lines, n, blocks, room, first, count, kept];
                self.order(
                    &format!("short_{flags}"),
                    || shaders::sort_short(flags),
                    &bufs,
                    &p,
                    groups,
                );
                [v, o]
            };
        // The first ones of a line are among the first ones of its blocks.
        while n > BLOCK && end <= BLOCK / 2 {
            let last = n - (n - 1) / BLOCK * BLOCK;
            let kept = (n - 1) / BLOCK * end + last.min(end);
            left = Some(run(&left, n, [0, end, kept], flags | VALUES));
            n = kept;
        }
        if n <= BLOCK {
            return run(&left, n, [first, count, count], flags);
        }
        if n <= MERGED {
            let [mut keys, mut order] = run(&left, n, [0, BLOCK, n], flags | VALUES | KEYS);
            let items = n.div_ceil(STRIP);
            let mut width = BLOCK;
            loop {
                let last = 2 * width >= n;
                let len = lines * if last { count } else { n };
                let written = !last || values;
                let (k, o) = (self.room(if written { len } else { 0 }), self.room(len));
                // Only the last pass depends on the type.
                let flags = if last { flags | LAST } else { 0 };
                let mut bufs = vec![&o, &keys, &order];
                if shaders::reads_elements(flags) {
                    bufs.push(a);
                }
                if written {
                    bufs.push(&k);
                }
                let p = [lines, n, items, width, first, count];
                let groups = (lines * items).div_ceil(ITEMS);
                self.order(
                    &format!("merge_{flags}"),
                    || shaders::merge_runs(flags),
                    &bufs,
                    &p,
                    groups,
                );
                drop(bufs);
                (keys, order) = (k, o);
                if last {
                    return [keys, order];
                }
                width *= 2;
            }
        }
        let blocks = n.div_ceil(DIGIT_BLOCK);
        let groups = lines * blocks;
        let table = Scan {
            ty: DType::I32,
            op: Accumulate::Sum,
            outer: lines,
            n: DIGITS * blocks,
            inner: 1,
            exclusive: true,
            reverse: false,
        };
        let mut from: Option<[Buf; 2]> = None;
        for digit in 0..digits {
            let (shift, last) = (8 * digit, digit + 1 == digits);
            let flags =
                flags | if shift == 0 { FIRST } else { 0 } | if last { LAST } else { 0 };
            let p = [n, blocks, shift, first, count];
            let keys = from.as_ref().map_or(a, |[k, _]| k);
            let counts = self.room(lines * table.n);
            // Only the first pass makes keys, and none of the others depends on the type.
            let counting = if shift == 0 { flags & !VALUES } else { 0 };
            self.order(
                &format!("counts_{counting}"),
                || shaders::digit_counts(counting),
                &[&counts, keys],
                &p,
                groups,
            );
            let starts = self.scan_lines(&counts, &table);
            let len = if last {
                lines * count
            } else {
                lines * n
            };
            let written = !last || values;
            let (k, o) = (self.room(if written { len } else { 0 }), self.room(len));
            let mut bufs = vec![&o, keys, &starts];
            bufs.extend(from.as_ref().map(|[_, order]| order));
            if shaders::reads_elements(flags) {
                bufs.push(a);
            }
            if written {
                bufs.push(&k);
            }
            let moving = if shift > 0 && !last { 0 } else { flags };
            self.order(
                &format!("moves_{moving}"),
                || shaders::digit_moves(moving),
                &bufs,
                &p,
                groups,
            );
            drop(bufs);
            from = Some([k, o]);
        }
        from.expect("two passes or more")
    }
}
