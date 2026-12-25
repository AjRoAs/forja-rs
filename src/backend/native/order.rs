//! Running totals and sorting: the kernels of `order.c`, which every API compiles or loads when they
//! are first used.

use super::*;

const SOURCE: &str = include_str!("order.c");
/// PTX of [`SOURCE`] for `compute_50`, built by the test `build_order_ptx`.
const PTX: &str = include_str!("../../../assets/cuda/order.ptx");

// The constants with the same names in `order.c`.
/// Elements of a part for each work item of its group.
const RUN: usize = 16;
const CREW: usize = 32;
const BLOCK: usize = 1024;
const DIGIT_BLOCK: usize = 2048;
const DIGITS: usize = 256;
const STARTS: usize = 4;
const VALUES: usize = 8;
const PLACES: usize = 16;
const FIRST: usize = 32;
const LAST: usize = 64;
const KEYS: usize = 128;
const STRIP: usize = 8;
/// Lines up to this long are sorted by merging blocks, which takes fewer launches than the digits.
const MERGED: usize = 8 * BLOCK;

/// Lines along a stride from which each takes a work item. Fewer leave most of the GPU idle, so they
/// are laid out as rows first.
const COLUMNS: usize = 4096;

fn name(s: &Scan) -> &'static str {
    match (s.op, s.ty) {
        (Accumulate::Sum, DType::I32) => "scan_sum_int",
        (Accumulate::Prod, DType::I32) => "scan_prod_int",
        (Accumulate::Sum, _) => "scan_sum",
        (Accumulate::Prod, _) => "scan_prod",
        (Accumulate::LogSumExp, _) => "scan_log",
    }
}

/// How the elements become keys, as `key_of` reads it.
fn order_flags(ty: DType, down: bool) -> usize {
    let kind = match ty {
        DType::F32 => 1,
        DType::I32 => 2,
        _ => 0,
    };
    kind | (down as usize) << 2
}

/// The running sum of a line of whole numbers.
fn whole_line(n: usize) -> Scan {
    Scan {
        ty: DType::I32,
        op: Accumulate::Sum,
        outer: 1,
        n,
        inner: 1,
        exclusive: false,
        reverse: false,
    }
}

impl Native {
    fn order_kernel(&self, name: &str) -> usize {
        // The code is long: it is only copied to load it.
        if let Some(&Some(kernel)) = lock(&self.0.custom).get(name) {
            return kernel;
        }
        let kernel = Kernel {
            name: name.into(),
            c: Some(SOURCE.into()),
            ptx: Some(PTX.into()),
            ..Default::default()
        };
        self.kernel(&kernel).expect("it has a form for each API")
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

    pub(super) fn scan_lines(&self, a: &Buf, s: &Scan) -> Buf {
        let Scan {
            outer, n, inner, ..
        } = *s;
        let (lines, name) = (outer * inner, name(s));
        let flags = s.exclusive as usize | (s.reverse as usize) << 1;
        if inner > 1 {
            if lines < COLUMNS {
                let rows = Scan {
                    outer: lines,
                    inner: 1,
                    ..*s
                };
                let [y] = self.as_rows(a, [outer, n, inner], |x| [self.scan_lines(x, &rows)]);
                return y;
            }
            let kernel = self.order_kernel(&format!("{name}_columns"));
            return self.run(
                kernel,
                &[raw(a)],
                params([lines, n, inner, 0, flags]),
                lines * n,
            );
        }
        let out = self.alloc(lines * n);
        let kernel = self.order_kernel(&format!("{name}_rows"));
        let (team, groups) = self.teams(lines, n);
        let parts = n.div_ceil(self.part());
        let p = |flags| params([lines, n, parts, team, flags]);
        if parts == 1 {
            self.launch(kernel, &[out.mem, raw(a), raw(a)], p(flags), groups);
            return Arc::new(out);
        }
        if self.0.driver.takes_turns() {
            let words = 2 * lines * (parts + parts.div_ceil(CREW));
            let told = self.run(CLEAR, &[], params([words]), words);
            self.launch(
                self.order_kernel(&format!("{name}_line")),
                &[out.mem, raw(&told), raw(a)],
                p(flags),
                groups,
            );
            return Arc::new(out);
        }
        let totals = self.alloc(lines * parts);
        self.launch(
            self.order_kernel(&format!("{name}_totals")),
            &[totals.mem, raw(a)],
            p(flags),
            groups,
        );
        let starts = Scan {
            outer: lines,
            n: parts,
            exclusive: true,
            reverse: false,
            ..*s
        };
        let starts = self.scan_lines(&(Arc::new(totals) as Buf), &starts);
        self.launch(
            kernel,
            &[out.mem, raw(a), raw(&starts)],
            p(flags | STARTS),
            groups,
        );
        Arc::new(out)
    }

    /// Elements of a line that a group takes.
    fn part(&self) -> usize {
        RUN * self.0.driver.group()
    }

    /// Work items for each line of one part, of which a group takes several, or a whole group for
    /// each part. And the groups.
    fn teams(&self, lines: usize, n: usize) -> (usize, usize) {
        let group = self.0.driver.group();
        if n > self.part() {
            return (group, lines * n.div_ceil(self.part()));
        }
        let team = n.div_ceil(RUN);
        (team, lines.div_ceil(group / team))
    }

    pub(super) fn extreme_lines(
        &self,
        ty: DType,
        a: &Buf,
        [outer, n, inner]: [usize; 3],
        min: bool,
    ) -> [Buf; 2] {
        let lines = outer * inner;
        let flags = order_flags(ty, min) << 8;
        if inner > 1 && lines < COLUMNS {
            return self.as_rows(a, [outer, n, inner], |x| {
                self.extreme_lines(ty, x, [lines, n, 1], min)
            });
        }
        let (values, at) = (self.alloc(lines * n), self.alloc(lines * n));
        if inner > 1 {
            let p = params([lines, n, inner, 0, flags]);
            let groups = lines.div_ceil(self.0.driver.group());
            self.launch(
                self.order_kernel("extreme_columns"),
                &[values.mem, at.mem, raw(a)],
                p,
                groups,
            );
            return [Arc::new(values), Arc::new(at)];
        }
        let kernel = self.order_kernel("extreme_rows");
        let (team, groups) = self.teams(lines, n);
        let x = raw(a);
        let parts = n.div_ceil(self.part());
        let p = |flags| params([lines, n, parts, team, flags]);
        if parts == 1 {
            self.launch(kernel, &[values.mem, at.mem, x, x, x, x], p(flags), groups);
            return [Arc::new(values), Arc::new(at)];
        }
        let (keys, places) = (self.alloc(lines * parts), self.alloc(lines * parts));
        self.launch(
            self.order_kernel("extreme_totals"),
            &[keys.mem, places.mem, x],
            p(flags),
            groups,
        );
        // The keys are in order as they are.
        let keys: Buf = Arc::new(keys);
        let [best, which] = self.extreme_lines(DType::U32, &keys, [lines, parts, 1], false);
        let mems = [values.mem, at.mem, x, raw(&best), raw(&which), places.mem];
        self.launch(kernel, &mems, p(flags | STARTS), groups);
        [Arc::new(values), Arc::new(at)]
    }

    pub(super) fn run_numbers(&self, ty: DType, sorted: &Buf, n: usize) -> Buf {
        let p = params([n, order_flags(ty, false)]);
        let marks = self.run(self.order_kernel("run_marks"), &[raw(sorted)], p, n);
        self.scan_lines(&marks, &whole_line(n))
    }

    pub(super) fn run_places(&self, order: &Buf, run: &Buf, n: usize, runs: usize) -> [Buf; 2] {
        // Zeros first: numbers from another program may leave places out, which must not show what
        // the memory held before.
        let [each, starts] = [n, runs].map(|len| self.run(CLEAR, &[], params([len]), len));
        let mems = [raw(&each), raw(&starts), raw(order), raw(run)];
        let groups = n.div_ceil(self.0.driver.group());
        self.launch(
            self.order_kernel("undo_sort"),
            &mems,
            params([n, runs]),
            groups,
        );
        [each, starts]
    }

    /// [`Backend::sort`], and [`Backend::argsort`] without `values`, whose buffer is then empty.
    pub(super) fn sort_lines(&self, a: &Buf, s: &Sort, values: bool) -> [Buf; 2] {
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
        let kernel = self.order_kernel("sort_short");
        let run =
            |left: &Option<[Buf; 2]>, n: usize, [first, count, kept]: [usize; 3], flags: usize| {
                let blocks = n.div_ceil(BLOCK);
                let room = if blocks > 1 {
                    BLOCK
                } else {
                    n.next_power_of_two().max(BLOCK / self.0.driver.group())
                };
                let groups = if blocks > 1 {
                    lines * blocks
                } else {
                    lines.div_ceil(BLOCK / room)
                };
                let len = lines * kept;
                let (v, o) = (
                    self.alloc(if flags & VALUES > 0 { len } else { 0 }),
                    self.alloc(len),
                );
                let (x, places) = left
                    .as_ref()
                    .map_or((raw(a), raw(a)), |[x, o]| (raw(x), raw(o)));
                let flags = flags | if left.is_some() { PLACES } else { 0 };
                let p = params([lines, n, blocks, room, first, count, flags, kept]);
                self.launch(kernel, &[v.mem, o.mem, x, places], p, groups);
                [Arc::new(v) as Buf, Arc::new(o)]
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
            let merging = self.order_kernel("merge_runs");
            let items = n.div_ceil(STRIP);
            let groups = (lines * items).div_ceil(self.0.driver.group());
            let mut width = BLOCK;
            loop {
                let last = 2 * width >= n;
                let len = lines * if last { count } else { n };
                let (k, o) = (
                    self.alloc(if !last || values { len } else { 0 }),
                    self.alloc(len),
                );
                let flags = flags | if last { LAST } else { 0 };
                let p = params([lines, n, items, width, first, count, flags]);
                self.launch(
                    merging,
                    &[k.mem, o.mem, raw(&keys), raw(&order), raw(a)],
                    p,
                    groups,
                );
                (keys, order) = (Arc::new(k), Arc::new(o));
                if last {
                    return [keys, order];
                }
                width *= 2;
            }
        }
        let blocks = n.div_ceil(DIGIT_BLOCK);
        let groups = lines * blocks;
        let (counting, moving) = (
            self.order_kernel("digit_counts"),
            self.order_kernel("digit_moves"),
        );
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
        for shift in [0, 8, 16, 24] {
            let ends = if shift == 0 { FIRST } else { 0 } | if shift == 24 { LAST } else { 0 };
            let p = params([lines, n, blocks, shift, first, count, flags | ends]);
            let (keys, order) = from
                .as_ref()
                .map_or((raw(a), raw(a)), |[k, o]| (raw(k), raw(o)));
            let counts = self.alloc(lines * table.n);
            self.launch(counting, &[counts.mem, keys], p, groups);
            let starts = self.scan_lines(&(Arc::new(counts) as Buf), &table);
            let len = if shift == 24 {
                lines * count
            } else {
                lines * n
            };
            let (k, o) = (
                self.alloc(if shift < 24 || values { len } else { 0 }),
                self.alloc(len),
            );
            self.launch(
                moving,
                &[k.mem, o.mem, keys, order, raw(&starts), raw(a)],
                p,
                groups,
            );
            from = Some([Arc::new(k), Arc::new(o)]);
        }
        from.expect("four passes")
    }
}

#[cfg(test)]
pub(super) fn source() -> String {
    custom_source(SOURCE)
}
#[cfg(test)]
pub(super) fn embedded_ptx() -> &'static str {
    PTX
}
