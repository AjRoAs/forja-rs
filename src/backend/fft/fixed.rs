//! `fft_local` written out for one length, for CUDA, HIP and OpenCL. Two thirds of the time of the kernel for any
//! length went in its own arithmetic: what it did to find the place of each point, to ask whether there is
//! one, and to multiply by roots that are 1.
//!
//! Differences: it needs as many signals as a group takes, and the last group goes back to have them all, so nothing
//! asks for the end; the first pass reads the signal and the last one writes the result, without going through
//! local memory; each root comes from a table of all of them; and what a real signal needs before or after goes
//! by pairs of frequencies `k` and `h - k`, which share the root and most of the sums.
//!
//! With the same passes, `fft_columns` transforms a long signal in two launches: as a matrix, first its columns
//! and then its rows, several neighbours in each group so that they share the cache lines.

use super::*;

/// Lengths with an `fft_local` of their own, all even: powers of two, and the halves of common windows.
pub(super) const FIXED: [usize; 8] = [128, 200, 256, 500, 512, 1000, 1024, 2048];

/// Lengths of the columns that `fft_columns` takes, and the points in a group.
pub(super) const COLUMNS: [usize; 6] = [64, 128, 256, 512, 1024, 2048];
pub(super) const COLUMN_POINTS: usize = 4096;

/// The two factors of a long `h`, the largest first: the lengths of its columns and rows.
pub(super) fn split(h: usize) -> Option<[usize; 2]> {
    let bits = h.trailing_zeros();
    let fits = h.is_power_of_two() && (COLUMN_POINTS..=2048 * 2048).contains(&h);
    fits.then(|| [1 << bits.div_ceil(2), 1 << (bits / 2)])
}

/// Where the points of the signals of a group are in local memory.
#[derive(Clone, Copy)]
pub(super) enum Layout {
    /// One signal of so many points after another. In the order of `LOCAL_AT`, but for lengths that are not powers of
    /// two, whose steps spread over the banks by themselves and whose addresses then take no arithmetic.
    Apart(usize),
    /// The same point of so many signals together, for items next to each other that take the same butterfly of each: one
    /// signal after another, a power of two apart, those points shared a bank, and that was a third of the time of
    /// `fft_columns_1024`. The last pass reads every 8 points, so what is above those goes into the bank too.
    Woven(usize),
}
impl Layout {
    /// The number of point `i` of signal `sig`.
    fn number(self, sig: usize, i: usize) -> usize {
        match self {
            Layout::Apart(h) => sig * h + i,
            Layout::Woven(per) => i * per + sig,
        }
    }
    /// The same in code.
    fn number_in(self, i: &str) -> String {
        match self {
            Layout::Apart(h) => format!("sig * {h}u + {i}"),
            Layout::Woven(per) => format!("({i}) * {per}u + sig"),
        }
    }
    /// Between a point and the next one of its signal.
    fn step(self) -> usize {
        if let Layout::Woven(per) = self { per } else { 1 }
    }
    /// The bits of the bank that the signals leave free.
    fn free(self) -> usize {
        if let Layout::Woven(per) = self { 16usize.saturating_sub(per) } else { 0 }
    }
    /// The place of a number.
    fn at(self, i: usize) -> usize {
        match self {
            Layout::Apart(h) if h.is_power_of_two() => i ^ (i >> 4 & 15),
            Layout::Apart(_) => i,
            Layout::Woven(_) => i ^ (i >> 3 & self.free()),
        }
    }
    fn at_in(self, i: &str) -> String {
        match self {
            Layout::Apart(_) => format!("LOCAL_AT({i})"),
            Layout::Woven(_) if self.free() == 0 => format!("({i})"),
            Layout::Woven(_) => format!("(({i}) ^ ((({i}) >> 3u) & {}u))", self.free()),
        }
    }
    /// The place of point `i` of signal `sig`, in C and in WGSL.
    pub(super) fn place_in(self, i: &str) -> String {
        self.at_in(&self.number_in(i))
    }
}
/// The code of a kernel for `h` points, one signal after another, with the places of [`Layout::at`].
fn placed(h: usize, code: String) -> String {
    if h.is_power_of_two() { code } else { code.replace("LOCAL_AT(", "(") }
}

/// The places in local memory of the points `first + step u`, for `u` below `r`, given all the values that the
/// variable `first` takes. If they are always at the same distance, that is in the code and not computed.
fn places(layout: Layout, name: &str, all: &[usize], step: usize, r: usize) -> Vec<String> {
    let place = |u: usize| {
        let far = |first: usize| layout.at(first + step * u).checked_sub(layout.at(first));
        match far(all[0]).filter(|&same| all.iter().all(|&first| far(first) == Some(same))) {
            Some(same) => format!("s[{name}at + {same}u]"),
            None => format!("s[{}]", layout.at_in(&format!("{name} + {}u", step * u))),
        }
    };
    (0..r).map(place).collect()
}

/// `code` for the items below `used`.
fn below(used: usize, code: &str) -> String {
    if used == LOCAL_ITEMS { format!("{{\n{code}}}\n") } else { format!("if (t < {used}u) {{\n{code}}}\n") }
}

/// The passes of `per_group` signals of `h` points. The first one takes its points from `first(u)`, which may use
/// `sig`, `j` and `at`, the place of the first of them in the group. `last` gets the ways to end the last one: what
/// `give(r)` writes for each butterfly, or the results in local memory. An item has up to 16 points of a pass. With `woven`, items
/// next to each other have the same butterfly of different signals, so that together they read and write whole cache
/// lines of columns: with 8 bytes from each line the second launch took twice as long.
fn all_passes(
    [h, per_group]: [usize; 2],
    woven: bool,
    first: &dyn Fn(usize) -> String,
    give: &dyn Fn(usize) -> String,
    last: &dyn Fn(&[String; 2]) -> String,
) -> String {
    let radices = local_radices(h).expect("a length for local memory");
    let layout = if woven { Layout::Woven(per_group) } else { Layout::Apart(h) };
    let mut code = String::new();
    let mut l = 1;
    for (i, &r) in radices.iter().enumerate() {
        l *= r;
        let (per, m, used) = (h / r, h / l, per_group * h / r);
        let butterflies = || (0..used).map(|t| if woven { (t % per_group, t / per_group) } else { (t / per, t % per) });
        let index = if woven { format!("sig = b_ % {per_group}u, j = b_ / {per_group}u") } else { format!("sig = b_ / {per}u, j = b_ % {per}u") };
        let xs: Vec<usize> = butterflies().map(|(sig, j)| layout.number(sig, j / m * m * r + j % m)).collect();
        let ys: Vec<usize> = butterflies().map(|(sig, j)| layout.number(sig, j)).collect();
        // `code` for every butterfly of an item, each with its points in `g`.
        let each = |code: &str| -> String {
            let one = |e: usize| {
                let items = (used - e * LOCAL_ITEMS).min(LOCAL_ITEMS);
                let code = format!("idx b_ = t + {}u, {index};\n{code}", e * LOCAL_ITEMS);
                below(items, &if e == 0 { code } else { code.replace("g[", &format!("g[{}u + ", e * r)) })
            };
            (0..used.div_ceil(LOCAL_ITEMS)).map(one).collect()
        };
        code += &each(&if i == 0 {
            format!("idx at = sig * {h}u + j;\n") + &(0..r).map(first).collect::<String>()
        } else {
            let from = places(layout, "x", &xs, m * layout.step(), r);
            let from = from.iter().enumerate().map(|(u, from)| format!("g[{u}] = {from};\n"));
            let x = layout.number_in(&format!("j / {m}u * {}u + j % {m}u", m * r));
            format!("idx x = {x}, xat = {};\n", layout.at_in("x")) + &from.collect::<String>()
        });
        // The roots of the first pass are all 1. The table has those of 2 h.
        let root = (i > 0).then(|| {
            format!("float2 root = ((GLOBAL const float2*)b)[j / {m}u * {}u];\nfloat c1 = root.x, s1 = root.y;\n", 2 * m)
        });
        let read = |u: usize| (format!("g[{u}].x"), format!("g[{u}].y"));
        let write = |q: usize, re: &str, im: &str| format!("g[{q}].x = {re};\ng[{q}].y = {im};\n");
        code += &each(&butterfly(root, r, read, write));
        code += "SYNC_FFT;\n";
        let store: String = places(layout, "y", &ys, per * layout.step(), r).iter().enumerate().map(|(q, to)| format!("{to} = g[{q}];\n")).collect();
        let store = each(&format!("idx y = {}, yat = {};\n{store}", layout.number_in("j"), layout.at_in("y")));
        code += &if i + 1 < radices.len() { store + "SYNC_FFT;\n" } else { last(&[each(&give(r)), store]) };
    }
    code
}
/// Point `q` of a pass as number `at` of the result of the group.
fn result(at: &str, q: usize) -> String {
    format!("give.x = (swap ? g[{q}].y : g[{q}].x) * scale;\ngive.y = (swap ? g[{q}].x : g[{q}].y) * scale;\nout[{at}] = give;\n")
}

/// The code of `each(e)` for every one of the `pairs` of frequencies of a group: item `t` has the pairs
/// `t + LOCAL_ITEMS e`.
fn pairs(h: usize, per_group: usize, each: impl Fn(usize) -> String) -> String {
    let all = per_group * h / 2;
    let one = |e: usize| {
        let sure = (e + 1) * LOCAL_ITEMS <= all;
        if sure { each(e) } else { format!("if (t + {}u < {all}u) {{\n{}}}\n", e * LOCAL_ITEMS, each(e)) }
    };
    (0..all.div_ceil(LOCAL_ITEMS)).map(one).collect()
}

/// The kernels for `h` points, with the parameters and buffers of `fft_local`, for one of its modes. `b` has the roots
/// of `2 h`, one by one.
pub(super) fn source(h: usize, mode: usize) -> String {
    let per = LocalPlan::new(h).expect("a length for local memory").per_group as usize;
    let half = h / 2;
    let count = (per * half).div_ceil(LOCAL_ITEMS);
    let index = |e: usize| format!("sig{e} = (t + {0}u) / {half}u, k{e} = (t + {0}u) % {half}u", e * LOCAL_ITEMS);
    let names: String = (0..count).map(|e| format!("idx {};\n", index(e))).collect();
    // Before: the pairs of a half spectrum, with real and imaginary parts swapped.
    let read = pairs(h, per, |e| {
        format!(
            "u[{e}] = in[sig{e} * {n}u + k{e}];\nv[{e}] = in[sig{e} * {n}u + {h}u - k{e}];\nr[{e}] = root[k{e}];\n\
             if (k{e} == 0u) q[{e}] = in[sig{e} * {n}u + {half}u];\n",
            n = h + 1
        )
    });
    let join = pairs(h, per, |e| {
        format!(
            "{{\nif (k{e} == 0u) u[{e}].y = v[{e}].y = 0.0f;\n\
             float sr = u[{e}].x + v[{e}].x, si = u[{e}].y - v[{e}].y, dr = u[{e}].x - v[{e}].x, di = u[{e}].y + v[{e}].y;\n\
             float c = di * r[{e}].x - dr * r[{e}].y, d = dr * r[{e}].x + di * r[{e}].y;\n\
             float2 z;\nz.x = si + d;\nz.y = sr - c;\ns[LOCAL_AT(sig{e} * {h}u + k{e})] = z;\n\
             z.x = d - si;\nz.y = sr + c;\n\
             if (k{e} == 0u) {{\nz.x = -2.0f * q[{e}].y;\nz.y = 2.0f * q[{e}].x;\n}}\n\
             s[LOCAL_AT(sig{e} * {h}u + (k{e} == 0u ? {half}u : {h}u - k{e}))] = z;\n}}\n"
        )
    });
    // After: the pairs of the spectrum of a real signal.
    let split = pairs(h, per, |e| {
        format!(
            "u[{e}] = s[LOCAL_AT(sig{e} * {h}u + k{e})];\nv[{e}] = s[LOCAL_AT(sig{e} * {h}u + (k{e} == 0u ? 0u : {h}u - k{e}))];\n\
             r[{e}] = root[k{e}];\nif (k{e} == 0u) q[{e}] = s[LOCAL_AT(sig{e} * {h}u + {half}u)];\n"
        )
    });
    let part = pairs(h, per, |e| {
        format!(
            "{{\nfloat sr = u[{e}].x + v[{e}].x, si = u[{e}].y - v[{e}].y, dr = u[{e}].x - v[{e}].x, di = u[{e}].y + v[{e}].y;\n\
             float c = dr * r[{e}].y + di * r[{e}].x, d = dr * r[{e}].x - di * r[{e}].y;\n\
             u[{e}].x = (sr + c) * half_scale;\nu[{e}].y = (si - d) * half_scale;\n\
             v[{e}].x = (sr - c) * half_scale;\nv[{e}].y = (-si - d) * half_scale;\n}}\n"
        )
    });
    let give = pairs(h, per, |e| {
        format!(
            "out[sig{e} * {n}u + k{e}] = u[{e}];\nout[sig{e} * {n}u + {h}u - k{e}] = v[{e}];\n\
             if (k{e} == 0u) {{\ngive.x = q[{e}].x * scale;\ngive.y = -q[{e}].y * scale;\nout[sig{e} * {n}u + {half}u] = give;\n}}\n",
            n = h + 1
        )
    });
    let r = local_radices(h).expect("a length for local memory")[0];
    let near: Vec<usize> = (0..per * h / r).map(|t| t / (h / r) * h + t % (h / r)).collect();
    let near = places(Layout::Apart(h), "at", &near, h / r, r);
    let first = |u: usize| {
        if mode == 2 {
            let start = if u == 0 { "idx atat = LOCAL_AT(at);\n" } else { "" };
            return format!("{start}g[{u}] = {};\n", near[u]);
        }
        take(&format!("at + {}u", u * (h / r)), u)
    };
    let direct = |r: usize| (0..r).map(|q| result(&format!("sig * {h}u + j + {}u", q * (h / r)), q)).collect::<String>();
    let last = |ways: &[String; 2]| ways[(mode == 1) as usize].clone();
    let passes = all_passes([h, per], false, &first, &direct, &last);
    let (before, after) = (
        format!("{{\nfloat2 u[{count}], v[{count}], q[{count}], r[{count}];\n{names}{read}{join}SYNC_FFT;\n}}\n"),
        format!(
            "SYNC_FFT;\n{{\nfloat half_scale = scale * 0.5f;\nfloat2 u[{count}], v[{count}], q[{count}], r[{count}];\n\
             {names}{split}{part}{give}}}\n"
        ),
    );
    let body = format!(
        "idx count = PARAM(0), t = LOCAL_ID;\nbool swap = PARAM(3) == 1u;\nfloat scale = AS_FLOAT(PARAM(4));\n\
         idx sig0 = GROUP_ID * {per}u;\nsig0 = sig0 + {per}u > count ? count - {per}u : sig0;\n\
         GLOBAL const float2* in = (GLOBAL const float2*)a + sig0 * {}u;\n\
         GLOBAL const float2* root = (GLOBAL const float2*)b;\n\
         GLOBAL float2* out = (GLOBAL float2*)o + sig0 * {}u;\n\
         float2 g[16], take, give;\n{}{passes}{}",
        if mode == 2 { h + 1 } else { h },
        if mode == 1 { h + 1 } else { h },
        if mode == 2 { &before } else { "" },
        if mode == 1 { &after } else { "" },
    );
    let code = format!(
        "KERNEL {}(GLOBAL float* o, GLOBAL const float* a, GLOBAL const float* b, Params p) {{\n\
         #ifdef __OPENCL_VERSION__\n__local float2 s[LOCAL_AT({all})];\n#else\n__shared__ float2 s[LOCAL_AT({all})];\n#endif\n\
         {}}}\n",
        name(h, mode),
        in_c(&body),
        all = (per * h).next_multiple_of(16)
    );
    placed(h, code)
}
/// The name of the kernel for `h` points and one of the modes.
pub(super) fn name(h: usize, mode: usize) -> String {
    format!("fft_local_{h}{}", ["", "_real", "_half"][mode])
}
/// Point `u` of a pass from number `at` of the input of the group.
fn take(at: &str, u: usize) -> String {
    format!("take = in[{at}];\ng[{u}].x = swap ? take.y : take.x;\ng[{u}].y = swap ? take.x : take.y;\n")
}

/// The transforms of columns of `h` points, neighbours in signals of `h` rows. Parameters: groups, columns of
/// a signal, whether to swap real and imaginary parts, scale, and the bits of the first table of roots of the whole
/// signal, in `c`, or 32 for the second launch. `b` has the roots of `2 h`, one by one. The first launch multiplies by the
/// roots and writes each column as a row; the second one writes them as columns.
pub(super) fn columns(h: usize) -> String {
    let per = COLUMN_POINTS / h;
    let r = local_radices(h).expect("a length for local memory")[0];
    // Only the first launch swaps what it reads, and the second one what it writes.
    let first = |u: usize| take(&format!("(j + {}u) * wide + sig", u * (h / r)), u).replace("swap", "swap_in");
    let give = |r: usize| {
        let rows = h / r;
        let turned: String = (0..r).map(|q| result(&format!("(j + {}u) * wide + sig", q * rows), q)).collect();
        // Root `column * (j + q rows)`: that of `column j`, times powers of that of `column rows`.
        let mut roots = String::from("float2 f[16];\nf[0] = f[1] = one;\n");
        let mut give = String::new();
        for q in 0..r {
            if q > 1 {
                roots += &format!("f[{q}] = FFT_TIMES(f[{}], f[{}]);\n", q / 2, q - q / 2);
            }
            let by = if q == 0 { "from".into() } else { format!("FFT_TIMES(from, f[{q}])") };
            give += &format!("give = {by};\nout[sig * {h}u + j + {}u] = FFT_TIMES(g[{q}], give);\n", q * rows);
        }
        format!(
            "if (shift == 32u) {{\n{turned}}} else {{\n\
             idx x_ = (column0 + sig) * j, y_ = (column0 + sig) * {rows}u;\n\
             float2 from = c2[x_ & mask], more = c2[mask + 1u + (x_ >> shift)], one = c2[y_ & mask], two = c2[mask + 1u + (y_ >> shift)];\n\
             from = FFT_TIMES(from, more);\none = FFT_TIMES(one, two);\n{roots}{give}}}\n"
        )
    };
    let passes = all_passes([h, per], true, &first, &give, &|ways| ways[0].clone());
    let body = format!(
        "idx wide = PARAM(1), t = LOCAL_ID, shift = PARAM(4), mask = shift == 32u ? 0u : (1u << shift) - 1u;\n\
         bool swap = PARAM(2) == 1u, swap_in = swap && shift != 32u;\nfloat scale = AS_FLOAT(PARAM(3));\n\
         idx column0 = GROUP_ID % (wide / {per}u) * {per}u, signal = GROUP_ID / (wide / {per}u);\n\
         GLOBAL const float2* in = (GLOBAL const float2*)a + signal * wide * {h}u + column0;\n\
         GLOBAL const float2* c2 = (GLOBAL const float2*)c;\n\
         GLOBAL float2* out = (GLOBAL float2*)o + signal * wide * {h}u + column0 * (shift == 32u ? 1u : {h}u);\n\
         float2 g[16], take, give;\n{passes}"
    );
    format!(
        "KERNEL fft_columns_{h}(GLOBAL float* o, GLOBAL const float* a, GLOBAL const float* b, GLOBAL const float* c, Params p) {{\n\
         #ifdef __OPENCL_VERSION__\n__local float2 s[{COLUMN_POINTS}];\n#else\n__shared__ float2 s[{COLUMN_POINTS}];\n#endif\n\
         {}}}\n",
        in_c(&body)
    )
}

/// Transforms with a `fft_chirp` of their own.
pub(super) const CHIRPS: [usize; 4] = [256, 512, 1024, 2048];

/// `fft_chirp` for transforms of `h` points, with its parameters and buffers, but for `b`: the roots of `2 h`, one
/// by one. A group takes twice as many signals, so that as many groups as the card has cores are enough for more.
pub(super) fn chirp(h: usize) -> String {
    let per = COLUMN_POINTS / h;
    let radices = local_radices(h).expect("a length for local memory");
    let r = radices[0];
    let near: Vec<usize> = (0..per * h / r).map(|t| t / (h / r) * h + t % (h / r)).collect();
    let near = places(Layout::Apart(h), "at", &near, h / r, r);
    // The signal by its numbers, with zeros up to `h`.
    let signal = |u: usize| {
        format!(
            "{{\nidx k = j + {}u;\ntake.x = take.y = give.x = give.y = 0.0f;\n\
             if (k < n && sig < here) {{\ntake = in[sig * n + k];\ngive = c2[k];\n}}\n\
             g[{u}] = FFT_TIMES(take, give);\n}}\n",
            u * (h / r)
        )
    };
    let again = |u: usize| {
        let start = if u == 0 { "idx atat = LOCAL_AT(at);\n" } else { "" };
        format!("{start}g[{u}] = {};\n", near[u])
    };
    // The way back is a transform with real and imaginary parts swapped.
    let turn = |r: usize| -> String {
        let one = |q: usize| {
            format!(
                "{{\nidx k = j + {}u;\ntake = c2[n + k];\ntake = FFT_TIMES(g[{q}], take);\ngive.x = take.y;\ngive.y = take.x;\n\
                 s[LOCAL_AT(sig * {h}u + k)] = give;\n}}\n",
                q * (h / r)
            )
        };
        (0..r).map(one).collect()
    };
    let end = |r: usize| -> String {
        let one = |q: usize| {
            format!(
                "{{\nidx k = j + {}u;\nif (k < n && sig < here) {{\ntake = c2[k];\ngive.x = g[{q}].y * scale;\n\
                 give.y = g[{q}].x * scale;\nout[sig * n + k] = FFT_TIMES(give, take);\n}}\n}}\n",
                q * (h / r)
            )
        };
        (0..r).map(one).collect()
    };
    let there = all_passes([h, per], false, &signal, &turn, &|ways| ways[0].clone());
    let back = all_passes([h, per], false, &again, &end, &|ways| ways[0].clone());
    let body = format!(
        "idx count = PARAM(0), n = PARAM(7), t = LOCAL_ID;\nfloat scale = AS_FLOAT(PARAM(4));\n\
         idx sig0 = GROUP_ID * {per}u, here = count - sig0;\n\
         GLOBAL const float2* in = (GLOBAL const float2*)a + sig0 * n;\n\
         GLOBAL const float2* c2 = (GLOBAL const float2*)c;\n\
         GLOBAL float2* out = (GLOBAL float2*)o + sig0 * n;\n\
         float2 g[16], take, give;\n{there}SYNC_FFT;\n{back}"
    );
    format!(
        "KERNEL fft_chirp_{h}(GLOBAL float* o, GLOBAL const float* a, GLOBAL const float* b, GLOBAL const float* c, Params p) {{\n\
         #ifdef __OPENCL_VERSION__\n__local float2 s[LOCAL_AT({COLUMN_POINTS})];\n#else\n__shared__ float2 s[LOCAL_AT({COLUMN_POINTS})];\n#endif\n\
         {}}}\n",
        in_c(&body)
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The 32 items that go together never take more than two values from one of the 16 banks of a group. When the
    /// signals went one after another they took eight, and a transform of 1M points a quarter longer.
    #[test]
    fn columns_spread_over_the_banks() {
        for h in COLUMNS {
            let per = COLUMN_POINTS / h;
            let layout = Layout::Woven(per);
            let mut l = 1;
            for r in local_radices(h).unwrap() {
                l *= r;
                let m = h / l;
                for first in (0..per * h / r).step_by(32) {
                    for u in 0..r {
                        let read = |j: usize| j / m * m * r + j % m + u * m;
                        let write = |j: usize| j + u * h / r;
                        for place in [&read as &dyn Fn(usize) -> usize, &write] {
                            let mut banks = [0; 16];
                            for item in first..first + 32 {
                                banks[layout.at(layout.number(item % per, place(item / per))) % 16] += 1;
                            }
                            assert!(banks.iter().all(|&n| n <= 2), "{h} points, radix {r}, item {first}, point {u}: {banks:?}");
                        }
                    }
                }
            }
        }
    }

    /// Every point has a place of its own.
    #[test]
    fn places_do_not_repeat() {
        for h in COLUMNS {
            for layout in [Layout::Woven(COLUMN_POINTS / h), Layout::Apart(h)] {
                let mut seen = vec![false; COLUMN_POINTS];
                for i in 0..COLUMN_POINTS {
                    assert!(!std::mem::replace(&mut seen[layout.at(i)], true), "{h} points: {i}");
                }
            }
        }
    }
}
