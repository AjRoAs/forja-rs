//! Direct contiguous operations; other layouts and backends use the tensor composition.
use super::{Backend, Buf, Kernel, Shader, Wgsl};
use std::prelude::v1::*;
use std::sync::{Arc, OnceLock};
#[path = "cpu_movement.rs"]
mod cpu;

type Host = fn(&[&[u32]], &[u32], &mut [u32]);
/// PTX of `native/movement.c`, for `compute_50`, so that CUDA needs no NVRTC.
const PTX: &str = include_str!("../../assets/cuda/movement.ptx");
/// The C source of all kernels, that `assets/cuda/movement.ptx` is compiled from.
pub(crate) const SOURCE: &str = include_str!("native/movement.c");
#[cfg(all(test, feature = "native"))]
pub(crate) fn embedded_ptx() -> &'static str {
    PTX
}

fn make(name: &str, cpu: Host, inputs: &[&str], body: &str) -> Kernel {
    with_output(name, cpu, "u32", inputs, body, "")
}
fn with_output(
    name: &str,
    cpu: Host,
    out: &str,
    inputs: &[&str],
    body: &str,
    functions: &str,
) -> Kernel {
    Kernel {
        name: name.into(),
        cpu: Some(Arc::new(cpu)),
        c: Some(SOURCE.into()),
        ptx: Some(PTX.into()),
        wgsl: Some(Wgsl {
            output: out.into(),
            inputs: inputs.iter().map(|s| (*s).into()).collect(),
            body: body.into(),
            functions: functions.into(),
        }),
    }
}

pub(crate) fn choose() -> &'static Kernel {
    static K: OnceLock<Kernel> = OnceLock::new();
    K.get_or_init(|| {
        make(
            "move_choose",
            cpu::choose,
            &["u32"; 3],
            "
        let yes = (c[i >> 2u] >> (8u * (i & 3u))) & 255u;
        o[i] = select(b[i], a[select(i, 0u, param(0u) != 0u)], yes != 0u);",
        )
    })
}

pub(crate) fn lt() -> &'static Kernel {
    static K: OnceLock<Kernel> = OnceLock::new();
    K.get_or_init(|| {
        make(
            "move_lt",
            cpu::lt,
            &["f32"; 2],
            "
        var bits = 0u;
        for (var j = 0u; j < 4u; j++) {
            let at = 4u*i + j;
            if (at < param(0u) && a[at] < b[at]) { bits |= 1u << (8u*j); }
        }
        o[i] = bits;",
        )
    })
}

pub(crate) fn triangle() -> &'static Kernel {
    static K: OnceLock<Kernel> = OnceLock::new();
    K.get_or_init(|| {
        make(
            "move_triangle",
            cpu::triangle,
            &["u32"],
            "
        let delta = i32(i % param(1u)) - i32((i / param(1u)) % param(0u));
        let k = bitcast<i32>(param(2u));
        var v = 0u;
        if (select(delta >= k, delta <= k, param(3u) != 0u)) { v = a[i]; }
        o[i] = v;",
        )
    })
}

/// Items that have something to do in a launch of `k` in C for `words` of result, if they are fewer: those of
/// `move_select` copy two words where they fit, and starting the other half took 0.024 ms of 0.378 in the rows of
/// an embedding on an RTX 5060 Ti.
#[cfg(feature = "native")]
pub(crate) fn items(k: &Kernel, params: &[u32], words: usize) -> Option<usize> {
    let own = k.name == "move_select" && k.c.as_deref() == Some(SOURCE);
    (own && params.get(2)?.is_multiple_of(2)).then(|| words.div_ceil(2))
}

/// The kernel of this family with this name.
pub(crate) fn named(name: &str) -> Option<&'static Kernel> {
    match name {
        "move_choose" => Some(choose()),
        "move_lt" => Some(lt()),
        "move_triangle" => Some(triangle()),
        "move_take" => Some(take()),
        "move_roll" => Some(roll()),
        "move_scatter" => Some(scatter()),
        "move_count" => Some(&compaction()[0]),
        "move_group" => Some(&compaction()[1]),
        "move_place" => Some(&compaction()[2]),
        "move_compact" => Some(&compaction()[3]),
        "move_pick" => Some(&compaction()[4]),
        "move_spread" => Some(&compaction()[5]),
        "move_tile" => Some(tile()),
        _ => listed(name),
    }
}

/// Mask compaction on GPUs, which a host reads directly instead: nonzero bytes per block of 32,
/// their sums per group of 64 blocks and, once the host has the offsets of the groups, where the
/// first of every block goes with a bit for each byte. With that, `(e / step) % size` of every
/// nonzero byte `e`, in order; the same for the elements of a buffer; and those put back.
pub(crate) fn compaction() -> &'static [Kernel; 6] {
    static K: OnceLock<[Kernel; 6]> = OnceLock::new();
    K.get_or_init(|| {
        let functions = "
fn bytes(w: u32) -> u32 {
    return u32((w & 0xffu) != 0u) + u32((w & 0xff00u) != 0u) + u32((w & 0xff0000u) != 0u) + u32((w >> 24u) != 0u);
}
fn word(k: u32, len: u32) -> u32 {
    if (4u * k >= len) { return 0u; }
    let left = len - 4u * k;
    return select(a[k] & ((1u << (8u * left)) - 1u), a[k], left >= 4u);
}";
        let count = "
        var n = 0u;
        let len = param(0u);
        for (var k = 0u; k < 8u; k++) { n += bytes(word(8u * i + k, len)); }
        o[i] = n;";
        let group = "
        var n = 0u;
        for (var k = 64u * i; k < 64u * i + 64u && k < param(0u); k++) { n += a[k]; }
        o[i] = n;";
        let place = "
        if (i >= param(1u)) { return; }
        var at = b[i / 64u];
        var bits = 0u;
        let len = param(0u);
        for (var k = i / 64u * 64u; k < i; k++) { at += c[k]; }
        for (var k = 0u; k < 8u; k++) {
            let w = word(8u * i + k, len);
            let held = (vec4(w) & vec4(0xffu, 0xff00u, 0xff0000u, 0xff000000u)) != vec4(0u);
            bits |= dot(select(vec4(0u), vec4(1u, 2u, 4u, 8u), held), vec4(1u)) << (4u * k);
        }
        o[2u * i] = at;
        o[2u * i + 1u] = bits;";
        // Item `i` takes eight elements. All that it needs is read before anything is written.
        let walk = |before: &str, value: &dyn Fn(usize) -> String| {
            let mut s = format!(
                "
        let first = 8u * i;
        let len = param(0u);
        let most = param(1u);
        if (first >= len) {{ return; }}
        let block = a[i / 4u * 2u + 1u];
        let shift = 8u * (i % 4u);
        var at = a[i / 4u * 2u] + countOneBits(block & ((1u << shift) - 1u));
        let bits = block >> shift;{before}"
            );
            for k in 0..8 {
                let x = value(k);
                s += &format!("\n        if ((bits & {}u) != 0u && at < most) {{ o[at] = {x}; at++; }}", 1 << k);
            }
            s
        };
        let compact = walk("\n        let step = param(2u);\n        let size = param(3u);", &|k| {
            format!("((first + {k}u) / step) % size")
        });
        let reads: String = (0..8)
            .map(|k| format!("\n        var x{k} = 0u; if (first + {k}u < len) {{ x{k} = b[first + {k}u]; }}"))
            .collect();
        let pick = walk(&reads, &|k| format!("x{k}"));
        let spread = "
        let bits = a[i / 32u * 2u + 1u];
        let one = 1u << (i % 32u);
        let at = a[i / 32u * 2u] + countOneBits(bits & (one - 1u));
        if ((bits & one) != 0u && at < param(0u)) { o[i] = c[at]; } else { o[i] = b[i]; }";
        let gpu = |name: &str, inputs: &[&str], body: &str, functions: &str| {
            let mut k = with_output(name, cpu::take, "u32", inputs, body, functions);
            k.cpu = None;
            k
        };
        [
            gpu("move_count", &["u32"], count, functions),
            gpu("move_group", &["u32"], group, ""),
            gpu("move_place", &["u32"; 3], place, functions),
            gpu("move_compact", &["u32"], &compact, ""),
            gpu("move_pick", &["u32"; 2], &pick, ""),
            gpu("move_spread", &["u32"; 3], spread, ""),
        ]
    })
}

const WRAP: &str = "
fn wrap(j: i32, n: u32) -> u32 {
    let k = select(j, j + i32(n), j < 0);
    return u32(clamp(k, 0, i32(n) - 1));
}";

// Pieces of the kernels with an item for each column, that go through its rows by fours: reads that
// do not wait for each other.
const COPY: &str = "
        let n = param(0u); let m = param(1u); let inner = param(2u);
        let base = i / inner * n * inner + i % inner;
        let from_ = i / inner * m * inner + i % inner;
        var j = 0u;
        var k = 0u;
        for (; j + 4u <= n; j += 4u) {
            let to = base + j * inner;
            let x = vec4(a[to], a[to + inner], a[to + 2u * inner], a[to + 3u * inner]);
            o[to] = x.x; o[to + inner] = x.y; o[to + 2u * inner] = x.z; o[to + 3u * inner] = x.w;
        }
        for (; j < n; j++) { o[base + j * inner] = a[base + j * inner]; }";
const READ: &str = "
            let at = from_ + k * inner;
            let t = vec4(base) + inner * vec4(wrap(b[at], n), wrap(b[at + inner], n), wrap(b[at + 2u * inner], n), wrap(b[at + 3u * inner], n));
            let v = vec4(c[at], c[at + inner], c[at + 2u * inner], c[at + 3u * inner]);";
const WRITE: &str = "
            o[t.x] = WRITTEN.x; o[t.y] = WRITTEN.y; o[t.z] = WRITTEN.z; o[t.w] = WRITTEN.w;";

/// Element `idx[i]` along the middle axis of `[outer, n, inner]`, for indices `[outer, m, inner]`
/// counted from the end when negative. Params: `n`, `m`, `inner`.
pub(crate) fn take() -> &'static Kernel {
    static K: OnceLock<Kernel> = OnceLock::new();
    K.get_or_init(|| {
        let body = "
        let n = param(0u); let m = param(1u); let inner = param(2u);
        o[i] = a[(i / (m * inner) * n + wrap(b[i], n)) * inner + i % inner];";
        with_output("move_take", cpu::take, "u32", &["u32", "i32"], body, WRAP)
    })
}

/// Element `i` of `[outer, n, inner]` moved `shift < n` places along the middle axis, wrapping
/// around. Params: `n`, `inner`, `shift`.
pub(crate) fn roll() -> &'static Kernel {
    static K: OnceLock<Kernel> = OnceLock::new();
    K.get_or_init(|| {
        let body = "
        let n = param(0u); let inner = param(1u); let j = i / inner % n;
        o[i] = a[i + ((j + n - param(2u)) % n - j) * inner];";
        make("move_roll", cpu::roll, &["u32"], body)
    })
}

/// Values `[outer, m, inner]` combined in order into the middle axis of `[outer, n, inner]`,
/// starting from the own values. Params: `n`, `m`, `inner`, the operation (0 sum, 1 largest,
/// 2 smallest) and `outer * inner`, the items that work: one per column.
pub(crate) fn scatter() -> &'static Kernel {
    static K: OnceLock<Kernel> = OnceLock::new();
    K.get_or_init(|| {
        let functions = format!(
            "{WRAP}
fn is_nan(x: f32) -> bool {{ return (bitcast<u32>(x) & 0x7fffffffu) > 0x7f800000u; }}
fn combine(op: u32, w: f32, v: f32) -> f32 {{
    if (op == 0u) {{ return w + v; }}
    if (op == 1u) {{ return select(w, v, v > w || is_nan(v)); }}
    return select(w, v, v < w || is_nan(v));
}}"
        );
        let body = format!("
        let op = param(3u);
        if (i >= param(4u)) {{ return; }}{COPY}
        // Of four values, those that land on the same element go on from the result of the one before.
        for (; k + 4u <= m; k += 4u) {{{READ}
            var w = vec4(o[t.x], o[t.y], o[t.z], o[t.w]);
            w.x = combine(op, w.x, v.x);
            w.y = combine(op, select(w.y, w.x, t.y == t.x), v.y);
            w.z = combine(op, select(select(w.z, w.x, t.z == t.x), w.y, t.z == t.y), v.z);
            w.w = combine(op, select(select(select(w.w, w.x, t.w == t.x), w.y, t.w == t.y), w.z, t.w == t.z), v.w);{WRITE}
        }}
        for (; k < m; k++) {{
            let to = base + wrap(b[from_ + k * inner], n) * inner;
            o[to] = combine(op, o[to], c[from_ + k * inner]);
        }}").replace("WRITTEN", "w");
        with_output(
            "move_scatter",
            cpu::scatter,
            "f32",
            &["f32", "i32", "f32"],
            &body,
            &functions,
        )
    })
}

/// Words that a group of [`tile`] shares, and what it needs with the rest, in bytes.
const TILE: usize = 4096;
const SHARED: u32 = 4 * (4096 + 2 * 256);

/// [`scatter`] and [`put`] (operation 3) with some neighbouring columns in the shared memory of each
/// group. Params: those of [`scatter`] and how many columns. For WGSL it is a whole shader:
/// [`by_tiles`].
fn tile() -> &'static Kernel {
    static K: OnceLock<Kernel> = OnceLock::new();
    K.get_or_init(|| Kernel {
        name: "move_tile".into(),
        c: Some(SOURCE.into()),
        ptx: Some(PTX.into()),
        ..Default::default()
    })
}

/// Runs [`tile`] with the params of [`scatter`], if the columns fit in the shared memory of a GPU.
pub(crate) fn by_tiles(device: &dyn Backend, inputs: &[&Buf], params: [u32; 5], out: usize) -> Option<Buf> {
    let [n, _, _, _, columns] = params;
    // Fewer rows would leave fewer launched groups than tiles. An item for each column is faster only
    // if its values land on few rows: 16 M values take an RTX 5060 Ti 0.8 ms if those of a column go to
    // one row, and 8.5 at random positions, against 1.4 here.
    let fits = (16..=TILE as u32).contains(&n);
    if !fits || device.host(inputs[0]).is_some() {
        return None;
    }
    let mut width = 16;
    while n * width > TILE as u32 {
        width /= 2;
    }
    let params = [&params[..], &[width]].concat();
    let shader = Shader {
        name: "move_tile",
        output: "u32",
        inputs: &["u32", "i32", "u32"],
        source: &|| include_str!("gpu/move_tile.wgsl").into(),
    };
    let tiles = columns.div_ceil(width);
    let high = tiles.div_ceil(1 << 15);
    if device.shared_memory().is_some_and(|bytes| bytes >= SHARED) {
        return device.dispatch(&shader, inputs, &params, out, [tiles.div_ceil(high), high, 1]);
    }
    device.custom(tile(), inputs, &params, out)
}

/// Whether a launch stays inside its buffers, for a server that runs kernels by name.
pub(crate) fn fits(name: &str, inputs: &[usize], params: &[u32], out: usize) -> Option<bool> {
    let p = |k: usize| params.get(k).map(|&v| v as usize);
    Some(match (name, inputs) {
        ("move_choose", &[a, b, c]) if params.len() == 1 && p(0)? <= 1 => {
            a >= if p(0)? == 1 { 1 } else { out } && b >= out && 4 * c >= out
        }
        ("move_lt", &[a, b]) if params.len() == 1 => {
            let n = p(0)?;
            out == n.div_ceil(4) && a >= n && b >= n
        }
        ("move_triangle", &[a]) if params.len() == 4 && p(3)? <= 1 => {
            let (rows, cols) = (p(0)?, p(1)?);
            rows > 0 && cols > 0 && out.is_multiple_of(cols) && a >= out
        }
        ("move_take", &[a, b]) if params.len() == 3 => {
            let (n, block) = (p(0)?, p(1)?.checked_mul(p(2)?)?);
            n > 0
                && block > 0
                && out.is_multiple_of(block)
                && b >= out
                && a >= out / block * n * p(2)?
        }
        ("move_scatter", &[a, b, c]) if params.len() == 5 && p(3)? <= 2 => {
            let (n, m, inner, cols) = (p(0)?, p(1)?, p(2)?, p(4)?);
            let outer = cols.checked_div(inner)?;
            let whole = outer.checked_mul(n)?.checked_mul(inner)?;
            let from = outer.checked_mul(m)?.checked_mul(inner)?;
            n > 0
                && cols.is_multiple_of(inner)
                && out == whole
                && a >= out
                && b >= from
                && c >= from
        }
        ("move_tile", &[a, b, c]) if params.len() == 6 && p(3)? <= 3 => {
            let (n, width) = (p(0)?, p(5)?);
            let op = [params[0], params[1], params[2], 0, params[4]];
            [1, 2, 4, 8, 16].contains(&width) && n * width <= TILE && fits("move_scatter", &[a, b, c], &op, out)?
        }
        ("move_count", &[a]) if params.len() == 1 => a >= p(0)?.div_ceil(4),
        ("move_roll", &[a]) if params.len() == 3 => {
            let block = p(0)?.checked_mul(p(1)?)?;
            block > 0 && p(2)? < p(0)? && out.is_multiple_of(block) && a >= out
        }
        ("move_group", &[a]) if params.len() == 1 => a >= p(0)?.min(out.saturating_mul(64)),
        ("move_place", &[a, b, c]) if params.len() == 2 => {
            let blocks = p(1)?;
            a >= p(0)?.div_ceil(4) && b >= blocks.div_ceil(64) && c >= blocks && out >= blocks.checked_mul(2)?
        }
        // The places come from the client, so the kernels check them against the results.
        ("move_compact", &[a]) if params.len() == 4 => {
            a >= p(0)?.div_ceil(32) * 2 && out >= p(1)? && p(2)? > 0 && p(3)? > 0
        }
        ("move_pick", &[a, b]) if params.len() == 2 => {
            a >= p(0)?.div_ceil(32) * 2 && b >= p(0)? && out >= p(1)?
        }
        ("move_spread", &[a, b, c]) if params.len() == 1 => {
            a >= out.div_ceil(32) * 2 && b >= out && c >= p(0)?
        }
        _ => return listed_fits(name, inputs, params, out),
    })
}

macro_rules! kernels {
    ($($(#[$doc:meta])* $name:ident = $kernel:literal, $cpu:expr, $out:literal, $inputs:expr, $functions:expr, $body:expr;)*) => {
        $($(#[$doc])*
        pub(crate) fn $name() -> &'static Kernel {
            static K: OnceLock<Kernel> = OnceLock::new();
            K.get_or_init(|| with_output($kernel, $cpu, $out, &$inputs, $body, $functions))
        })*
        /// Those of the macro, by name.
        fn listed(name: &str) -> Option<&'static Kernel> {
            match name {
                $($kernel => Some($name()),)*
                _ => None,
            }
        }
    };
}

const EDGE: &str = "
fn edge(j: u32, before: u32, n: u32, mode: u32) -> u32 {
    var k = i32(j) - i32(before);
    let m = i32(n);
    if (k >= 0 && k < m) { return u32(k); }
    if (mode == 0u) { return u32(select(2 * (m - 1) - k, -k, k < 0)); }
    if (mode == 1u) { return select(n - 1u, 0u, k < 0); }
    k = k % m;
    return u32(select(k, k + m, k < 0));
}";

const SMALL_LINE: &str = "
fn small_line(line: u32) -> u32 {
    var rest = line;
    var at = param(2u) + rest % param(5u) * param(9u);
    rest /= param(5u);
    at += rest % param(4u) * param(8u);
    return at + rest / param(4u) * param(7u);
}";

/// Where the square of an invocation is read, `s` apart, and written, `next` apart, in words.
pub(crate) const TURN: &str = "
        let bits = param(0u); let per = 32u / bits; let shift = select(2u, 1u, bits == 16u);
        let row = param(11u); let n = param(6u); let m = param(3u + row); let s = param(10u) >> shift;
        let across = (n + 16u * per - 1u) / (16u * per); let down = (m + 8u * per - 1u) / (8u * per);
        let tile = i / 128u; let rest = tile / across; var plane = rest / down;
        let c = (tile % across * 16u + i % 16u) * per; let r = (rest % down * 8u + i % 128u / 16u) * per;
        if (c >= n || r >= m) { return; }
        var src = param(2u) + c * param(10u) + r; var dst = c; var step = n; var next = 0u;
        for (var d = 3u; d > 0u; d--) {
            let size = param(2u + d);
            if (d - 1u == row) {
                dst += r * step;
                next = step >> shift;
            } else {
                let k = plane % size;
                plane /= size;
                src += k * param(6u + d);
                dst += k * step;
            }
            step *= size;
        }
        if (plane != 0u) { return; }
        src = src >> shift;
        dst = dst >> shift;";

/// The same in C: the macro `TURN`.
#[cfg(feature = "native")]
pub(crate) fn turn_places() -> &'static str {
    let rest = SOURCE.split_once("// ---- places of a turn").expect("the mark").1;
    let text = rest.split_once('\n').expect("a line").1;
    text.split_once("// ---- end of the places").expect("the end").0
}

/// Which axis of a view of elements of `bits` bits is contiguous in its source, if [`turn`] can make the
/// view: squares of whole words, and no more tiles than groups that a result of this size launches.
/// Sizes and strides of four axes.
pub(crate) fn turns(bits: usize, first: usize, sizes: &[u32], strides: &[u32]) -> Option<usize> {
    let per = 32 / bits;
    let whole = |v: u32| (v as usize).is_multiple_of(per);
    let row = (0..3).find(|&d| strides[d] == 1 && sizes[d] as usize >= per)?;
    let lines = (0..4).all(|d| d == row || sizes[d] == 1 || whole(strides[d]));
    if !(first.is_multiple_of(per) && lines && strides[3] != 0 && whole(sizes[3]) && whole(sizes[row])) {
        return None;
    }
    let len: usize = sizes.iter().map(|&n| n as usize).product();
    let (n, m) = (sizes[3] as usize, sizes[row] as usize);
    // WebGPU has groups of 128 and the others of 256.
    let enough = [128, 256].into_iter().all(|group| {
        let tiles = n.div_ceil(16 * per) * m.div_ceil(group / 16 * per) * (len / n / m);
        tiles * group <= len / per
    });
    enough.then_some(row)
}

kernels! {
    /// `start + i * step` in 32 bits, wrapping around. Params: `start`, `step`.
    line = "move_line", cpu::line, "u32", [], "", "o[i] = param(0u) + i * param(1u);";

    /// Where the column minus the row of a matrix is in `lo..=hi`. Params: columns, `lo`, `hi`, 1
    /// for `F32` instead of `Bool`, and the elements.
    band = "move_band", cpu::band, "u32", [], "", "
        let lo = bitcast<i32>(param(1u)); let hi = bitcast<i32>(param(2u));
        let cols = param(0u);
        let at = select(4u * i, i, param(3u) != 0u);
        var col = at % cols;
        var d = i32(col) - i32(at / cols);
        if (param(3u) != 0u) {
            o[i] = select(0u, 0x3f800000u, d >= lo && d <= hi);
            return;
        }
        var bits = 0u;
        for (var j = 0u; j < 4u; j++) {
            if (at + j < param(4u) && d >= lo && d <= hi) { bits |= 1u << (8u * j); }
            col++;
            d++;
            if (col == cols) { col = 0u; d -= i32(cols) + 1; }
        }
        o[i] = bits;";

    /// Four axes read through strides that may be negative, wrapping around 32 bits. Params: where
    /// the first element is, 4 sizes, 4 strides.
    walk = "move_walk", cpu::walk, "u32", ["u32"], "", "
        var at = param(0u); var rest = i;
        for (var d = 3u; d > 0u; d--) {
            at += rest % param(1u + d) * param(5u + d);
            rest /= param(1u + d);
        }
        o[i] = a[at + rest * param(5u)];";

    /// Four axes with a border. Params: 0 mirrors, 1 repeats the edge and 2 goes around; then 4
    /// sizes of the result, 4 of the input, and how much goes before.
    pad = "move_pad", cpu::pad, "u32", ["u32"], EDGE, "
        var at = 0u; var rest = i; var size = 1u;
        for (var d = 4u; d > 0u; d--) {
            at += size * edge(rest % param(d), param(8u + d), param(4u + d), param(0u));
            size *= param(4u + d);
            rest /= param(d);
        }
        o[i] = a[at];";

    /// `a`, of four axes, with `b` in a window. Params, 4 of each: the sizes, where the window
    /// starts, one of how many it takes, how many, and the strides of `b`, which may be negative;
    /// then where `b` starts.
    paste = "move_paste", cpu::paste, "u32", ["u32", "u32"], "", "
        var rest = i; var at = param(20u); var inside = true;
        for (var d = 4u; d > 0u; d--) {
            let j = rest % param(d - 1u) - param(3u + d);
            let s = param(7u + d);
            rest /= param(d - 1u);
            let k = j / s;
            if (k >= param(11u + d) || k * s != j) { inside = false; }
            at += k * param(15u + d);
        }
        if (inside) { o[i] = b[at]; } else { o[i] = a[i]; }";

    /// [`walk`] for elements of 8 or 16 bits. Params: the bits, the elements of the result, where the
    /// first one is, 4 sizes, 4 strides.
    small = "move_small", cpu::small, "u32", ["u32"], SMALL_LINE, "
        let bits = param(0u); let per = 32u / bits; let shift = select(2u, 1u, bits == 16u);
        let mask = (1u << bits) - 1u; let e = per * i; let n = param(6u);
        var line = e / n; var c = e - line * n; var word = 0u;
        var at = small_line(line) + c * param(10u);
        for (var k = 0u; k < per && e + k < param(1u); k++) {
            word |= ((a[at >> shift] >> ((at & (per - 1u)) * bits)) & mask) << (k * bits);
            at += param(10u);
            c++;
            if (c == n) { c = 0u; line++; at = small_line(line); }
        }
        o[i] = word;";

    /// [`small`] for a transposition whose lines are whole words, a square of elements at a time.
    /// Params: those, and which axis of the result is contiguous in `a`. See [`turns`].
    turn = "move_turn", cpu::small, "u32", ["u32"], "", &format!("{TURN}
        let x = a[src]; let y = a[src + s];
        if (bits == 16u) {{
            o[dst] = (x & 0xffffu) | (y << 16u);
            o[dst + next] = (x >> 16u) | (y & 0xffff0000u);
            return;
        }}
        let z = a[src + 2u * s]; let w = a[src + 3u * s];
        let pairs = vec2(0x00ff00ffu);
        let low = (vec2(x, z) & pairs) | ((vec2(y, w) & pairs) << vec2(8u));
        let high = ((vec2(x, z) >> vec2(8u)) & pairs) | (vec2(y, w) & vec2(0xff00ff00u));
        o[dst] = (low.x & 0xffffu) | (low.y << 16u);
        o[dst + next] = (high.x & 0xffffu) | (high.y << 16u);
        o[dst + 2u * next] = (low.x >> 16u) | (low.y & 0xffff0000u);
        o[dst + 3u * next] = (high.x >> 16u) | (high.y & 0xffff0000u);");

    /// [`join`] for elements of 8 or 16 bits. Params: the bits, the elements of the result, `n`, `m`.
    join_small = "move_join_small", cpu::join_small, "u32", ["u32"; 2], "", "
        let bits = param(0u); let per = 32u / bits; let shift = select(2u, 1u, bits == 16u);
        let mask = (1u << bits) - 1u; let n = param(2u); let m = param(3u); var word = 0u;
        for (var k = 0u; k < per && per * i + k < param(1u); k++) {
            let e = per * i + k; let row = e / (n + m); let c = e - row * (n + m);
            var at = row * n + c;
            var w = 0u;
            if (c < n) { w = a[at >> shift]; } else { at = row * m + c - n; w = b[at >> shift]; }
            word |= ((w >> ((at & (per - 1u)) * bits)) & mask) << (k * bits);
        }
        o[i] = word;";

    /// Rows of `n` words of `a`, each followed by one of `m` of `b`. Params: `n`, `m`, and the words before the first
    /// row in `a` and in `b`.
    join = "move_join", cpu::join, "u32", ["u32"; 2], "", "
        let n = param(0u); let m = param(1u); let row = i / (n + m); let at = i - row * (n + m);
        if (at < n) { o[i] = a[param(2u) + row * n + at]; } else { o[i] = b[param(3u) + row * m + at - n]; }";

    /// Entries `b` of the middle axis of `[outer, n, inner]`. Params: `n`, how many, `inner`.
    select = "move_select", cpu::select, "u32", ["u32", "i32"], WRAP, "
        let n = param(0u); let m = param(1u); let inner = param(2u); let q = i / inner;
        let j = select(b[q % m], max(b[q % m], 0), param(3u) != 0u);
        o[i] = a[(q / m * n + wrap(j, n)) * inner + i % inner];";

    /// `a` of `[outer, n, inner]`, but for the entries `j` with `c[j] > 0`: those are entry
    /// `c[j] - 1` of `b`, of `[outer, m, inner]`. Params: `n`, `m`, `inner`.
    merge = "move_merge", cpu::merge, "u32", ["u32"; 3], "", "
        let n = param(0u); let m = param(1u); let inner = param(2u); let q = i / inner;
        let k = c[q % n];
        if (k == 0u || k > m) { o[i] = a[i]; } else { o[i] = b[(q / n * m + k - 1u) * inner + i % inner]; }";

    /// `a` of `[outer, n, inner]` plus the entries of `b`, of `[outer, m, inner]`, that `c` groups
    /// by entry of `a`: `n + 1` starts and then their numbers. Params: `n`, `m`, `inner`.
    add = "move_add", cpu::add, "f32", ["f32", "f32", "u32"], "", "
        let n = param(0u); let m = param(1u); let inner = param(2u); let q = i / inner; let j = q % n;
        var sum = 0.0;
        let end = min(c[j + 1u], m);
        if (c[j] >= end) { o[i] = a[i]; return; }
        for (var s = c[j]; s < end; s++) { sum += b[(q / n * m + c[n + 1u + s] % m) * inner + i % inner]; }
        o[i] = a[i] + sum;";

    /// [`scatter`] that writes over what there is, for any 32-bit type. Params: `n`, `m`, `inner`
    /// and the columns.
    put = "move_put", cpu::put, "u32", ["u32", "i32", "u32"], WRAP, &format!("
        if (i >= param(3u)) {{ return; }}{COPY}
        for (; k + 4u <= m; k += 4u) {{{READ}{WRITE}
        }}
        for (; k < m; k++) {{ o[base + wrap(b[from_ + k * inner], n) * inner] = c[from_ + k * inner]; }}").replace("WRITTEN", "v");

    /// 1 at the class of each row and 0 elsewhere. Params: the classes.
    hot = "move_hot", cpu::hot, "f32", ["u32"], "", "
        o[i] = select(0.0, 1.0, a[i / param(0u)] == i % param(0u));";

    /// Sliding windows of images as columns `[images, window, windows]`. Params, 2 of each: the
    /// size of the image and of the window, how many windows, stride, dilation, and zeros before.
    unfold = "move_unfold", cpu::unfold, "u32", ["u32"], "", "
        var rest = i; var x = rest % param(5u) * param(7u);
        rest /= param(5u);
        var y = rest % param(4u) * param(6u);
        rest /= param(4u);
        x += rest % param(3u) * param(9u) - param(11u);
        rest /= param(3u);
        y += rest % param(2u) * param(8u) - param(10u);
        rest /= param(2u);
        if (y < param(0u) && x < param(1u)) {
            o[i] = a[(rest * param(0u) + y) * param(1u) + x];
        } else {
            o[i] = 0u;
        }";

    /// The adjoint of [`unfold`], with its params.
    fold = "move_fold", cpu::fold, "f32", ["f32"], "", "
        let x = i % param(1u) + param(11u); let line = i / param(1u);
        let y = line % param(0u) + param(10u); let image = line / param(0u);
        var sum = 0.0;
        for (var u = 0u; u < param(2u); u++) {
            let dy = y - u * param(8u);
            let r = dy / param(6u);
            if (r >= param(4u) || r * param(6u) != dy) { continue; }
            for (var v = 0u; v < param(3u); v++) {
                let dx = x - v * param(9u);
                let s = dx / param(7u);
                if (s >= param(5u) || s * param(7u) != dx) { continue; }
                sum += a[(((image * param(2u) + u) * param(3u) + v) * param(4u) + r) * param(5u) + s];
            }
        }
        o[i] = sum;";
}

/// How [`fits`] reads four sizes.
fn product(sizes: &[u32]) -> Option<usize> {
    sizes.iter().try_fold(1usize, |all, &n| all.checked_mul(n as usize))
}

/// Whether reading axes of `sizes` from `first` with strides that wrap around stays below `len`.
fn reads(first: u32, sizes: &[u32], strides: &[u32], len: usize) -> bool {
    let (mut low, mut high) = (i64::from(first), i64::from(first));
    for (&n, &s) in sizes.iter().zip(strides) {
        let far = i64::from(n) - 1;
        let Some(span) = far.checked_mul(i64::from(s as i32)) else { return false };
        if span.unsigned_abs() > 1 << 40 {
            return false;
        }
        (low, high) = (low + span.min(0), high + span.max(0));
    }
    low >= 0 && high < (len as i64).min(1 << 32)
}

/// [`fits`] for the kernels of the macro.
fn listed_fits(name: &str, inputs: &[usize], params: &[u32], out: usize) -> Option<bool> {
    let p = |k: usize| params.get(k).map(|&v| v as usize);
    let positive = |range: std::ops::Range<usize>| params.get(range).map(|v| !v.contains(&0));
    Some(match (name, inputs) {
        ("move_line", &[]) => params.len() == 2,
        ("move_band", &[]) => params.len() == 5 && p(0)? > 0,
        ("move_walk", &[a]) if params.len() == 9 => {
            positive(1..5)? && out <= product(&params[1..5])? && reads(params[0], &params[1..5], &params[5..], a)
        }
        ("move_pad", &[a]) if params.len() == 13 && p(0)? <= 2 => {
            let small = params[1..].iter().all(|&v| v < 1 << 30);
            // A mirror reaches as far as the axis; the others, anywhere.
            let mirrored = (0..4).all(|d| {
                let (to, n, before) = (params[1 + d], params[5 + d], params[9 + d]);
                params[0] != 0 || before < n.max(1) && to.saturating_sub(before + n) < n.max(1)
            });
            small && mirrored && positive(1..9)? && out <= product(&params[1..5])? && a >= product(&params[5..9])?
        }
        ("move_paste", &[a, b]) if params.len() == 21 => {
            positive(0..4)? && positive(8..16)? && a >= out && reads(params[20], &params[12..16], &params[16..20], b)
        }
        ("move_small" | "move_turn", &[a]) if params.len() == 11 + usize::from(name == "move_turn") => {
            let (bits, len) = (p(0)?, p(1)?);
            if !matches!(bits, 8 | 16) || !positive(3..7)? {
                return Some(false);
            }
            let (sizes, strides) = (&params[3..7], &params[7..11]);
            let turned = || product(sizes) == Some(len) && turns(bits, params[2] as usize, sizes, strides) == p(11);
            len <= product(sizes)?
                && out == len.div_ceil(32 / bits)
                && reads(params[2], sizes, strides, a.checked_mul(32 / bits)?)
                && (name == "move_small" || turned())
        }
        ("move_join_small", &[a, b]) if params.len() == 4 => {
            let (bits, len, row) = (p(0)?, p(1)?, p(2)?.checked_add(p(3)?)?);
            if !matches!(bits, 8 | 16) || row == 0 || u32::try_from(row).is_err() || !len.is_multiple_of(row) {
                return Some(false);
            }
            let has = |words: usize, n: usize| words >= (len / row * n).div_ceil(32 / bits);
            out == len.div_ceil(32 / bits) && has(a, p(2)?) && has(b, p(3)?)
        }
        ("move_join", &[a, b]) if params.len() == 4 => {
            let row = p(0)?.checked_add(p(1)?)?;
            let whole = row > 0 && u32::try_from(row).is_ok() && out.is_multiple_of(row);
            let ends = |k: usize| (out / row).checked_mul(p(k)?)?.checked_add(p(2 + k)?).filter(|&n| n <= u32::MAX as usize);
            whole && a >= ends(0)? && b >= ends(1)?
        }
        ("move_select", &[a, b]) if params.len() == 4 => {
            let (n, m) = (p(0)?, p(1)?);
            let (from, to) = (n.checked_mul(p(2)?)?, m.checked_mul(p(2)?)?);
            from > 0 && to > 0 && out.is_multiple_of(to) && b >= m && a >= (out / to).checked_mul(from)?
        }
        ("move_merge" | "move_add", &[a, b, c]) if params.len() == 3 => {
            let (n, m) = (p(0)?, p(1)?);
            let (block, from) = (n.checked_mul(p(2)?)?, m.checked_mul(p(2)?)?);
            let table = if name == "move_add" { n.checked_add(1)?.checked_add(m)? } else { n };
            block > 0
                && m > 0
                && out.is_multiple_of(block)
                && a >= out
                && b >= (out / block).checked_mul(from)?
                && c >= table
        }
        ("move_put", &[a, b, c]) if params.len() == 4 => {
            let mut as_scatter = [params[0], params[1], params[2], 0, params[3]];
            as_scatter[3] = 0;
            return fits("move_scatter", &[a, b, c], &as_scatter, out);
        }
        ("move_hot", &[a]) if params.len() == 1 => p(0)? > 0 && a >= out.div_ceil(p(0)?),
        ("move_unfold" | "move_fold", &[a]) if params.len() == 12 => {
            let small = params.iter().all(|&v| v < 1 << 28);
            let image = product(&params[..2])?;
            let columns = product(&params[2..6])?;
            let (from, to) = if name == "move_fold" { (columns, image) } else { (image, columns) };
            small && positive(0..10)? && out.is_multiple_of(to) && a >= (out / to).checked_mul(from)?
        }
        _ => return None,
    })
}

#[cfg(all(test, feature = "native"))]
mod tests {
    use super::*;

    #[test]
    fn no_idle_items_are_started() {
        let k = named("move_select").unwrap();
        // The copy that a server launches, too.
        assert_eq!([k, &k.clone()].map(|k| items(k, &[9, 5, 6, 0], 60)), [Some(30); 2]);
        assert_eq!(items(k, &[9, 5, 3, 0], 60), None);
        assert_eq!(items(triangle(), &[4, 4, 4, 0], 16), None);
        let other = Kernel { c: Some("another kernel with that name".into()), ..k.clone() };
        assert_eq!(items(&other, &[9, 5, 6, 0], 60), None);
    }
}
