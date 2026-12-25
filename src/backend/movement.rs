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
        o[i] = select(0u, a[i], select(delta >= k, delta <= k, param(3u) != 0u));",
        )
    })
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
        "move_compact" => Some(&compaction()[2]),
        "move_pick" => Some(&compaction()[3]),
        "move_spread" => Some(&compaction()[4]),
        "move_tile" => Some(tile()),
        _ => listed(name),
    }
}

/// Mask compaction on GPUs, which a host reads directly instead: nonzero bytes per block of 8
/// words, their sums per group of 64 blocks, and the writing of `(e / step) % size` for every
/// nonzero byte `e`, in order, once the host has the offsets of the groups. Then the same that
/// writes the elements of another buffer, and the one that puts them back.
pub(crate) fn compaction() -> &'static [Kernel; 5] {
    static K: OnceLock<[Kernel; 5]> = OnceLock::new();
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
        for (var k = 0u; k < 8u; k++) { n += bytes(word(8u * i + k, param(0u))); }
        o[i] = n;";
        let group = "
        var n = 0u;
        for (var k = 64u * i; k < 64u * i + 64u && k < param(0u); k++) { n += a[k]; }
        o[i] = n;";
        let compact = "
        if (i >= param(1u)) { return; }
        var at = b[i / 64u];
        for (var k = i / 64u * 64u; k < i; k++) { at += c[k]; }
        for (var k = 0u; k < 8u; k++) {
            let w = word(8u * i + k, param(0u));
            for (var j = 0u; j < 4u; j++) {
                if (((w >> (8u * j)) & 0xffu) != 0u && at < p[1]) {
                    o[at] = ((32u * i + 4u * k + j) / param(2u)) % param(3u);
                    at++;
                }
            }
        }";

        let walk = |write: &str| format!("
        if (i >= param(1u)) {{ return; }}
        var at = b[i / 64u];
        for (var k = i / 64u * 64u; k < i; k++) {{ at += c[k]; }}
        for (var k = 0u; k < 8u; k++) {{
            let w = word(8u * i + k, param(0u));
            for (var j = 0u; j < 4u; j++) {{
                let e = 32u * i + 4u * k + j;
                let yes = ((w >> (8u * j)) & 0xffu) != 0u;
                {write}
            }}
        }}");
        let pick = walk("if (yes && at < p[1]) { o[at] = d[e]; at++; }");
        let spread = walk("if (e >= param(0u)) { return; }
                if (yes && at < param(2u)) { o[e] = e_[at]; at++; } else { o[e] = d[e]; }");
        // The fifth input is called `e`, as the element.
        let spread = spread.replace("e_[at]", "e[at]").replace("let e = 32u", "let to = 32u")
            .replace("(e >= param", "(to >= param").replace("o[e]", "o[to]").replace("d[e]", "d[to]");
        let gpu = |name: &str, inputs: &[&str], body: &str, functions: &str| {
            let mut k = with_output(name, cpu::take, "u32", inputs, body, functions);
            k.cpu = None;
            k
        };
        [
            gpu("move_count", &["u32"], count, functions),
            gpu("move_group", &["u32"], group, ""),
            gpu("move_compact", &["u32"; 3], compact, functions),
            gpu("move_pick", &["u32"; 4], &pick, functions),
            gpu("move_spread", &["u32"; 5], &spread, functions),
        ]
    })
}

const WRAP: &str = "
fn wrap(j: i32, n: u32) -> u32 {
    let k = select(j, j + i32(n), j < 0);
    return u32(clamp(k, 0, i32(n) - 1));
}";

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
        let body = "
        let n = param(0u); let m = param(1u); let inner = param(2u); let op = param(3u);
        if (i >= param(4u)) { return; }
        let base = i / inner * n * inner + i % inner;
        let row0 = i / inner * m * inner + i % inner;
        for (var j = 0u; j < n; j++) { o[base + j * inner] = a[base + j * inner]; }
        for (var k = 0u; k < m; k++) {
            let at = base + wrap(b[row0 + k * inner], n) * inner;
            o[at] = combine(op, o[at], c[row0 + k * inner]);
        }
        ";
        with_output(
            "move_scatter",
            cpu::scatter,
            "f32",
            &["f32", "i32", "f32"],
            body,
            &functions,
        )
    })
}

/// Words that a group of [`tile`] shares, and what it needs with the rest, in bytes.
const TILE: usize = 8192;
const SHARED: u32 = 4 * (8192 + 2 * 256);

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
    // Fewer rows would leave fewer launched groups than tiles. NVIDIA's cards are faster with an item
    // for each column: 1.04 ms against 1.78 for 16 M values on an RTX 5060 Ti. On a Radeon 880M it is
    // 39 against 13.
    let fits = (16..=TILE as u32 / 2).contains(&n);
    if !fits || device.host(inputs[0]).is_some() || device.name().contains("NVIDIA") {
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
        ("move_compact", &[a, b, c]) if params.len() == 4 => {
            let blocks = p(1)?;
            a >= p(0)?.div_ceil(4)
                && b >= blocks.div_ceil(64)
                && c >= blocks
                && p(2)? > 0
                && p(3)? > 0
        }
        ("move_pick", &[a, b, c, d]) if params.len() == 2 => {
            let blocks = p(1)?;
            a >= p(0)?.div_ceil(4) && b >= blocks.div_ceil(64) && c >= blocks && d >= p(0)?
        }
        ("move_spread", &[a, b, c, d, e]) if params.len() == 3 => {
            let blocks = p(1)?;
            a >= p(0)?.div_ceil(4)
                && b >= blocks.div_ceil(64)
                && c >= blocks
                && d >= p(0)?
                && e >= p(2)?
                && out >= p(0)?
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

    /// Entries `b` of the middle axis of `[outer, n, inner]`. Params: `n`, how many, `inner`.
    select = "move_select", cpu::select, "u32", ["u32", "i32"], WRAP, "
        let n = param(0u); let m = param(1u); let inner = param(2u); let q = i / inner;
        o[i] = a[(q / m * n + wrap(b[q % m], n)) * inner + i % inner];";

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
    put = "move_put", cpu::put, "u32", ["u32", "i32", "u32"], WRAP, "
        let n = param(0u); let m = param(1u); let inner = param(2u);
        if (i >= param(3u)) { return; }
        let base = i / inner * n * inner + i % inner;
        let first = i / inner * m * inner + i % inner;
        for (var j = 0u; j < n; j++) { o[base + j * inner] = a[base + j * inner]; }
        for (var k = 0u; k < m; k++) {
            o[base + wrap(b[first + k * inner], n) * inner] = c[first + k * inner];
        }";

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
        ("move_select", &[a, b]) if params.len() == 3 => {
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
