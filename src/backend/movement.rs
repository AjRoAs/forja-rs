//! Direct contiguous operations; other layouts and backends use the tensor composition.
use super::{Kernel, Wgsl};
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
        _ => None,
    }
}

/// Mask compaction on GPUs, which a host reads directly instead: nonzero bytes per block of 8
/// words, their sums per group of 64 blocks, and the writing of `(e / step) % size` for every
/// nonzero byte `e`, in order, once the host has the offsets of the groups.
pub(crate) fn compaction() -> &'static [Kernel; 3] {
    static K: OnceLock<[Kernel; 3]> = OnceLock::new();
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
        let gpu = |name: &str, inputs: &[&str], body: &str, functions: &str| {
            let mut k = with_output(name, cpu::take, "u32", inputs, body, functions);
            k.cpu = None;
            k
        };
        [
            gpu("move_count", &["u32"], count, functions),
            gpu("move_group", &["u32"], group, ""),
            gpu("move_compact", &["u32"; 3], compact, functions),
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
        _ => return None,
    })
}
