//! Kernels of [`crate::BlockWeight`]: `A W^T` and the values of `W`, where
//! `W[j, l] = scale * (table[code] - zero)` and every block of a row has its own scale and zero.
//!
//! They are [`Kernel`]s like those of a product, so no backend knows about them. There is one per
//! code width: 2, 4, 6 or 8 bits.
//!
//! **Layout.** A row holds its codes in groups of 16, first code in the lowest bits, so a group is
//! `bits / 2` words. `lanes` rows are stored side by side, word by word: a GPU runs 32 neighbouring
//! work items together, one per row, and reads one run of 32 words for all of them. The CPU uses
//! one lane. Scales are laid out the same way, one per block.
//!
//! **Buffers** after the activations: codes, scales and the table of 256 values. [`Scales`] says
//! what the second holds. **Parameters:** `k`, `n`, groups of 16 per block, scales, lanes.
//!
//! **Parts.** Few rows of activations would leave most of a GPU idle, so its product can cut the
//! rows of `W` into parts: the result is then `parts x m x n`, to be added up. Two more parameters:
//! `m n` and the groups of 16 per part, whole blocks. The CPU makes one part.

use std::prelude::v1::*;
use super::cpu::Ptr;
use super::{CpuKernel, Kernel, Wgsl};
use crate::rayon::prelude::*;
use std::sync::{Arc, OnceLock};

/// Codes per group.
pub(crate) const RUN: usize = 16;
/// Rows side by side on a GPU: the work items NVIDIA runs together, and half of those of AMD.
pub(crate) const GPU_LANES: usize = 32;
/// Values in the table: one per code.
pub(crate) const TABLE: usize = 256;

/// How the scales are stored.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Scales {
    /// One byte per block, an index into 256 more entries of the table.
    Bytes = 0,
    F32 = 1,
    /// A scale and a zero per block.
    Pairs = 2,
}

/// Where everything of a stored matrix is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Layout {
    pub bits: usize,
    /// Elements per row.
    pub k: usize,
    pub n: usize,
    /// Elements per scale: a multiple of 16, or the whole row.
    pub block: usize,
    pub scales: Scales,
    pub lanes: usize,
}

impl Layout {
    /// Words of a group of 16 codes.
    pub fn group_words(&self) -> usize {
        self.bits / 2
    }
    pub fn row_words(&self) -> usize {
        self.k.div_ceil(RUN) * self.group_words()
    }
    pub fn row_scales(&self) -> usize {
        self.k.div_ceil(self.block)
    }
    fn stored_rows(&self) -> usize {
        self.n.next_multiple_of(self.lanes)
    }
    pub fn code_words(&self) -> usize {
        self.stored_rows() * self.row_words()
    }
    /// Scales, pairs counted once.
    pub fn scale_count(&self) -> usize {
        self.stored_rows() * self.row_scales()
    }
    pub fn scale_words(&self) -> usize {
        match self.scales {
            Scales::Bytes => self.scale_count().div_ceil(4),
            Scales::F32 => self.scale_count(),
            Scales::Pairs => 2 * self.scale_count(),
        }
    }
    /// Position of item `i` of row `j`, of `per_row` items each.
    pub fn at(&self, j: usize, i: usize, per_row: usize) -> usize {
        (j / self.lanes * per_row + i) * self.lanes + j % self.lanes
    }
    /// Bit where code `l` of a row starts, and the word of the row that has it.
    pub fn place(&self, l: usize) -> (usize, usize) {
        let bit = l % RUN * self.bits;
        (l / RUN * self.group_words() + bit / 32, bit % 32)
    }
    pub fn params(&self) -> Vec<u32> {
        let per = self.block.div_ceil(RUN);
        [self.k, self.n, per, self.scales as usize, self.lanes]
            .map(|v| u32::try_from(v).expect("matrix too large for 32-bit indices"))
            .to_vec()
    }
    /// How a GPU cuts the product with `m` rows: the parts, and its parameters.
    pub fn parts(&self, m: usize) -> (usize, Vec<u32>) {
        /// Values computed at once below which part of a large GPU is idle.
        const ITEMS: usize = 16384;
        const MOST: usize = 8;
        let (groups, per) = (self.k.div_ceil(RUN), self.block.div_ceil(RUN));
        let len = m * self.n;
        let parts = if self.lanes == 1 {
            1
        } else {
            (ITEMS / len).clamp(1, MOST)
        };
        let step = groups.div_ceil(parts).next_multiple_of(per);
        let mut params = self.params();
        params.extend([len, step].map(|v| u32::try_from(v).expect("product too large")));
        (groups.div_ceil(step), params)
    }
    fn from_params(bits: usize, p: &[u32]) -> Layout {
        let [k, n, per, scales, lanes] = std::array::from_fn(|i| p[i] as usize);
        Layout {
            bits,
            k,
            n,
            block: per * RUN,
            scales: [Scales::Bytes, Scales::F32, Scales::Pairs][scales],
            lanes,
        }
    }
}

pub(crate) const WIDTHS: [usize; 4] = [2, 4, 6, 8];
/// PTX of [`source`] for all widths, for `compute_50`.
const PTX: &str = include_str!("../../assets/cuda/blocks.ptx");

/// `A W^T`: `m x n` values from `A` of `m x k`.
pub(crate) fn product(bits: usize) -> &'static Kernel {
    static KERNELS: OnceLock<Vec<Kernel>> = OnceLock::new();
    let make = |bits| Kernel {
        name: format!("block_product_{bits}"),
        cpu: Some(
            Arc::new(move |inputs: &[&[u32]], p: &[u32], out: &mut [u32]| {
                let l = Layout::from_params(bits, p);
                let a = bytemuck::cast_slice(inputs[0]);
                cpu_product(
                    &l,
                    a,
                    Stored::new(&inputs[1..]),
                    bytemuck::cast_slice_mut(out),
                );
            }) as CpuKernel,
        ),
        wgsl: Some(Wgsl {
            output: "f32".into(),
            inputs: ["f32", "u32", "u32", "f32"].map(String::from).to_vec(),
            body: wgsl_product(bits),
            functions: wgsl_functions("b", "c", "d"),
        }),
        c: Some(c_functions() + &c_product(bits)),
        ptx: Some(PTX.into()),
    };
    &KERNELS.get_or_init(|| WIDTHS.map(make).into())[bits / 2 - 1]
}

/// The `n x k` values of `W`.
pub(crate) fn values(bits: usize) -> &'static Kernel {
    static KERNELS: OnceLock<Vec<Kernel>> = OnceLock::new();
    let make = |bits| Kernel {
        name: format!("block_values_{bits}"),
        cpu: Some(
            Arc::new(move |inputs: &[&[u32]], p: &[u32], out: &mut [u32]| {
                let l = Layout::from_params(bits, p);
                cpu_values(&l, Stored::new(inputs), bytemuck::cast_slice_mut(out));
            }) as CpuKernel,
        ),
        wgsl: Some(Wgsl {
            output: "f32".into(),
            inputs: ["u32", "u32", "f32"].map(String::from).to_vec(),
            body: wgsl_values(bits),
            functions: wgsl_functions("a", "b", "c"),
        }),
        c: Some(c_functions() + &c_values(bits)),
        ptx: Some(PTX.into()),
    };
    &KERNELS.get_or_init(|| WIDTHS.map(make).into())[bits / 2 - 1]
}

/// Whether a launch of the kernel called `name` stays inside buffers of so many words. `None` if a
/// size does not even fit in a number.
#[cfg(feature = "std")]
pub(crate) fn fits(name: &str, inputs: &[usize], p: &[u32], out: usize, host: bool) -> Option<bool> {
    let bits = name.rsplit('_').next()?.parse().ok()?;
    let product = name.starts_with("block_product_");
    let [k, n, per, scales, lanes] = *p.first_chunk::<5>()?;
    // The kernels compute in 32 bits: far from where a product of these would wrap around.
    let size = |v: u32| (1..1 << 28).contains(&v);
    let small = u64::from(k) * u64::from(n.checked_add(lanes)?) < 1 << 31;
    if ![k, n, per].into_iter().all(size) || !small || scales > 2 || !(1..=256).contains(&lanes) {
        return Some(false);
    }
    // The CPU form reads one row after another.
    if host && lanes != 1 {
        return Some(false);
    }
    let l = Layout::from_params(bits, p);
    let table = if l.scales == Scales::Bytes { 2 * TABLE } else { TABLE };
    let stored = [l.code_words(), l.scale_words(), table];
    let holds = |from: &[usize]| from.len() == 3 && from.iter().zip(stored).all(|(a, b)| *a >= b);
    if !product {
        return Some(p.len() == 5 && holds(inputs) && out == l.n * l.k);
    }
    let &[len, step] = p.get(5..)? else {
        return Some(false);
    };
    let (len, step) = (len as usize, step as usize);
    if len == 0 || !len.is_multiple_of(l.n) || step == 0 || !step.is_multiple_of(per as usize) {
        return Some(false);
    }
    let parts = l.k.div_ceil(RUN).div_ceil(step);
    let rows = (len / l.n).checked_mul(l.k)?;
    Some(
        inputs.len() == 4
            && inputs[0] >= rows
            && holds(&inputs[1..])
            && out == len.checked_mul(parts)?
            && (!host || parts == 1),
    )
}

// ---- GPU sources ----

/// Code `e` of a group whose words are in `v0`, `v1`...: valid in C and in WGSL.
fn code(bits: usize, e: usize) -> String {
    let (word, shift) = (e * bits / 32, e * bits % 32);
    let mask = (1 << bits) - 1;
    if shift + bits > 32 {
        let next = 32 - shift;
        format!(
            "(((v{word} >> {shift}u) | (v{} << {next}u)) & {mask}u)",
            word + 1
        )
    } else {
        format!("((v{word} >> {shift}u) & {mask}u)")
    }
}

/// The body of all widths, with the prelude of `kernels.c` before it; what `assets/cuda/blocks.ptx`
/// is compiled from.
#[cfg(all(test, feature = "native"))]
pub(crate) fn source() -> String {
    let all = WIDTHS.map(|bits| c_product(bits) + &c_values(bits));
    c_functions() + &all.concat()
}
#[cfg(all(test, feature = "native"))]
pub(crate) fn embedded_ptx() -> &'static str {
    PTX
}

fn c_functions() -> String {
    "// The scale (z = 0) or zero (z = 1) at position `at`.\n\
     FN float block_scale(GLOBAL const idx* s, GLOBAL const float* t, idx kind, idx at, idx z) {\n\
         if (kind == 2) return AS_FLOAT(s[2 * at + z]);\n\
         if (z) return 0.0f;\n\
         return kind == 1 ? AS_FLOAT(s[at]) : t[256 + ((s[at / 4] >> (at % 4 * 8)) & 255)];\n\
     }\n\
     // Code e of the group at q, whose words are `lanes` apart.\n\
     FN idx block_code(GLOBAL const idx* q, idx lanes, idx bits, idx e) {\n\
         idx bit = e * bits, shift = bit % 32;\n\
         idx v = q[bit / 32 * lanes] >> shift;\n\
         if (shift + bits > 32) v |= q[(bit / 32 + 1) * lanes] << (32 - shift);\n\
         return v & ((1u << bits) - 1);\n\
     }\n"
    .into()
}

fn c_product(bits: usize) -> String {
    let words = bits / 2;
    let load: String = (0..words)
        .map(|j| format!("idx v{j} = q[{j} * lanes];\n"))
        .collect();
    let add: String = (0..RUN)
        .map(|e| format!("y = FMA(t[{}] - zero, x[{e}], y);\n", code(bits, e)))
        .collect();
    format!(
        "KERNEL block_product_{bits}(GLOBAL float* o, GLOBAL const float* a, GLOBAL const idx* w,\n\
             GLOBAL const idx* s, GLOBAL const float* t, Params p) {{\n\
         ITEM;\n\
         idx k = PARAM(0), n = PARAM(1), per = PARAM(2), kind = PARAM(3), lanes = PARAM(4);\n\
         idx start = i / PARAM(5) * PARAM(6), end = start + PARAM(6);\n\
         idx j = i % PARAM(5) % n, first = j / lanes, lane = j % lanes, groups = (k + 15) / 16;\n\
         GLOBAL const float* x = a + i % PARAM(5) / n * k + 16 * start;\n\
         GLOBAL const idx* q = w + (first * groups + start) * {words} * lanes + lane;\n\
         idx at = (first * ((groups + per - 1) / per) + start / per) * lanes + lane, left = per;\n\
         float d = block_scale(s, t, kind, at, 0), zero = block_scale(s, t, kind, at, 1), acc = 0.0f;\n\
         for (idx g = start; g < end && g < k / 16; g++) {{\n\
             if (left == 0) {{\n\
                 at += lanes;\n\
                 left = per;\n\
                 d = block_scale(s, t, kind, at, 0);\n\
                 zero = block_scale(s, t, kind, at, 1);\n\
             }}\n\
             left--;\n\
             {load}float y = 0.0f;\n\
             {add}acc = FMA(y, d, acc);\n\
             x += 16;\n\
             q += {words} * lanes;\n\
         }}\n\
         if (k % 16 && end >= groups) {{\n\
             if (left == 0) {{\n\
                 at += lanes;\n\
                 d = block_scale(s, t, kind, at, 0);\n\
                 zero = block_scale(s, t, kind, at, 1);\n\
             }}\n\
             float y = 0.0f;\n\
             for (idx e = 0; e < k % 16; e++) y = FMA(t[block_code(q, lanes, {bits}, e)] - zero, x[e], y);\n\
             acc = FMA(y, d, acc);\n\
         }}\n\
         o[i] = acc;\n\
         }}\n"
    )
}

fn c_values(bits: usize) -> String {
    let words = bits / 2;
    format!(
        "KERNEL block_values_{bits}(GLOBAL float* o, GLOBAL const idx* w, GLOBAL const idx* s,\n\
             GLOBAL const float* t, Params p) {{\n\
         ITEM;\n\
         idx k = PARAM(0), per = PARAM(2), kind = PARAM(3), lanes = PARAM(4);\n\
         idx j = i / k, l = i % k, first = j / lanes, lane = j % lanes, groups = (k + 15) / 16;\n\
         GLOBAL const idx* q = w + (first * groups + l / 16) * {words} * lanes + lane;\n\
         idx at = (first * ((groups + per - 1) / per) + l / 16 / per) * lanes + lane;\n\
         float v = t[block_code(q, lanes, {bits}, l % 16)] - block_scale(s, t, kind, at, 1);\n\
         o[i] = block_scale(s, t, kind, at, 0) * v;\n\
         }}\n"
    )
}

/// `w`, `s` and `t` are the names of the codes, the scales and the table.
fn wgsl_functions(w: &str, s: &str, t: &str) -> String {
    format!(
        "fn block_scale(kind: u32, at: u32) -> vec2<f32> {{\n\
             if (kind == 2u) {{ return vec2<f32>(bitcast<f32>({s}[2u * at]), bitcast<f32>({s}[2u * at + 1u])); }}\n\
             if (kind == 1u) {{ return vec2<f32>(bitcast<f32>({s}[at]), 0.0); }}\n\
             return vec2<f32>({t}[256u + (({s}[at / 4u] >> (at % 4u * 8u)) & 255u)], 0.0);\n\
         }}\n\
         fn block_code(q: u32, lanes: u32, bits: u32, e: u32) -> u32 {{\n\
             let bit = e * bits; let shift = bit % 32u;\n\
             var v = {w}[q + bit / 32u * lanes] >> shift;\n\
             if (shift + bits > 32u) {{ v |= {w}[q + (bit / 32u + 1u) * lanes] << (32u - shift); }}\n\
             return v & ((1u << bits) - 1u);\n\
         }}\n"
    )
}

fn wgsl_product(bits: usize) -> String {
    let words = bits / 2;
    let load: String = (0..words)
        .map(|j| format!("let v{j} = b[q + {j}u * lanes];\n"))
        .collect();
    let add: String = (0..RUN)
        .map(|e| format!("y = fma(d[{}] - scale.y, a[x + {e}u], y);\n", code(bits, e)))
        .collect();
    format!(
        "let k = param(0u); let n = param(1u); let per = param(2u); let kind = param(3u); let lanes = param(4u);\n\
         let start = i / param(5u) * param(6u); let end = start + param(6u);\n\
         let j = i % param(5u) % n; let first = j / lanes; let lane = j % lanes; let groups = (k + 15u) / 16u;\n\
         var x = i % param(5u) / n * k + 16u * start;\n\
         var q = (first * groups + start) * {words}u * lanes + lane;\n\
         var at = (first * ((groups + per - 1u) / per) + start / per) * lanes + lane;\n\
         var left = per;\n\
         var scale = block_scale(kind, at);\n\
         var acc = 0.0;\n\
         for (var g = start; g < min(end, k / 16u); g++) {{\n\
             if (left == 0u) {{ at += lanes; left = per; scale = block_scale(kind, at); }}\n\
             left--;\n\
             {load}var y = 0.0;\n\
             {add}acc = fma(y, scale.x, acc);\n\
             x += 16u;\n\
             q += {words}u * lanes;\n\
         }}\n\
         if (k % 16u != 0u && end >= groups) {{\n\
             if (left == 0u) {{ at += lanes; scale = block_scale(kind, at); }}\n\
             var y = 0.0;\n\
             for (var e = 0u; e < k % 16u; e++) {{ y = fma(d[block_code(q, lanes, {bits}u, e)] - scale.y, a[x + e], y); }}\n\
             acc = fma(y, scale.x, acc);\n\
         }}\n\
         o[i] = acc;"
    )
}

fn wgsl_values(bits: usize) -> String {
    let words = bits / 2;
    format!(
        "let k = param(0u); let per = param(2u); let kind = param(3u); let lanes = param(4u);\n\
         let j = i / k; let l = i % k; let first = j / lanes; let lane = j % lanes; let groups = (k + 15u) / 16u;\n\
         let q = (first * groups + l / 16u) * {words}u * lanes + lane;\n\
         let at = (first * ((groups + per - 1u) / per) + l / 16u / per) * lanes + lane;\n\
         let scale = block_scale(kind, at);\n\
         o[i] = scale.x * (c[block_code(q, lanes, {bits}u, l % 16u)] - scale.y);"
    )
}

// ---- CPU ----

/// The buffers of a matrix.
#[derive(Clone, Copy)]
struct Stored<'a> {
    codes: &'a [u32],
    scales: &'a [u32],
    table: &'a [f32],
}

impl<'a> Stored<'a> {
    fn new(b: &[&'a [u32]]) -> Stored<'a> {
        Stored {
            codes: b[0],
            scales: b[1],
            table: bytemuck::cast_slice(b[2]),
        }
    }
    /// Scale and zero at position `at`.
    #[inline(always)]
    fn scale(&self, kind: Scales, at: usize) -> (f32, f32) {
        match kind {
            Scales::Bytes => {
                let byte = (self.scales[at / 4] >> (at % 4 * 8)) & 255;
                (self.table[TABLE + byte as usize], 0.0)
            }
            Scales::F32 => (f32::from_bits(self.scales[at]), 0.0),
            Scales::Pairs => (
                f32::from_bits(self.scales[2 * at]),
                f32::from_bits(self.scales[2 * at + 1]),
            ),
        }
    }
}

/// The value of every code.
struct Values {
    wide: [f32; TABLE],
    /// Their upper halves, when the lower ones are 0: true for every format here, whose codes have
    /// at most 8 significant bits, and what lets AVX-512 look up 8-bit codes without `gather`.
    #[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
    high: Option<[u16; TABLE]>,
}

impl Values {
    fn new(table: &[f32]) -> Values {
        let wide: [f32; TABLE] = table[..TABLE].try_into().unwrap();
        let exact = wide.iter().all(|v| v.to_bits() & 0xffff == 0);
        Values {
            wide,
            high: exact.then(|| wide.map(|v| (v.to_bits() >> 16) as u16)),
        }
    }
}

/// The 16 codes of a group.
#[inline(always)]
fn unpack<const BITS: usize>(q: &[u32]) -> [u32; RUN] {
    let mask = (1 << BITS) - 1;
    std::array::from_fn(|e| {
        let (word, shift) = (e * BITS / 32, e * BITS % 32);
        let low = q[word] >> shift;
        let high = if shift + BITS > 32 {
            q[word + 1] << (32 - shift)
        } else {
            0
        };
        (low | high) & mask
    })
}

/// Opens a group of 16 codes: the only step where instruction sets differ.
trait Open {
    /// Writes `scale * (value - zero)` for the codes in the `BITS / 2` words of `q`.
    ///
    /// # Safety
    /// The instructions of the implementation must exist.
    unsafe fn open<const BITS: usize>(
        q: &[u32],
        v: &Values,
        scale: f32,
        zero: f32,
        out: &mut [f32; RUN],
    );
}

struct Plain;
impl Open for Plain {
    #[inline(always)]
    unsafe fn open<const BITS: usize>(
        q: &[u32],
        v: &Values,
        scale: f32,
        zero: f32,
        out: &mut [f32; RUN],
    ) {
        *out = unpack::<BITS>(q).map(|c| scale * (v.wide[c as usize % TABLE] - zero));
    }
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::*;
    use std::arch::x86_64::*;

    /// 16 codes of 4 bits, one per byte.
    #[inline(always)]
    unsafe fn nibbles(q: &[u32]) -> __m128i {
        unsafe {
            let v = _mm_cvtsi64_si128((q[0] as u64 | (q[1] as u64) << 32) as i64);
            let low4 = _mm_set1_epi8(15);
            let high = _mm_and_si128(_mm_srli_epi16(v, 4), low4);
            _mm_unpacklo_epi8(_mm_and_si128(v, low4), high)
        }
    }

    /// The three bytes of codes `4 i .. 4 i + 4` of 6 bits, repeated in the four words of lane `i`.
    const TRIPLES: [u8; 64] = {
        let mut at = [0x80u8; 64];
        let mut i = 0;
        while i < 64 {
            if i % 4 < 3 {
                at[i] = (i / 16 * 3 + i % 4) as u8;
            }
            i += 1;
        }
        at
    };

    pub struct Avx512;
    impl Open for Avx512 {
        #[inline(always)]
        unsafe fn open<const BITS: usize>(
            q: &[u32],
            v: &Values,
            scale: f32,
            zero: f32,
            out: &mut [f32; RUN],
        ) {
            // SAFETY: the caller has the instructions, `q[..4]` checks the 16 bytes read, and codes
            // of 8 bits index 256 values.
            unsafe {
                let table = v.wide.as_ptr();
                let values = match BITS {
                    2 => {
                        let shifts = _mm512_set_epi32(
                            30, 28, 26, 24, 22, 20, 18, 16, 14, 12, 10, 8, 6, 4, 2, 0,
                        );
                        let codes = _mm512_srlv_epi32(_mm512_set1_epi32(q[0] as i32), shifts);
                        let codes = _mm512_and_si512(codes, _mm512_set1_epi32(3));
                        _mm512_permutexvar_ps(codes, _mm512_loadu_ps(table))
                    }
                    4 => {
                        let codes = _mm512_cvtepu8_epi32(nibbles(q));
                        _mm512_permutexvar_ps(codes, _mm512_loadu_ps(table))
                    }
                    6 => {
                        let bytes = _mm_set_epi32(0, q[2] as i32, q[1] as i32, q[0] as i32);
                        let at = _mm512_loadu_si512(TRIPLES.as_ptr().cast());
                        let words = _mm512_shuffle_epi8(_mm512_broadcast_i32x4(bytes), at);
                        let shifts = _mm512_broadcast_i32x4(_mm_set_epi32(18, 12, 6, 0));
                        // The permutations ignore the bits above the code.
                        let codes = _mm512_srlv_epi32(words, shifts);
                        let half = |at: usize| {
                            let (a, b) = (table.add(at), table.add(at + 16));
                            _mm512_permutex2var_ps(_mm512_loadu_ps(a), codes, _mm512_loadu_ps(b))
                        };
                        let high = _mm512_test_epi32_mask(codes, _mm512_set1_epi32(32));
                        _mm512_mask_blend_ps(high, half(0), half(32))
                    }
                    _ => {
                        let codes = _mm_loadu_si128(q[..4].as_ptr().cast());
                        let Some(table) = &v.high else {
                            return Plain::open::<BITS>(q, v, scale, zero, out);
                        };
                        // Four tables of 64, of which bits 6 and 7 of the code pick one.
                        let codes = _mm512_castsi256_si512(_mm256_cvtepu8_epi16(codes));
                        let quarter = |at: usize| {
                            let part =
                                |at: usize| _mm512_loadu_si512(table[at..at + 32].as_ptr().cast());
                            _mm512_permutex2var_epi16(part(64 * at), codes, part(64 * at + 32))
                        };
                        let bit = |b: i16| _mm512_test_epi16_mask(codes, _mm512_set1_epi16(b));
                        let (six, seven) = (bit(64), bit(128));
                        let low = _mm512_mask_blend_epi16(six, quarter(0), quarter(1));
                        let high = _mm512_mask_blend_epi16(six, quarter(2), quarter(3));
                        let half =
                            _mm512_castsi512_si256(_mm512_mask_blend_epi16(seven, low, high));
                        _mm512_castsi512_ps(_mm512_slli_epi32::<16>(_mm512_cvtepu16_epi32(half)))
                    }
                };
                let values = _mm512_sub_ps(values, _mm512_set1_ps(zero));
                _mm512_storeu_ps(
                    out.as_mut_ptr(),
                    _mm512_mul_ps(values, _mm512_set1_ps(scale)),
                );
            }
        }
    }

    pub struct Avx2;
    impl Open for Avx2 {
        #[inline(always)]
        unsafe fn open<const BITS: usize>(
            q: &[u32],
            v: &Values,
            scale: f32,
            zero: f32,
            out: &mut [f32; RUN],
        ) {
            if BITS != 4 {
                // SAFETY: needs no instructions of its own.
                return unsafe { Plain::open::<BITS>(q, v, scale, zero, out) };
            }
            // SAFETY: the caller has the instructions; `out` has 16 values.
            unsafe {
                let codes = nibbles(q);
                let table = v.wide.as_ptr();
                let (low, high) = (_mm256_loadu_ps(table), _mm256_loadu_ps(table.add(8)));
                let (zero, scale) = (_mm256_set1_ps(zero), _mm256_set1_ps(scale));
                for (i, codes) in [codes, _mm_unpackhi_epi64(codes, codes)]
                    .into_iter()
                    .enumerate()
                {
                    let codes = _mm256_cvtepu8_epi32(codes);
                    // Bit 3 of the code picks the table: blendv looks at the sign.
                    let pick = _mm256_castsi256_ps(_mm256_slli_epi32::<28>(codes));
                    let values = _mm256_blendv_ps(
                        _mm256_permutevar8x32_ps(low, codes),
                        _mm256_permutevar8x32_ps(high, codes),
                        pick,
                    );
                    let values = _mm256_mul_ps(_mm256_sub_ps(values, zero), scale);
                    _mm256_storeu_ps(out.as_mut_ptr().add(8 * i), values);
                }
            }
        }
    }

    pub fn has_avx512() -> bool {
        is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("avx512bw") && has_avx2()
    }
    pub fn has_avx2() -> bool {
        is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")
    }

    #[target_feature(enable = "avx512f,avx512bw,avx2,fma")]
    pub fn row_avx512(l: &Layout, w: Stored, v: &Values, j: usize, out: &mut [f32]) {
        // SAFETY: inside a function with these instructions.
        unsafe { row::<Avx512>(l, w, v, j, out) }
    }
    #[target_feature(enable = "avx2,fma")]
    pub fn row_avx2(l: &Layout, w: Stored, v: &Values, j: usize, out: &mut [f32]) {
        // SAFETY: as above.
        unsafe { row::<Avx2>(l, w, v, j, out) }
    }
    #[target_feature(enable = "avx512f,avx512bw,avx2,fma")]
    pub fn dot_avx512(a: &[f32], w: &[f32]) -> f32 {
        dot(a, w, f32::mul_add)
    }
    #[target_feature(enable = "avx2,fma")]
    pub fn dot_avx2(a: &[f32], w: &[f32]) -> f32 {
        dot(a, w, f32::mul_add)
    }
}

/// The values of row `j` into `out`, of length `k`.
///
/// # Safety
/// The instructions of `O` must exist.
#[inline(always)]
unsafe fn row<O: Open>(l: &Layout, w: Stored, v: &Values, j: usize, out: &mut [f32]) {
    // SAFETY: as the caller promises.
    unsafe {
        match l.bits {
            2 => row_of::<O, 2>(l, w, v, j, out),
            4 => row_of::<O, 4>(l, w, v, j, out),
            6 => row_of::<O, 6>(l, w, v, j, out),
            _ => row_of::<O, 8>(l, w, v, j, out),
        }
    }
}

#[inline(always)]
unsafe fn row_of<O: Open, const BITS: usize>(
    l: &Layout,
    w: Stored,
    v: &Values,
    j: usize,
    out: &mut [f32],
) {
    assert!(
        l.lanes == 1 && out.len() == l.k,
        "rows side by side are for GPUs"
    );
    let words = BITS / 2;
    let codes = &w.codes[j * l.row_words()..][..l.row_words()];
    let per_block = l.block.div_ceil(RUN) * words;
    let blocks = codes.chunks(per_block).zip(out.chunks_mut(l.block));
    for (b, (codes, out)) in blocks.enumerate() {
        let (scale, zero) = w.scale(l.scales, j * l.row_scales() + b);
        let (out, rest) = out.as_chunks_mut::<RUN>();
        for (q, out) in codes.chunks_exact(words).zip(&mut *out) {
            // SAFETY: as the caller promises.
            unsafe { O::open::<BITS>(q, v, scale, zero, out) };
        }
        if !rest.is_empty() {
            let mut last = [0.0; RUN];
            // SAFETY: as above.
            unsafe { O::open::<BITS>(&codes[out.len() * words..], v, scale, zero, &mut last) };
            rest.copy_from_slice(&last[..rest.len()]);
        }
    }
}

#[inline(always)]
fn dot(a: &[f32], w: &[f32], fma: impl Fn(f32, f32, f32) -> f32) -> f32 {
    /// Enough additions under way to hide their latency.
    const WIDE: usize = 64;
    let mut sums = [0.0f32; WIDE];
    let (a, a_rest) = a.as_chunks::<WIDE>();
    let (w, w_rest) = w.as_chunks::<WIDE>();
    for (a, w) in a.iter().zip(w) {
        for i in 0..WIDE {
            sums[i] = fma(a[i], w[i], sums[i]);
        }
    }
    let rest: f32 = a_rest.iter().zip(w_rest).map(|(a, w)| a * w).sum();
    let mut half = [0.0f32; WIDE / 4];
    for (i, s) in sums.iter().enumerate() {
        half[i % (WIDE / 4)] += s;
    }
    half.iter().sum::<f32>() + rest
}

type RowFn = unsafe fn(&Layout, Stored, &Values, usize, &mut [f32]);
type DotFn = unsafe fn(&[f32], &[f32]) -> f32;

/// The fastest pair this CPU has.
fn functions() -> (RowFn, DotFn) {
    #[cfg(target_arch = "x86_64")]
    if x86::has_avx512() {
        return (x86::row_avx512, x86::dot_avx512);
    } else if x86::has_avx2() {
        return (x86::row_avx2, x86::dot_avx2);
    }
    (row::<Plain>, |a, w| dot(a, w, |a, b, c| a * b + c))
}

/// Matrices with fewer elements to read are done on the calling thread.
const SERIAL: usize = 1 << 16;

fn cpu_values(l: &Layout, w: Stored, out: &mut [f32]) {
    let (row, _) = functions();
    if l.k == 0 {
        return;
    }
    let v = Values::new(w.table);
    out.par_chunks_mut(l.k)
        .with_min_len(SERIAL.div_ceil(l.k))
        .enumerate()
        // SAFETY: `functions` detected the instructions.
        .for_each(|(j, out)| unsafe { row(l, w, &v, j, out) });
}

fn cpu_product(l: &Layout, a: &[f32], w: Stored, out: &mut [f32]) {
    let (k, n) = (l.k, l.n);
    if out.is_empty() || k == 0 {
        return out.fill(0.0);
    }
    let m = out.len() / n;
    assert_eq!(a.len(), m * k, "{m} activation rows of {k}");
    /// Activation rows from which packing for `gemm` pays.
    const GEMM: usize = 8;
    let (row, dot) = functions();
    let v = Values::new(w.table);
    // Rows of weights per task: open, they fit in the second-level cache.
    let step = (64 * 1024 / k).clamp(1, 64);
    let ptr = Ptr(out.as_mut_ptr());
    let task = |wide: &mut Vec<f32>, task: usize| {
        let first = task * step;
        let count = step.min(n - first);
        if m < GEMM {
            // One row at a time, which stays in the first-level cache.
            let wide = &mut wide[..k];
            for j in first..first + count {
                // SAFETY: `functions` detected the instructions.
                unsafe { row(l, w, &v, j, wide) };
                for (i, a) in a.chunks_exact(k).enumerate() {
                    // SAFETY: as above, and only this task writes these columns.
                    unsafe { *ptr.get().add(i * n + j) = dot(a, wide) };
                }
            }
            return;
        }
        let wide = &mut wide[..count * k];
        for (j, wide) in wide.chunks_exact_mut(k).enumerate() {
            // SAFETY: `functions` detected the instructions.
            unsafe { row(l, w, &v, first + j, wide) };
        }
        // SAFETY: the assert above bounds `a`; `wide` holds `count` rows of `k`, and only this
        // task writes their columns of `out`.
        unsafe {
            crate::gemm::gemm(
                m,
                count,
                k,
                ptr.get().add(first),
                1,
                n as isize,
                false,
                a.as_ptr(),
                1,
                k as isize,
                wide.as_ptr(),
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
    let tasks = n.div_ceil(step);
    let memory = || vec![0.0f32; step * k];
    if n * k < SERIAL {
        let mut wide = memory();
        (0..tasks).for_each(|i| task(&mut wide, i));
    } else {
        (0..tasks).into_par_iter().for_each_init(memory, task);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// This machine only takes one of the paths by itself.
    #[test]
    fn every_instruction_set_gives_the_same_rows() {
        let mut rng = crate::Rng::new(3);
        for bits in WIDTHS {
            for (k, block, half) in [
                (64, 16, true),
                (80, 32, true),
                (50, 16, false),
                (37, 37, true),
            ] {
                let l = Layout {
                    bits,
                    k,
                    n: 5,
                    block,
                    scales: Scales::Pairs,
                    lanes: 1,
                };
                let mut word =
                    || (rng.uniform() * 65536.0) as u32 | ((rng.uniform() * 65536.0) as u32) << 16;
                let codes: Vec<u32> = (0..l.code_words()).map(|_| word()).collect();
                let mut value = || rng.normal();
                // With and without the lower half of the values.
                let mask = if half { 0xffff_0000 } else { !0 };
                let table: Vec<f32> = (0..2 * TABLE)
                    .map(|_| f32::from_bits(value().to_bits() & mask))
                    .collect();
                let scales: Vec<u32> = (0..l.scale_words()).map(|_| value().to_bits()).collect();
                let w = Stored {
                    codes: &codes,
                    scales: &scales,
                    table: &table,
                };
                let v = Values::new(&table);
                assert_eq!(v.high.is_some(), half);
                let all = |f: RowFn| {
                    let mut out = vec![f32::NAN; 5 * k];
                    // SAFETY: only called with instructions that were detected.
                    out.chunks_mut(k)
                        .enumerate()
                        .for_each(|(j, o)| unsafe { f(&l, w, &v, j, o) });
                    out
                };
                let want = all(row::<Plain>);
                assert!(want.iter().all(|v| v.is_finite()));
                #[cfg(target_arch = "x86_64")]
                {
                    if x86::has_avx2() {
                        assert_eq!(all(x86::row_avx2), want, "AVX2, {l:?}");
                    }
                    if x86::has_avx512() {
                        assert_eq!(all(x86::row_avx512), want, "AVX-512, {l:?}");
                    }
                }
            }
        }
    }

    /// The table shortcut of AVX-512 holds for every 8-bit format.
    #[test]
    fn values_of_8_bits_fit_in_half_the_word() {
        use crate::{BlockFormat, BlockWeight, Device, Tensor};
        let cpu = Device::cpu();
        for format in [
            BlockFormat::MXFP8_E4M3,
            BlockFormat::MXFP8_E5M2,
            BlockFormat::MXINT8,
        ] {
            let codes: Vec<u8> = (0..=255).collect();
            // Scale 1, so that the values are those of the table.
            let w = BlockWeight::mx(format, [1, 256], &codes, &[127; 8], &cpu).unwrap();
            assert!(
                Values::new(&w.dequantize().to_vec()).high.is_some(),
                "{format:?}"
            );
        }
        let codes = Tensor::from_i32((0..256).collect(), &[256], &cpu).to_vec();
        assert!(Values::new(&codes).high.is_some());
    }
}
