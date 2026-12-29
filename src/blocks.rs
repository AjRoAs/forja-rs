//! Weights in block formats from outside GGUF: OCP Microscaling, NVFP4, bitsandbytes, GPTQ and AWQ.
//!
//! They are not [`DType`]s. Those are one buffer of fixed blocks multiplied through 8-bit integer
//! codes; these keep codes, scales and zeros in separate tensors, take any group size, and hold
//! values such as those of E4M3 or NF4 that are no small integers. One type covers them all:
//!
//! `value = scale[block] * (table[code] - zero[block])`

use std::prelude::v1::*;
use crate::backend::blocks::{self as kernels, GPU_LANES, Layout, RUN, Scales, TABLE};
use crate::backend::elements::{Minifloat, Special};
use crate::custom::{CustomOp, Kernel};
use crate::{DType, Device, Error, Result, Tensor};
use crate::rayon::prelude::*;
use std::sync::{Arc, OnceLock};

/// A format of [`BlockWeight`]. `DType::MXFP4` is the one Microscaling format that is a [`DType`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[allow(non_camel_case_types)]
pub enum BlockFormat {
    /// Microscaling (OCP): 8-bit floats E4M3 in blocks of 32 with a power of two (E8M0) as scale.
    /// The same for the next four.
    MXFP8_E4M3,
    /// Microscaling: 8-bit floats E5M2.
    MXFP8_E5M2,
    /// 6-bit floats, stored in 6 bits.
    MXFP6_E3M2,
    /// Microscaling: 6-bit floats E2M3, stored in 6 bits.
    MXFP6_E2M3,
    /// 8-bit integers that count 64ths.
    MXINT8,
    /// 4-bit floats E2M1 in blocks of 16 with an E4M3 scale, times one `f32` for the whole tensor.
    NVFP4,
    /// bitsandbytes: 4-bit indices into 16 quantiles of a normal distribution, times the largest
    /// magnitude of each block, of 64 values by default.
    NF4,
    /// bitsandbytes: 4-bit floats of its own, from 1/192 to 1. Not E2M1.
    FP4,
    /// Unsigned integers of 2, 4 or 8 bits with a scale and a zero point per group: GPTQ and AWQ.
    /// Made with calibration data, by [`crate::calibrate`].
    Grouped {
        /// Bits of each integer: 2, 4 or 8.
        bits: usize,
    },
}

const E3M2: Minifloat = Minifloat {
    e: 3,
    m: 2,
    bias: 3,
    kind: Special::Finite,
};
const E2M3: Minifloat = Minifloat {
    e: 2,
    m: 3,
    bias: 1,
    kind: Special::Finite,
};

/// `get_4bit_type("nf4")` of bitsandbytes 0.51.
#[allow(clippy::excessive_precision)]
const NF4: [f32; 16] = [
    -1.0,
    -0.6961928009986877,
    -0.5250730514526367,
    -0.39491748809814453,
    -0.28444138169288635,
    -0.18477343022823334,
    -0.09105003625154495,
    0.0,
    0.07958029955625534,
    0.16093020141124725,
    0.24611230194568634,
    0.33791524171829224,
    0.44070982933044434,
    0.5626170039176941,
    0.7229568362236023,
    1.0,
];
/// `get_4bit_type("fp4")`: these and then their negatives.
#[allow(clippy::excessive_precision)]
const FP4: [f32; 8] = [
    0.0,
    0.0052083334885537624,
    0.6666666865348816,
    1.0,
    0.3333333432674408,
    0.5,
    0.1666666716337204,
    0.25,
];

impl BlockFormat {
    /// Bits of a code.
    pub fn bits(self) -> usize {
        match self {
            BlockFormat::MXFP8_E4M3 | BlockFormat::MXFP8_E5M2 | BlockFormat::MXINT8 => 8,
            BlockFormat::MXFP6_E3M2 | BlockFormat::MXFP6_E2M3 => 6,
            BlockFormat::NVFP4 | BlockFormat::NF4 | BlockFormat::FP4 => 4,
            BlockFormat::Grouped { bits } => bits,
        }
    }

    /// The element type of the float formats.
    fn float(self) -> Option<Minifloat> {
        match self {
            BlockFormat::MXFP8_E4M3 => Minifloat::of(DType::F8E4M3FN),
            BlockFormat::MXFP8_E5M2 => Minifloat::of(DType::F8E5M2),
            BlockFormat::MXFP6_E3M2 => Some(E3M2),
            BlockFormat::MXFP6_E2M3 => Some(E2M3),
            BlockFormat::NVFP4 => Minifloat::of(DType::F4E2M1),
            _ => None,
        }
    }

    fn is_mx(self) -> bool {
        use BlockFormat::*;
        matches!(
            self,
            MXFP8_E4M3 | MXFP8_E5M2 | MXFP6_E3M2 | MXFP6_E2M3 | MXINT8
        )
    }

    /// The value of a code, before the scale.
    fn value(self, code: u32) -> f32 {
        if let Some(f) = self.float() {
            return f32::from_bits(f.decode(code));
        }
        match self {
            BlockFormat::MXINT8 => code as u8 as i8 as f32 / 64.0,
            BlockFormat::NF4 => NF4[code as usize],
            BlockFormat::FP4 if code >= 8 => -FP4[code as usize - 8],
            BlockFormat::FP4 => FP4[code as usize],
            _ => code as f32,
        }
    }
}

/// `2^(e - 127)`, NaN for 255: the E8M0 scales.
fn e8m0(e: u8) -> f32 {
    match e {
        0 => f32::from_bits(0x0040_0000),
        255 => f32::NAN,
        _ => f32::from_bits((e as u32) << 23),
    }
}

/// Scales of a matrix, row by row.
enum Source {
    /// A byte per block and the value of each of the 256.
    Bytes(Vec<u8>, Vec<f32>),
    F32(Vec<f32>),
    /// Scales and zeros.
    Pairs(Vec<f32>, Vec<f32>),
}

/// A weight matrix in a [`BlockFormat`]. Cloning shares the data.
#[derive(Clone)]
pub struct BlockWeight {
    format: BlockFormat,
    shape: [usize; 2],
    /// `[n, k]` of the shape, or one row with every element when blocks run across rows.
    layout: Layout,
    codes: Tensor,
    scales: Tensor,
    table: Tensor,
    /// Input that each stored column multiplies, when not in order.
    order: Option<Arc<Vec<u32>>>,
}

impl std::fmt::Debug for BlockWeight {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let (shape, block) = (self.shape, self.layout.block);
        write!(
            f,
            "BlockWeight({:?} {shape:?}, blocks of {block})",
            self.format
        )
    }
}

fn bad(why: String) -> Error {
    Error::Format(why)
}

fn check_len(what: &str, got: usize, want: usize) -> Result<()> {
    if got == want {
        return Ok(());
    }
    Err(bad(format!("{what}: {got} values, expected {want}")))
}

/// Two codes per byte, the first in the low half.
fn low_first(bytes: &[u8]) -> Vec<u8> {
    bytes.iter().flat_map(|b| [b & 15, b >> 4]).collect()
}

/// Whether a device computes custom kernels on the CPU: the CPU itself and the NPUs.
fn on_host(device: &Device) -> bool {
    let x = Tensor::zeros(&[1], device);
    Tensor::launch(on_host_probe(), &[&x], &[], &[1], DType::F32).is_some()
}

/// A kernel that only runs there.
pub(crate) fn on_host_probe() -> &'static Kernel {
    static PROBE: OnceLock<Kernel> = OnceLock::new();
    PROBE.get_or_init(|| Kernel {
        name: "forja_on_host".into(),
        cpu: Some(Arc::new(|_, _, _| {})),
        ..Default::default()
    })
}

fn upload(words: &[u32], device: &Device) -> Tensor {
    let words = words.iter().map(|&w| w as i32).collect::<Vec<_>>();
    let shape = [words.len()];
    Tensor::from_i32(words, &shape, device)
}

fn words(t: &Tensor) -> Vec<u32> {
    t.to_vec_i32().into_iter().map(|w| w as u32).collect()
}

impl BlockWeight {
    /// Lays out `n x k` codes, one per byte and row by row, and their scales. Every scale covers
    /// `block` elements of a row; the last one may cover fewer.
    fn new(
        format: BlockFormat,
        [n, k]: [usize; 2],
        block: usize,
        codes: &[u8],
        source: Source,
        device: &Device,
    ) -> Result<BlockWeight> {
        let block = block.min(k);
        if n * k == 0 {
            return Err(bad(format!("empty weight [{n}, {k}]")));
        }
        if block == 0 || (!block.is_multiple_of(RUN) && block != k) {
            return Err(bad(format!(
                "groups of {block}: only multiples of {RUN} and whole rows"
            )));
        }
        check_len("codes", codes.len(), n * k)?;
        let scales = match &source {
            Source::Bytes(..) => Scales::Bytes,
            Source::F32(_) => Scales::F32,
            Source::Pairs(..) => Scales::Pairs,
        };
        let lanes = if on_host(device) { 1 } else { n.min(GPU_LANES) };
        let layout = Layout {
            bits: format.bits(),
            k,
            n,
            block,
            scales,
            lanes,
        };
        let count = match &source {
            Source::Bytes(s, _) => s.len(),
            Source::F32(s) => s.len(),
            Source::Pairs(s, z) => {
                check_len("zeros", z.len(), s.len())?;
                s.len()
            }
        };
        let per_row = layout.row_scales();
        check_len("scales", count, n * per_row)?;

        let mut packed = vec![0u32; layout.code_words()];
        for (j, row) in codes.chunks_exact(k).enumerate() {
            for (l, &code) in row.iter().enumerate() {
                debug_assert!((code as usize) < 1 << layout.bits);
                let (word, shift) = layout.place(l);
                packed[layout.at(j, word, layout.row_words())] |= (code as u32) << shift;
                if shift + layout.bits > 32 {
                    let next = layout.at(j, word + 1, layout.row_words());
                    packed[next] |= (code as u32) >> (32 - shift);
                }
            }
        }
        let mut stored = vec![0u32; layout.scale_words()];
        for i in 0..count {
            let at = layout.at(i / per_row, i % per_row, per_row);
            match &source {
                Source::Bytes(s, _) => stored[at / 4] |= (s[i] as u32) << (at % 4 * 8),
                Source::F32(s) => stored[at] = s[i].to_bits(),
                Source::Pairs(s, z) => {
                    stored[2 * at] = s[i].to_bits();
                    stored[2 * at + 1] = z[i].to_bits();
                }
            }
        }
        let codes_of = 1u32 << layout.bits;
        let mut table: Vec<f32> = (0..codes_of).map(|c| format.value(c)).collect();
        table.resize(TABLE, 0.0);
        if let Source::Bytes(_, values) = &source {
            table.extend(values);
        }
        let len = table.len();
        Ok(BlockWeight {
            format,
            shape: [n, k],
            layout,
            codes: upload(&packed, device),
            scales: upload(&stored, device),
            table: Tensor::from_vec(table, &[len], device),
            order: None,
        })
    }

    /// Quantizes a matrix `[n, k]`. Blocks run along the last axis, which must fill them, except
    /// for `NF4` and `FP4`: as in bitsandbytes, theirs run through the whole tensor.
    ///
    /// - **Microscaling:** the scale is the largest power of two not above the block's largest
    ///   magnitude, over the largest power of two of the element type. Elements round to nearest
    ///   even and saturate. A block with NaN is all NaN.
    /// - **NVFP4:** the global scale lets the largest block scale use the top of E4M3, as in
    ///   TransformerEngine and torchao.
    ///
    /// `Grouped` is an error: GPTQ and AWQ choose their codes from calibration data, in
    /// [`crate::calibrate`].
    pub fn quantize(w: &Tensor, format: BlockFormat) -> Result<BlockWeight> {
        let &[n, k] = w.shape() else {
            return Err(bad(format!(
                "a weight must be a matrix, not {:?}",
                w.shape()
            )));
        };
        let (x, device) = (w.to_vec(), w.device());
        let block = match format {
            BlockFormat::Grouped { .. } => {
                return Err(bad(
                    "GPTQ and AWQ need a calibration: see forja::calibrate".into(),
                ));
            }
            BlockFormat::NF4 | BlockFormat::FP4 => 64,
            BlockFormat::NVFP4 => 16,
            _ => 32,
        };
        if matches!(format, BlockFormat::NF4 | BlockFormat::FP4) {
            let (codes, absmax) = quantize_bnb(&x, format, block);
            return BlockWeight::flat(format, [n, k], block, &codes, absmax, device);
        }
        if !k.is_multiple_of(block) {
            return Err(bad(format!(
                "rows of {k} do not fill blocks of {block} of {format:?}"
            )));
        }
        let mut codes = vec![0u8; x.len()];
        let mut scales = vec![0u8; x.len() / block];
        let blocks = codes
            .par_chunks_mut(block)
            .zip(x.par_chunks(block))
            .zip(&mut scales);
        if format == BlockFormat::NVFP4 {
            let top = x.iter().fold(0.0f32, |m, v| m.max(v.abs()));
            let global = if top > 0.0 { top / (448.0 * 6.0) } else { 1.0 };
            blocks.for_each(|((codes, x), scale)| *scale = nvfp4_block(x, global, codes));
            return BlockWeight::nvfp4([n, k], codes, &scales, global, device);
        }
        blocks.for_each(|((codes, x), scale)| *scale = mx_block(x, format, codes));
        BlockWeight::mx(format, [n, k], &codes, &scales, device)
    }

    /// A Microscaling matrix from one code per byte and one E8M0 exponent per block of 32.
    pub fn mx(
        format: BlockFormat,
        shape: [usize; 2],
        codes: &[u8],
        exponents: &[u8],
        device: &Device,
    ) -> Result<BlockWeight> {
        if !format.is_mx() {
            return Err(bad(format!("{format:?} is not a Microscaling format")));
        }
        if codes.iter().any(|&c| c as usize >= 1 << format.bits()) {
            return Err(bad(format!("codes of more than {} bits", format.bits())));
        }
        let table = (0..=255).map(e8m0).collect();
        let scales = Source::Bytes(exponents.to_vec(), table);
        BlockWeight::new(format, shape, 32, codes, scales, device)
    }

    /// An NVFP4 matrix from one E2M1 code per byte, one E4M3 scale per block of 16 and the scale
    /// of the whole tensor.
    fn nvfp4(
        shape: [usize; 2],
        codes: Vec<u8>,
        scales: &[u8],
        global: f32,
        device: &Device,
    ) -> Result<BlockWeight> {
        let e4m3 = Minifloat::of(DType::F8E4M3FN).unwrap();
        let table = (0..256)
            .map(|c| global * f32::from_bits(e4m3.decode(c)))
            .collect();
        let scales = Source::Bytes(scales.to_vec(), table);
        BlockWeight::new(BlockFormat::NVFP4, shape, 16, &codes, scales, device)
    }

    /// An NVFP4 matrix as files store it: two E2M1 codes per byte, the first in the low half, and
    /// the E4M3 bytes of the scales.
    pub fn nvfp4_packed(
        shape: [usize; 2],
        packed: &[u8],
        scales: &[u8],
        global: f32,
        device: &Device,
    ) -> Result<BlockWeight> {
        BlockWeight::nvfp4(shape, low_first(packed), scales, global, device)
    }

    /// A bitsandbytes matrix: two codes per byte, the first in the **high** half, and the largest
    /// magnitude of every `block` values of the whole tensor. Double quantized magnitudes are
    /// opened first with [`bnb_absmax`].
    pub fn bitsandbytes(
        format: BlockFormat,
        [n, k]: [usize; 2],
        block: usize,
        packed: &[u8],
        absmax: Vec<f32>,
        device: &Device,
    ) -> Result<BlockWeight> {
        if !matches!(format, BlockFormat::NF4 | BlockFormat::FP4) {
            return Err(bad(format!("{format:?} is not a bitsandbytes format")));
        }
        if packed.len() < (n * k).div_ceil(2) {
            return Err(bad(format!(
                "{} bytes for [{n}, {k}] in {format:?}",
                packed.len()
            )));
        }
        let mut codes: Vec<u8> = packed.iter().flat_map(|b| [b >> 4, b & 15]).collect();
        codes.truncate(n * k);
        BlockWeight::flat(format, [n, k], block, &codes, absmax, device)
    }

    /// Blocks that run through the whole tensor rather than along each row.
    fn flat(
        format: BlockFormat,
        [n, k]: [usize; 2],
        block: usize,
        codes: &[u8],
        scales: Vec<f32>,
        device: &Device,
    ) -> Result<BlockWeight> {
        if block == 0 {
            return Err(bad("blocks of 0".into()));
        }
        check_len("scales", scales.len(), (n * k).div_ceil(block))?;
        // When rows and blocks share a divisor, smaller blocks that repeat scales fit the rows.
        let gcd = |mut a: usize, mut b: usize| {
            while b != 0 {
                (a, b) = (b, a % b);
            }
            a
        };
        let part = gcd(k, block);
        if part.is_multiple_of(RUN) {
            let scales = (0..n * k / part)
                .map(|i| scales[i * part / block])
                .collect();
            return BlockWeight::new(format, [n, k], part, codes, Source::F32(scales), device);
        }
        // Otherwise it is one long row: the product opens it first.
        let mut w = BlockWeight::new(
            format,
            [1, n * k],
            block,
            codes,
            Source::F32(scales),
            device,
        )?;
        w.shape = [n, k];
        Ok(w)
    }

    /// GPTQ and AWQ, from `n x k` codes and `n` rows of a scale and a zero per group. With `order`,
    /// the codes are already in stored order and column `c` multiplies input `order[c]`.
    pub(crate) fn grouped(
        bits: usize,
        shape: [usize; 2],
        group: usize,
        codes: &[u8],
        (scales, zeros): (Vec<f32>, Vec<f32>),
        order: Option<Vec<u32>>,
        device: &Device,
    ) -> Result<BlockWeight> {
        if !matches!(bits, 2 | 4 | 8) {
            return Err(bad(format!("{bits}-bit groups: only 2, 4 and 8")));
        }
        let format = BlockFormat::Grouped { bits };
        let source = Source::Pairs(scales, zeros);
        let mut w = BlockWeight::new(format, shape, group, codes, source, device)?;
        w.order = order.map(Arc::new);
        Ok(w)
    }

    /// How its values are stored.
    pub fn format(&self) -> BlockFormat {
        self.format
    }
    /// `[outputs, inputs]`.
    pub fn shape(&self) -> [usize; 2] {
        self.shape
    }
    /// The device that holds it.
    pub fn device(&self) -> &Device {
        self.codes.device()
    }
    /// Memory it takes on its device, padding included.
    pub fn bytes(&self) -> usize {
        4 * (self.codes.len() + self.scales.len() + self.table.len())
    }

    /// The codes, one per byte and row by row, in stored order.
    pub fn codes(&self) -> Vec<u8> {
        let (l, packed) = (self.layout, words(&self.codes));
        let code = |i: usize| {
            let j = i / l.k;
            let (word, shift) = l.place(i % l.k);
            let mut v = packed[l.at(j, word, l.row_words())] >> shift;
            if shift + l.bits > 32 {
                v |= packed[l.at(j, word + 1, l.row_words())] << (32 - shift);
            }
            (v & ((1 << l.bits) - 1)) as u8
        };
        (0..l.n * l.k).map(code).collect()
    }

    /// The byte of every block's scale, row by row: E8M0 for Microscaling and E4M3 for NVFP4.
    /// `None` for the formats with `f32` scales.
    pub fn scale_bytes(&self) -> Option<Vec<u8>> {
        let (l, per) = (self.layout, self.layout.row_scales());
        if l.scales != Scales::Bytes {
            return None;
        }
        let stored = words(&self.scales);
        let byte = |i: usize| {
            let at = l.at(i / per, i % per, per);
            (stored[at / 4] >> (at % 4 * 8)) as u8
        };
        Some((0..l.n * per).map(byte).collect())
    }

    /// The scale of a whole `NVFP4` matrix.
    pub(crate) fn global_scale(&self) -> f32 {
        // The value of the block scale whose code is 1 in E4M3.
        self.table.to_vec()[256 + 0x38]
    }

    /// The blocks of an `NF4` or `FP4` matrix and the largest magnitude of each, through the whole
    /// tensor. They may be smaller than when it was made, so that they fit the rows.
    pub(crate) fn absmax(&self) -> (usize, Vec<f32>) {
        let (l, per) = (self.layout, self.layout.row_scales());
        let stored = words(&self.scales);
        let scale = |i: usize| f32::from_bits(stored[l.at(i / per, i % per, per)]);
        (l.block, (0..l.n * per).map(scale).collect())
    }

    /// The inputs that share a scale in a `Grouped` matrix, and the scales and zeros row by row.
    pub(crate) fn groups(&self) -> (usize, Vec<f32>, Vec<f32>) {
        let (l, per) = (self.layout, self.layout.row_scales());
        let stored = words(&self.scales);
        let at = |i: usize| 2 * l.at(i / per, i % per, per);
        let scale = |i: usize| f32::from_bits(stored[at(i)]);
        let zero = |i: usize| f32::from_bits(stored[at(i) + 1]);
        let count = l.n * per;
        (
            l.block,
            (0..count).map(scale).collect(),
            (0..count).map(zero).collect(),
        )
    }

    /// The input that each stored column multiplies, when they are not in order.
    pub(crate) fn order(&self) -> Option<&[u32]> {
        self.order.as_ref().map(|o| &o[..])
    }

    /// Copies to another device.
    pub fn to_device(&self, device: &Device) -> BlockWeight {
        if self.device() == device {
            return self.clone();
        }
        let from = self.layout;
        let lanes = if on_host(device) {
            1
        } else {
            from.n.min(GPU_LANES)
        };
        let to = Layout { lanes, ..from };
        let (codes, scales) = (words(&self.codes), words(&self.scales));
        let mut new_codes = vec![0u32; to.code_words()];
        let mut new_scales = vec![0u32; to.scale_words()];
        let (width, per) = (from.row_words(), from.row_scales());
        for j in 0..from.n {
            for i in 0..width {
                new_codes[to.at(j, i, width)] = codes[from.at(j, i, width)];
            }
            for i in 0..per {
                let (a, b) = (from.at(j, i, per), to.at(j, i, per));
                match from.scales {
                    Scales::Bytes => {
                        let byte = (scales[a / 4] >> (a % 4 * 8)) & 255;
                        new_scales[b / 4] |= byte << (b % 4 * 8);
                    }
                    Scales::F32 => new_scales[b] = scales[a],
                    Scales::Pairs => {
                        new_scales[2 * b] = scales[2 * a];
                        new_scales[2 * b + 1] = scales[2 * a + 1];
                    }
                }
            }
        }
        BlockWeight {
            layout: to,
            codes: upload(&new_codes, device),
            scales: upload(&new_scales, device),
            table: self.table.to_device(device),
            ..self.clone()
        }
    }

    /// The values in stored order, `[n, k]` in `F32`.
    fn stored_values(&self) -> Tensor {
        let inputs = [&self.codes, &self.scales, &self.table];
        let kernel = kernels::values(self.layout.bits);
        let params = self.layout.params();
        Tensor::launch(kernel, &inputs, &params, &self.shape, DType::F32).unwrap_or_else(|| {
            // A backend without custom kernels: open it on the CPU.
            let host = self.to_device(&Device::cpu());
            host.stored_values().to_device(self.device())
        })
    }

    /// The matrix in `F32`, `[outputs, inputs]`.
    pub fn dequantize(&self) -> Tensor {
        let values = self.stored_values();
        let Some(order) = &self.order else {
            return values;
        };
        let mut inverse = vec![0u32; order.len()];
        for (at, &input) in order.iter().enumerate() {
            inverse[input as usize] = at as u32;
        }
        values.index_select(1, &inverse)
    }

    /// `x W^T` for `x` of shape `[.., inputs]`, in `F32`: what a linear layer computes. Gradients
    /// reach `x`, not the weight.
    pub fn product(&self, x: &Tensor) -> Tensor {
        let [n, k] = self.shape;
        assert!(
            x.rank() >= 1 && x.shape()[x.rank() - 1] == k,
            "product of {:?} by {self:?}",
            x.shape()
        );
        let mut shape = x.shape().to_vec();
        *shape.last_mut().unwrap() = n;
        let m = x.len() / k;
        let mut x = x.reshape(&[m, k]).to_dtype(DType::F32);
        if let Some(order) = &self.order {
            x = x.index_select(1, order);
        }
        Tensor::custom(Arc::new(Product(self.clone())), &[&x]).reshape(&shape)
    }
}

/// `x W^T` with the columns of both in stored order.
struct Product(BlockWeight);

impl CustomOp for Product {
    fn name(&self) -> &str {
        "block_product"
    }
    fn forward(&self, inputs: &[Tensor]) -> Tensor {
        let (w, x) = (&self.0, &inputs[0]);
        let [n, _] = w.shape;
        let m = x.shape()[0];
        let across_rows = w.layout.n != n;
        if m == 0 || across_rows || (w.layout.lanes > 1 && opens(m, w.layout.n * w.layout.k)) {
            return x.matmul_t(&w.stored_values());
        }
        let inputs = [x, &w.codes, &w.scales, &w.table];
        let kernel = kernels::product(w.layout.bits);
        let (parts, params) = w.layout.parts(m);
        match Tensor::launch(kernel, &inputs, &params, &[parts, m, n], DType::F32) {
            Some(y) if parts == 1 => y.reshape(&[m, n]),
            Some(y) => y.sum_axis(0).reshape(&[m, n]),
            None => x.matmul_t(&w.stored_values()),
        }
    }
    fn backward(&self, _: &[Tensor], _: &Tensor, grad: &Tensor) -> Vec<Option<Tensor>> {
        // The weight is a constant, and the product a linear function of `grad`.
        vec![Some(grad.matmul(&self.0.stored_values()))]
    }
    fn differentiable_twice(&self) -> bool {
        true
    }
}

/// Whether a GPU opens a weight into `F32` for a product with `m` rows: the kernel decodes it once
/// per row. For 4096x4096 both cost the same at some 20 rows on an RTX 5060 Ti and 32 on a Radeon
/// 880M. Never into more than 256 MiB.
fn opens(m: usize, weights: usize) -> bool {
    m > 16 && weights <= 1 << 26
}

// ---- quantizers ----

/// Encodes one Microscaling block and returns its E8M0 exponent.
fn mx_block(x: &[f32], format: BlockFormat, codes: &mut [u8]) -> u8 {
    let float = format.float();
    // Exponent of the largest power of two of the element type.
    let top = float.map_or(0, |f| f.max().log2().floor() as i32);
    if x.iter().any(|v| v.is_nan()) {
        codes.fill(0);
        return 255;
    }
    let max = x.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    // From the bits: `log2` rounds up just below a power of two.
    let e = ((max.to_bits() >> 23) as i32 - 127 - top).clamp(-127, 128) + 127;
    let inverse = 2f64.powi(127 - e);
    for (code, &v) in codes.iter_mut().zip(x) {
        let v = (v as f64 * inverse) as f32;
        *code = match float {
            Some(f) => f.encode(v.clamp(-f.max(), f.max()).to_bits()) as u8,
            // Symmetric, as in microxcaling.
            None => (v * 64.0).round_ties_even().clamp(-127.0, 127.0) as i8 as u8,
        };
    }
    e as u8
}

/// Encodes one NVFP4 block and returns its E4M3 scale. The order of the operations is that of
/// torchao's `nvfp4_quantize`, for the same rounding.
fn nvfp4_block(x: &[f32], global: f32, codes: &mut [u8]) -> u8 {
    let e4m3 = Minifloat::of(DType::F8E4M3FN).unwrap();
    let e2m1 = Minifloat::of(DType::F4E2M1).unwrap();
    /// Smallest normal E4M3.
    const LEAST: f32 = 0.015625;
    let max = x.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    let scale = e4m3.encode((max / 6.0 / global).clamp(LEAST, e4m3.max()).to_bits());
    let inverse = (1.0 / global) / f32::from_bits(e4m3.decode(scale));
    for (code, &v) in codes.iter_mut().zip(x) {
        *code = e2m1.encode((v * inverse).clamp(-6.0, 6.0).to_bits()) as u8;
    }
    scale as u8
}

/// Codes and largest magnitudes of bitsandbytes, whose blocks run through the whole tensor.
fn quantize_bnb(x: &[f32], format: BlockFormat, block: usize) -> (Vec<u8>, Vec<f32>) {
    let mut sorted: Vec<(f32, u8)> = (0..16).map(|c| (format.value(c), c as u8)).collect();
    sorted.sort_by(|a, b| a.0.total_cmp(&b.0));
    let bounds: Vec<f32> = sorted.windows(2).map(|w| (w[0].0 + w[1].0) / 2.0).collect();
    let mut codes = vec![0u8; x.len()];
    let absmax = codes
        .par_chunks_mut(block)
        .zip(x.par_chunks(block))
        .map(|(codes, x)| {
            let max = x.iter().fold(0.0f32, |m, v| m.max(v.abs()));
            let inverse = 1.0 / max.max(1e-38);
            for (code, v) in codes.iter_mut().zip(x) {
                let v = (v * inverse).clamp(-1.0, 1.0);
                *code = sorted[bounds.partition_point(|&b| b < v)].1;
            }
            max
        })
        .collect();
    (codes, absmax)
}

/// Opens the double quantized magnitudes of bitsandbytes: `absmax` indexes the 256 values of
/// `map`, scaled by one of `nested` every `block` (256) of them, plus `offset`, the mean.
pub fn bnb_absmax(
    absmax: &[u8],
    map: &[f32],
    nested: &[f32],
    block: usize,
    offset: f32,
) -> Result<Vec<f32>> {
    check_len("nested_quant_map", map.len(), 256)?;
    if block == 0 {
        return Err(bad("nested blocks of 0".into()));
    }
    check_len("nested_absmax", nested.len(), absmax.len().div_ceil(block))?;
    let value = |(i, &q): (usize, &u8)| map[q as usize] * nested[i / block] + offset;
    Ok(absmax.iter().enumerate().map(value).collect())
}
