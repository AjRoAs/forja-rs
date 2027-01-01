use std::prelude::v1::*;

/// How the elements of a tensor are stored.
///
/// Operations compute in `F32` or `I32`, the *lane* of a type. The other types save memory or
/// match a file: they are widened when an operation reads them. `F16` and `BF16` results are
/// rounded back; the other types give results in their lane.
///
/// `F64`, `I64` and `U64` are lanes of their own on the CPU and the NPUs, which compute on it:
/// see [`crate::Device::computes`]. GPUs store them whole but compute in 32 bits. There `F64`
/// results are rounded back, and integers that do not fit in `I32` saturate, with a warning when a
/// tensor is made from such values.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[allow(non_camel_case_types)]
pub enum DType {
    /// IEEE single precision, the default.
    F32,
    /// IEEE half precision: 5 exponent bits, 10 mantissa bits.
    F16,
    /// The upper half of an `F32`: 8 exponent bits, 7 mantissa bits.
    BF16,
    /// IEEE double precision. GPUs compute it in `F32`.
    F64,
    /// Signed 32-bit integers.
    I32,
    /// Unsigned bytes.
    U8,
    /// One byte per element, 0 or 1.
    Bool,
    /// Signed bytes.
    I8,
    /// Signed 16-bit integers.
    I16,
    /// Unsigned 16-bit integers.
    U16,
    /// Values from 2^31 up saturate in `I32`.
    U32,
    /// On GPUs, values beyond `I32` saturate.
    I64,
    /// On GPUs, values beyond `I32` saturate, as in `I64`.
    U64,
    /// Signed 4-bit integers, two per byte: the first element in the low half, as in ONNX.
    I4,
    /// Unsigned 4-bit integers, stored as `I4`.
    U4,
    /// Signed 2-bit integers, four per byte: the first element in the lowest two bits.
    I2,
    /// Unsigned 2-bit integers, stored as `I2`.
    U2,
    /// 8-bit float: 4 exponent bits, 3 mantissa bits, no infinity, NaN only at `S.1111.111`
    /// (largest 448). Conversions to these four types and to `F4E2M1` round to nearest even;
    /// out of range gives NaN, or infinity where the type has one, as `ml_dtypes` does.
    /// [`crate::Tensor::to_dtype_saturated`] clamps instead.
    F8E4M3FN,
    /// No infinity, no negative zero: NaN is `0x80` (largest 240).
    F8E4M3FNUZ,
    /// 5 exponent bits, 2 mantissa bits, with infinities (largest 57344).
    F8E5M2,
    /// No infinity, no negative zero: NaN is `0x80` (largest 57344).
    F8E5M2FNUZ,
    /// 4-bit float, two per byte: 2 exponent bits, 1 mantissa bit, no infinity or NaN (largest 6).
    F4E2M1,
    /// Blocks of 32 bytes with a scale. This and the types below are byte for byte those of GGUF.
    Q8_0,
    /// Blocks of 32 4-bit codes with a scale.
    Q4_0,
    /// Blocks of 32 4-bit codes with a scale and a minimum.
    Q4_1,
    /// Blocks of 32 5-bit codes with a scale.
    Q5_0,
    /// Blocks of 32 5-bit codes with a scale and a minimum.
    Q5_1,
    /// Blocks of 256 4-bit codes, whose 8 scales and minimums are quantized too.
    Q4K,
    /// `Q4K` with 5-bit codes.
    Q5K,
    /// Blocks of 256 6-bit codes, with a quantized scale per 16.
    Q6K,
    /// Blocks of 256 2-bit codes, with a 4-bit scale and minimum per 16.
    Q2K,
    /// Blocks of 256 3-bit codes, with a 6-bit scale per 16.
    Q3K,
    /// Blocks of 32 4-bit indices into a fixed table of 16 values, with a scale.
    IQ4_NL,
    /// `IQ4_NL` in blocks of 256, with a 6-bit scale per 32.
    IQ4_XS,
    /// Blocks of 32 4-bit floats (E2M1) with a power-of-two scale (E8M0), as in gpt-oss.
    MXFP4,
    /// Blocks of 256 ternary codes (-1, 0 or 1), five per byte, with a scale, as in BitNet.
    TQ1_0,
    /// Blocks of 256 ternary codes, four per byte.
    TQ2_0,
    /// Blocks of 256 values near -1, 0 and 1, in groups of 8 taken from a grid of 2048, with a
    /// 3-bit scale per 32. This type and the ones below are the grid formats of GGUF; see
    /// [`crate::Tensor::quantize`].
    IQ1_S,
    /// `IQ1_S` with a scale per 16.
    IQ1_M,
    /// Blocks of 256 values of three magnitudes, in groups of 8 taken from a grid of 256, with
    /// their signs and a 4-bit scale per 32.
    IQ2_XXS,
    /// A grid of 512 and a scale per 16.
    IQ2_XS,
    /// A grid of 1024 and a scale per 16.
    IQ2_S,
    /// Blocks of 256 values of eight magnitudes, in groups of 4 taken from a grid of 256, with
    /// their signs and a 4-bit scale per 32.
    IQ3_XXS,
    /// A grid of 512.
    IQ3_S,
}

impl DType {
    /// Every type.
    pub const ALL: [DType; 44] = [
        DType::F32,
        DType::F16,
        DType::BF16,
        DType::F64,
        DType::I32,
        DType::U8,
        DType::Bool,
        DType::I8,
        DType::I16,
        DType::U16,
        DType::U32,
        DType::I64,
        DType::U64,
        DType::I4,
        DType::U4,
        DType::I2,
        DType::U2,
        DType::F8E4M3FN,
        DType::F8E4M3FNUZ,
        DType::F8E5M2,
        DType::F8E5M2FNUZ,
        DType::F4E2M1,
        DType::Q8_0,
        DType::Q4_0,
        DType::Q4_1,
        DType::Q5_0,
        DType::Q5_1,
        DType::Q4K,
        DType::Q5K,
        DType::Q6K,
        DType::Q2K,
        DType::Q3K,
        DType::IQ4_NL,
        DType::IQ4_XS,
        DType::MXFP4,
        DType::TQ1_0,
        DType::TQ2_0,
        DType::IQ1_S,
        DType::IQ1_M,
        DType::IQ2_XXS,
        DType::IQ2_XS,
        DType::IQ2_S,
        DType::IQ3_XXS,
        DType::IQ3_S,
    ];

    /// `F32`, `F16`, `BF16` or `F64`: the types that can have gradients.
    pub fn is_float(self) -> bool {
        matches!(self, DType::F32 | DType::F16 | DType::BF16 | DType::F64)
    }
    /// The 8- and 4-bit floats, which only store values: operations on them return `F32`.
    pub fn is_small_float(self) -> bool {
        matches!(
            self,
            DType::F8E4M3FN | DType::F8E4M3FNUZ | DType::F8E5M2 | DType::F8E5M2FNUZ | DType::F4E2M1
        )
    }
    /// Stored in blocks with scales.
    #[inline]
    pub fn is_quantized(self) -> bool {
        self.bits().is_none()
    }
    /// The quantized types whose codes come from a grid: `IQ1_*`, `IQ2_*` and `IQ3_*`.
    #[inline]
    pub fn is_grid(self) -> bool {
        use DType::*;
        matches!(
            self,
            IQ1_S | IQ1_M | IQ2_XXS | IQ2_XS | IQ2_S | IQ3_XXS | IQ3_S
        )
    }
    /// Whether quantizing to this type needs an importance matrix, as in ggml: `IQ1_S`, `IQ2_XXS`
    /// and `IQ2_XS`. See [`crate::Tensor::quantize`].
    pub fn needs_importance(self) -> bool {
        matches!(self, DType::IQ1_S | DType::IQ2_XXS | DType::IQ2_XS)
    }
    /// Bits of one element, for the types stored element by element.
    pub fn bits(self) -> Option<usize> {
        use DType::*;
        Some(match self {
            F64 | I64 | U64 => 64,
            F32 | I32 | U32 => 32,
            F16 | BF16 | I16 | U16 => 16,
            U8 | Bool | I8 | F8E4M3FN | F8E4M3FNUZ | F8E5M2 | F8E5M2FNUZ => 8,
            I4 | U4 | F4E2M1 => 4,
            I2 | U2 => 2,
            _ => return None,
        })
    }
    /// Smallest unit of storage as `(elements, bytes)`.
    #[inline]
    pub fn block(self) -> (usize, usize) {
        if let Some(bits) = self.bits() {
            return if bits < 8 {
                (8 / bits, 1)
            } else {
                (1, bits / 8)
            };
        }
        match self {
            DType::Q8_0 => (32, 34),
            DType::Q4_0 => (32, 18),
            DType::Q4_1 => (32, 20),
            DType::Q5_0 => (32, 22),
            DType::Q5_1 => (32, 24),
            DType::Q4K => (256, 144),
            DType::Q5K => (256, 176),
            DType::Q6K => (256, 210),
            DType::Q2K => (256, 84),
            DType::Q3K => (256, 110),
            DType::IQ4_NL => (32, 18),
            DType::IQ4_XS => (256, 136),
            DType::MXFP4 => (32, 17),
            DType::TQ1_0 => (256, 54),
            DType::TQ2_0 => (256, 66),
            DType::IQ1_S => (256, 50),
            DType::IQ1_M => (256, 56),
            DType::IQ2_XXS => (256, 66),
            DType::IQ2_XS => (256, 74),
            DType::IQ2_S => (256, 82),
            DType::IQ3_XXS => (256, 98),
            DType::IQ3_S => (256, 110),
            _ => unreachable!("{self:?} has bits"),
        }
    }
    /// Bytes of `len` elements. Types of fewer than 8 bits fill the last byte with zeros.
    #[inline]
    pub fn bytes(self, len: usize) -> usize {
        if let Some(bits) = self.bits() {
            return (len * bits).div_ceil(8);
        }
        let (elements, bytes) = self.block();
        assert_eq!(
            len % elements,
            0,
            "{len} elements do not fill blocks of {self:?}"
        );
        len / elements * bytes
    }
    /// Length of a buffer with `len` elements, in the 32-bit words backends count in.
    pub(crate) fn words(self, len: usize) -> usize {
        self.bytes(len).div_ceil(4)
    }
    /// The type operations compute in on every device: `F32` or `I32`. [`crate::Device::lane`]
    /// also knows where the 64-bit types compute in themselves. `I32` tells integers from floats.
    pub(crate) fn lane(self) -> DType {
        use DType::*;
        match self {
            I32 | U8 | Bool | I8 | I16 | U16 | U32 | I64 | U64 | I4 | U4 | I2 | U2 => I32,
            _ => F32,
        }
    }
    /// Whether backends have products with weights stored in this type, unwidened.
    pub(crate) fn has_packed_product(self) -> bool {
        matches!(self, DType::F16 | DType::BF16) || self.is_quantized()
    }
    /// Whether values that do not fit in the lane can be stored: integers of 32 bits or more
    /// besides `I32`.
    pub(crate) fn wider_than_lane(self) -> bool {
        matches!(self, DType::U32 | DType::I64 | DType::U64)
    }
}
