/// How the elements of a tensor are stored.
///
/// Operations compute in `F32` or `I32`. The other types save memory: they are widened when an
/// operation reads them and, except for the quantized ones, results are rounded back.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[allow(non_camel_case_types)]
pub enum DType {
    F32,
    /// IEEE half precision: 5 exponent bits, 10 mantissa bits.
    F16,
    /// The upper half of an `F32`: 8 exponent bits, 7 mantissa bits.
    BF16,
    I32,
    U8,
    /// One byte per element, 0 or 1.
    Bool,
    /// Blocks of 32 bytes with a scale. This and the types below are byte for byte those of GGUF.
    Q8_0,
    /// Blocks of 32 4-bit codes with a scale.
    Q4_0,
    /// Blocks of 32 4-bit codes with a scale and a minimum.
    Q4_1,
    Q5_0,
    Q5_1,
    /// Blocks of 256 4-bit codes, whose 8 scales and minimums are quantized too.
    Q4K,
    Q5K,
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
}

impl DType {
    pub const ALL: [DType; 21] = [
        DType::F32,
        DType::F16,
        DType::BF16,
        DType::I32,
        DType::U8,
        DType::Bool,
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
    ];

    /// `F32`, `F16` or `BF16`: the types that can have gradients.
    pub fn is_float(self) -> bool {
        matches!(self, DType::F32 | DType::F16 | DType::BF16)
    }
    pub fn is_quantized(self) -> bool {
        self.block().0 > 1
    }
    /// Smallest unit of storage as `(elements, bytes)`.
    pub fn block(self) -> (usize, usize) {
        match self {
            DType::F32 | DType::I32 => (1, 4),
            DType::F16 | DType::BF16 => (1, 2),
            DType::U8 | DType::Bool => (1, 1),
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
        }
    }
    /// Bytes of `len` elements.
    pub fn bytes(self, len: usize) -> usize {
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
    /// The type operations compute in: `F32` or `I32`.
    pub(crate) fn lane(self) -> DType {
        match self {
            DType::I32 | DType::U8 | DType::Bool => DType::I32,
            _ => DType::F32,
        }
    }
    /// The type an operation returns for an input of this type.
    pub(crate) fn result(self) -> DType {
        if self.is_float() { self } else { self.lane() }
    }
    /// The result of an operation on two types: the float type if only one is, `F32` for two
    /// different ones.
    pub(crate) fn promote(self, other: DType) -> DType {
        let (a, b) = (self.result(), other.result());
        match (a.is_float(), b.is_float()) {
            _ if a == b => a,
            (true, false) => a,
            (false, true) => b,
            _ => DType::F32,
        }
    }
}
