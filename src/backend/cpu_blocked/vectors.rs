//! The registers that the kernels of blocks work with.
//!
//! Nothing here may be called without the instructions of its type: the functions of `kernels.rs` are
//! compiled into one with them, and only then do these become instructions.

#[cfg(target_arch = "aarch64")]
use std::arch::aarch64::*;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

/// Channels of the widest block.
pub(crate) const MOST: usize = 16;

/// A block of a pixel: one register, or two in ARM.
///
/// # Safety
/// The CPU has the instructions of the type, and pointers have [`Vector::LANES`] values.
pub(super) trait Vector: Copy {
    const LANES: usize;
    /// Some of the lanes.
    type Mask: Copy;
    /// Where each lane comes from.
    type Index: Copy;

    unsafe fn all(v: f32) -> Self;
    unsafe fn load(p: *const f32) -> Self;
    unsafe fn store(self, p: *mut f32);
    unsafe fn add(self, b: Self) -> Self;
    unsafe fn mul(self, b: Self) -> Self;
    unsafe fn div(self, b: Self) -> Self;
    /// `self * b + sum`, rounded once.
    unsafe fn fma(self, b: Self, sum: Self) -> Self;
    /// The larger ones. Anything if there is a NaN.
    unsafe fn larger(self, b: Self) -> Self;
    /// 0 where it is negative or NaN.
    unsafe fn relu(self) -> Self;
    /// Between two limits. NaN stays.
    unsafe fn within(self, low: Self, high: Self) -> Self;

    /// The lanes of the first bits.
    unsafe fn mask(bits: u16) -> Self::Mask;
    unsafe fn nan(self) -> Self::Mask;
    unsafe fn negative(self) -> Self::Mask;
    unsafe fn either(a: Self::Mask, b: Self::Mask) -> Self::Mask;
    /// `yes` in the lanes of the mask.
    unsafe fn choose(mask: Self::Mask, yes: Self, no: Self) -> Self;

    unsafe fn index(from: &[u32; MOST]) -> Self::Index;
    unsafe fn pick(self, from: Self::Index) -> Self;
    /// The lanes of both by turns: the first halves and the second ones.
    unsafe fn interleave(self, b: Self) -> (Self, Self);
}

#[cfg(target_arch = "x86_64")]
impl Vector for __m512 {
    const LANES: usize = 16;
    type Mask = __mmask16;
    type Index = __m512i;

    #[inline(always)]
    unsafe fn all(v: f32) -> Self {
        unsafe { _mm512_set1_ps(v) }
    }
    #[inline(always)]
    unsafe fn load(p: *const f32) -> Self {
        unsafe { _mm512_loadu_ps(p) }
    }
    #[inline(always)]
    unsafe fn store(self, p: *mut f32) {
        unsafe { _mm512_storeu_ps(p, self) }
    }
    #[inline(always)]
    unsafe fn add(self, b: Self) -> Self {
        unsafe { _mm512_add_ps(self, b) }
    }
    #[inline(always)]
    unsafe fn mul(self, b: Self) -> Self {
        unsafe { _mm512_mul_ps(self, b) }
    }
    #[inline(always)]
    unsafe fn div(self, b: Self) -> Self {
        unsafe { _mm512_div_ps(self, b) }
    }
    #[inline(always)]
    unsafe fn fma(self, b: Self, sum: Self) -> Self {
        unsafe { _mm512_fmadd_ps(self, b, sum) }
    }
    #[inline(always)]
    unsafe fn larger(self, b: Self) -> Self {
        unsafe { _mm512_max_ps(self, b) }
    }
    // These instructions give their second operand if either is NaN.
    #[inline(always)]
    unsafe fn relu(self) -> Self {
        unsafe { _mm512_max_ps(self, _mm512_setzero_ps()) }
    }
    #[inline(always)]
    unsafe fn within(self, low: Self, high: Self) -> Self {
        unsafe { _mm512_min_ps(high, _mm512_max_ps(low, self)) }
    }
    #[inline(always)]
    unsafe fn mask(bits: u16) -> __mmask16 {
        bits
    }
    #[inline(always)]
    unsafe fn nan(self) -> __mmask16 {
        unsafe { _mm512_cmp_ps_mask::<_CMP_UNORD_Q>(self, self) }
    }
    #[inline(always)]
    unsafe fn negative(self) -> __mmask16 {
        unsafe { _mm512_cmp_ps_mask::<_CMP_LT_OQ>(self, _mm512_setzero_ps()) }
    }
    #[inline(always)]
    unsafe fn either(a: __mmask16, b: __mmask16) -> __mmask16 {
        a | b
    }
    #[inline(always)]
    unsafe fn choose(mask: __mmask16, yes: Self, no: Self) -> Self {
        unsafe { _mm512_mask_blend_ps(mask, no, yes) }
    }
    #[inline(always)]
    unsafe fn index(from: &[u32; MOST]) -> __m512i {
        unsafe { _mm512_loadu_si512(from.as_ptr().cast()) }
    }
    #[inline(always)]
    unsafe fn pick(self, from: __m512i) -> Self {
        unsafe { _mm512_permutexvar_ps(from, self) }
    }
    #[inline(always)]
    unsafe fn interleave(self, b: Self) -> (Self, Self) {
        unsafe {
            let low = _mm512_setr_epi32(0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23);
            let high = _mm512_setr_epi32(8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31);
            (
                _mm512_permutex2var_ps(self, low, b),
                _mm512_permutex2var_ps(self, high, b),
            )
        }
    }
}

#[cfg(target_arch = "x86_64")]
impl Vector for __m256 {
    const LANES: usize = 8;
    /// All the bits of a lane, or none.
    type Mask = __m256;
    type Index = __m256i;

    #[inline(always)]
    unsafe fn all(v: f32) -> Self {
        unsafe { _mm256_set1_ps(v) }
    }
    #[inline(always)]
    unsafe fn load(p: *const f32) -> Self {
        unsafe { _mm256_loadu_ps(p) }
    }
    #[inline(always)]
    unsafe fn store(self, p: *mut f32) {
        unsafe { _mm256_storeu_ps(p, self) }
    }
    #[inline(always)]
    unsafe fn add(self, b: Self) -> Self {
        unsafe { _mm256_add_ps(self, b) }
    }
    #[inline(always)]
    unsafe fn mul(self, b: Self) -> Self {
        unsafe { _mm256_mul_ps(self, b) }
    }
    #[inline(always)]
    unsafe fn div(self, b: Self) -> Self {
        unsafe { _mm256_div_ps(self, b) }
    }
    #[inline(always)]
    unsafe fn fma(self, b: Self, sum: Self) -> Self {
        unsafe { _mm256_fmadd_ps(self, b, sum) }
    }
    #[inline(always)]
    unsafe fn larger(self, b: Self) -> Self {
        unsafe { _mm256_max_ps(self, b) }
    }
    // As with 16 lanes.
    #[inline(always)]
    unsafe fn relu(self) -> Self {
        unsafe { _mm256_max_ps(self, _mm256_setzero_ps()) }
    }
    #[inline(always)]
    unsafe fn within(self, low: Self, high: Self) -> Self {
        unsafe { _mm256_min_ps(high, _mm256_max_ps(low, self)) }
    }
    #[inline(always)]
    unsafe fn mask(bits: u16) -> Self {
        let lanes: [i32; 8] = std::array::from_fn(|i| -((bits >> i & 1) as i32));
        unsafe { _mm256_loadu_ps(lanes.as_ptr().cast()) }
    }
    #[inline(always)]
    unsafe fn nan(self) -> Self {
        unsafe { _mm256_cmp_ps::<_CMP_UNORD_Q>(self, self) }
    }
    #[inline(always)]
    unsafe fn negative(self) -> Self {
        unsafe { _mm256_cmp_ps::<_CMP_LT_OQ>(self, _mm256_setzero_ps()) }
    }
    #[inline(always)]
    unsafe fn either(a: Self, b: Self) -> Self {
        unsafe { _mm256_or_ps(a, b) }
    }
    #[inline(always)]
    unsafe fn choose(mask: Self, yes: Self, no: Self) -> Self {
        unsafe { _mm256_blendv_ps(no, yes, mask) }
    }
    #[inline(always)]
    unsafe fn index(from: &[u32; MOST]) -> __m256i {
        unsafe { _mm256_loadu_si256(from.as_ptr().cast()) }
    }
    #[inline(always)]
    unsafe fn pick(self, from: __m256i) -> Self {
        unsafe { _mm256_permutevar8x32_ps(self, from) }
    }
    #[inline(always)]
    unsafe fn interleave(self, b: Self) -> (Self, Self) {
        unsafe {
            // Within each half of the register first.
            let (low, high) = (_mm256_unpacklo_ps(self, b), _mm256_unpackhi_ps(self, b));
            (
                _mm256_permute2f128_ps::<0x20>(low, high),
                _mm256_permute2f128_ps::<0x31>(low, high),
            )
        }
    }
}

/// Eight lanes in two registers.
#[cfg(target_arch = "aarch64")]
#[derive(Clone, Copy)]
pub(super) struct Pair(float32x4_t, float32x4_t);

#[cfg(target_arch = "aarch64")]
impl Vector for Pair {
    const LANES: usize = 8;
    type Mask = (uint32x4_t, uint32x4_t);
    /// The bytes of each lane.
    type Index = (uint8x16_t, uint8x16_t);

    #[inline(always)]
    unsafe fn all(v: f32) -> Self {
        unsafe { Pair(vdupq_n_f32(v), vdupq_n_f32(v)) }
    }
    #[inline(always)]
    unsafe fn load(p: *const f32) -> Self {
        unsafe { Pair(vld1q_f32(p), vld1q_f32(p.add(4))) }
    }
    #[inline(always)]
    unsafe fn store(self, p: *mut f32) {
        unsafe {
            vst1q_f32(p, self.0);
            vst1q_f32(p.add(4), self.1);
        }
    }
    #[inline(always)]
    unsafe fn add(self, b: Self) -> Self {
        unsafe { Pair(vaddq_f32(self.0, b.0), vaddq_f32(self.1, b.1)) }
    }
    #[inline(always)]
    unsafe fn mul(self, b: Self) -> Self {
        unsafe { Pair(vmulq_f32(self.0, b.0), vmulq_f32(self.1, b.1)) }
    }
    #[inline(always)]
    unsafe fn div(self, b: Self) -> Self {
        unsafe { Pair(vdivq_f32(self.0, b.0), vdivq_f32(self.1, b.1)) }
    }
    #[inline(always)]
    unsafe fn fma(self, b: Self, sum: Self) -> Self {
        unsafe { Pair(vfmaq_f32(sum.0, self.0, b.0), vfmaq_f32(sum.1, self.1, b.1)) }
    }
    #[inline(always)]
    unsafe fn larger(self, b: Self) -> Self {
        unsafe { Pair(vmaxq_f32(self.0, b.0), vmaxq_f32(self.1, b.1)) }
    }
    #[inline(always)]
    unsafe fn relu(self) -> Self {
        // `vmaxq` keeps NaN; the one of the larger number does not.
        unsafe {
            let zero = vdupq_n_f32(0.0);
            Pair(vmaxnmq_f32(self.0, zero), vmaxnmq_f32(self.1, zero))
        }
    }
    #[inline(always)]
    unsafe fn within(self, low: Self, high: Self) -> Self {
        unsafe {
            let one = |v, low, high| vminq_f32(high, vmaxq_f32(low, v));
            Pair(one(self.0, low.0, high.0), one(self.1, low.1, high.1))
        }
    }
    #[inline(always)]
    unsafe fn mask(bits: u16) -> Self::Mask {
        let lanes: [u32; 8] = std::array::from_fn(|i| 0u32.wrapping_sub((bits >> i & 1) as u32));
        unsafe { (vld1q_u32(lanes.as_ptr()), vld1q_u32(lanes.as_ptr().add(4))) }
    }
    #[inline(always)]
    unsafe fn nan(self) -> Self::Mask {
        unsafe {
            (
                vmvnq_u32(vceqq_f32(self.0, self.0)),
                vmvnq_u32(vceqq_f32(self.1, self.1)),
            )
        }
    }
    #[inline(always)]
    unsafe fn negative(self) -> Self::Mask {
        unsafe { (vcltzq_f32(self.0), vcltzq_f32(self.1)) }
    }
    #[inline(always)]
    unsafe fn either(a: Self::Mask, b: Self::Mask) -> Self::Mask {
        unsafe { (vorrq_u32(a.0, b.0), vorrq_u32(a.1, b.1)) }
    }
    #[inline(always)]
    unsafe fn choose(mask: Self::Mask, yes: Self, no: Self) -> Self {
        unsafe { Pair(vbslq_f32(mask.0, yes.0, no.0), vbslq_f32(mask.1, yes.1, no.1)) }
    }
    #[inline(always)]
    unsafe fn index(from: &[u32; MOST]) -> Self::Index {
        let bytes: [u8; 32] = std::array::from_fn(|i| (from[i / 4] * 4) as u8 + (i % 4) as u8);
        unsafe { (vld1q_u8(bytes.as_ptr()), vld1q_u8(bytes.as_ptr().add(16))) }
    }
    #[inline(always)]
    unsafe fn pick(self, from: Self::Index) -> Self {
        unsafe {
            let all = uint8x16x2_t(vreinterpretq_u8_f32(self.0), vreinterpretq_u8_f32(self.1));
            let one = |from| vreinterpretq_f32_u8(vqtbl2q_u8(all, from));
            Pair(one(from.0), one(from.1))
        }
    }
    #[inline(always)]
    unsafe fn interleave(self, b: Self) -> (Self, Self) {
        unsafe {
            let one = |a, b| Pair(vzip1q_f32(a, b), vzip2q_f32(a, b));
            (one(self.0, b.0), one(self.1, b.1))
        }
    }
}

/// Asks for a cache line that will be read soon.
#[inline(always)]
pub(super) fn fetch(p: *const f32) {
    // SAFETY: these instructions only touch the caches, and every CPU of the architecture has them.
    unsafe {
        #[cfg(target_arch = "x86_64")]
        _mm_prefetch::<_MM_HINT_T1>(p.cast());
        #[cfg(target_arch = "aarch64")]
        std::arch::asm!("prfm pldl2keep, [{0}]", in(reg) p, options(nostack, preserves_flags, readonly));
    }
}
