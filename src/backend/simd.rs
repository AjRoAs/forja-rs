//! Loops compiled for several instruction sets, of which the running CPU picks one.

/// `$name(args)` runs `$f` compiled for the widest registers of this CPU. `$f` is always inlined and
/// takes whether there is a fused multiply-add as a constant.
macro_rules! widest_fma {
    ($vis:vis $name:ident, $f:ident, ($($a:ident: $t:ty),*)) => {
        #[allow(clippy::too_many_arguments)]
        $vis fn $name($($a: $t),*) {
            #[cfg(target_arch = "x86_64")]
            {
                #[target_feature(enable = "avx512f")]
                #[allow(clippy::too_many_arguments)]
                fn wide($($a: $t),*) {
                    $f::<true>($($a),*)
                }
                #[target_feature(enable = "avx2,fma")]
                #[allow(clippy::too_many_arguments)]
                fn narrow($($a: $t),*) {
                    $f::<true>($($a),*)
                }
                if is_x86_feature_detected!("avx512f") {
                    // SAFETY: the CPU has the instruction set.
                    return unsafe { wide($($a),*) };
                }
                if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
                    // SAFETY: as above.
                    return unsafe { narrow($($a),*) };
                }
            }
            $f::<{ cfg!(target_arch = "aarch64") }>($($a),*)
        }
    };
}
pub(crate) use widest_fma;
