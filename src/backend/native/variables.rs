//! Keeps ROCm from freeing the list of environment variables that other threads are reading.
//!
//! The first call to HIP, or to AMD's OpenCL, adds the four [`VARIABLES`] with `setenv`. Each new name makes
//! glibc move the list and free the old one, and a `getenv` in any other thread, of Rust, a driver or the
//! program, then ends in SIGSEGV. `scripts/hip_env_race.c` shows it without forja. ROCm fixed it after 7.14
//! (<https://github.com/ROCm/rocm-systems/pull/11620>), and glibc in 2.41.
//!
//! With the names already there ROCm changes nothing. They cannot be added with `setenv`, which has the
//! same defect, so forja publishes a longer copy of the list and never frees the one before.

use std::ffi::{CStr, c_char};
use std::sync::Once;
use std::sync::atomic::{AtomicPtr, Ordering};

/// With the values that librocprofiler-register gives them, unless `ROCPROFILER_REGISTER_LOG_LEVEL` says
/// otherwise: its own messages do not read them afterwards.
const VARIABLES: [&CStr; 4] = [
    c"GLOG_minloglevel=1",
    c"GLOG_logtostderr=1",
    c"GLOG_alsologtostderr=0",
    c"GLOG_stderrthreshold=1",
];

unsafe extern "C" {
    static mut environ: *mut *mut c_char;
}

/// To be called before the first function of ROCm.
pub(super) fn settle() {
    static ONCE: Once = Once::new();
    ONCE.call_once(|| {
        // SAFETY: an aligned pointer of the C library, which programs may replace.
        let list = unsafe { AtomicPtr::from_ptr(&raw mut environ) };
        let mut all = Vec::new();
        let mut at = list.load(Ordering::Acquire);
        // SAFETY: the list ends with a null, and only `setenv` frees one, which no thread may be calling.
        unsafe {
            while !at.is_null() && !(*at).is_null() {
                all.push(*at);
                at = at.add(1);
            }
        }
        let name = |text: &CStr| {
            text.to_bytes()
                .split(|&c| c == b'=')
                .next()
                .map(<[u8]>::to_vec)
        };
        // SAFETY: the entries of the list are texts.
        let there: Vec<_> = all
            .iter()
            .map(|&e| name(unsafe { CStr::from_ptr(e) }))
            .collect();
        let missing = VARIABLES.iter().filter(|v| !there.contains(&name(v)));
        all.extend(missing.map(|v| v.as_ptr().cast_mut()));
        if all.len() > there.len() {
            all.push(std::ptr::null_mut());
            list.store(all.leak().as_mut_ptr(), Ordering::Release);
        }
    });
}
