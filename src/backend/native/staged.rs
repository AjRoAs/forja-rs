//! Copies to the GPU of what comes in pieces, such as the weights in a file, through memory of the
//! host that the GPU reads directly. While it copies some of them the next ones are written there, and
//! the data exists once: through [`Backend::upload`](crate::backend::Backend::upload) a model was
//! copied four times, always to memory that the system had to clear first. Only CUDA.

use super::*;
use crate::backend::dynlib::api;
use std::ffi::{c_int, c_uint, c_void};

/// So many pieces on their way, of so many bytes.
const SLOTS: usize = 4;
const SLOT: usize = 8 << 20;
/// `CU_EVENT_DISABLE_TIMING`.
const UNTIMED: c_uint = 2;

api!(Calls {
    host = "cuMemHostAlloc": unsafe extern "system" fn(*mut *mut c_void, usize, c_uint) -> c_int,
    copy = "cuMemcpyHtoDAsync_v2": unsafe extern "system" fn(u64, *const c_void, usize, *mut c_void) -> c_int,
    event = "cuEventCreate": unsafe extern "system" fn(*mut *mut c_void, c_uint) -> c_int,
    record = "cuEventRecord": unsafe extern "system" fn(*mut c_void, *mut c_void) -> c_int,
    finish = "cuEventSynchronize": unsafe extern "system" fn(*mut c_void) -> c_int,
});

/// The functions and the slots. The context has to be current in every call.
pub(super) struct Staged {
    calls: Calls,
    /// The first slot and an event for each, which is reached when the slot is free again.
    slots: Mutex<Option<(usize, [usize; SLOTS])>>,
}

fn check(what: &str, status: c_int) -> Result<()> {
    if status == 0 {
        Ok(())
    } else {
        Err(Error::Device(format!("{what} returned error {status}")))
    }
}

impl Staged {
    pub fn open(lib: &'static libloading::Library) -> Option<Staged> {
        Some(Staged {
            calls: Calls::load(lib).ok()?,
            slots: Default::default(),
        })
    }

    fn slots(&self) -> Result<(usize, [usize; SLOTS])> {
        let mut first = std::ptr::null_mut();
        // SAFETY: valid out pointers, here and below.
        check("memory of the host", unsafe {
            (self.calls.host)(&mut first, SLOTS * SLOT, 0)
        })?;
        let mut events = [0; SLOTS];
        for e in &mut events {
            let mut event = std::ptr::null_mut();
            check("making an event", unsafe {
                (self.calls.event)(&mut event, UNTIMED)
            })?;
            *e = event as usize;
        }
        Ok((first as usize, events))
    }

    /// Writes `bytes` bytes to `mem`, in the order of the default stream. `fill` gets where each piece
    /// starts and the place for it.
    pub fn write(
        &self,
        mem: u64,
        bytes: usize,
        fill: &mut dyn FnMut(usize, &mut [u8]) -> Result<()>,
    ) -> Result<()> {
        let mut kept = lock(&self.slots);
        if kept.is_none() {
            *kept = Some(self.slots()?);
        }
        let (first, events) = kept.expect("made above");
        for (i, start) in (0..bytes).step_by(SLOT).enumerate() {
            let len = SLOT.min(bytes - start);
            let (place, event) = (
                (first + i % SLOTS * SLOT) as *mut u8,
                events[i % SLOTS] as *mut c_void,
            );
            // SAFETY: after its event, reached at once if nothing was copied from it, nobody reads the slot,
            // and the lock keeps other threads from it. The memory was given and its bytes are initialized
            // below before anybody reads them; the buffer has room for all.
            unsafe {
                check("waiting for a copy", (self.calls.finish)(event))?;
                fill(start, std::slice::from_raw_parts_mut(place, len))?;
                check(
                    "copy",
                    (self.calls.copy)(
                        mem + start as u64,
                        place as *const c_void,
                        len,
                        std::ptr::null_mut(),
                    ),
                )?;
                check(
                    "recording an event",
                    (self.calls.record)(event, std::ptr::null_mut()),
                )?;
            }
        }
        Ok(())
    }
}
