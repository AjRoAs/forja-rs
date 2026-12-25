//! Copies to the host that start before the whole result is there. The logits of a language model take
//! the bus about as long as the GPU takes to compute them, so a large product runs in parts, and each
//! one is copied while the next ones are computed. Only CUDA; the GPUs that HIP was tried on share the
//! memory of the host.

use super::*;
use crate::backend::dynlib::api;
use std::collections::VecDeque;
use std::ffi::{c_int, c_uint, c_void};
use std::sync::atomic::{AtomicBool, Ordering};

/// Bytes from which a result is computed in parts.
pub(super) const LARGE: usize = 512 << 10;
/// With 4 parts 16 texts of Qwen2.5-0.5B were written 2 % slower than with 8, and with 12 no faster than
/// the noise; a text alone gains nothing from 6 on.
pub(super) const PARTS: usize = 8;
/// Memory of the host that the GPU writes to directly: so many slots, of so many bytes. Small ones, so
/// that little is left to copy to its place when the last one arrives.
const SLOTS: usize = 8;
const SLOT: usize = 512 << 10;

/// A matrix of words that several launches in a row computed, some columns each.
pub struct Parts {
    pub rows: usize,
    pub cols: usize,
    /// After which column each part ends, and the mark of its launch.
    pub ends: Vec<(usize, usize)>,
    /// Set when something else uses the buffer, which may then change.
    pub stale: AtomicBool,
}

api!(Calls {
    copy = "cuMemcpy2DAsync_v2": unsafe extern "system" fn(*const Copy2d, *mut c_void) -> c_int,
    wait = "cuStreamWaitEvent": unsafe extern "system" fn(*mut c_void, *mut c_void, c_uint) -> c_int,
    finish = "cuEventSynchronize": unsafe extern "system" fn(*mut c_void) -> c_int,
    host = "cuMemHostAlloc": unsafe extern "system" fn(*mut *mut c_void, usize, c_uint) -> c_int,
    event = "cuEventCreate": unsafe extern "system" fn(*mut *mut c_void, c_uint) -> c_int,
    record = "cuEventRecord": unsafe extern "system" fn(*mut c_void, *mut c_void) -> c_int,
    stream = "cuStreamCreate": unsafe extern "system" fn(*mut *mut c_void, c_uint) -> c_int,
});

/// `CUDA_MEMCPY2D_v2` of cuda.h.
#[repr(C)]
struct Copy2d {
    from_x: usize,
    from_y: usize,
    from_kind: c_uint,
    from_host: usize,
    from: u64,
    from_array: usize,
    from_pitch: usize,
    to_x: usize,
    to_y: usize,
    to_kind: c_uint,
    to_host: usize,
    to: u64,
    to_array: usize,
    to_pitch: usize,
    width: usize,
    height: usize,
}
/// `CU_MEMORYTYPE_HOST` and `CU_MEMORYTYPE_DEVICE`.
const HOST: c_uint = 1;
const DEVICE: c_uint = 2;
/// `CU_STREAM_NON_BLOCKING`: without it a stream waits for all that was launched on the default one.
const APART: c_uint = 1;
/// `CU_EVENT_DISABLE_TIMING`.
const UNTIMED: c_uint = 2;

/// The functions, and what the copies need. The context has to be current in every call.
pub(super) struct Early {
    calls: Calls,
    /// The events of marks that nobody needs.
    marks: Mutex<Vec<usize>>,
    /// The stream, the first slot and an event for each: made by the first copy.
    lane: Mutex<Option<(usize, usize, [usize; SLOTS])>>,
}

/// A copy on its way to a slot: `rows` rows of `width` words from column `col` of row `row`.
struct Piece {
    slot: usize,
    row: usize,
    rows: usize,
    col: usize,
    width: usize,
}

fn check(what: &str, status: c_int) -> Result<()> {
    if status == 0 {
        Ok(())
    } else {
        Err(Error::Device(format!("{what} returned error {status}")))
    }
}

impl Early {
    pub fn open(lib: &'static libloading::Library) -> Option<Early> {
        Some(Early {
            calls: Calls::load(lib).ok()?,
            marks: Default::default(),
            lane: Default::default(),
        })
    }

    fn new_event(&self) -> Result<usize> {
        let mut e = std::ptr::null_mut();
        // SAFETY: a valid out pointer.
        check("making an event", unsafe {
            (self.calls.event)(&mut e, UNTIMED)
        })?;
        Ok(e as usize)
    }

    /// Notes what has been launched so far on the default stream.
    pub fn mark(&self) -> Result<usize> {
        let idle = lock(&self.marks).pop();
        let event = idle.map_or_else(|| self.new_event(), Ok)?;
        // SAFETY: a live event.
        check("recording an event", unsafe {
            (self.calls.record)(event as *mut c_void, std::ptr::null_mut())
        })?;
        Ok(event)
    }

    pub fn forget(&self, parts: &Parts) {
        lock(&self.marks).extend(parts.ends.iter().map(|e| e.1));
    }

    pub fn read(&self, mem: u64, parts: &Parts, data: &mut [u32]) -> Result<()> {
        let mut lane = lock(&self.lane);
        if lane.is_none() {
            let (mut stream, mut slots) = (std::ptr::null_mut(), std::ptr::null_mut());
            // SAFETY: valid out pointers.
            unsafe {
                check("making a stream", (self.calls.stream)(&mut stream, APART))?;
                check(
                    "memory of the host",
                    (self.calls.host)(&mut slots, SLOTS * SLOT, 0),
                )?;
            }
            let mut events = [0; SLOTS];
            for e in &mut events {
                *e = self.new_event()?;
            }
            *lane = Some((stream as usize, slots as usize, events));
        }
        let (stream, slots, events) = lane.expect("made above");
        let mut waiting: VecDeque<Piece> = VecDeque::new();
        let result = self.pieces(mem, parts, data, (stream, slots, events), &mut waiting);
        if result.is_err() {
            // The slots are free again only when nothing writes to them.
            for p in &waiting {
                // SAFETY: a live event.
                unsafe { (self.calls.finish)(events[p.slot] as *mut c_void) };
            }
        }
        result
    }

    fn pieces(
        &self,
        mem: u64,
        parts: &Parts,
        data: &mut [u32],
        (stream, slots, events): (usize, usize, [usize; SLOTS]),
        waiting: &mut VecDeque<Piece>,
    ) -> Result<()> {
        let lane = stream as *mut c_void;
        let mut arrive = |waiting: &mut VecDeque<Piece>| -> Result<()> {
            let Some(p) = waiting.front() else {
                return Ok(());
            };
            // SAFETY: a live event, after which the slot has the words and nobody writes to it.
            let words = unsafe {
                check(
                    "waiting for a copy",
                    (self.calls.finish)(events[p.slot] as *mut c_void),
                )?;
                std::slice::from_raw_parts((slots + p.slot * SLOT) as *const u32, p.rows * p.width)
            };
            for (i, row) in words.chunks_exact(p.width).enumerate() {
                data[(p.row + i) * parts.cols + p.col..][..p.width].copy_from_slice(row);
            }
            waiting.pop_front();
            Ok(())
        };
        let (mut slot, mut start) = (0, 0);
        for &(end, mark) in &parts.ends {
            // SAFETY: live handles.
            check("waiting for a part", unsafe {
                (self.calls.wait)(lane, mark as *mut c_void, 0)
            })?;
            for col in (start..end).step_by(SLOT / 4) {
                let width = (end - col).min(SLOT / 4);
                let together = SLOT / 4 / width;
                for row in (0..parts.rows).step_by(together) {
                    let rows = together.min(parts.rows - row);
                    if waiting.len() == SLOTS {
                        arrive(waiting)?;
                    }
                    let copy = Copy2d {
                        from_x: 4 * col,
                        from_y: row,
                        from_kind: DEVICE,
                        from_host: 0,
                        from: mem,
                        from_array: 0,
                        from_pitch: 4 * parts.cols,
                        to_x: 0,
                        to_y: 0,
                        to_kind: HOST,
                        to_host: slots + slot * SLOT,
                        to: 0,
                        to_array: 0,
                        to_pitch: 4 * width,
                        width: 4 * width,
                        height: rows,
                    };
                    // SAFETY: the columns and rows are inside both buffers, and the slot is free.
                    unsafe {
                        check("copy", (self.calls.copy)(&copy, lane))?;
                        waiting.push_back(Piece {
                            slot,
                            row,
                            rows,
                            col,
                            width,
                        });
                        check(
                            "recording an event",
                            (self.calls.record)(events[slot] as *mut c_void, lane),
                        )?;
                    }
                    slot = (slot + 1) % SLOTS;
                }
            }
            start = end;
        }
        while !waiting.is_empty() {
            arrive(waiting)?;
        }
        Ok(())
    }
}

impl Native {
    /// The buffer of a matrix that [`Driver::mark`] followed part by part.
    pub(super) fn in_parts(
        &self,
        mut buf: NativeBuf,
        rows: usize,
        cols: usize,
        ends: Vec<(usize, usize)>,
    ) -> NativeBuf {
        buf.parts = Some(Box::new(Parts {
            rows,
            cols,
            ends,
            stale: AtomicBool::new(false),
        }));
        buf
    }

    /// Reads a buffer whose parts are still being computed. False if it has to be read whole.
    pub(super) fn read_early(&self, a: &Buf, out: &mut [u32]) -> Result<bool> {
        let Some(buf) = a.downcast_ref::<NativeBuf>() else {
            return Ok(false);
        };
        match &buf.parts {
            Some(p) if !p.stale.load(Ordering::Relaxed) && p.rows * p.cols == out.len() => {
                self.0.driver.read_parts(buf.mem, p, out).map(|()| true)
            }
            _ => Ok(false),
        }
    }
}
