//! What both programs need of the board: a heap, and a way to end.

use core::alloc::{GlobalAlloc, Layout};
use core::panic::PanicInfo;
use core::sync::atomic::{AtomicUsize, Ordering};
use cortex_m_semihosting::{debug, hprintln};
use embedded_alloc::LlffHeap;

#[global_allocator]
static ALLOCATOR: Watched = Watched {
    heap: LlffHeap::empty(),
    peak: AtomicUsize::new(0),
};

/// The heap, and the most that was ever in use.
struct Watched {
    heap: LlffHeap,
    peak: AtomicUsize,
}

// SAFETY: every call goes to the heap as it is.
unsafe impl GlobalAlloc for Watched {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        // SAFETY: the caller's promises are those that the heap asks for.
        let p = unsafe { self.heap.alloc(layout) };
        self.peak.fetch_max(self.heap.used(), Ordering::Relaxed);
        p
    }
    unsafe fn dealloc(&self, p: *mut u8, layout: Layout) {
        // SAFETY: as above.
        unsafe { self.heap.dealloc(p, layout) }
    }
}

/// Gives this memory to the allocator. To be called once, before anything is allocated.
pub fn start_heap(memory: &'static mut [core::mem::MaybeUninit<u8>]) {
    // SAFETY: the memory is borrowed for good.
    unsafe {
        ALLOCATOR
            .heap
            .init(memory.as_mut_ptr() as usize, memory.len())
    }
}

/// Bytes in use now, and at most.
pub fn heap() -> (usize, usize) {
    (
        ALLOCATOR.heap.used(),
        ALLOCATOR.peak.load(Ordering::Relaxed),
    )
}

/// Ends the program, and QEMU with it, with an error unless `good`.
pub fn finish(good: bool) -> ! {
    debug::exit(if good {
        debug::EXIT_SUCCESS
    } else {
        debug::EXIT_FAILURE
    });
    loop {
        cortex_m::asm::wfi();
    }
}

#[panic_handler]
fn panicked(info: &PanicInfo) -> ! {
    hprintln!("{}", info);
    finish(false)
}
