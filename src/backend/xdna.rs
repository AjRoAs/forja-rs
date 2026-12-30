//! AMD XDNA 2 backend: large matrix products run on the NPU, everything else on the CPU.
//!
//! Talks to the in-kernel `amdxdna` driver through its ioctls (`drm/amdxdna_accel.h`), without XRT.
//! The command sequence follows taconite's `direct` module (Apache-2.0), which traced it from XRT.
//!
//! The array program is fixed: `C (f32) = A (bf16) @ B (bf16)` for 512 x 512 blocks on all 32
//! cores. Other sizes are cut into blocks and padded with zeros.

use super::MatMul;
use super::offload::MatMulEngine;
use super::simd::widest_fma;
use crate::rayon::prelude::*;
use std::collections::VecDeque;
use std::fs::File;
use std::io;
use std::os::fd::AsRawFd;
use std::sync::{Arc, Mutex, OnceLock};

const BLOCK: usize = 512;
const IN_BYTES: usize = BLOCK * BLOCK * 2;
const OUT_BYTES: usize = BLOCK * BLOCK * 4;
const COLUMNS: u32 = 8;
const HEAP_BYTES: usize = 64 << 20;
const COMMAND_BYTES: usize = 4096;
/// Commands queued at once: the NPU works while the host collects earlier results.
const IN_FLIGHT: usize = 8;
/// Idle block buffers kept for the next product.
const POOL_BUFFERS: usize = 256;
const TIMEOUT_NS: i64 = 10_000_000_000;

/// Request codes and structures of the kernel ABI.
mod abi {
    pub const CREATE_HWCTX: u32 = 0x40;
    pub const CONFIG_HWCTX: u32 = 0x42;
    pub const CREATE_BO: u32 = 0x43;
    pub const GET_BO_INFO: u32 = 0x44;
    pub const EXEC_CMD: u32 = 0x46;
    pub const GEM_CLOSE: u32 = 0x09;
    pub const SYNCOBJ_TIMELINE_WAIT: u32 = 0xca;

    pub const BO_SHARED: u32 = 1;
    pub const BO_DEV_HEAP: u32 = 2;
    pub const BO_DEV: u32 = 3;
    pub const BO_CMD: u32 = 4;

    #[repr(C)]
    #[derive(Default)]
    pub struct Qos(pub [u32; 6]);

    #[repr(C)]
    #[derive(Default)]
    pub struct CreateHwctx {
        pub ext: u64,
        pub ext_flags: u64,
        pub qos: u64,
        pub umq_bo: u32,
        pub log_bo: u32,
        pub max_opc: u32,
        pub num_tiles: u32,
        pub mem_size: u32,
        pub umq_doorbell: u32,
        pub handle: u32,
        pub syncobj: u32,
    }

    #[repr(C)]
    #[derive(Default)]
    pub struct ConfigHwctx {
        pub handle: u32,
        pub param: u32,
        pub value: u64,
        pub value_size: u32,
        pub pad: u32,
    }

    /// `amdxdna_hwctx_param_config_cu` with one compute unit.
    #[repr(C)]
    #[derive(Default)]
    pub struct ConfigCu {
        pub count: u16,
        pub pad: [u16; 3],
        pub bo: u32,
        pub func: u8,
        pub cu_pad: [u8; 3],
    }

    #[repr(C)]
    #[derive(Default)]
    pub struct CreateBo {
        pub flags: u64,
        pub vaddr: u64,
        pub size: u64,
        pub kind: u32,
        pub handle: u32,
    }

    #[repr(C)]
    #[derive(Default)]
    pub struct BoInfo {
        pub ext: u64,
        pub ext_flags: u64,
        pub handle: u32,
        pub pad: u32,
        pub map_offset: u64,
        pub vaddr: u64,
        pub device_addr: u64,
    }

    #[repr(C)]
    #[derive(Default)]
    pub struct ExecCmd {
        pub ext: u64,
        pub ext_flags: u64,
        pub hwctx: u32,
        pub kind: u32,
        pub commands: u64,
        pub args: u64,
        pub command_count: u32,
        pub arg_count: u32,
        pub seq: u64,
    }

    #[repr(C)]
    #[derive(Default)]
    pub struct TimelineWait {
        pub handles: u64,
        pub points: u64,
        /// Absolute CLOCK_MONOTONIC time.
        pub deadline: i64,
        pub count: u32,
        pub flags: u32,
        pub first: u32,
        pub pad: u32,
        pub deadline_hint: u64,
    }
}

/// Issues `DRM_IOWR(nr, T)`.
fn ioctl<T>(file: &File, what: &str, nr: u32, arg: &mut T) -> io::Result<()> {
    let request = (3u32 << 30) | ((size_of::<T>() as u32) << 16) | ((b'd' as u32) << 8) | nr;
    // SAFETY: `T` is the kernel's layout for `nr`, and pointers inside it are live in every caller.
    if unsafe { libc::ioctl(file.as_raw_fd(), request as _, arg as *mut T) } < 0 {
        let e = io::Error::last_os_error();
        return Err(io::Error::new(e.kind(), format!("{what}: {e}")));
    }
    Ok(())
}

/// Writes back and drops the cache lines of a range: the NPU does not snoop the CPU caches.
fn flush(ptr: *const u8, len: usize) {
    use std::arch::x86_64::{__cpuid_count, _mm_clflush, _mm_mfence};
    static UNORDERED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    // Every CPU with this NPU has `clflushopt`, which does not wait for the line before.
    #[allow(unused_unsafe)]
    let unordered = *UNORDERED.get_or_init(|| unsafe { __cpuid_count(7, 0) }.ebx >> 23 & 1 == 1);
    // SAFETY: callers pass a range inside a live mapping.
    unsafe {
        _mm_mfence();
        for at in (0..len).step_by(64) {
            if unordered {
                std::arch::asm!("clflushopt [{}]", in(reg) ptr.add(at), options(nostack, preserves_flags));
            } else {
                _mm_clflush(ptr.add(at));
            }
        }
        _mm_mfence();
    }
}

fn map(file: &File, addr: *mut u8, len: usize, offset: u64, extra: i32) -> io::Result<*mut u8> {
    let (prot, flags) = (libc::PROT_READ | libc::PROT_WRITE, libc::MAP_SHARED | extra);
    // SAFETY: a new mapping; with MAP_FIXED the caller owns the target range.
    let p = unsafe {
        libc::mmap(
            addr.cast(),
            len,
            prot,
            flags,
            file.as_raw_fd(),
            offset as i64,
        )
    };
    if p == libc::MAP_FAILED {
        Err(io::Error::last_os_error())
    } else {
        Ok(p.cast())
    }
}

fn create_bo(file: &File, kind: u32, size: usize) -> io::Result<abi::BoInfo> {
    let mut bo = abi::CreateBo {
        size: size as u64,
        kind,
        ..Default::default()
    };
    ioctl(file, "CREATE_BO", abi::CREATE_BO, &mut bo)?;
    let mut info = abi::BoInfo {
        handle: bo.handle,
        ..Default::default()
    };
    ioctl(file, "GET_BO_INFO", abi::GET_BO_INFO, &mut info)?;
    Ok(info)
}

/// Memory shared by the host and the NPU, which reaches it at the host's virtual address.
struct Shared {
    file: Arc<File>,
    handle: u32,
    ptr: *mut u8,
    len: usize,
}

// SAFETY: the mapping is plain memory owned by this value.
unsafe impl Send for Shared {}
unsafe impl Sync for Shared {}

impl Shared {
    fn new(file: &Arc<File>, kind: u32, len: usize) -> io::Result<Shared> {
        let info = create_bo(file, kind, len)?;
        let ptr = map(file, std::ptr::null_mut(), len, info.map_offset, 0)?;
        Ok(Shared {
            file: file.clone(),
            handle: info.handle,
            ptr,
            len,
        })
    }

    fn as_mut<T: Copy>(&mut self) -> &mut [T] {
        // SAFETY: page-aligned, `len` bytes, any bit pattern is valid for the u16/u32/f32 used here.
        unsafe { std::slice::from_raw_parts_mut(self.ptr.cast(), self.len / size_of::<T>()) }
    }
}

impl Drop for Shared {
    fn drop(&mut self) {
        // SAFETY: mapped once in `new`. No command uses it: results are awaited before buffers drop.
        unsafe { libc::munmap(self.ptr.cast(), self.len) };
        let _ = ioctl(
            &self.file,
            "GEM_CLOSE",
            abi::GEM_CLOSE,
            &mut [self.handle, 0],
        );
    }
}

/// The address range that holds the heap. A live mapping keeps the file open, and with it the
/// hardware context, of which the NPU has only a few.
struct Heap(*mut libc::c_void);

// SAFETY: only an address, unmapped once.
unsafe impl Send for Heap {}
// SAFETY: as above.
unsafe impl Sync for Heap {}

impl Drop for Heap {
    fn drop(&mut self) {
        // SAFETY: the range reserved in `Array::open`; nothing points into it after opening.
        unsafe { libc::munmap(self.0, 2 * HEAP_BYTES) };
    }
}

/// An opened NPU with the matrix product loaded. Closing the file releases everything else.
struct Array {
    file: Arc<File>,
    _heap: Heap,
    context: u32,
    syncobj: u32,
    insts: (u32, u64, usize),
    inputs: Vec<Shared>,
    outputs: Vec<(Shared, Shared)>,
}

impl Array {
    fn open(node: &str) -> io::Result<Array> {
        let pdi = include_bytes!("../../assets/npu/aie2p_mm512_bf16.pdi");
        let insts = include_bytes!("../../assets/npu/aie2p_mm512_bf16.insts");
        let file = Arc::new(File::options().read(true).write(true).open(node)?);

        // Device buffers are carved out of one heap, whose host address must be aligned to its size.
        let heap = create_bo(&file, abi::BO_DEV_HEAP, HEAP_BYTES)?;
        // SAFETY: reserves address space only; the aligned half is then replaced by the heap.
        let reserve = unsafe {
            let flags = libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_NORESERVE;
            libc::mmap(
                std::ptr::null_mut(),
                2 * HEAP_BYTES,
                libc::PROT_NONE,
                flags,
                -1,
                0,
            )
        };
        if reserve == libc::MAP_FAILED {
            return Err(io::Error::last_os_error());
        }
        let heap_range = Heap(reserve);
        let aligned = (reserve as usize).next_multiple_of(HEAP_BYTES) as *mut u8;
        let host = map(&file, aligned, HEAP_BYTES, heap.map_offset, libc::MAP_FIXED)?;
        let device_bo = |data: &[u8]| -> io::Result<(u32, u64, usize)> {
            let bo = create_bo(&file, abi::BO_DEV, data.len())?;
            // SAFETY: the driver placed `data.len()` bytes for this buffer inside the heap.
            unsafe {
                let dst = host.add((bo.device_addr - heap.device_addr) as usize);
                dst.copy_from_nonoverlapping(data.as_ptr(), data.len());
                flush(dst, data.len());
            }
            Ok((bo.handle, bo.device_addr, data.len()))
        };

        let qos = abi::Qos::default();
        let mut ctx = abi::CreateHwctx {
            qos: &raw const qos as u64,
            max_opc: 2048,
            num_tiles: COLUMNS * 4,
            ..Default::default()
        };
        ioctl(&file, "CREATE_HWCTX", abi::CREATE_HWCTX, &mut ctx)?;
        let mut cu = abi::ConfigCu {
            count: 1,
            bo: device_bo(pdi)?.0,
            ..Default::default()
        };
        let mut config = abi::ConfigHwctx {
            handle: ctx.handle,
            value: &raw mut cu as u64,
            value_size: size_of::<abi::ConfigCu>() as u32,
            ..Default::default()
        };
        ioctl(&file, "CONFIG_HWCTX", abi::CONFIG_HWCTX, &mut config)?;
        let insts = device_bo(insts)?;
        Ok(Array {
            file,
            _heap: heap_range,
            context: ctx.handle,
            syncobj: ctx.syncobj,
            insts,
            inputs: Vec::new(),
            outputs: Vec::new(),
        })
    }

    fn take_inputs(&mut self, count: usize) -> io::Result<Vec<Shared>> {
        let mut bufs = self
            .inputs
            .split_off(self.inputs.len().saturating_sub(count));
        while bufs.len() < count {
            bufs.push(Shared::new(&self.file, abi::BO_SHARED, IN_BYTES)?);
        }
        Ok(bufs)
    }

    /// Queues `c = a @ b` and returns its position on the context's timeline.
    fn submit(&self, a: &Shared, b: &Shared, c: &Shared, command: &mut Shared) -> io::Result<u64> {
        let (insts, insts_addr, insts_len) = self.insts;
        let split = |v: u64| [v as u32, (v >> 32) as u32];
        let mut packet = [0u32; 17];
        // ERT_START_CU, state NEW, 16 payload words; then the CU mask and opcode 3 (run instructions).
        packet[..4].copy_from_slice(&[1 | (16 << 12) | (3 << 28), 1, 3, 0]);
        packet[4..6].copy_from_slice(&split(insts_addr));
        packet[6] = insts_len as u32;
        for (i, buf) in [a, b, c].into_iter().enumerate() {
            packet[7 + 2 * i..9 + 2 * i].copy_from_slice(&split(buf.ptr as u64));
        }
        command.as_mut::<u32>()[..17].copy_from_slice(&packet);
        flush(command.ptr, size_of_val(&packet));
        let mut args = vec![insts, a.handle, b.handle, c.handle];
        args.dedup();
        let mut exec = abi::ExecCmd {
            hwctx: self.context,
            commands: command.handle as u64,
            args: args.as_ptr() as u64,
            command_count: 1,
            arg_count: args.len() as u32,
            ..Default::default()
        };
        ioctl(&self.file, "EXEC_CMD", abi::EXEC_CMD, &mut exec)?;
        Ok(exec.seq)
    }

    fn wait(&self, seq: u64, command: &mut Shared) -> io::Result<()> {
        let mut now = libc::timespec {
            tv_sec: 0,
            tv_nsec: 0,
        };
        // SAFETY: valid clock and pointer.
        unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut now) };
        let mut wait = abi::TimelineWait {
            handles: &raw const self.syncobj as u64,
            points: &raw const seq as u64,
            deadline: now.tv_sec * 1_000_000_000 + now.tv_nsec + TIMEOUT_NS,
            count: 1,
            ..Default::default()
        };
        ioctl(
            &self.file,
            "SYNCOBJ_TIMELINE_WAIT",
            abi::SYNCOBJ_TIMELINE_WAIT,
            &mut wait,
        )?;
        flush(command.ptr, 4);
        // SAFETY: the firmware writes the state into the first word of the mapped packet.
        match unsafe { command.ptr.cast::<u32>().read_volatile() } & 0xf {
            4 => Ok(()),
            state => Err(io::Error::other(format!("command ended in state {state}"))),
        }
    }
}

/// Rounds to nearest, ties to even.
#[inline(always)]
fn to_bf16(x: f32) -> u16 {
    let bits = x.to_bits();
    let rounded = ((bits.wrapping_add(0x7fff + ((bits >> 16) & 1))) >> 16) as u16;
    if x.is_nan() { 0x7fc0 } else { rounded }
}

#[inline(always)]
fn round_all<const FMA: bool>(src: &[f32], dst: &mut [u16]) {
    dst.iter_mut().zip(src).for_each(|(d, &s)| *d = to_bf16(s));
}
widest_fma!(round_line, round_all, (src: &[f32], dst: &mut [u16]));

#[inline(always)]
fn add_all<const FMA: bool>(src: &[f32], dst: &mut [f32]) {
    dst.iter_mut().zip(src).for_each(|(d, &s)| *d += s);
}
widest_fma!(add_line, add_all, (src: &[f32], dst: &mut [f32]));

/// Values the NPU can take after rounding, if any.
trait Element: Copy + Sync {
    fn line(src: &[Self], dst: &mut [u16]);
}
impl Element for f32 {
    fn line(src: &[f32], dst: &mut [u16]) {
        round_line(src, dst);
    }
}
impl Element for half::bf16 {
    fn line(src: &[half::bf16], dst: &mut [u16]) {
        dst[..src.len()].copy_from_slice(bytemuck::cast_slice(src));
    }
}

/// One line of a block in host memory, before it goes to the NPU's.
#[derive(Clone, Copy)]
#[repr(align(64))]
struct Line([u16; BLOCK]);

impl Line {
    /// Writes it past the caches, where the NPU looks for it.
    fn store(&self, dst: &mut [u16]) {
        use std::arch::x86_64::{__m128i, _mm_load_si128, _mm_stream_si128};
        assert!(dst.len() == BLOCK && dst.as_ptr().cast::<__m128i>().is_aligned());
        let (from, to) = (self.0.as_ptr().cast::<__m128i>(), dst.as_mut_ptr().cast::<__m128i>());
        for i in 0..BLOCK / 8 {
            // SAFETY: both have `BLOCK` values and are aligned; every x86-64 has SSE2.
            unsafe { _mm_stream_si128(to.add(i), _mm_load_si128(from.add(i))) };
        }
    }
}

/// Copies a `rows x cols` block of a matrix into a padded bf16 block. Its lines are `stride` apart, or its
/// columns if it is `transposed`.
fn pack<T: Element>(dst: &mut Shared, src: &[T], rows: usize, cols: usize, stride: usize, transposed: bool) {
    /// Lines made at once from a transposed matrix, whose values lie together down a column.
    const TILE: usize = 32;
    let mut lines = [Line([0; BLOCK]); TILE];
    for (t, out) in dst.as_mut::<u16>().chunks_mut(TILE * BLOCK).enumerate() {
        let from = t * TILE;
        let count = rows.saturating_sub(from).min(TILE);
        if transposed && count > 0 {
            let mut down = [0u16; TILE];
            for c in 0..cols {
                T::line(&src[c * stride + from..][..count], &mut down);
                for (line, &v) in lines.iter_mut().zip(&down[..count]) {
                    line.0[c] = v;
                }
            }
        } else {
            for (r, line) in lines[..count].iter_mut().enumerate() {
                T::line(&src[(from + r) * stride..][..cols], &mut line.0);
            }
        }
        // What is left of the last lines was used by the tile before.
        lines[count..].iter_mut().for_each(|l| l.0.fill(0));
        lines.iter().zip(out.chunks_mut(BLOCK)).for_each(|(l, out)| l.store(out));
    }
    // SAFETY: orders the stores above before the command that reads them.
    unsafe { std::arch::x86_64::_mm_sfence() };
}

/// The neural processor of a Ryzen AI, for products of `BF16` matrices.
pub struct Xdna(Mutex<Array>);

impl Xdna {
    /// Opens the device file `node`, such as `/dev/accel/accel0`.
    pub fn open(node: &str) -> io::Result<Xdna> {
        Ok(Xdna(Mutex::new(Array::open(node)?)))
    }

    fn run<T: Target>(&self, a: &[impl Element], b: &[impl Element], d: MatMul, out: &mut [T]) -> io::Result<()> {
        let MatMul {
            m, k, n, ta, tb, ..
        } = d;
        // Between the lines of a matrix, or between its columns if it is transposed.
        let (a_step, b_step) = (if ta { m } else { k }, if tb { k } else { n });
        let start = |line: usize, col: usize, step: usize, transposed: bool| match transposed {
            true => col * BLOCK * step + line * BLOCK,
            false => line * BLOCK * step + col * BLOCK,
        };
        let (ms, ks, ns) = (m.div_ceil(BLOCK), k.div_ceil(BLOCK), n.div_ceil(BLOCK));
        let size = |i: usize, total: usize| (total - i * BLOCK).min(BLOCK);
        // Results that are added up at once.
        let group = ks.min(T::GROUP);

        let mut array = self.0.lock().unwrap_or_else(|e| e.into_inner());
        while array.outputs.len() < IN_FLIGHT + group {
            let c = Shared::new(&array.file, abi::BO_SHARED, OUT_BYTES)?;
            let command = Shared::new(&array.file, abi::BO_CMD, COMMAND_BYTES)?;
            array.outputs.push((c, command));
        }
        let mut idle = std::mem::take(&mut array.outputs);
        let mut empty = array.take_inputs(ks * (ms + ns))?.into_iter();
        // Blocks of the first matrix by row and then of the second by column, once they are packed.
        let blocks: Vec<OnceLock<Shared>> = (0..empty.len()).map(|_| OnceLock::new()).collect();
        let array = &mut *array;
        let result = rayon::scope(|scope| {
            // In the order in which the products need them, while the NPU does the first ones.
            let firsts = (0..ns).flat_map(|j| (0..ks).map(move |l| (ms + j, l)));
            let mut order: Vec<(usize, usize)> = (0..ks).map(|l| (0, l)).chain(firsts).collect();
            order.extend((1..ms).flat_map(|i| (0..ks).map(move |l| (i, l))));
            for (row, l) in order {
                let (mut buf, to) = (empty.next().expect("a buffer for each block"), &blocks[row * ks + l]);
                scope.spawn(move |_| {
                    if row < ms {
                        pack(&mut buf, &a[start(row, l, a_step, ta)..], size(row, m), size(l, k), a_step, ta);
                    } else {
                        let j = row - ms;
                        pack(&mut buf, &b[start(l, j, b_step, tb)..], size(l, k), size(j, n), b_step, tb);
                    }
                    let _ = to.set(buf);
                });
            }
            let packed = |at: usize| loop {
                match blocks[at].get() {
                    Some(b) => break b,
                    // Packs one meanwhile, if there is any left.
                    None => drop(rayon::yield_now()),
                }
            };

            let mut running: VecDeque<(u64, Shared, Shared)> = VecDeque::new();
            let mut done: Vec<(Shared, Shared)> = Vec::new();
            let job = |t: usize| (t / ks / ns, t / ks % ns, t % ks);
            let (jobs, mut asked, mut ended) = (ms * ns * ks, 0, 0);
            let failed = loop {
                if asked < jobs && running.len() < IN_FLIGHT && !idle.is_empty() {
                    let (i, j, l) = job(asked);
                    let (x, y) = (packed(i * ks + l), packed((ms + j) * ks + l));
                    let (mut c, mut command) = idle.pop().expect("there is one");
                    // Needed although the host never writes here: without it the first line of the block
                    // sometimes keeps old values when products run back to back.
                    let lines: &[f32] = c.as_mut();
                    lines
                        .par_chunks(ROWS * BLOCK)
                        .for_each(|part| flush(part.as_ptr().cast(), size_of_val(part)));
                    match array.submit(x, y, &c, &mut command) {
                        Ok(seq) => running.push_back((seq, c, command)),
                        Err(e) => break Some(e),
                    }
                    asked += 1;
                    continue;
                }
                let Some((seq, c, mut command)) = running.pop_front() else {
                    break None;
                };
                if let Err(e) = array.wait(seq, &mut command) {
                    running.push_front((seq, c, command));
                    break Some(e);
                }
                done.push((c, command));
                let (i, j, l) = job(ended);
                ended += 1;
                if done.len() < group && l + 1 < ks {
                    continue;
                }
                let first = l + 1 == done.len();
                let sources: Vec<&[f32]> = done.iter_mut().map(|(c, _)| &*c.as_mut::<f32>()).collect();
                let lines = out[i * BLOCK * n..].par_chunks_mut(ROWS * n);
                lines.take(size(i, m).div_ceil(ROWS)).enumerate().for_each(|(t, lines)| {
                    let mut sum = [0.0f32; BLOCK];
                    // Each task drops the stale cache lines of its own rows, then adds them up.
                    for src in &sources {
                        flush(src[t * ROWS * BLOCK..].as_ptr().cast(), ROWS * BLOCK * size_of::<f32>());
                    }
                    for (r, line) in lines.chunks_mut(n).enumerate() {
                        let line = &mut line[j * BLOCK..][..size(j, n)];
                        let row = |src: &'_ [f32]| -> *const f32 { src[(t * ROWS + r) * BLOCK..][..BLOCK].as_ptr() };
                        // SAFETY: the slice above has a whole line.
                        let row = |s: usize| unsafe { std::slice::from_raw_parts(row(sources[s]), line.len()) };
                        let sum = &mut sum[..line.len()];
                        let from = if first {
                            sum.copy_from_slice(row(0));
                            1
                        } else {
                            T::read(line, sum);
                            0
                        };
                        (from..sources.len()).for_each(|s| add_line(row(s), sum));
                        T::write(sum, line);
                    }
                });
                idle.append(&mut done);
            };
            // The NPU may still write to the buffers of a failure, so they must never be freed.
            if failed.is_some() {
                std::mem::forget((running, done));
            }
            failed
        });
        let used = blocks.into_iter().filter_map(OnceLock::into_inner);
        if let Some(e) = result {
            used.for_each(std::mem::forget);
            return Err(e);
        }
        array.outputs = idle;
        array.inputs.extend(used);
        array.inputs.truncate(POOL_BUFFERS);
        Ok(())
    }
}

/// Rows of a result handled by one task.
const ROWS: usize = 32;

/// What the sums are stored as.
trait Target: Copy + Send + Sync {
    /// Blocks added up before they are stored.
    const GROUP: usize;
    /// What is stored, to go on adding.
    fn read(from: &[Self], sum: &mut [f32]);
    fn write(sum: &[f32], to: &mut [Self]);
}
impl Target for f32 {
    const GROUP: usize = 8;
    fn read(from: &[f32], sum: &mut [f32]) {
        sum.copy_from_slice(from);
    }
    fn write(sum: &[f32], to: &mut [f32]) {
        to.copy_from_slice(sum);
    }
}
impl Target for half::bf16 {
    /// All of them: a sum is rounded only once.
    const GROUP: usize = usize::MAX;
    fn read(_: &[half::bf16], _: &mut [f32]) {
        unreachable!("every sum is whole")
    }
    fn write(sum: &[f32], to: &mut [half::bf16]) {
        round_line(sum, bytemuck::cast_slice_mut(to));
    }
}

impl MatMulEngine for Xdna {
    fn name(&self) -> String {
        "AMD XDNA 2 NPU".into()
    }
    /// Measured on a Ryzen AI (Strix): against 10 Zen 5 cores the NPU loses with one block, ties
    /// with two and wins from four up, as long as padding is under a third of the work.
    fn accepts(&self, d: &MatMul) -> bool {
        let blocks = d.m.div_ceil(BLOCK) * d.k.div_ceil(BLOCK) * d.n.div_ceil(BLOCK);
        blocks >= 4 && d.m * d.k * d.n * 10 >= blocks * BLOCK.pow(3) * 7
    }
    fn product(&self, a: &[f32], b: &[f32], d: MatMul, out: &mut [f32]) -> crate::Result<()> {
        self.run(a, b, d, out).map_err(crate::Error::Io)
    }
    fn product_bf16(
        &self,
        a: &[f32],
        b: &[half::bf16],
        d: MatMul,
        out: &mut [f32],
    ) -> Option<crate::Result<()>> {
        Some(self.run(a, b, d, out).map_err(crate::Error::Io))
    }
    fn product_all_bf16(
        &self,
        a: &[half::bf16],
        b: &[half::bf16],
        d: MatMul,
        out: &mut [half::bf16],
    ) -> Option<crate::Result<()>> {
        /// The blocks of a sum wait for the last one.
        const LONGEST: usize = 32;
        (d.k <= LONGEST * BLOCK).then(|| self.run(a, b, d, out).map_err(crate::Error::Io))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn abi_matches_the_kernel_header() {
        assert_eq!(size_of::<abi::CreateHwctx>(), 56);
        assert_eq!(size_of::<abi::ConfigHwctx>(), 24);
        assert_eq!(size_of::<abi::ConfigCu>(), 16);
        assert_eq!(size_of::<abi::CreateBo>(), 32);
        assert_eq!(size_of::<abi::BoInfo>(), 48);
        assert_eq!(size_of::<abi::ExecCmd>(), 56);
        assert_eq!(size_of::<abi::TimelineWait>(), 48);
    }

    #[test]
    fn bf16_rounding_matches_half() {
        let mut rng = crate::Rng::new(9);
        let special = [
            0.0,
            -0.0,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::MAX,
            1.0 + 1.0 / 256.0,
            1.0 + 3.0 / 256.0,
        ];
        for x in special
            .into_iter()
            .chain((0..100_000).map(|_| f32::from_bits(rng.next_u64() as u32)))
        {
            if !x.is_nan() {
                assert_eq!(to_bf16(x), half::bf16::from_f32(x).to_bits(), "{x:e}");
            }
        }
        assert!(half::bf16::from_bits(to_bf16(f32::NAN)).is_nan());
    }

    /// The first supported NPU, or nothing on machines without one.
    fn npu() -> Option<Xdna> {
        let npu = crate::backend::npu::detect()
            .into_iter()
            .find(|n| n.is_xdna2());
        if npu.is_none() {
            eprintln!("skipped: no XDNA 2 NPU");
        }
        npu.map(|n| Xdna::open(&n.node).unwrap())
    }

    #[test]
    fn dropping_releases_the_hardware_context() {
        for _ in 0..40 {
            if npu().is_none() {
                return;
            }
        }
    }
}
