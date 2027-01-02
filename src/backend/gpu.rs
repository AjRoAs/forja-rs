//! GPU backend over wgpu: Vulkan, Metal, DX12 and the browser's WebGPU with one set of WGSL kernels.
//!
//! Dispatches are queued and submitted in groups. Released buffers go back to a pool and may be
//! reused while earlier dispatches are still queued: every write happens in queue order, so the
//! earlier reader always runs first. Host data therefore always gets a new buffer.
//!
//! In a browser nothing may block: opening a device takes a future, only `download_async` reads
//! results, errors are kept until then, and buffers are destroyed by hand, so that their memory
//! does not wait for the garbage collector.

mod dense;
mod fused;
mod halves;

use dense::{Of, in_fours, lane, lanes, packed, shape_of};
use super::cache::Entry;
use super::elements::{Minifloat, Special};
use super::*;
use crate::Error;
use crate::failure::{fail, lock};
use crate::profile::{Clock, Mark, Span, address, mark};
use std::borrow::Cow;
use std::collections::{HashMap, VecDeque};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

mod aggregate;
mod conv;
mod layers;
mod long;
mod recurrent;
mod recurrent_tiles;
mod recurrent_units;
mod recurrent_whole;
mod patches;
mod product;
mod resample;
mod softmax;
mod spots;
mod tiles;
mod tiled;
mod turned;
mod units;
#[cfg(not(target_arch = "wasm32"))]
mod upload;
mod vector;
mod windows;
#[cfg_attr(not(any(target_os = "linux", target_os = "windows")), path = "gpu/direct_off.rs")]
mod direct;
mod few;
mod flexible;
mod implicit;
mod inside;
mod pixels;
mod rough;
mod packed;
mod order;
mod factor;
mod groups;
mod packed_units;
mod pairs;
mod norms;
mod flags;
#[cfg(windows)]
mod strict;

const GROUP: usize = 64;
const MAX_GROUPS: usize = 65535;
/// Invocations from which a kernel is sent at once to a GPU that has nothing to do. It works while the
/// program records the next ones; a smaller one would end before.
const LARGE: usize = 1 << 20;
/// Size of the workgroups of kernels that only write. With 64 an RTX 5060 Ti takes 0.19 ms to fill 2^24
/// words, because it cannot start groups fast enough; with 128, the 0.16 that its memory takes. A
/// Radeon 880M does not mind.
const WIDE_GROUP: usize = 128;
/// How long a wait for the GPU looks for its end before it sleeps. Waking up takes about 0.1 ms, a
/// quarter of what an operation on 2^24 numbers takes on an RTX 5060 Ti and little of anything
/// longer than this.
const SPIN: std::time::Duration = std::time::Duration::from_millis(5);
const MAX_IN_FLIGHT: usize = 8;
/// Bytes of buffers given up between waits for the GPU. One lives on until the work queued on it
/// ends, while others are made in its place.
const MAX_DYING: u64 = 512 << 20;
const PARAM_CACHE: usize = 4096;
/// Every buffer has a multiple of this many bytes. wgpu places buffers one behind the other in the memory it asks for, at
/// multiples of 16 bytes, so one of 48 bytes would move all that follow off the lines of the cache: an RTX 5060 Ti then
/// takes 3 to 15 % longer to multiply matrices. See also [`Gpu::storage`].
const WHOLE_BYTES: u64 = 256;
/// Largest buffer for reading results back that is kept between reads.
const STAGING_BYTES: u64 = 16 << 20;
/// Bytes uploaded between waits for their staging copies to be freed. On a GPU that shares the
/// memory of the host those compete for its fast heap with the weights of a model being loaded.
const UPLOAD_BYTES: u64 = 32 << 20;
/// Queries per head from which attention goes through matrix products.
const MANY_QUERIES: usize = 32;
/// The scores of attention that are worked out at once when all of them do not fit in a buffer.
const SCORES: usize = 1 << 26;
const WEB: bool = cfg!(target_arch = "wasm32");
/// Kernels timed before their times are read, which waits for the GPU.
const PENDING: usize = 1 << 14;

/// How a [`Gpu`] works, for [`Gpu::from_wgpu`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Options {
    /// Kernels sent to the GPU at a time. Fewer start it earlier; more cost the CPU less.
    pub batch: usize,
    /// Idle bytes kept for reuse, or as many as the results have taken at once if that is more,
    /// except in browsers. 0 keeps none.
    pub idle_bytes: u64,
    /// Keeps compiled kernels on disk: see [`crate::backend::cache`]. Only on Vulkan.
    pub cache: bool,
}

impl Default for Options {
    fn default() -> Options {
        Options {
            batch: 16,
            idle_bytes: 512 << 20,
            cache: true,
        }
    }
}

struct Pool<B> {
    free: HashMap<u64, Vec<B>>,
    bytes: u64,
    /// See [`Options::idle_bytes`].
    keep: u64,
    used: u64,
    peak: u64,
    limit: Option<u64>,
    /// Bytes of reusable buffers in use, which leaves out weights, and the most there have been.
    lent: u64,
    most: u64,
    /// Bytes given up since the last wait: the work in flight may still hold them.
    dying: u64,
    /// Browser only: released buffers, to destroy once the work queued on them is submitted.
    retired: Vec<B>,
    groups: groups::Groups,
}

// Derived, it would ask for `B: Default`.
impl<B> Default for Pool<B> {
    fn default() -> Self {
        Pool {
            free: HashMap::new(),
            bytes: 0,
            keep: 0,
            used: 0,
            peak: 0,
            limit: None,
            lent: 0,
            most: 0,
            dying: 0,
            retired: Vec::new(),
            groups: Default::default(),
        }
    }
}

impl<B> Pool<B> {
    fn take(&mut self, size: u64) -> Option<B> {
        let buf = self.free.get_mut(&size)?.pop()?;
        self.bytes -= size;
        self.used += size;
        self.peak = self.peak.max(self.used);
        self.lend(size);
        Some(buf)
    }
    /// Notes a reusable buffer in use, old or new.
    fn lend(&mut self, size: u64) {
        self.lent += size;
        self.most = self.most.max(self.lent);
    }
    /// Takes back a reusable buffer. When there are too many, gives up all the others, since most
    /// are of sizes that are not asked for any more. A browser gives up the new one instead: it
    /// cannot wait until the memory of many is free.
    fn give_back(&mut self, size: u64, buf: B) {
        self.lent -= size;
        if WEB {
            if self.bytes + size > self.keep {
                return self.retired.push(buf);
            }
        } else {
            let room = if self.keep == 0 { 0 } else { self.keep.max(self.most) };
            if self.bytes + size > room {
                self.clear();
            }
            if size > room {
                self.groups.clear();
                self.dying += size;
                return;
            }
        }
        self.bytes += size;
        self.free.entry(size).or_default().push(buf);
    }
    /// Whether to wait for the GPU before making a buffer, so that those given up are freed. A
    /// browser cannot.
    fn must_wait(&mut self) -> bool {
        !WEB && self.dying > MAX_DYING && std::mem::take(&mut self.dying) > 0
    }
    /// Lets go of the idle buffers.
    fn clear(&mut self) {
        self.groups.clear();
        self.dying += self.bytes;
        self.bytes = 0;
        let idle = self.free.drain().flat_map(|(_, b)| b);
        if WEB { self.retired.extend(idle) } else { idle.for_each(drop) }
    }
    /// Notes `size` more bytes in use, unless they exceed the limit, for which idle ones count too.
    fn reserve(&mut self, size: u64) -> Result<()> {
        if let Some(limit) = self.limit {
            if self.used + self.bytes + size > limit {
                self.clear();
            }
            if self.used + size > limit {
                return Err(Error::OutOfMemory(format!(
                    "{size} bytes more than the {} in use are over the limit of Device::limit_memory",
                    self.used
                )));
            }
        }
        self.used += size;
        self.peak = self.peak.max(self.used);
        Ok(())
    }
}

struct GpuBuf {
    buf: Option<wgpu::Buffer>,
    pool: Arc<Mutex<Pool<wgpu::Buffer>>>,
    /// False for buffers of arbitrary size.
    reusable: bool,
    /// What [`packed_units`] knows of the weights it holds, with their type and the length of a row.
    scales: std::sync::OnceLock<(DType, usize, Buf)>,
    packed_tiles: std::sync::OnceLock<packed_units::WeightTiles>,
}

impl Drop for GpuBuf {
    fn drop(&mut self) {
        let Some(buf) = self.buf.take() else { return };
        let mut pool = lock(&self.pool);
        pool.used -= buf.size();
        if self.reusable {
            pool.give_back(buf.size(), buf);
        } else if WEB {
            pool.retired.push(buf);
        } else {
            pool.groups.forget(&buf);
        }
    }
}

/// A compiled kernel, for the encoder of wgpu or for [`direct`].
#[derive(Clone)]
enum Compiled {
    Wgpu(wgpu::ComputePipeline),
    Direct(Arc<direct::Program>),
}

/// A kernel with its buffers.
enum Ready {
    Wgpu {
        pipeline: wgpu::ComputePipeline,
        group: wgpu::BindGroup,
        /// Where its parameters begin, if the buffer has those of several.
        offset: Option<u32>,
    },
    Direct(direct::Launch),
}

struct Dispatch {
    what: Ready,
    size: [u32; 3],
    /// For whom to time it, and its name.
    mark: Option<(Mark, String)>,
}

/// Kernels submitted with timestamps, start and end of each. Those without a mark are nobody's.
struct Timed {
    kernels: Vec<Option<(Mark, String)>>,
    ticks: Ticks,
}

enum Ticks {
    Wgpu(wgpu::Buffer),
    Direct(direct::Queries),
}

/// One compiled kernel and its file. All in one cache of Vulkan would be one file, of which a new
/// kernel writes everything again.
struct Kept {
    cache: wgpu::PipelineCache,
    entry: Entry,
    /// Bytes that the file had, if it was there.
    known: Option<usize>,
}

impl Kept {
    fn open(device: &wgpu::Device, entry: Entry) -> Kept {
        let data = entry.load();
        let desc = wgpu::PipelineCacheDescriptor {
            label: Some("forja"),
            data: data.as_deref(),
            fallback: true,
        };
        // SAFETY: the data came from `get_data` on this card and driver, and its hash is right.
        let cache = unsafe { device.create_pipeline_cache(&desc) };
        Kept { cache, entry, known: data.map(|d| d.len()) }
    }

    /// Puts the kernel on disk once it is compiled, if it was not there. One that the driver did not
    /// recognize, as after a change of wgpu, comes on top of what the file had. Mesa gives a few bytes
    /// more or less each time.
    fn store(self) {
        const SAME: usize = 256;
        let is_new = |d: &Vec<u8>| self.known.is_none_or(|k| d.len() > k + SAME);
        if let Some(data) = self.cache.get_data().filter(is_new) {
            self.entry.store(data);
        }
    }
}

#[derive(Default)]
struct State {
    pipelines: HashMap<String, Compiled>,
    params: HashMap<Vec<u32>, wgpu::Buffer>,
    queued: Vec<Dispatch>,
    in_flight: VecDeque<wgpu::SubmissionIndex>,
    watchers: usize,
    timed: Vec<Timed>,
    spans: Vec<Span>,
    /// Ticks at the first timestamp of the running profiles.
    origin: Option<u64>,
}

/// A GPU through wgpu: Vulkan, Metal, DX12 or the browser's WebGPU. Its kernels are in WGSL.
pub struct Gpu {
    /// Remaining bytes for optional copies of quantized weights on Vulkan.
    packed_budget: Arc<AtomicU64>,
    name: String,
    integrated: bool,
    /// Kernels are compiled in `strict.rs`.
    #[cfg(windows)]
    strict: bool,
    /// The adapter computes on the CPU.
    software: bool,
    /// Whether groups have as many registers as the cards of NVIDIA.
    roomy: bool,
    /// Whether recurrent layers take the kernels of [`recurrent_whole`] and [`recurrent_tiles`]: on the cards where they
    /// have been timed, of NVIDIA and AMD.
    sequences: bool,
    /// See [`order::takes_turns`] and [`order::fits`].
    turns: bool,
    orders: bool,
    /// See [`factor::fits`].
    factors: bool,
    factor_layout: std::sync::OnceLock<wgpu::BindGroupLayout>,
    /// What launches the kernels instead of the encoder of wgpu, where it can.
    direct: Option<direct::Direct>,
    device: wgpu::Device,
    queue: wgpu::Queue,
    max_bytes: u64,
    batch: usize,
    /// Nanoseconds per tick of the timestamps, if there are any.
    tick: Option<f32>,
    /// The card and its driver, if compiled kernels are kept on disk.
    compiled: Option<[String; 3]>,
    pool: Arc<Mutex<Pool<wgpu::Buffer>>>,
    state: Mutex<State>,
    staging: Mutex<Option<wgpu::Buffer>>,
    uploaded: AtomicU64,
    #[cfg(not(target_arch = "wasm32"))]
    stages: Mutex<upload::Stages>,
    /// Browser only: the first error since the device was opened.
    #[cfg_attr(not(target_arch = "wasm32"), allow(dead_code))]
    error: Arc<Mutex<Option<String>>>,
    /// The grids of the IQ formats, made for the first one used.
    grids: std::sync::OnceLock<wgpu::Buffer>,
    words: Words,
    /// What multiplies matrices in half precision, if anything does.
    units: Option<units::Units>,
    /// The products that the driver spreads over a group by itself.
    flexible: flexible::Flexible,
    /// Whether large products of `F32` matrices go there too.
    tf32: AtomicBool,
}

/// Times that a device is opened if it is lost at once. With the driver 595.112.07 of NVIDIA that happened to 4 of
/// 3780, with nothing sent to it: see `scripts/vulkan_open_race.c`.
const OPENINGS: usize = 3;

fn instance() -> wgpu::Instance {
    let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
    desc.backends = wgpu::Backends::PRIMARY;
    // That of `strict.rs`, so that a `dxcompiler.dll` in the path does not change what the kernels may use.
    desc.backend_options.dx12.shader_compiler = wgpu::Dx12Compiler::Fxc;
    wgpu::Instance::new(desc)
}

#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn adapters() -> Vec<wgpu::Adapter> {
    let mut out = pollster::block_on(instance().enumerate_adapters(wgpu::Backends::PRIMARY));
    // Windows gives the cards in another order once a program has loaded CUDA or OpenCL, and an id has to be the same
    // card before and after. Not every driver tells its PCI address: those that do not are last.
    if cfg!(windows) {
        out.sort_by_cached_key(|a| {
            let a = a.get_info();
            let pci = crate::hardware::pci_address(&a.device_pci_bus_id);
            (a.backend != wgpu::Backend::Vulkan, pci.is_none(), pci, a.name)
        });
    }
    out
}

/// The one adapter a browser offers, if any.
#[cfg(target_arch = "wasm32")]
pub(crate) async fn web_adapter() -> Option<wgpu::Adapter> {
    let options = wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        ..Default::default()
    };
    instance().request_adapter(&options).await.ok()
}

/// Browsers hide the model.
pub(crate) fn adapter_name(info: &wgpu::AdapterInfo) -> String {
    let name = if info.name.is_empty() { "GPU" } else { &info.name };
    format!("{name} ({:?})", info.backend)
}

/// The words of a mapped buffer.
fn read(staging: &wgpu::Buffer, words: usize) -> Result<Vec<u32>> {
    let view = staging.get_mapped_range(..words as u64 * 4);
    let view = view.map_err(|e| Error::Device(format!("GPU readback failed: {e}")))?;
    // The mapping has no alignment guarantee, so copy bytes.
    let mut out = vec![0u32; words];
    bytemuck::cast_slice_mut::<u32, u8>(&mut out).copy_from_slice(&view);
    Ok(out)
}

/// Resolves when a buffer is mapped, with whether that worked.
#[cfg(target_arch = "wasm32")]
#[derive(Clone, Default)]
struct Mapped(Arc<Mutex<(Option<bool>, Option<std::task::Waker>)>>);

#[cfg(target_arch = "wasm32")]
impl Mapped {
    fn set(&self, ok: bool) {
        let mut state = self.0.lock().unwrap();
        state.0 = Some(ok);
        let waker = state.1.take();
        drop(state);
        if let Some(w) = waker {
            w.wake();
        }
    }
}

#[cfg(target_arch = "wasm32")]
impl Future for Mapped {
    type Output = bool;
    fn poll(self: std::pin::Pin<&mut Self>, cx: &mut std::task::Context<'_>) -> std::task::Poll<bool> {
        let mut state = self.0.lock().unwrap();
        if let Some(ok) = state.0 {
            return std::task::Poll::Ready(ok);
        }
        state.1 = Some(cx.waker().clone());
        std::task::Poll::Pending
    }
}

fn raw(b: &Buf) -> &wgpu::Buffer {
    b.downcast_ref::<GpuBuf>()
        .expect("buffer does not belong to a GPU backend")
        .buf
        .as_ref()
        .unwrap()
}

/// Whether nobody else holds `dst`, which is about to change.
fn owned(dst: &mut Buf) -> bool {
    let Some(buf) = Arc::get_mut(dst) else { return false };
    if let Some(buf) = buf.downcast_mut::<GpuBuf>() {
        buf.scales.take();
    }
    true
}

/// Shader prologue. `p[0]` is the invocation count of a full X row and `p[1]` the output length.
fn header(out: &str, inputs: &[(&str, &str)]) -> String {
    let mut s = format!(
        "@group(0) @binding(0) var<storage, read_write> o: array<{out}>;\n\
         @group(0) @binding(1) var<storage, read> p: array<u32>;\n",
    );
    for (i, (name, ty)) in inputs.iter().enumerate() {
        s += &format!(
            "@group(0) @binding({}) var<storage, read> {name}: array<{ty}>;\n",
            i + 2
        );
    }
    s
}

fn elementwise(out: &str, inputs: &[(&str, &str)], body: &str) -> String {
    elementwise_in(GROUP, out, inputs, body)
}

/// [`elementwise`] in workgroups of another size, for a dispatch of [`grid_in`].
fn elementwise_in(group: usize, out: &str, inputs: &[(&str, &str)], body: &str) -> String {
    format!(
        "{}@compute @workgroup_size({group})\n\
         fn main(@builtin(global_invocation_id) g: vec3<u32>) {{\n\
         let i = g.x + g.y * p[0];\n{LEAVE}{body}\n}}",
        header(out, inputs)
    )
}

/// What an item of [`elementwise_in`] without an element does.
const LEAVE: &str = " if (i >= p[1]) { return; }\n";

/// WGSL has no `erf` or `erfc`: the formulas of `cpu_curve.rs`.
fn erf_wgsl() -> String {
    let horner = |c: &[f32], v: &str| {
        c.iter()
            .fold("0.0".to_string(), |acc, k| format!("({acc}) * {v} + {k:?}"))
    };
    format!(
        "fn erfc_pos(z: f32) -> f32 {{ let t = 1.0 / (1.0 + 0.5 * z);\n\
         return t * exp({} - z * z); }}\n\
         fn erf(x: f32) -> f32 {{ let z = abs(x); if (z < 0.5) {{ let x2 = x * x;\n\
         return x * (({}) * x2 + {:?}); }}\n\
         return sign(x) * (1.0 - erfc_pos(z)); }}\n\
         fn erfc(x: f32) -> f32 {{ if (x >= 0.0) {{ return erfc_pos(x); }} return 2.0 - erfc_pos(-x); }}",
        horner(&cpu::ERFC, "t"),
        horner(&cpu::ERF_SMALL, "x2"),
        std::f32::consts::FRAC_2_SQRT_PI
    )
}

/// C's `powf` for WGSL, whose `pow` is undefined for negative bases. The NaN is made from `y`
/// because Chrome rejects a constant one.
const POW_FN: &str = "fn pw(x: f32, y: f32) -> f32 {\n\
    if (x >= 0.0) { return select(pow(x, y), 1.0, y == 0.0); }\n\
    if (y != floor(y)) { return bitcast<f32>(bitcast<u32>(y) | 0x7fc00000u); }\n\
    let r = pow(-x, y);\n\
    return select(r, -r, floor(y * 0.5) * 2.0 != y);\n}\n";

/// Drivers may assume that there is no NaN, so it is looked for in the bits.
const NAN_FN: &str = "fn is_nan(x: f32) -> bool { return (bitcast<u32>(x) & 0x7fffffffu) > 0x7f800000u; }
fn mx(x: f32, y: f32) -> f32 { return select(y, x, is_nan(x) || (!is_nan(y) && x > y)); }
fn mn(x: f32, y: f32) -> f32 { return select(y, x, is_nan(x) || (!is_nan(y) && x < y)); }
";

/// WGSL only promises 4096 ulp for its own `atan2`. This is Cephes' `atanf`, good to about 2.
const ATAN2_FN: &str = "fn angle(y: f32, x: f32) -> f32 {
    let by = bitcast<u32>(y); let bx = bitcast<u32>(x);
    let ay = by & 0x7fffffffu; let ax = bx & 0x7fffffffu;
    let hi = max(ax, ay); let lo = min(ax, ay);
    if (hi > 0x7f800000u) { return bitcast<f32>(hi | 0x7fc00000u); }
    var t = bitcast<f32>(lo) / bitcast<f32>(hi);
    if (lo == 0u) { t = 0.0; }
    if (lo == 0x7f800000u) { t = 1.0; }
    var r = 0.0;
    if (t > 0.41421357) { t = (t - 1.0) / (t + 1.0); r = 0.78539816; }
    let z = t * t;
    r += (((0.0805374449538 * z - 0.138776856032) * z + 0.199777106478) * z - 0.333329491539) * z * t + t;
    if (ay > ax) { r = 1.57079633 - r; }
    if ((bx >> 31u) != 0u) { r = 3.14159265 - r; }
    return bitcast<f32>(bitcast<u32>(r) | (by & 0x80000000u));
}
";

/// Long division on the bits, exact: WGSL's `%` loses the remainder of a large quotient.
const REM_FN: &str = "fn rem(x: f32, y: f32) -> f32 {
    let sign = bitcast<u32>(x) & 0x80000000u;
    let a = bitcast<u32>(x) & 0x7fffffffu; let b = bitcast<u32>(y) & 0x7fffffffu;
    if (b == 0u || a >= 0x7f800000u || b > 0x7f800000u) { return bitcast<f32>(a | 0x7fc00000u); }
    if (a < b) { return x; }
    var ea = i32(a >> 23u); var eb = i32(b >> 23u);
    var m = a & 0x7fffffu; var n = b & 0x7fffffu;
    if (ea > 0) { m |= 0x800000u; } else { ea = 1; }
    if (eb > 0) { n |= 0x800000u; } else { eb = 1; }
    while (n < 0x800000u) { n <<= 1u; eb--; }
    while (m < 0x800000u) { m <<= 1u; ea--; }
    for (; ea > eb; ea--) { if (m >= n) { m -= n; } m <<= 1u; }
    if (m >= n) { m -= n; }
    if (m == 0u) { return bitcast<f32>(sign); }
    while (m < 0x800000u) { m <<= 1u; ea--; }
    if (ea > 0) { m = (m & 0x7fffffu) | (u32(ea) << 23u); } else { m >>= u32(1 - ea); }
    return bitcast<f32>(m | sign);
}
";

const POW_INT_FN: &str = "fn pwi(x: i32, y: i32) -> i32 {
    if (y < 0) { return select(select(0, 1 - 2 * (y & 1), x == -1), 1, x == 1); }
    var r = 1; var b = x;
    for (var e = y; e > 0; e >>= 1u) { if ((e & 1) != 0) { r *= b; } b *= b; }
    return r;
}
";

/// Division rounded to nearest, or nearly: `/` may be 2.5 units off, which moves the ties of a
/// quantization. The remainder corrects it unless it is zero (a `-0` quotient would lose its
/// sign), infinite or NaN. The correction has to be an `fma`: Mesa turns `q + r / y` into
/// `(x + r) / y`, where `r` is lost.
const DIV_FN: &str = "fn dv(x: f32, y: f32) -> f32 {\n\
    let q = x / y;\n\
    let r = fma(-q, y, x);\n\
    let m = bitcast<u32>(r) & 0x7fffffffu;\n\
    return select(q, fma(r, 1.0 / y, q), m - 1u < 0x7f7fffffu);\n}\n";

/// [`DIV_FN`] where an `fma` rounds twice: the remainder is computed with integers. It is less than a few
/// times `y`, so what does not fit in 32 bits does not matter.
const DIV_WHOLE_FN: &str = "fn dv(x: f32, y: f32) -> f32 {
    let q = x / y;
    let bx = bitcast<u32>(x); let by = bitcast<u32>(y); var bq = bitcast<u32>(q);
    let ex = (bx >> 23u) & 255u; let ey = (by >> 23u) & 255u; let eq = (bq >> 23u) & 255u;
    if (ex == 0u || ex == 255u || ey == 0u || ey == 255u || eq < 2u || eq > 253u) { return q; }
    let my = i32((by & 0x7fffffu) | 0x800000u);
    for (var i = 0; i < 2; i++) {
        let shift = ex + 150u - ((bq >> 23u) & 255u) - ey;
        if (shift < 22u || shift > 25u) { return q; }
        let mq = (bq & 0x7fffffu) | 0x800000u;
        let r = bitcast<i32>((((bx & 0x7fffffu) | 0x800000u) << shift) - mq * u32(my));
        // Under a power of two, numbers are twice as close.
        if (2 * r > my) { bq++; } else if (select(2, 4, mq == 0x800000u) * r < -my) { bq--; } else { break; }
    }
    return bitcast<f32>(bq);
}
";

/// `log` may be 2^-21 off between 0.5 and 2, all of the result near 1. There this is the series of
/// `2 atanh((x - 1) / (x + 1))`, whose first missing term is under 2^-26 of the result.
pub(super) const LN_FN: &str = "fn ln(x: f32) -> f32 {\n\
    if (x < 0.5 || x > 2.0) { return log(x); }\n\
    let t = (x - 1.0) / (x + 1.0);\n\
    let z = t * t;\n\
    let s = ((((((z / 15.0 + 1.0 / 13.0) * z + 1.0 / 11.0) * z + 1.0 / 9.0) * z + 1.0 / 7.0) * z \
             + 0.2) * z + 1.0 / 3.0) * z;\n\
    return 2.0 * (t + t * s);\n}\n";

/// `tanh` may be computed from exponentials, 1e-7 off, which is all of a small result. Up to 0.4 this
/// is its series, whose first missing term is under 2^-23 of the result. Farther out `x` is clamped:
/// some drivers overflow those exponentials.
const TANH_FN: &str = "fn th(x: f32) -> f32 {\n\
    if (abs(x) > 0.4) { return tanh(clamp(x, -15.0, 15.0)); }\n\
    let z = x * x;\n\
    let s = ((((-1382.0 / 155925.0 * z + 62.0 / 2835.0) * z - 17.0 / 315.0) * z + 2.0 / 15.0) * z \
             - 1.0 / 3.0) * z;\n\
    return x + x * s;\n}\n";
/// `th` of four values at once. One by one, each with its condition, they were a quarter of a small GRU.
const TANH4_FN: &str = "fn th4(x: vec4<f32>) -> vec4<f32> {\n\
    let z = x * x;\n\
    let s = ((((-1382.0 / 155925.0 * z + 62.0 / 2835.0) * z - 17.0 / 315.0) * z + 2.0 / 15.0) * z \
             - 1.0 / 3.0) * z;\n\
    let far = tanh(clamp(x, vec4<f32>(-15.0), vec4<f32>(15.0)));\n\
    return select(x + x * s, far, abs(x) > vec4<f32>(0.4));\n}\n";

/// The positive part, which keeps a NaN: `max` may drop it.
const RELU_FN: &str = "fn rl(x: f32) -> f32 {\n\
    let nan = (bitcast<u32>(x) & 0x7fffffffu) > 0x7f800000u;\n\
    return select(0.0, x, nan || x > 0.0);\n}\n";

/// Its name in kernels and its value for `x` and the constant `c`.
fn unary_formula(op: Unary) -> (&'static str, &'static str) {
    match op {
        Unary::Neg => ("neg", "-x"),
        Unary::Exp => ("exp", "exp(x)"),
        Unary::Ln => ("ln", "ln(x)"),
        Unary::Sqrt => ("sqrt", "sqrt(x)"),
        Unary::Abs => ("abs", "abs(x)"),
        Unary::Tanh => ("tanh", "th(x)"),
        Unary::Sigmoid => ("sigmoid", "1.0 / (1.0 + exp(-x))"),
        Unary::Relu => ("relu", "rl(x)"),
        Unary::Step => ("step", "select(0.0, 1.0, x > 0.0)"),
        Unary::Gelu => ("gelu", "0.5 * x * (1.0 + gt(x))"),
        Unary::GeluGrad => (
            "gelu_grad",
            "0.5 * (1.0 + gt(x)) + 0.5 * x * (1.0 - gt(x) * gt(x)) * GA * (1.0 + 3.0 * GB * x * x)",
        ),
        Unary::AddScalar(_) => ("adds", "x + c"),
        Unary::MulScalar(_) => ("muls", "x * c"),
        Unary::PowScalar(_) => ("pows", "pw(x, c)"),
        Unary::Sin => ("sin", "sin(x)"),
        Unary::Cos => ("cos", "cos(x)"),
        Unary::Erf => ("erf", "erf(x)"),
        Unary::Erfc => ("erfc", "erfc(x)"),
        Unary::Floor => ("floor", "floor(x)"),
    }
}

/// The functions that [`unary_formula`] calls.
fn unary_helpers() -> String {
    format!(
        "const GA = {:?};\nconst GB = {:?};\n\
         fn gt(x: f32) -> f32 {{ return tanh(clamp(GA * (x + GB * x * x * x), -15.0, 15.0)); }}\n{POW_FN}{LN_FN}{TANH_FN}{RELU_FN}{}\n",
        cpu::GELU_A,
        cpu::GELU_B,
        erf_wgsl(),
    )
}

/// The functions that [`curve::WGSL_FN`] calls, and itself.
pub(crate) fn curve_helpers() -> [String; 5] {
    [unary_helpers(), ATAN2_FN.into(), DIV_FN.into(), REM_FN.into(), curve::WGSL_FN.into()]
}

const MODULO_FN: &str = "
fn modulo(x: i32, y: i32) -> i32 {
    if (y == 0 || y == -1) { return 0; }
    let r = x % y;
    return select(r, r + y, r != 0 && (r < 0) != (y < 0));
}
";

/// Its name in kernels, its value for `x` and `y` as a number of type `ty`, also from the
/// comparisons, and the functions that this calls.
fn binary_formula(ty: DType, op: Binary) -> (String, String, &'static str) {
    let float = ty == DType::F32;
    let (name, expr) = match op {
        Binary::Add => ("add", "x + y"),
        Binary::Sub => ("sub", "x - y"),
        Binary::Mul => ("mul", "x * y"),
        Binary::Div if float => ("div", "dv(x, y)"),
        Binary::Div => ("div", "x / y"),
        Binary::Eq => ("eq", "x == y"),
        Binary::Lt => ("lt", "x < y"),
        Binary::Le => ("le", "x <= y"),
        Binary::Max => ("max", if float { "mx(x, y)" } else { "max(x, y)" }),
        Binary::Min => ("min", if float { "mn(x, y)" } else { "min(x, y)" }),
        Binary::Pow => ("pow", if float { "pw(x, y)" } else { "pwi(x, y)" }),
        Binary::Keep => ("keep", ""),
        Binary::Atan2 => ("atan2", "angle(x, y)"),
        Binary::Rem => ("rem", if float { "rem(x, y)" } else { "select(x % y, 0, y == 0 || y == -1)" }),
        Binary::And => ("and", "x & y"),
        Binary::Or => ("or", "x | y"),
        Binary::Xor => ("xor", "x ^ y"),
        Binary::Shl => ("shl", "select(0, x << (u32(y) & 31u), u32(y) < 32u)"),
        Binary::Shr => ("shr", "x >> min(u32(y), 31u)"),
        Binary::Quotient => ("quotient", "select(x / y, 0, y == 0)"),
        Binary::Modulo => ("modulo", "modulo(x, y)"),
    };
    let functions = match op {
        Binary::Pow if float => POW_FN,
        Binary::Pow => POW_INT_FN,
        Binary::Div if float => DIV_FN,
        Binary::Max | Binary::Min if float => NAN_FN,
        Binary::Atan2 => ATAN2_FN,
        Binary::Rem if float => REM_FN,
        Binary::Modulo => MODULO_FN,
        _ => "",
    };
    let ty = wgsl(ty);
    let expr = match op {
        Binary::Keep => format!("select({ty}(0), x, y != {ty}(0))"),
        _ => format!("{ty}({expr})"),
    };
    (format!("{name}_{ty}"), expr, functions)
}

/// `w[i]` as an integer. The conversion of WGSL clamps to the largest `f32` that fits, not to the
/// largest `i32`.
const TO_INT: &str = "select(i32(w[i]), 2147483647, w[i] >= 2147483648.0)";

/// Whether a kernel takes long enough to be sent at once: see [`LARGE`].
fn is_large(key: &str, size: [u32; 3]) -> bool {
    // A group that scans or sorts goes through many more elements than one with an element per item.
    let each = match key {
        k if k.starts_with(order::ORDER) => order::ELEMENTS,
        // Groups of 256 items, with four words for each.
        k if k.starts_with("custom_flag_") => 1024,
        // A group goes through a whole sequence: a few of them take about 0.1 ms.
        k if k.starts_with(recurrent_whole::WHOLE) => LARGE,
        k if k.starts_with(conv::IN_PLACE) || k.starts_with(inside::INSIDE) => conv::PRODUCTS,
        _ => GROUP,
    };
    size.iter().map(|&n| n as usize).product::<usize>() * each >= LARGE
}

fn grid(len: usize) -> [u32; 3] {
    grid_in(GROUP, len)
}

fn grid_in(group: usize, len: usize) -> [u32; 3] {
    let groups = len.div_ceil(group).max(1);
    // Rows as equal as they can be: a second one for the last group alone would start as many again
    // for nothing, which took a third of the time of a sum of 2^24 elements.
    let y = groups.div_ceil(MAX_GROUPS);
    let x = groups.div_ceil(y);
    assert!(
        y <= MAX_GROUPS,
        "tensor of {len} elements is too large for one dispatch"
    );
    [x as u32, y as u32, 1]
}

impl Gpu {
    fn grids(&self) -> &wgpu::Buffer {
        self.grids.get_or_init(|| {
            let pairs = crate::quant::LEVELS.as_chunks::<2>().0.iter();
            let words: Vec<u32> = pairs.map(|&[a, b]| a as u32 | (b as u32) << 16).collect();
            self.host_buffer(bytemuck::cast_slice(&words)).unwrap_or_else(|e| fail(e))
        })
    }

    pub(crate) async fn open(adapter: &wgpu::Adapter) -> Result<Gpu> {
        let info = adapter.get_info();
        let name = adapter_name(&info);
        let units = units::Units::of(adapter);
        let mut desc = wgpu::DeviceDescriptor {
            label: Some("forja"),
            required_limits: adapter.limits(),
            required_features: adapter.features() & Gpu::FEATURES,
            ..Default::default()
        };
        if units.is_some() {
            desc.required_features |= units::Units::FEATURES;
            // SAFETY: an acknowledgement that wgpu may have bugs there. The tests check the results
            // of `units.rs`, whose shaders only touch tiles inside their buffers.
            desc.experimental_features = unsafe { wgpu::ExperimentalFeatures::enabled() };
        }
        // Without matrix units, none in `flexible.rs` either.
        if let Some(direct::Opened { device, queue, flexible, direct }) = direct::open(adapter, &desc, units.is_some()) {
            return Ok(Gpu { units, flexible, direct, ..Gpu::from_wgpu(&info, device, queue, Options::default()) });
        }
        if cfg!(windows) && info.backend == wgpu::Backend::Dx12 {
            desc.required_features |= adapter.features() & wgpu::Features::PASSTHROUGH_SHADERS;
            // SAFETY: an acknowledgement that wgpu does not check those shaders. naga does, in `strict.rs`.
            desc.experimental_features = unsafe { wgpu::ExperimentalFeatures::enabled() };
        }
        let mut tries = 0;
        let (device, queue) = loop {
            tries += 1;
            match adapter.request_device(&desc).await {
                Ok(opened) => break opened,
                // wgpu has no other way to tell.
                Err(e) if tries < OPENINGS && e.to_string().contains("lost") => {}
                Err(e) => return Err(Error::Device(format!("{name}: {e}"))),
            }
        };
        Ok(Gpu { units, ..Gpu::from_wgpu(&info, device, queue, Options::default()) })
    }

    /// What forja uses of a device if it has it: timestamps, for [`crate::profile`], compiled
    /// kernels that can be saved, and what the factorization of a large matrix needs.
    pub const FEATURES: wgpu::Features = wgpu::Features::TIMESTAMP_QUERY
        .union(wgpu::Features::PIPELINE_CACHE)
        .union(factor::FEATURES);

    /// Computes on a device that the program has opened with [`forja::wgpu`](crate::wgpu), to share
    /// buffers with its own shaders: see [`Tensor::wgpu_buffer`](crate::Tensor::wgpu_buffer). Pass
    /// the result to [`Device::external`](crate::Device::external).
    ///
    /// Ask for [`Gpu::FEATURES`], as far as the adapter has them, and for its highest limits:
    /// tensors cannot be larger than a storage buffer of the device, and kernels bind up to 8.
    /// forja submits its work to `queue` on its own; [`Device::flush`](crate::Device::flush) sends
    /// what is left before the program submits work that reads a tensor.
    pub fn from_wgpu(info: &wgpu::AdapterInfo, device: wgpu::Device, queue: wgpu::Queue, options: Options) -> Gpu {
        let (name, limits) = (adapter_name(info), device.limits());
        let error: Arc<Mutex<Option<String>>> = Default::default();
        if WEB {
            // Elsewhere wgpu panics in the call that fails. A browser reports it later.
            let first = error.clone();
            device.on_uncaptured_error(Arc::new(move |e: wgpu::Error| {
                first.lock().unwrap().get_or_insert_with(|| e.to_string());
            }));
        }
        let has = |f| device.features().contains(f);
        // llvmpipe has nothing to give.
        let keeps = options.cache && info.device_type != wgpu::DeviceType::Cpu;
        let strict = cfg!(windows) && info.backend == wgpu::Backend::Dx12 && has(wgpu::Features::PASSTHROUGH_SHADERS);
        let compiled = (keeps && (strict || has(wgpu::Features::PIPELINE_CACHE))).then(|| {
            let card = format!("{:x}:{:x} {}", info.vendor, info.device, info.name);
            [card, info.driver.clone(), info.driver_info.clone()]
        });
        let pool = Pool {
            keep: options.idle_bytes,
            ..Pool::default()
        };
        Gpu {
            name,
            packed_budget: Arc::new(AtomicU64::new(packed_units::budget())),
            integrated: info.device_type == wgpu::DeviceType::IntegratedGpu,
            software: info.device_type == wgpu::DeviceType::Cpu,
            roomy: info.vendor == 0x10de && info.backend == wgpu::Backend::Vulkan,
            sequences: matches!(info.vendor, 0x10de | 0x1002) && info.backend == wgpu::Backend::Vulkan,
            turns: order::takes_turns(info),
            orders: order::fits(&limits),
            factors: factor::fits(info, &device),
            #[cfg(windows)]
            strict,
            factor_layout: Default::default(),
            tick: has(wgpu::Features::TIMESTAMP_QUERY).then(|| queue.get_timestamp_period()),
            compiled,
            batch: options.batch.max(1),
            max_bytes: limits
                .max_storage_buffer_binding_size
                .min(limits.max_buffer_size),
            direct: None,
            device,
            queue,
            pool: Arc::new(Mutex::new(pool)),
            state: Default::default(),
            staging: Default::default(),
            uploaded: Default::default(),
            #[cfg(not(target_arch = "wasm32"))]
            stages: Default::default(),
            error,
            grids: Default::default(),
            words: Default::default(),
            units: None,
            flexible: Default::default(),
            tf32: Default::default(),
        }
    }

    /// A buffer, or [`Error::OutOfMemory`]. Browsers only tell in the next read.
    fn create(&self, desc: &wgpu::BufferDescriptor) -> Result<wgpu::Buffer> {
        if desc.size > self.max_bytes {
            return Err(Error::OutOfMemory(format!(
                "{} bytes exceed the {} byte buffer limit of {}",
                desc.size, self.max_bytes, self.name
            )));
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            let scope = self.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
            let buf = self.device.create_buffer(desc);
            if pollster::block_on(scope.pop()).is_some() {
                return Err(Error::OutOfMemory(format!("no room for {} bytes on {}", desc.size, self.name)));
            }
            Ok(buf)
        }
        #[cfg(target_arch = "wasm32")]
        Ok(self.device.create_buffer(desc))
    }

    /// Gives idle buffers back to the driver, once the GPU has finished with them.
    fn release(&self) -> Result<()> {
        Gpu::flush(self, &mut lock(&self.state), None);
        lock(&self.pool).clear();
        self.wait()
    }

    /// Waits for everything submitted.
    fn wait(&self) -> Result<()> {
        if WEB {
            return Err(Error::Device("a browser cannot wait for the GPU".into()));
        }
        if let Some(d) = &self.direct {
            d.wait()?;
            if !d.take_uploaded() {
                return Ok(());
            }
        }
        // Waking up from a sleep takes longer than many kernels, so it looks for a while first.
        let start = std::time::Instant::now();
        while start.elapsed() < SPIN {
            match self.device.poll(wgpu::PollType::Poll) {
                Ok(status) if !status.is_queue_empty() => std::hint::spin_loop(),
                _ => break,
            }
        }
        // Also at the end of the work, because this is what tells that the device was lost.
        let done = self.device.poll(wgpu::PollType::wait_indefinitely());
        done.map(drop).map_err(|e| Error::Device(format!("{}: {e}", self.name)))
    }

    fn alloc(&self, len: usize) -> GpuBuf {
        let bytes = (len as u64 * 4).max(4);
        let size = self.whole(size_class(bytes));
        let size = size.min(self.max_bytes / 4 * 4).max(bytes);
        let (reused, wait) = {
            let mut pool = lock(&self.pool);
            let buf = pool.take(size);
            let wait = buf.is_none() && pool.must_wait();
            (buf, wait)
        };
        if wait {
            Gpu::flush(self, &mut lock(&self.state), None);
            self.wait().unwrap_or_else(|e| fail(e));
        }
        let buf = reused.unwrap_or_else(|| {
            let desc = wgpu::BufferDescriptor {
                label: None,
                size,
                usage: self.storage(),
                mapped_at_creation: false,
            };
            let buf = self.reserved(size, || {
                self.create(&desc).or_else(|e| {
                    // Give idle buffers back before giving up.
                    self.release().and_then(|()| self.create(&desc)).map_err(|_| e)
                })
            });
            let buf = buf.unwrap_or_else(|e| fail(e));
            lock(&self.pool).lend(size);
            buf
        });
        GpuBuf {
            buf: Some(buf),
            pool: self.pool.clone(),
            reusable: true,
            scales: Default::default(),
            packed_tiles: Default::default(),
        }
    }

    /// How buffers with tensors are used. The driver of NVIDIA wants those that may be uniforms at multiples of 64 bytes,
    /// a line of the cache. Without that the first ones follow a buffer of 32 bytes that wgpu makes for itself.
    fn storage(&self) -> wgpu::BufferUsages {
        let used = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC;
        if self.roomy { used | wgpu::BufferUsages::UNIFORM } else { used }
    }

    /// `bytes` up to [`WHOLE_BYTES`], if a buffer can be that large.
    fn whole(&self, bytes: u64) -> u64 {
        let whole = bytes.next_multiple_of(WHOLE_BYTES);
        if whole > self.max_bytes { bytes } else { whole }
    }

    /// Runs `make` for a buffer of `size` bytes that count as used if it works.
    fn reserved(&self, size: u64, make: impl FnOnce() -> Result<wgpu::Buffer>) -> Result<wgpu::Buffer> {
        lock(&self.pool).reserve(size)?;
        make().inspect_err(|_| lock(&self.pool).used -= size)
    }

    /// Host data in a buffer that lasts as long as the handle.
    fn host(&self, bytes: &[u8]) -> GpuBuf {
        let size = self.whole((bytes.len() as u64).max(4));
        let make = || {
            self.host_buffer(bytes)
                .or_else(|e| self.release().and_then(|()| self.host_buffer(bytes)).map_err(|_| e))
        };
        GpuBuf {
            buf: Some(self.reserved(size, make).unwrap_or_else(|e| fail(e))),
            pool: self.pool.clone(),
            reusable: false,
            scales: Default::default(),
            packed_tiles: Default::default(),
        }
    }

    /// A buffer with these bytes, which are a whole number of words.
    fn host_buffer(&self, bytes: &[u8]) -> Result<wgpu::Buffer> {
        #[cfg(not(target_arch = "wasm32"))]
        if bytes.len() >= upload::LARGE_UPLOAD || self.direct.is_some() && bytes.len() > direct::INLINE {
            return self.upload_in_parts(bytes);
        }
        self.host_buffer_for(self.storage(), bytes)
    }

    fn host_buffer_for(&self, usage: wgpu::BufferUsages, bytes: &[u8]) -> Result<wgpu::Buffer> {
        let bytes = if bytes.is_empty() { &[0; 4] } else { bytes };
        if let Some(d) = &self.direct {
            let buf = self.create(&wgpu::BufferDescriptor {
                label: None,
                size: self.whole(bytes.len() as u64),
                usage: usage | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })?;
            d.fill(&buf, bytes);
            return Ok(buf);
        }
        let buf = self.create(&wgpu::BufferDescriptor {
            label: None,
            size: self.whole(bytes.len() as u64),
            usage,
            mapped_at_creation: true,
        })?;
        let mut to = buf.get_mapped_range_mut(..bytes.len() as u64).map_err(|e| Error::Device(e.to_string()))?;
        to.copy_from_slice(bytes);
        drop(to);
        buf.unmap();
        Ok(buf)
    }

    /// Where the driver's code of a kernel is kept, if it is.
    fn entry(&self, parts: &[&str]) -> Option<Entry> {
        let [card, driver, version] = self.compiled.as_ref()?;
        Some(Entry::new("wgpu", &[&[card.as_str(), driver, version], parts].concat()))
    }

    fn pipeline(&self, key: &str, mut source: String) -> Compiled {
        // An `fma` may round twice there.
        if self.software || self.name.ends_with("(Dx12)") {
            source = source.replace(DIV_FN, DIV_WHOLE_FN);
            for (from, to) in [curve::REST_OF_EXP, curve::REST_OF_TANH] {
                source = source.replace(from, to);
            }
        }
        let whole = key.strip_prefix("shader_").is_some_and(super::sequences::unchecked);
        let trusted = [product::PRODUCT, long::LONG, implicit::IMPLICIT, recurrent_whole::WHOLE, recurrent_tiles::STEPS, tiles::TILES, conv::IN_PLACE, inside::INSIDE, packed_units::UNITS];
        let own = trusted.iter().any(|&start| key.starts_with(start)) || whole;
        let factor = key.starts_with(factor::FACTOR);
        // Its groups write all of their memory before they read it, and `pays` keeps it inside the matrices.
        let own = own || key.strip_prefix("custom_") == Some(small_product::NAME);
        let zeroed = !factor && !key.starts_with(order::ORDER) && !own;
        let options = format!("{} {zeroed}", own || factor);
        if let Some(d) = &self.direct {
            let entry = self.entry(&["direct", &options, &source]);
            return Compiled::Direct(d.wgsl(&source, !(own || factor), zeroed, entry));
        }
        #[cfg(windows)]
        if self.strict {
            let entry = self.entry(&["strict", &options, &source]);
            // See `factor::layout`.
            let moving = factor.then_some(4);
            return Compiled::Wgpu(strict::pipeline(&self.device, key, &source, [!(own || factor), zeroed], moving, entry));
        }
        let kept = self.entry(&[&options, &source]).map(|e| Kept::open(&self.device, e));
        let desc = wgpu::ShaderModuleDescriptor {
            label: Some(key),
            source: wgpu::ShaderSource::Wgsl(Cow::Owned(source)),
        };
        let module = if own || factor {
            let checks = wgpu::ShaderRuntimeChecks::unchecked();
            // SAFETY: see `PRODUCT`, `FACTOR` and `sequences::unchecked`.
            unsafe { self.device.create_shader_module_trusted(desc, checks) }
        } else {
            self.device.create_shader_module(desc)
        };
        let layout = factor.then(|| {
            self.device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(key),
                bind_group_layouts: &[Some(self.factor_layout())],
                immediate_size: 0,
            })
        });
        let pipeline = self.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(key),
            layout: layout.as_ref(),
            module: &module,
            entry_point: Some("main"),
            compilation_options: wgpu::PipelineCompilationOptions {
                zero_initialize_workgroup_memory: zeroed,
                ..Default::default()
            },
            cache: kept.as_ref().map(|k| &k.cache),
        });
        if let Some(kept) = kept {
            kept.store();
        }
        Compiled::Wgpu(pipeline)
    }

    fn run(
        &self,
        key: &str,
        source: impl FnOnce() -> String,
        inputs: &[&wgpu::Buffer],
        params: Vec<u32>,
        out_len: usize,
        size: [u32; 3],
    ) -> Buf {
        let out = self.alloc(out_len);
        self.run_into(key, source, out.buf.as_ref().unwrap(), inputs, params, size);
        Arc::new(out)
    }

    /// [`Gpu::run`] over a buffer that exists.
    fn run_into(
        &self,
        key: &str,
        source: impl FnOnce() -> String,
        out: &wgpu::Buffer,
        inputs: &[&wgpu::Buffer],
        params: Vec<u32>,
        size: [u32; 3],
    ) {
        let mut st = lock(&self.state);
        let pipeline = self.pipeline_for(&mut st, key, source);
        let pbuf = match st.params.get(&params) {
            Some(b) => b.clone(),
            None => {
                let b = self.host_buffer(bytemuck::cast_slice(&params)).unwrap_or_else(|e| fail(e));
                if st.params.len() >= PARAM_CACHE {
                    let old = std::mem::take(&mut st.params);
                    let mut pool = lock(&self.pool);
                    pool.groups.clear();
                    if WEB {
                        pool.retired.extend(old.into_values());
                    }
                }
                st.params.insert(params, b.clone());
                b
            }
        };
        let bufs: Vec<&wgpu::Buffer> = [out, &pbuf].into_iter().chain(inputs.iter().copied()).collect();
        let pipeline = match pipeline {
            Compiled::Wgpu(p) => p,
            Compiled::Direct(program) => {
                let buffers = bufs.into_iter().cloned().collect();
                let launch = direct::Launch { program, buffers, offset: 0, size };
                return self.queue_up(&mut st, key, Ready::Direct(launch), size);
            }
        };
        let group = lock(&self.pool).groups.get(&pipeline, &bufs, || {
            let entries: Vec<_> = (0u32..)
                .zip(&bufs)
                .map(|(binding, b)| wgpu::BindGroupEntry { binding, resource: b.as_entire_binding() })
                .collect();
            self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &pipeline.get_bind_group_layout(0),
                entries: &entries,
            })
        });
        self.queue_up(&mut st, key, Ready::Wgpu { pipeline, group, offset: None }, size);
    }

    /// The pipeline of a key, compiled if this is its first use.
    fn pipeline_for(&self, st: &mut State, key: &str, source: impl FnOnce() -> String) -> Compiled {
        if let Some(p) = st.pipelines.get(key) {
            return p.clone();
        }
        let p = self.pipeline(key, source());
        st.pipelines.insert(key.to_string(), p.clone());
        p
    }

    fn queue_up(&self, st: &mut State, key: &str, what: Ready, size: [u32; 3]) {
        let mark = self.tick.and_then(|_| mark(address(self)));
        st.queued.push(Dispatch {
            what,
            size,
            mark: mark.map(|m| (m, fusion::label(key))),
        });
        if st.queued.len() >= self.batch || self.is_idle(st) && is_large(key, size) {
            Gpu::flush(self, st, None);
            if st.timed.len() * self.batch >= PENDING {
                self.settle(st).unwrap_or_else(|e| fail(e));
            }
        }
    }

    /// Whether nothing was sent since the program last waited, so that what is queued would only wait.
    fn is_idle(&self, st: &State) -> bool {
        match &self.direct {
            Some(d) => d.is_idle(),
            None => !WEB && st.in_flight.is_empty(),
        }
    }

    /// [`Backend::gather`] for a transposition: the rows of the result run across the rows of `a`.
    /// A workgroup copies a square tile, so that it uses the whole of the cache lines it reads.
    fn gather_tiles(&self, a: &Buf, offset: usize, sizes: &[usize], st: &[usize]) -> Option<Buf> {
        const TILE: usize = 8;
        let last = sizes.len() - 1;
        let row = (0..last).find(|&d| st[d] == 1 && sizes[d] >= TILE)?;
        if st[last] <= 1 || sizes[last] < TILE {
            return None;
        }
        let mut out_st = vec![1; sizes.len()];
        for d in (0..last).rev() {
            out_st[d] = out_st[d + 1] * sizes[d + 1];
        }
        let rest: Vec<usize> = (0..last).filter(|&d| d != row).collect();
        let planes: usize = rest.iter().map(|&d| sizes[d]).product();
        let size = [sizes[last].div_ceil(TILE), sizes[row].div_ceil(TILE), planes];
        if size.iter().any(|&g| g > MAX_GROUPS) {
            return None;
        }
        let mut params = vec![sizes[last], sizes[row], offset, st[last], out_st[row]];
        params.extend(rest.iter().flat_map(|&d| [sizes[d], st[d], out_st[d]]));
        let source = || {
            let mut s = format!(
                "@compute @workgroup_size({TILE}, {TILE})\n\
                 fn main(@builtin(global_invocation_id) g: vec3<u32>, @builtin(workgroup_id) w: vec3<u32>) {{\n\
                 if (g.x >= p[0] || g.y >= p[1]) {{ return; }}\n\
                 var src = p[2] + g.x * p[3] + g.y; var dst = g.x + g.y * p[4]; var r = w.z;\n"
            );
            for k in (0..rest.len()).rev() {
                let at = 5 + 3 * k;
                s += &format!(
                    "{{ let q = r % p[{at}]; r /= p[{at}]; src += q * p[{}]; dst += q * p[{}]; }}\n",
                    at + 1,
                    at + 2
                );
            }
            header("u32", &[("a", "u32")]) + &s + "o[dst] = a[src];\n}"
        };
        let params = params.into_iter().map(|v| v as u32).collect();
        let len = sizes.iter().product();
        let key = format!("gather_tiles_{}", rest.len());
        Some(self.run(&key, source, &[raw(a)], params, len, size.map(|g| g as u32)))
    }

    /// [`Gpu::attention_products`], some queries of each head at a time if the scores are too many for a buffer.
    fn attention_by_parts(&self, q: &Buf, k: &Buf, v: &Buf, a: &Attention) -> Buf {
        let &Attention { batch, heads, tq, tk, d, causal, .. } = a;
        // What a query sees of a causal one depends on how many there are.
        if causal || (batch * heads * tq * tk) as u64 * 4 <= self.max_bytes {
            return self.attention_products(q, k, v, a);
        }
        let rows = (SCORES / (batch * heads * tk)).max(1);
        let mut out: Buf = Arc::new(self.alloc(batch * heads * tq * d));
        for first in (0..tq).step_by(rows) {
            let n = rows.min(tq - first);
            let view = View { offset: first * d, sizes: vec![batch * heads, n, d], strides: vec![tq * d, d, 1] };
            let part = self.attention_products(&self.gather(q, &view), k, v, &Attention { tq: n, ..*a });
            assert!(self.write(&mut out, &part, &view), "nobody else has it");
        }
        out
    }

    /// Attention as two products with a softmax between them. The queries that share a key head
    /// are the rows of one matrix.
    fn attention_products(&self, q: &Buf, k: &Buf, v: &Buf, a: &Attention) -> Buf {
        let &Attention { batch, heads, kv_heads, tq, tk, room, d, .. } = a;
        let (all, m) = (batch * kv_heads, heads / kv_heads * tq);
        let wide = |b: &Buf| match a.dtype {
            DType::F32 => b.clone(),
            t => self.cast(b, t, DType::F32, all * room * d),
        };
        // Transposed, because the product is faster along contiguous rows.
        let columns = View { offset: 0, sizes: vec![all, d, tk], strides: vec![room * d, 1, d] };
        let k = self.gather(&wide(k), &columns);
        let mut v = wide(v);
        if room != tk {
            v = self.gather(&v, &View { offset: 0, sizes: vec![all, tk, d], strides: vec![room * d, d, 1] });
        }
        let product = |a: &Buf, b: &Buf, k: usize, n: usize| {
            self.matmul(a, b, MatMul { batch: all, m, k, n, ta: false, tb: false })
        };
        let scores = product(q, &k, d, tk);
        let across = (all * m).min(MAX_GROUPS);
        let size = [across as u32, (all * m).div_ceil(across) as u32, 1];
        let source = || {
            let total = |start: &str, step: &str, join: &str| {
                format!(
                    "acc = {start};
    for (var j = t; j < seen; j += {GROUP}u) {{ let x = o[at + j] * scale; {step} }}
    part[t] = acc;
    workgroupBarrier();
    for (var h = {GROUP}u / 2u; h > 0u; h /= 2u) {{
        if (t < h) {{ part[t] = {join}; }}
        workgroupBarrier();
    }}"
                )
            };
            header("f32", &[])
                + &format!(
                    "var<workgroup> part: array<f32, {GROUP}>;
@compute @workgroup_size({GROUP})
fn main(@builtin(workgroup_id) id: vec3<u32>, @builtin(local_invocation_index) t: u32) {{
    let row = id.x + id.y * p[0];
    let n = p[2];
    let at = min(row, p[1] - 1u) * n;
    let seen = select(n, p[4] + row % p[3], p[5] == 1u);
    let scale = bitcast<f32>(p[6]);
    var acc = 0.0;
    {}
    let top = part[0];
    workgroupBarrier();
    {}
    let inv = 1.0 / part[0];
    if (row >= p[1]) {{ return; }}
    for (var j = t; j < n; j += {GROUP}u) {{
        if (j < seen) {{ o[at + j] = exp(max(o[at + j] * scale - top, -100.0)) * inv; }}
        else {{ o[at + j] = 0.0; }}
    }}
}}",
                    total("-3.4e38", "acc = max(acc, x);", "max(part[t], part[t + h])"),
                    total("0.0", "acc += exp(max(x - top, -100.0));", "part[t] + part[t + h]"),
                )
        };
        let shape = [across, all * m, tk, tq, a.visible(0), a.causal as usize];
        let mut params: Vec<u32> = shape.iter().map(|&v| v as u32).collect();
        params.push(a.scale.to_bits());
        self.run_into("softmax_scores", source, raw(&scores), &[], params, size);
        product(&scores, &v, tk, d)
    }

    /// A workgroup per query, as `attend` in `kernels.c`: 64 keys at a time, with the sums kept
    /// relative to the largest score so far. `rows` is the code that says how many rows of keys and
    /// values the query `line` sees, `seen`, and where the first one is, in groups of 4 values, with
    /// `shape` from `p[4]` on and with `places`.
    fn attend(
        &self,
        qkv: [&Buf; 3],
        places: Option<&Buf>,
        (dtype, scale): (DType, f32),
        [lines, d]: [usize; 2],
        rows: &str,
        shape: &[usize],
    ) -> Buf {
        let across = lines.min(MAX_GROUPS);
        let size = [across as u32, lines.div_ceil(across) as u32, 1];
        // Four values from number `4 * at` of the keys or values.
        let (stored, four) = match dtype {
            DType::F16 => ("vec2<u32>", "return vec4<f32>(unpack2x16float(B[at].x), unpack2x16float(B[at].y));"),
            // Two blocks take 17 words: the second one starts in the middle of one.
            DType::Q8_0 => (
                "u32",
                "let b = at / 16u * 17u; let e = at % 16u;
    if (e >= 8u) { return unpack2x16float(B[b + 8u]).y * codes(B[b + e + 1u]); }
    return unpack2x16float(B[b]).x * codes(B[b + e] >> 16u | B[b + e + 1u] << 16u);",
            ),
            _ => ("vec4<f32>", "return B[at];"),
        };
        let fours = ["k", "v"].map(|b| format!("fn {b}4(at: u32) -> vec4<f32> {{\n    {}\n}}\n", four.replace('B', b))).concat();
        let source = || {
            let inputs = [("q", "vec4<f32>"), ("k", stored), ("v", stored), ("places", "u32")];
            header("f32", &inputs[..3 + places.is_some() as usize])
                + &format!(
                    "const LOW = -3.4e38;
var<workgroup> r: array<f32, {GROUP}>;
var<workgroup> w: array<f32, {GROUP}>;
var<workgroup> part: array<vec4<f32>, {GROUP}>;
fn codes(w: u32) -> vec4<f32> {{ return vec4<f32>(vec4<i32>(vec4(w << 24u, w << 16u, w << 8u, w)) >> vec4(24u)); }}
{fours}@compute @workgroup_size({GROUP})
fn main(@builtin(workgroup_id) id: vec3<u32>, @builtin(local_invocation_index) t: u32) {{
    let line = min(id.x + id.y * p[0], p[1] - 1u);
    let quads = p[2];
    {rows}
    let lanes = {GROUP}u / quads;
    let col = t % quads;
    let lane = t / quads;
    var top = LOW;
    var total = 0.0;
    var acc = vec4<f32>();
    for (var base = 0u; base < seen; base += {GROUP}u) {{
        let there = base + t < seen;
        var s = LOW;
        if (there) {{
            s = 0.0;
            let at = first + (base + t) * quads;
            for (var j = 0u; j < quads; j++) {{ s += dot(q[line * quads + j], k4(at + j)); }}
            s *= bitcast<f32>(p[3]);
        }}
        r[t] = s;
        workgroupBarrier();
        for (var h = {GROUP}u / 2u; h > 0u; h /= 2u) {{
            if (t < h) {{ r[t] = max(r[t], r[t + h]); }}
            workgroupBarrier();
        }}
        let m = max(r[0], top);
        workgroupBarrier();
        var fade = 0.0;
        if (base > 0u) {{ fade = exp(max(top - m, -100.0)); }}
        top = m;
        var x = 0.0;
        if (there) {{ x = exp(max(s - m, -100.0)); }}
        w[t] = x;
        r[t] = x;
        workgroupBarrier();
        for (var h = {GROUP}u / 2u; h > 0u; h /= 2u) {{
            if (t < h) {{ r[t] += r[t + h]; }}
            workgroupBarrier();
        }}
        total = total * fade + r[0];
        acc *= fade;
        if (lane < lanes) {{
            for (var j = lane; j < min(seen - base, {GROUP}u); j += lanes) {{
                acc += w[j] * v4(first + (base + j) * quads + col);
            }}
        }}
        workgroupBarrier();
    }}
    part[t] = acc;
    workgroupBarrier();
    if (lane == 0u && id.x + id.y * p[0] < p[1]) {{
        for (var l = 1u; l < lanes; l++) {{ acc += part[l * quads + col]; }}
        acc /= total;
        for (var e = 0u; e < 4u; e++) {{ o[(line * quads + col) * 4u + e] = acc[e]; }}
    }}
}}"
                )
        };
        let mut params = vec![across as u32, lines as u32, d as u32 / 4, scale.to_bits()];
        params.extend(shape.iter().map(|&v| v as u32));
        let key = format!("attention_{}{dtype:?}", if places.is_some() { "rows_" } else { "" });
        let inputs: Vec<_> = qkv.into_iter().chain(places).map(raw).collect();
        self.run(&key, source, &inputs, params, lines * d, size)
    }

    /// Sends the queue through [`direct`], and then copies of parts of buffers for the host.
    fn send(&self, d: &direct::Direct, st: &mut State, copies: &[(&wgpu::Buffer, u64, u64)]) {
        let (launches, kernels): (Vec<_>, Vec<_>) = (st.queued.drain(..))
            .map(|q| match q.what {
                Ready::Direct(l) => (l, q.mark),
                Ready::Wgpu { .. } => unreachable!("all kernels of a device are launched one way"),
            })
            .unzip();
        let timed = kernels.iter().any(Option::is_some);
        if let Some(q) = d.send(launches, copies, timed, MAX_IN_FLIGHT) {
            st.timed.push(Timed { kernels, ticks: Ticks::Direct(q) });
        }
    }

    /// The first words from `at` on of each buffer, once the queue is done.
    fn read_direct(&self, d: &direct::Direct, parts: &[(&Buf, usize, usize)]) -> Vec<Vec<u32>> {
        let copies: Vec<_> = parts.iter().map(|&(a, at, n)| (raw(a), 4 * at as u64, 4 * n as u64)).collect();
        // Until the words are read, so that nobody else sends copies to the same place.
        let mut st = lock(&self.state);
        self.send(d, &mut st, &copies);
        d.read(&parts.iter().map(|p| p.2).collect::<Vec<_>>())
    }

    fn flush(&self, st: &mut State, copy: Option<(&wgpu::Buffer, u64, &wgpu::Buffer, u64)>) {
        if let Some(d) = &self.direct {
            assert!(copy.is_none(), "`read_direct` copies");
            return self.send(d, st, &[]);
        }
        let mut enc = self.device.create_command_encoder(&Default::default());
        let launch = |pass: &mut wgpu::ComputePass, d: &Dispatch| {
            let Ready::Wgpu { pipeline, group, offset } = &d.what else {
                unreachable!("all kernels of a device are launched one way")
            };
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, group, offset.as_slice());
            pass.dispatch_workgroups(d.size[0], d.size[1], d.size[2]);
        };
        if st.queued.iter().any(|d| d.mark.is_some()) {
            self.launch_timed(st, &mut enc, launch);
        } else if !st.queued.is_empty() {
            let mut pass = enc.begin_compute_pass(&Default::default());
            st.queued.drain(..).for_each(|d| launch(&mut pass, &d));
        }
        if let Some((src, at, dst, bytes)) = copy {
            enc.copy_buffer_to_buffer(src, at, dst, 0, bytes);
        }
        let submission = self.queue.submit([enc.finish()]);
        if WEB {
            // `submission` is always `None` there; a lost device fails the next read. Nothing queued
            // uses the retired buffers any more, and work already submitted still finishes.
            let retired = std::mem::take(&mut lock(&self.pool).retired);
            retired.iter().for_each(wgpu::Buffer::destroy);
            return;
        }
        st.in_flight.push_back(submission.unwrap_or_else(|| self.lost()));
        if st.in_flight.len() > MAX_IN_FLIGHT {
            let oldest = st.in_flight.pop_front();
            self.device
                .poll(wgpu::PollType::Wait {
                    submission_index: oldest,
                    timeout: None,
                })
                .unwrap_or_else(|_| self.lost());
        }
    }

    fn lost(&self) -> ! {
        fail(Error::Device(format!("{} was lost", self.name)))
    }

    /// Records the queue with one pass for each kernel, since a pass is what has timestamps.
    fn launch_timed(
        &self,
        st: &mut State,
        enc: &mut wgpu::CommandEncoder,
        launch: impl Fn(&mut wgpu::ComputePass, &Dispatch),
    ) {
        let queued = std::mem::take(&mut st.queued);
        let count = 2 * queued.iter().filter(|d| d.mark.is_some()).count() as u32;
        let bytes = 8 * u64::from(count);
        let queries = self.device.create_query_set(&wgpu::QuerySetDescriptor {
            label: None,
            ty: wgpu::QueryType::Timestamp,
            count,
        });
        let buffer = |usage| {
            self.device.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size: bytes,
                usage,
                mapped_at_creation: false,
            })
        };
        let resolved = buffer(wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC);
        let ticks = buffer(wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ);
        let mut kernels = Vec::new();
        for mut d in queued {
            let at = 2 * kernels.len() as u32;
            let timestamp_writes = d.mark.is_some().then_some(wgpu::ComputePassTimestampWrites {
                query_set: &queries,
                beginning_of_pass_write_index: Some(at),
                end_of_pass_write_index: Some(at + 1),
            });
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: None,
                timestamp_writes,
            });
            launch(&mut pass, &d);
            kernels.extend(d.mark.take().map(Some));
        }
        enc.resolve_query_set(&queries, 0..count, &resolved, 0);
        enc.copy_buffer_to_buffer(&resolved, 0, &ticks, 0, bytes);
        st.timed.push(Timed { kernels, ticks: Ticks::Wgpu(ticks) });
    }

    /// Waits for the timed kernels and reads their times.
    fn settle(&self, st: &mut State) -> Result<()> {
        let timed = std::mem::take(&mut st.timed);
        for t in &timed {
            if let Ticks::Wgpu(b) = &t.ticks {
                b.map_async(wgpu::MapMode::Read, .., |_| ());
            }
        }
        self.wait()?;
        let tick = f64::from(self.tick.unwrap_or(1.0)) / 1e9;
        for t in timed {
            let ticks: Vec<u64> = match &t.ticks {
                Ticks::Wgpu(b) => (read(b, 4 * t.kernels.len())?.as_chunks::<2>().0.iter())
                    .map(|&[lo, hi]| u64::from(hi) << 32 | u64::from(lo))
                    .collect(),
                Ticks::Direct(q) => q.ticks()?,
            };
            let origin = *st.origin.get_or_insert(ticks[0]);
            let seconds = |t: u64| t.saturating_sub(origin) as f64 * tick;
            let kernels = t.kernels.into_iter().zip(ticks.as_chunks::<2>().0);
            let kernels = kernels.filter_map(|(k, times)| Some((k?, times)));
            st.spans.extend(kernels.map(|((mark, name), &[start, end])| Span {
                mark,
                kernel: name.into(),
                start: seconds(start),
                end: seconds(end),
            }));
        }
        Ok(())
    }

    /// The buffer of a tensor on this backend.
    pub(crate) fn buffer(b: &Buf) -> Option<&wgpu::Buffer> {
        b.downcast_ref::<GpuBuf>()?.buf.as_ref()
    }

    /// Submits the queued work and a copy of the first `words` words of `a` to a buffer to
    /// read them from, the one of the last download if it is large enough.
    /// Waits for the GPU and reads the first words of each copy.
    fn read_back(&self, copies: Vec<Option<wgpu::Buffer>>, words: &[usize]) -> Vec<Vec<u32>> {
        lock(&self.state).in_flight.clear();
        let (tx, rx) = std::sync::mpsc::channel();
        for staging in copies.iter().flatten() {
            let tx = tx.clone();
            staging.map_async(wgpu::MapMode::Read, .., move |r| {
                let _ = tx.send(r);
            });
        }
        drop(tx);
        self.wait().unwrap_or_else(|e| fail(e));
        if rx.iter().any(|r| r.is_err()) {
            self.lost();
        }
        let take = |(staging, &words): (Option<wgpu::Buffer>, &usize)| {
            let Some(staging) = staging else { return Vec::new() };
            let out = read(&staging, words).unwrap_or_else(|e| fail(e));
            staging.unmap();
            if staging.size() <= STAGING_BYTES {
                *lock(&self.staging) = Some(staging);
            }
            out
        };
        copies.into_iter().zip(words).map(take).collect()
    }

    /// A copy of `words` words from word `at` on, where the host will read them.
    fn staging(&self, a: &Buf, at: usize, words: usize) -> wgpu::Buffer {
        let bytes = words as u64 * 4;
        // Mapping memory for the first time costs more than a small copy.
        let kept = lock(&self.staging).take();
        let staging = kept.filter(|b| b.size() >= bytes).unwrap_or_else(|| {
            let desc = wgpu::BufferDescriptor {
                label: None,
                size: size_class(bytes).min(self.max_bytes / 4 * 4),
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            };
            self.create(&desc).unwrap_or_else(|e| fail(e))
        });
        let mut st = lock(&self.state);
        Gpu::flush(self, &mut st, Some((raw(a), 4 * at as u64, &staging, bytes)));
        staging
    }
}

impl Clock for Gpu {
    fn watch(&self, on: bool) -> Result<()> {
        let mut st = lock(&self.state);
        if on {
            st.watchers += 1;
            return Ok(());
        }
        st.watchers -= 1;
        if st.watchers == 0 {
            // What a profile that failed left behind.
            st.timed.clear();
            st.spans.clear();
            st.origin = None;
        }
        Ok(())
    }

    fn collect(&self, session: u32) -> Result<Vec<Span>> {
        Backend::flush(self)?;
        let mut st = lock(&self.state);
        self.settle(&mut st)?;
        let (mine, others) =
            std::mem::take(&mut st.spans).into_iter().partition(|s| s.mark.session() == session);
        st.spans = others;
        Ok(mine)
    }
}

/// The WGSL type that operations on `ty` compute in.
fn wgsl(ty: DType) -> &'static str {
    if ty == DType::I32 { "i32" } else { "f32" }
}

/// Rounding to half precision: to nearest, ties to even. `pack2x16float` leaves the direction to
/// the driver.
pub(crate) const HALF_FN: &str = "
fn f16_bits(x: u32) -> u32 {
    let sign = (x >> 16u) & 0x8000u;
    let a = x & 0x7fffffffu;
    if (a > 0x7f800000u) { return sign | 0x7e00u; }
    if (a >= 0x477ff000u) { return sign | 0x7c00u; }
    if (a < 0x33000000u) { return sign; }
    var m = a - 0x38000000u;
    var shift = 13u;
    if (a < 0x38800000u) {
        m = (a & 0x7fffffu) | 0x800000u;
        shift = 126u - (a >> 23u);
    }
    let kept = m >> shift;
    let rest = m & ((1u << shift) - 1u);
    let tie = 1u << (shift - 1u);
    return sign | (kept + u32(rest > tie || (rest == tie && (kept & 1u) == 1u)));
}
fn bf16_bits(x: u32) -> u32 {
    if ((x & 0x7fffffffu) > 0x7f800000u) { return ((x >> 16u) & 0x8000u) | 0x7fc0u; }
    return (x + 0x7fffu + ((x >> 16u) & 1u)) >> 16u;
}
";
/// Reads the bits of an element, or 0 past the end, whose number is in `p[2]`.
const PACK_FN: &str = "
fn at(i: u32) -> u32 {
    if (i >= p[2]) { return 0u; }
    return w[i];
}
";

/// Conversions between `F32` or `I32` and an element type without blocks other than `F16`,
/// `BF16`, `U8` and `Bool`: the words of the result, the body that writes word `i`, and the
/// functions it calls. The steps are those of `backend/elements.rs`.
fn element_cast(from: DType, to: DType, len: usize) -> Option<(usize, String, String)> {
    use DType::*;
    let new = |t: DType| !matches!(t, F32 | I32 | F16 | BF16 | U8 | Bool) && t.bits().is_some();
    let (ty, widen) = match (from, to) {
        (F32 | I32, t) if new(t) => (t, false),
        (t, F32 | I32) if new(t) => (t, true),
        _ => return None,
    };
    let mut functions = String::from(
        "fn round_even(v: u32, shift: u32) -> u32 {
    let kept = v >> shift;
    let rest = v & ((1u << shift) - 1u);
    let tie = 1u << (shift - 1u);
    return kept + u32(rest > tie || (rest == tie && (kept & 1u) == 1u));
}
",
    );
    let bits = ty.bits().unwrap();
    let body = match (ty, widen) {
        (F64, true) => "o[i] = f64_to_f32(w[2u * i], w[2u * i + 1u]);".to_string(),
        (F64, false) => "o[i] = f32_to_f64(w[i / 2u], i % 2u);".to_string(),
        (U32, true) => "o[i] = min(w[i], 0x7fffffffu);".to_string(),
        (U32, false) => "o[i] = w[i];".to_string(),
        (I64, true) => "let lo = w[2u * i];\nlet hi = w[2u * i + 1u];\n\
             let far = select(0x7fffffffu, 0x80000000u, (hi >> 31u) == 1u);\n\
             o[i] = select(far, lo, hi == u32(bitcast<i32>(lo) >> 31u));"
            .to_string(),
        (U64, true) => "let lo = w[2u * i];\n\
             o[i] = select(0x7fffffffu, lo, w[2u * i + 1u] == 0u && lo <= 0x7fffffffu);"
            .to_string(),
        (I64 | U64, false) => {
            "o[i] = select(w[i / 2u], u32(bitcast<i32>(w[i / 2u]) >> 31u), i % 2u == 1u);"
                .to_string()
        }
        (_, true) => format!(
            "let at = i * {bits}u;\n\
             o[i] = decode((w[at / 32u] >> (at % 32u)) & {mask}u);",
            mask = (1u32 << bits) - 1
        ),
        (_, false) => format!(
            "var y = 0u;\n\
             for (var e = 0u; e < {per}u; e++) {{ y |= encode(at({per}u * i + e)) << (e * {bits}u); }}\n\
             o[i] = y;",
            per = 32 / bits
        ),
    };
    if let Some(f) = Minifloat::of(ty) {
        let kind = match f.kind {
            Special::Ieee => 0,
            Special::Fn => 1,
            Special::Fnuz => 2,
            Special::Finite => 3,
        };
        let unit = (128 - f.bias - f.m) << 23;
        functions += &format!(
            "const E = {}u;\nconst M = {}u;\nconst BIAS = {}u;\nconst KIND = {kind}u;\n\
             const TOP = {}u;\nconst WIDTH = {}u;\nconst UNIT = {unit}u;\n",
            f.e,
            f.m,
            f.bias,
            f.max_code() + 1,
            f.e + f.m
        );
        functions += "fn decode(code: u32) -> u32 {
    let sign = ((code >> WIDTH) & 1u) << 31u;
    let mag = code & ((1u << WIDTH) - 1u);
    if ((KIND == 0u && mag > TOP) || (KIND == 1u && mag == TOP) || (KIND == 2u && code == (1u << WIDTH))) {
        return sign | 0x7fc00000u;
    }
    if (KIND == 0u && mag == TOP) { return sign | 0x7f800000u; }
    let ex = mag >> M;
    let man = mag & ((1u << M) - 1u);
    if (ex == 0u) { return sign | bitcast<u32>(f32(man) * bitcast<f32>(UNIT)); }
    return sign | ((ex + 127u - BIAS) << 23u) | (man << (23u - M));
}
fn encode(x: u32) -> u32 {
    let s = x >> 31u;
    let a = x & 0x7fffffffu;
    var nan = (s ^ 1u) << WIDTH;
    if (KIND == 0u) { nan = (s << WIDTH) | TOP | (1u << (M - 1u)); }
    if (KIND == 1u) { nan = (s << WIDTH) | TOP; }
    if (KIND == 2u) { nan = 1u << WIDTH; }
    if (a > 0x7f800000u) { return nan; }
    var q = 0u;
    if ((a >> 23u) >= 128u - BIAS) {
        q = round_even(a - ((127u - BIAS) << 23u), 23u - M);
    } else if ((a >> 23u) != 0u) {
        let shift = 151u - M - BIAS - (a >> 23u);
        if (shift <= 24u) { q = round_even((a & 0x7fffffu) | 0x800000u, shift); }
    }
    if (q > TOP - 1u) {
        if (KIND == 0u) { return (s << WIDTH) | TOP; }
        if (KIND == 3u) { return (s << WIDTH) | (TOP - 1u); }
        return nan;
    }
    if (q == 0u && KIND == 2u) { return 0u; }
    return (s << WIDTH) | q;
}
";
    } else if bits < 32 {
        let signed = matches!(ty, I8 | I16 | I4 | I2);
        let decode = if signed {
            format!("u32(bitcast<i32>(code << {0}u) >> {0}u)", 32 - bits)
        } else {
            "code".into()
        };
        functions += &format!(
            "fn decode(code: u32) -> u32 {{ return {decode}; }}\n\
             fn encode(x: u32) -> u32 {{ return x & {}u; }}\n",
            (1u32 << bits) - 1
        );
    } else if ty == F64 {
        functions += "fn f64_to_f32(lo: u32, hi: u32) -> u32 {
    let sign = hi & 0x80000000u;
    let ex = (hi >> 20u) & 0x7ffu;
    let top = hi & 0xfffffu;
    if (ex == 0x7ffu) {
        if ((top | lo) == 0u) { return sign | 0x7f800000u; }
        return sign | 0x7fc00000u | (top << 3u) | (lo >> 29u);
    }
    let mant = 0x800000u | (top << 3u) | (lo >> 29u);
    let low = lo & 0x1fffffffu;
    let e = i32(ex) - 1023 + 127;
    if (e >= 255) { return sign | 0x7f800000u; }
    if (e >= 1) {
        let up = u32(low > 0x10000000u || (low == 0x10000000u && (mant & 1u) == 1u));
        return sign | (((u32(e) << 23u) | (mant & 0x7fffffu)) + up);
    }
    let shift = u32(1 - e);
    if (ex == 0u || shift > 24u) { return sign; }
    let kept = mant >> shift;
    let rest = mant & ((1u << shift) - 1u);
    let tie = 1u << (shift - 1u);
    return sign | (kept + u32(rest > tie || (rest == tie && (low != 0u || (kept & 1u) == 1u))));
}
fn f32_to_f64(x: u32, high: u32) -> u32 {
    let sign = x & 0x80000000u;
    let ex = (x >> 23u) & 0xffu;
    var man = x & 0x7fffffu;
    var e = ex + 1023u - 127u;
    if (ex == 0xffu) { e = 0x7ffu; }
    if (ex == 0u && man == 0u) { e = 0u; }
    if (ex == 0u && man != 0u) {
        // Subnormal: normalize.
        let shift = countLeadingZeros(man) - 8u;
        man = (man << shift) & 0x7fffffu;
        e = 1023u - 126u - shift;
    }
    if (high == 1u) { return sign | (e << 20u) | (man >> 3u); }
    return man << 29u;
}
";
    }
    Some((to.words(len), body, functions))
}

/// Readers of packed values in the input `w`: `half(i)`, or for blocks `codes`, `scale` and `shift`
/// of the block at 16-bit word `b`. The formulas are those of src/quant.rs, and `kernels.c` has the
/// same functions.
fn unpack_fn(ty: DType) -> String {
    match ty {
        DType::F16 => {
            return "fn half(i: u32) -> f32 { return unpack2x16float(w[i / 2u] >> (i % 2u * 16u)).x; }\n"
                .into();
        }
        DType::BF16 => {
            return "fn bf16(i: u32) -> f32 { return bitcast<f32>((w[i / 2u] >> (16u * (i % 2u))) << 16u); }\n\
                    fn half(i: u32) -> f32 { return bf16(i); }\n"
                .into();
        }
        _ if !ty.is_quantized() => return String::new(),
        _ => {}
    }
    let (elements, bytes) = ty.block();
    // MXFP4 blocks have 17 bytes: they are read in pairs, one run each.
    let (runs, words) = if ty == DType::MXFP4 {
        (2, 17)
    } else {
        (elements / 32, bytes / 2)
    };
    const IQ4: &str = "0x3f2d1801u, 0x766a5d4fu, 0xa6998d81u, 0xf1d9c5b5u";
    const FP4: &str = "0x0f0e0d0cu, 0x18141210u, 0x090a0b0cu, 0x00040608u";
    // Codes of elements 4q..4q+4 of run `s` of 32 elements, one per byte.
    let table = |at: &str, values: &str| {
        format!(
            "return lut((bytes4(b, {at} + 4u * (q % 4u)) >> (q / 4u * 4u)) & 0x0f0f0f0fu, {values});"
        )
    };
    let codes: &str = &match ty {
        DType::Q2K => "return (bytes4(b, 16u + s / 4u * 32u + 4u * q) >> (s % 4u * 2u)) & 0x03030303u;".into(),
        DType::Q3K => "return ((bytes4(b, 32u + s / 4u * 32u + 4u * q) >> (s % 4u * 2u)) & 0x03030303u)
                | (((bytes4(b, 4u * q) >> s) & 0x01010101u) << 2u);"
            .into(),
        DType::TQ2_0 => "return (bytes4(b, s / 4u * 32u + 4u * q) >> (s % 4u * 2u)) & 0x03030303u;".into(),
        DType::IQ4_NL => table("2u", IQ4),
        DType::IQ4_XS => table("8u + 16u * s", IQ4),
        DType::MXFP4 => table("17u * s + 1u", FP4),
        // Elements 0..160 are 5 trits of bytes 0..32, 160..240 5 of bytes 32..48, the last 16 are
        // 4 of bytes 48..52. Byte times 3^n modulo 256 has trit n on top.
        // `e % 16` there is `e - 240`, which the compiler of a Radeon 860M for DX12 got wrong.
        DType::TQ1_0 => "let e = s * 32u + 4u * q;
            var at = 48u;
            var n = 0u;
            if (e < 160u) { at = e % 32u; n = e / 32u; }
            else if (e < 240u) { at = 32u + (e - 160u) % 16u; n = (e - 160u) / 16u; }
            else { n = e % 16u / 4u; }
            let v = bytes4(b, at);
            let times = select(select(select(select(81u, 27u, n == 3u), 9u, n == 2u), 3u, n == 1u), 1u, n == 0u);
            // Two bytes at a time.
            let even = (((v & 0x00ff00ffu) * times) & 0x00ff00ffu) * 3u;
            let odd = ((((v >> 8u) & 0x00ff00ffu) * times) & 0x00ff00ffu) * 3u;
            return ((even >> 8u) & 0x00ff00ffu) | (odd & 0xff00ff00u);"
            .into(),
        DType::IQ1_S => "let high = u16_at(b + 17u + s);
            let at = byte(b, 2u + 4u * s + q / 2u) | (((high >> (3u * (q / 2u))) & 7u) << 8u);
            return (twos(point(IQ1S + at) >> (8u * (q % 2u))) << 3u) | ((1u - (high >> 15u)) * 0x02020202u);"
            .into(),
        DType::IQ1_M => "let high = u16_at(b + 16u + s) >> (4u * (q / 2u));
            let at = byte(b, 4u * s + q / 2u) | ((high & 7u) << 8u);
            return (twos(point(IQ1S + at) >> (8u * (q % 2u))) << 3u) | ((1u - ((high >> 3u) & 1u)) * 0x02020202u);"
            .into(),
        DType::IQ2_XXS => "let signs = even((word(b + 3u + 4u * s) >> (7u * (q / 2u))) & 127u);
            return three(point(IQ2XXS + byte(b, 2u + 8u * s + q / 2u)), signs, q % 2u);"
            .into(),
        DType::IQ2_XS => "let v = u16_at(b + 1u + 4u * s + q / 2u);
            return three(point(IQ2XS + (v & 511u)), even(v >> 9u), q % 2u);"
            .into(),
        DType::IQ2_S => "let l = q / 2u;
            let at = byte(b, 2u + 4u * s + l) | (((byte(b, 66u + s) >> (2u * l)) & 3u) << 8u);
            return three(point(IQ2S + at), byte(b, 34u + 4u * s + l), q % 2u);"
            .into(),
        DType::IQ3_XXS => "let signs = even((word(b + 33u + 2u * s) >> (7u * (q / 2u))) & 127u);
            let y = threes(point(IQ3XXS + byte(b, 2u + 8u * s + q)));
            // 4, 12, 20... 52, and 62 for the last.
            let v = 0x04040404u + 8u * y + 2u * (y & (y >> 1u) & (y >> 2u) & 0x01010101u);
            return signed(v, signs >> (4u * (q % 2u)));"
            .into(),
        DType::IQ3_S => "let at = byte(b, 2u + 8u * s + q) | (((byte(b, 66u + s) >> q) & 1u) << 8u);
            let v = 0x01010101u + 2u * threes(point(IQ3S + at));
            return signed(v, byte(b, 74u + 4u * s + q / 2u) >> (4u * (q % 2u)));"
            .into(),
        _ => String::new(),
    };
    // Without branches the compiler sees that neighbours read the same words.
    let word = match ty {
        DType::Q2K | DType::IQ4_XS => "return w[i / 2u];",
        _ => {
            "let low = w[i / 2u]; let high = w[i / 2u + 1u];
    return select(low, (low >> 16u) | (high << 16u), i % 2u == 1u);"
        }
    };
    // Only the blocks of MXFP4 have an odd size.
    let bytes4 = match ty {
        DType::MXFP4 => {
            "let i = b + o / 2u; let low = word(i);
    return select(low, (low >> 8u) | (u16_at(i + 2u) << 24u), o % 2u == 1u);"
        }
        _ => "return word(b + o / 2u);",
    };
    let codes = match ty {
        _ if !codes.is_empty() => codes,
        DType::Q8_0 => "return word(b + 1u + 2u * q) ^ 0x80808080u;",
        DType::Q4_0 => "return nibbles(b + 1u, q);",
        DType::Q4_1 => "return nibbles(b + 2u, q);",
        DType::Q5_0 => "return nibbles(b + 3u, q) | fifth(word(b + 1u) >> (4u * q));",
        DType::Q5_1 => "return nibbles(b + 4u, q) | fifth(word(b + 2u) >> (4u * q));",
        DType::Q4K => "return (w[b / 2u + 4u + s / 2u * 8u + q] >> (s % 2u * 4u)) & 0x0f0f0f0fu;",
        DType::Q5K => {
            "return ((w[b / 2u + 12u + s / 2u * 8u + q] >> (s % 2u * 4u)) & 0x0f0f0f0fu)
                | (((w[b / 2u + 4u + q] >> s) & 0x01010101u) << 4u);"
        }
        _ => {
            "let r = s % 4u;
            let low = word(b + s / 4u * 32u + r % 2u * 16u + 2u * q) >> (r / 2u * 4u);
            let high = word(b + 64u + s / 4u * 16u + 2u * q) >> (2u * r);
            return (low & 0x0f0f0f0fu) | ((high & 0x03030303u) << 4u);"
        }
    };
    let (scale, shift) = match ty {
        DType::Q8_0 | DType::Q4_0 | DType::Q5_0 | DType::IQ4_NL => ("return f16_at(b);", "return 0.0;"),
        DType::Q2K => (
            "return f16_at(b + 40u) * f32(byte(b, 2u * s + h) & 15u);",
            "return -f16_at(b + 41u) * f32(byte(b, 2u * s + h) >> 4u);",
        ),
        DType::Q3K => (
            "let j = 2u * s + h;
            let low = select(byte(b, 88u + j) >> 4u, byte(b, 96u + j) & 15u, j < 8u);
            let high = (byte(b, 104u + j % 4u) >> (2u * (j / 4u))) & 3u;
            return f16_at(b + 54u) * (f32(low | (high << 4u)) - 32.0);",
            "return 0.0;",
        ),
        DType::IQ4_XS => (
            "let ls = ((byte(b, 4u + s / 2u) >> (4u * (s % 2u))) & 15u) | (((u16_at(b + 1u) >> (2u * s)) & 3u) << 4u);
            return f16_at(b) * (f32(ls) - 32.0);",
            "return 0.0;",
        ),
        DType::MXFP4 => (
            "let e = byte(b, 17u * s);
            return bitcast<f32>(select((e - 1u) << 23u, 0x00200000u << (e & 1u), e < 2u));",
            "return 0.0;",
        ),
        DType::TQ1_0 => ("return f16_at(b + 26u);", "return 0.0;"),
        DType::IQ1_S => ("return odd(f16_at(b) * 0.125, (u16_at(b + 17u + s) >> 12u) & 7u);", "return 0.0;"),
        DType::IQ1_M => (
            "let d = (u16_at(b + 24u) >> 12u) | ((u16_at(b + 25u) >> 8u) & 0xf0u)
                | ((u16_at(b + 26u) >> 4u) & 0xf00u) | (u16_at(b + 27u) & 0xf000u);
            let v = (u16_at(b + 24u + s / 2u) >> (6u * (s % 2u) + 3u * h)) & 7u;
            return odd(unpack2x16float(d).x * 0.125, v);",
            "return 0.0;",
        ),
        DType::IQ2_XXS => ("return odd(f16_at(b) * 0.125, byte(b, 9u + 8u * s) >> 4u);", "return 0.0;"),
        DType::IQ2_XS => ("return odd(f16_at(b) * 0.125, (byte(b, 66u + s) >> (4u * h)) & 15u);", "return 0.0;"),
        DType::IQ2_S => ("return odd(f16_at(b) * 0.125, (byte(b, 74u + s) >> (4u * h)) & 15u);", "return 0.0;"),
        DType::IQ3_XXS => ("return odd(f16_at(b) * 0.25, byte(b, 69u + 4u * s) >> 4u);", "return 0.0;"),
        DType::IQ3_S => (
            "return odd(f16_at(b), (byte(b, 106u + s / 2u) >> (4u * (s % 2u))) & 15u);",
            "return 0.0;",
        ),
        DType::TQ2_0 => ("return f16_at(b + 32u);", "return 0.0;"),
        DType::Q4_1 | DType::Q5_1 => ("return f16_at(b);", "return f16_at(b + 1u);"),
        DType::Q4K | DType::Q5K => (
            // Without branches, as in `word`: 16 rows of Q4K take less than half as long on matrix units.
            "let v = w[b / 2u + 1u] >> (s % 4u * 8u); let more = w[b / 2u + 3u] >> (s % 4u * 8u);
            return f16_at(b) * f32(select((more & 15u) | (((v >> 6u) & 3u) << 4u), v & 63u, s < 4u));",
            "let v = w[b / 2u + 2u] >> (s % 4u * 8u); let more = w[b / 2u + 3u] >> (s % 4u * 8u);
            return -f16_at(b + 1u) * f32(select(((more >> 4u) & 15u) | (((v >> 6u) & 3u) << 4u), v & 63u, s < 4u));",
        ),
        _ => (
            "return f16_at(b + 104u) * (f32(byte(b, 192u + 2u * s + h) ^ 128u) - 128.0);",
            "return 0.0;",
        ),
    };
    format!(
        "{}
const RUNS = {}u;
const WORDS = {}u;
const ZERO = {:?};
fn u16_at(i: u32) -> u32 {{ return (w[i / 2u] >> (16u * (i % 2u))) & 0xffffu; }}
fn f16_at(i: u32) -> f32 {{ return unpack2x16float(u16_at(i)).x; }}
fn byte(b: u32, i: u32) -> u32 {{ return (u16_at(b + i / 2u) >> (8u * (i % 2u))) & 255u; }}
fn word(i: u32) -> u32 {{ {word} }}
fn nibbles(i: u32, q: u32) -> u32 {{
    return (word(i + 2u * (q % 4u)) >> (q / 4u * 4u)) & 0x0f0f0f0fu;
}}
fn fifth(h: u32) -> u32 {{
    return ((h & 1u) | ((h & 2u) << 7u) | ((h & 4u) << 14u) | ((h & 8u) << 21u)) << 4u;
}}
fn bytes4(b: u32, o: u32) -> u32 {{
    {bytes4}
}}
fn lut(n: u32, t0: u32, t1: u32, t2: u32, t3: u32) -> u32 {{
    var y = 0u;
    for (var e = 0u; e < 4u; e++) {{
        let c = (n >> (8u * e)) & 15u;
        let t = select(select(t3, t2, c < 12u), select(t1, t0, c < 4u), c < 8u);
        y |= ((t >> (c % 4u * 8u)) & 255u) << (8u * e);
    }}
    return y;
}}
fn codes(b: u32, s: u32, q: u32) -> u32 {{ {codes} }}
fn scale(b: u32, s: u32, h: u32) -> f32 {{ {scale} }}
fn shift(b: u32, s: u32, h: u32) -> f32 {{ {shift} }}
",
        if ty.is_grid() { GRID_FN } else { "" },
        runs,
        words,
        crate::quant::format(ty).zero as f32,
    )
}

/// What the grid formats add to [`unpack_fn`]. `points` is [`crate::quant::LEVELS`]: the levels of 8
/// elements, or of 4 in the IQ3 grids; src/quant/iq.rs says how blocks are laid out.
const GRID_FN: &str = "
const IQ2XXS = 0u;
const IQ2XS = 256u;
const IQ2S = 768u;
const IQ1S = 1792u;
const IQ3XXS = 3840u;
const IQ3S = 4096u;
fn point(i: u32) -> u32 { return (points[i / 2u] >> (16u * (i % 2u))) & 0xffffu; }
fn twos(x: u32) -> u32 {
    return (x & 3u) | ((x & 12u) << 6u) | ((x & 48u) << 12u) | ((x & 192u) << 18u);
}
fn threes(x: u32) -> u32 {
    return (x & 7u) | ((x & 56u) << 5u) | ((x & 448u) << 10u) | ((x & 3584u) << 15u);
}
// Seven signs, and an eighth that makes the number of ones even.
fn even(x: u32) -> u32 { return x | ((countOneBits(x) & 1u) << 7u); }
fn signed(v: u32, signs: u32) -> u32 {
    let minus = (fifth(signs) >> 4u) * 255u;
    return ((0x40404040u + v) & ~minus) | ((0x40404040u - v) & minus);
}
// Magnitudes 8, 25 and 43.
fn three(levels: u32, signs: u32, half: u32) -> u32 {
    let y = twos(levels >> (8u * half));
    return signed(0x08080808u + 17u * y + ((y >> 1u) & 0x01010101u), signs >> (4u * half));
}
fn odd(d: f32, v: u32) -> f32 { return d * f32(2u * v + 1u); }
";

/// The parameters of a kernel that reads operands through strides with [`place`], and whether these
/// have a single axis.
fn places<const S: usize>(
    columns: u32,
    [count, len]: [usize; 2],
    (sizes, strides): (Vec<usize>, [Vec<usize>; S]),
) -> (bool, Vec<u32>) {
    let mut params = vec![columns * GROUP as u32, count as u32, len as u32, sizes.len() as u32];
    params.extend(sizes.iter().chain(strides.iter().flatten()).map(|&v| v as u32));
    (sizes.len() == 1, params)
}

/// Where operand `k` has the element `at`: with a single axis, without dividing.
fn place(flat: bool, at: &str, k: usize) -> String {
    match flat {
        true => format!("{at} * p[{}]", 5 + k),
        false => format!("offset({at}, 0u, p[3], 4u + {}u * p[3])", k + 1),
    }
}

const OFFSET_FN: &str = "
fn offset(index: u32, base: u32, rank: u32, first: u32) -> u32 {
    var r = index;
    var off = base;
    for (var d = rank; d > 0u; d--) {
        let size = p[3u + d];
        off += (r % size) * p[first + d - 1u];
        r /= size;
    }
    return off;
}
";

impl Gpu {
    fn upload_slice(&self, bytes: &[u8]) -> Buf {
        let buf = self.host(bytes);
        let len = bytes.len() as u64;
        // Larger data shares a few staging buffers.
        let small = cfg!(target_arch = "wasm32") || len < 2 << 20;
        if !WEB && small && self.uploaded.fetch_add(len, Ordering::Relaxed) + len >= UPLOAD_BYTES {
            self.uploaded.store(0, Ordering::Relaxed);
            if self.direct.is_some() {
                Gpu::flush(self, &mut lock(&self.state), None);
                self.wait().unwrap_or_else(|e| fail(e));
                return Arc::new(buf);
            }
            let copies = self.queue.submit([]).unwrap_or_else(|| self.lost());
            let wait = wgpu::PollType::Wait { submission_index: Some(copies), timeout: None };
            self.device.poll(wait).unwrap_or_else(|_| self.lost());
        }
        Arc::new(buf)
    }
}

impl Backend for Gpu {
    fn name(&self) -> String {
        self.name.clone()
    }
    fn as_any(&self) -> Option<&dyn Any> {
        Some(self)
    }

    fn shares_memory(&self) -> bool {
        self.integrated
    }
    fn usage(&self) -> Option<crate::MemoryUsage> {
        let pool = lock(&self.pool);
        Some(crate::MemoryUsage {
            used: pool.used,
            idle: pool.bytes,
            peak: pool.peak,
            limit: pool.limit,
        })
    }
    fn limit_memory(&self, bytes: Option<u64>) -> bool {
        lock(&self.pool).limit = bytes;
        true
    }
    fn release_memory(&self) -> Result<()> {
        *lock(&self.staging) = None;
        if let Some(d) = &self.direct {
            d.clear();
        }
        #[cfg(not(target_arch = "wasm32"))]
        lock(&self.stages).clear();
        self.words.clear();
        self.release()
    }
    fn flush(&self) -> Result<()> {
        crate::failure::caught(|| Gpu::flush(self, &mut lock(&self.state), None))
    }
    fn sync(&self) -> Result<()> {
        Backend::flush(self)?;
        self.wait()?;
        lock(&self.state).in_flight.clear();
        Ok(())
    }
    fn clock(&self) -> Option<&dyn Clock> {
        (!WEB && self.tick.is_some()).then_some(self)
    }

    fn upload(&self, words: Vec<u32>) -> Buf {
        if let &[word] = &words[..] {
            return self.words.get(word, || Arc::new(self.host(bytemuck::cast_slice(&words))));
        }
        self.upload_slice(bytemuck::cast_slice(&words))
    }

    fn upload_bytes(&self, bytes: &[u8]) -> Option<Buf> {
        (bytes.len().is_multiple_of(4) && bytes.len() >= 8).then(|| self.upload_slice(bytes))
    }

    fn table(&self, key: [u32; 4], make: &dyn Fn() -> Vec<u32>) -> Buf {
        self.words.table(key, make, |words| Arc::new(self.host(bytemuck::cast_slice(&words))))
    }
    fn download(&self, a: &Buf, words: usize) -> Vec<u32> {
        if WEB {
            panic!(
                "a browser cannot wait for the GPU: read tensors with the `_async` methods, and \
                 move those that an operation reads on the host to the CPU first"
            );
        }
        self.download_many(&[(a, words)]).remove(0)
    }

    fn download_many(&self, parts: &[(&Buf, usize)]) -> Vec<Vec<u32>> {
        if WEB {
            return parts.iter().map(|&(a, words)| self.download(a, words)).collect();
        }
        if let Some(d) = self.direct.as_ref().filter(|_| parts.iter().any(|p| p.1 > 0)) {
            return self.read_direct(d, &parts.iter().map(|&(a, words)| (a, 0, words)).collect::<Vec<_>>());
        }
        let copies: Vec<_> = parts.iter().map(|&(a, words)| (words > 0).then(|| self.staging(a, 0, words))).collect();
        if copies.iter().all(Option::is_none) {
            return vec![Vec::new(); parts.len()];
        }
        self.read_back(copies, &parts.iter().map(|p| p.1).collect::<Vec<_>>())
    }

    fn download_part(&self, a: &Buf, at: usize, words: usize) -> Option<Vec<u32>> {
        if let Some(d) = self.direct.as_ref().filter(|_| words > 0) {
            return Some(self.read_direct(d, &[(a, at, words)]).remove(0));
        }
        (!WEB && words > 0).then(|| self.read_back(vec![Some(self.staging(a, at, words))], &[words]).remove(0))
    }

    #[cfg(target_arch = "wasm32")]
    fn download_async(&self, a: &Buf, words: usize) -> Download {
        if words == 0 {
            return Box::pin(std::future::ready(Ok(Vec::new())));
        }
        let staging = self.staging(a, 0, words);
        let (mapped, error) = (Mapped::default(), self.error.clone());
        let done = mapped.clone();
        staging.map_async(wgpu::MapMode::Read, .., move |r| done.set(r.is_ok()));
        Box::pin(async move {
            let ok = mapped.await;
            if let Some(e) = &*error.lock().unwrap() {
                return Err(Error::Device(format!("GPU error: {e}")));
            }
            if !ok {
                return Err(Error::Device("GPU readback failed".into()));
            }
            let out = read(&staging, words);
            staging.destroy();
            out
        })
    }

    fn cast(&self, a: &Buf, from: DType, to: DType, len: usize) -> Buf {
        if let Some((words, body, functions)) = element_cast(from, to, len) {
            let size = grid(words);
            let source = || elementwise("u32", &[("w", "u32")], &body) + PACK_FN + HALF_FN + &functions;
            return self.run(
                &format!("{from:?}_{to:?}"),
                source,
                &[raw(a)],
                vec![size[0] * GROUP as u32, words as u32, len as u32],
                words,
                size,
            );
        }
        let half = |f: &str| {
            // Nothing after the last element.
            let bits = format!("select(vec4<u32>({}), vec4<u32>(0u), vec4<u32>(0u, 1u, 2u, 3u) + 4u * i >= vec4<u32>(p[2]))",
                ["x", "y", "z", "w"].map(|l| format!("{f}(aa.{l})")).join(", "));
            format!("let h = {bits};\no[i] = h.xz | (h.yw << vec2<u32>(16u));")
        };
        let four = match (from, to) {
            (DType::F32, DType::I32) => {
                Some((Of::Four("f32"), Of::Four("i32"), format!("o[i] = {};", lanes("i32", &TO_INT.replace("w[i]", "aa.$")))))
            }
            (DType::I32, DType::F32) => Some((Of::Four("i32"), Of::Four("f32"), "o[i] = vec4<f32>(aa);".into())),
            (DType::F32, DType::F16) => Some((Of::Four("u32"), Of::Halves, half("f16_bits"))),
            (DType::F32, DType::BF16) => Some((Of::Four("u32"), Of::Halves, half("bf16_bits"))),
            (DType::F16, DType::F32) => {
                let body = "o[i] = vec4<f32>(unpack2x16float(aa.x), unpack2x16float(aa.y));";
                Some((Of::Halves, Of::Four("f32"), body.into()))
            }
            _ => None,
        };
        if let Some((read, write, body)) = four {
            let helpers = || if to.bits() == Some(16) { HALF_FN.into() } else { String::new() };
            let key = format!("{from:?}_{to:?}");
            if let Some(y) = self.fours(&key, helpers, &[(read, raw(a))], write, &body, &[], len) {
                return y;
            }
        }
        // Elements per invocation, and what it writes.
        let (per, body) = match (from, to) {
            (DType::F32, DType::I32) => (1, &*format!("o[i] = {TO_INT};")),
            (DType::I32, DType::F32) => (1, "o[i] = f32(w[i]);"),
            (DType::F32, DType::F16) => (
                2,
                "o[i] = f16_bits(at(2u * i)) | (f16_bits(at(2u * i + 1u)) << 16u);",
            ),
            (DType::F32, DType::BF16) => (
                2,
                "o[i] = bf16_bits(at(2u * i)) | (bf16_bits(at(2u * i + 1u)) << 16u);",
            ),
            (DType::I32, DType::U8) => (
                4,
                "var y = 0u;\n\
                 for (var e = 0u; e < 4u; e++) { y |= (at(4u * i + e) & 255u) << (8u * e); }\no[i] = y;",
            ),
            (DType::I32, DType::Bool) => (
                4,
                "var y = 0u;\n\
                 for (var e = 0u; e < 4u; e++) { y |= u32(at(4u * i + e) != 0u) << (8u * e); }\no[i] = y;",
            ),
            (DType::F16, _) => (1, "o[i] = unpack2x16float(w[i / 2u] >> (i % 2u * 16u)).x;"),
            (DType::BF16, _) => (1, "o[i] = bf16(i);"),
            (DType::U8 | DType::Bool, _) => {
                (1, "o[i] = i32((w[i / 4u] >> (8u * (i % 4u))) & 255u);")
            }
            _ => (
                1,
                "let run = i / 32u;\nlet b = run / RUNS * WORDS;\nlet s = run % RUNS;\n\
                 let e = i % 32u;\nlet c = (codes(b, s, e / 4u) >> (8u * (e % 4u))) & 255u;\n\
                 o[i] = scale(b, s, e / 16u) * (f32(c) - ZERO) + shift(b, s, e / 16u);",
            ),
        };
        let words = len.div_ceil(per);
        let size = grid(words);
        let source = || {
            let input = if from.lane() == from && per == 1 {
                wgsl(from)
            } else {
                "u32"
            };
            let out = if per > 1 { "u32" } else { wgsl(to) };
            let inputs = [("w", input), ("points", "u32")];
            let main = elementwise(out, &inputs[..1 + from.is_grid() as usize], body);
            match (from.lane() == from, per) {
                (true, 1) => main,
                (true, _) => main + PACK_FN + HALF_FN,
                _ => main + &unpack_fn(from),
            }
        };
        let mut inputs = vec![raw(a)];
        if from.is_grid() {
            inputs.push(self.grids());
        }
        self.run(
            &format!("{from:?}_{to:?}"),
            source,
            &inputs,
            vec![size[0] * GROUP as u32, words as u32, len as u32],
            words,
            size,
        )
    }

    fn matmul_packed(&self, a: &Buf, w: &Buf, ty: DType, mkn: [usize; 3]) -> Option<Buf> {
        self.packed_product(a, w, ty, mkn)
    }

    fn unary(&self, op: Unary, a: &Buf, len: usize) -> Buf {
        let (name, expr) = unary_formula(op);
        let c = op.code().1.unwrap_or(0.0);
        let four = [(Of::Four("f32"), raw(a))];
        let each = || {
            let one = format!("fn one(x: f32, c: f32) -> f32 {{ return {expr}; }}\n");
            unary_helpers() + &one
        };
        let body = format!("o[i] = {};", lanes("f32", "one(aa.$, bitcast<f32>(p[3]))"));
        if let Some(y) = self.fours(name, each, &four, Of::Four("f32"), &body, &[c.to_bits()], len) {
            return y;
        }
        let size = grid(len);
        let source = || {
            let body = format!("let c = bitcast<f32>(p[2]);\nlet x = a[i];\no[i] = {expr};");
            unary_helpers() + &elementwise("f32", &[("a", "f32")], &body)
        };
        self.run(
            name,
            source,
            &[raw(a)],
            vec![size[0] * GROUP as u32, len as u32, c.to_bits()],
            len,
            size,
        )
    }

    fn binary(
        &self,
        ty: DType,
        op: Binary,
        a: &Buf,
        b: &Buf,
        shape: &[usize],
        sa: &[usize],
        sb: &[usize],
    ) -> Buf {
        let (name, expr, funcs) = binary_formula(ty, op);
        let ty = wgsl(ty);
        let len: usize = shape.iter().product();
        let size = grid(len);
        let inputs = [("a", ty), ("b", ty)];
        let (sizes, [sa, sb]) = collapse(shape, [sa, sb]);
        let mut params = vec![size[0] * GROUP as u32, len as u32];
        if let Some([x, y]) = in_fours(&sizes, [&sa, &sb], [ty; 2]) {
            let one = || format!("{funcs}fn one(x: {ty}, y: {ty}) -> {ty} {{ return {expr}; }}\n");
            let body = format!("o[i] = {};", lanes(ty, &format!("one({}, {})", lane("aa", x), lane("bb", y))));
            let key = format!("{name}{}", shape_of([x, y]));
            if let Some(z) = self.fours(&key, one, &[(x, raw(a)), (y, raw(b))], Of::Four(ty), &body, &[], len) {
                return z;
            }
        }
        if sizes.len() == 1 && sa[0] == 1 && sb[0] == 1 {
            let source = || {
                elementwise(
                    ty,
                    &inputs,
                    &format!("let x = a[i];\nlet y = b[i];\no[i] = {expr};"),
                ) + funcs
            };
            return self.run(&name, source, &[raw(a), raw(b)], params, len, size);
        }
        params.extend([0, sizes.len() as u32]);
        params.extend(sizes.iter().chain(&sa).chain(&sb).map(|&v| v as u32));
        let source = || {
            let body = format!(
                "let rank = p[3];\nlet x = a[offset(i, 0u, rank, 4u + rank)];\n\
                 let y = b[offset(i, 0u, rank, 4u + 2u * rank)];\no[i] = {expr};"
            );
            elementwise(ty, &inputs, &body) + OFFSET_FN + funcs
        };
        self.run(
            &format!("{name}_bc"),
            source,
            &[raw(a), raw(b)],
            params,
            len,
            size,
        )
    }

    fn compare(&self, ty: DType, how: Relation, [a, b]: [&Buf; 2], shape: &[usize], sa: &[usize], sb: &[usize]) -> Option<Buf> {
        let len: usize = shape.iter().product();
        let words = len.div_ceil(4);
        let size = grid(words);
        let (sizes, strides) = collapse(shape, [sa, sb]);
        let ty = wgsl(ty);
        if let Some([x, y]) = in_fours(&sizes, [&strides[0], &strides[1]], [ty; 2]) {
            let holds = || format!("fn holds(x: {ty}, y: {ty}) -> bool {{ return {}; }}\n", how.text());
            let body = packed(&format!("holds({}, {})", lane("aa", x), lane("bb", y)));
            let key = format!("compare_{how:?}_{ty}{}", shape_of([x, y]));
            let done = self.fours(&key, holds, &[(x, raw(a)), (y, raw(b))], Of::Bytes, &body, &[], len);
            if done.is_some() {
                return done;
            }
        }
        let (flat, params) = places(size[0], [words, len], (sizes, strides));
        let source = || {
            let body = format!(
                "var w = 0u;\nfor (var e = 0u; e < 4u; e++) {{\nlet at = 4u * i + e;\nif (at < p[2]) {{\n\
                 let x = a[{}];\nlet y = b[{}];\nif ({}) {{ w |= 1u << (8u * e); }}\n}}\n}}\no[i] = w;",
                place(flat, "at", 0),
                place(flat, "at", 1),
                how.text()
            );
            elementwise("u32", &[("a", ty), ("b", ty)], &body) + OFFSET_FN
        };
        let key = format!("compare_{how:?}_{ty}{}", if flat { "" } else { "_at" });
        Some(self.run(&key, source, &[raw(a), raw(b)], params, words, size))
    }

    fn choose(&self, c: &Buf, [a, b]: [&Buf; 2], shape: &[usize], strides: [&[usize]; 3]) -> Option<Buf> {
        let len = shape.iter().product();
        let size = grid(len);
        let (sizes, strides) = collapse(shape, strides);
        if strides[0] == [1]
            && let Some([x, y]) = in_fours(&sizes, [&strides[1], &strides[2]], ["u32"; 2])
        {
            let side = |name: &str, of: Of| if let Of::Same(_) | Of::Each { .. } = of { format!("vec4<u32>({name})") } else { name.into() };
            let body = format!(
                "o[i] = select({}, {}, (vec4<u32>(aa) & vec4<u32>(255u, 65280u, 16711680u, 4278190080u)) != vec4<u32>(0u));",
                side("cc", y),
                side("bb", x)
            );
            let key = format!("choose{}", shape_of([x, y]));
            let inputs = [(Of::Bytes, raw(c)), (x, raw(a)), (y, raw(b))];
            let done = self.fours(&key, String::new, &inputs, Of::Four("u32"), &body, &[], len);
            if done.is_some() {
                return done;
            }
        }
        let (flat, params) = places(size[0], [len, 0], (sizes, strides));
        let source = || {
            let body = format!(
                "let at = {};\nif (((c[at / 4u] >> (8u * (at % 4u))) & 255u) != 0u) {{ o[i] = a[{}]; }} else {{ o[i] = b[{}]; }}",
                place(flat, "i", 0),
                place(flat, "i", 1),
                place(flat, "i", 2),
            );
            elementwise("u32", &[("c", "u32"), ("a", "u32"), ("b", "u32")], &body) + OFFSET_FN
        };
        let key = if flat { "choose" } else { "choose_at" };
        Some(self.run(key, source, &[raw(c), raw(a), raw(b)], params, len, size))
    }

    fn curve(&self, c: Bent, x: &Buf, g: Option<&Buf>, len: usize) -> Option<Buf> {
        let name = c.curve.function();
        let functions = || curve_helpers().concat() + &c.curve.wgsl();
        let y = lanes("f32", &format!("{name}(aa.$, bitcast<f32>(p[4]), bitcast<f32>(p[5]), bitcast<f32>(p[6]))"));
        let body = match g {
            Some(_) => format!("o[i] = bitcast<vec4<f32>>(bitcast<vec4<u32>>({y}) ^ vec4<u32>(p[3])) * bb;"),
            None => format!("o[i] = {y};"),
        };
        let inputs: Vec<_> = std::iter::once(x).chain(g).map(|b| (Of::Four("f32"), raw(b))).collect();
        let mut params = vec![0];
        params.extend(c.k.map(f32::to_bits));
        let done = self.fours(&name, functions, &inputs, Of::Four("f32"), &body, &params, len);
        if done.is_some() {
            return done;
        }
        let size = grid(len);
        let source = || {
            // The slope goes through its bits, as in a generated kernel: no compiler joins it with
            // the product.
            let y = format!("{name}(a[i], bitcast<f32>(p[3]), bitcast<f32>(p[4]), bitcast<f32>(p[5]))");
            let (inputs, body) = match g {
                Some(_) => (2, format!("o[i] = bitcast<f32>(bitcast<u32>({y}) ^ p[2]) * b[i];")),
                None => (1, format!("o[i] = {y};")),
            };
            curve_helpers().concat() + &c.curve.wgsl() + &elementwise("f32", &[("a", "f32"), ("b", "f32")][..inputs], &body)
        };
        let mut params = vec![size[0] * GROUP as u32, len as u32, 0];
        params.extend(c.k.map(f32::to_bits));
        let inputs: Vec<_> = std::iter::once(x).chain(g).map(raw).collect();
        Some(self.run(&name, source, &inputs, params, len, size))
    }

    fn halves(&self, f: Small, ty: DType, x: &Buf, y: Option<&Buf>, len: usize) -> Option<Buf> {
        self.small(f, ty, x, y, len)
    }
    fn halves_turned(&self, f: Small, ty: DType, x: &Buf, turn: &[u32; 12], len: usize) -> Option<Buf> {
        self.small_turned(f, ty, x, turn, len)
    }

    fn pair(&self, f: Pair, [a, b]: [&Buf; 2], at: [usize; 2], shape: &[usize], sa: &[usize], sb: &[usize]) -> Option<Buf> {
        let name = f.function();
        let len: usize = shape.iter().product();
        let size = grid(len);
        let (sizes, [sa, sb]) = collapse(shape, [sa, sb]);
        if at == [0, 0]
            && let Some([x, y]) = in_fours(&sizes, [&sa, &sb], ["f32"; 2])
        {
            let functions = || curve_helpers().concat() + &f.wgsl();
            let body = format!("o[i] = {};", lanes("f32", &format!("{name}({}, {})", lane("aa", x), lane("bb", y))));
            let key = format!("{name}{}", shape_of([x, y]));
            let done = self.fours(&key, functions, &[(x, raw(a)), (y, raw(b))], Of::Four("f32"), &body, &[], len);
            if done.is_some() {
                return done;
            }
        }
        // Lines of whole fours at the same distance in both, as the halves of a gated unit are.
        let lines = match (&sizes[..], &sa[..], &sb[..]) {
            (&[run], &[1], &[1]) => Some([run, run]),
            (&[_, run], &[far, 1], &[other, 1]) if far == other && far >= run => Some([run, far]),
            _ => None,
        };
        if let Some([run, far]) = lines.filter(|l| l.iter().chain(&at).all(|v| v.is_multiple_of(4))) {
            let functions = || curve_helpers().concat() + &f.wgsl();
            let y = lanes("f32", &format!("{name}(x.$, y.$)"));
            let body = format!("let k = i + i / p[3] * p[4];\nlet x = a[k + p[5]];\nlet y = b[k + p[6]];\no[i] = {y};");
            let params = [run, far - run, at[0], at[1]].map(|v| (v / 4) as u32);
            let inputs = [a, b].map(|b| (Of::Four("f32"), raw(b)));
            let done = self.fours(&format!("{name}_lines"), functions, &inputs, Of::Four("f32"), &body, &params, len);
            if done.is_some() {
                return done;
            }
        }
        let dense = at == [0, 0] && sizes.len() == 1 && sa[0] == 1 && sb[0] == 1;
        let source = || {
            let (body, more) = if dense {
                (format!("o[i] = {name}(a[i], b[i]);"), "")
            } else {
                let at = format!(
                    "let rank = p[3];\nlet x = a[offset(i, p[2], rank, 4u + rank)];\n\
                     let y = b[offset(i, p[4u + 3u * rank], rank, 4u + 2u * rank)];\no[i] = {name}(x, y);"
                );
                (at, OFFSET_FN)
            };
            curve_helpers().concat() + &f.wgsl() + more + &elementwise("f32", &[("a", "f32"), ("b", "f32")], &body)
        };
        let mut params = vec![size[0] * GROUP as u32, len as u32];
        if !dense {
            // `offset` finds the sizes from word 4 on.
            params.extend([at[0], sizes.len()].map(|v| v as u32));
            params.extend(sizes.iter().chain(&sa).chain(&sb).chain(&at[1..]).map(|&v| v as u32));
        }
        let key = if dense { name.clone() } else { format!("{name}_at") };
        Some(self.run(&key, source, &[raw(a), raw(b)], params, len, size))
    }

    fn reduce(&self, ty: DType, op: Reduce, a: &Buf, outer: usize, n: usize, inner: usize) -> Buf {
        let done = self.aggregate_lines(a, &Aggregate::of(ty, op, [outer, n, inner]));
        // Lines without elements.
        done.unwrap_or_else(|| self.upload(vec![0; outer * inner]))
    }

    /// As [`Gpu::reduce`], but each invocation keeps the position of the best of its part. The
    /// passes after the first compare the values at the positions the one before found.
    fn arg_extreme(&self, ty: DType, a: &Buf, outer: usize, n: usize, inner: usize, min: bool) -> Option<Buf> {
        if self.orders && inner == 1 && outer * n > 0 {
            return Some(self.arg_lines(ty, a, outer, n, min));
        }
        let float = ty == DType::F32;
        let ty = wgsl(ty);
        let cmp = if min { "<" } else { ">" };
        let better = if float {
            format!("!is_nan(best) && (is_nan(v) || v {cmp} best)")
        } else {
            format!("v {cmp} best")
        };
        let key = format!("arg_{ty}_{min}");
        let (mut found, mut count): (Option<Buf>, usize) = (None, n);
        loop {
            let parts = count.div_ceil(REDUCE_FAN);
            let len = outer * parts * inner;
            let size = grid(len);
            let source = || {
                elementwise(
                    "u32",
                    &[("a", ty), ("c", "u32")],
                    &format!(
                        "let n = p[2]; let inner = p[3]; let parts = p[4]; let all = p[5];\n\
                         let col = i % inner; let part = (i / inner) % parts; let row = i / inner / parts;\n\
                         let first = part * {REDUCE_FAN}u; let last = min(first + {REDUCE_FAN}u, n);\n\
                         var at = first;\nif (p[6] == 0u) {{ at = c[(row * n + first) * inner + col]; }}\n\
                         var best = a[(row * all + at) * inner + col];\n\
                         for (var j = first + 1u; j < last; j++) {{\n\
                         var k = j;\nif (p[6] == 0u) {{ k = c[(row * n + j) * inner + col]; }}\n\
                         let v = a[(row * all + k) * inner + col];\n\
                         if ({better}) {{ best = v; at = k; }}\n}}\no[i] = at;"
                    ),
                ) + if float { NAN_FN } else { "" }
            };
            let params = vec![
                size[0] * GROUP as u32,
                len as u32,
                count as u32,
                inner as u32,
                parts as u32,
                n as u32,
                found.is_none() as u32,
            ];
            // The first pass has no candidates to read; `a` stands in for them.
            let candidates = raw(found.as_ref().unwrap_or(a));
            found = Some(self.run(&key, source, &[raw(a), candidates], params, len, size));
            count = parts;
            if count <= 1 {
                return found;
            }
        }
    }

    fn aggregate(&self, a: &Buf, s: &Aggregate) -> Option<Buf> {
        self.aggregate_lines(a, s)
    }

    fn gather(&self, a: &Buf, v: &View) -> Buf {
        let len = v.len();
        let size = grid(len);
        let (sizes, [st]) = collapse(&v.sizes, [&v.strides]);
        if len > 0 && st.iter().all(|&s| s == 0) {
            // One value for all, as the gradient of a sum has it: nothing to work out for each element.
            let size = grid_in(WIDE_GROUP, len);
            let params = vec![size[0] * WIDE_GROUP as u32, len as u32, v.offset as u32];
            let source = || elementwise_in(WIDE_GROUP, "u32", &[("a", "u32")], "o[i] = a[p[2]];");
            return self.run("gather_one", source, &[raw(a)], params, len, size);
        }
        if let Some(b) = self.gather_tiles(a, v.offset, &sizes, &st) {
            return b;
        }
        let mut params = vec![
            size[0] * GROUP as u32,
            len as u32,
            v.offset as u32,
            sizes.len() as u32,
        ];
        params.extend(sizes.iter().chain(&st).map(|&v| v as u32));
        let source = || {
            elementwise(
                "u32",
                &[("a", "u32")],
                "o[i] = a[offset(i, p[2], p[3], 4u + p[3])];",
            ) + OFFSET_FN
        };
        self.run("gather", source, &[raw(a)], params, len, size)
    }

    fn scatter(&self, a: &Buf, v: &View, len: usize) -> Buf {
        // Runs over the output: an element is inside the view when every stride, largest first,
        // divides out with an in-range index. Holds for the box-shaped views `Tensor` builds.
        let size = grid(len);
        let mut dims: Vec<(usize, usize)> = v
            .sizes
            .iter()
            .copied()
            .zip(v.strides.iter().copied())
            .collect();
        dims.retain(|d| d.0 != 1);
        assert!(super::is_box(&dims), "scatter needs a non-overlapping row-major view");
        let mut params = vec![
            size[0] * GROUP as u32,
            len as u32,
            v.offset as u32,
            dims.len() as u32,
        ];
        params.extend(dims.iter().map(|d| d.0 as u32));
        params.extend(dims.iter().map(|d| d.1 as u32));
        let source = || {
            elementwise(
                "u32",
                &[("a", "u32")],
                "let rank = p[3];\no[i] = 0u;\nif (i < p[2]) { return; }\nvar r = i - p[2];\nvar src = 0u;\n\
                 for (var d = 0u; d < rank; d++) {\n\
                   let q = r / p[4u + rank + d];\n if (q >= p[4u + d]) { return; }\n\
                   r -= q * p[4u + rank + d];\n src = src * p[4u + d] + q;\n}\n\
                 if (r == 0u) { o[i] = a[src]; }",
            )
        };
        self.run("scatter", source, &[raw(a)], params, len, size)
    }

    fn set_tf32(&self, on: bool) -> bool {
        self.tf32.store(on && self.units.is_some(), Ordering::Relaxed);
        self.units.is_some()
    }
    fn tf32(&self) -> bool {
        self.tf32.load(Ordering::Relaxed)
    }
    fn half_products(&self, _ty: DType) -> bool {
        self.units.is_some()
    }
    fn matmul_half(&self, a: &Buf, b: &Buf, types: [DType; 2], d: MatMul) -> Option<Buf> {
        self.units_matmul(a, b, types, d)
    }
    fn conv(&self, a: &Buf, b: &Buf, types: [DType; 2], c: &Convolution, pass: Pass) -> Option<Buf> {
        let whole = pass == Pass::Forward && (types[0] != DType::F32 || self.tf32());
        if whole { self.units_conv(a, b, types, c) } else { None }
    }

    fn matmul(&self, a: &Buf, b: &Buf, d: MatMul) -> Buf {
        if d.k == 1 && d.batch == 1 && d.m > 1 && d.n > 1 {
            // Every number by every other: four at a time, which is as fast as memory.
            let [sa, sb] = [[1, 0], [0, 1]];
            return Backend::binary(self, DType::F32, Binary::Mul, a, b, &[d.m, d.n], &sa, &sb);
        }
        if let Some(y) = self.vector_product(a, b, &d) {
            return y;
        }
        if self.tf32()
            && units::pays(&d, self.roomy)
            && let Some(y) = self.units_matmul(a, b, [DType::F32; 2], d)
        {
            return y;
        }
        if !self.integrated
            && !self.software
            && small_product::pays(&d)
            && let Some(y) = self.custom(small_product::kernel(), &[a, b], &small_product::params(&d), d.m * d.n)
        {
            return y;
        }
        if let Some(y) = self.long_product(a, b, &d) {
            return y;
        }
        if let Some(y) = self.turned_product(a, b, &d) {
            return y;
        }
        self.product(a, b, &d)
    }

    fn select(&self, a: &Buf, idx: &[u32], width: usize) -> Buf {
        self.select_indexed(a, &self.upload(idx.to_vec()), idx.len(), width).unwrap()
    }

    fn select_indexed(&self, a: &Buf, idx: &Buf, count: usize, width: usize) -> Option<Buf> {
        let len = count * width;
        let size = grid(len);
        let source = || {
            elementwise(
                "u32",
                &[("a", "u32"), ("idx", "u32")],
                "o[i] = a[idx[i / p[2]] * p[2] + i % p[2]];",
            )
        };
        Some(self.run(
            "select",
            source,
            &[raw(a), raw(idx)],
            vec![size[0] * GROUP as u32, len as u32, width as u32],
            len,
            size,
        ))
    }

    fn select_reduce(&self, op: Reduce, a: &Buf, idx: &[u32], rows: usize, width: usize) -> Buf {
        self.reduce_groups(op, a, &self.upload(group_rows(idx, rows)), rows, width)
    }

    fn group(&self, idx: &Buf, count: usize, rows: usize) -> Option<Buf> {
        let order = if self.orders && count > 0 {
            // Numbers of rows leave the highest bytes at 0.
            let digits = (usize::BITS - rows.leading_zeros()).div_ceil(8).clamp(2, 4) as usize;
            let s = Sort { ty: DType::I32, lines: 1, n: count, first: 0, count, descending: false };
            let [_, order] = self.sort_digits(idx, &s, false, digits);
            order
        } else {
            self.argsort(idx, 1, count)?
        };
        let len = rows + 1 + count;
        let size = grid(len);
        let source = || {
            elementwise(
                "u32",
                &[("order", "u32"), ("idx", "u32")],
                "let rows = p[2];\nif (i > rows) { o[i] = order[i - rows - 1u]; return; }\n\
                 // The first in order whose row is not below `i`.\n\
                 var lo = 0u; var hi = p[3];\n\
                 while (lo < hi) { let m = (lo + hi) / 2u; if (idx[order[m]] < i) { lo = m + 1u; } else { hi = m; } }\n\
                 o[i] = lo;",
            )
        };
        let params = vec![size[0] * GROUP as u32, len as u32, rows as u32, count as u32];
        Some(self.run("group", source, &[raw(&order), raw(idx)], params, len, size))
    }

    fn reduce_groups(&self, op: Reduce, a: &Buf, groups: &Buf, rows: usize, width: usize) -> Buf {
        let len = rows * width;
        let size = grid(len);
        let step = match op {
            Reduce::Sum => "acc + v",
            Reduce::Prod => "acc * v",
            Reduce::Max => "mx(acc, v)",
            Reduce::Min => "mn(acc, v)",
        };
        let source = || {
            let body = format!(
                "let row = i / p[2]; let col = i % p[2];\nvar acc = bitcast<f32>(p[4]);\n\
                 for (var j = t[row]; j < t[row + 1u]; j++) {{\n\
                 let v = a[t[p[3] + 1u + j] * p[2] + col]; acc = {step};\n}}\no[i] = acc;"
            );
            elementwise("f32", &[("a", "f32"), ("t", "u32")], &body) + NAN_FN
        };
        let params = vec![
            size[0] * GROUP as u32,
            len as u32,
            width as u32,
            rows as u32,
            op.identity().to_bits(),
        ];
        self.run(&format!("groups_{op:?}"), source, &[raw(a), raw(groups)], params, len, size)
    }

    fn last_writer(&self, idx: &Buf, count: usize, rows: usize) -> Option<Buf> {
        let size = grid(rows);
        let params = vec![size[0] * GROUP as u32, rows as u32];
        let out = self.run("iota", || elementwise("u32", &[], "o[i] = i;"), &[], params, rows, size);
        // `rows + i` is above every number already there, and the last one is the largest.
        let size = grid(count);
        let source = || elementwise("atomic<u32>", &[("idx", "u32")], "atomicMax(&o[idx[i]], p[2] + i);");
        let params = vec![size[0] * GROUP as u32, count as u32, rows as u32];
        self.run_into("last_writer", source, raw(&out), &[raw(idx)], params, size);
        Some(out)
    }

    fn sort(&self, a: &Buf, s: &Sort) -> Option<[Buf; 2]> {
        self.orders.then(|| self.sort_lines(a, s, true))
    }
    fn number_runs(&self, ty: DType, sorted: &Buf, n: usize) -> Option<Buf> {
        (self.orders && n > 0).then(|| self.run_numbers(ty, sorted, n))
    }
    fn undo_sort(&self, order: &Buf, run: &Buf, n: usize, runs: usize) -> Option<[Buf; 2]> {
        (self.orders && n > 0 && runs > 0).then(|| self.run_places(order, run, n, runs))
    }
    fn scan(&self, a: &Buf, s: &Scan) -> Option<Buf> {
        self.orders.then(|| self.scan_lines(a, s))
    }
    fn running_extreme(&self, ty: DType, a: &Buf, shape: [usize; 3], min: bool) -> Option<[Buf; 2]> {
        self.orders.then(|| self.extreme_lines(ty, a, shape, min))
    }

    /// Without room for the shaders of `order`, merges sorted runs, twice as long after each pass.
    /// Every invocation finds the element that lands on its position by bisection.
    fn argsort(&self, keys: &Buf, lines: usize, n: usize) -> Option<Buf> {
        if self.orders && lines * n > 0 {
            let s = Sort { ty: DType::I32, lines, n, first: 0, count: n, descending: false };
            let [_, order] = self.sort_lines(keys, &s, false);
            return Some(order);
        }
        let len = lines * n;
        let size = grid(len);
        let source = || {
            elementwise(
                "u32",
                &[("a", "u32"), ("keys", "i32")],
                "let n = p[2]; let w = p[3];\nlet line = i / n * n; let at = i - line;\n\
                 let start = at - at % (2u * w); let mid = min(start + w, n); let end = min(mid + w, n);\n\
                 let d = at - start; let na = mid - start; let nb = end - mid;\n\
                 // How many of the first `d` come from the first run.\n\
                 var lo = d - min(d, nb); var hi = min(d, na);\n\
                 while (lo < hi) {\n\
                 let m = (lo + hi) / 2u;\n\
                 if (key(line, start + m) <= key(line, mid + d - 1u - m)) { lo = m + 1u; } else { hi = m; }\n}\n\
                 let x = start + lo; let y = mid + d - lo;\n\
                 if (lo < na && (d - lo >= nb || key(line, x) <= key(line, y))) { o[i] = item(line, x); }\n\
                 else { o[i] = item(line, y); }",
            ) + "
fn item(line: u32, at: u32) -> u32 {
    // Before the first pass every element is in its place.
    if (p[3] == 1u) { return at; }
    return a[line + at];
}
fn key(line: u32, at: u32) -> i32 { return keys[line + item(line, at)]; }
"
        };
        let mut order: Option<Buf> = None;
        let mut width = 1;
        while width < n || order.is_none() {
            let params = vec![size[0] * GROUP as u32, len as u32, n as u32, width as u32];
            let from = raw(order.as_ref().unwrap_or(keys));
            order = Some(self.run("merge", source, &[from, raw(keys)], params, len, size));
            width *= 2;
        }
        order
    }

    /// A workgroup per row, whose invocations find the maximum and the sum together.
    fn softmax(&self, a: &Buf, outer: usize, n: usize, inner: usize, log: bool) -> Option<Buf> {
        if outer * n * inner == 0 {
            return None;
        }
        let row = RowNorm {
            kind: if log { NormKind::LogSoftmax } else { NormKind::Softmax },
            ty: DType::F32,
            rows: outer,
            n,
            eps: 0.0,
            scale: None,
            shift: None,
            weights: DType::F32,
        };
        if inner == 1
            && let Some(y) = self.norm_teams(a, &row)
        {
            return Some(y);
        }
        if inner != 1 {
            return self.softmax_columns(a, [outer, n, inner], log);
        }
        if log {
            return Some(self.log_softmax_rows(a, outer, n));
        }
        let x = outer.min(MAX_GROUPS);
        let size = [x as u32, outer.div_ceil(x) as u32, 1];
        let source = || {
            let total = |init: &str, step: &str, join: &str| {
                format!(
                    "acc = {init};\n\
                     for (var j = t; j < n; j += {GROUP}u) {{ let v = a[at + j]; {step} }}\n\
                     part[t] = acc;\nworkgroupBarrier();\n\
                     for (var s = {GROUP}u / 2u; s > 0u; s /= 2u) {{\n\
                     if (t < s) {{ part[t] = {join}; }}\nworkgroupBarrier();\n}}\n"
                )
            };
            header("f32", &[("a", "f32")])
                + &format!(
                    "var<workgroup> part: array<f32, {GROUP}>;\n\
                     @compute @workgroup_size({GROUP})\n\
                     fn main(@builtin(workgroup_id) g: vec3<u32>, @builtin(local_invocation_index) t: u32) {{\n\
                     let row = g.x + g.y * p[0]; let n = p[2];\n\
                     let at = min(row, p[1] - 1u) * n;\nvar acc = 0.0;\n\
                     {}let m = part[0];\nworkgroupBarrier();\n{}let inv = 1.0 / part[0];\n\
                     if (row >= p[1]) {{ return; }}\n\
                     for (var j = t; j < n; j += {GROUP}u) {{ o[at + j] = exp(a[at + j] - m) * inv; }}\n}}",
                    total("a[at]", "acc = max(acc, v);", "max(part[t], part[t + s])"),
                    total("0.0", "acc += exp(v - m);", "part[t] + part[t + s]"),
                )
        };
        let params = vec![x as u32, outer as u32, n as u32];
        Some(self.run("softmax", source, &[raw(a)], params, outer * n, size))
    }

    fn write(&self, dst: &mut Buf, src: &Buf, v: &View) -> bool {
        // Dispatches run in order, so only a handle somebody else keeps could see the change.
        if !owned(dst) {
            return false;
        }
        let size = grid(v.len());
        let (sizes, [st]) = collapse(&v.sizes, [&v.strides]);
        let head = [size[0] as usize * GROUP, v.len(), v.offset, sizes.len()];
        let params = head.iter().chain(&sizes).chain(&st).map(|&v| v as u32).collect();
        let source = || {
            elementwise("u32", &[("a", "u32")], "o[offset(i, p[2], p[3], 4u + p[3])] = a[i];") + OFFSET_FN
        };
        self.run_into("write", source, raw(dst), &[raw(src)], params, size);
        true
    }

    fn optimize(&self, s: &super::Step, w: &mut Buf, states: &mut [&mut Buf], g: &Buf, len: usize) -> bool {
        for b in states.iter_mut() {
            if Arc::get_mut(b).is_none() {
                **b = self.gather(b, &View::whole(len));
            }
        }
        let new = Arc::get_mut(w).is_none().then(|| Arc::new(self.alloc(len)) as Buf);
        let size = grid(len);
        let mut params = vec![size[0] * GROUP as u32, len as u32];
        params.extend(s.params());
        let mut inputs: Vec<&wgpu::Buffer> = states.iter().map(|b| raw(b)).collect();
        inputs.push(raw(g));
        if new.is_some() {
            inputs.push(raw(w));
        }
        let (count, in_place) = (states.len(), new.is_none());
        let key = ["optimize_new", "optimize"][in_place as usize].to_string() + &count.to_string();
        let source = || super::Step::wgsl(count, in_place, GROUP);
        self.run_into(&key, source, raw(new.as_ref().unwrap_or(w)), &inputs, params, size);
        if let Some(new) = new {
            *w = new;
        }
        true
    }

    fn rms_norm(&self, x: &Buf, scale: Option<&Buf>, rows: usize, n: usize, eps: f32) -> Option<Buf> {
        let row = RowNorm { kind: NormKind::Rms, ty: DType::F32, rows, n, eps, scale, shift: None, weights: DType::F32 };
        if let Some(y) = self.norm_teams(x, &row) {
            return Some(y);
        }
        let across = rows.min(MAX_GROUPS);
        let size = [across as u32, rows.div_ceil(across.max(1)) as u32, 1];
        let source = || {
            header("f32", &[("a", "f32"), ("w", "f32")][..1 + scale.is_some() as usize])
                + &format!(
                    "var<workgroup> part: array<f32, {GROUP}>;
@compute @workgroup_size({GROUP})
fn main(@builtin(workgroup_id) g: vec3<u32>, @builtin(local_invocation_index) t: u32) {{
    let row = g.x + g.y * p[0];
    let n = p[2];
    let at = min(row, p[1] - 1u) * n;
    var s = 0.0;
    for (var j = t; j < n; j += {GROUP}u) {{ s += a[at + j] * a[at + j]; }}
    part[t] = s;
    workgroupBarrier();
    for (var h = {GROUP}u / 2u; h > 0u; h /= 2u) {{
        if (t < h) {{ part[t] += part[t + h]; }}
        workgroupBarrier();
    }}
    let r = 1.0 / sqrt(part[0] / f32(n) + bitcast<f32>(p[3]));
    if (row >= p[1]) {{ return; }}
    for (var j = t; j < n; j += {GROUP}u) {{ o[at + j] = a[at + j] * r{}; }}
}}",
                    if scale.is_some() { " * w[j]" } else { "" }
                )
        };
        let params = vec![across as u32, rows as u32, n as u32, eps.to_bits()];
        let inputs: Vec<_> = std::iter::once(x).chain(scale).map(raw).collect();
        let key = if scale.is_some() { "rms_norm_scale" } else { "rms_norm" };
        Some(self.run(key, source, &inputs, params, rows * n, size))
    }

    fn rope(&self, x: &Buf, cos: &Buf, sin: &Buf, r: &Rotary) -> Option<Buf> {
        let len = r.outer * r.time * r.d;
        let size = grid(len);
        let source = || {
            let (second, step, pair) = if r.interleaved {
                ("e % 2u == 1u", "1u", "e / 2u")
            } else {
                ("e >= pairs", "pairs", "e % pairs")
            };
            elementwise(
                "f32",
                &[("a", "f32"), ("c", "f32"), ("s", "f32")],
                &format!(
                    "let pairs = p[4];
let e = i % p[2];
let x = a[i];
if (e >= 2u * pairs) {{ o[i] = x; return; }}
let at = i / p[2] % p[3] * pairs + {pair};
if ({second}) {{ o[i] = x * c[at] + a[i - {step}] * s[at]; }}
else {{ o[i] = x * c[at] - a[i + {step}] * s[at]; }}"
                ),
            )
        };
        let params = [size[0] as usize * GROUP, len, r.d, r.time, r.dims / 2].map(|v| v as u32).to_vec();
        let key = if r.interleaved { "rope_pairs" } else { "rope_halves" };
        Some(self.run(key, source, &[raw(x), raw(cos), raw(sin)], params, len, size))
    }

    fn swiglu(&self, gate: &Buf, up: &Buf, len: usize) -> Option<Buf> {
        let size = grid(len);
        // The exponential of a large number may not be infinite here, so it is never asked for.
        let body = "let e = exp(-abs(a[i])); o[i] = a[i] * (select(1.0, e, a[i] < 0.0) / (1.0 + e)) * b[i];";
        let source = || elementwise("f32", &[("a", "f32"), ("b", "f32")], body);
        let params = vec![size[0] * GROUP as u32, len as u32];
        Some(self.run("swiglu", source, &[raw(gate), raw(up)], params, len, size))
    }

    /// As `gated_delta` in `native/layers.c`: an invocation for each column of the state of a head.
    fn gated_delta(&self, [q, k, v]: [&Buf; 3], [decay, gain]: [&Buf; 2], state: &Buf, d: Delta) -> Option<Buf> {
        let Delta { heads, time, dk, dv } = d;
        let size = grid(heads * dv);
        let source = || {
            elementwise(
                "f32",
                &["q", "k", "x", "decay", "gain", "s0"].map(|name| (name, "f32")),
                "let time = p[3]; let n = p[4]; let w = p[5];
let h = i / w; let j = i % w;
let s = (p[2] * time + h * n) * w + j;
let y = h * time * w + j;
for (var e = 0u; e < n; e++) { o[s + e * w] = s0[(h * n + e) * w + j]; }
for (var t = 0u; t < time; t++) {
    let row = (h * time + t) * n;
    let keep = decay[h * time + t];
    var old = 0.0;
    for (var e = 0u; e < n; e++) { old += k[row + e] * o[s + e * w]; }
    old = (x[y + t * w] - keep * old) * gain[h * time + t];
    var sum = 0.0;
    for (var e = 0u; e < n; e++) {
        let now = keep * o[s + e * w] + k[row + e] * old;
        o[s + e * w] = now;
        sum += q[row + e] * now;
    }
    o[y + t * w] = sum;
}",
            )
        };
        let params = [size[0] as usize * GROUP, heads * dv, heads, time, dk, dv].map(|v| v as u32).to_vec();
        let inputs = [q, k, v, decay, gain, state].map(raw);
        Some(self.run("gated_delta", source, &inputs, params, heads * (time + dk) * dv, size))
    }

    /// Few queries take a workgroup each. Many go through matrix products.
    fn attention(&self, q: &Buf, k: &Buf, v: &Buf, a: &Attention) -> Option<Buf> {
        let &Attention { batch, heads, kv_heads, tq, tk, room, d, .. } = a;
        if a.visible(0) == 0 {
            return None;
        }
        if tq >= MANY_QUERIES || !d.is_multiple_of(4) || d / 4 > GROUP {
            return Some(self.attention_many(q, k, v, a));
        }
        let rows = "let heads = p[4]; let kv = p[5]; let tq = p[6];
    let head = line / tq;
    let seen = select(p[7], p[7] - tq + line % tq + 1u, p[9] == 1u);
    let first = (head / heads * kv + head % heads / (heads / kv)) * p[8] * quads;";
        let shape = [heads, kv_heads, tq, tk, room, a.causal as usize];
        Some(self.attend([q, k, v], None, (a.dtype, a.scale), [batch * heads * tq, d], rows, &shape))
    }

    fn attends_blocks(&self, dtype: DType) -> bool {
        dtype == DType::Q8_0
    }
    fn attention_rows(&self, q: &Buf, k: &Buf, v: &Buf, at: &Buf, a: &RowAttention) -> Option<Buf> {
        let &RowAttention { heads, kv_heads, n, room, d, .. } = a;
        if !d.is_multiple_of(4) || d / 4 > GROUP {
            return None;
        }
        let rows = "let i = line % p[4];
    let seen = places[2u * i + 1u];
    let first = (line / p[4] / p[5] * p[6] + places[2u * i]) * quads;";
        let shape = [n, heads / kv_heads, room];
        Some(self.attend([q, k, v], Some(at), (a.dtype, a.scale), [heads * n, d], rows, &shape))
    }

    fn write_rows(&self, dst: &mut Buf, src: &Buf, at: &Buf, [heads, n, room, width]: [usize; 4]) -> bool {
        if !owned(dst) {
            return false;
        }
        let words = heads * n * width;
        let size = grid(words);
        let source = || {
            let body = "let row = i / p[4]; let r = row % p[2];
o[(row / p[2] * p[3] + places[2u * r] + places[2u * r + 1u] - 1u) * p[4] + i % p[4]] = a[i];";
            elementwise("u32", &[("a", "u32"), ("places", "u32")], body)
        };
        let params = [size[0] as usize * GROUP, words, n, room, width].map(|v| v as u32).to_vec();
        self.run_into("write_rows", source, raw(dst), &[raw(src), raw(at)], params, size);
        true
    }

    fn concat(&self, a: &Buf, b: &Buf, outer: usize, na: usize, nb: usize) -> Option<Buf> {
        self.custom(super::movement::join(), &[a, b], &[na as u32, nb as u32, 0, 0], outer * (na + nb))
    }

    fn conv2d(&self, x: &Buf, weight: &Buf, c: Conv) -> Option<Buf> {
        self.conv_in_place(x, weight, c.into())
    }
    fn conv2d_input_grad(&self, g: &Buf, weight: &Buf, c: Conv) -> Option<Buf> {
        self.conv_input_grad(g, weight, c.into())
    }
    fn conv2d_weight_grad(&self, g: &Buf, x: &Buf, c: Conv) -> Option<Buf> {
        self.conv_weight_grad(g, x, c.into())
    }
    fn convolution(&self, a: &Buf, b: &Buf, c: &Convolution, pass: Pass) -> Option<Buf> {
        self.convolution_pass(a, b, c, pass)
    }
    fn convolve(&self, a: &Buf, b: &Buf, f: Fold, [out, groups]: [usize; 2], pass: Pass) -> Option<Buf> {
        let c = planar::Planar::from_fold(f, out, groups)?;
        match pass {
            Pass::Forward => self.conv_in_place(a, b, c),
            Pass::InputGrad => self.conv_input_grad(a, b, c),
            Pass::WeightGrad => self.conv_weight_grad(a, b, c),
        }
    }
    fn resample(&self, a: &Buf, planes: usize, axes: [&Taps; 2], factor: f32) -> Option<Buf> {
        Some(self.resampled(a, planes, axes, factor))
    }
    fn max_pool2d(&self, x: &Buf, w: Windows) -> Option<Buf> {
        Some(self.pool_max(x, w))
    }
    fn max_pool2d_grad(&self, x: &Buf, y: &Buf, g: &Buf, w: Windows) -> Option<Buf> {
        Some(self.pool_grad(x, y, g, w))
    }
    fn max_positions(&self, a: &Buf, windows: &[u32; 12], len: usize) -> Option<[Buf; 2]> {
        self.window_both(a, windows, len)
    }
    fn depthwise(&self, a: &Buf, b: &Buf, f: Fold, pass: Pass) -> Option<Buf> {
        Some(self.depthwise_pass(a, b, f, pass))
    }
    fn norm_rows(&self, a: &Buf, s: &RowNorm) -> Option<Buf> {
        self.norm_teams(a, s)
    }
    fn normalize(&self, a: &Buf, rows: usize, n: usize, eps: f32) -> Option<Buf> {
        self.normalize_rows(a, rows, n, eps, None)
    }
    fn normalize_scaled(&self, a: &Buf, rows: usize, n: usize, eps: f32, s: Scaling) -> Option<Buf> {
        self.normalize_rows(a, rows, n, eps, Some(s))
    }
    fn lstm_cell(&self, gates: &Buf, c: &Buf, peephole: Option<&Buf>, batch: usize, hidden: usize) -> Option<Buf> {
        Some(self.lstm_step(gates, c, peephole, batch, hidden))
    }
    fn recurrent(&self, z: &Buf, w: &Buf, bias: &Buf, state: [&Buf; 2], r: Recurrence) -> Option<Buf> {
        self.recurrent_layer(z, w, bias, state, r)
    }
    fn recurrent_grad(&self, kept: &Buf, w: &Buf, grad: &Buf, r: Recurrence) -> Option<Buf> {
        self.recurrent_slopes(kept, w, grad, r)
    }
    fn recurrent_kept(&self, z: &Buf, w: &Buf, bias: &Buf, state: [&Buf; 2], r: Recurrence) -> Option<[Buf; 2]> {
        self.whole_kept(z, w, bias, state, r)
    }
    fn recurrent_kept_grad(&self, kept: &Buf, w: &Buf, grad: &Buf, r: Recurrence) -> Option<[Buf; 3]> {
        Some(self.whole_kept_slopes(kept, w, grad, r))
    }
    fn lstm(&self, z: &Buf, w: &Buf, state: [&Buf; 2], s: Sequence) -> Option<Buf> {
        let Sequence { batch, time, hidden, dirs, reverse } = s;
        if self.fits_whole(Recurrence { cell: Cell::Lstm, batch, time, hidden, reverse, dirs, keep: false }) {
            // `Backend::recurrent` takes one dispatch.
            return None;
        }
        self.lstm_sequence(z, w, state, s)
    }

    fn shared_memory(&self) -> Option<u32> {
        Some(self.device.limits().max_compute_workgroup_storage_size)
    }
    fn dispatch(
        &self,
        s: &Shader,
        inputs: &[&Buf],
        params: &[u32],
        out_words: usize,
        groups: [u32; 3],
    ) -> Option<Buf> {
        assert_eq!(s.inputs.len(), inputs.len(), "shader {} takes {} inputs", s.name, s.inputs.len());
        assert!(
            groups.iter().all(|&g| g as usize <= MAX_GROUPS),
            "shader {} in {groups:?} workgroups is too large for one dispatch",
            s.name
        );
        let names = ["a", "b", "c", "d", "e", "f", "g", "h"];
        let decl: Vec<(&str, &str)> = names.iter().copied().zip(s.inputs.iter().copied()).collect();
        if self.software && s.name == super::random::WHOLE_LINES {
            return None;
        }
        let bufs: Vec<&wgpu::Buffer> = inputs.iter().map(|b| raw(b)).collect();
        let source = || {
            let own = (s.source)();
            // Only for the shaders that call them and do not bring their own.
            let helpers = [("dv(", DIV_FN), ("ln(", LN_FN)];
            let used = helpers.iter().filter(|(call, _)| own.contains(&format!(" {call}")) && !own.contains(&format!("fn {call}")));
            header(s.output, &decl) + &used.map(|(_, f)| *f).collect::<String>() + &own
        };
        // A binding cannot be empty.
        let params = if params.is_empty() { vec![0] } else { params.to_vec() };
        Some(self.run(&format!("shader_{}", s.name), source, &bufs, params, out_words, groups))
    }

    fn fusion_limits(&self) -> Option<fusion::Limits> {
        // One is for the parameters.
        let buffers = self.device.limits().max_storage_buffers_per_shader_stage as usize - 1;
        Some(fusion::Limits { buffers: buffers.min(16), params: 256, alone: &[], curves_alone: &[], pairs_alone: &[] })
    }
    fn compile(&self, key: &str, program: &fusion::Program) -> Result<bool> {
        let pipeline = self.pipeline(key, fused::source(program));
        lock(&self.state).pipelines.insert(key.to_string(), pipeline);
        Ok(true)
    }

    fn fused(&self, key: &str, program: &fusion::Program, inputs: &[&Buf]) -> Option<Vec<Buf>> {
        if let Some(s) = &program.fold {
            let first: (&str, &dyn Fn() -> String) = (key, &|| fused::source(program));
            return Some(vec![self.aggregate_from(Some(first), inputs, s, &program.params())?]);
        }
        let size = grid_in(WIDE_GROUP, program.len);
        let mut params = vec![size[0] * WIDE_GROUP as u32, program.len as u32];
        params.extend(program.params());
        let outputs: Vec<GpuBuf> = program.outputs.iter().map(|_| self.alloc(program.len)).collect();
        let made: Vec<&wgpu::Buffer> = outputs.iter().flat_map(|o| &o.buf).collect();
        let bufs: Vec<&wgpu::Buffer> = inputs.iter().map(|b| raw(b)).chain(made[1..].iter().copied()).collect();
        self.run_into(key, || fused::source(program), made[0], &bufs, params, size);
        Some(outputs.into_iter().map(|o| Arc::new(o) as Buf).collect())
    }

    fn custom(&self, k: &Kernel, inputs: &[&Buf], params: &[u32], out_words: usize) -> Option<Buf> {
        if super::sequences::is_attend_tiles(k) {
            return self.attention_tiles(inputs, params, out_words);
        }
        if let Some(y) = self.windows(k, inputs, params, out_words) {
            return Some(y);
        }
        let w = k.wgsl.as_ref()?;
        // llvmpipe rounds `fma` twice, which changes the numbers of a seed. The host has the same
        // processor and draws them faster.
        let random = super::random::has(k);
        if self.software && random {
            return None;
        }
        if let Some(y) = self.flags_by_fours(k, inputs, params, out_words) {
            return Some(y);
        }
        if let Some(y) = self.by_pairs(k, inputs, params, out_words) {
            return Some(y);
        }
        let by_fours = self.class_spots(k, inputs, params, out_words);
        if let Some(y) = by_fours.or_else(|| self.margin_by_fours(k, inputs, params, out_words)) {
            return Some(y);
        }
        let flags = super::flags::items(k, out_words, true);
        // Those that move elements do little else than read and write, too.
        let wide = random || flags.is_some() || k.name.starts_with("move_");
        let teams = super::paired::in_teams(&k.name);
        let group = if teams {
            super::paired::TEAM
        } else if wide {
            WIDE_GROUP
        } else {
            GROUP
        };
        assert_eq!(w.inputs.len(), inputs.len(), "kernel {} takes {} inputs", k.name, w.inputs.len());
        // Normal numbers come in pairs, and each invocation writes both.
        let pairs = super::random::Draw::of(k) == Some(super::random::Draw::Normal);
        let items = if pairs { out_words.div_ceil(2) } else { out_words };
        let items = super::paired::items(k, params).unwrap_or(items);
        let size = grid_in(group, flags.unwrap_or(items));
        let mut p = vec![size[0] * group as u32, items as u32];
        p.extend(params);
        if pairs {
            p.push(out_words as u32);
        }
        let names = ["a", "b", "c", "d", "e", "f", "g", "h"];
        let decl: Vec<(&str, &str)> = names.iter().copied().zip(w.inputs.iter().map(String::as_str)).collect();
        let source = || {
            let mut main = elementwise_in(group, &w.output, &decl, &w.body);
            if teams {
                // Its items wait for each other: those without an element go through the body too.
                main = main.replace(LEAVE, "");
            }
            format!("fn param(k: u32) -> u32 {{ return p[2u + k]; }}\n{}\n{main}", w.functions)
        };
        let bufs: Vec<&wgpu::Buffer> = inputs.iter().map(|b| raw(b)).collect();
        let out = self.run(&format!("custom_{}", k.name), source, &bufs, p, out_words, size);
        // Its invocations are few and go through many classes each.
        if random && params.get(7).is_some_and(|&fan| fan as usize * out_words >= LARGE) {
            let mut st = lock(&self.state);
            if self.is_idle(&st) {
                Gpu::flush(self, &mut st, None);
            }
        }
        Some(out)
    }

    fn fold(&self, a: &Buf, f: Fold) -> Buf {
        let len = f.len();
        let size = grid(len);
        let mut params = vec![size[0] * GROUP as u32, len as u32, f.c as u32];
        for v in [f.size, f.kernel, f.stride, f.dilation, f.windows()] {
            params.extend(v.map(|v| v as u32));
        }
        // Per output element, the kernel positions that land on it: `pos - k * dilation` must be
        // a whole number of strides from a window start.
        let source = || {
            elementwise(
                "f32",
                &[("a", "f32")],
                "let c = p[2];\n\
                 var pos: array<u32, 3>; var rest = i;\n\
                 for (var d = 2; d >= 0; d--) { pos[d] = rest % p[3 + d]; rest /= p[3 + d]; }\n\
                 let ch = rest % c; let img = rest / c;\n\
                 let kk = p[6] * p[7] * p[8];\nvar acc = 0.0;\n\
                 for (var u = 0u; u < p[6]; u++) {\n\
                   let y = pos[0]; let du = u * p[12];\n\
                   if (du > y || (y - du) % p[9] != 0u || (y - du) / p[9] >= p[15]) { continue; }\n\
                   for (var v = 0u; v < p[7]; v++) {\n\
                     let x = pos[1]; let dv = v * p[13];\n\
                     if (dv > x || (x - dv) % p[10] != 0u || (x - dv) / p[10] >= p[16]) { continue; }\n\
                     for (var t = 0u; t < p[8]; t++) {\n\
                       let z = pos[2]; let dt = t * p[14];\n\
                       if (dt > z || (z - dt) % p[11] != 0u || (z - dt) / p[11] >= p[17]) { continue; }\n\
                       let win = ((img * p[15] + (y - du) / p[9]) * p[16] + (x - dv) / p[10]) * p[17] + (z - dt) / p[11];\n\
                       acc += a[(win * c + ch) * kk + (u * p[7] + v) * p[8] + t];\n\
                     }\n }\n}\no[i] = acc;",
            )
        };
        self.run("fold", source, &[raw(a)], params, len, size)
    }
}

/// The largest local heap of an adapter, and what the driver lets this process still take from it.
#[cfg(any(target_os = "linux", target_os = "windows"))]
pub(crate) fn memory(adapter: &wgpu::Adapter) -> Option<crate::DeviceMemory> {
    use ash::{ext, vk};
    // SAFETY: the raw handles only serve property queries, while `hal` keeps them alive.
    unsafe {
        let hal = adapter.as_hal::<wgpu::hal::api::Vulkan>()?;
        let instance = hal.shared_instance().raw_instance();
        let physical = hal.raw_physical_device();
        let extensions = instance.enumerate_device_extension_properties(physical).ok()?;
        let budget_name = Ok(ext::memory_budget::NAME);
        if !extensions.iter().any(|e| e.extension_name_as_c_str() == budget_name) {
            return None;
        }
        let mut budget = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
        let mut props = vk::PhysicalDeviceMemoryProperties2::default().push_next(&mut budget);
        instance.get_physical_device_memory_properties2(physical, &mut props);
        let heaps = props.memory_properties;
        (0..heaps.memory_heap_count as usize)
            .filter(|&i| heaps.memory_heaps[i].flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL))
            .max_by_key(|&i| heaps.memory_heaps[i].size)
            .map(|i| crate::DeviceMemory {
                total: heaps.memory_heaps[i].size,
                free: budget.heap_budget[i].saturating_sub(budget.heap_usage[i]),
            })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_pool_keeps_what_was_in_use() {
        let size = MAX_DYING / 3;
        let mut pool = Pool { keep: 3 * size, ..Pool::default() };
        // Four buffers of a third of the least it keeps, in use at once: all of them are kept.
        for _ in 0..4 {
            assert_eq!(pool.take(size), None);
            pool.lend(size);
        }
        (0..4).for_each(|buf| pool.give_back(size, buf));
        assert_eq!((pool.bytes, pool.lent, pool.dying), (4 * size, 0, 0));
        assert!(!pool.must_wait());
        assert_eq!(pool.take(size), Some(3));
        pool.give_back(size, 3);
        // A new size does not fit: the others go, and the next buffer waits for the GPU, once.
        pool.lend(4 * size);
        pool.give_back(4 * size, 9);
        assert_eq!((pool.bytes, pool.dying), (4 * size, 4 * size));
        assert!(pool.must_wait() && !pool.must_wait());
        assert_eq!((pool.take(size), pool.take(4 * size)), (None, Some(9)));
    }

    /// On a loaded machine, running totals of 16.8 M took 10 % longer when they waited for their reading.
    #[test]
    fn large_scans_and_sorts_go_at_once() {
        let scan = [Gpu::teams(16 * 1024, 1024).1 as u32, 1, 1];
        assert!(is_large("order_SumF32_Rows", scan) && !is_large("elementwise", scan));
        assert!(!is_large("order_SumF32_Rows", [Gpu::teams(64, 10).1 as u32, 1, 1]));
        assert!(is_large("elementwise", grid(LARGE)) && !is_large("elementwise", grid(LARGE / 2)));
        // 0.35 ms, while the program records the gradients.
        assert!(is_large("conv2d_2_plain", [16, 5, 8]));
    }

    #[test]
    fn a_pool_that_keeps_nothing() {
        let mut pool = Pool::default();
        pool.lend(8);
        pool.give_back(8, 0);
        assert_eq!((pool.bytes, pool.dying, pool.take(8)), (0, 8, None));
    }
}
