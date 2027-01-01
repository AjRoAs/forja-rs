//! GPU backend over the vendors' own compute APIs: CUDA, HIP and OpenCL.
//!
//! The three share one kernel source and this file; a [`Driver`] only allocates, copies and
//! launches. Drivers run commands in submission order, so released buffers can be reused at once.

mod attention;
mod aggregate;
mod norms;
mod ccl;
mod conv;
mod cublas;
mod solver;
mod cuda_hip;
mod decoder;
mod early;
mod factor;
mod cudnn;
mod miopen;
mod fused;
pub(super) use fused::{binary_text, unary_text, whole_text};
mod cost;
mod half;
mod joined;
mod implicit;
mod layers;
mod long_product;
mod vector;
mod window;
mod opencl;
mod order;
mod packed;
mod staged;
mod prompt;
mod stream;
mod pool;
mod recurrent;
mod recurrent_units;
mod rocblas;
mod timing;
mod units;
mod units_conv;
#[cfg(target_os = "linux")]
mod variables;

pub use cuda_hip::{cuda, hip};
pub(crate) use cuda_hip::{cuda_devices, hip_compiles, hip_devices};
pub use opencl::opencl;
pub(crate) use opencl::opencl_devices;
pub(crate) use ccl::{Comm, Exchange, exchange_all};
pub use timing::{Stamp, Unheld};
pub use units::Instruction;

use super::*;
use crate::Error;
use crate::failure::{fail, lock};
use pool::Pool;
use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

const SOURCE: &str = concat!(include_str!("grids.c"), include_str!("kernels.c"), include_str!("layers.c"));
/// Kernel names; [`Driver::launch`] takes positions in this list.
const KERNELS: [&str; 55] = [
    "unary",
    "binary",
    "reduce",
    "gather",
    "scatter",
    "clear",
    "select_rows",
    "reduce_groups",
    "fold",
    "matmul44",
    "matmul48",
    "matmul84",
    "matmul88",
    "softmax_rows",
    "softmax_cols",
    "binary_int",
    "reduce_int",
    "unpack",
    "convert",
    "rms_norm",
    "rope",
    "swiglu",
    "attend_f32",
    "attend_f16",
    "attend_q8",
    "softmax_scores",
    "group_rows",
    "iota",
    "last_writer",
    "merge",
    "norm_apply",
    "norm_short",
    "pad2d",
    "flip_runs",
    "depthwise",
    "depthwise_input",
    "depthwise_weight",
    "max_pool",
    "pool_share",
    "pool_spread",
    "lstm_cell",
    "lstm_weights",
    "lstm_step",
    "lstm",
    "sort_blocks",
    "merge_blocks",
    "wino_image",
    "wino_kernel",
    "wino_result",
    "arg_extreme",
    "gated_delta",
    "attend_rows_f32",
    "attend_rows_f16",
    "attend_rows_q8",
    "write_rows",
];
/// The number of a kernel. One that is not in the list does not compile.
const fn position(name: &str) -> usize {
    let (name, mut i) = (name.as_bytes(), 0);
    loop {
        let (other, mut same) = (KERNELS[i].as_bytes(), 0);
        while same < name.len() && same < other.len() && name[same] == other[same] {
            same += 1;
        }
        if same == name.len() && same == other.len() {
            return i;
        }
        i += 1;
    }
}
const UNARY: usize = position("unary");
const BINARY: usize = position("binary");
const GATHER: usize = position("gather");
const SCATTER: usize = position("scatter");
const CLEAR: usize = position("clear");
const SELECT: usize = position("select_rows");
const REDUCE_GROUPS: usize = position("reduce_groups");
const FOLD: usize = position("fold");
/// The first of the four tile sizes of the product: 4 or 8 values per work item down, then across.
const MATMUL: usize = position("matmul44");
const SOFTMAX_ROWS: usize = position("softmax_rows");
const SOFTMAX_COLS: usize = position("softmax_cols");
const BINARY_INT: usize = position("binary_int");
const UNPACK: usize = position("unpack");
const CONVERT: usize = position("convert");
const RMS_NORM: usize = position("rms_norm");
const ROPE: usize = position("rope");
const SWIGLU: usize = position("swiglu");
/// Attention for few queries, with keys and values in `F32`; the next ones have them in the other types of [`stored`].
const ATTEND: usize = position("attend_f32");
/// The place of the kernel for a cache of this type after that for `F32`.
fn stored(dtype: DType) -> usize {
    match dtype {
        DType::F32 => 0,
        DType::F16 => 1,
        DType::Q8_0 => 2,
        other => unreachable!("a cache in {other:?}"),
    }
}
const SOFTMAX_SCORES: usize = position("softmax_scores");
/// The same for queries with rows of their own, also in all types.
const ATTEND_ROWS: usize = position("attend_rows_f32");
const WRITE_ROWS: usize = position("write_rows");
/// Queries per head from which attention goes through matrix products.
const MANY_QUERIES: usize = 8;
const GROUP_ROWS: usize = position("group_rows");
const IOTA: usize = position("iota");
const LAST_WRITER: usize = position("last_writer");
const ARG_EXTREME: usize = position("arg_extreme");
/// Rows up to this long are normalized by one work item each.
const SHORT_ROW: usize = 32;
/// Groups a product should have at least; fewer leave much of a large GPU idle.
const MIN_GROUPS: usize = 64;
/// Shortest part of the inner axis when a product cuts it.
const MIN_PART: usize = 128;

/// The number of a storage type in the kernels.
fn packed_code(ty: DType) -> usize {
    match ty {
        DType::F16 => 0,
        DType::BF16 => 1,
        DType::U8 | DType::Bool => 2,
        DType::Q8_0 => 3,
        DType::Q4_0 => 4,
        DType::Q4_1 => 5,
        DType::Q5_0 => 6,
        DType::Q5_1 => 7,
        DType::Q4K => 8,
        DType::Q5K => 9,
        DType::Q6K => 10,
        DType::Q2K => 11,
        DType::Q3K => 12,
        DType::IQ4_NL => 13,
        DType::IQ4_XS => 14,
        DType::MXFP4 => 15,
        DType::TQ1_0 => 16,
        DType::TQ2_0 => 17,
        DType::IQ1_S => 18,
        DType::IQ1_M => 19,
        DType::IQ2_XXS => 20,
        DType::IQ2_XS => 21,
        DType::IQ2_S => 22,
        DType::IQ3_XXS => 23,
        DType::IQ3_S => 24,
        _ => unreachable!("{ty:?} is not packed"),
    }
}

/// The number of an element type without blocks in `widen` and `narrow` of the kernels.
fn element_code(ty: DType) -> Option<usize> {
    use DType::*;
    let order = [
        F64, I8, I16, U16, U32, I64, U64, I4, U4, I2, U2, F8E4M3FN, F8E4M3FNUZ, F8E5M2,
        F8E5M2FNUZ, F4E2M1,
    ];
    order.iter().position(|&t| t == ty).map(|p| 32 + p)
}

type Params = [u32; 48];

/// A matrix laid over a buffer through strided axes, outermost first: element `(i, j)` is at
/// `offset` plus the strides of the digits of `i` over `rows` and of `j` over `cols`.
#[derive(Clone, Debug)]
struct Grid {
    offset: usize,
    /// `(size, stride)` pairs.
    rows: Vec<(usize, usize)>,
    cols: Vec<(usize, usize)>,
}

impl Grid {
    /// A dense row-major matrix.
    fn dense(rows: usize, cols: usize) -> Grid {
        Grid {
            offset: 0,
            rows: vec![(rows, cols)],
            cols: vec![(cols, 1)],
        }
    }
    fn transposed(&self) -> Grid {
        Grid {
            offset: self.offset,
            rows: self.cols.clone(),
            cols: self.rows.clone(),
        }
    }
}

/// One matrix of a product as the kernel addresses it: element `(outer, l)` at
/// `offset + z * batch + outer grid + k grid`. For the result, rows and columns.
struct Operand {
    offset: usize,
    batch: usize,
    outer: [usize; 5],
    inner: [usize; 5],
    /// Loads go along k, where the matrix is contiguous, rather than along the outer axis.
    along_k: bool,
}

impl Operand {
    fn new(g: &Grid, batch: usize) -> Option<Operand> {
        let (outer, inner) = (axes(&g.rows)?, axes(&g.cols)?);
        Some(Operand {
            offset: g.offset,
            batch,
            outer,
            inner,
            along_k: outer[4] != 1 && inner[4] == 1,
        })
    }
    fn words(&self) -> impl Iterator<Item = usize> {
        [self.offset, self.batch]
            .into_iter()
            .chain(self.outer)
            .chain(self.inner)
    }
}

/// Up to three axes as the kernel's `[s1, s2, t0, t1, t2]`: the two inner sizes and all strides.
fn axes(axes: &[(usize, usize)]) -> Option<[usize; 5]> {
    let sizes: Vec<usize> = axes.iter().map(|a| a.0).collect();
    let strides: Vec<usize> = axes.iter().map(|a| a.1).collect();
    let (s, [t]) = collapse(&sizes, [&strides]);
    let pad = 3usize.checked_sub(s.len())?;
    let size = |i: usize| if i < pad { 1 } else { s[i - pad] };
    let stride = |i: usize| if i < pad { 0 } else { t[i - pad] };
    Some([size(1), size(2), stride(0), stride(1), stride(2)])
}

/// An API that runs kernels in C: CUDA, HIP or OpenCL. Memory is a number that only it understands.
pub trait Driver: Send + Sync {
    /// The name of the card and of the API, to show.
    fn name(&self) -> String;
    /// Work items per group: 256 or 64.
    fn group(&self) -> usize;
    /// Operations that a kernel built now computes with other bits than `KERNELS`.
    fn alone(&self) -> (&'static [Binary], &'static [Curve], &'static [Pair]) {
        (&[], &[], &[])
    }
    /// Whether groups start in order and go on while later ones wait for them, so that a kernel may
    /// make a group wait for what an earlier one tells.
    fn takes_turns(&self) -> bool {
        false
    }
    /// Whether the kernels of `crate::backend::factor` work here and are faster than the host.
    fn factors(&self) -> bool {
        false
    }
    /// Whether the GPU shares the memory of the host.
    fn slow_memory(&self) -> bool;
    /// Bytes in total, and those free if the API tells.
    fn memory(&self) -> Option<(u64, Option<u64>)>;
    /// Memory that is there when this returns: a launch may have no way to tell that it is not.
    fn alloc(&self, bytes: usize) -> Result<u64>;
    /// Gives back what [`Driver::alloc`] gave. Launches that use it may still be running.
    fn free(&self, mem: u64);
    /// Copies `data` from the host to the start of `mem`.
    fn write(&self, mem: u64, data: &[u8]) -> Result<()>;
    /// Writes what `fill` gives in pieces, as [`Backend::upload_with`]. `None` if this API has no way for it.
    fn write_with(&self, _mem: u64, _bytes: usize, _fill: Fill) -> Option<Result<()>> {
        None
    }
    /// Waits for earlier work, then copies.
    /// From byte `at` on.
    fn read(&self, mem: u64, at: usize, data: &mut [u8]) -> Result<()>;
    /// Memory that the items of a group may share.
    fn local_bytes(&self) -> u64 {
        64 << 10
    }
    /// Whether groups may have 384 items, or 256 with 255 registers each: the cards of NVIDIA.
    fn roomy(&self) -> bool {
        false
    }
    /// Whether recurrent layers take `recurrent_whole.c` and `recurrent_tiles.c`: the cards where they have been timed.
    fn sequences(&self) -> bool {
        self.roomy()
    }
    /// Launches a kernel with so many groups of [`Driver::group`] items.
    fn launch(&self, kernel: usize, mems: &[u64], params: &Params, groups: usize) -> Result<()> {
        self.launch_of(self.group(), kernel, mems, params, groups)
    }
    /// The same with so many items in each group, as many as the kernel was written for.
    fn launch_of(&self, items: usize, kernel: usize, mems: &[u64], params: &Params, groups: usize) -> Result<()>;
    /// The memory of the device, if [`Driver::alloc`] does not fail when there is no more.
    fn capacity(&self) -> Option<u64> {
        None
    }
    /// Whether buffers are addresses, so that one can be cut into several.
    fn addresses(&self) -> bool {
        true
    }
    /// Waits for everything launched.
    fn sync(&self) -> Result<()>;
    /// Starts what is waiting in a queue of the program.
    fn flush(&self) -> Result<()> {
        Ok(())
    }
    /// Keeps a profile from holding back launches until the result is dropped. Whatever may wait for
    /// the GPU does it with this, or it waits for ever for a launch that another thread holds back.
    fn unheld(&self) -> Unheld<'_> {
        Unheld(None)
    }
    /// Called with `true` before the first stamp and with `false` after the last one.
    fn watch(&self, _on: bool) -> Result<()> {
        Ok(())
    }
    /// Notes the time on the device before the next launch of this thread, and with
    /// [`Driver::close_stamp`] after it. Without `kernel` it is a copy, or a launch by a library.
    fn open_stamp(&self, kernel: bool) -> Result<Stamp>;
    /// Ends what [`Driver::open_stamp`] started.
    fn close_stamp(&self, start: Stamp) -> Result<Stamp>;
    /// Start and end of finished stamps, in seconds from any one moment. They cannot be used again.
    fn times(&self, stamps: &[Stamp]) -> Result<Vec<(f64, f64)>>;
    /// Compiles or loads a kernel that is not in `KERNELS` and returns the number to launch it by,
    /// or `None` without a form this API runs.
    fn load(&self, k: &Kernel) -> Result<Option<usize>>;
    /// What another card of the same API needs to copy from this one.
    fn peer(&self) -> Option<Peer> {
        None
    }
    /// Copies from the memory of another card, after what was launched on both. False if this API
    /// cannot.
    fn copy_from(&self, _mem: u64, _from: &dyn Driver, _source: u64, _bytes: usize) -> Result<bool> {
        Ok(false)
    }
    /// Where the card is in the machine, if the driver says.
    fn address(&self) -> Option<String> {
        None
    }
    /// The vendor's library of collective operations, with the card current on this thread, if the
    /// machine has one.
    fn ccl(&self) -> Option<&'static ccl::Library> {
        None
    }
    /// A stream of its own, which takes turns with the default one.
    fn stream(&self) -> Result<usize> {
        Err(Error::Device("this API has no streams".into()))
    }
    /// The library for products in half precision, if the machine has one.
    fn blas(&self) -> Option<&dyn cublas::Products> {
        None
    }
    /// The library for linear algebra, if the machine has one.
    fn solver(&self) -> Option<&solver::Solver> {
        None
    }
    /// Whether it has [`Driver::mark`] and [`Driver::read_parts`].
    fn marks(&self) -> bool {
        false
    }
    /// Marks what has been launched so far.
    fn mark(&self) -> Result<usize> {
        Err(Error::Device("this API has no marks".into()))
    }
    /// The marks of a buffer that nobody will read by parts any more.
    fn forget(&self, _parts: &early::Parts) {}
    /// Copies each part of a buffer as soon as its mark is reached.
    fn read_parts(&self, _mem: u64, _parts: &early::Parts, _data: &mut [u32]) -> Result<()> {
        Err(Error::Device("this API reads no parts".into()))
    }
    /// Up to how many rows of activations a product reads its weights as they are stored, as
    /// `widen_packed` takes them. Measured with matrices of 896x128 to 9728x2560 and with prompts of
    /// Qwen2.5-0.5B: `Q8_0` still gains at 192 rows, and `Q4_K` loses from about 128.
    fn packed_rows(&self) -> [usize; 2] {
        if self.slow_memory() { [32, 32] } else { [128, 48] }
    }
    /// The library for convolutions, if the machine has one.
    fn dnn(&self) -> Option<&cudnn::Dnn> {
        None
    }
    /// Optional HIP library for Winograd convolutions.
    fn miopen(&self) -> Option<&miopen::Dnn> {
        None
    }
    /// Its instruction for products in half precision, which the kernels of `units` use.
    fn instruction(&self) -> Option<Instruction> {
        None
    }
    /// The cores of the GPU that run groups on their own (SM), or 1 if the API was not asked.
    fn cores(&self) -> usize {
        1
    }
    /// Whether it runs `stream.c`: C++ with instructions of PTX, so the tensor cores through OpenCL are not enough.
    fn streams(&self) -> bool {
        false
    }
    /// Whether an instruction multiplies two pairs of `F16` and adds them up in `F32`.
    fn pairs(&self) -> bool {
        self.instruction() == Some(Instruction::Pairs)
    }
    /// RDNA 3 wave32 matrix instruction. RDNA 4 uses another fragment layout.
    fn wave_matrix(&self) -> bool {
        false
    }
}

/// A card as another one of its API names it: by its context in CUDA, by its number in HIP.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Peer {
    api: &'static str,
    handle: usize,
}

/// What the kernels of [`Backend::halves`] need, but for the items of `v[0]`.
fn halves_params(f: Small, ty: DType, len: usize) -> Option<[u32; 48]> {
    let words = ty.words(len);
    let mut p = params([words]);
    match f {
        Small::Unary(op) => {
            let (code, c) = op.code();
            p[1] = (halves::native::UNARY + code) as u32;
            p[2] = c.unwrap_or(0.0).to_bits();
        }
        Small::Curve(c) => {
            p[1] = c.curve as u32;
            p[2..5].copy_from_slice(&c.k.map(f32::to_bits));
        }
        Small::Binary(op) => p[1] = Small::TWO.iter().position(|&t| t == op)? as u32,
    }
    p[5] = (ty == DType::BF16) as u32;
    p[6] = len as u32;
    p[7] = words as u32;
    Some(p)
}

/// A custom kernel with the macros of `kernels.c` before it.
fn custom_source(c: &str) -> String {
    let source = include_str!("kernels.c");
    let end = source.find("// ---- end of the prelude").expect("kernels.c marks its prelude");
    format!("{}\n{c}\n", &source[..end])
}

struct Memory {
    driver: Box<dyn Driver>,
    pool: Mutex<Pool>,
    /// Custom kernels loaded so far by name, `None` for those this API cannot run.
    custom: Mutex<HashMap<String, Option<usize>>>,
    /// Whether large products round `F32` operands to TF32.
    tf32: AtomicBool,
    /// Asked for TF32, whether or not there is such a thing here: see [`Device::set_tf32`](crate::Device::set_tf32).
    rough: AtomicBool,
    timing: Mutex<timing::Timing>,
    /// What [`stream`] made of the last activations, and where these are, or 0.
    digits: Mutex<Option<stream::Digits>>,
    digits_of: AtomicU64,
    /// Words that are 0 between launches: see `stream::ARRIVED`.
    arrived: OnceLock<u64>,
}

struct NativeBuf {
    mem: u64,
    size: usize,
    owner: Arc<Memory>,
    /// How to read it before all of it is there.
    parts: Option<Box<early::Parts>>,
}

impl Drop for NativeBuf {
    fn drop(&mut self) {
        if let Some(parts) = &self.parts {
            self.owner.driver.forget(parts);
        }
        self.owner.forget_digits(self.mem);
        let old = lock(&self.owner.pool).keep(self.size, self.mem);
        old.into_iter().for_each(|m| self.owner.driver.free(m));
    }
}

/// A device of a [`Driver`]: the operations of [`Backend`] in kernels written in C.
pub struct Native(Arc<Memory>, Words);

fn raw(b: &Buf) -> u64 {
    let buf = b.downcast_ref::<NativeBuf>().expect("buffer does not belong to this kind of device");
    if let Some(parts) = &buf.parts {
        // Whoever asks may write to it.
        parts.stale.store(true, std::sync::atomic::Ordering::Relaxed);
    }
    buf.owner.forget_digits(buf.mem);
    buf.mem
}

fn params(values: impl IntoIterator<Item = usize>) -> Params {
    let mut p = [0; 48];
    for (i, v) in values.into_iter().enumerate() {
        p[i] = u32::try_from(v).expect("tensor too large for 32-bit indices");
    }
    p
}

/// A header of up to 8 values, then sizes and strides at the fixed places `OFFSET` reads.
fn view_params<const S: usize>(
    head: [usize; 3],
    sizes: Vec<usize>,
    strides: [Vec<usize>; S],
) -> Params {
    assert!(sizes.len() <= 8, "more than 8 separate axes: {sizes:?}");
    let mut p = params(head);
    for (at, values) in std::iter::once(sizes).chain(strides).enumerate() {
        p[8 + 8 * at..][..values.len()]
            .copy_from_slice(&params(values.iter().copied())[..values.len()]);
    }
    p
}

impl Native {
    /// A device that runs its kernels through `driver`.
    pub fn new(driver: Box<dyn Driver>) -> Native {
        let pool = Pool::new(driver.addresses(), driver.capacity());
        let memory = Memory {
            driver,
            pool: Mutex::new(pool),
            custom: Default::default(),
            digits: Default::default(),
            digits_of: Default::default(),
            arrived: Default::default(),
            tf32: Default::default(),
            rough: Default::default(),
            timing: Default::default(),
        };
        Native(Arc::new(memory), Words::default())
    }

    fn check<T>(&self, what: &str, r: Result<T>) -> T {
        r.unwrap_or_else(|e| {
            let place = format!("{what} on {}", self.0.driver.name());
            fail(match e {
                Error::OutOfMemory(m) => {
                    let used = lock(&self.0.pool).used_bytes >> 20;
                    Error::OutOfMemory(format!("{place}: {m}; this program uses {used} MiB there"))
                }
                Error::Device(m) => Error::Device(format!("{place}: {m}")),
                e => Error::Device(format!("{place}: {e}")),
            })
        })
    }

    pub(crate) fn is_peer(&self, other: &Native) -> bool {
        let peers = self.0.driver.peer().zip(other.0.driver.peer());
        peers.is_some_and(|(a, b)| a.api == b.api)
    }

    /// A copy of a buffer of another card, without passing through the memory of the program.
    /// `None` if the two cannot.
    pub(crate) fn copy_from(&self, from: &Native, a: &Buf, words: usize) -> Option<Buf> {
        if words == 0 || !self.is_peer(from) {
            return None;
        }
        let out = self.alloc(words);
        let copy = || self.0.driver.copy_from(out.mem, &*from.0.driver, raw(a), 4 * words);
        // A pair that the driver refuses goes through the host.
        let done = self.timed(false, || "copy between cards".into(), copy).unwrap_or(false);
        done.then(|| Arc::new(out) as Buf)
    }

    /// Runs `f`, and once more without idle buffers if the memory ends: a library or a kernel may need
    /// some of its own.
    fn with_room<T>(&self, f: impl Fn() -> Result<T>) -> Result<T> {
        match f() {
            Err(Error::OutOfMemory(_)) => {
                self.release()?;
                f()
            }
            r => r,
        }
    }

    /// Frees the idle buffers.
    fn release(&self) -> Result<()> {
        let idle = lock(&self.0.pool).clear();
        self.0.driver.sync()?;
        idle.into_iter().for_each(|m| self.0.driver.free(m));
        Ok(())
    }

    /// Allocates a segment for a buffer of `size`.
    fn grow(&self, pool: &mut Pool, size: usize) -> Result<()> {
        let segment = pool.segment(size);
        let mut last = Ok(());
        // As it should be, then without the idle memory, then no longer than needed.
        for (bytes, free) in [(segment, false), (segment, true), (size, false)] {
            if free {
                pool.clear().into_iter().for_each(|m| self.0.driver.free(m));
            }
            let mem = if pool.exceeds(bytes) {
                let what = if pool.limit.is_some() { "the limit of Device::limit_memory" } else { "the memory of the device" };
                Err(Error::OutOfMemory(format!("{bytes} bytes more are over {what}")))
            } else {
                self.0.driver.alloc(bytes)
            };
            match mem {
                Ok(mem) => {
                    pool.grow(mem, bytes, size);
                    return Ok(());
                }
                Err(e) => last = Err(e),
            }
        }
        last
    }

    fn alloc(&self, len: usize) -> NativeBuf {
        // The pool is unlocked before a failure panics: unwinding returns other buffers to it.
        let (size, mem) = {
            let mut pool = lock(&self.0.pool);
            let size = pool.round(len * 4);
            let mem = match pool.take(size) {
                Some(mem) => Ok(mem),
                None => self.grow(&mut pool, size).map(|()| pool.take(size).expect("a new segment has room")),
            };
            (size, mem)
        };
        NativeBuf {
            mem: self.check(&format!("allocating {size} bytes"), mem),
            size,
            owner: self.0.clone(),
            parts: None,
        }
    }

    fn host<T: bytemuck::Pod>(&self, data: &[T]) -> NativeBuf {
        self.host_bytes(bytemuck::cast_slice(data))
    }

    fn host_bytes(&self, bytes: &[u8]) -> NativeBuf {
        let buf = self.alloc(bytes.len().div_ceil(4));
        if !bytes.is_empty() {
            self.check(
                "upload",
                self.with_room(|| {
                    self.timed(false, || "upload".into(), || self.0.driver.write(buf.mem, bytes))
                }),
            );
        }
        buf
    }

    /// `C[z] = A[z] B[z]` through the operands' grids, with `B` read as `n x k`. The result is
    /// written into `into` as `c` says, or else to a new buffer of `[batch, m * n]`. With `tf32` a
    /// library may round the operands.
    fn product(
        &self,
        [(a, sa), (b, sb)]: [(u64, Operand); 2],
        c: Operand,
        [batch, m, k, n]: [usize; 4],
        into: Option<&Buf>,
        tf32: bool,
    ) -> Buf {
        let sizes = [batch, m, k, n];
        match into {
            Some(out) => {
                if self.library_grids([(a, &sa), (b, &sb)], (raw(out), &c), sizes, tf32) {
                    return out.clone();
                }
            }
            None if self.library_pays(sizes, tf32) => {
                let out = self.alloc(batch * m * n);
                let whole = Operand { batch: m * n, ..c };
                if self.library_grids([(a, &sa), (b, &sb)], (out.mem, &whole), sizes, tf32) {
                    return Arc::new(out);
                }
                return self.own_product([(a, sa), (b, sb)], whole, sizes, into, false);
            }
            None => {}
        }
        self.own_product([(a, sa), (b, sb)], c, sizes, into, false)
    }

    /// [`Native::product`] with the kernels of forja. `same`: the second operand is the first, so that half
    /// of the result is the other half turned.
    fn own_product(
        &self,
        [(a, sa), (b, sb)]: [(u64, Operand); 2],
        c: Operand,
        [batch, m, k, n]: [usize; 4],
        into: Option<&Buf>,
        same: bool,
    ) -> Buf {
        let side = self.0.driver.group().isqrt();
        let tiles = |t: usize, len: usize| len.div_ceil(side * t);
        // Those that have something to do.
        let groups = |tm, tn| match same {
            true => batch * tiles(tm, m) * (tiles(tn, n) + 1) / 2,
            false => batch * tiles(tm, m) * tiles(tn, n),
        };
        // Large tiles reuse more of what they load, small ones keep more of the GPU busy.
        let wide = |len: usize| if len > 4 * side { 8 } else { 4 };
        let (mut tm, mut tn) = (wide(m), wide(n));
        // Parts of a long inner axis occupy the GPU as well as smaller tiles do, and both sides of a
        // symmetric result need the same ones.
        let long = same && groups(tm, tn) * k.div_ceil(MIN_PART) >= MIN_GROUPS;
        while !long && groups(tm, tn) < MIN_GROUPS && tm.max(tn) == 8 {
            if tm >= tn { tm = 4 } else { tn = 4 }
        }
        // A small result with a long inner axis would leave the GPU idle: cut the inner axis into
        // parts that run in parallel and are summed afterwards.
        let parts = match into {
            Some(_) => 1,
            None if same => MIN_GROUPS.div_ceil(groups(tm, tn).max(1)).clamp(1, k.div_ceil(MIN_PART).max(1)),
            None => (MIN_GROUPS / groups(tm, tn).max(1)).clamp(1, k.div_ceil(MIN_PART).max(1)),
        };
        if same {
            tn = tm.min(tn);
            tm = tn;
        }
        let step = k.div_ceil(parts);
        let (gx, gy) = (tiles(tn, n), tiles(tm, m));
        let out = match into {
            Some(b) => b.clone(),
            None => Arc::new(self.alloc(batch * parts * m * n)),
        };
        let flags = sa.along_k as usize | (sb.along_k as usize) << 1 | (same as usize) << 2;
        let head = [m, k, n, step, parts, gx, gy, flags];
        let p = params(
            head.into_iter()
                .chain(sa.words())
                .chain(sb.words())
                .chain(c.outer)
                .chain(c.inner)
                .chain([c.offset, if into.is_some() { c.batch } else { m * n }]),
        );
        let kernel = MATMUL + 2 * (tm == 8) as usize + (tn == 8) as usize;
        self.launch(kernel, &[raw(&out), a, b], p, batch * parts * gx * gy);
        if parts > 1 {
            self.reduce(DType::F32, Reduce::Sum, &out, batch, parts, m * n)
        } else {
            out
        }
    }

    fn launch(&self, kernel: usize, mems: &[u64], p: Params, groups: usize) {
        self.launch_of(self.0.driver.group(), kernel, mems, p, groups)
    }
    fn launch_of(&self, items: usize, kernel: usize, mems: &[u64], p: Params, groups: usize) {
        if groups > 0 {
            self.check(
                KERNELS.get(kernel).unwrap_or(&"custom kernel"),
                self.with_room(|| {
                    self.timed(true, || self.kernel_name(kernel), || self.0.driver.launch_of(items, kernel, mems, &p, groups))
                }),
            );
        }
    }

    fn kernel_name(&self, kernel: usize) -> std::borrow::Cow<'static, str> {
        if let Some(&k) = KERNELS.get(kernel) {
            return k.into();
        }
        let loaded = lock(&self.0.custom);
        let found = loaded.iter().find(|(_, i)| **i == Some(kernel));
        found.map_or("custom kernel".into(), |(name, _)| fusion::label(name).into())
    }

    /// The number to launch a kernel from outside `kernels.c` by, loaded the first time.
    fn kernel(&self, k: &Kernel) -> Option<usize> {
        self.kernel_named(&k.name, |_| k.clone())
    }

    /// The same for a kernel that `make` writes if it is not loaded.
    fn kernel_named(&self, name: &str, make: impl FnOnce(&str) -> Kernel) -> Option<usize> {
        let mut loaded = lock(&self.0.custom);
        if let Some(&i) = loaded.get(name) {
            return i;
        }
        let kernel = make(name);
        let i = self.check(&format!("kernel {name}"), self.with_room(|| self.0.driver.load(&kernel)));
        loaded.insert(name.into(), i);
        i
    }

    /// The softmax of attention scores, scaled and masked, in place.
    fn softmax_scores(&self, scores: &Buf, a: &Attention) {
        let mut p = params([a.tk, a.tq, a.visible(0), a.causal as usize]);
        p[4] = a.scale.to_bits();
        self.launch(SOFTMAX_SCORES, &[raw(scores)], p, a.batch * a.heads * a.tq);
    }

    /// Runs one work item per output element. `p[0]` is the item count.
    fn run(&self, kernel: usize, inputs: &[u64], p: Params, out_len: usize) -> Buf {
        let out = self.alloc(out_len);
        let mems: Vec<u64> = std::iter::once(out.mem)
            .chain(inputs.iter().copied())
            .collect();
        self.launch(
            kernel,
            &mems,
            p,
            (p[0] as usize).div_ceil(self.0.driver.group()),
        );
        Arc::new(out)
    }
}

/// The part of `kernels.c` between two marks.
fn part(from: &str, to: &str) -> &'static str {
    let all = include_str!("kernels.c");
    let start = all.find(from).expect("kernels.c has the start of the part");
    let len = all[start..].find(to).expect("kernels.c has the end of the part");
    &all[start..start + len]
}

impl Backend for Native {
    fn name(&self) -> String {
        self.0.driver.name()
    }
    fn as_any(&self) -> Option<&dyn Any> {
        Some(self)
    }
    fn memory(&self) -> Option<crate::DeviceMemory> {
        let (total, free) = self.0.driver.memory()?;
        let pool = lock(&self.0.pool);
        let (idle, used) = (pool.idle_bytes as u64, pool.used_bytes as u64);
        // Idle buffers are given back when an allocation needs them.
        let free = free.map_or(total.saturating_sub(used), |free| free + idle);
        Some(crate::DeviceMemory { total, free })
    }
    fn shares_memory(&self) -> bool {
        self.0.driver.slow_memory()
    }
    fn group_memory(&self) -> u32 {
        self.0.driver.local_bytes() as u32
    }
    fn usage(&self) -> Option<crate::MemoryUsage> {
        let pool = lock(&self.0.pool);
        Some(crate::MemoryUsage {
            used: pool.used_bytes as u64,
            idle: pool.idle_bytes as u64,
            peak: pool.peak_bytes as u64,
            limit: pool.limit,
        })
    }
    fn limit_memory(&self, bytes: Option<u64>) -> bool {
        lock(&self.0.pool).limit = bytes;
        true
    }
    fn release_memory(&self) -> Result<()> {
        self.1.clear();
        self.release()
    }
    fn flush(&self) -> Result<()> {
        self.0.driver.flush()
    }
    fn sync(&self) -> Result<()> {
        self.0.driver.sync()
    }
    fn clock(&self) -> Option<&dyn crate::profile::Clock> {
        Some(self)
    }
    fn upload_with(&self, bytes: usize, fill: Fill) -> Option<Result<Buf>> {
        let buf = self.alloc(bytes.div_ceil(4));
        let done = self.0.driver.write_with(buf.mem, bytes, fill)?;
        Some(done.map(|()| Arc::new(buf) as Buf))
    }
    fn upload(&self, words: Vec<u32>) -> Buf {
        if let &[word] = &words[..] {
            return self.1.get(word, || Arc::new(self.host(&words)));
        }
        Arc::new(self.host(&words))
    }
    fn upload_bytes(&self, bytes: &[u8]) -> Option<Buf> {
        (bytes.len().is_multiple_of(4) && bytes.len() >= 8)
            .then(|| Arc::new(self.host_bytes(bytes)) as Buf)
    }
    fn table(&self, key: [u32; 4], make: &dyn Fn() -> Vec<u32>) -> Buf {
        self.1.table(key, make, |words| Arc::new(self.host(&words)))
    }
    fn download(&self, a: &Buf, words: usize) -> Vec<u32> {
        let mut out = vec![0; words];
        if words > 0 {
            let read = |out: &mut [u32]| match self.read_early(a, out)? {
                true => Ok(()),
                false => self.0.driver.read(raw(a), 0, bytemuck::cast_slice_mut(out)),
            };
            self.check("download", self.timed(false, || "download".into(), || read(&mut out)));
        }
        out
    }
    fn download_part(&self, a: &Buf, at: usize, words: usize) -> Option<Vec<u32>> {
        let mut out = vec![0; words];
        let mut read = || self.0.driver.read(raw(a), 4 * at, bytemuck::cast_slice_mut(&mut out));
        self.check("download", self.timed(false, || "download".into(), &mut read));
        Some(out)
    }

    fn cast(&self, a: &Buf, from: DType, to: DType, len: usize) -> Buf {
        if (from, to) == (DType::F32, DType::F16)
            && let Some(index) = self.kernel(&curve::native::kernels()[3])
        {
            return self.run(index, &[raw(a)], params([len]), to.words(len));
        }
        let code = match (from, to) {
            (DType::F32, DType::I32) => 0,
            (DType::I32, DType::F32) => 1,
            (DType::F32, DType::F16) => 2,
            (DType::F32, DType::BF16) => 3,
            (DType::I32, DType::U8) => 4,
            (DType::I32, DType::Bool) => 5,
            (DType::F32 | DType::I32, _) if element_code(to).is_some() => element_code(to).unwrap(),
            _ if element_code(from).is_some() => {
                let p = params([len.div_ceil(4), element_code(from).unwrap(), len]);
                return self.run(UNPACK, &[raw(a)], p, len);
            }
            _ => {
                let p = params([len.div_ceil(4), packed_code(from), len]);
                return self.run(UNPACK, &[raw(a)], p, len);
            }
        };
        let words = to.words(len);
        self.run(CONVERT, &[raw(a)], params([words, code, len]), words)
    }

    fn unary(&self, op: Unary, a: &Buf, len: usize) -> Buf {
        let (code, c) = op.code();
        let mut p = params([len, code]);
        p[2] = c.unwrap_or(0.0).to_bits();
        self.run(UNARY, &[raw(a)], p, len)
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
        let code = match op {
            Binary::Add => 0,
            Binary::Sub => 1,
            Binary::Mul => 2,
            Binary::Div => 3,
            Binary::Eq => 4,
            Binary::Lt => 5,
            Binary::Le => 6,
            Binary::Max => 7,
            Binary::Min => 8,
            Binary::Pow => 9,
            Binary::Keep => 10,
            Binary::Atan2 => 11,
            Binary::Rem => 12,
            Binary::And => 13,
            Binary::Or => 14,
            Binary::Xor => 15,
            Binary::Shl => 16,
            Binary::Shr => 17,
            Binary::Quotient => 0,
            Binary::Modulo => 1,
        };
        let len = shape.iter().product();
        let (sizes, [sa, sb]) = collapse(shape, [sa, sb]);
        let dense = sizes.len() == 1 && sa[0] == 1 && sb[0] == 1;
        let head = [len, code, if dense { 0 } else { sizes.len() }];
        let p = view_params(head, sizes, [sa, sb]);
        let kernel = match op {
            Binary::Quotient | Binary::Modulo => {
                self.kernel(&curve::native::kernels()[4]).expect("every one of these APIs runs C kernels")
            }
            _ if ty == DType::I32 => BINARY_INT,
            _ => BINARY,
        };
        self.run(kernel, &[raw(a), raw(b)], p, len)
    }

    fn compare(&self, ty: DType, how: Relation, [a, b]: [&Buf; 2], shape: &[usize], sa: &[usize], sb: &[usize]) -> Option<Buf> {
        let index = self.kernel(&choice::native::kernels()[0])?;
        let len: usize = shape.iter().product();
        let words = len.div_ceil(4);
        let (sizes, [sa, sb]) = collapse(shape, [sa, sb]);
        let rank = sizes.len() as u32;
        let mut p = view_params([words, how as usize + 4 * (ty == DType::I32) as usize, len], sizes, [sa, sb]);
        p[3] = rank;
        Some(self.run(index, &[raw(a), raw(b)], p, words))
    }

    fn choose(&self, c: &Buf, [a, b]: [&Buf; 2], shape: &[usize], strides: [&[usize]; 3]) -> Option<Buf> {
        let index = self.kernel(&choice::native::kernels()[1])?;
        let len = shape.iter().product();
        let (sizes, strides) = collapse(shape, strides);
        let rank = sizes.len() as u32;
        let mut p = view_params([len, 0, 0], sizes, strides);
        p[3] = rank;
        Some(self.run(index, &[raw(c), raw(a), raw(b)], p, len))
    }

    fn curve(&self, c: Bent, x: &Buf, g: Option<&Buf>, len: usize) -> Option<Buf> {
        let index = self.kernel(&curve::native::kernels()[g.is_some() as usize])?;
        let mut p = params([len, c.curve as usize]);
        p[2..5].copy_from_slice(&c.k.map(f32::to_bits));
        let mems: Vec<u64> = std::iter::once(x).chain(g).map(raw).collect();
        Some(self.run(index, &mems, p, len))
    }

    fn halves(&self, f: Small, ty: DType, x: &Buf, y: Option<&Buf>, len: usize) -> Option<Buf> {
        let slope = matches!(f, Small::Curve(c) if c.curve.is_slope());
        let index = self.kernel(&halves::native::kernels()[if slope { 3 } else { y.is_some() as usize }])?;
        let words = ty.words(len);
        let mut p = halves_params(f, ty, len)?;
        p[0] = if y.is_some() { words } else { words.div_ceil(halves::native::WORDS) } as u32;
        let mems: Vec<u64> = std::iter::once(x).chain(y).map(raw).collect();
        Some(self.run(index, &mems, p, words))
    }

    fn halves_turned(&self, f: Small, ty: DType, x: &Buf, turn: &[u32; 12], len: usize) -> Option<Buf> {
        let index = self.kernel(&halves::native::kernels()[2])?;
        let mut p = halves_params(f, ty, len)?;
        p[halves::native::TURN..][..turn.len()].copy_from_slice(turn);
        Some(self.run(index, &[raw(x)], p, ty.words(len)))
    }

    fn pair(&self, f: Pair, [a, b]: [&Buf; 2], at: [usize; 2], shape: &[usize], sa: &[usize], sb: &[usize]) -> Option<Buf> {
        let index = self.kernel(&curve::native::kernels()[2])?;
        let len = shape.iter().product();
        let (sizes, [sa, sb]) = collapse(shape, [sa, sb]);
        // Which operands are read in order, without finding their place by dividing.
        let mut inner = 1;
        let mut order = 3;
        for (d, &n) in sizes.iter().enumerate().rev() {
            order &= (sa[d] == inner) as u32 | ((sb[d] == inner) as u32) << 1;
            inner *= n;
        }
        let mut p = view_params([len, f as usize, sizes.len()], sizes, [sa, sb]);
        (p[3], p[4], p[5]) = (at[0] as u32, at[1] as u32, order);
        Some(self.run(index, &[raw(a), raw(b)], p, len))
    }

    fn reduce(&self, ty: DType, op: Reduce, a: &Buf, outer: usize, n: usize, inner: usize) -> Buf {
        let done = self.aggregate_lines(a, &Aggregate::of(ty, op, [outer, n, inner]));
        // Lines without elements.
        done.unwrap_or_else(|| self.upload(vec![0; outer * inner]))
    }

    fn arg_extreme(&self, ty: DType, a: &Buf, outer: usize, n: usize, inner: usize, min: bool) -> Option<Buf> {
        let int = ty == DType::I32;
        let (mut found, mut count): (Option<Buf>, usize) = (None, n);
        loop {
            let parts = count.div_ceil(REDUCE_FAN);
            let len = outer * parts * inner;
            let p = params([len, count, inner, parts, REDUCE_FAN, n, min as usize, int as usize, found.is_none() as usize]);
            // The first pass has no candidates to read; `a` stands in for them.
            let candidates = raw(found.as_ref().unwrap_or(a));
            found = Some(self.run(ARG_EXTREME, &[raw(a), candidates], p, len));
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
        let (sizes, [st]) = collapse(&v.sizes, [&v.strides]);
        let p = view_params([v.len(), v.offset, sizes.len()], sizes, [st]);
        self.run(GATHER, &[raw(a)], p, v.len())
    }

    fn scatter(&self, a: &Buf, v: &View, len: usize) -> Buf {
        let out = self.run(CLEAR, &[], params([len]), len);
        let (sizes, [st]) = collapse(&v.sizes, [&v.strides]);
        let p = view_params([v.len(), v.offset, sizes.len()], sizes, [st]);
        self.launch(
            SCATTER,
            &[raw(&out), raw(a)],
            p,
            v.len().div_ceil(self.0.driver.group()),
        );
        out
    }

    fn concat(&self, a: &Buf, b: &Buf, outer: usize, na: usize, nb: usize) -> Option<Buf> {
        self.custom(crate::backend::movement::join(), &[a, b], &[na as u32, nb as u32, 0, 0], outer * (na + nb))
    }

    fn matmul(&self, a: &Buf, b: &Buf, d: MatMul) -> Buf {
        if let Some(y) = self.vector_product(a, b, &d) {
            return y;
        }
        // In TF32 the library of the vendor is as fast as the memory.
        if !(self.tf32() && self.units().is_some_and(|u| u.library()))
            && let Some(y) = self.long_product(a, b, &d)
        {
            return y;
        }
        // Their items count on groups of this size.
        let whole = self.0.driver.group() == small_product::TILE * small_product::TILE;
        if whole
            && (!self.shares_memory() || (!d.ta && !d.tb))
            && small_product::pays(&d)
            && let Some(y) = self.custom(small_product::kernel(), &[a, b], &small_product::params(&d), d.m * d.n)
        {
            return y;
        }
        let MatMul {
            batch,
            m,
            k,
            n,
            ta,
            tb,
        } = d;
        // A as m x k and B as n x k, each stored either way round.
        let operand = |buf: &Buf, rows, cols, flip: bool| {
            let g = if flip {
                Grid::dense(cols, rows).transposed()
            } else {
                Grid::dense(rows, cols)
            };
            (raw(buf), Operand::new(&g, rows * cols).unwrap())
        };
        if raw(a) == raw(b) && ta != tb && super::halves_pay(m, k) && !self.tf32() {
            let sides = [operand(a, m, k, ta), operand(b, n, k, !tb)];
            let c = Operand::new(&Grid::dense(m, n), 0).unwrap();
            return self.own_product(sides, c, [batch, m, k, n], None, true);
        }
        self.product(
            [operand(a, m, k, ta), operand(b, n, k, !tb)],
            Operand::new(&Grid::dense(m, n), 0).unwrap(),
            [batch, m, k, n],
            None,
            self.tf32(),
        )
    }

    fn half_products(&self, _ty: DType) -> bool {
        self.units().is_some()
    }
    fn set_tf32(&self, on: bool) -> bool {
        // AMD's packed instructions read pairs of 16-bit values, never TF32 words.
        let can = !self.0.driver.pairs() && self.units().is_some_and(|u| u.tf32());
        self.0.tf32.store(on && can, Ordering::Relaxed);
        self.0.rough.store(on, Ordering::Relaxed);
        can
    }
    fn tf32(&self) -> bool {
        self.0.tf32.load(Ordering::Relaxed)
    }
    fn matmul_half(&self, a: &Buf, b: &Buf, types: [DType; 2], d: MatMul) -> Option<Buf> {
        self.half_matmul(a, b, types, d)
    }
    fn conv(&self, a: &Buf, b: &Buf, types: [DType; 2], c: &Convolution, pass: Pass) -> Option<Buf> {
        self.library_conv(a, b, types, c, pass)
    }

    fn matmul_packed(&self, a: &Buf, w: &Buf, ty: DType, [m, k, n]: [usize; 3]) -> Option<Buf> {
        if !self.streams(ty, m, k, n * k) && widen_packed(ty, m, n * k, self.0.driver.packed_rows()) {
            return None;
        }
        self.packed_product(a, w, ty, [m, k, n])
    }

    fn matmul_packed_each(&self, a: &Buf, ws: &[&Buf], ty: DType, mk: [usize; 2], rows: &[usize]) -> Option<Vec<Buf>> {
        self.joined_products(a, ws, ty, mk, rows)
    }

    fn matmul_packed_swiglu(&self, a: &Buf, gate: &Buf, up: &Buf, ty: DType, mkn: [usize; 3]) -> Option<Buf> {
        self.streamed_swiglu(a, [gate, up], ty, mkn)
    }

    fn select(&self, a: &Buf, idx: &[u32], width: usize) -> Buf {
        let len = idx.len() * width;
        let table = self.host(idx);
        self.run(SELECT, &[raw(a), table.mem], params([len, width]), len)
    }

    fn select_indexed(&self, a: &Buf, idx: &Buf, count: usize, width: usize) -> Option<Buf> {
        let len = count * width;
        Some(self.run(SELECT, &[raw(a), raw(idx)], params([len, width]), len))
    }

    fn select_reduce(&self, op: Reduce, a: &Buf, idx: &[u32], rows: usize, width: usize) -> Buf {
        self.reduce_groups(op, a, &self.upload(group_rows(idx, rows)), rows, width)
    }

    fn group(&self, idx: &Buf, count: usize, rows: usize) -> Option<Buf> {
        let order = self.argsort(idx, 1, count)?;
        let len = rows + 1 + count;
        Some(self.run(GROUP_ROWS, &[raw(&order), raw(idx)], params([len, rows, count]), len))
    }

    fn reduce_groups(&self, op: Reduce, a: &Buf, groups: &Buf, rows: usize, width: usize) -> Buf {
        let len = rows * width;
        let p = params([len, width, rows, op as usize, op.identity().to_bits() as usize]);
        self.run(REDUCE_GROUPS, &[raw(a), raw(groups)], p, len)
    }

    fn last_writer(&self, idx: &Buf, count: usize, rows: usize) -> Option<Buf> {
        let out = self.run(IOTA, &[], params([rows]), rows);
        let groups = count.div_ceil(self.0.driver.group());
        self.launch(LAST_WRITER, &[raw(&out), raw(idx)], params([count, rows]), groups);
        Some(out)
    }

    fn argsort(&self, keys: &Buf, lines: usize, n: usize) -> Option<Buf> {
        if lines * n == 0 {
            return Some(Arc::new(self.alloc(0)));
        }
        let s = Sort { ty: DType::I32, lines, n, first: 0, count: n, descending: false };
        let [_, order] = self.sort_lines(keys, &s, false);
        Some(order)
    }
    fn sort(&self, a: &Buf, s: &Sort) -> Option<[Buf; 2]> {
        Some(self.sort_lines(a, s, true))
    }
    fn number_runs(&self, ty: DType, sorted: &Buf, n: usize) -> Option<Buf> {
        (n > 0).then(|| self.run_numbers(ty, sorted, n))
    }
    fn undo_sort(&self, order: &Buf, run: &Buf, n: usize, runs: usize) -> Option<[Buf; 2]> {
        (n > 0 && runs > 0).then(|| self.run_places(order, run, n, runs))
    }
    fn scan(&self, a: &Buf, s: &Scan) -> Option<Buf> {
        Some(self.scan_lines(a, s))
    }
    fn running_extreme(&self, ty: DType, a: &Buf, shape: [usize; 3], min: bool) -> Option<[Buf; 2]> {
        Some(self.extreme_lines(ty, a, shape, min))
    }

    fn fusion_limits(&self) -> Option<fusion::Limits> {
        let (alone, curves_alone, pairs_alone) = self.0.driver.alone();
        Some(fusion::Limits { buffers: 16, params: 47, alone, curves_alone, pairs_alone })
    }
    fn compile(&self, key: &str, program: &fusion::Program) -> Result<bool> {
        let name = format!("chain_{:016x}", hash(key));
        let c = fused::source(program, &name, self.each(program));
        let index = self.0.driver.load(&Kernel { name, c: Some(c), ..Kernel::default() })?;
        lock(&self.0.custom).insert(key.to_string(), index);
        Ok(index.is_some())
    }

    fn fused(&self, key: &str, program: &fusion::Program, inputs: &[&Buf]) -> Option<Vec<Buf>> {
        let index = lock(&self.0.custom).get(key).copied()??;
        if let Some(s) = &program.fold {
            return Some(vec![self.aggregate_from(Some(index), inputs, s, &program.params())?]);
        }
        let mut p = params([program.len]);
        let values = program.params();
        p[1..=values.len()].copy_from_slice(&values);
        let outputs: Vec<NativeBuf> = program.outputs.iter().map(|_| self.alloc(program.len)).collect();
        let mems: Vec<u64> = outputs.iter().map(|o| o.mem).chain(inputs.iter().map(|b| raw(b))).collect();
        self.launch(index, &mems, p, program.len.div_ceil(self.each(program) * self.0.driver.group()));
        Some(outputs.into_iter().map(|o| Arc::new(o) as Buf).collect())
    }

    fn custom(&self, k: &Kernel, inputs: &[&Buf], values: &[u32], out_words: usize) -> Option<Buf> {
        if crate::backend::sequences::is_attend_tiles(k) {
            return self.attention_tiles(inputs, values, out_words);
        }
        if let ("window_unpool", &[at, v]) = (&k.name[..], inputs) {
            return self.window_unpool([at, v], values, out_words);
        }
        let spots = crate::backend::sequences::class_loss_spots(k, values).filter(|_| out_words > 0);
        let index = self.kernel(spots.unwrap_or(k))?;
        assert!(values.len() < 48, "kernel {} has more than 47 parameters", k.name);
        let mut p = params([out_words]);
        p[1..=values.len()].copy_from_slice(values);
        let mems: Vec<u64> = inputs.iter().map(|b| raw(b)).collect();
        if spots.is_some() {
            let out = self.run(CLEAR, &[], params([out_words]), out_words);
            let mems: Vec<u64> = std::iter::once(raw(&out)).chain(mems).collect();
            self.launch(index, &mems, p, (out_words / values[0] as usize).div_ceil(self.0.driver.group()));
            return Some(out);
        }
        let groups = crate::backend::sequences::groups(k, values);
        if let Some(groups) = groups.or_else(|| crate::backend::activations::groups(k, values)) {
            // Their items count on groups of this size.
            if self.0.driver.group() != crate::backend::sequences::ROWS {
                return None;
            }
            let out = self.alloc(out_words);
            let mems: Vec<u64> = std::iter::once(out.mem).chain(mems).collect();
            self.launch(index, &mems, p, groups);
            return Some(Arc::new(out));
        }
        let items = crate::backend::flags::items(k, out_words, false);
        let by_rows = crate::backend::paired::items(k, values);
        // Their items count on groups of this size.
        if by_rows.is_some() && self.0.driver.group() != crate::backend::paired::TEAM {
            return None;
        }
        let items = items.or(by_rows);
        if let Some(items) = items.or_else(|| crate::backend::movement::items(k, values, out_words)) {
            let out = self.alloc(out_words);
            let mems: Vec<u64> = std::iter::once(out.mem).chain(mems).collect();
            self.launch(index, &mems, p, items.div_ceil(self.0.driver.group()));
            return Some(Arc::new(out));
        }
        Some(self.run(index, &mems, p, out_words))
    }

    fn fold(&self, a: &Buf, f: Fold) -> Buf {
        let len = f.len();
        let mut values = vec![len, f.c];
        for v in [f.size, f.kernel, f.stride, f.dilation, f.windows()] {
            values.extend(v);
        }
        let p: [usize; 17] = values.try_into().unwrap();
        self.run(FOLD, &[raw(a)], params(p), len)
    }

    fn softmax(&self, a: &Buf, outer: usize, n: usize, inner: usize, log: bool) -> Option<Buf> {
        let len = outer * n * inner;
        if len == 0 {
            return None;
        }
        // Short rows take one item each: a group for every one would be mostly idle.
        if inner > 1 || n <= SHORT_ROW {
            let p = params([outer * inner, n, inner, log as usize]);
            return Some(self.run(SOFTMAX_COLS, &[raw(a)], p, len));
        }
        let out = self.alloc(len);
        // Teams of a quarter or a sixteenth of a group, where an item can hold its share of the row.
        let fits = |rows: usize| n * rows <= 4 * self.0.driver.group();
        let rows = if fits(16) { 16 } else if fits(4) { 4 } else { 1 };
        let p = params([n, log as usize, outer, rows]);
        self.launch(SOFTMAX_ROWS, &[out.mem, raw(a)], p, outer.div_ceil(rows));
        Some(Arc::new(out))
    }

    fn write(&self, dst: &mut Buf, src: &Buf, v: &View) -> bool {
        // Launches run in order, so only a handle somebody else keeps could see the change.
        if Arc::get_mut(dst).is_none() {
            return false;
        }
        let (sizes, [st]) = collapse(&v.sizes, [&v.strides]);
        let p = view_params([v.len(), v.offset, sizes.len()], sizes, [st]);
        let groups = v.len().div_ceil(self.0.driver.group());
        self.launch(SCATTER, &[raw(dst), raw(src)], p, groups);
        true
    }

    fn optimize(&self, s: &super::Step, w: &mut Buf, states: &mut [&mut Buf], g: &Buf, len: usize) -> bool {
        let Some(kernel) = self.kernel(s.kernel()) else {
            return false;
        };
        // Launches run in order, so only a handle somebody else keeps could see a change.
        for b in states.iter_mut() {
            if Arc::get_mut(b).is_none() {
                **b = self.gather(b, &View::whole(len));
            }
        }
        let new = Arc::get_mut(w).is_none().then(|| self.alloc(len));
        let mut mems = vec![new.as_ref().map_or(raw(w), |b| b.mem)];
        mems.extend(states.iter().map(|b| raw(b)));
        mems.extend([raw(w), raw(g)]);
        let mut p = params([len]);
        let values = s.params();
        p[1..=values.len()].copy_from_slice(&values);
        self.launch(kernel, &mems, p, len.div_ceil(self.0.driver.group()));
        if let Some(new) = new {
            *w = Arc::new(new);
        }
        true
    }

    fn write_rows(&self, dst: &mut Buf, src: &Buf, at: &Buf, [heads, n, room, width]: [usize; 4]) -> bool {
        if Arc::get_mut(dst).is_none() {
            return false;
        }
        let words = heads * n * width;
        let groups = words.div_ceil(self.0.driver.group());
        self.launch(WRITE_ROWS, &[raw(dst), raw(src), raw(at)], params([words, n, room, width]), groups);
        true
    }

    fn attention_rows(&self, q: &Buf, k: &Buf, v: &Buf, at: &Buf, a: &RowAttention) -> Option<Buf> {
        let &RowAttention { heads, kv_heads, n, room, d, .. } = a;
        if !d.is_multiple_of(4) || d / 4 > self.0.driver.group() {
            return None;
        }
        let out = self.alloc(heads * n * d);
        let mut p = params([n, heads / kv_heads, room, d]);
        p[4] = a.scale.to_bits();
        let kernel = ATTEND_ROWS + stored(a.dtype);
        self.launch(kernel, &[out.mem, raw(q), raw(k), raw(v), raw(at)], p, heads * n);
        Some(Arc::new(out))
    }

    fn attends_blocks(&self, dtype: DType) -> bool {
        dtype == DType::Q8_0
    }
    fn attends_prompts(&self, n: usize, d: usize, cache: DType) -> bool {
        self.attends(n, d, cache)
    }
    fn attention_step(&self, s: &AttentionStep, cache: [&mut Buf; 2]) -> Option<Buf> {
        self.step_attention(s, cache)
    }
    fn add_rms_norm(&self, ab: [&Buf; 2], scale: Option<&Buf>, rows: usize, n: usize, eps: f32) -> Option<[Buf; 2]> {
        self.sum_and_norm(ab, scale, rows, n, eps)
    }

    fn rms_norm(&self, x: &Buf, scale: Option<&Buf>, rows: usize, n: usize, eps: f32) -> Option<Buf> {
        let out = self.alloc(rows * n);
        let mut p = params([n, scale.is_some() as usize]);
        p[2] = eps.to_bits();
        self.launch(RMS_NORM, &[out.mem, raw(x), raw(scale.unwrap_or(x))], p, rows);
        Some(Arc::new(out))
    }

    fn rope(&self, x: &Buf, cos: &Buf, sin: &Buf, r: &Rotary) -> Option<Buf> {
        let len = r.outer * r.time * r.d;
        let p = params([len, r.d, r.time, r.dims / 2, r.interleaved as usize]);
        Some(self.run(ROPE, &[raw(x), raw(cos), raw(sin)], p, len))
    }

    fn swiglu(&self, gate: &Buf, up: &Buf, len: usize) -> Option<Buf> {
        Some(self.run(SWIGLU, &[raw(gate), raw(up)], params([len]), len))
    }

    /// Few queries take one kernel, a group per query. Many are two products that read the keys and
    /// values where they are, with a softmax between them.
    fn attention(&self, q: &Buf, k: &Buf, v: &Buf, a: &Attention) -> Option<Buf> {
        let &Attention { batch, heads, kv_heads, tq, tk, room, d, .. } = a;
        if a.visible(0) == 0 {
            return None;
        }
        if tq < MANY_QUERIES && d.is_multiple_of(4) && d / 4 <= self.0.driver.group() {
            let lines = batch * heads * tq;
            let out = self.alloc(lines * d);
            let mut p = params([heads, kv_heads, tq, tk, room, d, a.causal as usize]);
            p[7] = a.scale.to_bits();
            let kernel = ATTEND + stored(a.dtype);
            self.launch(kernel, &[out.mem, raw(q), raw(k), raw(v)], p, lines);
            return Some(Arc::new(out));
        }
        if let Some(ty) = a.half
            && let Some(y) = self.half_attention(q, k, v, a, ty)
        {
            return Some(y);
        }
        let (k, v) = if a.dtype != DType::F32 {
            let wide = |b: &Buf| self.cast(b, a.dtype, DType::F32, batch * kv_heads * room * d);
            (wide(k), wide(v))
        } else {
            (k.clone(), v.clone())
        };
        Some(self.attention_parts(q, &k, &v, a))
    }

    /// An implicit product: the windows are read in place and the result lands as `[n, out, lh, lw]`.
    fn conv2d(&self, x: &Buf, weight: &Buf, c: Conv) -> Option<Buf> {
        self.convolution_pass(x, weight, &c.into(), Pass::Forward).or_else(|| self.conv_forward(x, weight, c.into()))
    }

    fn conv2d_input_grad(&self, g: &Buf, weight: &Buf, c: Conv) -> Option<Buf> {
        self.convolution_pass(g, weight, &c.into(), Pass::InputGrad)
            .or_else(|| self.conv_input_grad(g, weight, c.into()))
    }
    fn conv2d_weight_grad(&self, g: &Buf, x: &Buf, c: Conv) -> Option<Buf> {
        self.convolution_pass(g, x, &c.into(), Pass::WeightGrad).or_else(|| self.conv_weight_grad(g, x, c.into()))
    }
    fn convolve(&self, a: &Buf, b: &Buf, f: Fold, [out, groups]: [usize; 2], pass: Pass) -> Option<Buf> {
        let whole = Convolution::unpadded(f, out, groups);
        if let Some(y) = self.convolution_pass(a, b, &whole, pass) {
            return Some(y);
        }
        // Two spatial axes at most, which leaves three per grid.
        let c = super::planar::Planar::from_fold(f, out, groups)?;
        match pass {
            Pass::Forward => self.conv_forward(a, b, c),
            Pass::InputGrad => self.conv_input_grad(a, b, c),
            Pass::WeightGrad => self.conv_weight_grad(a, b, c),
        }
    }
    fn max_positions(&self, a: &Buf, windows: &[u32; 12], len: usize) -> Option<[Buf; 2]> {
        self.window_peaks(a, windows, len)
    }
    fn max_pool2d(&self, x: &Buf, w: Windows) -> Option<Buf> {
        Some(self.pool_max(x, w))
    }
    fn max_pool2d_grad(&self, x: &Buf, y: &Buf, g: &Buf, w: Windows) -> Option<Buf> {
        Some(self.pool_grad(x, y, g, w))
    }
    fn depthwise(&self, a: &Buf, b: &Buf, f: Fold, pass: Pass) -> Option<Buf> {
        Some(self.depthwise_pass(a, b, f, pass))
    }
    fn norm_rows(&self, a: &Buf, s: &RowNorm) -> Option<Buf> {
        self.narrow_norm(a, s)
    }
    fn normalize(&self, a: &Buf, rows: usize, n: usize, eps: f32) -> Option<Buf> {
        self.normalize_rows(a, rows, n, eps, None)
    }
    fn normalize_scaled(&self, a: &Buf, rows: usize, n: usize, eps: f32, s: Scaling) -> Option<Buf> {
        self.normalize_rows(a, rows, n, eps, Some(s))
    }
    fn convolution(&self, a: &Buf, b: &Buf, c: &Convolution, pass: Pass) -> Option<Buf> {
        self.convolution_pass(a, b, c, pass)
    }
    fn resample(&self, a: &Buf, planes: usize, axes: [&Taps; 2], factor: f32) -> Option<Buf> {
        Some(self.resampled(a, planes, axes, factor))
    }
    fn lstm_cell(&self, gates: &Buf, c: &Buf, peephole: Option<&Buf>, batch: usize, hidden: usize) -> Option<Buf> {
        Some(self.lstm_step(gates, c, peephole, batch, hidden))
    }
    fn lstm(&self, z: &Buf, w: &Buf, state: [&Buf; 2], s: Sequence) -> Option<Buf> {
        self.lstm_sequence(z, w, state, s)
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
    fn gated_delta(&self, qkv: [&Buf; 3], gates: [&Buf; 2], state: &Buf, d: Delta) -> Option<Buf> {
        Some(self.delta_sequence(qkv, gates, state, d))
    }
}
