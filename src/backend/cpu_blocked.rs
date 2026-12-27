//! Convolutions and pooling of images with their channels in blocks, as wide as a register: 16 with
//! AVX-512 and 8 with AVX2 and NEON. onnxruntime and oneDNN call this layout NCHWc.
//!
//! An image of `c` channels is `ceil(c / 16)` planes of `h x w` pixels of 16 values, and each of
//! those is one register and one cache line. A convolution then multiplies straight from the image
//! to the result, without gathering its windows into a matrix first, and adds the bias, another
//! image and the limits of an activation while the sums are still in registers.
//!
//! The channels that fill the last block hold anything, and nothing reads them.
//!
//! The kernels are in `cpu_blocked/kernels.rs`, for any register of `cpu_blocked/vectors.rs`.

mod kernels;
mod vectors;

use kernels::{Step, Tile};
use std::ops::Range;
pub(crate) use vectors::MOST;

/// The instructions that the kernels use.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Isa {
    #[cfg(target_arch = "x86_64")]
    Avx512,
    #[cfg(target_arch = "x86_64")]
    Avx2,
    #[cfg(target_arch = "aarch64")]
    Neon,
}

/// Calls a function of the module of each kind of register.
macro_rules! with {
    ($isa:expr, $f:ident ( $($x:expr),* )) => {
        match $isa {
            #[cfg(target_arch = "x86_64")]
            Isa::Avx512 => kernels::avx512::$f($($x),*),
            #[cfg(target_arch = "x86_64")]
            Isa::Avx2 => kernels::avx2::$f($($x),*),
            #[cfg(target_arch = "aarch64")]
            Isa::Neon => kernels::neon::$f($($x),*),
        }
    };
}

impl Isa {
    /// The best that this CPU has, with blocks of `most` channels or fewer. Every function here that
    /// takes an `Isa` counts on it having come from here.
    pub fn best(most: usize) -> Option<Isa> {
        #[cfg(target_arch = "x86_64")]
        {
            if most >= 16 && is_x86_feature_detected!("avx512f") {
                return Some(Isa::Avx512);
            }
            if most >= 8 && is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
                return Some(Isa::Avx2);
            }
        }
        #[cfg(target_arch = "aarch64")]
        if most >= 8 && std::arch::is_aarch64_feature_detected!("neon") {
            return Some(Isa::Neon);
        }
        None
    }

    /// Channels of a block.
    pub fn lanes(self) -> usize {
        match self {
            #[cfg(target_arch = "x86_64")]
            Isa::Avx512 => 16,
            _ => 8,
        }
    }

    /// Pixels that a tile computes at once, at most, for a count of blocks of outputs: with 32
    /// registers, up to 24 of sums, besides the weights and the input; with 16, up to 12.
    fn wide(self, blocks: usize) -> usize {
        match self {
            #[cfg(target_arch = "x86_64")]
            Isa::Avx512 => [0, 14, 12, 8, 6][blocks],
            _ => [0, 12, 6][blocks],
        }
    }

    /// Blocks of outputs of a tile, at most.
    fn tall(self) -> usize {
        match self {
            #[cfg(target_arch = "x86_64")]
            Isa::Avx512 => 4,
            _ => 2,
        }
    }
}

/// Inputs of a 1x1 convolution that are added before the sums leave their registers.
const DEEP: usize = 256;
/// The same for larger kernels. With 16, 8 lanes took up to 13 % longer and 16 up to 4 %.
const NARROW: usize = 128;
/// Pixels of a 1x1 convolution that go through all the inputs together: at most, to stay in the
/// cache, and at least, to use the weights more than once.
const CHUNK: usize = 192;
const LEAST: usize = 12;
/// Pixels of a result that are few enough for threads to share it out by fewer blocks at once. Tasks
/// of four blocks left some threads waiting: resnet18 took 11 % longer.
const SMALL: usize = 64;
/// Products that are worth a task of their own.
const TASK: usize = 1 << 17;

/// A cache line. Registers that cross from one to the next cost two reads.
#[derive(Clone, Copy)]
#[repr(C, align(64))]
pub(crate) struct Line([f32; Line::VALUES]);

impl Line {
    pub const VALUES: usize = 16;
}

/// Memory for `count` values, in whole lines.
pub(crate) fn lines(count: usize) -> Vec<Line> {
    vec![Line([0.0; Line::VALUES]); count.div_ceil(Line::VALUES)]
}

fn values(x: &[Line]) -> &[f32] {
    // SAFETY: a line is nothing but its values.
    unsafe { std::slice::from_raw_parts(x.as_ptr().cast(), x.len() * Line::VALUES) }
}

fn values_mut(x: &mut [Line]) -> &mut [f32] {
    // SAFETY: as above.
    unsafe { std::slice::from_raw_parts_mut(x.as_mut_ptr().cast(), x.len() * Line::VALUES) }
}

/// Where the windows of a convolution or a pooling go, by rows and columns.
#[derive(Clone, Debug)]
pub(crate) struct Windows {
    pub image: [usize; 2],
    pub out: [usize; 2],
    pub kernel: [usize; 2],
    pub stride: [usize; 2],
    pub dilation: [usize; 2],
    /// Zeros before the image. Those after it follow from `out`.
    pub before: [usize; 2],
}

impl Windows {
    /// The entries of the kernel that fall on the image for output `o` of axis `d`, and the first
    /// position they read.
    fn inside(&self, d: usize, o: usize) -> (Range<usize>, usize) {
        let (step, before) = (self.dilation[d], self.before[d]);
        let start = o * self.stride[d];
        let first = before.saturating_sub(start).div_ceil(step).min(self.kernel[d]);
        let end = (self.image[d] + before).saturating_sub(start).div_ceil(step);
        let end = end.clamp(first, self.kernel[d]);
        let at = if first < end { start + first * step - before } else { 0 };
        (first..end, at)
    }

    /// Whether every window has something of the image.
    pub fn covers(&self) -> bool {
        (0..2).all(|d| (0..self.out[d]).all(|o| !self.inside(d, o).0.is_empty()))
    }

    /// The outputs along axis `d` whose windows are whole.
    fn whole(&self, d: usize) -> Range<usize> {
        let (s, before) = (self.stride[d], self.before[d]);
        let reach = (self.kernel[d] - 1) * self.dilation[d] + 1;
        let from = before.div_ceil(s).min(self.out[d]);
        let to = (before + self.image[d] + s).saturating_sub(reach) / s;
        from..to.clamp(from, self.out[d])
    }
}

/// [`Windows`] with what a tile asks of them ready. The divisions of every tile cost convolutions of a
/// kernel for each channel up to a fifth of their time.
struct Grid {
    w: Windows,
    whole: [Range<usize>; 2],
    /// [`Windows::inside`] of every output.
    inside: [Vec<(Range<usize>, usize)>; 2],
}

impl Grid {
    fn new(w: Windows) -> Grid {
        Grid {
            whole: [w.whole(0), w.whole(1)],
            inside: [0, 1].map(|d| (0..w.out[d]).map(|o| w.inside(d, o)).collect()),
            w,
        }
    }

    /// The part of a row whose windows are whole, in tiles of up to `most`.
    fn tiles(&self, row: usize, most: usize) -> impl Iterator<Item = Tiled> {
        cuts(self.whole[1].clone(), most).map(move |t| Tiled {
            row,
            col: t.start,
            count: t.len(),
            down: false,
        })
    }

    /// The columns of the other pixels.
    fn edges(&self) -> impl Iterator<Item = usize> {
        (0..self.whole[1].start).chain(self.whole[1].end..self.w.out[1])
    }

    /// The other pixels of some rows. Those of a column miss the same part of the kernel, so they go
    /// in tiles downwards: one by one, each waited for its last product, and with 8 lanes a result of
    /// 7x7 took 20 % longer.
    fn sides(&self, rows: Range<usize>, most: usize) -> impl Iterator<Item = Tiled> {
        let whole = &self.whole[0];
        let from = whole.start.clamp(rows.start, rows.end);
        let to = whole.end.clamp(from, rows.end);
        self.edges().flat_map(move |col| {
            let edge = (rows.start..from).chain(to..rows.end).map(|r| r..r + 1);
            edge.chain(cuts(from..to, most)).map(move |t| Tiled {
                row: t.start,
                col,
                count: t.len(),
                down: true,
            })
        })
    }

    /// Turns the step of a pass, or of another tile of it, into that of this one, and says where it
    /// starts. `lane` is the distance between two pixels of the image, and `l` that of the result.
    ///
    /// The step changes in its place, because the CPU has to wait to copy what has just been written: with
    /// the shortest tiles that took 1.6 times as long.
    fn tiled(&self, t: &Tiled, step: &mut Step, lane: usize, l: usize) -> Tap {
        let (rows, line) = &self.inside[0][t.row];
        let (cols, left) = &self.inside[1][t.col];
        let w = &self.w;
        let iw = w.image[1];
        step.rows = rows.len();
        step.cols = cols.len();
        step.x_pixel = lane * if t.down { w.stride[0] * iw } else { w.stride[1] };
        step.y_pixel = l * if t.down { w.out[1] } else { 1 };
        Tap {
            weight: rows.start * w.kernel[1] + cols.start,
            image: (line * iw + left) * lane,
            out: (t.row * w.out[1] + t.col) * l,
        }
    }
}

/// Pixels that are computed at once, one after another in a row or in a column.
struct Tiled {
    row: usize,
    col: usize,
    count: usize,
    down: bool,
}

/// Where a tile starts: the entry of the kernel, and the values before it in a plane of the image and
/// of the result.
struct Tap {
    weight: usize,
    image: usize,
    out: usize,
}

/// Cuts a range into tiles of nearly the same width, of `most` at most.
fn cuts(r: Range<usize>, most: usize) -> impl Iterator<Item = Range<usize>> {
    let (from, n) = (r.start, r.len());
    let parts = n.div_ceil(most);
    (0..parts).map(move |i| from + i * n / parts..from + (i + 1) * n / parts)
}

/// How the work of an operation is cut into tasks.
#[derive(Clone, Copy, Debug)]
struct Deal {
    /// Units of output blocks, and rows, of each task.
    units: usize,
    rows: usize,
    /// Tasks for each image.
    across: usize,
    down: usize,
}

/// How many tasks to cut `work` products into. Several for each thread, because not all cores are as
/// fast.
fn tasks(work: usize, threads: usize) -> usize {
    if threads == 1 {
        1
    } else {
        (4 * threads).min(work / TASK).max(1)
    }
}

impl Deal {
    /// About `want` tasks: that many or more if `fine`, and otherwise that many or fewer.
    fn new(units: usize, rows: usize, want: usize, fine: bool) -> Deal {
        let each = units.div_ceil(want);
        let across = units.div_ceil(each);
        let down = want.div_ceil(across);
        let rows_each = if fine {
            (rows / down).max(1)
        } else {
            rows.div_ceil(down)
        };
        Deal {
            units: each,
            rows: rows_each,
            across,
            down: rows.div_ceil(rows_each),
        }
    }
    fn len(&self) -> usize {
        self.across * self.down
    }
    fn task(&self, i: usize, units: usize, rows: usize) -> (Range<usize>, Range<usize>) {
        let (u, r) = (i / self.down * self.units, i % self.down * self.rows);
        (u..(u + self.units).min(units), r..(r + self.rows).min(rows))
    }
}

/// What an activation does to a value.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Limits {
    None,
    /// 0 for NaN too, as in the rest of forja.
    Relu,
    /// NaN stays.
    Between(f32, f32),
}

/// Which inputs an output reads.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Reads {
    All,
    /// The channel in its place.
    Own,
    /// Those of its group, and a block of outputs has whole groups.
    Group,
}

/// A convolution with its weights ready.
pub(crate) struct Conv {
    isa: Isa,
    grid: Grid,
    inputs: usize,
    reads: Reads,
    /// Inputs of a group.
    deep: usize,
    /// The input is `[channels, h, w]`, without blocks.
    planar: bool,
    /// 1x1 without stride or padding: the rows are nothing to it.
    flat: bool,
    weights: Vec<Line>,
    bias: Vec<Line>,
    /// With groups, the lanes that each block of outputs takes for each input of a group.
    lanes: Vec<[u32; MOST]>,
    /// The block of inputs of each of those.
    blocks_read: Vec<usize>,
    /// Blocks of outputs.
    blocks: usize,
    limits: Limits,
}

/// The input of a convolution for one image.
#[derive(Clone, Copy)]
pub(crate) enum Input<'a> {
    /// All its values, in blocks or not.
    Whole(*const f32),
    /// The first pixel of each channel, wherever it is. The next one is a block further.
    Listed(&'a [*const f32]),
}

impl Input<'_> {
    /// The input from value `at` of block `first` on, for a step that starts with that block.
    ///
    /// # Safety
    /// The input reaches that far.
    unsafe fn from(self, step: &mut Step, first: usize, lanes: usize, at: usize) -> *const f32 {
        match self {
            // SAFETY: as the caller promises.
            Input::Whole(x) => unsafe { x.add(first * step.x_block + at) },
            Input::Listed(all) => {
                step.list = all[first * lanes..].as_ptr();
                step.ahead = at;
                std::ptr::null()
            }
        }
    }
}

/// Whether groups of `i` inputs and `o` outputs go in one [`Conv`]: if some groups fill a block of
/// outputs, and their inputs are in one block. Others need a convolution for each group.
pub(crate) fn groups_share_blocks(isa: Isa, i: usize, o: usize) -> bool {
    isa.lanes().is_multiple_of(o) && o.is_multiple_of(i)
}

impl Conv {
    /// `weights` are `[outputs, inputs / groups, h, w]`. `limits` go last. Several `groups` have to be
    /// such that [`groups_share_blocks`].
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        isa: Isa,
        w: Windows,
        [inputs, outputs]: [usize; 2],
        groups: usize,
        planar: bool,
        weights: &[f32],
        bias: Option<&[f32]>,
        limits: Limits,
    ) -> Conv {
        let l = isa.lanes();
        let taps = w.kernel[0] * w.kernel[1];
        let (deep, wide) = (inputs / groups, outputs / groups);
        assert!(weights.len() == outputs * deep * taps && inputs == groups * deep && outputs == groups * wide);
        assert!(groups == 1 || (groups_share_blocks(isa, deep, wide) && !planar));
        assert!(bias.is_none_or(|b| b.len() == outputs));
        let reads = match groups {
            1 => Reads::All,
            _ if deep == 1 && wide == 1 => Reads::Own,
            _ => Reads::Group,
        };
        let blocks = outputs.div_ceil(l);
        // Lines of weights for each tap: the inputs of a group, or whole blocks of them.
        let rows = if reads == Reads::All {
            inputs.next_multiple_of(l)
        } else {
            deep
        };
        let mut packed = lines(blocks * rows * taps * l);
        let to = values_mut(&mut packed);
        for (o, kernels) in weights.chunks_exact(deep * taps).enumerate() {
            for (c, kernel) in kernels.chunks_exact(taps).enumerate() {
                for (i, &v) in kernel.iter().enumerate() {
                    // By blocks of inputs, then taps, then the inputs of the block.
                    let (block, lane, each) = if reads == Reads::All {
                        (c / l, c % l, l)
                    } else {
                        (0, c, deep)
                    };
                    let row = o / l * rows * taps + block * taps * l + i * each + lane;
                    to[row * l + o % l] = v;
                }
            }
        }
        let mut shift = lines(blocks * l);
        let given = bias.into_iter().flatten();
        values_mut(&mut shift)
            .iter_mut()
            .zip(given)
            .for_each(|(to, &b)| *to = b);
        let (mut lanes, mut blocks_read) = (Vec::new(), Vec::new());
        if reads == Reads::Group {
            for block in 0..blocks {
                let first = block * l / wide * deep;
                let start = first % l;
                blocks_read.push(first / l);
                let lane = |c: usize| move |o: usize| if o < l { (start + o / wide * deep + c) as u32 } else { 0 };
                lanes.extend((0..deep).map(|c| std::array::from_fn::<u32, MOST, _>(lane(c))));
            }
        }
        let still = taps == 1 && w.stride == [1, 1] && w.before == [0, 0] && w.out == w.image;
        let flat = still && !planar && reads == Reads::All;
        Conv {
            isa,
            grid: Grid::new(w),
            inputs,
            reads,
            deep,
            planar,
            flat,
            weights: packed,
            bias: shift,
            lanes,
            blocks_read,
            blocks,
            limits,
        }
    }

    fn pixels(&self) -> usize {
        self.grid.w.out[0] * self.grid.w.out[1]
    }

    /// Values of the result for one image.
    pub fn len(&self) -> usize {
        self.blocks * self.pixels() * self.isa.lanes()
    }

    /// Whether the input may be [`Input::Listed`].
    pub fn reads_lists(&self) -> bool {
        !self.planar && self.reads == Reads::All && self.grid.w.stride[1] == 1
    }

    /// Pixels of a channel of the input.
    pub fn plane(&self) -> usize {
        self.grid.w.image[0] * self.grid.w.image[1]
    }

    /// Values of the input for one image.
    pub fn read(&self) -> usize {
        let l = self.isa.lanes();
        self.plane()
            * if self.planar {
                self.inputs
            } else {
                self.inputs.next_multiple_of(l)
            }
    }

    /// Products for one image.
    pub fn work(&self) -> usize {
        self.pixels() * self.weights.len() * Line::VALUES
    }

    /// Output blocks that a tile computes at once.
    fn unit(&self, threads: usize) -> usize {
        match () {
            _ if self.reads != Reads::All => 1,
            _ if threads > 1 && !self.flat && self.pixels() <= SMALL => 2,
            _ => self.isa.tall(),
        }
    }

    fn units(&self, threads: usize) -> usize {
        self.blocks.div_ceil(self.unit(threads))
    }

    /// Pixels of a chunk of a 1x1 convolution: all nearly the same, and enough chunks for the
    /// threads if there are few units.
    fn chunk(&self, threads: usize) -> usize {
        let pixels = self.pixels();
        let want = tasks(self.work(), threads).div_ceil(self.units(threads));
        let parts = want.min(pixels.div_ceil(LEAST)).max(pixels.div_ceil(CHUNK));
        pixels
            .div_ceil(parts)
            .next_multiple_of(self.isa.wide(self.unit(threads)))
    }

    fn rows(&self, threads: usize) -> usize {
        if self.flat {
            self.pixels().div_ceil(self.chunk(threads))
        } else {
            self.grid.w.out[0]
        }
    }

    fn deal(&self, threads: usize) -> Deal {
        let want = tasks(self.work(), threads);
        let fine = self.reads == Reads::All && !self.flat;
        Deal::new(self.units(threads), self.rows(threads), want, fine)
    }

    /// Tasks that [`Conv::run`] is cut into for `threads` threads and one image.
    pub fn tasks(&self, threads: usize) -> usize {
        self.deal(threads).len()
    }

    /// Task `i` of those for `threads`. The sums start from `from`, unless it is null.
    ///
    /// # Safety
    /// `x` has [`Conv::read`] values, or the plane of each input, and `y`, and `from` if it is not
    /// null, [`Conv::len`]. Nobody else uses `y`; `from` may be `y` itself.
    pub unsafe fn run(&self, i: usize, threads: usize, x: Input, from: *const f32, y: *mut f32) {
        if let Input::Listed(all) = x {
            assert!(all.len() == self.inputs && self.reads_lists());
        }
        let (units, rows) = self.deal(threads).task(i, self.units(threads), self.rows(threads));
        let unit = self.unit(threads);
        for u in units {
            let blocks = u * unit..((u + 1) * unit).min(self.blocks);
            // SAFETY: as the caller promises.
            unsafe {
                if let (Reads::Own | Reads::Group, Input::Whole(x)) = (self.reads, x) {
                    self.channels(blocks.start, rows.clone(), x, from, y);
                } else if self.flat {
                    let chunk = self.chunk(threads);
                    for r in rows.clone() {
                        let pixels = r * chunk..((r + 1) * chunk).min(self.pixels());
                        self.points(blocks.clone(), pixels, x, from, y);
                    }
                } else {
                    self.general(blocks, rows.clone(), x, from, y);
                }
            }
        }
    }

    /// Blocks of inputs, if every output reads them.
    fn passes(&self) -> usize {
        self.inputs.div_ceil(self.isa.lanes())
    }

    /// The step of a pass over blocks of inputs `from..to`.
    fn step(&self, from: usize, to: usize) -> Step {
        let l = self.isa.lanes();
        let [ih, iw] = self.grid.w.image;
        let lane = if self.planar { 1 } else { l };
        let taps = self.grid.w.kernel[0] * self.grid.w.kernel[1];
        let deep = self.passes();
        let grouped = self.reads != Reads::All;
        let w_col = l * if grouped { self.deep } else { l };
        Step {
            rows: self.grid.w.kernel[0],
            cols: self.grid.w.kernel[1],
            blocks: to - from,
            last: match () {
                _ if grouped => self.deep,
                _ if to == deep => self.inputs - (deep - 1) * l,
                _ => l,
            },
            x_channel: if self.planar { ih * iw } else { 1 },
            x_pixel: self.grid.w.stride[1] * lane,
            x_col: self.grid.w.dilation[1] * lane,
            x_row: self.grid.w.dilation[0] * iw * lane,
            x_block: ih * iw * l,
            w_col,
            w_row: self.grid.w.kernel[1] * w_col,
            w_block: taps * l * l,
            w_out: deep * taps * l * l,
            y_out: self.pixels() * l,
            y_pixel: l,
            finish: to == deep || grouped,
            limits: self.limits,
            list: std::ptr::null(),
            ahead: 0,
            lanes: std::ptr::null(),
        }
    }

    fn bias(&self, block: usize) -> *const f32 {
        values(&self.bias)[block * self.isa.lanes()..].as_ptr()
    }

    /// Some pixels of a 1x1 convolution.
    ///
    /// # Safety
    /// That of [`Conv::run`].
    unsafe fn points(&self, blocks: Range<usize>, pixels: Range<usize>, x: Input, from: *const f32, y: *mut f32) {
        let l = self.isa.lanes();
        let (deep, pass) = (self.passes(), DEEP / l);
        let plane = self.pixels();
        let bias = self.bias(blocks.start);
        for i in (0..deep).step_by(pass) {
            let mut step = self.step(i, (i + pass).min(deep));
            let w = &values(&self.weights)[(blocks.start * deep + i) * l * l..];
            for t in cuts(pixels.clone(), self.isa.wide(blocks.len())) {
                let at = (blocks.start * plane + t.start) * l;
                // SAFETY: the pixels of the tile are inside, and so are its blocks.
                unsafe {
                    let y = y.add(at);
                    let start = match i {
                        0 if from.is_null() => from,
                        0 => from.add(at),
                        _ => y,
                    };
                    let x = x.from(&mut step, i, l, t.start * l);
                    self.tile(t.len(), blocks.len(), &step)(&step, x, w.as_ptr(), bias, start, y);
                }
            }
        }
    }

    fn tile(&self, pixels: usize, blocks: usize, step: &Step) -> Tile {
        with!(self.isa, pick(pixels, blocks, !step.list.is_null()))
    }

    /// Rows of some blocks of outputs, which read every input.
    ///
    /// # Safety
    /// That of [`Conv::run`].
    unsafe fn general(&self, blocks: Range<usize>, rows: Range<usize>, x: Input, from: *const f32, y: *mut f32) {
        let l = self.isa.lanes();
        let g = &self.grid;
        let [kh, kw] = g.w.kernel;
        let most = self.isa.wide(blocks.len());
        let deep = self.passes();
        let plane = self.pixels();
        let lane = if self.planar { 1 } else { l };
        let bias = self.bias(blocks.start);
        let pass = if self.planar || kh * kw == 1 {
            DEEP / l
        } else {
            NARROW / l
        };
        for i in (0..deep).step_by(pass) {
            let to = (i + pass).min(deep);
            let mut step = self.step(i, to);
            // Listed inputs have their pixels one after another.
            let down = if matches!(x, Input::Listed(_)) { 1 } else { most };
            let mut run = |t: Tiled| {
                let tap = g.tiled(&t, &mut step, lane, l);
                let w = &values(&self.weights)[((blocks.start * deep + i) * kh * kw + tap.weight) * l * l..];
                let at = blocks.start * plane * l + tap.out;
                // SAFETY: the part of the kernel that is left falls on the image.
                unsafe {
                    let y = y.add(at);
                    let start = match i {
                        0 if from.is_null() => from,
                        0 => from.add(at),
                        _ => y,
                    };
                    let x = x.from(&mut step, i, l, tap.image);
                    self.tile(t.count, blocks.len(), &step)(&step, x, w.as_ptr(), bias, start, y);
                }
            };
            // The weights of a pass serve all its rows.
            for r in rows.clone() {
                if to < deep {
                    self.fetch(blocks.clone(), to..(to + pass).min(deep), r - rows.start, rows.len());
                }
                g.tiles(r, most).for_each(&mut run);
            }
            g.sides(rows.clone(), down).for_each(&mut run);
        }
    }

    /// Asks for part `i` of `parts` of the weights from inputs `of` to `blocks`, which the next pass
    /// reads: the CPU does not see it coming, because the weights of every block are apart.
    fn fetch(&self, blocks: Range<usize>, of: Range<usize>, i: usize, parts: usize) {
        let l = self.isa.lanes();
        let deep = self.passes();
        let size = self.grid.w.kernel[0] * self.grid.w.kernel[1] * l * l;
        let n = of.len() * size;
        let each = n.div_ceil(Line::VALUES).div_ceil(parts);
        for b in blocks {
            let next = &values(&self.weights)[(b * deep + of.start) * size..][..n];
            for l in next.chunks(Line::VALUES).skip(i * each).take(each) {
                vectors::fetch(l.as_ptr());
            }
        }
    }

    /// Rows of a block in which each channel, or each group of them, has its own kernel.
    ///
    /// # Safety
    /// That of [`Conv::run`].
    unsafe fn channels(&self, block: usize, rows: Range<usize>, x: *const f32, from: *const f32, y: *mut f32) {
        let l = self.isa.lanes();
        let g = &self.grid;
        let [ih, iw] = g.w.image;
        let [kh, kw] = g.w.kernel;
        let bias = self.bias(block);
        let mut step = self.step(0, 1);
        // The block of inputs that this one of outputs reads.
        let mut read = block;
        if self.reads == Reads::Group {
            let lanes = &self.lanes[block * self.deep..][..self.deep];
            step.lanes = lanes.as_ptr();
            read = self.blocks_read[block];
        }
        for r in rows {
            let (kernel, line) = &g.inside[0][r];
            step.rows = kernel.len();
            let w = (block * kh + kernel.start) * kw;
            let line = (read * ih + line) * iw;
            // At the sides these products are so few that the CPU does several pixels at a time by itself:
            // tiles downwards made images of 7x7 up to 20 % slower.
            let edges = g.edges().map(|col| col..col + 1);
            for t in cuts(g.whole[1].clone(), self.isa.wide(1)).chain(edges) {
                let (cols, left) = &g.inside[1][t.start];
                step.cols = cols.len();
                let at = (block * self.pixels() + r * g.w.out[1] + t.start) * l;
                let w = &values(&self.weights)[(w + cols.start) * step.w_col..];
                let tile = match self.reads {
                    Reads::Group => with!(self.isa, pick_groups(t.len(), g.w.stride[1])),
                    _ => with!(self.isa, pick_each(t.len(), g.w.stride[1])),
                };
                // SAFETY: the part of the kernel that is left falls on the image.
                unsafe {
                    let x = x.add((line + left) * l);
                    let start = if from.is_null() { from } else { from.add(at) };
                    tile(&step, x, w.as_ptr(), bias, start, y.add(at));
                }
            }
        }
    }
}

/// What a window of a pooling gives.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Pooled {
    /// NaN if there is one.
    Largest,
    /// Of the values on the image.
    Mean,
    /// The sum over the size of the window, with the padding.
    MeanOfAll,
}

/// Row `r` of the pooling of a plane of blocks.
///
/// # Safety
/// `x` has the plane of the input and `y` the row of the result.
pub(crate) unsafe fn pool_row(isa: Isa, g: &Windows, how: Pooled, r: usize, x: *const f32, y: *mut f32) {
    // SAFETY: as the caller promises, and the CPU has the instructions of `isa`.
    unsafe { with!(isa, pool_row(g, how, r, x, y)) }
}

/// The mean of the pixels of a plane of blocks, to `y`.
pub(crate) fn mean(isa: Isa, x: &[f32], y: &mut [f32]) {
    assert!(x.len().is_multiple_of(isa.lanes()) && y.len() == isa.lanes());
    // SAFETY: the pixels are there, and the CPU has the instructions.
    unsafe { with!(isa, mean(x.len() / isa.lanes(), x.as_ptr(), y.as_mut_ptr())) }
}

/// An operation on each value.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Each {
    /// `a` within limits.
    Limits(Limits),
    /// `a`, by this much where it is negative.
    Leaky(f32),
    /// `a + b` within limits.
    Add(Limits),
    Mul,
}

/// `y = op(a, b)` for `n` pixels. `b` is read only if the operation has two operands.
///
/// # Safety
/// The pointers have `n` pixels of a block. `y` may be `a` or `b`.
pub(crate) unsafe fn elementwise(isa: Isa, op: Each, n: usize, a: *const f32, b: *const f32, y: *mut f32) {
    // SAFETY: as the caller promises, and the CPU has the instructions of `isa`.
    unsafe { with!(isa, elementwise(op, n, a, b, y)) }
}

/// The channels that a block takes from a plane of blocks.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Taken {
    /// Those of the block that come from here, a bit each.
    pub which: u16,
    /// The channel of the plane for each of them.
    pub from: [u32; MOST],
}

/// Blocks out of the channels of several planes. The channels that nobody gives become 0.
///
/// # Safety
/// Each plane has as many values as `y`, and nobody writes them.
pub(crate) unsafe fn collect(isa: Isa, parts: &[(Taken, *const f32)], y: &mut [f32]) {
    let l = isa.lanes();
    assert!(y.len().is_multiple_of(l));
    if let &[(t, x)] = parts
        && (0..l).all(|c| t.which >> c & 1 == 0 || t.from[c] == c as u32)
    {
        // SAFETY: as the caller promises.
        return y.copy_from_slice(unsafe { std::slice::from_raw_parts(x, y.len()) });
    }
    // SAFETY: as above, and the CPU has the instructions of `isa`.
    unsafe { with!(isa, collect(parts, y.len() / l, y.as_mut_ptr())) }
}

/// The planes of an image, as many as the channels of a block or fewer, as one plane of blocks.
pub(crate) fn enter(isa: Isa, planes: &[f32], out: &mut [f32]) {
    let l = isa.lanes();
    let n = out.len() / l;
    assert!(planes.len() <= n * l && planes.len().is_multiple_of(n.max(1)));
    let count = planes.len() / n.max(1);
    for (from, part) in (0..n).step_by(l).zip(out.chunks_mut(l * l)) {
        let mut square = [[0.0; MOST]; MOST];
        let pixels = part.len() / l;
        for (c, row) in square[..count].iter_mut().enumerate() {
            row[..pixels].copy_from_slice(&planes[c * n + from..][..pixels]);
        }
        // SAFETY: the CPU has the instructions of `isa`.
        unsafe { with!(isa, transpose(&mut square)) };
        part.chunks_exact_mut(l)
            .zip(&square)
            .for_each(|(p, s)| p.copy_from_slice(&s[..l]));
    }
}

/// The opposite of [`enter`].
pub(crate) fn exit(isa: Isa, x: &[f32], planes: &mut [f32]) {
    let l = isa.lanes();
    let n = x.len() / l;
    assert!(planes.len() <= n * l && planes.len().is_multiple_of(n.max(1)));
    let count = planes.len() / n.max(1);
    for (from, part) in (0..n).step_by(l).zip(x.chunks(l * l)) {
        let mut square = [[0.0; MOST]; MOST];
        let pixels = part.len() / l;
        square
            .iter_mut()
            .zip(part.chunks_exact(l))
            .for_each(|(s, p)| s[..l].copy_from_slice(p));
        // SAFETY: the CPU has the instructions of `isa`.
        unsafe { with!(isa, transpose(&mut square)) };
        for (c, row) in square[..count].iter().enumerate() {
            planes[c * n + from..][..pixels].copy_from_slice(&row[..pixels]);
        }
    }
}
