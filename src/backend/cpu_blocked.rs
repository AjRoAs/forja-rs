//! Convolutions and pooling of images with their channels in blocks of 16, with AVX-512: the layout
//! that onnxruntime and oneDNN call NCHWc.
//!
//! An image of `c` channels is `ceil(c / 16)` planes of `h x w` pixels of 16 values, and each of
//! those is one register and one cache line. A convolution then multiplies straight from the image
//! to the result, without gathering its windows into a matrix first, and adds the bias, another
//! image and the limits of an activation while the sums are still in registers.
//!
//! The channels that fill the last block hold anything, and nothing reads them.

use std::arch::x86_64::*;
use std::ops::Range;

/// Channels of a block.
pub(crate) const LANES: usize = 16;
/// Pixels that a tile computes at once, at most, for each count of blocks of outputs: up to 24
/// registers of sums, besides the weights and the input.
const WIDE: [usize; 5] = [0, 14, 12, 8, 6];
/// Blocks of inputs of a 1x1 convolution that are added before the sums leave their registers.
const DEEP: usize = 16;
/// Pixels of a 1x1 convolution that go through all the inputs together: at most, to stay in the
/// cache, and at least, to use the weights more than once.
const CHUNK: usize = 192;
const LEAST: usize = 12;
/// Pixels of a result that are few enough for threads to share it out by fewer blocks at once. Tasks
/// of four blocks left some threads waiting: resnet18 took 11 % longer.
const SMALL: usize = 64;
/// Products that are worth a task of their own.
const TASK: usize = 1 << 17;

/// 16 values in a cache line. Registers that cross from one line to the next cost two reads.
#[derive(Clone, Copy)]
#[repr(C, align(64))]
pub(crate) struct Line(pub [f32; LANES]);

pub(crate) fn lines(count: usize) -> Vec<Line> {
    vec![Line([0.0; LANES]); count]
}

/// Whether this CPU has what the functions here need.
pub(crate) fn available() -> bool {
    is_x86_feature_detected!("avx512f")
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

    /// The outputs of a row whose windows are whole.
    fn whole(&self) -> Range<usize> {
        let (s, before) = (self.stride[1], self.before[1]);
        let reach = (self.kernel[1] - 1) * self.dilation[1] + 1;
        let from = before.div_ceil(s).min(self.out[1]);
        let to = (before + self.image[1] + s).saturating_sub(reach) / s;
        from..to.clamp(from, self.out[1])
    }

    /// A row of outputs in tiles of up to `most`. Those whose windows go over a side are on their own.
    fn tiles(&self, most: usize) -> impl Iterator<Item = Range<usize>> {
        let whole = self.whole();
        let sides = (0..whole.start).chain(whole.end..self.out[1]);
        cuts(whole, most).chain(sides.map(|p| p..p + 1))
    }

    /// The columns of the kernel that a tile reads, and the first of the image.
    fn columns(&self, tile: &Range<usize>) -> (Range<usize>, usize) {
        let (cols, left) = self.inside(1, tile.start);
        debug_assert!(tile.len() == 1 || cols == (0..self.kernel[1]));
        (cols, left)
    }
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
    if threads == 1 { 1 } else { (4 * threads).min(work / TASK).max(1) }
}

impl Deal {
    /// About `want` tasks: that many or more if `fine`, and otherwise that many or fewer.
    fn new(units: usize, rows: usize, want: usize, fine: bool) -> Deal {
        let each = units.div_ceil(want);
        let across = units.div_ceil(each);
        let down = want.div_ceil(across);
        let rows_each = if fine { (rows / down).max(1) } else { rows.div_ceil(down) };
        Deal { units: each, rows: rows_each, across, down: rows.div_ceil(rows_each) }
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

/// A convolution with its weights ready.
pub(crate) struct Conv {
    w: Windows,
    inputs: usize,
    /// One kernel per channel. Otherwise every output reads every input.
    each: bool,
    /// The input is `[channels, h, w]`, without blocks.
    planar: bool,
    /// 1x1 without stride or padding: the rows are nothing to it.
    flat: bool,
    weights: Vec<Line>,
    bias: Vec<Line>,
    /// Blocks of outputs.
    blocks: usize,
    limits: Limits,
}

/// What the tiles of a pass share. Distances count values.
#[derive(Clone, Copy)]
struct Step {
    /// The part of the kernel to go through.
    rows: usize,
    cols: usize,
    /// Blocks of inputs, and channels of the last one.
    blocks: usize,
    last: usize,
    x_channel: usize,
    x_pixel: usize,
    x_col: usize,
    x_row: usize,
    x_block: usize,
    w_row: usize,
    w_block: usize,
    w_out: usize,
    y_out: usize,
    /// These are the last products of the sums.
    finish: bool,
    limits: Limits,
    /// Where the first pixel of each input is, from the first of the pass on, if they are not together,
    /// and how far from it the tile starts.
    list: *const *const f32,
    ahead: usize,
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
    /// The input from value `at` of channel `first` on, for a step that starts with that channel.
    ///
    /// # Safety
    /// The input reaches that far.
    unsafe fn from(self, step: Step, first: usize, block: usize, at: usize) -> (Step, *const f32) {
        match self {
            // SAFETY: as the caller promises.
            Input::Whole(x) => (step, unsafe { x.add(first / LANES * block + at) }),
            Input::Listed(all) => {
                let list = all[first..].as_ptr();
                (Step { list, ahead: at, ..step }, std::ptr::null())
            }
        }
    }
}

impl Conv {
    /// `weights` are `[outputs, inputs, h, w]`, or `[channels, 1, h, w]` with a kernel for `each`
    /// channel. `limits` go last.
    pub fn new(
        w: Windows,
        [inputs, outputs]: [usize; 2],
        each: bool,
        planar: bool,
        weights: &[f32],
        bias: Option<&[f32]>,
        limits: Limits,
    ) -> Conv {
        let taps = w.kernel[0] * w.kernel[1];
        let read = if each { 1 } else { inputs };
        assert!(weights.len() == outputs * read * taps && (!each || (inputs == outputs && !planar)));
        assert!(bias.is_none_or(|b| b.len() == outputs));
        let blocks = outputs.div_ceil(LANES);
        let deep = read.div_ceil(LANES);
        let mut packed = lines(blocks * deep * taps * if each { 1 } else { LANES });
        for (o, kernels) in weights.chunks_exact(read * taps).enumerate() {
            for (c, kernel) in kernels.chunks_exact(taps).enumerate() {
                for (i, &v) in kernel.iter().enumerate() {
                    let at = (o / LANES * deep + c / LANES) * taps + i;
                    let at = if each { at } else { at * LANES + c % LANES };
                    packed[at].0[o % LANES] = v;
                }
            }
        }
        let mut shift = lines(blocks);
        for (o, &b) in bias.into_iter().flatten().enumerate() {
            shift[o / LANES].0[o % LANES] = b;
        }
        let flat = taps == 1 && w.stride == [1, 1] && w.before == [0, 0] && w.out == w.image && !planar && !each;
        Conv { w, inputs, each, planar, flat, weights: packed, bias: shift, blocks, limits }
    }

    fn pixels(&self) -> usize {
        self.w.out[0] * self.w.out[1]
    }

    /// Lines of the result for one image.
    pub fn len(&self) -> usize {
        self.blocks * self.pixels()
    }

    /// Whether the input may be [`Input::Listed`].
    pub fn reads_lists(&self) -> bool {
        !self.planar && !self.each && self.w.stride[1] == 1
    }

    /// Channels of the input.
    pub fn inputs(&self) -> usize {
        self.inputs
    }

    /// Values of the input for one image.
    pub fn read(&self) -> usize {
        let plane = self.w.image[0] * self.w.image[1];
        plane * if self.planar { self.inputs } else { self.inputs.next_multiple_of(LANES) }
    }

    /// Products for one image.
    pub fn work(&self) -> usize {
        self.pixels() * self.weights.len() * LANES
    }

    /// Output blocks that a tile computes at once.
    fn unit(&self, threads: usize) -> usize {
        match () {
            _ if self.each => 1,
            _ if threads > 1 && !self.flat && self.pixels() <= SMALL => 2,
            _ => 4,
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
        pixels.div_ceil(parts).next_multiple_of(WIDE[self.unit(threads)])
    }

    fn rows(&self, threads: usize) -> usize {
        if self.flat { self.pixels().div_ceil(self.chunk(threads)) } else { self.w.out[0] }
    }

    fn deal(&self, threads: usize) -> Deal {
        let want = tasks(self.work(), threads);
        Deal::new(self.units(threads), self.rows(threads), want, !self.each && !self.flat)
    }

    /// Tasks that [`Conv::run`] is cut into for `threads` threads and one image.
    pub fn tasks(&self, threads: usize) -> usize {
        self.deal(threads).len()
    }

    /// Task `i` of those for `threads`. The sums start from `from`, unless it is null.
    ///
    /// # Safety
    /// AVX-512 is [`available`]. `x` has [`Conv::read`] values, or the plane of each input, and `y`, and `from` if it is not
    /// null, [`Conv::len`] lines. Nobody else uses `y`; `from` may be `y` itself.
    pub unsafe fn run(&self, i: usize, threads: usize, x: Input, from: *const Line, y: *mut Line) {
        if let Input::Listed(all) = x {
            assert!(all.len() == self.inputs && self.reads_lists());
        }
        let (units, rows) = self.deal(threads).task(i, self.units(threads), self.rows(threads));
        let unit = self.unit(threads);
        let (from, y) = (from.cast::<f32>(), y.cast::<f32>());
        for u in units {
            let blocks = u * unit..((u + 1) * unit).min(self.blocks);
            // SAFETY: as the caller promises.
            unsafe {
                if let (true, Input::Whole(x)) = (self.each, x) {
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

    /// The step of a pass over blocks of inputs `from..to`.
    fn step(&self, from: usize, to: usize) -> Step {
        let [ih, iw] = self.w.image;
        let lane = if self.planar { 1 } else { LANES };
        let taps = self.w.kernel[0] * self.w.kernel[1];
        let deep = self.inputs.div_ceil(LANES);
        Step {
            rows: self.w.kernel[0],
            cols: self.w.kernel[1],
            blocks: to - from,
            last: if to == deep { self.inputs - (deep - 1) * LANES } else { LANES },
            x_channel: if self.planar { ih * iw } else { 1 },
            x_pixel: self.w.stride[1] * lane,
            x_col: self.w.dilation[1] * lane,
            x_row: self.w.dilation[0] * iw * lane,
            x_block: ih * iw * LANES,
            w_row: self.w.kernel[1] * LANES * if self.each { 1 } else { LANES },
            w_block: taps * LANES * LANES,
            w_out: deep * taps * LANES * LANES,
            y_out: self.pixels() * LANES,
            finish: to == deep,
            limits: self.limits,
            list: std::ptr::null(),
            ahead: 0,
        }
    }

    /// Some pixels of a 1x1 convolution.
    ///
    /// # Safety
    /// That of [`Conv::run`].
    unsafe fn points(&self, blocks: Range<usize>, pixels: Range<usize>, x: Input, from: *const f32, y: *mut f32) {
        let deep = self.inputs.div_ceil(LANES);
        let plane = self.pixels();
        let bias = self.bias[blocks.start].0.as_ptr();
        for i in (0..deep).step_by(DEEP) {
            let step = self.step(i, (i + DEEP).min(deep));
            let w = &self.weights[(blocks.start * deep + i) * LANES..];
            for t in cuts(pixels.clone(), WIDE[blocks.len()]) {
                let at = (blocks.start * plane + t.start) * LANES;
                // SAFETY: the pixels of the tile are inside, and so are its blocks.
                unsafe {
                    let y = y.add(at);
                    let start = match i {
                        0 if from.is_null() => from,
                        0 => from.add(at),
                        _ => y,
                    };
                    let (step, x) = x.from(step, i * LANES, plane * LANES, t.start * LANES);
                    pick(t.len(), blocks.len(), &step)(&step, x, w.as_ptr().cast(), bias, start, y);
                }
            }
        }
    }

    /// Rows of some blocks of outputs, which read every input.
    ///
    /// # Safety
    /// That of [`Conv::run`].
    unsafe fn general(&self, blocks: Range<usize>, rows: Range<usize>, x: Input, from: *const f32, y: *mut f32) {
        let g = &self.w;
        let [ih, iw] = g.image;
        let [kh, kw] = g.kernel;
        let deep = self.inputs.div_ceil(LANES);
        let plane = self.pixels();
        let lane = if self.planar { 1 } else { LANES };
        let bias = self.bias[blocks.start].0.as_ptr();
        let pass = if self.planar || kh * kw == 1 { DEEP } else { 1 };
        for i in (0..deep).step_by(pass) {
            let to = (i + pass).min(deep);
            let step = self.step(i, to);
            // The weights of a pass serve all its rows.
            for r in rows.clone() {
                if to < deep {
                    self.fetch(blocks.clone(), to..(to + pass).min(deep), r - rows.start, rows.len());
                }
                let (kernel, line) = g.inside(0, r);
                let w = (blocks.start * deep + i) * kh * kw + kernel.start * kw;
                for t in g.tiles(WIDE[blocks.len()]) {
                    let (cols, left) = g.columns(&t);
                    let step = Step { rows: kernel.len(), cols: cols.len(), ..step };
                    let w = &self.weights[(w + cols.start) * LANES..];
                    let at = (blocks.start * plane + r * g.out[1] + t.start) * LANES;
                    // SAFETY: the part of the kernel that is left falls on the image.
                    unsafe {
                        let y = y.add(at);
                        let start = match i {
                            0 if from.is_null() => from,
                            0 => from.add(at),
                            _ => y,
                        };
                        let (step, x) = x.from(step, i * LANES, ih * iw * LANES, (line * iw + left) * lane);
                        pick(t.len(), blocks.len(), &step)(&step, x, w.as_ptr().cast(), bias, start, y);
                    }
                }
            }
        }
    }

    /// Asks for part `i` of `parts` of the weights from inputs `of` to `blocks`, which the next pass
    /// reads: the CPU does not see it coming, because the weights of every block are apart.
    fn fetch(&self, blocks: Range<usize>, of: Range<usize>, i: usize, parts: usize) {
        let deep = self.inputs.div_ceil(LANES);
        let size = self.w.kernel[0] * self.w.kernel[1] * LANES;
        let (n, each) = (of.len() * size, (of.len() * size).div_ceil(parts));
        for b in blocks {
            let next = &self.weights[(b * deep + of.start) * size..][..n];
            for l in next.iter().skip(i * each).take(each) {
                // SAFETY: AVX-512 comes with this instruction, which only touches the caches.
                unsafe { _mm_prefetch::<_MM_HINT_T1>(l.0.as_ptr().cast()) }
            }
        }
    }

    /// Rows of a block in which each channel has its own kernel.
    ///
    /// # Safety
    /// That of [`Conv::run`].
    unsafe fn channels(&self, block: usize, rows: Range<usize>, x: *const f32, from: *const f32, y: *mut f32) {
        let g = &self.w;
        let [ih, iw] = g.image;
        let [kh, kw] = g.kernel;
        let bias = self.bias[block].0.as_ptr();
        let step = self.step(0, self.blocks);
        for r in rows {
            let (kernel, line) = g.inside(0, r);
            let step = Step { rows: kernel.len(), ..step };
            let w = (block * kh + kernel.start) * kw;
            for t in g.tiles(WIDE[1]) {
                let (cols, left) = g.columns(&t);
                let step = Step { cols: cols.len(), ..step };
                let at = (block * self.pixels() + r * g.out[1] + t.start) * LANES;
                let w = &self.weights[w + cols.start..];
                // SAFETY: the part of the kernel that is left falls on the image.
                unsafe {
                    let x = x.add(((block * ih + line) * iw + left) * LANES);
                    let start = if from.is_null() { from } else { from.add(at) };
                    pick_each(t.len(), g.stride[1])(&step, x, w.as_ptr().cast(), bias, start, y.add(at));
                }
            }
        }
    }
}

// The tiles index their sums. With iterators over the arrays the compiler passed every register
// through the stack, which made mobilenetv2 9 % slower. `objdump` has to show no `zmm` on the stack.

/// `(step, x, weights, bias, sums to start from or null, y)`.
type Tile = unsafe fn(&Step, *const f32, *const f32, *const f32, *const f32, *mut f32);

/// The sums of `P` pixels of `B` blocks.
#[target_feature(enable = "avx512f")]
#[allow(clippy::needless_range_loop)]
#[inline]
unsafe fn start<const P: usize, const B: usize>(s: &Step, from: *const f32) -> [[__m512; P]; B] {
    let mut sum = [[_mm512_setzero_ps(); P]; B];
    if !from.is_null() {
        for b in 0..B {
            for p in 0..P {
                // SAFETY: the caller's pointer has these pixels.
                sum[b][p] = unsafe { _mm512_loadu_ps(from.add(b * s.y_out + p * LANES)) };
            }
        }
    }
    sum
}

#[target_feature(enable = "avx512f")]
#[allow(clippy::needless_range_loop)]
#[inline]
unsafe fn leave<const P: usize, const B: usize>(s: &Step, mut sum: [[__m512; P]; B], bias: *const f32, y: *mut f32) {
    // SAFETY: the caller's pointers have these pixels and blocks.
    unsafe {
        if s.finish {
            for b in 0..B {
                let bias = _mm512_loadu_ps(bias.add(b * LANES));
                for p in 0..P {
                    sum[b][p] = _mm512_add_ps(sum[b][p], bias);
                }
            }
            match s.limits {
                Limits::None => {}
                Limits::Relu => {
                    for b in 0..B {
                        for p in 0..P {
                            sum[b][p] = relu(sum[b][p]);
                        }
                    }
                }
                Limits::Between(low, high) => {
                    let (low, high) = (_mm512_set1_ps(low), _mm512_set1_ps(high));
                    for b in 0..B {
                        for p in 0..P {
                            sum[b][p] = within(sum[b][p], low, high);
                        }
                    }
                }
            }
        }
        for b in 0..B {
            for p in 0..P {
                _mm512_storeu_ps(y.add(b * s.y_out + p * LANES), sum[b][p]);
            }
        }
    }
}

/// This instruction gives its second operand if either is NaN.
#[target_feature(enable = "avx512f")]
#[inline]
fn relu(v: __m512) -> __m512 {
    _mm512_max_ps(v, _mm512_setzero_ps())
}

/// NaN stays, because it is the second operand.
#[target_feature(enable = "avx512f")]
#[inline]
fn within(v: __m512, low: __m512, high: __m512) -> __m512 {
    _mm512_min_ps(high, _mm512_max_ps(low, v))
}

/// `P` pixels of `B` blocks of outputs. The inputs are listed with `L`, and then the stride is 1: with one
/// known only when running, the addresses took so many registers that the sums went to the stack.
#[target_feature(enable = "avx512f")]
#[allow(clippy::needless_range_loop)]
unsafe fn tile<const P: usize, const B: usize, const L: bool>(
    s: &Step,
    x: *const f32,
    w: *const f32,
    bias: *const f32,
    from: *const f32,
    y: *mut f32,
) {
    // SAFETY: the caller's pointers reach as far as `s` says.
    unsafe {
        let pixel = if L { LANES } else { s.x_pixel };
        let mut sum = start::<P, B>(s, from);
        for k in 0..s.blocks {
            let inputs = if k + 1 == s.blocks { s.last } else { LANES };
            let (x, w) = (x.wrapping_add(k * s.x_block), w.add(k * s.w_block));
            for r in 0..s.rows {
                for c in 0..s.cols {
                    let tap = r * s.x_row + c * s.x_col;
                    let mut near = x.wrapping_add(tap);
                    let mut w = w.add(r * s.w_row + c * LANES * LANES);
                    for i in 0..inputs {
                        let x = if L { (*s.list.add(k * LANES + i)).add(s.ahead + tap) } else { near };
                        let mut ws = [_mm512_setzero_ps(); B];
                        for b in 0..B {
                            ws[b] = _mm512_loadu_ps(w.add(b * s.w_out));
                        }
                        for p in 0..P {
                            let v = _mm512_set1_ps(*x.add(p * pixel));
                            for b in 0..B {
                                sum[b][p] = _mm512_fmadd_ps(v, ws[b], sum[b][p]);
                            }
                        }
                        near = near.wrapping_add(s.x_channel);
                        w = w.add(LANES);
                    }
                }
            }
        }
        leave(s, sum, bias, y);
    }
}

/// `P` pixels of a block, each channel by its own kernel. `S` is the stride, if it is 1 or 2.
#[target_feature(enable = "avx512f")]
#[allow(clippy::needless_range_loop)]
unsafe fn tile_each<const P: usize, const S: usize>(
    s: &Step,
    x: *const f32,
    w: *const f32,
    bias: *const f32,
    from: *const f32,
    y: *mut f32,
) {
    let pixel = if S == 0 { s.x_pixel } else { S * LANES };
    // SAFETY: the caller's pointers reach as far as `s` says.
    unsafe {
        let mut sum = start::<P, 1>(s, from);
        for r in 0..s.rows {
            let (mut x, mut w) = (x.wrapping_add(r * s.x_row), w.wrapping_add(r * s.w_row));
            for _ in 0..s.cols {
                let v = _mm512_loadu_ps(w);
                for p in 0..P {
                    sum[0][p] = _mm512_fmadd_ps(v, _mm512_loadu_ps(x.add(p * pixel)), sum[0][p]);
                }
                x = x.wrapping_add(s.x_col);
                w = w.wrapping_add(LANES);
            }
        }
        leave(s, sum, bias, y);
    }
}

/// `$f::<P, $rest>` for a `P` known when running, up to 14.
macro_rules! widths {
    ($p:expr, $f:ident, $rest:tt, [$($n:tt)*]) => {
        match $p {
            $($n => $f::<$n, $rest>,)*
            _ => unreachable!("a tile of {} pixels", $p),
        }
    };
    ($p:expr, $f:ident, $rest:tt, $listed:expr, [$($n:tt)*]) => {
        match ($p, $listed) {
            $(($n, false) => $f::<$n, $rest, false>, ($n, true) => $f::<$n, $rest, true>,)*
            _ => unreachable!("a tile of {} pixels", $p),
        }
    };
}

fn pick(p: usize, b: usize, s: &Step) -> Tile {
    let listed = !s.list.is_null();
    match b {
        1 => widths!(p, tile, 1, listed, [1 2 3 4 5 6 7 8 9 10 11 12 13 14]),
        2 => widths!(p, tile, 2, listed, [1 2 3 4 5 6 7 8 9 10 11 12]),
        3 => widths!(p, tile, 3, listed, [1 2 3 4 5 6 7 8]),
        _ => widths!(p, tile, 4, listed, [1 2 3 4 5 6]),
    }
}

fn pick_each(p: usize, stride: usize) -> Tile {
    match stride {
        1 => widths!(p, tile_each, 1, [1 2 3 4 5 6 7 8 9 10 11 12 13 14]),
        2 => widths!(p, tile_each, 2, [1 2 3 4 5 6 7 8 9 10 11 12 13 14]),
        _ => widths!(p, tile_each, 0, [1 2 3 4 5 6 7 8 9 10 11 12 13 14]),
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
/// AVX-512 is [`available`], `x` has the plane of the input and `y` the row of the result.
#[target_feature(enable = "avx512f")]
pub(crate) unsafe fn pool_row(g: &Windows, how: Pooled, r: usize, x: *const Line, y: *mut Line) {
    let (rows, line) = g.inside(0, r);
    for o in 0..g.out[1] {
        let (cols, left) = g.inside(1, o);
        let count = rows.len() * cols.len();
        // SAFETY: `inside` gives positions on the image.
        unsafe {
            let at = |i: usize, j: usize| {
                let p = (line + i * g.dilation[0]) * g.image[1] + left + j * g.dilation[1];
                _mm512_loadu_ps(x.add(p).cast())
            };
            let v = if how == Pooled::Largest {
                let (mut most, mut nan) = (_mm512_set1_ps(f32::NEG_INFINITY), 0);
                for i in 0..rows.len() {
                    for j in 0..cols.len() {
                        let v = at(i, j);
                        most = _mm512_max_ps(most, v);
                        nan |= _mm512_cmp_ps_mask::<_CMP_UNORD_Q>(v, v);
                    }
                }
                _mm512_mask_mov_ps(most, nan, _mm512_set1_ps(f32::NAN))
            } else {
                let mut sum = _mm512_setzero_ps();
                for i in 0..rows.len() {
                    for j in 0..cols.len() {
                        sum = _mm512_add_ps(sum, at(i, j));
                    }
                }
                let all = g.kernel[0] * g.kernel[1];
                let by = if how == Pooled::Mean { count } else { all };
                _mm512_div_ps(sum, _mm512_set1_ps(by as f32))
            };
            _mm512_storeu_ps(y.add(o).cast(), v);
        }
    }
}

/// The mean of the pixels of a plane of blocks.
pub(crate) fn mean(x: &[Line]) -> Line {
    #[target_feature(enable = "avx512f")]
    fn sums(x: &[Line]) -> Line {
        // Eight sums, to wait less for each other and round less.
        let mut sum = [_mm512_setzero_ps(); 8];
        for part in x.chunks(8) {
            for (s, v) in sum.iter_mut().zip(part) {
                // SAFETY: a line has 16 values.
                *s = _mm512_add_ps(*s, unsafe { _mm512_loadu_ps(v.0.as_ptr()) });
            }
        }
        let mut all = _mm512_setzero_ps();
        for s in sum {
            all = _mm512_add_ps(all, s);
        }
        let mut y = Line([0.0; LANES]);
        // SAFETY: as above.
        unsafe { _mm512_storeu_ps(y.0.as_mut_ptr(), _mm512_div_ps(all, _mm512_set1_ps(x.len() as f32))) };
        y
    }
    assert!(available());
    // SAFETY: the CPU has the instruction set.
    unsafe { sums(x) }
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

/// `y = op(a, b)` for `n` lines. `b` is read only if the operation has two operands.
///
/// # Safety
/// AVX-512 is [`available`] and the pointers have `n` lines. `y` may be `a` or `b`.
#[target_feature(enable = "avx512f")]
pub(crate) unsafe fn elementwise(op: Each, n: usize, a: *const Line, b: *const Line, y: *mut Line) {
    let get = |p: *const Line, i: usize| {
        // SAFETY: the caller gives `n` lines.
        unsafe { _mm512_load_ps(p.add(i).cast()) }
    };
    // SAFETY: as above.
    let put = |i: usize, v: __m512| unsafe { _mm512_store_ps(y.add(i).cast(), v) };
    match op {
        Each::Limits(Limits::None) => (0..n).for_each(|i| put(i, get(a, i))),
        Each::Limits(Limits::Relu) => (0..n).for_each(|i| put(i, relu(get(a, i)))),
        Each::Limits(Limits::Between(low, high)) => {
            let (low, high) = (_mm512_set1_ps(low), _mm512_set1_ps(high));
            for i in 0..n {
                put(i, within(get(a, i), low, high));
            }
        }
        Each::Leaky(by) => {
            let (by, zero) = (_mm512_set1_ps(by), _mm512_setzero_ps());
            for i in 0..n {
                let v = get(a, i);
                put(i, _mm512_mask_mul_ps(v, _mm512_cmp_ps_mask::<_CMP_LT_OQ>(v, zero), v, by));
            }
        }
        Each::Add(Limits::None) => (0..n).for_each(|i| put(i, _mm512_add_ps(get(a, i), get(b, i)))),
        Each::Add(Limits::Relu) => (0..n).for_each(|i| put(i, relu(_mm512_add_ps(get(a, i), get(b, i))))),
        Each::Add(Limits::Between(low, high)) => {
            let (low, high) = (_mm512_set1_ps(low), _mm512_set1_ps(high));
            for i in 0..n {
                put(i, within(_mm512_add_ps(get(a, i), get(b, i)), low, high));
            }
        }
        Each::Mul => {
            for i in 0..n {
                put(i, _mm512_mul_ps(get(a, i), get(b, i)));
            }
        }
    }
}

/// The channels that a block takes from a plane of blocks.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Taken {
    /// Those of the block that come from here, a bit each.
    pub which: u16,
    /// The channel of the plane for each of them.
    pub from: [u32; LANES],
}

/// Blocks out of the channels of several planes. The channels that nobody gives become 0.
///
/// # Safety
/// AVX-512 is [`available`]. Each plane has as many lines as `y`, and nobody writes them.
pub(crate) unsafe fn collect(parts: &[(Taken, *const Line)], y: &mut [Line]) {
    /// `N` planes at once, over what is there already if `MORE`.
    #[target_feature(enable = "avx512f")]
    unsafe fn some<const N: usize, const MORE: bool>(parts: &[(Taken, *const Line)], y: &mut [Line]) {
        // SAFETY: an index has 16 values, and the planes are as long as `y`.
        unsafe {
            let index: [__m512i; N] = std::array::from_fn(|k| _mm512_loadu_si512(parts[k].0.from.as_ptr().cast()));
            let which: [u16; N] = std::array::from_fn(|k| parts[k].0.which);
            let x: [*const Line; N] = std::array::from_fn(|k| parts[k].1);
            for (p, y) in y.iter_mut().enumerate() {
                let mut v = if MORE { _mm512_load_ps(y.0.as_ptr()) } else { _mm512_setzero_ps() };
                for k in 0..N {
                    v = _mm512_mask_permutexvar_ps(v, which[k], index[k], _mm512_load_ps(x[k].add(p).cast()));
                }
                _mm512_store_ps(y.0.as_mut_ptr(), v);
            }
        }
    }
    if let &[(t, x)] = parts
        && (0..LANES).all(|c| t.which >> c & 1 == 0 || t.from[c] == c as u32)
    {
        // SAFETY: as the caller promises.
        return y.copy_from_slice(unsafe { std::slice::from_raw_parts(x, y.len()) });
    }
    for (i, parts) in parts.chunks(4).enumerate() {
        // SAFETY: as the caller promises.
        unsafe {
            match (parts.len(), i > 0) {
                (1, false) => some::<1, false>(parts, y),
                (2, false) => some::<2, false>(parts, y),
                (3, false) => some::<3, false>(parts, y),
                (_, false) => some::<4, false>(parts, y),
                (1, true) => some::<1, true>(parts, y),
                (2, true) => some::<2, true>(parts, y),
                (3, true) => some::<3, true>(parts, y),
                (_, true) => some::<4, true>(parts, y),
            }
        }
    }
}

/// Up to 16 planes of an image as one plane of blocks.
pub(crate) fn enter(planes: &[f32], out: &mut [Line]) {
    let n = out.len();
    assert!(planes.len() <= n * LANES && planes.len().is_multiple_of(n.max(1)));
    let count = planes.len() / n.max(1);
    for (from, part) in (0..n).step_by(LANES).zip(out.chunks_mut(LANES)) {
        let mut square = [[0.0; LANES]; LANES];
        for (c, row) in square[..count].iter_mut().enumerate() {
            row[..part.len()].copy_from_slice(&planes[c * n + from..][..part.len()]);
        }
        let square = transposed(square);
        part.iter_mut().zip(square).for_each(|(p, s)| p.0 = s);
    }
}

/// The opposite of [`enter`].
pub(crate) fn exit(x: &[Line], planes: &mut [f32]) {
    let n = x.len();
    assert!(planes.len() <= n * LANES && planes.len().is_multiple_of(n.max(1)));
    let count = planes.len() / n.max(1);
    for (from, part) in (0..n).step_by(LANES).zip(x.chunks(LANES)) {
        let mut square = [[0.0; LANES]; LANES];
        square.iter_mut().zip(part).for_each(|(s, p)| *s = p.0);
        let square = transposed(square);
        for (c, row) in square[..count].iter().enumerate() {
            planes[c * n + from..][..part.len()].copy_from_slice(&row[..part.len()]);
        }
    }
}

fn transposed(x: [[f32; LANES]; LANES]) -> [[f32; LANES]; LANES] {
    #[target_feature(enable = "avx512f")]
    fn wide(x: [[f32; LANES]; LANES]) -> [[f32; LANES]; LANES] {
        // Each round interleaves rows that are 8 apart; four of them turn rows into columns.
        // SAFETY: a row has 16 values.
        let mut r = x.map(|r| unsafe { _mm512_loadu_ps(r.as_ptr()) });
        let low = _mm512_setr_epi32(0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23);
        let high = _mm512_setr_epi32(8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31);
        for _ in 0..4 {
            let mut next = r;
            for i in 0..LANES / 2 {
                next[2 * i] = _mm512_permutex2var_ps(r[i], low, r[i + 8]);
                next[2 * i + 1] = _mm512_permutex2var_ps(r[i], high, r[i + 8]);
            }
            r = next;
        }
        let mut y = [[0.0; LANES]; LANES];
        // SAFETY: as above.
        y.iter_mut().zip(r).for_each(|(y, r)| unsafe { _mm512_storeu_ps(y.as_mut_ptr(), r) });
        y
    }
    assert!(available());
    // SAFETY: the CPU has the instruction set.
    unsafe { wide(x) }
}
