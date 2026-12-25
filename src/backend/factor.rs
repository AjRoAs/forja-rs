//! Cholesky and LU of one large matrix, in the memory of the GPU from beginning to end.
//!
//! Cholesky is one launch ([`cholesky`]). Each group makes a tile of 64 x 64 and waits for the tiles
//! that it needs, as cuSOLVER's groups do. No API promises that a group goes on while others wait, so
//! the wait has an end: then the diagonal is left with zeros and the host does the work.
//!
//! LU has a pivot to find in every column, over all the rows left, and that is for a single group.
//! The matrix goes by blocks of [`BLOCK`] columns, and each block is:
//!
//! 1. Panels of 16 columns or fewer ([`panel`]), whose rows are in the registers of one group. Rows
//!    do not move: `origin` says which ones are pivots already. After each panel, [`others`] brings
//!    the other columns of the block up to date in many groups.
//! 2. The inverses of both triangles of the block, and which rows have to move ([`inverses`]).
//! 3. Those moves in all columns, and the rows of `u` to the right ([`rows`]).
//! 4. The products for the columns of the next block ([`product`]). Those of the columns after it
//!    run next to the panels of that block, which leave the rest of the GPU idle.
//!
//! Right sides are more columns of the same matrix, so only the way back is left at the end: by blocks
//! as well, or in one launch if they are few ([`back`]).
//!
//! QR has a sum over all the rows in every column ([`reflect`]), and what is left of a block of
//! reflectors is `1 - v t v^T`: [`gather`] makes `v^T [v a]` by stretches of rows, [`triangle`] turns
//! `v^T v` into `t`, [`weigh`] (or [`weigh_two`]) adds the stretches and multiplies them by it, and [`subtract`] does the
//! rest. `q` is made at the end, from the last block to the first.
//!
//! The kernels are written once, in C with a few macros, and [`Source::wgsl`] turns them into WGSL.

use std::fmt::Write;

pub const BLOCK: usize = 64;
/// Bytes of memory that a group shares in the largest kernel.
#[cfg(feature = "gpu")]
pub const MEMORY: u32 = 34 << 10;
/// The most rows that a Cholesky takes, with a group for each tile.
pub const MOST_TILED: usize = 300 * BLOCK;
/// The most rows of a panel.
pub const MOST_ROWS: usize = 8192;
/// Values of a panel that the registers of a group hold.
const PANEL: usize = 2048 * 16;
const AXES: [&str; 4] = ["x", "y", "z", "w"];

/// What the right sides of an LU are.
#[derive(Clone, Copy, PartialEq)]
pub enum Right {
    None,
    Columns(usize),
    /// The identity, for an inverse. Its rows are not moved, so the columns of the result are those
    /// of the inverse in the order of the pivots.
    Identity,
}

/// A kernel, its parameters and how many groups run it.
pub struct Step {
    pub kernel: Kernel,
    pub params: Vec<usize>,
    pub groups: usize,
}

/// The products that run next to a panel: with how many blocks, and the blocks of 4 x 4 values of an
/// item along each side.
#[derive(Clone, Copy)]
pub struct Tile {
    blocks: usize,
    side: usize,
}

#[derive(Clone, Copy)]
pub enum Kernel {
    Cholesky,
    /// Rows for each item, columns, items of a group, and the products next to it.
    Panel(usize, usize, usize, Tile),
    /// Columns of the panel.
    Others(usize),
    Inverses,
    Rows,
    /// Blocks that multiply.
    Product(usize),
    /// The same with tiles of 128 x 128, for areas that have many of them.
    Large(usize),
    Back,
    /// As `Panel`, for a QR.
    Reflect(usize, usize, usize),
    /// For one block of reflectors, or for two.
    Gather(usize),
    /// The same for a panel, of 16 reflectors at most.
    GatherFew,
    /// The weights for a panel of so many.
    Solve(usize),
    Triangle,
    Join,
    Weigh,
    /// For two blocks, and whether it is for `q`.
    WeighTwo(bool),
    Subtract,
}

impl Kernel {
    pub fn name(self) -> String {
        match self {
            Kernel::Cholesky => "factor_cholesky".into(),
            Kernel::Panel(rows, width, _, Tile { blocks, side }) => {
                format!("factor_panel_{rows}_{width}_{blocks}_{side}")
            }
            Kernel::Others(width) => format!("factor_others_{width}"),
            Kernel::Inverses => "factor_inverses".into(),
            Kernel::Rows => "factor_rows".into(),
            Kernel::Product(blocks) => format!("factor_product_{blocks}"),
            Kernel::Large(blocks) => format!("factor_large_{blocks}"),
            Kernel::Back => "factor_back".into(),
            Kernel::Reflect(rows, width, _) => format!("factor_reflect_{rows}_{width}"),
            Kernel::Gather(blocks) => format!("factor_gather_{blocks}"),
            Kernel::Join => "factor_join".into(),
            Kernel::GatherFew => "factor_gather_few".into(),
            Kernel::Solve(width) => format!("factor_solve_{width}"),
            Kernel::WeighTwo(back) => format!("factor_weigh_two_{}", back as usize),
            Kernel::Triangle => "factor_triangle".into(),
            Kernel::Weigh => "factor_weigh".into(),
            Kernel::Subtract => "factor_subtract".into(),
        }
    }
    /// `teams`: whether the language has subgroups.
    pub fn source(self, teams: bool) -> Source {
        match self {
            Kernel::Cholesky => cholesky(),
            Kernel::Panel(per_item, width, items, tile) => {
                panel(per_item, width, items, tile, teams)
            }
            Kernel::Others(width) => others(width),
            Kernel::Inverses => inverses(),
            Kernel::Rows => rows(),
            Kernel::Product(blocks) => product(blocks),
            Kernel::Large(blocks) => large(blocks),
            Kernel::Back => back(),
            Kernel::Reflect(per_item, width, items) => reflect(per_item, width, items),
            Kernel::Gather(blocks) => gather(blocks),
            Kernel::Join => join(),
            Kernel::GatherFew => gather_few(),
            Kernel::Solve(width) => solve(width),
            Kernel::WeighTwo(back) => weigh_two(back),
            Kernel::Triangle => triangle(),
            Kernel::Weigh => weigh(),
            Kernel::Subtract => subtract(),
        }
    }
}

/// The only step of a Cholesky of order `n`.
pub fn tiled(n: usize) -> Step {
    let tiles = n.div_ceil(BLOCK);
    Step {
        kernel: Kernel::Cholesky,
        params: vec![n, tiles],
        groups: tiles * (tiles + 1) / 2,
    }
}

/// Words for the inverses of the diagonal tiles in a Cholesky, and for its state, which begins as
/// zeros.
pub fn tiled_room(n: usize) -> [usize; 2] {
    let tiles = n.div_ceil(BLOCK);
    [tiles * BLOCK * BLOCK, 2 + tiles * tiles]
}

/// Words for the inverses of the blocks, for `origin` and for `chosen` in an LU. After the pivots
/// come the moves of each block, where to and from where, and the state of [`back`].
pub fn room(n: usize) -> [usize; 3] {
    let blocks = n.div_ceil(BLOCK);
    let chosen = n + 2 * blocks * BLOCK + 2 + blocks;
    [2 * blocks * BLOCK * BLOCK, n, chosen]
}

/// What the first pivot is if the groups of [`back`] gave up.
pub const GAVE_UP: u32 = u32::MAX;

/// Where the right sides begin: after the last block.
pub fn right_at(n: usize) -> usize {
    n.next_multiple_of(BLOCK)
}

/// The columns of a row in memory for an LU.
pub fn row_length(n: usize, right: Right) -> usize {
    match right {
        Right::None => n.next_multiple_of(4),
        // Whole lines of the cache: 5 % less for a system of 4096, and 7 % more for one of 2048.
        Right::Columns(cols) => {
            (right_at(n) + cols).next_multiple_of(if n > LU_BY_TWO { 32 } else { 4 })
        }
        Right::Identity => (right_at(n) + n).next_multiple_of(4),
    }
}

/// `[rows from, to, columns from, to]` of a product, or none.
type Area = [usize; 4];
/// Products for the time of the panels: where, and by which block and how many.
type Late = (Area, usize, usize);

/// With more rows left than this, an LU multiplies by two blocks at a time: it reads and writes the
/// rest of the matrix half as often. By four gained 1 % more in 4096 on CUDA and lost on Vulkan.
const LU_BY_TWO: usize = 2048;
fn lu_blocks(left: usize) -> usize {
    1 + (left > LU_BY_TWO) as usize
}
/// With so many columns to multiply next to the panels, their tiles have a side of 2: 9 % less for a
/// whole LU of 4096, and nothing for 2048. In groups of 512, as on Vulkan, it was from 5 to 8 % more.
const LARGE: usize = 1024;

/// The steps that change a matrix for `l` and `u` in one, with its rows moved, and its right sides
/// for the solutions, with panels in groups of `items`. Where a pivot is too small to divide by, `u`
/// has a 0.
pub fn steps(n: usize, right: Right, items: usize) -> Vec<Step> {
    let stride = row_length(n, right) / 4;
    let first = right_at(n);
    let end = match right {
        Right::None => n,
        Right::Columns(cols) => first + cols,
        Right::Identity => first + n,
    };
    let mut steps = Vec::new();
    let mut push = |kernel, params: &[usize], groups| {
        if groups > 0 {
            let params = [&[n, stride], params].concat();
            steps.push(Step {
                kernel,
                params,
                groups,
            });
        }
    };
    type Push<'a> = &'a mut dyn FnMut(Kernel, &[usize], usize);
    // Subtracts what `blocks` blocks from `k` on have to do with an area.
    let subtract = |push: Push, [top, bottom, left, end]: Area, k: usize, blocks: usize| {
        let (high, wide) = (bottom - top, end - left);
        // Those tiles read whole blocks: rows past the end would bring what is in memory after them.
        if high.min(wide) >= LARGE && k + blocks * BLOCK <= n {
            let (down, across) = (high.div_ceil(128), wide.div_ceil(128));
            // As those that run next to a panel, whose number begins with the second group.
            let params = [0, 0, top, bottom, left, end, across, 1, k];
            return push(Kernel::Large(blocks), &params, down * across);
        }
        let (down, across) = (high.div_ceil(64), wide.div_ceil(64));
        let params = [k, 0, top, bottom, left, end, across];
        push(Kernel::Product(blocks), &params, down * across);
    };
    // Factors the columns of a block, next to a part of the products that are late: `of.0 / of.1`.
    let factor = |push: Push, k: usize, late: Late, of: (usize, usize)| {
        let (left, b) = (n - k, BLOCK.min(n - k));
        let tall = left.next_power_of_two().max(1024);
        let width = (PANEL / tall).min(16);
        let ([top, bottom, from, to], late_k, blocks) = late;
        let side = 1 + (to - from >= LARGE && items == 256) as usize;
        let across = (to - from).div_ceil(64 * side);
        let tiles = across * (bottom - top).div_ceil(items / 4 * side);
        let panels = b.div_ceil(width);
        let until = |i: usize| tiles * (of.0 * panels + i) / (of.1 * panels);
        for i in 0..panels {
            let (some, next) = (until(i), until(i + 1));
            let tile = [top, bottom, from, to, across.max(1), some, late_k];
            let kernel = Kernel::Panel(tall / items, width, items, Tile { blocks, side });
            let groups = 1 + next - some;
            push(kernel, &[&[k, i * width], &tile[..]].concat(), groups);
            if i + 1 < panels {
                push(Kernel::Others(width), &[k, i * width], left.div_ceil(256));
            }
        }
        push(Kernel::Inverses, &[k], 1);
    };
    // The end of the columns after a block, and the first one whose rows stay.
    let ends = |k: usize| match right {
        // The identity fills up from the left, and only that part is worth computing.
        Right::Identity => (first + (k + BLOCK).min(n), first + k),
        _ => (end, end + BLOCK),
    };
    const NEVER: usize = u32::MAX as usize;
    let mut late: Late = ([0; 4], 0, 1);
    let mut k = 0;
    while k < n {
        let mut next = k + BLOCK;
        let (mut to, stay) = ends(k);
        let blocks = lu_blocks(n - k);
        if blocks == 1 {
            factor(&mut push, k, late, (0, 1));
            push(Kernel::Rows, &[k, 0, 0, next, stay, 0], to.div_ceil(32));
        } else {
            let second = next;
            next += BLOCK;
            factor(&mut push, k, late, (0, 2));
            let rows = |push: Push, k: usize, from: usize, to: usize, solve: usize, stay: usize| {
                let params = [k, 0, from / 32, solve, stay, 0];
                push(Kernel::Rows, &params, to.saturating_sub(from).div_ceil(32));
            };
            // Until the products that are late end, they need the rows of the other columns where
            // they are.
            rows(&mut push, k, k, next, second, stay);
            subtract(&mut push, [second, n, second, next], k, 1);
            factor(&mut push, second, late, (1, 2));
            rows(&mut push, k, 0, k, NEVER, stay);
            rows(&mut push, k, next, to, next, stay);
            let (end, stay) = ends(second);
            to = end;
            rows(&mut push, second, 0, to, NEVER, stay);
            // In the columns after both, the rows of the second block have not seen the first one.
            subtract(&mut push, [second, next, next, to], k, 1);
            rows(&mut push, second, next, to, next, 0);
        }
        late.0 = [0; 4];
        if next < n {
            let ahead = (next + lu_blocks(n - next) * BLOCK).min(n);
            subtract(&mut push, [next, n, next, ahead], k, blocks);
            // Between the matrix and its right sides there is nothing.
            let from = if ahead == n { first } else { ahead };
            if from < to {
                late = ([next, n, from, to], k, blocks);
            }
        }
        k = next;
    }
    if matches!(right, Right::Columns(1..=4)) {
        push(Kernel::Back, &[first / 4], n.div_ceil(BLOCK));
    } else if right != Right::None {
        let solve = |push: Push, k: usize| {
            let params = [k, 0, first / 32, first, 0, 1];
            push(Kernel::Rows, &params, (end - first).div_ceil(32));
        };
        let mut below = n;
        while below > 0 {
            let k = (below - 1) / BLOCK * BLOCK;
            solve(&mut push, k);
            // The product with two blocks takes whole ones.
            let two = k > LARGE && k + BLOCK <= n;
            let top = if two { k - BLOCK } else { k };
            if two {
                subtract(&mut push, [top, k, first, end], k, 1);
                solve(&mut push, top);
            }
            if top > 0 {
                subtract(&mut push, [0, top, first, end], top, 1 + two as usize);
            }
            below = top;
        }
    }
    steps
}

/// Rows that a group of [`gather`] adds up.
const STRETCH: usize = 256;
/// Vectors of 64 x 64 values, the unit in which a QR shares out its buffer.
const SLOT: usize = BLOCK * BLOCK / 4;

/// With more rows left than this, a QR applies its blocks of reflectors two by two: the products
/// read the whole matrix each time, and that is what a large one waits for.
const BY_TWO: usize = 1024;

/// Where a QR of order `n` has the triangles (one for each block, and those that join two blocks), the weights and the stretches, in units of [`SLOT`], and the end.
fn slots(n: usize) -> [usize; 3] {
    let blocks = n.div_ceil(BLOCK);
    let weights = 2 * blocks;
    let stretches = weights + 2 * blocks;
    [
        weights,
        stretches,
        stretches + 2 * blocks * n.div_ceil(STRETCH),
    ]
}

/// Words for the triangles and sums of a QR, for `tau` and for nothing.
pub fn qr_room(n: usize) -> [usize; 3] {
    [4 * SLOT * slots(n)[2], n, 1]
}

/// The steps that leave `r` on and above the diagonal of a matrix, and `q` in place of the identity
/// that is to the right of it, with the signs of LAPACK.
pub fn qr_steps(n: usize, items: usize) -> Vec<Step> {
    let stride = row_length(n, Right::Identity) / 4;
    let first = right_at(n);
    let [weights, stretches, _] = slots(n);
    // The triangles that join two blocks come after the others.
    let joined = n.div_ceil(BLOCK);
    let mut steps = Vec::new();
    let mut push = |kernel, params: &[usize], groups| {
        let params = [&[n, stride], params].concat();
        steps.push(Step {
            kernel,
            params,
            groups,
        });
    };
    type Push<'a> = &'a mut dyn FnMut(Kernel, &[usize], usize);
    // Applies the reflectors of `k..k + width` to columns, whose first ones are the reflectors
    // themselves if their triangle is still to be made.
    let apply = |push: Push, k: usize, width: usize, cols: [usize; 2], slot: usize, make: bool| {
        let tiles = (cols[1] - cols[0]).div_ceil(BLOCK);
        let parts = (n - k).div_ceil(STRETCH);
        let two = width > BLOCK;
        let blocks = 1 + two as usize;
        let sums = [parts, tiles * blocks, stretches];
        push(
            Kernel::Gather(blocks),
            &[k, width, cols[0], cols[1], tiles, stretches],
            tiles * parts,
        );
        if make && two {
            // The first block has its triangle. That of the second is in its own columns.
            let at = [parts, tiles * blocks, stretches + 3];
            push(
                Kernel::Triangle,
                &[&[k + BLOCK, BLOCK, slot + 1], &at[..]].concat(),
                1,
            );
            let at = [parts, tiles * blocks, stretches + 2];
            push(
                Kernel::Join,
                &[&[k, slot, joined + slot], &at[..]].concat(),
                1,
            );
        } else if make {
            push(
                Kernel::Triangle,
                &[&[k, width, slot], &sums[..]].concat(),
                1,
            );
        }
        let skip = if make { width } else { 0 };
        if cols[1] - cols[0] <= skip {
            return;
        }
        if two {
            push(
                Kernel::WeighTwo(!make),
                &[&[k, slot, joined + slot], &sums[..], &[weights]].concat(),
                tiles,
            );
        } else {
            push(
                Kernel::Weigh,
                &[
                    &[k, width, slot],
                    &sums[..],
                    &[weights, skip, !make as usize],
                ]
                .concat(),
                tiles,
            );
        }
        // Whole tiles of reflectors have nothing to subtract.
        let done = skip / BLOCK;
        let left = tiles - done;
        push(
            Kernel::Subtract,
            &[
                k,
                width,
                cols[0] + done * BLOCK,
                cols[1],
                left,
                weights + done * blocks,
                blocks,
            ],
            left * (n - k).div_ceil(BLOCK),
        );
    };
    let by_two = |block: usize| n - block > BY_TWO;
    let factor = |push: Push, block: usize| {
        let edge = (block + BLOCK).min(n);
        // One width for the whole block, so that its panels end where it does.
        let tall = (n - block).next_power_of_two().max(1024);
        let width = (PANEL / tall).min(16);
        for k in (block..edge).step_by(width) {
            push(Kernel::Reflect(tall / items, width, items), &[k], 1);
            // The other columns of the block, which are 64 at most with those of the panel.
            if k + width < edge {
                let parts = (n - k).div_ceil(STRETCH);
                push(Kernel::GatherFew, &[k, width, k, edge, 1, stretches], parts);
                push(Kernel::Solve(width), &[k, parts, stretches, weights], 1);
                push(
                    Kernel::Subtract,
                    &[k, width, k, edge, 1, weights, 1],
                    (n - k).div_ceil(BLOCK),
                );
            }
        }
    };
    let mut done = Vec::new();
    let mut block = 0;
    while block < n {
        let slot = block / BLOCK;
        factor(&mut push, block);
        if by_two(block) {
            let next = block + BLOCK;
            apply(&mut push, block, BLOCK, [block, next + BLOCK], slot, true);
            factor(&mut push, next);
            apply(&mut push, block, 2 * BLOCK, [block, n], slot, true);
            done.push((block, 2 * BLOCK));
        } else {
            apply(&mut push, block, BLOCK, [block, n], slot, true);
            done.push((block, BLOCK));
        }
        block += done[done.len() - 1].1;
    }
    for (block, width) in done.into_iter().rev() {
        let cols = [first + block, first + n];
        apply(&mut push, block, width, cols, block / BLOCK, false);
    }
    steps
}

/// The rows of `p a`, from the first `n` words of `chosen`.
pub fn rows_of(chosen: &[u32]) -> Vec<usize> {
    let n = chosen.len();
    let mut rows: Vec<usize> = (0..n).collect();
    for k in (0..n).step_by(BLOCK) {
        let b = BLOCK.min(n - k);
        let old = rows[k..].to_vec();
        let mut taken = [false; BLOCK];
        chosen[k..k + b].iter().for_each(|&r| {
            if let Some(t) = taken.get_mut(r as usize) {
                *t = true;
            }
        });
        // The rows of the block that nobody chose go where those from below were.
        let mut spare = (0..b).filter(|&r| !taken[r]);
        for (i, &r) in chosen[k..k + b].iter().enumerate() {
            rows[k + i] = old[r as usize];
            if r as usize >= b {
                rows[k + r as usize] = old[spare.next().expect("as many rows leave as come")];
            }
        }
    }
    rows
}

/// A kernel in C with the macros of [`C`], over four buffers and up to 16 parameters. `lane` is the
/// item in its group and `team` the group.
pub struct Source {
    #[cfg_attr(not(feature = "gpu"), allow(dead_code))]
    items: usize,
    /// Name, whether it holds vectors, and length, in the memory of the group.
    shared: Vec<(&'static str, bool, usize)>,
    /// The names of the buffers: two of vectors, one of numbers that may be atomic, and one that is
    /// of vectors for Cholesky.
    buffers: [&'static str; 4],
    /// Whether groups wait for others, and so the buffers of vectors are for all of them at once.
    atomic: bool,
    /// Whether the numbers come after the last vectors.
    swapped: bool,
    body: String,
}

/// What the C of these kernels needs besides the beginning of `kernels.c`. `FAR` are vectors that
/// groups running at the same time read and write, not through a cache.
#[cfg(feature = "native")]
const C: &str = "
#ifdef __OPENCL_VERSION__
#define FAR volatile __global float4*
#define SHARED __local
#define WAIT barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE)
#define FENCE mem_fence(CLK_GLOBAL_MEM_FENCE)
#define TOGETHER
#define FLOAT4(a, b, c, d) ((float4)(a, b, c, d))
#define POPCOUNT(x) popcount(x)
#define LOWEST(x) (31u - clz((x) & (0u - (x))))
#define RSQRT(x) rsqrt(x)
#define ATOMIC_ADD(at, x) atomic_add(at, x)
#define ATOMIC_OR(at, x) atomic_or(at, x)
#else
#define SHARED __shared__
#define WAIT __syncthreads()
#define FENCE __threadfence()
#define TOGETHER
#define FLOAT4(a, b, c, d) make_float4(a, b, c, d)
#define POPCOUNT(x) __popc(x)
#define LOWEST(x) ((idx)__ffs(x) - 1u)
#define RSQRT(x) rsqrtf(x)
#define ATOMIC_ADD(at, x) atomicAdd(at, x)
#define ATOMIC_OR(at, x) atomicOr(at, x)
FN float4 operator*(float a, float4 b) { return make_float4(a * b.x, a * b.y, a * b.z, a * b.w); }
FN float4 operator*(float4 a, float b) { return b * a; }
FN float4 operator+(float4 a, float4 b) { return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w); }
FN float4 operator-(float4 a, float4 b) { return make_float4(a.x - b.x, a.y - b.y, a.z - b.z, a.w - b.w); }
FN void operator+=(float4& a, float4 b) { a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w; }
FN void operator-=(float4& a, float4 b) { a.x -= b.x; a.y -= b.y; a.z -= b.z; a.w -= b.w; }
FN void operator*=(float4& a, float b) { a = b * a; }
struct Place {
    float4* at;
    __device__ __inline__ operator float4() const {
        float4 v;
        asm volatile(\"ld.volatile.global.v4.f32 {%0, %1, %2, %3}, [%4];\" : \"=f\"(v.x), \"=f\"(v.y), \"=f\"(v.z), \"=f\"(v.w) : \"l\"(at));
        return v;
    }
    __device__ __inline__ void operator=(float4 v) const {
        asm volatile(\"st.volatile.global.v4.f32 [%0], {%1, %2, %3, %4};\" : : \"l\"(at), \"f\"(v.x), \"f\"(v.y), \"f\"(v.z), \"f\"(v.w));
    }
};
struct FAR {
    float4* from;
    __device__ __inline__ Place operator[](idx i) const { Place p = {from + i}; return p; }
};
#endif
#define LOOK(at) (*(volatile GLOBAL idx*)(at))
#define PEEK(at) (*(at))
#define SELECT(no, yes, which) ((which) ? (yes) : (no))
#define TELL(at, x) LOOK(at) = x
#define PUT(at, x) (*(at)) = x
#define ZERO4 FLOAT4(0.0f, 0.0f, 0.0f, 0.0f)
#define SQRT(x) F(sqrt)(x)
#define ABS(x) F(fabs)(x)
";

impl Source {
    #[cfg(feature = "native")]
    pub fn c(&self, name: &str) -> String {
        let [a, b, c, d] = self.buffers;
        // Groups that run at the same time read what others have just written.
        let (vectors, last) = if self.atomic {
            ("FAR", "float4")
        } else {
            ("GLOBAL float4*", "idx")
        };
        let shared: String = (self.shared.iter())
            .map(|&(name, vectors, len)| {
                format!(
                    "SHARED {} {name}[{len}];\n",
                    if vectors { "float4" } else { "idx" }
                )
            })
            .collect();
        let mut others = [format!("GLOBAL idx* {c}"), format!("GLOBAL {last}* {d}")];
        if self.swapped {
            others.reverse();
        }
        let others = others.join(", ");
        format!(
            "{C}KERNEL {name}({vectors} {a}, {vectors} {b}, {others}, Params p) {{
const idx lane = LOCAL_ID, team = GROUP_ID;
{shared}{}}}
",
            self.body
        )
    }

    #[cfg(feature = "gpu")]
    pub fn wgsl(&self) -> String {
        let [a, b, c, d] = self.buffers;
        let (state, last) = if self.atomic {
            ("atomic<u32>", "vec4<f32>")
        } else {
            ("u32", "u32")
        };
        // Only the groups of a Cholesky read what others write in the same launch.
        let shared = if self.atomic { "@coherent " } else { "" };
        let [third, fourth] = if self.swapped { [3, 2] } else { [2, 3] };
        let mut s = format!(
            "@group(0) @binding(0) {shared}var<storage, read_write> {a}: array<vec4<f32>>;
@group(0) @binding(1) {shared}var<storage, read_write> {b}: array<vec4<f32>>;
@group(0) @binding({third}) var<storage, read_write> {c}: array<{state}>;
@group(0) @binding({fourth}) var<storage, read_write> {d}: array<{last}>;
@group(0) @binding(4) var<uniform> p: array<vec4<u32>, 4>;
"
        );
        for &(name, vectors, len) in &self.shared {
            // The only counters in the memory of a group.
            let ty = match (vectors, name) {
                (true, _) => "vec4<f32>",
                (false, "taken" | "far") => "atomic<u32>",
                _ => "u32",
            };
            writeln!(s, "var<workgroup> {name}: array<{ty}, {len}>;").unwrap();
        }
        let mut body = self.body.clone();
        for k in 0..16 {
            body = body.replace(&format!("PARAM({k})"), &format!("p[{}][{}]", k / 4, k % 4));
        }
        for (c, wgsl) in [
            ("float4 ", "var "),
            ("float ", "var "),
            ("bool ", "var "),
            ("idx ", "var "),
            ("WAIT;", "workgroupBarrier();"),
            // Here it is a barrier for the whole group, so it goes with the next one.
            ("FENCE;", ""),
            ("TOGETHER;", "storageBarrier();"),
            ("ZERO4", "vec4<f32>()"),
            ("FLOAT4(", "vec4<f32>("),
            ("FMA(", "fma("),
            ("SELECT(", "select("),
            ("AS_BITS(", "bitcast<u32>("),
            ("AS_FLOAT(", "bitcast<f32>("),
            ("RSQRT(", "inverseSqrt("),
            ("SQRT(", "sqrt("),
            ("ABS(", "abs("),
            ("POPCOUNT(", "countOneBits("),
            ("LOWEST(", "firstTrailingBit("),
            ("ATOMIC_ADD(", "atomicAdd("),
            ("ATOMIC_OR(", "atomicOr("),
            ("LOOK(", "atomicLoad("),
            ("PEEK(", "atomicLoad("),
            ("TELL(", "atomicStore("),
            ("PUT(", "atomicStore("),
        ] {
            body = body.replace(c, wgsl);
        }
        let teams = if body.contains("subgroup") {
            ", @builtin(subgroup_id) squad: u32, @builtin(subgroup_invocation_id) seat: u32, @builtin(num_subgroups) squads: u32"
        } else {
            ""
        };
        s + &format!(
            "@compute @workgroup_size({})
fn main(@builtin(workgroup_id) id: vec3<u32>, @builtin(local_invocation_index) lane: u32{teams}) {{
let team = id.x;
{body}}}
",
            self.items
        )
    }
}

macro_rules! put {
    ($s:ident, $($t:tt)*) => { writeln!($s, $($t)*).unwrap() };
}

/// `f` of 0 to 3, one after the other.
fn four(f: impl Fn(usize) -> String) -> String {
    (0..4).map(f).collect()
}

/// Names of a block of 4 x 4, by rows.
fn block(name: &str) -> String {
    four(|q| format!("float4 {name}{q} = ZERO4; "))
}

/// Changes the block `a` for its transpose.
fn transpose(a: &str) -> String {
    let row = |q: usize| {
        format!(
            "float4 r{q} = FLOAT4({}); ",
            four(|i| format!("{a}{i}.{}{}", AXES[q], if i < 3 { ", " } else { "" }))
        )
    };
    format!(
        "{{ {}{} }}",
        four(row),
        four(|q| format!("{a}{q} = r{q}; "))
    )
}

/// `m = m op y^T x`, where `y` has four values of each of the rows of `m`, and `x` a row.
fn accumulate(m: &str, op: &str, y: &str, x: &str) -> String {
    four(|r| format!("{m}{r} {op} {y}.{} * {x}; ", AXES[r]))
}

/// Writes the block `from` at `at`, where its rows are `apart`.
fn store(to: &str, at: &str, apart: &str, from: &str) -> String {
    four(|q| format!("{to}[{at} + {q}u * {apart}] = {from}{q}; "))
}

/// Waits until `state[at]` is 1. After looking so often that it takes seconds the group leaves, tells
/// the others in `state[gave_up]` and does `also`.
fn wait_for(at: &str, gave_up: &str, also: &str) -> String {
    const PATIENCE: usize = 4_000_000;
    format!(
        "if (lane == 0u) {{
good[0] = 0u;
for (idx tries = 0u; tries < {PATIENCE}u; tries++) {{
if (LOOK(&state[{at}]) == 1u) {{ good[0] = 1u; break; }}
if ((tries & 1023u) == 1023u && LOOK(&state[{gave_up}]) != 0u) {{ break; }}
}}
if (good[0] == 0u) {{ TELL(&state[{gave_up}], 1u); {also}}}
FENCE;
}}
WAIT;
TOGETHER;
if (good[0] == 0u) {{ return; }}
WAIT;
"
    )
}

/// Cholesky of `[n, n]`: `o` gets l, and zeros above it. Groups take tiles column by column and
/// subtract the products of the tiles to the left as they become ready. In this order each tile only
/// needs earlier ones, so a group that has begun never waits for one that has not. `state` has the
/// next tile, whether somebody gave up, and which tiles are ready; `d`, by columns, the inverses of
/// the tiles on the diagonal. `p`: `n`, a multiple of 4, and the tiles in a row.
fn cholesky() -> Source {
    let mut s = String::new();
    let ready = |i: &str, j: &str| wait_for(&format!("2u + {i} * tiles + {j}"), "1u", "");
    s += "idx n = PARAM(0);
idx tiles = PARAM(1);
idx stride = n / 4u;
if (lane == 0u) { task[0] = ATOMIC_ADD(&state[0], 1u); }
WAIT;
idx i = task[0];
WAIT;
idx j = 0u;
while (j < tiles && i >= tiles - j) { i -= tiles - j; j++; }
if (j >= tiles) { return; }
i += j;
idx i0 = i * 64u;
idx j0 = j * 64u;
idx bi = lane / 16u;
idx bj = lane % 16u;
idx row = i0 + bi * 4u;
idx col = j0 + bj * 4u;
bool inside = row < n && col < n;
idx at = row * stride + col / 4u;
";
    // What the host finds if nobody gets to the end.
    put!(
        s,
        "if (inside && row == col) {{ {}}}",
        four(|q| format!("o[at + {q}u * stride] = ZERO4; "))
    );
    // An item has a block of 4 x 4 of the tile.
    put!(s, "{}", block("m"));
    put!(
        s,
        "idx e = lane % 16u;\nidx c4 = lane / 16u % 8u;\nbool left = lane < 128u;\nidx to = c4 * 64u + e;"
    );
    put!(s, "for (idx k = 0u; k < j; k++) {{");
    s += &ready("j", "k");
    put!(s, "if (i != j) {{\n{}}}", ready("i", "k"));
    put!(s, "for (idx part = 0u; part < 64u; part += 32u) {{");
    put!(s, "idx r = SELECT(j0, i0, left) + e * 4u;");
    put!(s, "if (i != j || left) {{\n{}", block("b"));
    put!(
        s,
        "if (r < n) {{ idx from_at = r * stride + (k * 64u + part) / 4u + c4; {} {} }}",
        four(|q| format!("b{q} = o[from_at + {q}u * stride]; ")),
        transpose("b")
    );
    put!(
        s,
        "if (left) {{ {}}} else {{ {}}}\n}}\nWAIT;",
        store("x", "to", "16u", "b"),
        store("y", "to", "16u", "b")
    );
    for (condition, other) in [("if (i == j)", "x"), ("else", "y")] {
        put!(
            s,
            "{condition} {{ for (idx c = 0u; c < 512u; c += 16u) {{ float4 v = x[c + bi]; float4 u = {other}[c + bj]; {}}} }}",
            accumulate("m", "+=", "v", "u")
        );
    }
    put!(s, "WAIT;\n}}\n}}");
    // The sum of the products is small next to the diagonal: subtracted once, it rounds once.
    put!(s, "{}", block("g"));
    put!(
        s,
        "if (inside) {{ {}}}",
        four(|q| format!("g{q} = a[at + {q}u * stride]; "))
    );
    put!(
        s,
        "else if (row == col) {{ {}}}",
        four(|q| format!("g{q}.{} = 1.0f; ", AXES[q]))
    );
    put!(s, "{}", four(|q| format!("m{q} = g{q} - m{q}; ")));
    put!(s, "if (i == j) {{");
    // l where bi >= bj, and the block (bj, bi) of its inverse where bi < bj.
    put!(s, "{}", block("v"));
    put!(
        s,
        "if (bi < bj) {{ {}}}",
        four(|q| format!("m{q} = ZERO4; "))
    );
    put!(
        s,
        "for (idx c = 0u; c < 16u; c++) {{\nif (bi == c && bj == c) {{"
    );
    for (q, ax) in AXES.iter().enumerate() {
        put!(
            s,
            "float d{q} = m{q}.{ax}; bool ok{q} = d{q} > 0.0f && AS_BITS(d{q}) < 0x7f800000u;"
        );
        // One inverse square root, a unit or two off, and a step of Newton for the root and for its
        // inverse: a whole Cholesky of 1024 takes an eighth less on CUDA than with a root and a division.
        put!(
            s,
            "float x{q} = SELECT(1.0f, d{q}, ok{q}); float r{q} = RSQRT(x{q}); float root{q} = x{q} * r{q}; root{q} = root{q} + FMA(-root{q}, root{q}, x{q}) * 0.5f * r{q};"
        );
        put!(
            s,
            "float over{q} = SELECT(0.0f, r{q} + r{q} * FMA(-root{q}, r{q}, 1.0f), ok{q}); m{q}.{ax} = SELECT(0.0f, root{q}, ok{q});"
        );
        (q + 1..4).for_each(|r| put!(s, "m{r}.{ax} *= over{q};"));
        for r in q + 1..4 {
            (q + 1..=r).for_each(|c| put!(s, "m{r}.{} -= m{r}.{ax} * m{c}.{ax};", AXES[c]));
        }
        let one = (0..4)
            .map(|c| if c == q { "1.0f" } else { "0.0f" })
            .collect::<Vec<_>>()
            .join(", ");
        let before: String = (0..q)
            .map(|r| format!(" - m{q}.{} * v{r}", AXES[r]))
            .collect();
        put!(s, "v{q} = (FLOAT4({one}){before}) * over{q};");
    }
    put!(
        s,
        "m0.y = 0.0f; m0.z = 0.0f; m0.w = 0.0f; m1.z = 0.0f; m1.w = 0.0f; m2.w = 0.0f;"
    );
    put!(
        s,
        "{}{}}}\nWAIT;",
        store("pivot", "0u", "1u", "v"),
        store("y", "bi", "16u", "v")
    );
    // Rows of l times the inverse transposed, or the inverse times rows of its columns so far.
    put!(s, "if (bj == c && bi != c) {{");
    put!(s, "{}", four(|q| format!("float4 i{q} = pivot[{q}]; ")));
    put!(s, "if (bi > c) {{");
    for r in 0..4 {
        let terms = four(|q| format!("DOT(m{r}, i{q}){}", if q < 3 { ", " } else { "" }));
        put!(s, "m{r} = FLOAT4({terms});");
    }
    put!(
        s,
        "{}{}{}}} else {{",
        block("u"),
        four(|q| format!("u{q} = m{q}; ")),
        transpose("u") + &store("x", "bi", "16u", "u")
    );
    put!(
        s,
        "{}",
        four(|q| format!(
            "float4 n{q} = {}; ",
            four(|r| format!("{}i{q}.{} * m{r}", if r > 0 { " + " } else { "" }, AXES[r]))
        ))
    );
    put!(
        s,
        "{}{}}}\n}}\nWAIT;",
        four(|q| format!("m{q} = n{q}; ")),
        store("y", "bi", "16u", "m")
    );
    put!(s, "if (bj > c) {{");
    put!(
        s,
        "if (bi >= bj) {{ for (idx q = 0u; q < 64u; q += 16u) {{ float4 f = x[q + bi]; float4 u = x[q + bj]; {}}} }}",
        accumulate("m", "-=", "f", "u")
    );
    put!(
        s,
        "else if (bi <= c) {{ for (idx q = 0u; q < 64u; q += 16u) {{ float4 f = x[q + bj]; float4 u = y[q + bi]; {}}} }}",
        accumulate("m", "-=", "f", "u")
    );
    put!(s, "}}\n}}");
    // The inverse for the tiles below.
    put!(
        s,
        "{}",
        four(|q| format!(
            "float4 h{q} = SELECT4(ZERO4, SELECT4(m{q}, v{q}, bi == bj), bi <= bj); "
        ))
    );
    put!(
        s,
        "{} {}",
        transpose("h"),
        store("d", "j * 1024u + bi * 64u + bj", "16u", "h")
    );
    put!(
        s,
        "if (bi < bj) {{ {}}}\n}} else {{",
        four(|q| format!("m{q} = ZERO4; "))
    );
    s += &ready("j", "j");
    put!(
        s,
        "{}{}{}",
        block("u"),
        four(|q| format!("u{q} = m{q}; m{q} = ZERO4; ")),
        transpose("u")
    );
    put!(s, "for (idx part = 0u; part < 64u; part += 32u) {{");
    put!(
        s,
        "if (bj / 8u == part / 32u) {{ {}}}",
        store("x", "bj % 8u * 64u + bi", "16u", "u")
    );
    put!(
        s,
        "y[lane] = d[j * 1024u + part * 16u + lane]; y[lane + 256u] = d[j * 1024u + part * 16u + lane + 256u];\nWAIT;"
    );
    put!(
        s,
        "for (idx c = 0u; c < 512u; c += 16u) {{ float4 v = x[c + bi]; float4 u = y[c + bj]; {}}}\nWAIT;\n}}",
        accumulate("m", "+=", "v", "u")
    );
    put!(
        s,
        "if (i0 + bj * 4u < n) {{ idx above = (j0 + bi * 4u) * stride + (i0 + bj * 4u) / 4u; {}}}\n}}",
        four(|q| format!("o[above + {q}u * stride] = ZERO4; "))
    );
    put!(s, "if (inside) {{ {}}}", store("o", "at", "stride", "m"));
    put!(
        s,
        "TOGETHER;\nWAIT;\nif (lane == 0u) {{ FENCE; TELL(&state[2u + i * tiles + j], 1u); }}"
    );
    Source {
        items: 256,
        shared: vec![
            ("x", true, 512),
            ("y", true, 512),
            ("pivot", true, 4),
            ("task", false, 1),
            ("good", false, 1),
        ],
        buffers: ["o", "d", "state", "a"],
        atomic: true,
        swapped: false,
        body: dots(&s),
    }
}

/// Writes out `DOT(a, b)` and `SELECT4(a, b, c)`, which the languages have under other names or not
/// at all.
fn dots(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut rest = s;
    while let Some(i) = rest.find("DOT(") {
        out += &rest[..i];
        let end = i + rest[i..].find(')').unwrap();
        let (a, b) = rest[i + 4..end].split_once(", ").unwrap();
        let sum: Vec<String> = AXES.iter().map(|x| format!("{a}.{x} * {b}.{x}")).collect();
        write!(out, "({})", sum.join(" + ")).unwrap();
        rest = &rest[end + 1..];
    }
    (out + rest).replace("SELECT4(", "SELECT(")
}

/// The matrix by rows, the inverses of the triangles of each block, for each row the place of its
/// pivot in the block plus 1, and the pivots with the moves. Their parameters begin with `n`, the
/// vectors in a row and the first column of the block.
const BUFFERS: [&str; 4] = ["w", "t", "origin", "chosen"];

/// The columns `m..m + width` of a block, with `per_item` rows for each of `items` items. Groups
/// after the first run [`tile`]. Parameters: `n, stride, k, m`, then for the tiles rows from and to,
/// columns from and to, tiles in a row, the first one and the block that they multiply.
fn panel(per_item: usize, width: usize, items: usize, products: Tile, teams: bool) -> Source {
    let v = width / 4;
    // Subgroups have 16 items or more.
    let most_teams = items / 16;
    let mut shared = vec![
        ("head", true, width * v),
        ("x", true, 2 * items),
        ("y", true, 512),
    ];
    if teams {
        shared.extend([
            ("best", false, 4 * most_teams),
            ("up", true, 2 * most_teams * v),
        ]);
    } else {
        shared.extend([
            ("best", false, 2 * items),
            ("lead", false, 32),
            ("up", true, v),
        ]);
    }
    let mut s = String::new();
    put!(s, "if (team > 0u) {{\n{}return;\n}}", tile(items, products));
    put!(
        s,
        "idx n = PARAM(0); idx stride = PARAM(1); idx k = PARAM(2); idx m = PARAM(3); idx left = n - k; idx ends = (n + 3u) / 4u; idx col = (k + m) / 4u;"
    );
    for r in 0..per_item {
        // e: 0 for a row that is not a pivot yet, the place of the pivot + 1, or no row at all.
        put!(
            s,
            "idx q{r} = lane + {}u; bool in{r} = q{r} < left; idx e{r} = 0xffffffffu;",
            r * items
        );
        put!(
            s,
            "if (in{r}) {{ e{r} = 0u; if (m > 0u) {{ e{r} = origin[k + q{r}]; }} }}"
        );
        (0..v).for_each(|c| put!(s, "float4 a{r}_{c} = ZERO4;"));
        put!(s, "if (in{r}) {{ idx at = (k + q{r}) * stride + col;");
        (0..v).for_each(|c| put!(s, "if (col + {c}u < ends) {{ a{r}_{c} = w[at + {c}u]; }}"));
        put!(s, "}}");
    }
    for c in 0..width {
        let (cv, cl) = (c / 4, AXES[c % 4]);
        put!(
            s,
            "if (m + {c}u < left) {{ idx g = m + {c}u; idx top = 0u; idx at = 0u;"
        );
        // One more than the bits, so that a row with a 0 is a candidate and a pivot is not.
        for r in 0..per_item {
            put!(
                s,
                "{{ idx b = SELECT(0u, (AS_BITS(a{r}_{cv}.{cl}) & 0x7fffffffu) + 1u, e{r} == 0u); if (b > top) {{ top = b; at = {r}u; }} }}"
            );
        }
        if teams {
            // Each subgroup offers its row, and all read all the offers, one for each item. The rows
            // of one column stay readable while those of the next are offered.
            let base = c % 2 * most_teams;
            put!(
                s,
                "let most = subgroupMax(top); let votes = subgroupBallot(top == most);"
            );
            put!(
                s,
                "let first = select(firstTrailingBit(votes.y) + 32u, firstTrailingBit(votes.x), votes.x != 0u);"
            );
            put!(
                s,
                "if (seat == first) {{ let to = (squad + {base}u) * {v}u; let mine = (squad + {base}u) * 2u; best[mine] = most; best[mine + 1u] = lane + at * {items}u;"
            );
            for i in cv..v {
                let pick = (1..per_item).fold(format!("a0_{i}"), |s, r| {
                    format!("select({s}, a{r}_{i}, at == {r}u)")
                });
                put!(s, "up[to + {i}u] = {pick};");
            }
            put!(s, "}}\nWAIT;");
            put!(
                s,
                "var offer = 0u; if (seat < squads) {{ offer = best[(seat + {base}u) * 2u]; }}"
            );
            put!(
                s,
                "let peak = subgroupMax(offer); let ayes = subgroupBallot(offer == peak);"
            );
            put!(
                s,
                "let whose = {base}u + select(firstTrailingBit(ayes.y) + 32u, firstTrailingBit(ayes.x), ayes.x != 0u);"
            );
            put!(
                s,
                "let win = best[whose * 2u + 1u]; let from_up = whose * {v}u;"
            );
        } else {
            put!(
                s,
                "best[lane] = top; best[lane + {items}u] = lane + at * {items}u;\nWAIT;"
            );
            let each = items / 16;
            put!(
                s,
                "if (lane < 16u) {{ idx most = 0u; idx which = 0u; for (idx f = lane * {each}u; f < (lane + 1u) * {each}u; f++) {{ idx b = best[f]; if (b > most) {{ most = b; which = best[f + {items}u]; }} }} lead[lane] = most; lead[lane + 16u] = which; }}\nWAIT;"
            );
            put!(
                s,
                "idx peak = 0u; idx win = 0u; idx from_up = 0u; for (idx f = 0u; f < 16u; f++) {{ idx b = lead[f]; if (b > peak) {{ peak = b; win = lead[f + 16u]; }} }}"
            );
            for r in 0..per_item {
                put!(
                    s,
                    "if (q{r} == win) {{ {} }}",
                    (cv..v)
                        .map(|i| format!("up[{i}] = a{r}_{i}; "))
                        .collect::<String>()
                );
            }
            put!(s, "WAIT;");
        }
        put!(s, "if (lane == 0u) {{ chosen[k + g] = win; }}");
        (cv..v).for_each(|i| put!(s, "float4 u{i} = up[from_up + {i}u];"));
        put!(
            s,
            "bool good = ABS(u{cv}.{cl}) > 1e-36f; float over = SELECT(0.0f, 1.0f / u{cv}.{cl}, good);"
        );
        for r in 0..per_item {
            put!(
                s,
                "if (q{r} == win) {{ e{r} = g + 1u; if (!good) {{ a{r}_{cv}.{cl} = 0.0f; }} }}"
            );
            put!(
                s,
                "{{ float f = SELECT(0.0f, a{r}_{cv}.{cl} * over, e{r} == 0u);"
            );
            for axis in &AXES[c % 4 + 1..] {
                put!(s, "a{r}_{cv}.{axis} -= f * u{cv}.{axis};");
            }
            put!(s, "a{r}_{cv}.{cl} = SELECT(a{r}_{cv}.{cl}, f, e{r} == 0u);");
            (cv + 1..v).for_each(|i| put!(s, "a{r}_{i} -= f * u{i};"));
            put!(s, "}}");
        }
        put!(s, "}}");
    }
    for r in 0..per_item {
        put!(
            s,
            "if (in{r}) {{ origin[k + q{r}] = e{r}; idx at = (k + q{r}) * stride + col;"
        );
        (0..v).for_each(|c| put!(s, "if (col + {c}u < ends) {{ w[at + {c}u] = a{r}_{c}; }}"));
        put!(s, "if (e{r} > m) {{ idx to = (e{r} - 1u - m) * {v}u;");
        (0..v).for_each(|c| put!(s, "head[to + {c}u] = a{r}_{c};"));
        put!(s, "}} }}");
    }
    // The same rows of the other columns of the block, solved for u: an item for four columns.
    put!(s, "WAIT;\nidx mine = col + {v}u + lane;");
    put!(
        s,
        "if (mine < SELECT(ends, k / 4u + {0}u, k / 4u + {0}u < ends)) {{",
        BLOCK / 4
    );
    for i in 0..width {
        let terms: String = (0..i)
            .map(|j| format!(" - head[{}].{} * b{j}", i * v + j / 4, AXES[j % 4]))
            .collect();
        put!(
            s,
            "idx at{i} = (k + chosen[k + m + {i}u]) * stride + mine; float4 b{i} = w[at{i}]{terms};"
        );
    }
    (0..width).for_each(|i| put!(s, "w[at{i}] = b{i};"));
    put!(s, "}}");
    Source {
        items,
        shared,
        buffers: BUFFERS,
        atomic: false,
        swapped: false,
        body: s,
    }
}

/// A tile of `items / 4 * side` rows and `64 * side` columns of `w[i, j] -= w[i, k..e] w[k..e, j]`, for
/// some blocks and for the groups that a panel does not need. While a part of a block is multiplied
/// the next one is on its way. Items with a side of 2 read half as much of the memory of the group,
/// but large tiles leave more items idle at the edges.
fn tile(items: usize, Tile { blocks, side }: Tile) -> String {
    // Blocks of 4 x 4 of a tile, and columns of a part.
    let (down, across, part) = (items / 16 * side, 16 * side, 32 / side);
    let mut s = String::new();
    put!(
        s,
        "idx stride = PARAM(1); idx number = team - 1u + PARAM(9); idx ends = (PARAM(7) + 3u) / 4u;"
    );
    put!(
        s,
        "idx i0 = PARAM(4) + number / PARAM(8) * {}u; idx j0 = (PARAM(6) + number % PARAM(8) * {}u) / 4u;",
        4 * down,
        4 * across
    );
    let pairs = || (0..side).flat_map(|a| (0..side).map(move |b| (a, b)));
    put!(
        s,
        "idx bi = lane / 16u * {side}u; idx bj = lane % 16u * {side}u;\n{}",
        pairs()
            .map(|(a, b)| block(&format!("m{a}{b}")))
            .collect::<String>()
    );
    // Blocks of 4 x 4 of both sides.
    let rows = items / 2;
    put!(
        s,
        "bool above = lane < {rows}u; bool aside = lane >= {rows}u && lane < {}u && j0 + lane % {across}u < ends;",
        rows + 128
    );
    put!(
        s,
        "idx r = i0 + lane % {down}u * 4u; idx x_at = lane / {down}u * {}u + lane % {down}u; idx line = lane % 128u / {across}u; idx y_at = line * {}u + lane % {across}u;",
        4 * down,
        4 * across
    );
    let fetch = |b: &str, from: usize| {
        let mut s = String::new();
        put!(
            s,
            "if (above) {{ idx at = r * stride + (k + {from}u) / 4u + lane / {down}u;"
        );
        put!(
            s,
            "{}{} }}",
            four(|q| format!("if (r + {q}u < PARAM(5)) {{ {b}{q} = w[at + {q}u * stride]; }}\n")),
            transpose(b)
        );
        put!(
            s,
            "if (aside) {{ idx at = (k + {from}u + line * 4u) * stride + j0 + lane % {across}u; {}}}",
            four(|q| format!("{b}{q} = w[at + {q}u * stride]; "))
        );
        s
    };
    let share = |b: &str| {
        let y = store("y", "y_at", &format!("{across}u"), b);
        format!(
            "if (above) {{ {}}} else if (lane < {}u) {{ {y}}}\nWAIT;\n",
            store("x", "x_at", &format!("{down}u"), b),
            rows + 128
        )
    };
    let each = |f: &dyn Fn(usize) -> String| (0..side).map(f).collect::<String>();
    let multiply = format!(
        "for (idx c = 0u; c < {part}u; c++) {{ {}{}{}}}\nWAIT;\n",
        each(&|a| format!("float4 v{a} = x[c * {down}u + bi + {a}u]; ")),
        each(&|b| format!("float4 u{b} = y[c * {across}u + bj + {b}u]; ")),
        pairs()
            .map(|(a, b)| accumulate(&format!("m{a}{b}"), "+=", &format!("v{a}"), &format!("u{b}")))
            .collect::<String>()
    );
    // Written out: with a loop around them, even of one turn, everything was slower on Vulkan.
    for b in 0..blocks {
        put!(s, "{{ idx k = PARAM(10) + {}u; {}{}", b * BLOCK, block("b0"), fetch("b0", 0));
        for i in 0..BLOCK / part {
            let (now, then) = (format!("b{i}"), format!("b{}", i + 1));
            s += &share(&now);
            if i + 1 < BLOCK / part {
                s += &block(&then);
                s += &fetch(&then, (i + 1) * part);
            }
            s += &multiply;
        }
        put!(s, "}}");
    }
    for (a, b) in pairs() {
        put!(
            s,
            "if (j0 + bj + {b}u < ends) {{ idx row = i0 + (bi + {a}u) * 4u; idx to = row * stride + j0 + bj + {b}u; {}}}",
            four(|q| format!("if (row + {q}u < PARAM(5)) {{ w[to + {q}u * stride] -= m{a}{b}{q}; }} "))
        );
    }
    s
}

/// [`tile`] for groups without a panel.
fn large(blocks: usize) -> Source {
    Source {
        items: 256,
        shared: vec![("x", true, 512), ("y", true, 512)],
        buffers: BUFFERS,
        atomic: false,
        swapped: false,
        body: tile(256, Tile { blocks, side: 2 }),
    }
}

/// What a panel takes from the columns of the block after it: a row for each item. Parameters: `n,
/// stride, k, m` as in the panel.
fn others(width: usize) -> Source {
    let v = width / 4;
    let cols = (BLOCK - width) / 4;
    let size = cols * width;
    let mut s = String::new();
    put!(
        s,
        "idx n = PARAM(0); idx stride = PARAM(1); idx k = PARAM(2); idx m = PARAM(3);"
    );
    put!(
        s,
        "idx first = (k + m) / 4u + {v}u; idx ends = (n + 3u) / 4u; if (ends > k / 4u + {0}u) {{ ends = k / 4u + {0}u; }}",
        BLOCK / 4
    );
    put!(
        s,
        "if (lane < {size}u && first + lane / {width}u < ends) {{ u[lane] = w[(k + chosen[k + m + lane % {width}u]) * stride + first + lane / {width}u]; }}"
    );
    put!(
        s,
        "idx q = k + team * 256u + lane; bool waits = false; if (q < n) {{ waits = origin[q] == 0u; }}\nWAIT;"
    );
    put!(s, "if (waits) {{ idx at = q * stride + first;");
    (0..v).for_each(|c| put!(s, "float4 l{c} = w[at - {}u];", v - c));
    for c in 0..cols {
        let terms: String = (0..width)
            .map(|i| format!(" a -= l{}.{} * u[{}];", i / 4, AXES[i % 4], c * width + i))
            .collect();
        put!(
            s,
            "if (first + {c}u < ends) {{ float4 a = w[at + {c}u];{terms} w[at + {c}u] = a; }}"
        );
    }
    put!(s, "}}");
    Source {
        items: 256,
        shared: vec![("u", true, size)],
        buffers: BUFFERS,
        atomic: false,
        swapped: false,
        body: s,
    }
}

/// `l^-1` and `u^-1` of a block in `t`, by blocks of 4 x 4, one of each for an item. `x` and `xu`
/// have the rows of the inverses that are ready, and `y` and `yu` the columns of the triangles that
/// multiply them. It also writes the moves of the rows for [`rows`].
fn inverses() -> Source {
    let mut s = String::new();
    put!(
        s,
        "idx n = PARAM(0); idx stride = PARAM(1); idx k = PARAM(2); idx nb = SELECT(64u, n - k, n - k < 64u);"
    );
    put!(
        s,
        "idx bi = lane / 16u; idx bj = lane % 16u; idx r0 = bi * 4u; idx col = k / 4u + bj;"
    );
    // For the groups of `back`.
    put!(
        s,
        "idx blocks = (n + 63u) / 64u; if (k == 0u && lane < blocks + 2u) {{ chosen[n + blocks * 128u + lane] = 0u; }}"
    );
    // l and u in one.
    put!(s, "{}", block("m"));
    for r in 0..4 {
        put!(
            s,
            "if (r0 + {r}u < nb && bj * 4u < nb) {{ m{r} = w[(k + chosen[k + r0 + {r}u]) * stride + col]; }}"
        );
    }
    put!(s, "{}{}if (bi == bj) {{", block("v"), block("z"));
    // A block that is not full goes on as an identity.
    for (r, axis) in AXES.iter().enumerate() {
        put!(s, "if (r0 + {r}u >= nb) {{ m{r}.{axis} = 1.0f; }}");
        put!(
            s,
            "float d{r} = m{r}.{axis}; float over{r} = SELECT(0.0f, 1.0f / SELECT(1.0f, d{r}, d{r} != 0.0f), d{r} != 0.0f);"
        );
    }
    let one = |q: usize| {
        (0..4)
            .map(|c| if c == q { "1.0f" } else { "0.0f" })
            .collect::<Vec<_>>()
            .join(", ")
    };
    for r in 0..4 {
        let before: String = (0..r)
            .map(|j| format!(" - m{r}.{} * v{j}", AXES[j]))
            .collect();
        put!(s, "v{r} = FLOAT4({}){before};", one(r));
    }
    for r in (0..4).rev() {
        let after: String = (r + 1..4)
            .map(|j| format!(" - m{r}.{} * z{j}", AXES[j]))
            .collect();
        put!(s, "z{r} = (FLOAT4({}){after}) * over{r};", one(r));
    }
    put!(
        s,
        "{}{}}}",
        store("low", "bi * 4u", "1u", "v"),
        store("high", "bi * 4u", "1u", "z")
    );
    put!(
        s,
        "{}{}{}",
        block("c"),
        four(|q| format!("c{q} = m{q}; ")),
        transpose("c")
    );
    s += "if (lane < 2u) { PUT(&taken[lane], 0u); PUT(&far[lane], 0u); }
if (lane < 64u) { picked[lane] = 0xffffffffu; if (lane < nb) { picked[lane] = chosen[k + lane]; } }
WAIT;
if (lane < nb) {
idx r = picked[lane];
if (r < nb) { ATOMIC_OR(&taken[r / 32u], 1u << (r & 31u)); } else { ATOMIC_OR(&far[lane / 32u], 1u << (lane & 31u)); }
}
WAIT;
if (lane < 64u) {
idx f0 = PEEK(&far[0]); idx f1 = PEEK(&far[1]); idx to = 0xffffffffu; idx at = 0u;
if (lane < nb && ((SELECT(f1, f0, lane < 32u) >> (lane & 31u)) & 1u) == 1u) {
to = picked[lane];
idx below = (1u << (lane & 31u)) - 1u;
idx skip = SELECT(POPCOUNT(f0) + POPCOUNT(f1 & below), POPCOUNT(f0 & below), lane < 32u);
idx spare = ~PEEK(&taken[0]);
idx some = POPCOUNT(spare);
if (skip >= some) { skip -= some; spare = ~PEEK(&taken[1]); at = 32u; }
for (; skip > 0u; skip--) { spare &= spare - 1u; }
at += LOWEST(spare);
}
idx base = n + k * 2u;
chosen[base + lane] = to; chosen[base + 64u + lane] = at;
}
bool lower = bi > bj; bool upper = bi < bj;
";
    put!(
        s,
        "{}",
        four(|q| format!(
            "float4 i{q} = SELECT(high[bi * 4u + {q}u], low[bi * 4u + {q}u], lower); "
        ))
    );
    put!(
        s,
        "for (idx step = 0u; step < 16u; step++) {{\nidx odd = step % 2u * 64u; idx c = step; idx d = 15u - step;"
    );
    put!(
        s,
        "if (lower && bi == c || upper && bi == d) {{ {}{}}}",
        four(|q| format!(
            "float4 n{q} = {}; ",
            four(|r| format!("{}i{q}.{} * v{r}", if r > 0 { " + " } else { "" }, AXES[r]))
        )),
        four(|q| format!("v{q} = n{q}; "))
    );
    for (condition, to, at, from) in [
        ("bi == c && bj <= c", "x", "bj", "v"),
        ("bi == d && bj > d", "xu", "bj", "v"),
        ("bi == d && bj == d", "xu", "bj", "z"),
        ("lower && bj == c", "y", "bi", "c"),
        ("upper && bj == d", "yu", "bi", "c"),
    ] {
        put!(
            s,
            "if ({condition}) {{ {}}}",
            store(to, &format!("odd + {at}"), "16u", from)
        );
    }
    put!(s, "WAIT;");
    for (condition, y, x) in [
        ("lower && bi > c && bj <= c", "y", "x"),
        ("upper && bi < d && bj >= d", "yu", "xu"),
    ] {
        put!(
            s,
            "if ({condition}) {{ for (idx q = odd; q < odd + 64u; q += 16u) {{ float4 a = {y}[q + bi]; float4 b = {x}[q + bj]; {}}} }}",
            accumulate("v", "-=", "a", "b")
        );
    }
    put!(s, "}}\nidx place = k / 64u * 2048u + r0 * 16u + bj;");
    for r in 0..4 {
        put!(
            s,
            "t[place + {}u] = SELECT(v{r}, ZERO4, upper); t[place + {}u] = SELECT(SELECT(v{r}, z{r}, bi == bj), ZERO4, lower);",
            r * 16,
            r * 16 + 1024
        );
    }
    let shared = vec![
        ("low", true, 64),
        ("high", true, 64),
        ("x", true, 128),
        ("y", true, 128),
        ("xu", true, 128),
        ("yu", true, 128),
        ("picked", false, 64),
        ("taken", false, 2),
        ("far", false, 2),
    ];
    Source {
        items: 256,
        shared,
        buffers: BUFFERS,
        atomic: false,
        swapped: false,
        body: s,
    }
}

/// 32 columns for each group: moves their rows and multiplies those of the block by one of its
/// inverses. Parameters 4 to 7: the first column / 32, the first one to multiply, the first one whose
/// rows stay, and 1 for `u^-1` without moves.
fn rows() -> Source {
    let mut s = String::from(
        "idx n = PARAM(0); idx stride = PARAM(1); idx k = PARAM(2); idx nb = SELECT(64u, n - k, n - k < 64u);
idx col = (PARAM(4) + team) * 32u;
bool solved = col >= PARAM(5);
bool moves = PARAM(7) == 0u && col < PARAM(6);
idx to = k + lane; idx at = to; bool valid = lane < nb;
if (lane >= 64u) {
valid = false;
if (moves && lane < 128u) {
idx place = n + k * 2u + lane - 64u;
to = chosen[place];
valid = to != 0xffffffffu;
if (valid) { to += k; at = k + chosen[place + 64u]; }
}
} else if (moves && valid) { at = k + chosen[to]; }
at = at * stride + col / 4u;
to = to * stride + col / 4u;
",
    );
    let columns = |f: &dyn Fn(usize) -> String| (0..8).map(f).collect::<String>();
    put!(
        s,
        "{}",
        columns(&|c| format!(
            "float4 a{c} = ZERO4; if (valid && col / 4u + {c}u < stride) {{ a{c} = w[at + {c}u]; }}\n"
        ))
    );
    put!(
        s,
        "if (solved && lane < 64u) {{ {}}}",
        columns(&|c| format!("y[lane * 8u + {c}u] = a{c}; a{c} = ZERO4; "))
    );
    put!(s, "TOGETHER;\nWAIT;");
    put!(
        s,
        "if (solved && lane < 64u) {{ for (idx c = 0u; c < 16u; c++) {{ float4 l = t[(k / 64u * 128u + PARAM(7) * 64u + lane) * 16u + c]; idx o = c * 32u;"
    );
    put!(
        s,
        "{}}} }}",
        columns(&|c| format!(
            "a{c} += l.x * y[o + {c}u] + l.y * y[o + {}u] + l.z * y[o + {}u] + l.w * y[o + {}u];\n",
            c + 8,
            c + 16,
            c + 24
        ))
    );
    put!(
        s,
        "{}",
        columns(&|c| format!(
            "if (valid && col / 4u + {c}u < stride) {{ w[to + {c}u] = a{c}; }}\n"
        ))
    );
    Source {
        items: 256,
        shared: vec![("y", true, 512)],
        buffers: BUFFERS,
        atomic: false,
        swapped: false,
        body: s,
    }
}

/// The way back for up to four right sides, which are one vector for each row: a group for each block
/// of 64 rows, from the last one up, that subtracts the products with the solutions below as they
/// become ready. A group only waits for some that began before it. After the moves in `chosen` come
/// the blocks taken, whether somebody gave up, and which blocks are ready; [`inverses`] clears them.
/// Parameter 2: where the right sides are in a row.
fn back() -> Source {
    let mut s = String::from(
        "idx n = PARAM(0); idx stride = PARAM(1); idx first = PARAM(2); idx blocks = (n + 63u) / 64u; idx flags = n + blocks * 128u;
if (lane == 0u) { task[0] = ATOMIC_ADD(&state[flags], 1u); }
WAIT;
idx i = task[0];
WAIT;
if (i >= blocks) { return; }
i = blocks - 1u - i;
idx line = lane % 64u; idx part = lane / 64u; idx row = i * 64u + line; idx at = row * stride;
float4 sum = ZERO4;
for (idx j = blocks - 1u; j > i; j--) {
",
    );
    s += &wait_for("flags + 2u + j", "flags + 1u", "PUT(&state[0], 0xffffffffu); ");
    // Four vectors of a row of the matrix with the 16 values of the solution that they meet.
    let dot = |from: &str, sum: &str| {
        let mut s = String::new();
        for q in 0..4 {
            put!(s, "float4 f{q} = {from} + {q}u];");
        }
        for q in 0..4 {
            put!(
                s,
                "{sum} += {};",
                AXES.iter()
                    .enumerate()
                    .map(|(i, x)| format!("f{q}.{x} * x[part * 16u + {}u]", 4 * q + i))
                    .collect::<Vec<_>>()
                    .join(" + ")
            );
        }
        s
    };
    put!(
        s,
        "if (part == 0u) {{ idx below = j * 64u + line; float4 v = ZERO4; if (below < n) {{ v = w[below * stride + first]; }} x[line] = v; }}\nWAIT;"
    );
    put!(
        s,
        "if (row < n) {{ {}}}\nWAIT;\n}}",
        dot("w[at + j * 16u + part * 4u", "sum")
    );
    let add = "y[line] + y[line + 64u] + y[line + 128u] + y[line + 192u]";
    put!(s, "y[lane] = sum;\nWAIT;");
    put!(
        s,
        "if (part == 0u) {{ float4 v = ZERO4; if (row < n) {{ v = w[at + first]; }} x[line] = v - ({add}); }}\nWAIT;"
    );
    put!(
        s,
        "float4 part_of = ZERO4; if (row < n) {{ {}}}\ny[lane] = part_of;\nWAIT;",
        dot("t[(i * 128u + 64u + line) * 16u + part * 4u", "part_of")
    );
    put!(
        s,
        "if (part == 0u && row < n) {{ w[at + first] = {add}; }}\nTOGETHER;\nWAIT;\nif (lane == 0u) {{ FENCE; TELL(&state[flags + 2u + i], 1u); }}"
    );
    Source {
        items: 256,
        shared: vec![
            ("x", true, 64),
            ("y", true, 256),
            ("task", false, 1),
            ("good", false, 1),
        ],
        buffers: ["w", "t", "state", "none"],
        atomic: true,
        swapped: true,
        body: s,
    }
}

/// Tiles of 64 x 64 of `w[i, j] -= w[i, k..e] w[k..e, j]`. Parameters 4 to 8: rows from and to,
/// columns from and to, and tiles in a row.
fn product(blocks: usize) -> Source {
    let mut s = String::new();
    put!(
        s,
        "idx n = PARAM(0); idx stride = PARAM(1); idx k = PARAM(2); idx ends = (PARAM(7) + 3u) / 4u;"
    );
    put!(
        s,
        "idx i0 = PARAM(4) + team / PARAM(8) * 64u; idx j0 = (PARAM(6) + team % PARAM(8) * 64u) / 4u;"
    );
    put!(
        s,
        "idx bi = lane / 16u; idx bj = lane % 16u; idx e = lane % 16u; idx c4 = lane / 16u % 8u; idx to = c4 * 64u + e;\n{}",
        block("m")
    );
    put!(
        s,
        "for (idx part = 0u; part < {}u; part += 32u) {{\n{}",
        blocks * BLOCK,
        block("b")
    );
    put!(
        s,
        "if (lane < 128u) {{ idx r = i0 + e * 4u; idx at = r * stride + (k + part) / 4u + c4;"
    );
    put!(
        s,
        "{}{} {}}}",
        four(|q| format!("if (r + {q}u < PARAM(5)) {{ b{q} = w[at + {q}u * stride]; }}\n")),
        transpose("b"),
        store("x", "to", "16u", "b")
    );
    put!(
        s,
        "else {{ idx r = k + part + c4 * 4u; idx at = r * stride + j0 + e;"
    );
    put!(
        s,
        "if (j0 + e < ends) {{ {}}}\n{}}}\nWAIT;",
        four(|q| format!("if (r + {q}u < n) {{ b{q} = w[at + {q}u * stride]; }}\n")),
        store("y", "to", "16u", "b")
    );
    put!(
        s,
        "for (idx c = 0u; c < 512u; c += 16u) {{ float4 v = x[c + bi]; float4 u = y[c + bj]; {}}}\nWAIT;\n}}",
        accumulate("m", "+=", "v", "u")
    );
    put!(s, "idx r = i0 + bi * 4u; idx at = r * stride + j0 + bj;");
    put!(
        s,
        "if (j0 + bj < ends) {{ {}}}",
        four(|q| format!("if (r + {q}u < PARAM(5)) {{ w[at + {q}u * stride] -= m{q}; }} "))
    );
    Source {
        items: 256,
        shared: vec![("x", true, 512), ("y", true, 512)],
        buffers: BUFFERS,
        atomic: false,
        swapped: false,
        body: s,
    }
}

/// The reflectors of the columns `k..k + width`, over the rows from `k` on, with `per_item` rows for
/// each of `items` items. A reflector is `1 - tau [1; v] [1; v]^T`, as in LAPACK. One sum over the
/// rows gives the length of a column and its products with those after it. The sum goes through the
/// memory of the group: with subgroups it took almost twice as long on an RTX.
fn reflect(per_item: usize, width: usize, items: usize) -> Source {
    let v = width / 4;
    let shared = vec![
        ("up", true, 2 * v),
        ("sums", true, items * v),
        ("some", true, 16 * v),
        ("total", true, v),
    ];
    let mut s = String::new();
    put!(
        s,
        "idx n = PARAM(0); idx stride = PARAM(1); idx k = PARAM(2); idx left = n - k; idx ends = (n + 3u) / 4u; idx col = k / 4u;"
    );
    for r in 0..per_item {
        put!(
            s,
            "idx q{r} = lane + {}u; bool in{r} = q{r} < left;",
            r * items
        );
        (0..v).for_each(|c| put!(s, "float4 a{r}_{c} = ZERO4;"));
        put!(s, "if (in{r}) {{ idx at = (k + q{r}) * stride + col;");
        (0..v).for_each(|c| put!(s, "if (col + {c}u < ends) {{ a{r}_{c} = w[at + {c}u]; }}"));
        put!(s, "}}");
    }
    for c in 0..width {
        let (cv, x) = (c / 4, AXES[c % 4]);
        let side = c % 2;
        put!(s, "if ({c}u < left) {{");
        (cv..v).for_each(|i| put!(s, "float4 s{i} = ZERO4;"));
        for r in 0..per_item {
            put!(
                s,
                "if (q{r} > {c}u) {{ {}}}",
                (cv..v)
                    .map(|i| format!("s{i} += a{r}_{cv}.{x} * a{r}_{i}; "))
                    .collect::<String>()
            );
        }
        put!(
            s,
            "if (lane == {c}u) {{ {}}}",
            (cv..v)
                .map(|i| format!("up[{}] = a0_{i}; ", side * v + i))
                .collect::<String>()
        );
        let each = items / 16;
        put!(
            s,
            "{}\nWAIT;",
            (cv..v)
                .map(|i| format!("sums[lane * {v}u + {i}u] = s{i}; "))
                .collect::<String>()
        );
        put!(
            s,
            "if (lane < {}u) {{ float4 sum = ZERO4; for (idx i = 0u; i < {each}u; i++) {{ sum += sums[(lane / {v}u * {each}u + i) * {v}u + lane % {v}u]; }} some[lane] = sum; }}\nWAIT;",
            16 * v
        );
        put!(
            s,
            "if (lane < {v}u) {{ float4 sum = ZERO4; for (idx i = 0u; i < 16u; i++) {{ sum += some[i * {v}u + lane]; }} total[lane] = sum; }}\nWAIT;"
        );
        (cv..v).for_each(|i| put!(s, "s{i} = total[{i}];"));
        (cv..v).for_each(|i| put!(s, "float4 u{i} = up[{}];", side * v + i));
        put!(
            s,
            "float alpha = u{cv}.{x}; float below = s{cv}.{x}; bool some_below = below > 0.0f;"
        );
        put!(
            s,
            "float size = SQRT(alpha * alpha + below); float beta = SELECT(alpha, SELECT(size, -size, alpha >= 0.0f), some_below);"
        );
        put!(
            s,
            "float over = SELECT(0.0f, 1.0f / (alpha - beta), some_below); float tau = SELECT(0.0f, (beta - alpha) / beta, some_below);"
        );
        // NaN is not above 0, and has to stay.
        put!(s, "if (!(below >= 0.0f)) {{ beta = below; }}");
        put!(s, "if (lane == 0u) {{ origin[k + {c}u] = AS_BITS(tau); }}");
        (cv..v).for_each(|i| put!(s, "s{i} = tau * (u{i} + over * s{i});"));
        for r in 0..per_item {
            put!(
                s,
                "if (q{r} >= {c}u) {{ float f = SELECT(a{r}_{cv}.{x} * over, 1.0f, q{r} == {c}u);"
            );
            for axis in &AXES[c % 4 + 1..] {
                put!(s, "a{r}_{cv}.{axis} -= f * s{cv}.{axis};");
            }
            (cv + 1..v).for_each(|i| put!(s, "a{r}_{i} -= f * s{i};"));
            put!(s, "a{r}_{cv}.{x} = SELECT(f, beta, q{r} == {c}u); }}");
        }
        put!(s, "}}");
    }
    for r in 0..per_item {
        put!(s, "if (in{r}) {{ idx at = (k + q{r}) * stride + col;");
        (0..v).for_each(|c| put!(s, "if (col + {c}u < ends) {{ w[at + {c}u] = a{r}_{c}; }}"));
        put!(s, "}}");
    }
    Source {
        items,
        shared,
        buffers: BUFFERS,
        atomic: false,
        swapped: false,
        body: s,
    }
}

/// Changes four values of `v`, of row `row` and the columns from `col` on (both counted from the
/// first reflector), for what the reflectors have there: ones on the diagonal and nothing above.
fn unit(v: &str, row: &str, col: &str) -> String {
    let one = |e: usize| {
        format!(
            "SELECT(SELECT(0.0f, 1.0f, {row} == {col} + {e}u), {v}.{}, {row} > {col} + {e}u)",
            AXES[e]
        )
    };
    format!(
        "{v} = FLOAT4({}, {}, {}, {});",
        one(0),
        one(1),
        one(2),
        one(3)
    )
}

/// `v^T x` over [`STRETCH`] rows, for 64 columns of `x` and one or two blocks of reflectors.
/// Parameters from 2 on: first reflector `k`, how many, columns of `x` from and to, tiles of 64 of
/// them and where the results go, one block after the other. Columns of `x` that are reflectors
/// count as such.
fn gather(blocks: usize) -> Source {
    let mut s = String::from(
        "idx n = PARAM(0); idx stride = PARAM(1); idx k = PARAM(2); idx width = PARAM(3); idx ends = (PARAM(5) + 3u) / 4u;
idx tile = team % PARAM(6); idx part = team / PARAM(6); idx top = part * 256u;
idx bi = lane / 16u; idx bj = lane % 16u; idx x0 = PARAM(4) + tile * 64u;
",
    );
    let names = &["m", "h"][..blocks];
    names.iter().for_each(|m| put!(s, "{}", block(m)));
    put!(
        s,
        "for (idx base = 0u; base < 256u; base += 32u) {{ if (k + top + base < n) {{"
    );
    // Rows of both sides, two of each for an item.
    put!(
        s,
        "for (idx i = 0u; i < 2u; i++) {{ idx r = lane / 16u + i * 16u; idx row = top + base + r; idx at = (k + row) * stride;"
    );
    put!(s, "float4 f = ZERO4; idx c = bj * 4u;");
    for b in 0..blocks {
        put!(
            s,
            "float4 e{b} = ZERO4; idx c{b} = c + {}u; if (k + row < n && c{b} < width) {{ e{b} = w[at + (k + c{b}) / 4u]; if (row < width) {{ {} }} }}",
            b * BLOCK,
            unit(&format!("e{b}"), "row", &format!("c{b}"))
        );
        put!(s, "x[{}u + r * 16u + bj] = e{b};", b * 512);
    }
    put!(
        s,
        "if (k + row < n && x0 / 4u + bj < ends) {{ f = w[at + x0 / 4u + bj]; if (x0 + c < k + width && row < width) {{ idx xc = x0 + c - k; {} }} }}",
        unit("f", "row", "xc")
    );
    put!(s, "y[r * 16u + bj] = f; }}\nWAIT;");
    let products: String = (names.iter().enumerate())
        .map(|(b, m)| {
            format!(
                "{{ float4 v = x[{}u + c + bi]; {}}} ",
                b * 512,
                accumulate(m, "+=", "v", "u")
            )
        })
        .collect();
    put!(
        s,
        "for (idx c = 0u; c < 512u; c += 16u) {{ float4 u = y[c + bj]; {products}}}\nWAIT;\n}} }}"
    );
    put!(
        s,
        "idx to = (PARAM(7) + team * {blocks}u) * 1024u + bi * 64u + bj;"
    );
    for (b, m) in names.iter().enumerate() {
        put!(
            s,
            "{}",
            store("t", &format!("to + {}u", b * 1024), "16u", m)
        );
    }
    Source {
        items: 256,
        shared: vec![("x", true, 512 * blocks), ("y", true, 512)],
        buffers: BUFFERS,
        atomic: false,
        swapped: false,
        body: s,
    }
}

/// As [`gather`] for a panel and the columns of its block. The items share out the rows of the group
/// by fours, since here there are few groups and the sums are what takes time.
fn gather_few() -> Source {
    let mut s = String::from(
        "idx n = PARAM(0); idx stride = PARAM(1); idx k = PARAM(2); idx width = PARAM(3); idx ends = (PARAM(5) + 3u) / 4u;
idx top = team * 256u; idx e = lane / 64u; idx bi = lane / 16u % 4u; idx bj = lane % 16u;
",
    );
    put!(s, "{}", block("m"));
    // Eight rows of each of the four parts at a time: r is the row in `y`.
    put!(s, "for (idx base = 0u; base < 64u; base += 8u) {{");
    put!(
        s,
        "for (idx i = 0u; i < 2u; i++) {{ idx r = lane / 16u + i * 16u; idx row = top + r / 8u * 64u + base + r % 8u; idx at = (k + row) * stride + k / 4u + bj;"
    );
    put!(
        s,
        "float4 f = ZERO4; if (k + row < n && k / 4u + bj < ends) {{ f = w[at]; if (row < width && bj * 4u < width) {{ idx c = bj * 4u; {} }} }}",
        unit("f", "row", "c")
    );
    put!(s, "y[r * 16u + bj] = f; }}\nWAIT;");
    put!(
        s,
        "for (idx c = e * 128u; c < e * 128u + 128u; c += 16u) {{ float4 v = y[c + bi]; float4 u = y[c + bj]; {}}}\nWAIT;\n}}",
        accumulate("m", "+=", "v", "u")
    );
    put!(
        s,
        "{}WAIT;",
        store("y", "e * 256u + bi * 64u + bj", "16u", "m")
    );
    put!(
        s,
        "if (e == 0u) {{ idx to = (PARAM(7) + team) * 1024u + bi * 64u + bj; {}}}",
        four(|q| format!(
            "t[to + {0}u] = y[bi * 64u + bj + {0}u] + y[bi * 64u + bj + {1}u] + y[bi * 64u + bj + {2}u] + y[bi * 64u + bj + {3}u]; ",
            16 * q,
            16 * q + 256,
            16 * q + 512,
            16 * q + 768
        ))
    );
    Source {
        items: 256,
        shared: vec![("y", true, 1024)],
        buffers: BUFFERS,
        atomic: false,
        swapped: false,
        body: s,
    }
}

/// `t^T v^T x` for a panel, from the sums of [`gather_few`]. The inverse of `t^T` has `v^T v` below
/// its diagonal and `1 / tau` on it, so an item solves for four columns. Parameters from 2 on: `k`,
/// stretches, where they are, and where the result goes.
fn solve(width: usize) -> Source {
    let mut s = String::from(
        "idx n = PARAM(0); idx k = PARAM(2); idx row = lane / 16u; idx bj = lane % 16u; float4 sum = ZERO4;
",
    );
    put!(
        s,
        "if (row < {width}u) {{ for (idx i = 0u; i < PARAM(3); i++) {{ sum += t[(PARAM(4) + i) * 1024u + lane]; }} y[lane] = sum; }}\nWAIT;"
    );
    put!(s, "if (lane < 16u) {{");
    for i in 0..width {
        let before: String = (0..i)
            .map(|j| format!(" - y[{}].{} * b{j}", j * 16 + i / 4, AXES[i % 4]))
            .collect();
        put!(
            s,
            "float tau{i} = 0.0f; if (k + {i}u < n) {{ tau{i} = AS_FLOAT(origin[k + {i}u]); }} float4 b{i} = tau{i} * (y[{}u + lane]{before});",
            i * 16
        );
    }
    // The panel itself is done.
    put!(s, "idx to = PARAM(5) * 1024u + lane;");
    for i in 0..width {
        put!(
            s,
            "t[to + {}u] = SELECT(b{i}, ZERO4, lane < {}u);",
            i * 16,
            width / 4
        );
    }
    put!(s, "}}");
    Source {
        items: 256,
        shared: vec![("y", true, 256)],
        buffers: BUFFERS,
        atomic: false,
        swapped: false,
        body: s,
    }
}

/// `t` of some reflectors, from `v^T v` in the first tile of [`gather`]: the inverse of its upper
/// triangle with `1 / tau` on the diagonal. Parameters from 2 on: `k`, how many, where `t` goes,
/// stretches, tiles and where they are.
fn triangle() -> Source {
    let mut s = String::from(
        "idx n = PARAM(0); idx k = PARAM(2); idx width = PARAM(3); idx bi = lane / 16u; idx bj = lane % 16u;
bool some = bi <= bj && bj * 4u < width;
",
    );
    put!(s, "{}{}", block("m"), block("z"));
    put!(
        s,
        "if (some) {{ for (idx i = 0u; i < PARAM(5); i++) {{ idx at = (PARAM(7) + i * PARAM(6)) * 1024u + bi * 64u + bj; {}}} }}",
        four(|q| format!("m{q} += t[at + {}u]; ", 16 * q))
    );
    for r in 0..4 {
        put!(
            s,
            "float tau{r} = 0.0f; if (bi * 4u + {r}u < width && k + bi * 4u + {r}u < n) {{ tau{r} = AS_FLOAT(origin[k + bi * 4u + {r}u]); }}"
        );
    }
    put!(s, "if (bi == bj) {{");
    for r in (0..4).rev() {
        let one = (0..4)
            .map(|c| if c == r { "1.0f" } else { "0.0f" })
            .collect::<Vec<_>>()
            .join(", ");
        let after: String = (r + 1..4)
            .map(|j| format!(" - m{r}.{} * z{j}", AXES[j]))
            .collect();
        put!(s, "z{r} = tau{r} * (FLOAT4({one}){after});");
    }
    put!(s, "{}}}", store("own", "bi * 4u", "1u", "z"));
    put!(
        s,
        "{}{}{}WAIT;",
        block("c"),
        four(|q| format!("c{q} = m{q}; ")),
        transpose("c")
    );
    // Rows from the last to the first: z = own (0 - m z of the rows below).
    put!(s, "{}", block("v"));
    put!(
        s,
        "for (idx step = 0u; step < 16u; step++) {{ idx odd = step % 2u * 64u; idx d = 15u - step;"
    );
    put!(
        s,
        "if (bi == d && bj > d) {{ {}{}}}",
        four(|q| format!("float4 i{q} = own[bi * 4u + {q}u]; ")),
        four(|q| format!(
            "z{q} = {}; ",
            four(|r| format!("{}i{q}.{} * v{r}", if r > 0 { " + " } else { "" }, AXES[r]))
        ))
    );
    put!(
        s,
        "if (bi == d && bj >= d) {{ {}}}",
        store("x", "odd + bj", "16u", "z")
    );
    put!(
        s,
        "if (bi < d && bj == d) {{ {}}}\nWAIT;",
        store("y", "odd + bi", "16u", "c")
    );
    put!(
        s,
        "if (bi < d && bj >= d) {{ for (idx q = odd; q < odd + 64u; q += 16u) {{ float4 a = y[q + bi]; float4 b = x[q + bj]; {}}} }}\n}}",
        accumulate("v", "-=", "a", "b")
    );
    put!(
        s,
        "idx to = PARAM(4) * 1024u + bi * 64u + bj; {}",
        store("t", "to", "16u", "z")
    );
    Source {
        items: 256,
        shared: vec![("own", true, 64), ("x", true, 128), ("y", true, 128)],
        buffers: BUFFERS,
        atomic: false,
        swapped: false,
        body: s,
    }
}

/// `t^T v^T x` for 64 columns, or `t v^T x`. Parameters from 2 on: `k`, reflectors, where `t` is,
/// stretches, tiles, where they are, where the result goes, columns to leave out at the beginning,
/// and 1 for `t` as it is.
fn weigh() -> Source {
    let mut s = String::from("idx width = PARAM(3); idx bi = lane / 16u; idx bj = lane % 16u;\n");
    // Four rows of 16 vectors for every 64 items.
    put!(s, "{}{}{}", block("m"), block("g"), block("b"));
    put!(
        s,
        "for (idx i = 0u; i < PARAM(5); i++) {{ idx at = (PARAM(7) + i * PARAM(6) + team) * 1024u + bi * 64u + bj; {}}}",
        four(|q| format!("g{q} += t[at + {}u]; ", 16 * q))
    );
    put!(s, "{}", store("y", "bi * 64u + bj", "16u", "g"));
    // x[c * 16 + r / 4] has four rows r of the factor in column c.
    put!(
        s,
        "if (PARAM(10) == 0u) {{ idx at = PARAM(4) * 1024u + bi * 64u + bj; {}{}}}",
        four(|q| format!("b{q} = t[at + {}u]; ", 16 * q)),
        store("x", "bi * 64u + bj", "16u", "b")
    );
    put!(
        s,
        "else {{ idx at = PARAM(4) * 1024u + bj * 64u + bi; {}{} {}}}\nWAIT;",
        four(|q| format!("b{q} = t[at + {}u]; ", 16 * q)),
        transpose("b"),
        store("x", "bi * 64u + bj", "16u", "b")
    );
    put!(
        s,
        "for (idx c = 0u; c < width; c++) {{ float4 v = x[c * 16u + bi]; float4 u = y[c * 16u + bj]; {}}}",
        accumulate("m", "+=", "v", "u")
    );
    put!(
        s,
        "if (team * 64u + bj * 4u < PARAM(9)) {{ {}}}",
        four(|q| format!("m{q} = ZERO4; "))
    );
    put!(
        s,
        "idx to = (PARAM(8) + team) * 1024u + bi * 64u + bj; {}",
        store("t", "to", "16u", "m")
    );
    Source {
        items: 256,
        shared: vec![("x", true, 1024), ("y", true, 1024)],
        buffers: BUFFERS,
        atomic: false,
        swapped: false,
        body: s,
    }
}

/// Loads the factor at `slot` of `t` into `x`, where `x[c * 16 + r / 4]` has four of its rows in
/// column `c`: those of its transpose, or its own.
fn factor_rows(slot: &str, own: bool) -> String {
    let at = if own {
        "bj * 64u + bi"
    } else {
        "bi * 64u + bj"
    };
    format!(
        "{{ idx at = ({slot}) * 1024u + {at}; {}{}{} {}}}",
        block("b"),
        four(|q| format!("b{q} = t[at + {}u]; ", 16 * q)),
        if own { transpose("b") } else { String::new() },
        store("x", "bi * 64u + bj", "16u", "b")
    )
}

/// What is above the diagonal of the triangle of two blocks of reflectors, `-t1 (v1^T v2) t2`.
/// Parameters from 3 on: where `t1` is, with `t2` after it, where the result goes, stretches, how
/// far apart they are and where `v1^T v2` is in the first one.
fn join() -> Source {
    let mut s = String::from("idx bi = lane / 16u; idx bj = lane % 16u;\n");
    put!(s, "{}{}{}", block("m"), block("g"), block("h"));
    put!(
        s,
        "for (idx i = 0u; i < PARAM(5); i++) {{ idx at = (PARAM(7) + i * PARAM(6)) * 1024u + bi * 64u + bj; {}}}",
        four(|q| format!("g{q} += t[at + {}u]; ", 16 * q))
    );
    put!(s, "{}", store("y", "bi * 64u + bj", "16u", "g"));
    put!(s, "{}\nWAIT;", factor_rows("PARAM(3)", true));
    let product = |m: &str, op: &str| {
        format!(
            "for (idx c = 0u; c < 64u; c++) {{ float4 v = x[c * 16u + bi]; float4 u = y[c * 16u + bj]; {}}}\nWAIT;",
            accumulate(m, op, "v", "u")
        )
    };
    put!(s, "{}", product("h", "+="));
    put!(
        s,
        "{} {}",
        transpose("h"),
        store("x", "bj * 64u + bi", "16u", "h")
    );
    put!(
        s,
        "{{ idx at = (PARAM(3) + 1u) * 1024u + bi * 64u + bj; {}}}\nWAIT;",
        four(|q| format!("y[bi * 64u + bj + {0}u] = t[at + {0}u]; ", 16 * q))
    );
    put!(s, "{}", product("m", "-="));
    put!(
        s,
        "idx to = PARAM(4) * 1024u + bi * 64u + bj; {}",
        store("t", "to", "16u", "m")
    );
    Source {
        items: 256,
        shared: vec![("x", true, 1024), ("y", true, 1024)],
        buffers: BUFFERS,
        atomic: false,
        swapped: false,
        body: s,
    }
}

/// As [`weigh`] for two blocks of reflectors: `[t1 t12; 0 t2]`, or its transpose, times the sums.
/// Parameters from 3 on: where `t1` is, with `t2` after it, where `t12` is, stretches, how far apart
/// they are, where they are, and where the results go.
fn weigh_two(back: bool) -> Source {
    let mut s = String::from("idx bi = lane / 16u; idx bj = lane % 16u;\n");
    put!(s, "{}{}", block("m"), block("h"));
    let sums = |b: usize| {
        format!(
            "{{ {}for (idx i = 0u; i < PARAM(5); i++) {{ idx at = (PARAM(7) + i * PARAM(6) + team * 2u + {b}u) * 1024u + bi * 64u + bj; {}}} {}}}",
            block("g"),
            four(|q| format!("g{q} += t[at + {}u]; ", 16 * q)),
            store("y", "bi * 64u + bj", "16u", "g")
        )
    };
    // Which sums, by which factor, and which result they are part of.
    let middle = if back { (1, "m") } else { (0, "h") };
    let mut loaded = 2;
    for (b, slot, to) in [
        (0, "PARAM(3)", "m"),
        (middle.0, "PARAM(4)", middle.1),
        (1, "PARAM(3) + 1u", "h"),
    ] {
        if loaded != b {
            put!(s, "{}", sums(b));
            loaded = b;
        }
        put!(s, "{}\nWAIT;", factor_rows(slot, back));
        put!(
            s,
            "for (idx c = 0u; c < 64u; c++) {{ float4 v = x[c * 16u + bi]; float4 u = y[c * 16u + bj]; {}}}\nWAIT;",
            accumulate(to, "+=", "v", "u")
        );
    }
    put!(
        s,
        "idx to = (PARAM(8) + team * 2u) * 1024u + bi * 64u + bj; {}{}",
        store("t", "to", "16u", "m"),
        store("t", "to + 1024u", "16u", "h")
    );
    Source {
        items: 256,
        shared: vec![("x", true, 1024), ("y", true, 1024)],
        buffers: BUFFERS,
        atomic: false,
        swapped: false,
        body: s,
    }
}

/// `x -= v y` for the `y` of [`weigh`], by tiles of 64 x 64. Parameters from 2 on: `k`, reflectors,
/// columns from and to, tiles in a row, where `y` is, and for how many blocks of reflectors.
fn subtract() -> Source {
    let mut s = String::from(
        "idx n = PARAM(0); idx stride = PARAM(1); idx k = PARAM(2); idx width = PARAM(3); idx ends = (PARAM(5) + 3u) / 4u;
idx tile = team % PARAM(6); idx top = team / PARAM(6) * 64u; idx j0 = PARAM(4) / 4u + tile * 16u;
idx bi = lane / 16u; idx bj = lane % 16u;
",
    );
    put!(s, "{}", block("m"));
    put!(s, "for (idx part = 0u; part < width; part += 32u) {{");
    // Blocks of 4 x 4 of the reflectors: rows by 16, columns by 8.
    put!(
        s,
        "if (lane < 128u) {{ idx c = part + lane / 16u * 4u; idx r = top + bj * 4u; {}",
        block("b")
    );
    put!(
        s,
        "if (c < width) {{ {}}}",
        four(|q| format!(
            "if (k + r + {q}u < n) {{ b{q} = w[(k + r + {q}u) * stride + (k + c) / 4u]; if (r + {q}u < width) {{ idx rr = r + {q}u; {} }} }}\n",
            unit(&format!("b{q}"), "rr", "c")
        ))
    );
    put!(
        s,
        "{} {}}}",
        transpose("b"),
        store("x", "lane / 16u * 64u + bj", "16u", "b")
    );
    put!(
        s,
        "idx at = (PARAM(7) + tile * PARAM(8)) * 1024u + part * 16u + lane; y[lane] = t[at]; y[lane + 256u] = t[at + 256u];\nWAIT;"
    );
    put!(
        s,
        "for (idx c = 0u; c < 32u; c++) {{ if (part + c < width) {{ float4 v = x[c * 16u + bi]; float4 u = y[c * 16u + bj]; {}}} }}\nWAIT;\n}}",
        accumulate("m", "+=", "v", "u")
    );
    put!(
        s,
        "idx row = k + top + bi * 4u; idx to = row * stride + j0 + bj;"
    );
    put!(
        s,
        "if (j0 + bj < ends) {{ {}}}",
        four(|q| format!("if (row + {q}u < n) {{ w[to + {q}u * stride] -= m{q}; }} "))
    );
    Source {
        items: 256,
        shared: vec![("x", true, 512), ("y", true, 512)],
        buffers: BUFFERS,
        atomic: false,
        swapped: false,
        body: s,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// [`tile`] reads whole blocks. With the last one, which may have fewer rows, it read past the
    /// end of the matrix: 0 times what was there, and so NaN now and then.
    #[test]
    fn large_tiles_only_read_whole_blocks() {
        let mut seen = 0;
        for n in [1088, 1100, 2049, 2112, 2113, 3000, 4096, 4099] {
            for right in [Right::None, Right::Columns(1), Right::Columns(2000), Right::Identity] {
                for step in steps(n, right, 256) {
                    let blocks = match step.kernel {
                        Kernel::Large(blocks) => blocks,
                        Kernel::Panel(_, _, _, Tile { blocks, .. }) if step.groups > 1 => blocks,
                        _ => continue,
                    };
                    assert!(step.params[10] + blocks * BLOCK <= n, "order {n}");
                    seen += 1;
                }
            }
        }
        assert!(seen > 0);
    }
}
