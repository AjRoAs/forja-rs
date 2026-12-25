//! Cholesky and LU of one large matrix, in the memory of the GPU from beginning to end.
//!
//! Cholesky is one dispatch (`cholesky.wgsl`). Each group makes a tile of 64 x 64 and waits for the
//! tiles that it needs, as cuSOLVER's groups do. No API promises that a group goes on while others
//! wait, so the wait has an end: then the diagonal is left with zeros and the host does the work.
//!
//! LU has a pivot to find in every column, over all the rows left, and that is for a single group.
//! The matrix goes by blocks of [`BLOCK`] columns, and each block is:
//!
//! 1. Panels of 16 columns or fewer ([`panel`]), whose rows are in the registers of one group. Rows do
//!    not move: `origin` says which ones are pivots already. After each panel, [`others`] brings the
//!    other columns of the block up to date in many groups.
//! 2. The inverses of both triangles of the block, and which rows have to move ([`inverses`]).
//! 3. Those moves in all columns, and the rows of `u` to the right ([`rows`]).
//! 4. The products for the columns of the next block ([`product`]). Those of the columns after it
//!    run next to the panels of that block, which leave the rest of the GPU idle.
//!
//! Right sides are more columns of the same matrix, so only the way back is left at the end.

use super::*;
use std::fmt::Write;

/// How the names of these shaders begin: as those of [`order::ORDER`], they need no cleared memory.
pub(super) const FACTOR: &str = "factor_";
pub const BLOCK: usize = 64;
/// Bytes of memory that a group shares in the largest shader.
const MEMORY: u32 = 34 << 10;
/// Items of a group with a panel.
const TALL: usize = 512;
/// The most rows of a panel: 16 for each item.
pub const MOST_ROWS: usize = 16 * TALL;
/// The most rows that a Cholesky takes, with a group for each tile.
pub const MOST_TILED: usize = 300 * BLOCK;
/// Bytes between the parameters of two steps, which is a multiple of what any device asks for.
const SPACING: usize = 256;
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

/// The shader, its parameters and how many groups run it.
struct Step {
    kernel: Kernel,
    params: Vec<usize>,
    groups: usize,
}

#[derive(Clone, Copy)]
enum Kernel {
    Cholesky,
    /// Rows for each item, and columns.
    Panel(usize, usize),
    /// Columns of the panel.
    Others(usize),
    Inverses,
    Rows,
    Product,
}

impl Kernel {
    fn name(self) -> String {
        match self {
            Kernel::Cholesky => format!("{FACTOR}cholesky"),
            Kernel::Panel(rows, width) => format!("{FACTOR}panel_{rows}_{width}"),
            Kernel::Others(width) => format!("{FACTOR}others_{width}"),
            Kernel::Inverses => format!("{FACTOR}inverses"),
            Kernel::Rows => format!("{FACTOR}rows"),
            Kernel::Product => format!("{FACTOR}product"),
        }
    }
    fn source(self) -> String {
        match self {
            Kernel::Cholesky => include_str!("cholesky.wgsl").into(),
            Kernel::Panel(per_item, width) => panel(per_item, width),
            Kernel::Others(width) => others(width),
            Kernel::Inverses => inverses(),
            Kernel::Rows => rows(),
            Kernel::Product => product(),
        }
    }
}

/// The features that these shaders need.
pub(super) const FEATURES: wgpu::Features =
    wgpu::Features::SUBGROUP.union(wgpu::Features::MEMORY_DECORATION_COHERENT);

/// Whether a device can run them. Only where they have been tried, and not on a GPU that shares the
/// memory of the host, which is faster there.
pub(super) fn fits(info: &wgpu::AdapterInfo, device: &wgpu::Device) -> bool {
    let l = device.limits();
    info.device_type == wgpu::DeviceType::DiscreteGpu
        && order::takes_turns(info)
        && info.vendor == 0x10de
        && info.subgroup_min_size >= 16
        && device.features().contains(FEATURES)
        && l.max_compute_workgroup_storage_size >= MEMORY
        && l.max_compute_invocations_per_workgroup >= TALL as u32
        && l.max_compute_workgroup_size_x >= TALL as u32
}

/// Where the right sides begin: after the last block.
pub fn right_at(n: usize) -> usize {
    n.next_multiple_of(BLOCK)
}

/// The columns of a row in memory, for [`Gpu::lu`].
pub fn row_length(n: usize, right: Right) -> usize {
    match right {
        Right::None => n.next_multiple_of(4),
        Right::Columns(cols) => (right_at(n) + cols).next_multiple_of(4),
        Right::Identity => (right_at(n) + n).next_multiple_of(4),
    }
}

/// `[rows from, to, columns from, to]` of a product, or none.
type Area = [usize; 4];

fn steps(n: usize, right: Right) -> Vec<Step> {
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
            steps.push(Step { kernel, params, groups });
        }
    };
    let whole = |[top, bottom, left, end]: Area, k: usize| {
        let (down, across) = ((bottom - top).div_ceil(64), (end - left).div_ceil(64));
        (vec![k, 0, top, bottom, left, end, across], down * across)
    };
    // The products of the block before that are left for the time of the panels.
    let mut late: Area = [0; 4];
    for k in (0..n).step_by(BLOCK) {
        let (left, b) = (n - k, BLOCK.min(n - k));
        let (per_item, width) = match left {
            0..=1024 => (2, 16),
            1025..=2048 => (4, 16),
            2049..=4096 => (8, 8),
            _ => (16, 4),
        };
        let [top, bottom, from, to] = late;
        let across = (to - from).div_ceil(64);
        let tiles = across * (bottom - top).div_ceil(128);
        let panels = b.div_ceil(width);
        for i in 0..panels {
            let (some, next) = (tiles * i / panels, tiles * (i + 1) / panels);
            let tile = [top, bottom, from, to, across.max(1), some, k.saturating_sub(BLOCK)];
            push(Kernel::Panel(per_item, width), &[&[k, i * width], &tile[..]].concat(), 1 + next - some);
            if i + 1 < panels {
                push(Kernel::Others(width), &[k, i * width], left.div_ceil(256));
            }
        }
        push(Kernel::Inverses, &[k], 1);
        let next = k + BLOCK;
        // The identity fills up from the left, and only that part is worth computing.
        let (to, moved) = match right {
            Right::Identity => (first + next.min(n), first + k),
            _ => (end, end + BLOCK),
        };
        push(Kernel::Rows, &[k, 0, 0, next, moved, 0], to.div_ceil(32));
        late = [0; 4];
        if next < n {
            let ahead = (next + BLOCK).min(n);
            let (params, groups) = whole([next, n, next, ahead], k);
            push(Kernel::Product, &params, groups);
            // Between the matrix and its right sides there is nothing.
            let from = if ahead == n { first } else { ahead };
            if from < to {
                late = [next, n, from, to];
            }
        }
    }
    if right != Right::None {
        for k in (0..n).step_by(BLOCK).rev() {
            push(Kernel::Rows, &[k, 0, first / 32, first, 0, 1], (end - first).div_ceil(32));
            if k > 0 {
                let (params, groups) = whole([0, k, first, end], k);
                push(Kernel::Product, &params, groups);
            }
        }
    }
    steps
}

/// The rows of `p a`, from the pivots that [`Gpu::lu`] gives.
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

impl Gpu {
    /// Whether [`Gpu::cholesky`] and [`Gpu::lu`] work here.
    pub(crate) fn factors(&self) -> bool {
        self.factors
    }

    /// `l` of the lower triangle of `a`, `[n, n]` with `n` a multiple of 4. A pivot that is not
    /// positive leaves a 0 on the diagonal.
    pub(crate) fn cholesky(&self, a: &Buf, n: usize) -> Buf {
        let tiles = n.div_ceil(BLOCK);
        let out: Buf = Arc::new(self.alloc(n * n));
        let inverses: Buf = Arc::new(self.alloc(tiles * BLOCK * BLOCK));
        let state: Buf = Arc::new(self.host(&vec![0; 4 * (2 + tiles * tiles)]));
        let step = Step {
            kernel: Kernel::Cholesky,
            params: vec![n, tiles],
            groups: tiles * (tiles + 1) / 2,
        };
        self.steps([&out, &inverses, &state, a], &[step]);
        out
    }

    /// Changes the matrix in `w` for `l` and `u` in one, with its rows moved, and its right sides for
    /// the solutions. A row is [`row_length`] long, and the right sides begin at [`right_at`].
    /// Returns the pivots for [`rows_of`]. Where one is too small to divide by, `u` has a 0.
    pub(crate) fn lu(&self, w: &Buf, n: usize, right: Right) -> Buf {
        let blocks = n.div_ceil(BLOCK);
        let inverses: Buf = Arc::new(self.alloc(2 * blocks * BLOCK * BLOCK));
        let origin: Buf = Arc::new(self.alloc(n));
        // After the pivots, the moves of each block: where to, and from where.
        let chosen: Buf = Arc::new(self.alloc(n + 2 * blocks * BLOCK));
        self.steps([w, &inverses, &origin, &chosen], &steps(n, right));
        chosen
    }

    fn steps(&self, bufs: [&Buf; 4], steps: &[Step]) {
        let mut params = vec![0u32; steps.len() * SPACING / 4];
        for (to, s) in params.as_chunks_mut::<{ SPACING / 4 }>().0.iter_mut().zip(steps) {
            to.iter_mut().zip(&s.params).for_each(|(to, &p)| *to = p as u32);
        }
        let layout = self.factor_layout();
        let params = self
            .host_buffer_for(wgpu::BufferUsages::UNIFORM, bytemuck::cast_slice(&params))
            .unwrap_or_else(|e| fail(e));
        let mut entries: Vec<_> = (0u32..)
            .zip(bufs)
            .map(|(binding, b)| wgpu::BindGroupEntry {
                binding,
                resource: raw(b).as_entire_binding(),
            })
            .collect();
        entries.push(wgpu::BindGroupEntry {
            binding: 4,
            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                buffer: &params,
                offset: 0,
                size: wgpu::BufferSize::new(64),
            }),
        });
        let group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout,
            entries: &entries,
        });
        let mut st = lock(&self.state);
        for (i, s) in steps.iter().enumerate() {
            let key = s.kernel.name();
            let pipeline = self.pipeline_for(&mut st, &key, || s.kernel.source());
            let offset = Some((i * SPACING) as u32);
            self.queue_up(&mut st, &key, pipeline, group.clone(), offset, [s.groups as u32, 1, 1]);
        }
    }

    pub(super) fn factor_layout(&self) -> &wgpu::BindGroupLayout {
        self.factor_layout.get_or_init(|| layout(&self.device))
    }
}

/// Four buffers to read and write, and the parameters of a step.
fn layout(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    let entry = |binding: u32| {
        let ty = if binding < 4 {
            wgpu::BufferBindingType::Storage { read_only: false }
        } else {
            wgpu::BufferBindingType::Uniform
        };
        wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty,
                has_dynamic_offset: binding == 4,
                min_binding_size: None,
            },
            count: None,
        }
    };
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("forja factor"),
        entries: &[0, 1, 2, 3, 4].map(entry),
    })
}

/// The matrix by rows, the inverses of the triangles of each block, for each row the place of its
/// pivot in the block plus 1, and the pivots with the moves. `p`: `n`, vectors in a row, the first
/// column of the block, and then what each shader says.
const HEAD: &str = "
@group(0) @binding(0) @coherent var<storage, read_write> w: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> t: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> origin: array<u32>;
@group(0) @binding(3) var<storage, read_write> chosen: array<u32>;
@group(0) @binding(4) var<uniform> p: array<vec4<u32>, 4>;
";

/// The columns `m..m + width` of a block, with `per_item` rows for each of [`TALL`] items. Groups
/// after the first run [`TILE`]. `p`: `n, stride, k, m`, then for the tiles rows from and to, columns
/// from and to, tiles in a row, the first one and the block that they multiply.
fn panel(per_item: usize, width: usize) -> String {
    let v = width / 4;
    let mut s = String::from(HEAD);
    // Subgroups have 16 items or more.
    const TEAMS: usize = TALL / 16;
    macro_rules! put {
        ($($t:tt)*) => { writeln!(s, $($t)*).unwrap() };
    }
    put!("var<workgroup> best: array<vec2<u32>, {}>;", 2 * TEAMS);
    put!("var<workgroup> up: array<vec4<f32>, {}>;", 2 * TEAMS * v);
    put!("var<workgroup> head: array<vec4<f32>, {}>;", width * v);
    put!("@compute @workgroup_size({TALL})");
    put!("fn main(@builtin(workgroup_id) id: vec3<u32>, @builtin(local_invocation_index) lane: u32, @builtin(subgroup_id) team: u32, @builtin(subgroup_invocation_id) seat: u32, @builtin(num_subgroups) teams: u32) {{");
    put!("if (id.x > 0u) {{ tile(id.x - 1u + p[2].y, lane); return; }}");
    put!("let n = p[0].x; let stride = p[0].y; let k = p[0].z; let m = p[0].w; let left = n - k; let ends = (n + 3u) / 4u; let col = (k + m) / 4u;");
    for r in 0..per_item {
        // d: 0 for a row that is not a pivot yet, the place of the pivot + 1, or no row at all.
        put!("let q{r} = lane + {}u; let in{r} = q{r} < left; var d{r} = 0xffffffffu;", r * TALL);
        put!("if (in{r}) {{ d{r} = 0u; if (m > 0u) {{ d{r} = origin[k + q{r}]; }} }}");
        (0..v).for_each(|c| put!("var a{r}_{c} = vec4<f32>();"));
        put!("if (in{r}) {{ let at = (k + q{r}) * stride + col;");
        (0..v).for_each(|c| put!("if (col + {c}u < ends) {{ a{r}_{c} = w[at + {c}u]; }}"));
        put!("}}");
    }
    for c in 0..width {
        let (cv, cl) = (c / 4, AXES[c % 4]);
        // Rows of one column stay readable while those of the next are offered.
        let base = c % 2 * TEAMS;
        put!("if (m + {c}u < left) {{ let g = m + {c}u; var top = 0u; var at = 0u;");
        // One more than the bits, so that a row with a 0 is a candidate and a pivot is not.
        for r in 0..per_item {
            put!("{{ let b = select(0u, (bitcast<u32>(a{r}_{cv}.{cl}) & 0x7fffffffu) + 1u, d{r} == 0u); if (b > top) {{ top = b; at = {r}u; }} }}");
        }
        put!("let most = subgroupMax(top); let votes = subgroupBallot(top == most);");
        put!("let first = select(firstTrailingBit(votes.y) + 32u, firstTrailingBit(votes.x), votes.x != 0u);");
        put!("if (seat == first) {{ let to = (team + {base}u) * {v}u; best[team + {base}u] = vec2<u32>(most, lane + at * {TALL}u);");
        for i in cv..v {
            let pick = (1..per_item).fold(format!("a0_{i}"), |s, r| format!("select({s}, a{r}_{i}, at == {r}u)"));
            put!("up[to + {i}u] = {pick};");
        }
        put!("}}");
        put!("workgroupBarrier();");
        // Every team reads all the offers, one for each item.
        put!("var offer = 0u; if (seat < teams) {{ offer = best[seat + {base}u].x; }}");
        put!("let peak = subgroupMax(offer); let ayes = subgroupBallot(offer == peak);");
        put!("let whose = {base}u + select(firstTrailingBit(ayes.y) + 32u, firstTrailingBit(ayes.x), ayes.x != 0u); let win = best[whose].y;");
        put!("if (lane == 0u) {{ chosen[k + g] = win; }}");
        (cv..v).for_each(|i| put!("let u{i} = up[whose * {v}u + {i}u];"));
        put!("let good = abs(u{cv}.{cl}) > 1e-36; let over = select(0.0, 1.0 / u{cv}.{cl}, good);");
        for r in 0..per_item {
            put!("if (q{r} == win) {{ d{r} = g + 1u; if (!good) {{ a{r}_{cv}.{cl} = 0.0; }} }}");
            put!("{{ let f = select(0.0, a{r}_{cv}.{cl} * over, d{r} == 0u);");
            for axis in &AXES[c % 4 + 1..] {
                put!("a{r}_{cv}.{axis} -= f * u{cv}.{axis};");
            }
            put!("a{r}_{cv}.{cl} = select(a{r}_{cv}.{cl}, f, d{r} == 0u);");
            (cv + 1..v).for_each(|i| put!("a{r}_{i} -= f * u{i};"));
            put!("}}");
        }
        put!("}}");
    }
    for r in 0..per_item {
        put!("if (in{r}) {{ origin[k + q{r}] = d{r}; let at = (k + q{r}) * stride + col;");
        (0..v).for_each(|c| put!("if (col + {c}u < ends) {{ w[at + {c}u] = a{r}_{c}; }}"));
        put!("if (d{r} > m) {{ let to = (d{r} - 1u - m) * {v}u;");
        (0..v).for_each(|c| put!("head[to + {c}u] = a{r}_{c};"));
        put!("}} }}");
    }
    // The same rows of the other columns of the block, solved for u: an item for four columns.
    put!("workgroupBarrier();");
    put!("let mine = col + {v}u + lane;");
    put!("if (mine < min((k + {BLOCK}u) / 4u, ends)) {{");
    for i in 0..width {
        let terms: String = (0..i)
            .map(|j| format!(" - head[{}].{} * b{j}", i * v + j / 4, AXES[j % 4]))
            .collect();
        put!("let at{i} = (k + chosen[k + m + {i}u]) * stride + mine; let b{i} = w[at{i}]{terms};");
    }
    (0..width).for_each(|i| put!("w[at{i}] = b{i};"));
    put!("}}");
    put!("}}");
    s + TILE
}

/// A tile of 128 x 64 of `w[i, j] -= w[i, k..k + 64] w[k..k + 64, j]`, for the groups that a panel
/// does not need. While one half is multiplied the other one is on its way.
const TILE: &str = "
var<workgroup> x: array<vec4<f32>, 1024>;
var<workgroup> y: array<vec4<f32>, 512>;
fn part(k: u32, i0: u32, j0: u32, lane: u32) -> mat4x4<f32> {
    let stride = p[0].y;
    var b = mat4x4<f32>();
    if (lane < 256u) {
        let r = i0 + lane % 32u * 4u;
        let at = r * stride + k / 4u + lane / 32u;
        if (r < p[1].y) { b[0] = w[at]; }
        if (r + 1u < p[1].y) { b[1] = w[at + stride]; }
        if (r + 2u < p[1].y) { b[2] = w[at + 2u * stride]; }
        if (r + 3u < p[1].y) { b[3] = w[at + 3u * stride]; }
        return transpose(b);
    }
    if (lane < 384u && j0 + lane % 16u < (p[1].w + 3u) / 4u) {
        let at = (k + lane / 16u % 8u * 4u) * stride + j0 + lane % 16u;
        b = mat4x4<f32>(w[at], w[at + stride], w[at + 2u * stride], w[at + 3u * stride]);
    }
    return b;
}
fn share(b: mat4x4<f32>, lane: u32) {
    if (lane < 256u) {
        let to = lane / 32u * 128u + lane % 32u;
        x[to] = b[0]; x[to + 32u] = b[1]; x[to + 64u] = b[2]; x[to + 96u] = b[3];
    } else if (lane < 384u) {
        let to = lane / 16u % 8u * 64u + lane % 16u;
        y[to] = b[0]; y[to + 16u] = b[1]; y[to + 32u] = b[2]; y[to + 48u] = b[3];
    }
}
fn tile(number: u32, lane: u32) {
    let stride = p[0].y;
    let k = p[2].z;
    let i0 = p[1].x + number / p[2].x * 128u;
    let j0 = (p[1].z + number % p[2].x * 64u) / 4u;
    let bi = lane / 16u;
    let bj = lane % 16u;
    var m0 = vec4<f32>();
    var m1 = m0;
    var m2 = m0;
    var m3 = m0;
    share(part(k, i0, j0, lane), lane);
    workgroupBarrier();
    for (var half = 0u; half < 2u; half++) {
        var next = mat4x4<f32>();
        if (half == 0u) { next = part(k + 32u, i0, j0, lane); }
        for (var c = 0u; c < 32u; c++) {
            let v = x[c * 32u + bi];
            let u = y[c * 16u + bj];
            m0 += v.x * u; m1 += v.y * u; m2 += v.z * u; m3 += v.w * u;
        }
        workgroupBarrier();
        if (half == 0u) { share(next, lane); }
        workgroupBarrier();
    }
    let r = i0 + bi * 4u;
    let at = r * stride + j0 + bj;
    if (j0 + bj < (p[1].w + 3u) / 4u) {
        if (r < p[1].y) { w[at] -= m0; }
        if (r + 1u < p[1].y) { w[at + stride] -= m1; }
        if (r + 2u < p[1].y) { w[at + 2u * stride] -= m2; }
        if (r + 3u < p[1].y) { w[at + 3u * stride] -= m3; }
    }
}
";

/// What a panel takes from the columns of the block after it: a row for each item.
/// `p`: `n, stride, k, m` as in the panel.
fn others(width: usize) -> String {
    let v = width / 4;
    let cols = (BLOCK - width) / 4;
    let mut s = String::from(HEAD);
    macro_rules! put {
        ($($t:tt)*) => { writeln!(s, $($t)*).unwrap() };
    }
    let size = cols * width;
    put!("var<workgroup> u: array<vec4<f32>, {size}>;");
    put!("@compute @workgroup_size(256)");
    put!("fn main(@builtin(workgroup_id) id: vec3<u32>, @builtin(local_invocation_index) lane: u32) {{");
    put!("let n = p[0].x; let stride = p[0].y; let k = p[0].z; let m = p[0].w;");
    put!("let first = (k + m) / 4u + {v}u; let ends = min((n + 3u) / 4u, k / 4u + {}u);", BLOCK / 4);
    put!("if (lane < {size}u && first + lane / {width}u < ends) {{ u[lane] = w[(k + chosen[k + m + lane % {width}u]) * stride + first + lane / {width}u]; }}");
    put!("let q = k + id.x * 256u + lane; var free = false; if (q < n) {{ free = origin[q] == 0u; }}");
    put!("workgroupBarrier();");
    put!("if (free) {{ let at = q * stride + first;");
    (0..v).for_each(|c| put!("let l{c} = w[at - {}u];", v - c));
    for c in 0..cols {
        let terms: String = (0..width)
            .map(|i| format!(" a -= l{}.{} * u[{}];", i / 4, AXES[i % 4], c * width + i))
            .collect();
        put!("if (first + {c}u < ends) {{ var a = w[at + {c}u];{terms} w[at + {c}u] = a; }}");
    }
    put!("}}");
    put!("}}");
    s
}

/// `l^-1` and `u^-1` of a block in `t`, by blocks of 4 x 4, one of each for an item. `x` and `xu`
/// have the rows of the inverses that are ready, and `y` and `yu` the columns of the triangles that
/// multiply them. It also writes the moves of the rows for [`rows`].
fn inverses() -> String {
    let mut s = String::from(HEAD);
    s += "
var<workgroup> low: array<mat4x4<f32>, 16>;
var<workgroup> high: array<mat4x4<f32>, 16>;
var<workgroup> x: array<vec4<f32>, 128>;
var<workgroup> y: array<vec4<f32>, 128>;
var<workgroup> xu: array<vec4<f32>, 128>;
var<workgroup> yu: array<vec4<f32>, 128>;
var<workgroup> picked: array<u32, 64>;
var<workgroup> taken: array<atomic<u32>, 2>;
var<workgroup> far: array<atomic<u32>, 2>;
fn pick(a: mat4x4<f32>, b: mat4x4<f32>, second: bool) -> mat4x4<f32> { if (second) { return b; } return a; }
fn over(x: f32) -> f32 { return select(0.0, 1.0 / x, x != 0.0); }
@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) lane: u32) {
    let n = p[0].x; let stride = p[0].y; let k = p[0].z; let nb = min(64u, n - k);
    let bi = lane / 16u; let bj = lane % 16u; let r0 = bi * 4u; let col = k / 4u + bj;
    // Row r of l and u in one is m[r].
    var m = mat4x4<f32>();
";
    macro_rules! put {
        ($($t:tt)*) => { writeln!(s, $($t)*).unwrap() };
    }
    for r in 0..4 {
        put!("if (r0 + {r}u < nb && bj * 4u < nb) {{ m[{r}] = w[(k + chosen[k + r0 + {r}u]) * stride + col]; }}");
    }
    put!("var v = mat4x4<f32>(); var both = v;");
    put!("if (bi == bj) {{");
    // A block that is not full goes on as an identity.
    for (r, axis) in AXES.iter().enumerate() {
        put!("if (r0 + {r}u >= nb) {{ m[{r}].{axis} = 1.0; }}");
    }
    s += "
v[0] = vec4<f32>(1.0, 0.0, 0.0, 0.0);
v[1] = vec4<f32>(0.0, 1.0, 0.0, 0.0) - m[1].x * v[0];
v[2] = vec4<f32>(0.0, 0.0, 1.0, 0.0) - m[2].x * v[0] - m[2].y * v[1];
v[3] = vec4<f32>(0.0, 0.0, 0.0, 1.0) - m[3].x * v[0] - m[3].y * v[1] - m[3].z * v[2];
both[3] = vec4<f32>(0.0, 0.0, 0.0, over(m[3].w));
both[2] = (vec4<f32>(0.0, 0.0, 1.0, 0.0) - m[2].w * both[3]) * over(m[2].z);
both[1] = (vec4<f32>(0.0, 1.0, 0.0, 0.0) - m[1].z * both[2] - m[1].w * both[3]) * over(m[1].y);
both[0] = (vec4<f32>(1.0, 0.0, 0.0, 0.0) - m[0].y * both[1] - m[0].z * both[2] - m[0].w * both[3]) * over(m[0].x);
low[bi] = v; high[bi] = both;
}
let mt = transpose(m);
if (lane < 2u) { atomicStore(&taken[lane], 0u); atomicStore(&far[lane], 0u); }
if (lane < 64u) { picked[lane] = 0xffffffffu; if (lane < nb) { picked[lane] = chosen[k + lane]; } }
workgroupBarrier();
if (lane < nb) {
    let r = picked[lane];
    if (r < nb) { atomicOr(&taken[r / 32u], 1u << (r & 31u)); } else { atomicOr(&far[lane / 32u], 1u << (lane & 31u)); }
}
workgroupBarrier();
if (lane < 64u) {
    // The rows of the block that nobody chose go, in order, where those chosen from below were.
    let f = vec2<u32>(atomicLoad(&far[0]), atomicLoad(&far[1]));
    var to = 0xffffffffu; var at = 0u;
    if (lane < nb && ((select(f.y, f.x, lane < 32u) >> (lane & 31u)) & 1u) == 1u) {
        to = picked[lane];
        let below = (1u << (lane & 31u)) - 1u;
        var skip = select(countOneBits(f.x) + countOneBits(f.y & below), countOneBits(f.x & below), lane < 32u);
        var free = ~atomicLoad(&taken[0]);
        let some = countOneBits(free);
        if (skip >= some) { skip -= some; free = ~atomicLoad(&taken[1]); at = 32u; }
        for (; skip > 0u; skip--) { free &= free - 1u; }
        at += firstTrailingBit(free);
    }
    let base = n + k * 2u;
    chosen[base + lane] = to; chosen[base + 64u + lane] = at;
}
let lower = bi > bj; let own = pick(high[bi], low[bi], lower);
for (var step = 0u; step < 16u; step++) {
let odd = step % 2u * 64u; let c = step; let d = 15u - step;
if (lower && bi == c || bi < bj && bi == d) { v = v * own; }
";
    let share = |to: &str, at: &str, from: &str| -> String {
        (0..4).map(|q| format!(" {to}[odd + {}u + {at}] = {from}[{q}];", 16 * q)).collect()
    };
    put!("if (bi == c && bj <= c) {{{} }}", share("x", "bj", "v"));
    put!("if (bi == d && bj > d) {{{} }}", share("xu", "bj", "v"));
    put!("if (bi == d && bj == d) {{{} }}", share("xu", "bj", "both"));
    put!("if (lower && bj == c) {{{} }}", share("y", "bi", "mt"));
    put!("if (bi < bj && bj == d) {{{} }}", share("yu", "bi", "mt"));
    put!("workgroupBarrier();");
    let subtract = |y: &str, x: &str| -> String {
        let one = |q| format!("{{ let a = {y}[odd + {q}u + bi]; let b = {x}[odd + {q}u + bj]; v[0] -= a.x * b; v[1] -= a.y * b; v[2] -= a.z * b; v[3] -= a.w * b; }}\n");
        [0, 16, 32, 48].map(one).concat()
    };
    put!("if (lower && bi > c && bj <= c) {{\n{}}}", subtract("y", "x"));
    put!("else if (bi < bj && bi < d && bj >= d) {{\n{}}}", subtract("yu", "xu"));
    put!("}}");
    put!("let to = k / 64u * 2048u + r0 * 16u + bj;");
    put!("let a = pick(v, mat4x4<f32>(), bi < bj); let b = pick(pick(v, both, bi == bj), mat4x4<f32>(), bi > bj);");
    for r in 0..4 {
        put!("t[to + {}u] = a[{r}]; t[to + {}u] = b[{r}];", r * 16, r * 16 + 1024);
    }
    s + "}\n"
}

/// 32 columns for each group: moves their rows and multiplies those of the block by one of its
/// inverses. `p[1]`: the first column / 32, the first one to multiply, the first one whose rows stay,
/// and 1 for `u^-1` without moves.
fn rows() -> String {
    let mut s = String::from(HEAD);
    s += "
var<workgroup> y: array<vec4<f32>, 512>;
@compute @workgroup_size(128)
fn main(@builtin(local_invocation_index) lane: u32, @builtin(workgroup_id) id: vec3<u32>) {
    let n = p[0].x; let stride = p[0].y; let k = p[0].z; let nb = min(64u, n - k);
    let col = (p[1].x + id.x) * 32u;
    let solved = col >= p[1].y;
    let moves = p[1].w == 0u && col < p[1].z;
    var to = k + lane; var at = to; var valid = lane < nb;
    if (lane >= 64u) {
        valid = false;
        if (moves) {
            let place = n + k * 2u + lane - 64u;
            to = chosen[place];
            valid = to != 0xffffffffu;
            if (valid) { to += k; at = k + chosen[place + 64u]; }
        }
    } else if (moves && valid) { at = k + chosen[to]; }
    at = at * stride + col / 4u;
    to = to * stride + col / 4u;
";
    macro_rules! put {
        ($($t:tt)*) => { writeln!(s, $($t)*).unwrap() };
    }
    let columns = |f: &dyn Fn(usize) -> String| (0..8).map(f).collect::<String>();
    put!("{}", columns(&|c| format!("var a{c} = vec4<f32>(); if (valid && col / 4u + {c}u < stride) {{ a{c} = w[at + {c}u]; }}\n")));
    put!("if (solved && lane < 64u) {{ {} }}", columns(&|c| format!("y[lane * 8u + {c}u] = a{c}; a{c} = vec4<f32>(); ")));
    put!("storageBarrier();\nworkgroupBarrier();");
    put!("if (solved && lane < 64u) {{ for (var c = 0u; c < 16u; c++) {{ let l = t[(k / 64u * 128u + p[1].w * 64u + lane) * 16u + c]; let o = c * 32u;");
    put!("{}", columns(&|c| format!("a{c} += l.x * y[o + {c}u] + l.y * y[o + {}u] + l.z * y[o + {}u] + l.w * y[o + {}u];\n", c + 8, c + 16, c + 24)));
    put!("}} }}");
    put!("{}", columns(&|c| format!("if (valid && col / 4u + {c}u < stride) {{ w[to + {c}u] = a{c}; }}\n")));
    s + "}\n"
}

/// Tiles of 64 x 64 of `w[i, j] -= w[i, k..k + 64] w[k..k + 64, j]`. `p[1]`: rows from and to, columns
/// from and to; `p[2].x`: tiles in a row.
fn product() -> String {
    let mut s = String::from(HEAD);
    s += "
var<workgroup> x: array<vec4<f32>, 512>;
var<workgroup> y: array<vec4<f32>, 512>;
@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) lane: u32, @builtin(workgroup_id) id: vec3<u32>) {
    let n = p[0].x; let stride = p[0].y; let k = p[0].z; let ends = (p[1].w + 3u) / 4u;
    let i0 = p[1].x + id.x / p[2].x * 64u; let j0 = (p[1].z + id.x % p[2].x * 64u) / 4u;
    let bi = lane / 16u; let bj = lane % 16u;
    let e = lane % 16u; let c4 = lane / 16u % 8u; let to = c4 * 64u + e;
    var m0 = vec4<f32>(); var m1 = m0; var m2 = m0; var m3 = m0;
    for (var part = 0u; part < 64u; part += 32u) {
        var b = mat4x4<f32>();
        if (lane < 128u) {
            let r = i0 + e * 4u; let at = r * stride + (k + part) / 4u + c4;
            if (r < p[1].y) { b[0] = w[at]; }
            if (r + 1u < p[1].y) { b[1] = w[at + stride]; }
            if (r + 2u < p[1].y) { b[2] = w[at + 2u * stride]; }
            if (r + 3u < p[1].y) { b[3] = w[at + 3u * stride]; }
            b = transpose(b);
            x[to] = b[0]; x[to + 16u] = b[1]; x[to + 32u] = b[2]; x[to + 48u] = b[3];
        } else {
            let r = k + part + c4 * 4u; let at = r * stride + j0 + e;
            if (j0 + e < ends) {
                if (r < n) { b[0] = w[at]; }
                if (r + 1u < n) { b[1] = w[at + stride]; }
                if (r + 2u < n) { b[2] = w[at + 2u * stride]; }
                if (r + 3u < n) { b[3] = w[at + 3u * stride]; }
            }
            y[to] = b[0]; y[to + 16u] = b[1]; y[to + 32u] = b[2]; y[to + 48u] = b[3];
        }
        workgroupBarrier();
        for (var c = 0u; c < 512u; c += 16u) {
            let v = x[c + bi]; let u = y[c + bj];
            m0 += v.x * u; m1 += v.y * u; m2 += v.z * u; m3 += v.w * u;
        }
        workgroupBarrier();
    }
    let r = i0 + bi * 4u; let at = r * stride + j0 + bj;
    if (j0 + bj < ends) {
        if (r < p[1].y) { w[at] -= m0; }
        if (r + 1u < p[1].y) { w[at + stride] -= m1; }
        if (r + 2u < p[1].y) { w[at + 2u * stride] -= m2; }
        if (r + 3u < p[1].y) { w[at + 3u * stride] -= m3; }
    }
}
";
    s
}
