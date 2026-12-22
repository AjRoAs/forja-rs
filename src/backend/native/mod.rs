//! GPU backend over the vendors' own compute APIs: CUDA, HIP and OpenCL.
//!
//! The three share one kernel source and this file; a [`Driver`] only allocates, copies and
//! launches. Drivers run commands in submission order, so released buffers can be reused at once.

mod cuda_hip;
mod opencl;

pub use cuda_hip::{cuda, cuda_devices, hip, hip_devices};
pub use opencl::{opencl, opencl_devices};

use super::*;
use crate::Result;
use std::collections::HashMap;
use std::sync::Mutex;

const SOURCE: &str = include_str!("kernels.c");
/// Kernel names; [`Driver::launch`] takes positions in this list.
const KERNELS: [&str; 10] = [
    "unary",
    "binary",
    "reduce",
    "gather",
    "scatter",
    "clear",
    "matmul",
    "select_rows",
    "select_add",
    "fold",
];
const UNARY: usize = 0;
const BINARY: usize = 1;
const REDUCE: usize = 2;
const GATHER: usize = 3;
const SCATTER: usize = 4;
const CLEAR: usize = 5;
const MATMUL: usize = 6;
const SELECT: usize = 7;
const SELECT_ADD: usize = 8;
const FOLD: usize = 9;
/// Idle bytes kept for reuse.
const POOL_BYTES: usize = 512 << 20;

type Params = [u32; 32];

pub trait Driver: Send + Sync {
    fn name(&self) -> String;
    /// Work items per group: 256 or 64.
    fn group(&self) -> usize;
    fn alloc(&self, bytes: usize) -> Result<u64>;
    fn free(&self, mem: u64);
    fn write(&self, mem: u64, data: &[u8]) -> Result<()>;
    /// Waits for earlier work, then copies.
    fn read(&self, mem: u64, data: &mut [u8]) -> Result<()>;
    fn launch(&self, kernel: usize, mems: &[u64], params: &Params, groups: usize) -> Result<()>;
}

struct Memory {
    driver: Box<dyn Driver>,
    /// Idle buffers by size, and their total size.
    pool: Mutex<(HashMap<usize, Vec<u64>>, usize)>,
}

struct NativeBuf {
    mem: u64,
    size: usize,
    owner: Arc<Memory>,
}

impl Drop for NativeBuf {
    fn drop(&mut self) {
        let mut pool = self.owner.pool.lock().unwrap();
        if pool.1 + self.size <= POOL_BYTES {
            pool.1 += self.size;
            pool.0.entry(self.size).or_default().push(self.mem);
        } else {
            self.owner.driver.free(self.mem);
        }
    }
}

pub struct Native(Arc<Memory>);

fn raw(b: &Buf) -> u64 {
    b.downcast_ref::<NativeBuf>()
        .expect("buffer does not belong to this kind of device")
        .mem
}

fn params(values: impl IntoIterator<Item = usize>) -> Params {
    let mut p = [0; 32];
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
    pub fn new(driver: Box<dyn Driver>) -> Native {
        Native(Arc::new(Memory {
            driver,
            pool: Default::default(),
        }))
    }

    fn check<T>(&self, what: &str, r: Result<T>) -> T {
        r.unwrap_or_else(|e| panic!("{what} on {}: {e}", self.0.driver.name()))
    }

    fn alloc(&self, len: usize) -> NativeBuf {
        let size = size_class(len as u64 * 4) as usize;
        // The pool is unlocked before a failure panics: unwinding returns other buffers to it.
        let mem = {
            let mut pool = self.0.pool.lock().unwrap();
            match pool.0.get_mut(&size).and_then(Vec::pop) {
                Some(mem) => {
                    pool.1 -= size;
                    Ok(mem)
                }
                None => self.0.driver.alloc(size).or_else(|_| {
                    // Give idle buffers back before giving up.
                    pool.0
                        .drain()
                        .flat_map(|(_, v)| v)
                        .for_each(|m| self.0.driver.free(m));
                    pool.1 = 0;
                    self.0.driver.alloc(size)
                }),
            }
        };
        NativeBuf {
            mem: self.check(&format!("allocating {size} bytes"), mem),
            size,
            owner: self.0.clone(),
        }
    }

    fn host<T: bytemuck::Pod>(&self, data: &[T]) -> NativeBuf {
        let buf = self.alloc(data.len());
        if !data.is_empty() {
            self.check(
                "upload",
                self.0.driver.write(buf.mem, bytemuck::cast_slice(data)),
            );
        }
        buf
    }

    fn launch(&self, kernel: usize, mems: &[u64], p: Params, groups: usize) {
        if groups > 0 {
            self.check(
                KERNELS[kernel],
                self.0.driver.launch(kernel, mems, &p, groups),
            );
        }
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

impl Backend for Native {
    fn name(&self) -> String {
        self.0.driver.name()
    }
    fn upload(&self, data: Vec<f32>) -> Buf {
        Arc::new(self.host(&data))
    }
    fn download(&self, a: &Buf, len: usize) -> Vec<f32> {
        let mut out = vec![0.0f32; len];
        if len > 0 {
            self.check(
                "download",
                self.0
                    .driver
                    .read(raw(a), bytemuck::cast_slice_mut(&mut out)),
            );
        }
        out
    }

    fn unary(&self, op: Unary, a: &Buf, len: usize) -> Buf {
        let (code, c) = match op {
            Unary::Neg => (0, 0.0),
            Unary::Exp => (1, 0.0),
            Unary::Ln => (2, 0.0),
            Unary::Sqrt => (3, 0.0),
            Unary::Abs => (4, 0.0),
            Unary::Tanh => (5, 0.0),
            Unary::Sigmoid => (6, 0.0),
            Unary::Relu => (7, 0.0),
            Unary::Step => (8, 0.0),
            Unary::Gelu => (9, 0.0),
            Unary::GeluGrad => (10, 0.0),
            Unary::AddScalar(c) => (11, c),
            Unary::MulScalar(c) => (12, c),
            Unary::PowScalar(c) => (13, c),
        };
        let mut p = params([len, code]);
        p[2] = c.to_bits();
        self.run(UNARY, &[raw(a)], p, len)
    }

    fn binary(
        &self,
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
        };
        let len = shape.iter().product();
        let (sizes, [sa, sb]) = collapse(shape, [sa, sb]);
        let dense = sizes.len() == 1 && sa[0] == 1 && sb[0] == 1;
        let head = [len, code, if dense { 0 } else { sizes.len() }];
        let p = view_params(head, sizes, [sa, sb]);
        self.run(BINARY, &[raw(a), raw(b)], p, len)
    }

    fn reduce(&self, op: Reduce, a: &Buf, outer: usize, n: usize, inner: usize) -> Buf {
        if n == 0 {
            return self.upload(vec![0.0; outer * inner]);
        }
        let (mut cur, mut n) = (a.clone(), n);
        loop {
            let parts = n.div_ceil(REDUCE_FAN);
            let len = outer * parts * inner;
            let p = params([
                len,
                (op == Reduce::Max) as usize,
                n,
                inner,
                parts,
                REDUCE_FAN,
            ]);
            cur = self.run(REDUCE, &[raw(&cur)], p, len);
            n = parts;
            if n == 1 {
                return cur;
            }
        }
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

    fn matmul(&self, a: &Buf, b: &Buf, d: MatMul) -> Buf {
        let MatMul {
            batch,
            m,
            k,
            n,
            ta,
            tb,
        } = d;
        let ga = if ta {
            Grid {
                offset: 0,
                rows: vec![(m, 1)],
                cols: vec![(k, m)],
            }
        } else {
            Grid::dense(m, k)
        };
        let gb = if tb {
            Grid::dense(n, k).transposed()
        } else {
            Grid::dense(k, n)
        };
        let side = |g: &Grid, stride| Operand::new(g, stride).unwrap();
        let c = Grid::dense(m, n);
        self.product(
            [
                (raw(a), side(&ga, m * k)),
                (raw(b), side(&gb.transposed(), k * n)),
            ],
            Operand::new(&c, 0).unwrap(),
            [batch, m, k, n],
        )
    }

    fn matmul_grid(&self, a: &Buf, ga: &Grid, b: &Buf, gb: &Grid, out: &Grid, len: usize) -> Buf {
        let (m, k, n) = (ga.height(), ga.width(), gb.width());
        assert!(
            gb.height() == k && out.height() == m && out.width() == n,
            "matmul grids {ga:?}, {gb:?} and {out:?}"
        );
        match (
            Operand::new(ga, 0),
            Operand::new(&gb.transposed(), 0),
            Operand::new(out, 0),
        ) {
            (Some(sa), Some(sb), Some(so)) if out.offset == 0 && m * n == len => {
                self.product([(raw(a), sa), (raw(b), sb)], so, [1, m, k, n])
            }
            // More than three separate axes, or a result with gaps: the general way.
            _ => {
                let operand = |buf: &Buf, g: &Grid| {
                    let dense = self.gather(buf, &g.view());
                    Grid::dense(g.height(), g.width());
                    dense
                };
                let c = self.matmul_grid(
                    &operand(a, ga),
                    &Grid::dense(m, k),
                    &operand(b, gb),
                    &Grid::dense(k, n),
                    &Grid::dense(m, n),
                    m * n,
                );
                self.scatter(&c, &out.view(), len)
            }
        }
    }

    fn select(&self, a: &Buf, idx: &[u32], width: usize) -> Buf {
        let len = idx.len() * width;
        let table = self.host(idx);
        self.run(SELECT, &[raw(a), table.mem], params([len, width]), len)
    }

    fn select_add(&self, a: &Buf, idx: &[u32], rows: usize, width: usize) -> Buf {
        let (mut table, order) = group_rows(idx, rows);
        table.extend(order);
        let table = self.host(&table);
        self.run(
            SELECT_ADD,
            &[raw(a), table.mem],
            params([rows * width, width, rows]),
            rows * width,
        )
    }

    fn fold(&self, a: &Buf, w: Windows) -> Buf {
        let len = w.n * w.c * w.h * w.w;
        self.run(
            FOLD,
            &[raw(a)],
            params([len, w.c, w.h, w.w, w.kh, w.kw, w.stride, w.lh(), w.lw()]),
            len,
        )
    }
}
