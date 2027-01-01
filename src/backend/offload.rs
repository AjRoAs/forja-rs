//! Devices that only speed up large matrix products: every NPU here. Tensors stay in host memory
//! and all other operations run on the CPU backend.

use super::cpu::{Cpu, buf, data, scratch};
use super::*;
use crate::Result;
use half::bf16;

/// A device that only multiplies matrices. [`Offload`] makes a [`Backend`] of it.
pub trait MatMulEngine: Send + Sync {
    /// The name of the device, to show.
    fn name(&self) -> String;
    /// What the device computes and what it leaves out, for its name.
    fn scope(&self) -> &'static str {
        "matrix products; other operations on the CPU"
    }
    /// Whether the product is worth sending to the device.
    fn accepts(&self, d: &MatMul) -> bool;
    /// One product; `d.batch` is 1 and `out` has `m * n` elements to overwrite.
    fn product(&self, a: &[f32], b: &[f32], d: MatMul, out: &mut [f32]) -> Result<()>;
    /// The same with `b` in bf16, for devices that compute in it. `None` if this one does not.
    fn product_bf16(
        &self,
        _a: &[f32],
        _b: &[bf16],
        _d: MatMul,
        _out: &mut [f32],
    ) -> Option<Result<()>> {
        None
    }
    /// The same with both matrices and the result in bf16, whose sums are rounded once.
    fn product_all_bf16(&self, _a: &[bf16], _b: &[bf16], _d: MatMul, _out: &mut [bf16]) -> Option<Result<()>> {
        None
    }
    /// The engine compiling whole graphs, for runtimes that take them.
    fn graph_engine(&self) -> Option<&dyn crate::graph::Engine> {
        None
    }
}

/// Entry condition for engines that compile a graph per shape. An estimate: these devices have
/// not been measured.
pub(crate) fn large_product(d: &MatMul) -> bool {
    d.m.min(d.k).min(d.n) >= 64 && d.m * d.k * d.n >= 1 << 24
}

/// A [`MatMulEngine`] as a device: it takes the products that it accepts, and the CPU does the
/// rest.
pub struct Offload<E>(pub E);

impl<E: MatMulEngine> Backend for Offload<E> {
    fn name(&self) -> String {
        format!("{} ({})", self.0.name(), self.0.scope())
    }
    fn computes_64(&self) -> bool {
        Cpu.computes_64()
    }
    fn matmul(&self, a: &Buf, b: &Buf, d: MatMul) -> Buf {
        let _span = crate::profile::host("matmul");
        if !self.0.accepts(&d) {
            return Cpu.matmul(a, b, d);
        }
        let (a, b) = (data(a), data(b));
        let mut out = scratch(d.batch * d.m * d.n);
        for (i, c) in out.chunks_mut(d.m * d.n).enumerate() {
            let (a, b) = (
                &a[i * d.m * d.k..][..d.m * d.k],
                &b[i * d.k * d.n..][..d.k * d.n],
            );
            self.0
                .product(a, b, MatMul { batch: 1, ..d }, c)
                .unwrap_or_else(|e| crate::failure::fail(crate::Error::Device(format!("{} failed on {d:?}: {e}", self.0.name()))));
        }
        buf(out)
    }
    /// Weights in `BF16` go to the device as they are if its engine takes them. Others are widened
    /// for it, unless the product is too small to send.
    fn matmul_packed(&self, a: &Buf, w: &Buf, ty: DType, mkn: [usize; 3]) -> Option<Buf> {
        let _span = crate::profile::host("matmul_packed");
        let [m, k, n] = mkn;
        let d = MatMul {
            batch: 1,
            m,
            k,
            n,
            ta: false,
            tb: true,
        };
        if !self.0.accepts(&d) {
            return Cpu.matmul_packed(a, w, ty, mkn);
        }
        if ty != DType::BF16 {
            return None;
        }
        let (a, w) = (&data(a)[..m * k], bytemuck::cast_slice(data(w)));
        let mut out = scratch(m * n);
        self.0
            .product_bf16(a, &w[..n * k], d, &mut out)?
            .unwrap_or_else(|e| crate::failure::fail(crate::Error::Device(format!("{} failed on {d:?}: {e}", self.0.name()))));
        Some(buf(out))
    }
    fn matmul_half(&self, a: &Buf, b: &Buf, types: [DType; 2], d: MatMul) -> Option<Buf> {
        if types != [DType::BF16; 2] || d.batch != 1 || !self.0.accepts(&d) {
            return Cpu.matmul_half(a, b, types, d);
        }
        let _span = crate::profile::host("matmul_half");
        fn bf16s(b: &Buf, len: usize) -> &[bf16] {
            &bytemuck::cast_slice(data(b))[..len]
        }
        let mut out = scratch(DType::BF16.words(d.m * d.n));
        let to = &mut bytemuck::cast_slice_mut(&mut out)[..d.m * d.n];
        self.0
            .product_all_bf16(bf16s(a, d.m * d.k), bf16s(b, d.k * d.n), d, to)?
            .unwrap_or_else(|e| crate::failure::fail(crate::Error::Device(format!("{} failed on {d:?}: {e}", self.0.name()))));
        Some(buf(out))
    }
    fn memory(&self) -> Option<crate::DeviceMemory> {
        Cpu.memory()
    }
    fn upload(&self, words: Vec<u32>) -> Buf {
        Cpu.upload(words)
    }
    fn download(&self, a: &Buf, words: usize) -> Vec<u32> {
        Cpu.download(a, words)
    }
    fn download_part(&self, a: &Buf, at: usize, words: usize) -> Option<Vec<u32>> {
        Cpu.download_part(a, at, words)
    }
    fn host<'a>(&self, a: &'a Buf) -> Option<&'a [u32]> {
        Cpu.host(a)
    }
    fn concat(&self, a: &Buf, b: &Buf, outer: usize, na: usize, nb: usize) -> Option<Buf> {
        Cpu.concat(a, b, outer, na, nb)
    }
    fn cast(&self, a: &Buf, from: DType, to: DType, len: usize) -> Buf {
        Cpu.cast(a, from, to, len)
    }
    fn unary(&self, op: Unary, a: &Buf, len: usize) -> Buf {
        Cpu.unary(op, a, len)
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
        Cpu.binary(ty, op, a, b, shape, sa, sb)
    }
    fn reduce(&self, ty: DType, op: Reduce, a: &Buf, outer: usize, n: usize, inner: usize) -> Buf {
        Cpu.reduce(ty, op, a, outer, n, inner)
    }
    fn arg_extreme(&self, ty: DType, a: &Buf, outer: usize, n: usize, inner: usize, min: bool) -> Option<Buf> {
        Cpu.arg_extreme(ty, a, outer, n, inner, min)
    }
    fn norm_rows(&self, a: &Buf, s: &RowNorm) -> Option<Buf> {
        Cpu.norm_rows(a, s)
    }
    fn aggregate(&self, a: &Buf, s: &Aggregate) -> Option<Buf> {
        Cpu.aggregate(a, s)
    }
    fn gather(&self, a: &Buf, view: &View) -> Buf {
        Cpu.gather(a, view)
    }
    fn scatter(&self, a: &Buf, view: &View, len: usize) -> Buf {
        Cpu.scatter(a, view, len)
    }
    fn select(&self, a: &Buf, idx: &[u32], width: usize) -> Buf {
        Cpu.select(a, idx, width)
    }
    fn select_indexed(&self, a: &Buf, idx: &Buf, count: usize, width: usize) -> Option<Buf> {
        Cpu.select_indexed(a, idx, count, width)
    }
    fn select_reduce(&self, op: Reduce, a: &Buf, idx: &[u32], rows: usize, width: usize) -> Buf {
        Cpu.select_reduce(op, a, idx, rows, width)
    }
    fn argsort(&self, keys: &Buf, lines: usize, n: usize) -> Option<Buf> {
        Cpu.argsort(keys, lines, n)
    }
    fn sort(&self, a: &Buf, s: &Sort) -> Option<[Buf; 2]> {
        Cpu.sort(a, s)
    }
    fn number_runs(&self, ty: DType, sorted: &Buf, n: usize) -> Option<Buf> {
        Cpu.number_runs(ty, sorted, n)
    }
    fn undo_sort(&self, order: &Buf, run: &Buf, n: usize, runs: usize) -> Option<[Buf; 2]> {
        Cpu.undo_sort(order, run, n, runs)
    }
    fn scan(&self, a: &Buf, s: &Scan) -> Option<Buf> {
        Cpu.scan(a, s)
    }
    fn running_extreme(&self, ty: DType, a: &Buf, shape: [usize; 3], min: bool) -> Option<[Buf; 2]> {
        Cpu.running_extreme(ty, a, shape, min)
    }
    fn fold(&self, a: &Buf, f: Fold) -> Buf {
        Cpu.fold(a, f)
    }
    fn custom(&self, k: &Kernel, inputs: &[&Buf], params: &[u32], out_words: usize) -> Option<Buf> {
        Cpu.custom(k, inputs, params, out_words)
    }
    fn softmax(&self, a: &Buf, outer: usize, n: usize, inner: usize, log: bool) -> Option<Buf> {
        Cpu.softmax(a, outer, n, inner, log)
    }
    fn conv2d(&self, x: &Buf, weight: &Buf, c: Conv) -> Option<Buf> {
        Cpu.conv2d(x, weight, c)
    }
    fn conv2d_input_grad(&self, g: &Buf, weight: &Buf, c: Conv) -> Option<Buf> {
        Cpu.conv2d_input_grad(g, weight, c)
    }
    fn conv2d_weight_grad(&self, g: &Buf, x: &Buf, c: Conv) -> Option<Buf> {
        Cpu.conv2d_weight_grad(g, x, c)
    }
    fn convolution(&self, a: &Buf, b: &Buf, c: &Convolution, pass: Pass) -> Option<Buf> {
        Cpu.convolution(a, b, c, pass)
    }
    fn resample(&self, a: &Buf, planes: usize, axes: [&Taps; 2], factor: f32) -> Option<Buf> {
        Cpu.resample(a, planes, axes, factor)
    }
    fn max_pool2d(&self, x: &Buf, w: Windows) -> Option<Buf> {
        Cpu.max_pool2d(x, w)
    }
    fn max_pool2d_grad(&self, x: &Buf, y: &Buf, g: &Buf, w: Windows) -> Option<Buf> {
        Cpu.max_pool2d_grad(x, y, g, w)
    }
    fn normalize_scaled(&self, a: &Buf, rows: usize, n: usize, eps: f32, s: Scaling) -> Option<Buf> {
        Cpu.normalize_scaled(a, rows, n, eps, s)
    }
    fn normalize(&self, a: &Buf, rows: usize, n: usize, eps: f32) -> Option<Buf> {
        Cpu.normalize(a, rows, n, eps)
    }
    fn convolve(&self, a: &Buf, b: &Buf, f: Fold, out_groups: [usize; 2], pass: Pass) -> Option<Buf> {
        Cpu.convolve(a, b, f, out_groups, pass)
    }
    fn depthwise(&self, a: &Buf, b: &Buf, f: Fold, pass: Pass) -> Option<Buf> {
        Cpu.depthwise(a, b, f, pass)
    }
    fn optimize(&self, s: &super::Step, w: &mut Buf, states: &mut [&mut Buf], g: &Buf, len: usize) -> bool {
        Cpu.optimize(s, w, states, g, len)
    }
    fn binary_into(&self, op: Binary, a: &mut Buf, b: &Buf, shape: &[usize], sb: &[usize]) -> bool {
        Cpu.binary_into(op, a, b, shape, sb)
    }
    fn write(&self, dst: &mut Buf, src: &Buf, view: &View) -> bool {
        Cpu.write(dst, src, view)
    }
    fn attention(&self, q: &Buf, k: &Buf, v: &Buf, a: &Attention) -> Option<Buf> {
        Cpu.attention(q, k, v, a)
    }
    fn attention_rows(&self, q: &Buf, k: &Buf, v: &Buf, at: &Buf, a: &RowAttention) -> Option<Buf> {
        Cpu.attention_rows(q, k, v, at, a)
    }
    fn write_rows(&self, dst: &mut Buf, src: &Buf, at: &Buf, sizes: [usize; 4]) -> bool {
        Cpu.write_rows(dst, src, at, sizes)
    }
    fn rms_norm(&self, x: &Buf, scale: Option<&Buf>, rows: usize, n: usize, eps: f32) -> Option<Buf> {
        Cpu.rms_norm(x, scale, rows, n, eps)
    }
    fn rope(&self, x: &Buf, cos: &Buf, sin: &Buf, r: &Rotary) -> Option<Buf> {
        Cpu.rope(x, cos, sin, r)
    }
    fn compare(&self, ty: DType, how: Relation, xy: [&Buf; 2], shape: &[usize], sx: &[usize], sy: &[usize]) -> Option<Buf> {
        Cpu.compare(ty, how, xy, shape, sx, sy)
    }
    fn choose(&self, c: &Buf, ab: [&Buf; 2], shape: &[usize], strides: [&[usize]; 3]) -> Option<Buf> {
        Cpu.choose(c, ab, shape, strides)
    }
    fn curve(&self, c: Bent, x: &Buf, g: Option<&Buf>, len: usize) -> Option<Buf> {
        Cpu.curve(c, x, g, len)
    }
    fn pair(&self, f: Pair, xy: [&Buf; 2], at: [usize; 2], shape: &[usize], sx: &[usize], sy: &[usize]) -> Option<Buf> {
        Cpu.pair(f, xy, at, shape, sx, sy)
    }
    fn halves(&self, f: Small, ty: DType, x: &Buf, y: Option<&Buf>, len: usize) -> Option<Buf> {
        Cpu.halves(f, ty, x, y, len)
    }
    fn swiglu(&self, gate: &Buf, up: &Buf, len: usize) -> Option<Buf> {
        Cpu.swiglu(gate, up, len)
    }
    fn gated_delta(&self, qkv: [&Buf; 3], gates: [&Buf; 2], state: &Buf, d: Delta) -> Option<Buf> {
        Cpu.gated_delta(qkv, gates, state, d)
    }
    fn selective_scan(&self, udbc: [&Buf; 4], a: &Buf, state: &Buf, s: Selective) -> Option<Buf> {
        Cpu.selective_scan(udbc, a, state, s)
    }
    fn lstm_cell(&self, gates: &Buf, c: &Buf, peephole: Option<&Buf>, batch: usize, hidden: usize) -> Option<Buf> {
        Cpu.lstm_cell(gates, c, peephole, batch, hidden)
    }
    fn recurrent(&self, z: &Buf, w: &Buf, bias: &Buf, state: [&Buf; 2], r: Recurrence) -> Option<Buf> {
        Cpu.recurrent(z, w, bias, state, r)
    }
    fn recurrent_grad(&self, kept: &Buf, w: &Buf, grad: &Buf, r: Recurrence) -> Option<Buf> {
        Cpu.recurrent_grad(kept, w, grad, r)
    }
    fn recurrent_kept(&self, z: &Buf, w: &Buf, bias: &Buf, state: [&Buf; 2], r: Recurrence) -> Option<[Buf; 2]> {
        Cpu.recurrent_kept(z, w, bias, state, r)
    }
    fn recurrent_kept_grad(&self, kept: &Buf, w: &Buf, grad: &Buf, r: Recurrence) -> Option<[Buf; 3]> {
        Cpu.recurrent_kept_grad(kept, w, grad, r)
    }
    fn graph_engine(&self) -> Option<&dyn crate::graph::Engine> {
        self.0.graph_engine()
    }
}
