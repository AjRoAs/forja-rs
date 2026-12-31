//! How fast a device can go, measured on it.

use crate::backend::simd::widest_fma;
use crate::backend::{Binary, Buf, Kernel, MatMul, Reduce, Wgsl};
use crate::{DType, Device, Result, attempt};
use crate::rayon::prelude::*;
use std::fmt;
use std::sync::Arc;
use std::time::Instant;

/// The highest rates seen on a device, by programs that do nothing else.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Peaks {
    /// Operations on `F32` per second; a fused multiply-add is two.
    pub flops: f64,
    /// Bytes read or written per second in the memory of the device, by operations too large for
    /// its caches.
    pub bandwidth: f64,
    /// Bytes per second from the host to the device, and back, in ordinary memory of the program.
    /// Where the device computes in that memory they are `bandwidth`.
    pub upload: f64,
    /// The same from the device to the host.
    pub download: f64,
}

/// Multiply-adds of one step of a work item, half of them in each of two groups of sums that do
/// not wait for each other.
const SUMS: usize = 16;
/// Values of the arrays the memory is measured with: 64 MB each.
const VALUES: usize = 1 << 24;

/// One work item keeps 16 sums and adds to each, `param(0)` times, a product.
const C: &str = "\
KERNEL peak_flops(GLOBAL float* o, Params p) {
    ITEM;
    float x = 1.0f + i * 1e-9f, m = AS_FLOAT(PARAM(1));
    float a = x, b = x + 1.0f, c = x + 2.0f, d = x + 3.0f, e = x + 4.0f, f = x + 5.0f, g = x + 6.0f, h = x + 7.0f;
    float q = -a, r = -b, s = -c, t = -d, u = -e, v = -f, w = -g, y = -h;
    for (idx k = 0; k < PARAM(0); k++) {
        a = FMA(a, m, x); b = FMA(b, m, x); c = FMA(c, m, x); d = FMA(d, m, x);
        e = FMA(e, m, x); f = FMA(f, m, x); g = FMA(g, m, x); h = FMA(h, m, x);
        q = FMA(q, m, x); r = FMA(r, m, x); s = FMA(s, m, x); t = FMA(t, m, x);
        u = FMA(u, m, x); v = FMA(v, m, x); w = FMA(w, m, x); y = FMA(y, m, x);
    }
    o[i] = a + b + c + d + e + f + g + h + q + r + s + t + u + v + w + y;
}
";
/// PTX of [`C`] for `compute_50`, built by the test `build_peaks_ptx`.
const PTX: &str = include_str!("../../assets/cuda/peaks.ptx");

const WGSL: &str = "\
let x = vec4<f32>(1.0, 1.1, 1.2, 1.3) + f32(i) * 1e-9;
let m = vec4<f32>(bitcast<f32>(param(1u)));
var a = x; var b = x + 1.0; var c = x + 2.0; var d = x + 3.0;
for (var k = 0u; k < param(0u); k++) {
    a = fma(a, m, x); b = fma(b, m, x); c = fma(c, m, x); d = fma(d, m, x);
}
let s = a + b + c + d;
o[i] = s.x + s.y + s.z + s.w;";

/// Values that the CPU works on at once: 12 registers of the widest kind, enough for two units
/// with a latency of up to 6 cycles.
const LANES: usize = 12 * 16;

#[inline(always)]
fn spin<const FMA: bool>(out: &mut [f32; LANES], steps: usize, m: f32) {
    let mut sums: [[f32; 16]; 12] =
        std::array::from_fn(|r| std::array::from_fn(|c| (r * 16 + c) as f32));
    for _ in 0..steps {
        for s in &mut sums {
            for v in s {
                *v = if FMA { v.mul_add(m, 1.0) } else { *v * m + 1.0 };
            }
        }
    }
    out.copy_from_slice(sums.as_flattened());
}
widest_fma!(spin_wide, spin, (out: &mut [f32; LANES], steps: usize, m: f32));

fn kernel() -> Kernel {
    Kernel {
        name: "peak_flops".into(),
        cpu: Some(Arc::new(|_, params, out| {
            let (steps, m) = (params[0] as usize, f32::from_bits(params[1]));
            out.par_iter_mut().for_each(|o| {
                let mut sums = [0.0; LANES];
                spin_wide(&mut sums, steps, m);
                *o = sums.iter().sum::<f32>().to_bits();
            });
        })),
        wgsl: Some(Wgsl {
            output: "f32".into(),
            inputs: Vec::new(),
            body: WGSL.into(),
            functions: String::new(),
        }),
        c: Some(C.into()),
        ptx: Some(PTX.into()),
    }
}

/// What the build test compiles, and the result it must match.
#[cfg(all(test, feature = "native"))]
pub(crate) fn source() -> (&'static str, &'static str) {
    (C, PTX)
}

impl Peaks {
    /// Measures them, which takes about a second and 200 MB. Other programs on the device lower
    /// the result.
    pub fn measure(device: &Device) -> Result<Peaks> {
        let dev = &device.0;
        let on_host = attempt(|| dev.host(&dev.upload(vec![0])).is_some())?;
        // Seconds of the fastest of some runs of `f`, which each launch enough to outweigh the wait.
        // `f` gives its result to be held until the end: nobody has to compute what is gone.
        let best = |f: &dyn Fn() -> Option<Buf>| -> Result<f64> {
            let mut least = f64::INFINITY;
            for _ in 0..8 {
                device.sync()?;
                let start = Instant::now();
                let made = attempt(f)?;
                device.sync()?;
                least = least.min(start.elapsed().as_secs_f64());
                drop(made);
            }
            Ok(least)
        };

        // The widest loop there is, and a product of matrices, which on some devices is faster.
        let kernel = kernel();
        let (items, lanes) = if on_host {
            (4 * crate::rayon::current_num_threads(), LANES)
        } else {
            (1 << 18, SUMS)
        };
        let per_step = 2 * items * lanes;
        let spin = |steps: u32| dev.custom(&kernel, &[], &[steps, 0.999f32.to_bits()], items);
        let mut flops = 0.0f64;
        if attempt(|| spin(1).is_some())? {
            // Longer until it takes at least 2 ms.
            let mut steps = 256u32;
            loop {
                let seconds = best(&|| spin(steps))?;
                flops = flops.max(per_step as f64 * f64::from(steps) / seconds);
                if seconds > 2e-3 || steps >= 1 << 20 {
                    break;
                }
                steps *= 4;
            }
        }
        let side = 2048;
        let d = MatMul {
            batch: 1,
            m: side,
            k: side,
            n: side,
            ta: false,
            tb: false,
        };
        let square = attempt(|| dev.upload(vec![1e-3f32.to_bits(); side * side]))?;
        let seconds = best(&|| Some(dev.matmul(&square, &square, d)))?;
        flops = flops.max(2.0 * (side as f64).powi(3) / seconds);

        let words = vec![1.0f32.to_bits(); VALUES];
        let bytes = 4.0 * VALUES as f64;
        let mut upload = 0.0f64;
        let mut download = 0.0f64;
        let mut x = attempt(|| dev.upload(vec![0]))?;
        for _ in 0..4 {
            let copy = words.clone();
            device.sync()?;
            let start = Instant::now();
            x = attempt(|| dev.upload(copy))?;
            device.sync()?;
            upload = upload.max(bytes / start.elapsed().as_secs_f64());
            let start = Instant::now();
            drop(attempt(|| dev.download(&x, VALUES))?);
            download = download.max(bytes / start.elapsed().as_secs_f64());
        }
        // Reading alone, and reading two arrays while writing a third.
        let read = best(&|| Some(dev.reduce(DType::F32, Reduce::Sum, &x, 1, VALUES, 1)))?;
        let y = attempt(|| dev.upload(words))?;
        let add =
            best(&|| Some(dev.binary(DType::F32, Binary::Add, &x, &y, &[VALUES], &[1], &[1])))?;
        let bandwidth = (bytes / read).max(3.0 * bytes / add);
        if on_host {
            (upload, download) = (bandwidth, bandwidth);
        }
        Ok(Peaks {
            flops,
            bandwidth,
            upload,
            download,
        })
    }
}

impl fmt::Display for Peaks {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "peaks: {:.0} GFLOP/s, {:.0} GB/s in memory, {:.1} GB/s from the host and {:.1} GB/s to it",
            self.flops / 1e9,
            self.bandwidth / 1e9,
            self.upload / 1e9,
            self.download / 1e9
        )
    }
}
