//! Convolutions in `F16` on AMD, whose cards multiply two pairs of them at a time, without a copy of
//! the windows. rocBLAS multiplies faster, but only matrices that are in memory: with large kernels
//! writing the windows takes far longer than the products.

use super::*;

const SOURCE: &str = include_str!("implicit.c");

impl Native {
    /// [`Backend::conv`] forward with operands in `F16` and the result in `to`. `None` where it does not
    /// pay.
    pub(super) fn implicit_conv(
        &self,
        x: &Buf,
        weight: &Buf,
        to: DType,
        c: &Convolution,
    ) -> Option<Buf> {
        // With the kernel of one element the image is already the matrix.
        let pays = c.groups == 1 && c.kernel != [1; 3] && FILTERS.contains(&c.out) && c.products() >= WORK;
        if !self.0.driver.pairs() || !pays || !c.fits() || transforms_win(c) && c.c > TRANSFORMED {
            return None;
        }
        let out = match to {
            DType::F16 => "_Float16",
            DType::F32 => "float",
            _ => return None,
        };
        let side = self.0.driver.group().isqrt();
        let (plane, pairs) = (c.plane(), c.taps().div_ceil(2));
        // From sweeps on a Radeon 880M. Rows past the end of the result cost as much as the others, and
        // more pairs at a time (5 to 15) were slower.
        let (tm, tn) = if c.out <= 4 * side { (4, 8) } else { (8, 4) };
        let bk = 4;
        let [k0, k1, k2] = c.kernel;
        // The sizes of the kernel are part of the source: divisions by them are then cheap.
        let shape = format!("{tm}{tn}{bk}_{}_{k0}_{k1}_{k2}_{out}", c.c);
        let kernel = |name: &str| {
            let name = format!("{name}_{shape}");
            let defines = [
                ("CH", c.c),
                ("K0", k0),
                ("K1", k1),
                ("K2", k2),
                ("TM", tm),
                ("TN", tn),
                ("BK", bk),
            ];
            let mut source: String = defines
                .iter()
                .map(|(n, v)| format!("#define {n} {v}\n"))
                .collect();
            source += &format!(
                "#define OUT {out}\n#define FILTERS implicit_filters_{shape}\n#define CONV implicit_windows_{shape}\n#define PAD implicit_pad_{shape}\n"
            );
            self.kernel_named(&name, |name| Kernel {
                name: name.into(),
                c: Some(source + SOURCE),
                ..Default::default()
            })
        };
        let (filters, product) = (kernel("implicit_filters")?, kernel("implicit_windows")?);
        let group = self.0.driver.group();
        let windows = c.windows()?;
        let [depth, height, width] = c.padded();
        // Rows of whole words, which a kernel can write.
        let (words, slice) = (width.div_ceil(2), height * width.next_multiple_of(2));
        let volume = depth * slice;
        let padded;
        let image = if c.padding == [(0, 0); 3] && width.is_multiple_of(2) {
            raw(x)
        } else {
            let len = c.n * c.c * volume / 2;
            padded = self.alloc(len);
            let before = c.padding.map(|p| p.0);
            let p = [
                words,
                height,
                depth,
                c.n * c.c,
                c.size[2],
                c.size[1],
                c.size[0],
                before[2],
                before[1],
                before[0],
            ];
            self.launch(
                kernel("implicit_pad")?,
                &[padded.mem, raw(x)],
                params(p),
                len.div_ceil(group),
            );
            padded.mem
        };
        let rows = c.out.next_multiple_of(4);
        let len = pairs * rows + 2 * pairs;
        let turned = self.alloc(len);
        let p = [pairs, rows, c.out, volume, slice, 2 * words]
            .into_iter()
            .chain(c.dilation);
        self.launch(
            filters,
            &[turned.mem, raw(weight)],
            params(p),
            len.div_ceil(group),
        );
        let (gx, gy) = (plane.div_ceil(side * tn), c.out.div_ceil(side * tm));
        let y = self.alloc(to.words(c.n * c.out * plane));
        let head = [
            c.out,
            plane,
            pairs,
            rows,
            gx,
            gy,
            volume,
            slice,
            2 * words,
            windows[1],
            windows[2],
        ];
        self.launch(
            product,
            &[y.mem, turned.mem, image],
            params(head.into_iter().chain(c.stride)),
            c.n * gx * gy,
        );
        Some(Arc::new(y))
    }
}

/// Filters for which no copy pays, from sweeps on a Radeon 880M with kernels of 3 to 9. With more of them
/// each window that rocBLAS gets is multiplied often enough to pay for its copy, and with fewer most of a
/// tile stays empty.
const FILTERS: std::ops::RangeInclusive<usize> = 8..=128;
/// Products, each with its sum, below which compiling a kernel for one shape is not worth it.
const WORK: usize = 1 << 20;
/// Channels up to which this beats the method of Winograd along three axes.
const TRANSFORMED: usize = 48;

/// Whether the method of Winograd takes the convolution along three axes, where it saves most: it beats
/// even the products of rocBLAS.
fn transforms_win(c: &Convolution) -> bool {
    c.kernel == [3; 3] && c.stride == [1; 3] && c.dilation == [1; 3]
}

/// Whether rocBLAS multiplies copied windows of `F16` or `BF16` sooner than the kernels of forja do in
/// `F32`.
pub(super) fn copy_pays(c: &Convolution) -> bool {
    c.worth_copying() || c.groups == 1 && c.out > *FILTERS.end() && !transforms_win(c)
}
