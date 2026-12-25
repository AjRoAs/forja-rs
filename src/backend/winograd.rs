//! The geometry of convolutions by the method of Winograd: which values each tile has. The kernels are
//! in `native/conv.c` and `gpu/tiled.rs`.

use super::Convolution;

/// How one axis of an image is cut into tiles of 6 values that give `outs` of the other side.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Axis {
    pub size: usize,
    pub outs: usize,
    pub kernel: usize,
    pub stride: usize,
    pub dilation: usize,
    pub padding: usize,
    /// Taps of a phase of the kernel, 1 on an axis that is left as it is.
    pub taps: usize,
}

/// Where the values of a side are: see `first_of` in conv.c.
#[derive(Clone, Copy)]
pub(crate) struct Place {
    pub size: usize,
    pub step: usize,
    pub residues: usize,
    pub phases: usize,
    /// Wraps around below 0.
    pub offset: usize,
}

impl Axis {
    pub fn flat(&self) -> bool {
        self.taps == 1
    }
    /// Outputs of a tile.
    pub fn gives(&self) -> usize {
        if self.flat() { 1 } else { 7 - self.taps }
    }
    pub fn image(&self) -> Place {
        Place {
            size: self.size,
            step: self.stride * self.dilation,
            residues: self.dilation,
            phases: self.stride,
            offset: self.padding,
        }
    }
    pub fn result(&self) -> Place {
        Place { size: self.outs, step: self.dilation, residues: self.dilation, phases: 1, offset: 0 }
    }
    /// The result as what the gradient of the image reads.
    fn gradient(&self) -> Place {
        Place { offset: self.dilation * (self.taps - 1), ..self.result() }
    }
    /// Tiles that cover the result, or the image if `back`.
    pub fn tiles(&self, back: bool) -> usize {
        let outs = if back { (self.size + self.padding).div_ceil(self.stride) } else { self.outs };
        outs.div_ceil(self.gives() * self.dilation) * self.dilation
    }
}

/// A convolution without groups by the method of Winograd: 6 products along an axis give 4 outputs
/// of 3 taps, 5 of 2, 3 of 4 or 2 of 5. With stride 2 the even and the odd pixels are channels of
/// their own, each with its half of the kernel. Kernels of one row are transformed along the other
/// axis alone. A third axis stays as it is: its taps are more channels of the products.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Winograd {
    pub n: usize,
    pub c: usize,
    pub out: usize,
    pub axes: [Axis; 2],
    /// Slices of the image, their padding before, slices of the result, taps, dilation and slices of
    /// the padded image.
    pub depth: [usize; 6],
}

/// One side of the products: channels with their phases, slices, how many of them there are, and
/// their offset.
pub(crate) struct Side {
    pub places: [Place; 2],
    pub channels: usize,
    pub depth: usize,
    pub slices: usize,
    pub offset: usize,
}

impl Winograd {
    pub fn new(c: &Convolution) -> Option<Winograd> {
        let outs = c.windows()?;
        let axis = |d: usize| {
            let (kernel, stride, dilation) = (c.kernel[d], c.stride[d], c.dilation[d]);
            let taps = kernel.div_ceil(stride);
            let fits = stride <= 2 && (stride == 1 || dilation == 1) && taps <= 5;
            // A lone tap on the phase of one stays a kernel of two.
            let taps = if d == 1 && kernel == 1 && stride == 1 { 1 } else { taps.max(2) };
            fits.then_some(Axis {
                size: c.size[d],
                outs: outs[d],
                kernel,
                stride,
                dilation,
                padding: c.padding[d].0,
                taps,
            })
        };
        let (down, across) = (axis(1)?, axis(2)?);
        // The gradient of the image goes through strides only along the two axes.
        let plain = c.groups == 1 && c.stride[0] == 1 && c.kernel[2] > 1;
        let after = c.size[0] + c.padding[0].0 + c.padding[0].1;
        plain.then_some(Winograd {
            n: c.n,
            c: c.c,
            out: c.out,
            axes: [down, across],
            depth: [c.size[0], c.padding[0].0, outs[0], c.kernel[0], c.dilation[0], after],
        })
    }

    pub fn points(&self) -> usize {
        if self.axes[0].flat() { 6 } else { 36 }
    }
    pub fn phases(&self) -> usize {
        self.axes[0].stride * self.axes[1].stride
    }
    /// Tiles down and across.
    pub fn tiles(&self, back: bool) -> [usize; 2] {
        self.axes.map(|a| a.tiles(back))
    }
    pub fn image(&self) -> Side {
        let [slices, offset, .., padded] = self.depth;
        Side { places: self.axes.map(|a| a.image()), channels: self.c * self.phases(), depth: padded, slices, offset }
    }
    pub fn result(&self) -> Side {
        let slices = self.depth[2];
        Side { places: self.axes.map(|a| a.result()), channels: self.out, depth: slices, slices, offset: 0 }
    }
    /// What the products go from and to, for the result or, if `back`, for the gradient of the image.
    pub fn sides(&self, back: bool) -> [Side; 2] {
        if !back {
            return [self.image(), self.result()];
        }
        let [size, before, outs, taps, dilation, _] = self.depth;
        let span = dilation * (taps - 1);
        let from = Side {
            places: self.axes.map(|a| a.gradient()),
            depth: size + span,
            offset: span.wrapping_sub(before),
            slices: outs,
            ..self.result()
        };
        [from, Side { depth: size, offset: 0, ..self.image() }]
    }
    /// Products for each one of the convolution as it is written.
    pub fn share(&self) -> f64 {
        let one = |a: &Axis| {
            let points = if a.flat() { 1.0 } else { 6.0 };
            points * a.stride as f64 / (a.gives() * a.kernel) as f64
        };
        self.axes.iter().map(one).product()
    }
}
