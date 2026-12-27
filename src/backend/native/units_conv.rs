//! Convolutions on NVIDIA tensor cores and RDNA 3 matrix units without a copy of the windows:
//! the product of [`units`] with a second matrix whose columns are read from the image.

use super::cublas::{Dense, Types};
use super::half::{dense, winograd_wins};
use super::units::{TENSOR, kind, prelude};
use super::*;

const SOURCE: &str = include_str!("units_conv.c");
/// Products, each with its sum, below which compiling a kernel for one shape is not worth it.
const WORK: usize = 1 << 20;
/// Fewest filters for the tiles of the tensor cores.
pub(super) const FILTERS: usize = 32;

/// Whether to store the values under a line of each window together, for the few channels of a color image: with the
/// channels of a position apart most of what the tensor cores multiply would be zeros.
fn by_lines(c: &Convolution, four: usize) -> bool {
    let values = c.kernel[2] * c.c;
    let shared = c.kernel[0] * c.kernel[1] > c.stride[0] * c.stride[1];
    c.kernel[2] > 1
        && shared
        && 2 * values.next_multiple_of(four) <= c.kernel[2] * c.c.next_multiple_of(four)
}

/// Where the values of an image and of the kernels are once the channels of each position are together.
pub(super) struct Geometry {
    lines: bool,
    /// Positions of the kernel, and the values of each, with zeros up to a multiple of four words.
    positions: usize,
    pub stored: usize,
    /// How far apart the positions of the padded image are that some window reads.
    pub apart: [usize; 3],
    /// Between windows and between positions of the kernel, counted in those.
    stride: [usize; 3],
    dilation: [usize; 3],
    /// How many of them there are.
    size: [usize; 3],
}

impl Geometry {
    /// With `four` elements in four words. `lines`: whether lines of the windows may go together.
    pub fn new(c: &Convolution, four: usize, lines: bool) -> Option<Geometry> {
        let lines = lines && by_lines(c, four);
        let (windows, [k0, k1, across]) = (c.windows()?, c.kernel);
        let apart = std::array::from_fn(|d| match c.kernel[d] {
            _ if lines => 1,
            1 => c.stride[d],
            _ => gcd(c.stride[d], c.dilation[d]),
        });
        let [stride, dilation] =
            [c.stride, c.dilation].map(|v| std::array::from_fn(|d| v[d] / apart[d]));
        let mut size = std::array::from_fn(|d| {
            (windows[d] - 1) * stride[d] + (c.kernel[d] - 1) * dilation[d] + 1
        });
        if lines {
            size[2] = windows[2];
        }
        Some(Geometry {
            lines,
            positions: k0 * k1 * if lines { 1 } else { across },
            stored: (if lines { across * c.c } else { c.c }).next_multiple_of(four),
            apart,
            stride,
            dilation,
            size,
        })
    }
    /// The inner axis of the product.
    pub fn inner(&self) -> usize {
        self.positions * self.stored
    }
    /// Positions of an image.
    pub fn volume(&self) -> usize {
        self.size.iter().product()
    }
}

fn gcd(a: usize, b: usize) -> usize {
    if b == 0 { a } else { gcd(b, a % b) }
}

impl Native {
    /// Whether [`Native::units_conv`] beats the other ways of a machine without cuDNN in half precision, from sweeps on
    /// an RTX 5060 Ti and a Radeon 880M. For TF32 see `cost.rs`.
    pub(super) fn units_conv_pays(&self, c: &Convolution) -> bool {
        if self.0.driver.wave_matrix() {
            // One fragment must not cross a pixel. For fewer taps or many filters
            // the extra reads by each wave cost more than copying the windows.
            return c.c >= 64
                && c.c.is_multiple_of(16)
                && matches!(c.out, 64 | 128)
                && c.kernel == [3; 3]
                && c.stride == [1; 3]
                && c.dilation == [1; 3]
                && c.products() >= WORK;
        }
        // Fewer filters leave most of a tile empty.
        if c.out < FILTERS || c.products() < WORK {
            return false;
        }
        let many = c.c.max(c.out) > 256;
        let winograd = c.kernel == [1, 3, 3] && c.stride == [1; 3] && winograd_wins(c);
        // cuBLAS multiplies faster, and with many filters a copy of a few positions pays.
        let library = self.units().is_some_and(|u| u.library());
        let copy = library && (2..=9).contains(&c.kernel.iter().product::<usize>());
        !(many && (winograd || copy))
    }

    /// Whether [`Native::units_conv`] stores lines of windows for `F16` and `BF16` and beats cuDNN, which takes up to 1.65
    /// times as long. Not with one channel, nor with 32 filters: they fill half of a tile, and it took twice as long.
    pub(super) fn units_lines_pay(&self, c: &Convolution) -> bool {
        !self.0.driver.wave_matrix()
            && c.groups == 1
            && c.c >= 3
            && by_lines(c, 8)
            && self.units_conv_pays(c)
            && c.out.next_multiple_of(64) * 3 <= c.out * 4
    }

    /// [`Backend::conv`] forward with operands of `types` and one group. `None` without tensor cores or
    /// a compiler: the kernels depend on the shape.
    pub(super) fn units_conv(
        &self,
        x: &Buf,
        weight: &Buf,
        types: Types,
        c: &Convolution,
    ) -> Option<Buf> {
        let wave = self.0.driver.wave_matrix();
        if (!wave && self.0.driver.instruction() != Some(Instruction::Tensor))
            || c.groups != 1
            || !c.fits()
        {
            return None;
        }
        let (four, per) = if types.tf32 { (4, 1) } else { (8, 2) };
        let geometry = Geometry::new(c, four, !wave)?;
        let (k, volume) = (geometry.inner(), geometry.volume());
        let Geometry {
            lines,
            positions,
            stored,
            apart,
            stride,
            dilation,
            size: [depth, height, width],
        } = geometry;
        let [k0, k1, across] = c.kernel;
        let k2 = if lines { 1 } else { across };
        let (plane, windows) = (c.plane(), c.windows()?);
        let groups = |words: usize| words.div_ceil(self.0.driver.group());

        // Channels that the inner axis takes of each position before the next one: what a tile reads at once.
        let block = if !wave && stored.is_multiple_of(16 * per) {
            16 * per
        } else {
            stored
        };
        let shape = format!(
            "{}_{}_{k0}_{k1}_{across}{}",
            kind(types),
            c.c,
            if lines { "_lines" } else { "" }
        );
        let defines = format!(
            "#define CHANNELS {}\n#define STORED {stored}\n#define BLOCK {block}\n#define POSITIONS {positions}\n#define K1 {k1}\n#define K2 {k2}\n#define ACROSS {across}\n",
            c.c
        );
        let make = |name: &str, text: &str| {
            let name = format!("units_{name}_{shape}");
            let source = || format!("{defines}{}\n{SOURCE}\n{text}({name})\n", prelude(types));
            self.kernel_named(&name, |name| Kernel {
                name: name.into(),
                c: Some(source()),
                ..Default::default()
            })
        };
        let (image, filters) = if lines {
            (
                make("image", "IMAGE_LINES")?,
                make("filters", "FILTER_LINES")?,
            )
        } else {
            (make("image", "IMAGE")?, make("filters", "FILTERS")?)
        };
        let tile = if wave {
            units::Tile {
                rows: 64,
                cols: 256,
                team: 256,
                items: 256,
            }
        } else {
            TENSOR
        };
        let prefix = if wave { "wave" } else { "units" };
        let name = format!("{prefix}_windows_{}_{}_{shape}", tile.rows, tile.cols);
        let product = self.kernel_named(&name, |name| {
            if wave {
                let body = include_str!("wave_conv.c");
                let source = format!(
                    "{defines}{}\n{}\n#define CONV {name}\n{body}",
                    prelude(types),
                    include_str!("wave.c")
                );
                return Kernel {
                    name: name.into(),
                    c: Some(source),
                    ..Default::default()
                };
            }
            let text = tile.text(name, [true; 2]);
            let c = format!("#define WINDOWS\n{defines}{}\n{text}\n", prelude(types));
            Kernel {
                name: name.into(),
                c: Some(c),
                ..Default::default()
            }
        })?;

        let words = c.n * volume * stored / per;
        let turned = self.alloc(words);
        // Words that an item writes of the filters.
        let at_once = if lines { 4 } else { 1 };
        let before = c.padding.map(|p| p.0);
        let runs = width.div_ceil(8 * per);
        let (items, whole, across) = if lines {
            (words / 4, volume, [c.stride[2], c.dilation[2]])
        } else {
            (
                c.n * depth * height * runs * 8 * per * stored / four,
                depth * height,
                [apart[2], apart[1]],
            )
        };
        let p = [
            items, whole, width, height, c.size[2], c.size[1], c.size[0], before[2], before[1],
            before[0], across[0], across[1], apart[0], runs,
        ];
        self.launch(image, &[turned.mem, raw(x)], params(p), groups(items));
        let words = c.out * k / per;
        let rows = self.alloc(words);
        self.launch(
            filters,
            &[rows.mem, raw(weight)],
            params([words / at_once, positions]),
            groups(words / at_once),
        );

        let part = if wave {
            k.next_multiple_of(16)
        } else {
            units::inner_part(self.at_once(), tile.count(c.n, c.out, plane), k)
        };
        let parts = k.div_ceil(part);
        // Parts are summed in `F32`.
        let made = if parts > 1 { DType::F32 } else { types.to };
        let out = self.alloc(made.words(c.n * parts * c.out * plane));
        let a = Dense {
            batch: 0,
            ..dense(rows.mem, c.out, k, false)
        };
        let b = Dense {
            mem: turned.mem,
            at: 0,
            row: 0,
            batch: volume * stored,
            flip: true,
        };
        let to = dense(out.mem, c.out, plane, false);
        let [_, down, along] = windows;
        let [deep, high, wide] = [height * width, width, 1].map(|v| v * stored);
        let steps = [
            stride[0] * deep,
            stride[1] * high,
            if lines { wide } else { stride[2] * wide },
        ];
        let taps = [dilation[0] * deep, dilation[1] * high, dilation[2] * wide];
        let more = [down, along].into_iter().chain(steps).chain(taps);
        self.launch_tiles(
            product,
            &tile,
            made,
            [a, b, to],
            [c.n, c.out, k, plane],
            part,
            more,
        );
        let out: Buf = Arc::new(out);
        if parts == 1 {
            return Some(out);
        }
        let len = c.out * plane;
        let y = self.reduce(DType::F32, Reduce::Sum, &out, c.n, parts, len);
        Some(if types.to == DType::F32 {
            y
        } else {
            self.cast(&y, DType::F32, types.to, c.n * len)
        })
    }
}
