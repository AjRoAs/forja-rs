//! Convolutions on NVIDIA tensor cores and RDNA 3 matrix units without a copy of the windows:
//! the product of [`units`] with a second matrix whose columns are read from the image.

use super::cublas::{Dense, Types};
use super::half::{dense, winograd_wins};
use super::units::{TENSOR, kind, prelude};
use super::*;

const SOURCE: &str = include_str!("units_conv.c");
/// Products, each with its sum, below which compiling a kernel for one shape is not worth it.
const WORK: usize = 1 << 20;

/// Whether to store the values under a line of each window together, for the few channels of a color image: with the
/// channels of a position apart most of what the tensor cores multiply would be zeros.
fn by_lines(c: &Convolution, four: usize) -> bool {
    let values = c.kernel[2] * c.c;
    let shared = c.kernel[0] * c.kernel[1] > c.stride[0] * c.stride[1];
    c.kernel[2] > 1
        && shared
        && 2 * values.next_multiple_of(four) <= c.kernel[2] * c.c.next_multiple_of(four)
}

impl Native {
    /// Whether [`Native::units_conv`] beats the other ways of a machine without cuDNN, from sweeps on an
    /// RTX 5060 Ti and a Radeon 880M.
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
        if c.out < 32 || c.products() < WORK {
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
        let lines = !wave && by_lines(c, four);
        let [k0, k1, across] = c.kernel;
        // Places of the kernel, and the values of each.
        let k2 = if lines { 1 } else { across };
        let positions = k0 * k1 * k2;
        let stored = (if lines { across * c.c } else { c.c }).next_multiple_of(four);
        let k = positions * stored;
        let plane = c.plane();
        let [depth, height, width] = c.padded();
        let width = if lines { c.windows()?[2] } else { width };
        let volume = depth * height * width;
        let groups = |words: usize| words.div_ceil(self.0.driver.group());

        let shape = format!(
            "{}_{}_{k1}_{across}{}",
            kind(types),
            c.c,
            if lines { "_lines" } else { "" }
        );
        let defines = format!(
            "#define CHANNELS {}\n#define STORED {stored}\n#define K1 {k1}\n#define K2 {k2}\n#define ACROSS {across}\n",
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
        // Words that an item writes.
        let at_once = if lines { 4 } else { 1 };
        let before = c.padding.map(|p| p.0);
        let p = [
            words / at_once,
            volume,
            width,
            height,
            c.size[2],
            c.size[1],
            c.size[0],
            before[2],
            before[1],
            before[0],
            c.stride[2],
            c.dilation[2],
        ];
        self.launch(
            image,
            &[turned.mem, raw(x)],
            params(p),
            groups(words / at_once),
        );
        let words = c.out * k / per;
        let rows = self.alloc(words);
        self.launch(
            filters,
            &[rows.mem, raw(weight)],
            params([words / at_once, positions]),
            groups(words / at_once),
        );

        let out = self.alloc(types.to.words(c.n * c.out * plane));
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
        let [_, down, along] = c.windows()?;
        let [deep, high, wide] = [height * width, width, 1].map(|v| v * stored);
        let steps = [
            c.stride[0] * deep,
            c.stride[1] * high,
            if lines { wide } else { c.stride[2] * wide },
        ];
        let taps = [
            c.dilation[0] * deep,
            c.dilation[1] * high,
            c.dilation[2] * wide,
        ];
        let more = [down, along].into_iter().chain(steps).chain(taps);
        self.launch_tiles(
            product,
            &tile,
            types.to,
            [a, b, to],
            [c.n, c.out, k, plane],
            k.next_multiple_of(16),
            more,
        );
        Some(Arc::new(out))
    }
}
