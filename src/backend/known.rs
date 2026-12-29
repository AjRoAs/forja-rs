//! The kernels of forja's own that go through [`Backend::custom`](super::Backend::custom), by name,
//! for a backend that passes operations on to another process: it sends the name instead of the
//! code, and whoever runs it checks first that the kernel stays inside its buffers, which kernels
//! on CUDA, HIP and OpenCL do not do by themselves.

use super::{Kernel, activations, blocks, fft, flags, movement, paired, random, sequences, window};

/// A kernel of forja and what it needs.
pub struct KnownKernel {
    /// The kernel, in the forms that [`Backend::custom`](super::Backend::custom) takes.
    pub kernel: &'static Kernel,
}

impl KnownKernel {
    /// Whether a launch with inputs of so many words, these parameters and `out` words of result
    /// only touches what is there. `host`: on a device that runs the CPU form.
    pub fn fits(&self, inputs: &[usize], params: &[u32], out: usize, host: bool) -> bool {
        let name = &self.kernel.name;
        let fits = if name.starts_with("fft_") {
            fft::fits(name, inputs, params, out)
        } else if name.starts_with("block_") {
            blocks::fits(name, inputs, params, out, host)
        } else if name.starts_with("random_") {
            Some(random::fits(name, inputs, params, out))
        } else if name.starts_with("move_") {
            movement::fits(name, inputs, params, out)
        } else if name.starts_with("window_") {
            window::fits(name, inputs, params, out)
        } else if name.starts_with("act_") {
            activations::fits(name, inputs, params, out)
        } else if name.starts_with("paired_") {
            paired::fits(name, inputs, params, out)
        } else if sequences::kernel_named(name).is_some() {
            sequences::fits(name, inputs, params, out)
        } else if name.starts_with("flag_") {
            flags::fits(name, inputs, params, out)
        } else {
            Some(host && out == 1)
        };
        fits == Some(true)
    }
}

/// The kernel of forja with this name.
pub fn known_kernel(name: &str) -> Option<KnownKernel> {
    let width = |prefix: &str| {
        let bits = name.strip_prefix(prefix)?.parse().ok()?;
        blocks::WIDTHS.contains(&bits).then_some(bits)
    };
    let probe = crate::blocks::on_host_probe();
    let kernel = if name == probe.name {
        probe
    } else if let Some(bits) = width("block_product_") {
        blocks::product(bits)
    } else if let Some(bits) = width("block_values_") {
        blocks::values(bits)
    } else if let Some(kernel) = movement::named(name)
        .or_else(|| paired::named(name))
        .or_else(|| activations::named(name))
        .or_else(|| window::named(name))
        .or_else(|| flags::named(name))
    {
        kernel
    } else if let Some(kernel) = sequences::kernel_named(name) {
        kernel
    } else {
        fft::kernel_named(name).or_else(|| random::kernel_named(name))?
    };
    Some(KnownKernel { kernel })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_launches_inside_their_buffers_fit() {
        // One signal of 8 points in a pass of radix 8, with tables of 4 and 1 roots.
        let pass = known_kernel("fft_8").unwrap();
        let p = |groups, per, m, swap, shift| [groups, per, m, swap, 1f32.to_bits(), 1, shift];
        let ok = |inputs: &[usize], p: &[u32], out| pass.fits(inputs, p, out, false);
        assert!(ok(&[16, 10], &p(1, 1, 1, 0, 2), 16));
        assert!(!ok(&[15, 10], &p(1, 1, 1, 0, 2), 16));
        assert!(!ok(&[16, 9], &p(1, 1, 1, 0, 2), 16));
        assert!(!ok(&[16, 10], &p(1, 1, 1, 0, 2), 15));
        assert!(!ok(&[16, 10], &p(1, 1, 1, 2, 2), 16));
        assert!(!ok(&[16, 10], &p(1, 0, 1, 0, 2), 16));
        assert!(!ok(&[16, 10], &p(1, 1, 0, 0, 2), 16));
        assert!(!ok(&[16, 10], &p(u32::MAX, 1, 1, 0, 2), 16));
        assert!(!ok(&[16, 10], &p(1, 1, 1, 0, 2)[..6], 16));
        assert!(!ok(&[16], &p(1, 1, 1, 0, 2), 16));

        // 3 rows by 2 x 32 codes of 4 bits, with a scale for each 16.
        let product = known_kernel("block_product_4").unwrap();
        let p = [32, 2, 1, 1, 1, 6, 2];
        let ok = |inputs: &[usize], p: &[u32]| product.fits(inputs, p, 6, true);
        assert!(ok(&[96, 8, 4, 256], &p));
        for i in 0..4 {
            let mut inputs = [96, 8, 4, 256];
            inputs[i] -= 1;
            assert!(!ok(&inputs, &p), "input {i}");
        }
        let wrong = [
            (0, 0),
            (1, 0),
            (2, 0),
            (3, 3),
            (4, 0),
            (4, 2),
            (5, 5),
            (5, 0),
            (6, 0),
            (6, 1),
        ];
        // Scales of one byte need the second half of the table.
        for (at, value) in wrong.into_iter().chain([(3, 0), (0, u32::MAX)]) {
            let mut p = p;
            p[at] = value;
            assert!(!ok(&[96, 8, 4, 256], &p), "parameter {at} = {value}");
        }

        // 6 targets in runs of 2, among 4 classes, with a weight for each and one of them ignored.
        let of = |name: &str| known_kernel(name).unwrap();
        let p = [4, 2, 0, 1, 1, 9];
        let loss = |inputs: &[usize], p: &[u32], out| of("class_loss").fits(inputs, p, out, false);
        let grad = |inputs: &[usize], p: &[u32], out| of("class_loss_grad").fits(inputs, p, out, false);
        assert!(loss(&[24, 6, 5], &p, 6) && grad(&[24, 6, 5, 6], &p, 24));
        for i in 0..4 {
            let mut inputs = [24, 6, 5, 6];
            inputs[i] -= 1;
            assert!(!grad(&inputs, &p, 24), "input {i}");
            assert!(i == 3 || !loss(&inputs[..3], &p, 6), "input {i}");
        }
        assert!(!loss(&[24, 6, 5], &p, 5) && !grad(&[24, 6, 5, 6], &p, 20));
        assert!(!loss(&[24, 6], &p, 6) && !loss(&[24, 6, 5], &p[..5], 6));
        for (at, value) in [(0, 0), (1, 0), (3, 8), (4, 0), (4, 3), (0, u32::MAX), (1, u32::MAX)] {
            let mut p = p;
            p[at] = value;
            assert!(!loss(&[24, 6, 5], &p, 6), "parameter {at} = {value}");
            assert!(!grad(&[24, 6, 5, 6], &p, 24), "parameter {at} = {value}");
        }

        // The same by rows: 6 rows of 4 classes. The flag 8 asks for a target for each class.
        let p = [6, 4, 0, 1, 1, 9];
        let loss = |inputs: &[usize], p: &[u32], out| of("class_rows").fits(inputs, p, out, false);
        let grad = |inputs: &[usize], p: &[u32], out| of("class_rows_grad").fits(inputs, p, out, false);
        assert!(loss(&[24, 6, 5], &p, 18) && grad(&[24, 6, 5, 18, 6], &p, 24));
        for i in 0..5 {
            let mut inputs = [24, 6, 5, 18, 6];
            inputs[i] -= 1;
            assert!(!grad(&inputs, &p, 24), "input {i}");
            assert!(i > 2 || !loss(&inputs[..3], &p, 18), "input {i}");
        }
        let plain = |p: &[u32]| of("class_rows_plain").fits(&[24, 24, 5], p, 18, false);
        assert!(plain(&p) && !plain(&[6, 4, 1, 1, 1, 9]) && !plain(&[6, 4, 0, 8, 0]));
        let soft = [6, 4, 0, 8, 0];
        assert!(loss(&[24, 24, 1], &soft, 18) && !loss(&[24, 23, 1], &soft, 18) && !loss(&[24, 6, 1], &soft, 18));
        assert!(!loss(&[24, 6, 5], &p, 24) && !grad(&[24, 6, 5, 18, 6], &p, 20));
        for (at, value) in [(0, 0), (1, 0), (3, 2), (3, 9), (4, 0), (4, 3), (0, u32::MAX), (1, u32::MAX)] {
            let mut p = p;
            p[at] = value;
            assert!(!loss(&[24, 6, 5], &p, 18), "parameter {at} = {value}");
            assert!(!grad(&[24, 6, 5, 18, 6], &p, 24), "parameter {at} = {value}");
        }
        let slope = |inputs: &[usize], p: &[u32], out| of("softmax_grad").fits(inputs, p, out, false);
        assert!(slope(&[24, 24], &[6, 4, 1, 16], 24) && slope(&[3000, 3000], &[2, 1500, 0, 1], 3000));
        assert!(!slope(&[23, 24], &[6, 4, 1, 16], 24) && !slope(&[24, 23], &[6, 4, 1, 16], 24));
        assert!(!slope(&[24, 24], &[6, 4, 1, 16], 23) && !slope(&[24, 24], &[6, 4, 2, 16], 24));
        // Teams whose items cannot hold their part of a row, and sizes of teams that there are not.
        assert!(!slope(&[3000, 3000], &[2, 1500, 0, 4], 3000) && !slope(&[24, 24], &[6, 4, 1, 0], 24));

        let norm = |inputs: &[usize], p: &[u32], out| of("norm_grad").fits(inputs, p, out, false);
        assert!(norm(&[24, 24, 4], &[6, 4, 0, 1, 16], 24) && norm(&[24, 24, 1], &[6, 4, 0, 0, 1], 24));
        assert!(!norm(&[23, 24, 4], &[6, 4, 0, 1, 16], 24) && !norm(&[24, 23, 4], &[6, 4, 0, 1, 16], 24));
        assert!(!norm(&[24, 24, 3], &[6, 4, 0, 1, 16], 24) && !norm(&[24, 24, 4], &[6, 4, 0, 2, 16], 24));
        assert!(!norm(&[24, 24, 4], &[6, 4, 0, 1, 0], 24) && !norm(&[24, 24, 4], &[6, 4, 0, 1, 1], 20));
        assert!(!norm(&[3000, 3000, 1500], &[2, 1500, 0, 1, 4], 3000));

        // 3 signals of 67 points through transforms of 256, 8 in a group, with radices 16 and 16.
        let p = [3, 256, 8, 0, 0, 1, 4, 67, 2, 0xff];
        let chirp = |inputs: &[usize], p: &[u32], out| of("fft_chirp").fits(inputs, p, out, false);
        let table = 2 * (16 + 15) + 2;
        assert!(chirp(&[402, table, 646], &p, 402));
        for i in 0..3 {
            let mut inputs = [402, table, 646];
            inputs[i] -= 1;
            assert!(!chirp(&inputs, &p, 402), "input {i}");
        }
        assert!(!chirp(&[402, table, 646], &p, 400));
        for (at, value) in [(0, u32::MAX), (1, 128), (2, 0), (2, 9), (7, 0), (7, 257), (8, 1), (9, 0xfe)] {
            let mut p = p;
            p[at] = value;
            assert!(!chirp(&[402, table, 646], &p, 402), "parameter {at} = {value}");
        }

        // The same with the kernel of that length: 16 in a group.
        let p = [3, 256, 16, 0, 0, 1, 4, 67, 2, 0xff];
        let chirp = |inputs: &[usize], p: &[u32], out| of("fft_chirp_256").fits(inputs, p, out, false);
        assert!(chirp(&[402, 1024, 646], &p, 402) && !chirp(&[402, 1024, 646], &p, 400));
        assert!(!chirp(&[401, 1024, 646], &p, 402) && !chirp(&[402, 1023, 646], &p, 402) && !chirp(&[402, 1024, 645], &p, 402));
        for (at, value) in [(0, u32::MAX), (1, 128), (2, 0), (2, 8), (7, 0), (7, 257)] {
            let mut p = p;
            p[at] = value;
            assert!(!chirp(&[402, 1024, 646], &p, 402), "parameter {at} = {value}");
        }

        // 2 signals of 3 frames of 8 samples every 4, without the first 2.
        let p = [3, 8, 4, 12, 2];
        let whole = |inputs: &[usize], p: &[u32], out| of("istft_overlap").fits(inputs, p, out, false);
        assert!(whole(&[48, 8], &p, 24));
        assert!(!whole(&[47, 8], &p, 24) && !whole(&[48, 7], &p, 24) && !whole(&[48, 8], &p, 23));
        for (at, value) in [(0, 0), (1, 0), (2, 0), (3, 0), (0, u32::MAX), (1, u32::MAX), (4, u32::MAX)] {
            let mut p = p;
            p[at] = value;
            assert!(!whole(&[48, 8], &p, 24), "parameter {at} = {value}");
        }
        // Random numbers read nothing, and dropout as many words as it writes.
        for (name, inputs) in [
            ("random_normal", &[][..]),
            ("random_mask", &[]),
            ("random_dropout", &[8]),
        ] {
            let draw = known_kernel(name).unwrap();
            assert!(
                draw.fits(inputs, &[1; 5], 8, false) && draw.fits(inputs, &[1; 5], 8, true),
                "{name}"
            );
            assert!(!draw.fits(inputs, &[1; 4], 8, false), "{name}");
            assert!(!draw.fits(inputs, &[1; 5], (1 << 31) + 1, false), "{name}");
            assert!(!draw.fits(&[7], &[1; 5], 8, false), "{name}");
            assert!(!draw.fits(&[8, 8], &[1; 5], 8, false), "{name}");
        }
        assert!(
            !known_kernel("random_dropout")
                .unwrap()
                .fits(&[], &[1; 5], 8, false)
        );
        // 3 rows of 10 weights, 2 draws of each, in parts of 4.
        let pick = known_kernel("random_pick").unwrap();
        let p = [1, 1, 1, 10, 2, 10, 3, 4, 1];
        assert!(pick.fits(&[30, 0], &p, 18, false));
        assert!(!pick.fits(&[29, 60], &p, 18, false) && !pick.fits(&[30], &p, 18, false));
        assert!(!pick.fits(&[30, 60], &p, 17, false) && !pick.fits(&[30, 60], &p, 15, false));
        for (at, value) in [
            (3, 0),
            (3, 11),
            (4, 0),
            (5, 0),
            (5, 11),
            (6, 0),
            (6, 2),
            (7, 0),
            (7, 5),
            (7, u32::MAX),
            (8, 2),
        ] {
            let mut p = p;
            p[at] = value;
            assert!(
                !pick.fits(&[30, 60], &p, 18, false),
                "parameter {at} = {value}"
            );
        }
        // The next pass, among the winners of those parts.
        let p = [1, 1, 1, 10, 2, 3, 1, 32, 0];
        assert!(pick.fits(&[30, 18], &p, 6, false) && !pick.fits(&[30, 17], &p, 6, false));
        for name in [
            "random_",
            "random_words",
            "peak_flops",
            "fft_6",
            "block_values_5",
            "",
        ] {
            assert!(known_kernel(name).is_none(), "{name}");
        }
    }
}
