//! `BatchNorm` in WGSL with few launches: the statistics of the channels in one, and their gradients in three.
//! Composed they were 19, most of them over a number per channel, and on Vulkan each costs about 4 us. Elsewhere, and on
//! other devices, [`Tensor::normalize_channels`] composes them.

use super::custom::Shader;
use super::*;

/// Images of a batch that an invocation goes through for its channel.
const MOST: usize = 1024;
/// Values `V` of `channel_sums.wgsl` in a part, and parts that a GPU should have to work on.
const PART: usize = 1024;
const PARTS: usize = 1024;

/// What the results of a batch need of each channel.
pub(super) struct Moments {
    /// `[4 c]`: mean, variance, `1 / sqrt(variance + eps)` and that times the scale.
    all: Tensor,
}

impl Moments {
    /// From the variances and then the means of the `n` images, `[2 n c]`.
    pub(super) fn of(both: &Tensor, n: usize, scale: &Tensor, eps: f32) -> Option<Moments> {
        let c = scale.len();
        if n > MOST || c.div_ceil(64) > 65535 || !sequence::plain(&[scale]) {
            return None;
        }
        let shader = Shader {
            name: "channel_moments",
            output: "f32",
            inputs: &["f32", "f32"],
            source: &|| include_str!("../backend/gpu/channel_moments.wgsl").into(),
        };
        let p = [n as u32, c as u32, eps.to_bits()];
        let all = Tensor::dispatch(
            &shader,
            &[both, scale],
            &p,
            [c.div_ceil(64) as u32, 1, 1],
            &[4 * c],
            DType::F32,
        )?;
        Some(Moments { all })
    }
    /// One of the four.
    pub(super) fn part(&self, i: usize) -> Tensor {
        let c = self.all.len() / 4;
        self.all.narrow(0, i * c, c)
    }

    /// The gradients for the input `x` of `[n, c, ...]` (if `wanted`), the scale and the shift.
    pub(super) fn slopes(
        &self,
        x: &Tensor,
        g: &Tensor,
        wanted: bool,
    ) -> Option<[Option<Tensor>; 3]> {
        if !sequence::plain(&[g]) || x.len() != g.len() {
            return None;
        }
        let (n, c) = (x.shape()[0], x.shape()[1]);
        let inner = x.len() / (n * c);
        let fours = inner.is_multiple_of(4);
        let (values, ty) = if fours {
            (inner / 4, "vec4<f32>")
        } else {
            (inner, "f32")
        };
        let part = values.div_ceil(PARTS.div_ceil(n * c)).clamp(PART / 4, PART);
        let parts = values.div_ceil(part);
        let name = |of: &str| format!("{of}{}", if fours { "_fours" } else { "" });
        let source = |text: &str| {
            let whole = if fours { "dot(x, vec4<f32>(1.0))" } else { "x" };
            format!("alias V = {ty};\nfn whole(x: V) -> f32 {{ return {whole}; }}\n{text}")
        };
        // As many groups as a launch takes, in rows.
        let grid = |groups: usize| {
            let across = groups.min(65535);
            (groups.div_ceil(across) <= 65535).then_some([
                across as u32,
                groups.div_ceil(across) as u32,
                1,
            ])
        };
        let x = x.detach();

        let groups = n * c * parts;
        let size = grid(groups)?;
        let shader = Shader {
            name: &name("channel_sums"),
            output: "f32",
            inputs: &[ty, ty, "f32"],
            source: &|| source(include_str!("../backend/gpu/channel_sums.wgsl")),
        };
        let p = [size[0] as usize, groups, n, c, values, part, parts].map(|v| v as u32);
        let sums = Tensor::dispatch(
            &shader,
            &[&x, g, &self.all],
            &p,
            size,
            &[2 * c, n * parts],
            DType::F32,
        )?;
        profile::work(0, 8 * x.len());
        let sums = sums.sum_axis(1).reshape(&[2 * c]);
        let gx = if wanted {
            let len = n * c * values;
            let size = grid(len.div_ceil(256))?;
            let shader = Shader {
                name: &name("channel_slope"),
                output: ty,
                inputs: &[ty, ty, "f32", "f32"],
                source: &|| source(include_str!("../backend/gpu/channel_slope.wgsl")),
            };
            let each = 1.0 / (n * inner) as f32;
            let p = [
                size[0] * 256,
                len as u32,
                values as u32,
                c as u32,
                each.to_bits(),
            ];
            profile::work(0, 12 * x.len());
            Some(Tensor::dispatch(
                &shader,
                &[&x, g, &self.all, &sums],
                &p,
                size,
                x.shape(),
                DType::F32,
            )?)
        } else {
            None
        };
        Some([
            gx,
            Some(&sums.narrow(0, c, c) * &self.part(2)),
            Some(sums.narrow(0, 0, c)),
        ])
    }
}
