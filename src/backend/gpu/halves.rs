//! [`Small`] operations in WGSL, four elements of 16 bits at a time.

use super::*;
use crate::backend::halves::Small;

/// The four numbers in the two words of `from`.
pub(super) fn widened(ty: DType, from: &str) -> String {
    if ty == DType::F16 {
        format!("vec4<f32>(unpack2x16float({from}.x), unpack2x16float({from}.y))")
    } else {
        format!(
            "bitcast<vec4<f32>>(vec4<u32>({from}.x << 16u, {from}.x & 0xffff0000u, {from}.y << 16u, {from}.y & 0xffff0000u))"
        )
    }
}

/// Statements of [`Gpu::fours`] that store the four numbers with the bits `from`, and 0 after the last
/// element.
pub(super) fn rounded(ty: DType, from: &str) -> String {
    let f = if ty == DType::F16 { "f16_bits" } else { "bf16_bits" };
    let each = lanes("u32", &format!("{f}({from}.$)"));
    format!(
        "let h = select({each}, vec4<u32>(0u), vec4<u32>(0u, 1u, 2u, 3u) + 4u * i >= vec4<u32>(p[2]));\n\
         o[i] = h.xz | (h.yw << vec2<u32>(16u));"
    )
}

/// The name of the function, the WGSL it needs, its value for the lane `$` of the operands `xx` and `yy`,
/// and its parameters, from `p[first]` on.
fn formula(f: Small, first: usize) -> (String, String, String, Vec<u32>) {
    let k = |i: usize| format!("bitcast<f32>(p[{}])", first + i);
    match f {
        Small::Unary(op) => {
            let (name, expr) = unary_formula(op);
            let one = format!("fn one(x: f32, c: f32) -> f32 {{ return {expr}; }}\n");
            let c = op.code().1.unwrap_or(0.0);
            (name.to_string(), unary_helpers() + &one, format!("one(xx.$, {})", k(0)), vec![c.to_bits()])
        }
        Small::Curve(c) => {
            let name = c.curve.function();
            let mut each = format!("{name}(xx.$, {}, {}, {})", k(0), k(1), k(2));
            let mut params = c.k.map(f32::to_bits).to_vec();
            if c.curve.is_slope() {
                // As in `Gpu::curve`: no compiler joins the slope with the product.
                each = format!("(bitcast<f32>(bitcast<u32>({each}) ^ p[{}]) * yy.$)", first + 3);
                params.push(0);
            }
            (name, curve_helpers().concat() + &c.curve.wgsl(), each, params)
        }
        Small::Binary(op) => {
            let (name, expr, helpers) = binary_formula(DType::F32, op);
            let one = format!("{helpers}fn one(x: f32, y: f32) -> f32 {{ return {expr}; }}\n");
            (name, one, "one(xx.$, yy.$)".into(), vec![])
        }
    }
}

impl Gpu {
    /// [`Gpu::small`] of what the kernel `move_turn` makes: the four elements of a square go through the
    /// function on their way.
    pub(super) fn small_turned(&self, f: Small, ty: DType, x: &Buf, turn: &[u32; 12], len: usize) -> Option<Buf> {
        let (name, functions, each, constants) = formula(f, 14);
        let words = ty.words(len);
        let size = grid_in(WIDE_GROUP, words);
        let mut params = vec![size[0] * WIDE_GROUP as u32, words as u32];
        params.extend(turn);
        params.extend(constants);
        let source = || {
            let half = if ty == DType::F16 { "f16_bits" } else { "bf16_bits" };
            let body = format!(
                "{}\nlet square = vec2<u32>(a[src], a[src + s]);\nlet xx = {};\n\
                 let bits_ = bitcast<vec4<u32>>({});\nlet h = {};\n\
                 o[dst] = h.x | (h.z << 16u);\no[dst + next] = h.y | (h.w << 16u);",
                crate::backend::movement::TURN,
                widened(ty, "square"),
                lanes("f32", &each),
                lanes("u32", &format!("{half}(bits_.$)")),
            );
            let main = elementwise_in(WIDE_GROUP, "u32", &[("a", "u32")], &body);
            format!("fn param(k: u32) -> u32 {{ return p[2u + k]; }}\n{functions}{HALF_FN}{main}")
        };
        Some(self.run(&format!("{name}_{ty:?}_turned"), source, &[raw(x)], params, words, size))
    }

    pub(super) fn small(&self, f: Small, ty: DType, x: &Buf, y: Option<&Buf>, len: usize) -> Option<Buf> {
        let (name, functions, each, params) = formula(f, 3);
        let mut body = format!("let xx = {};\n", widened(ty, "aa"));
        if y.is_some() {
            body += &format!("let yy = {};\n", widened(ty, "bb"));
        }
        body += &format!("let bits = bitcast<vec4<u32>>({});\n", lanes("f32", &each));
        body += &rounded(ty, "bits");
        let inputs: Vec<_> = std::iter::once(x).chain(y).map(|b| (Of::Halves, raw(b))).collect();
        let key = format!("{name}_{ty:?}");
        self.fours(&key, || functions + HALF_FN, &inputs, Of::Halves, &body, &params, len)
    }
}
