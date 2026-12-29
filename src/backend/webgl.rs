//! WebGL 2 backend, for browsers without WebGPU. Meant for inference: gradients work, but only the
//! forward passes have fast shaders.
//!
//! WebGL 2 has no compute shaders and no storage buffers. A buffer is an `RGBA32UI` texture that
//! holds four words per texel, row after row, and an operation draws one triangle over its output:
//! the fragment shader computes the four words of a texel. Integer textures keep every bit and can
//! be rendered to without extensions.
//!
//! Commands run in the order they are issued, so a released texture can be reused at once. Unlike
//! WebGPU, reading results back blocks, which is what [`Backend::download`] needs.

use super::*;
use crate::{Error, Result};
use js_sys::{Array, Uint32Array};
use std::collections::HashMap;
use std::sync::Mutex;
use wasm_bindgen::{JsCast, JsValue};
use web_sys::{
    HtmlCanvasElement, OffscreenCanvas, WebGl2RenderingContext as Gl, WebGlContextAttributes, WebGlFramebuffer,
    WebGlProgram, WebGlTexture, WebGlUniformLocation,
};

/// Widest texture used. Every WebGL 2 implementation allows 2048, and nearly all of them 4096.
const MAX_WIDTH: usize = 4096;
/// Idle bytes kept for reuse.
const POOL_BYTES: usize = 256 << 20;
/// Multiplications per draw. Longer products are drawn in bands, so that the browser does not take
/// the GPU for hung.
const DRAW_WORK: usize = 1 << 30;
const TEXEL_BYTES: usize = 16;

/// WebGL objects belong to the thread that created them, but [`Backend`] needs `Send + Sync`.
struct OneThread<T>(T);
// SAFETY: this module is only built for wasm32 without atomics, where a module has one thread.
unsafe impl<T> Send for OneThread<T> {}
unsafe impl<T> Sync for OneThread<T> {}

type Size = (usize, usize);

#[derive(Default)]
struct Pool {
    free: HashMap<Size, Vec<WebGlTexture>>,
    bytes: usize,
}

struct Shared {
    gl: Gl,
    pool: Mutex<Pool>,
}

struct GlBuf {
    tex: OneThread<WebGlTexture>,
    size: Size,
    shared: Arc<OneThread<Shared>>,
    /// This buffer in another form, which products and quantized weights would otherwise compute
    /// again on every call. Buffers never change, so it stays valid.
    derived: Mutex<Option<(Vec<i32>, Arc<GlBuf>)>>,
}

impl Drop for GlBuf {
    fn drop(&mut self) {
        let shared = &self.shared.0;
        let bytes = self.size.0 * self.size.1 * TEXEL_BYTES;
        let mut pool = shared.pool.lock().unwrap();
        if pool.bytes + bytes <= POOL_BYTES {
            pool.bytes += bytes;
            pool.free.entry(self.size).or_default().push(self.tex.0.clone());
        } else {
            shared.gl.delete_texture(Some(&self.tex.0));
        }
    }
}

struct Program {
    program: WebGlProgram,
    params: Option<WebGlUniformLocation>,
}

struct State {
    programs: HashMap<String, Program>,
    /// Framebuffers with one and with four outputs.
    targets: [WebGlFramebuffer; 2],
}

/// A GPU in a browser without WebGPU: every operation is a fragment shader that writes a texture.
pub struct WebGl {
    name: String,
    /// Texels per row, a power of two.
    width: usize,
    max_height: usize,
    shared: Arc<OneThread<Shared>>,
    state: OneThread<Mutex<State>>,
}

fn raw(b: &Buf) -> &GlBuf {
    b.downcast_ref::<GlBuf>().expect("buffer does not belong to the WebGL backend")
}

fn js_error(what: &str, e: JsValue) -> Error {
    Error::Device(format!("WebGL 2: {what}: {e:?}"))
}

/// A context on a canvas that is never shown, in a page or in a worker.
fn context() -> Result<Gl> {
    let options = WebGlContextAttributes::new();
    options.set_alpha(false);
    options.set_antialias(false);
    options.set_depth(false);
    options.set_power_preference(web_sys::WebGlPowerPreference::HighPerformance);
    let context = match web_sys::window().and_then(|w| w.document()) {
        Some(page) => {
            let canvas = page.create_element("canvas").map_err(|e| js_error("canvas", e))?;
            canvas
                .unchecked_into::<HtmlCanvasElement>()
                .get_context_with_context_options("webgl2", &options)
        }
        None => OffscreenCanvas::new(1, 1)
            .map_err(|e| js_error("canvas", e))?
            .get_context_with_context_options("webgl2", &options),
    };
    context
        .map_err(|e| js_error("context", e))?
        .map(|c| c.unchecked_into())
        .ok_or_else(|| Error::Device("this browser has no WebGL 2".into()))
}

const VERTEX: &str = "#version 300 es
void main() { gl_Position = vec4(gl_VertexID == 1 ? 3.0 : -1.0, gl_VertexID == 2 ? 3.0 : -1.0, 0.0, 1.0); }";

/// The value of a word, and back, for the type that an operation computes in.
fn glsl(ty: DType) -> &'static str {
    if ty == DType::I32 {
        "#define T int\n#define LOAD(u) int(u)\n#define SAVE(v) uint(v)\n"
    } else {
        "#define T float\n#define LOAD(u) uintBitsToFloat(u)\n#define SAVE(v) floatBitsToUint(v)\n"
    }
}

/// A shader whose function `uint word(int i)` returns word `i` of the output.
fn words(functions: &str) -> String {
    format!("{functions}\nvoid main() {{ int i = pixel() * 4; o0 = uvec4(word(i), word(i + 1), word(i + 2), word(i + 3)); }}")
}

/// `name(i, base)`: the position in a buffer of element `i` of a view with `rank` axes, whose sizes
/// start at parameter `sizes` and whose strides at `strides`.
fn offset_fn(name: &str, rank: usize, sizes: usize, strides: usize) -> String {
    let mut s = format!("int {name}(int i, int base) {{\n");
    for d in (1..rank).rev() {
        s += &format!("base += (i % p[{0}]) * p[{1}]; i /= p[{0}];\n", sizes + d, strides + d);
    }
    s + &format!("return base + i * p[{strides}];\n}}\n")
}

/// GLSL has no `erf` or `erfc`: the formulas of `cpu_curve.rs`.
fn erf_glsl() -> String {
    let horner = |c: &[f32], v: &str| {
        c.iter().fold("0.0".to_string(), |acc, k| format!("({acc}) * {v} + {k:?}"))
    };
    format!(
        "float erfc_pos(float z) {{ float t = 1.0 / (1.0 + 0.5 * z); return t * exp({} - z * z); }}
float erf(float x) {{
    float z = abs(x);
    if (z < 0.5) {{ float x2 = x * x; return x * (({}) * x2 + {:?}); }}
    return sign(x) * (1.0 - erfc_pos(z));
}}
float erfc(float x) {{ return x >= 0.0 ? erfc_pos(x) : 2.0 - erfc_pos(-x); }}\n",
        horner(&cpu::ERFC, "t"),
        horner(&cpu::ERF_SMALL, "x2"),
        std::f32::consts::FRAC_2_SQRT_PI
    )
}

/// This and the next ones are the functions of `gpu.rs` in GLSL; the reasons are there.
const NAN_FN: &str = "bool is_nan(float x) { return (floatBitsToUint(x) & 0x7fffffffu) > 0x7f800000u; }
float mx(float x, float y) { return is_nan(x) || (!is_nan(y) && x > y) ? x : y; }
float mn(float x, float y) { return is_nan(x) || (!is_nan(y) && x < y) ? x : y; }
int mx(int x, int y) { return max(x, y); }
int mn(int x, int y) { return min(x, y); }
";

const ATAN2_FN: &str = "float angle(float y, float x) {
    uint by = floatBitsToUint(y), bx = floatBitsToUint(x);
    uint ay = by & 0x7fffffffu, ax = bx & 0x7fffffffu;
    uint hi = max(ax, ay), lo = min(ax, ay);
    if (hi > 0x7f800000u) { return uintBitsToFloat(0x7fc00000u); }
    float t = lo == 0u ? 0.0 : lo == 0x7f800000u ? 1.0 : uintBitsToFloat(lo) / uintBitsToFloat(hi);
    float r = 0.0;
    if (t > 0.41421357) { t = (t - 1.0) / (t + 1.0); r = 0.78539816; }
    float z = t * t;
    r += (((0.0805374449538 * z - 0.138776856032) * z + 0.199777106478) * z - 0.333329491539) * z * t + t;
    if (ay > ax) { r = 1.57079633 - r; }
    if ((bx >> 31) != 0u) { r = 3.14159265 - r; }
    return uintBitsToFloat(floatBitsToUint(r) | (by & 0x80000000u));
}
";

/// `DIV_WHOLE_FN` of `gpu.rs`: there is no `fma` here.
const DIV_FN: &str = "float dv(float x, float y) {
    float q = x / y;
    uint bx = floatBitsToUint(x), by = floatBitsToUint(y), bq = floatBitsToUint(q);
    uint ex = (bx >> 23) & 255u, ey = (by >> 23) & 255u, eq = (bq >> 23) & 255u;
    if (ex == 0u || ex == 255u || ey == 0u || ey == 255u || eq < 2u || eq > 253u) { return q; }
    int my = int((by & 0x7fffffu) | 0x800000u);
    for (int i = 0; i < 2; i++) {
        uint shift = ex + 150u - ((bq >> 23) & 255u) - ey;
        if (shift < 22u || shift > 25u) { return q; }
        uint mq = (bq & 0x7fffffu) | 0x800000u;
        int r = int((((bx & 0x7fffffu) | 0x800000u) << shift) - mq * uint(my));
        if (2 * r > my) { bq++; } else if ((mq == 0x800000u ? 4 : 2) * r < -my) { bq--; } else { break; }
    }
    return uintBitsToFloat(bq);
}
";

const REM_FN: &str = "float rem(float x, float y) {
    uint sign = floatBitsToUint(x) & 0x80000000u;
    uint a = floatBitsToUint(x) & 0x7fffffffu, b = floatBitsToUint(y) & 0x7fffffffu;
    if (b == 0u || a >= 0x7f800000u || b > 0x7f800000u) { return uintBitsToFloat(0x7fc00000u); }
    if (a < b) { return x; }
    int ea = int(a >> 23), eb = int(b >> 23);
    uint m = a & 0x7fffffu, n = b & 0x7fffffu;
    if (ea > 0) { m |= 0x800000u; } else { ea = 1; }
    if (eb > 0) { n |= 0x800000u; } else { eb = 1; }
    while (n < 0x800000u) { n <<= 1; eb--; }
    while (m < 0x800000u) { m <<= 1; ea--; }
    for (; ea > eb; ea--) { if (m >= n) { m -= n; } m <<= 1; }
    if (m >= n) { m -= n; }
    if (m == 0u) { return uintBitsToFloat(sign); }
    while (m < 0x800000u) { m <<= 1; ea--; }
    m = ea > 0 ? (m & 0x7fffffu) | (uint(ea) << 23) : m >> uint(1 - ea);
    return uintBitsToFloat(m | sign);
}
int rem(int x, int y) {
    if (y == 0 || y == -1) { return 0; }
    // GLSL leaves the sign of a negative operand open.
    int r = int(uint(abs(x)) % uint(abs(y)));
    return x < 0 ? -r : r;
}
";

const POW_INT_FN: &str = "int pwi(int x, int y) {
    if (y < 0) { return x == 1 ? 1 : x == -1 ? 1 - 2 * (y & 1) : 0; }
    int r = 1;
    for (; y > 0; y >>= 1) { if ((y & 1) != 0) { r *= x; } x *= x; }
    return r;
}
";

/// C's `powf` for GLSL, whose `pow` is undefined for negative bases.
const POW_FN: &str = "float pw(float x, float y) {
    if (y == 0.0) { return 1.0; }
    if (x >= 0.0) { return pow(x, y); }
    if (y != floor(y)) { return uintBitsToFloat(0x7fc00000u); }
    float r = pow(-x, y);
    return floor(y * 0.5) * 2.0 != y ? -r : r;
}\n";

/// `tanh` by its series near 0, as `TANH_FN` of the wgpu backend.
const TANH_FN: &str = "float th(float x) {
    if (abs(x) > 0.4) { return tanh(clamp(x, -15.0, 15.0)); }
    float z = x * x;
    float s = ((((-1382.0 / 155925.0 * z + 62.0 / 2835.0) * z - 17.0 / 315.0) * z + 2.0 / 15.0) * z - 1.0 / 3.0) * z;
    return x + x * s;
}\n";

/// Rounding to half precision, to nearest with ties to even, on the bits. `packHalf2x16` leaves the
/// direction to the driver. `at` reads a word, or 0 past the end, whose number is in `p[0]`.
const HALF_FN: &str = "uint at(int i) { return i < p[0] ? A(i) : 0u; }
uint f16_bits(uint x) {
    uint sign = (x >> 16) & 0x8000u;
    uint a = x & 0x7fffffffu;
    if (a > 0x7f800000u) { return sign | 0x7e00u; }
    if (a >= 0x477ff000u) { return sign | 0x7c00u; }
    if (a < 0x33000000u) { return sign; }
    uint m = a - 0x38000000u;
    uint shift = 13u;
    if (a < 0x38800000u) { m = (a & 0x7fffffu) | 0x800000u; shift = 126u - (a >> 23); }
    uint kept = m >> shift;
    uint rest = m & ((1u << shift) - 1u);
    uint tie = 1u << (shift - 1u);
    return sign | (kept + ((rest > tie || (rest == tie && (kept & 1u) == 1u)) ? 1u : 0u));
}
uint bf16_bits(uint x) {
    if ((x & 0x7fffffffu) > 0x7f800000u) { return ((x >> 16) & 0x8000u) | 0x7fc0u; }
    return (x + 0x7fffu + ((x >> 16) & 1u)) >> 16;
}
";

/// Lanes of four rows (or columns) of a matrix: texel `l` of block `q` has element `l` of rows
/// `4q..4q+4`, zero past the last one. What both operands of a product are turned into.
const PACK: &str = "void main() {
    int t = pixel();
    int l = t % p[1];
    int q = t / p[1];
    ivec4 row = (q % p[2]) * 4 + ivec4(0, 1, 2, 3);
    int base = q / p[2] * p[5] + l * p[4];
    uvec4 v = uvec4(0u);
    for (int c = 0; c < 4; c++) { if (row[c] < p[0]) { v[c] = A(base + row[c] * p[3]); } }
    o0 = v;
}";

/// Four rows of a product by four columns. A step of the inner axis is 16 products for 2 fetches.
const PRODUCT: &str = "void main() {
    int t = pixel();
    int q = t / p[2];
    int ia = q * p[0];
    int ib = (q / p[1] * p[2] + t % p[2]) * p[0];
    vec4 r0 = vec4(0.0), r1 = vec4(0.0), r2 = vec4(0.0), r3 = vec4(0.0);
    for (int l = 0; l < p[0]; l++) {
        vec4 x = uintBitsToFloat(A4(ia + l));
        vec4 y = uintBitsToFloat(B4(ib + l));
        r0 += x.x * y; r1 += x.y * y; r2 += x.z * y; r3 += x.w * y;
    }
    o0 = floatBitsToUint(r0); o1 = floatBitsToUint(r1); o2 = floatBitsToUint(r2); o3 = floatBitsToUint(r3);
}";

/// The padded image of a convolution: the texel at `x` has the values at `x`, `x + stride`,
/// `x + 2 stride` and `x + 3 stride`, which four neighbouring outputs multiply by the same weight.
const IMAGE: &str = "void main() {
    int t = pixel();
    int y = t / p[3];
    ivec4 x = t % p[3] - p[4] + ivec4(0, 1, 2, 3) * p[5];
    int plane = y / p[2];
    y = y % p[2] - p[4];
    uvec4 v = uvec4(0u);
    if (y >= 0 && y < p[0]) {
        int base = (plane * p[0] + y) * p[1];
        for (int c = 0; c < 4; c++) { if (x[c] >= 0 && x[c] < p[1]) { v[c] = A(base + x[c]); } }
    }
    o0 = v;
}";

/// Four output channels at four neighbouring positions.
const CONV: &str = "void main() {
    int t = pixel();
    int x = t % p[8]; t /= p[8];
    int y = t % p[7]; t /= p[7];
    int plane = p[4] * p[5];
    int image = t / p[6] * p[0] * plane + y * p[3] * p[5] + x * 4 * p[3];
    int w = t % p[6] * p[0] * p[1] * p[2];
    vec4 r0 = vec4(0.0), r1 = vec4(0.0), r2 = vec4(0.0), r3 = vec4(0.0);
    for (int c = 0; c < p[0]; c++) {
        int row = image + c * plane;
        for (int ky = 0; ky < p[1]; ky++) {
            for (int kx = 0; kx < p[2]; kx++) {
                vec4 v = uintBitsToFloat(A4(row + kx));
                vec4 k = uintBitsToFloat(B4(w));
                w++;
                r0 += k.x * v; r1 += k.y * v; r2 += k.z * v; r3 += k.w * v;
            }
            row += p[5];
        }
    }
    o0 = floatBitsToUint(r0); o1 = floatBitsToUint(r1); o2 = floatBitsToUint(r2); o3 = floatBitsToUint(r3);
}";

/// The four outputs of [`PRODUCT`] or [`CONV`] as a dense `[n, lanes, rows, cols]`.
const UNPACK: &str = "uvec4 block(int lane, int t) {
    if (lane == 0) { return A4(t); }
    if (lane == 1) { return B4(t); }
    if (lane == 2) { return C4(t); }
    return D4(t);
}
uvec4 find(int i, out int x) {
    x = i % p[2]; i /= p[2];
    int y = i % p[1]; i /= p[1];
    int lane = i % p[0];
    int blocks = (p[0] + 3) / 4;
    int cols = (p[2] + 3) / 4;
    return block(lane & 3, ((i / p[0] * blocks + lane / 4) * p[1] + y) * cols + x / 4);
}
void main() {
    int i = pixel() * 4;
    int x;
    if ((p[2] & 3) == 0) { o0 = find(i, x); return; }
    uvec4 v;
    for (int c = 0; c < 4; c++) { uvec4 b = find(i + c, x); v[c] = b[x & 3]; }
    o0 = v;
}";

impl WebGl {
    pub(crate) fn new() -> Result<WebGl> {
        let gl = context()?;
        let limit = |what| gl.get_parameter(what).ok().and_then(|v| v.as_f64()).unwrap_or(2048.0) as usize;
        let max = limit(Gl::MAX_TEXTURE_SIZE);
        let text = |what| gl.get_parameter(what).ok().and_then(|v| v.as_string());
        // UNMASKED_RENDERER_WEBGL. Browsers that hide it return the generic name.
        let _ = gl.get_extension("WEBGL_debug_renderer_info");
        let renderer = text(0x9246).or_else(|| text(Gl::RENDERER)).unwrap_or_default();
        let target = || gl.create_framebuffer().ok_or_else(|| Error::Device("WebGL 2: context lost".into()));
        let targets = [target()?, target()?];
        gl.bind_framebuffer(Gl::FRAMEBUFFER, Some(&targets[1]));
        let outputs: Array = (0..4).map(|i| JsValue::from(Gl::COLOR_ATTACHMENT0 + i)).collect();
        gl.draw_buffers(&outputs);
        gl.enable(Gl::SCISSOR_TEST);
        Ok(WebGl {
            name: format!("{renderer} (WebGL 2)"),
            width: MAX_WIDTH.min(1 << max.ilog2()),
            max_height: max,
            shared: Arc::new(OneThread(Shared { gl, pool: Default::default() })),
            state: OneThread(Mutex::new(State { programs: HashMap::new(), targets })),
        })
    }

    fn gl(&self) -> &Gl {
        &self.shared.0.gl
    }

    /// Texture size for `texels`, rounded up so that released textures fit later requests.
    fn size(&self, texels: usize) -> Size {
        let texels = texels.max(1);
        if texels <= self.width {
            return (texels.next_power_of_two(), 1);
        }
        let rows = texels.div_ceil(self.width);
        assert!(
            rows <= self.max_height,
            "tensor of {} elements exceeds the texture limit of {}",
            texels * 4,
            self.name
        );
        let step = (rows.next_power_of_two() / 8).max(1);
        (self.width, rows.next_multiple_of(step).min(self.max_height))
    }

    fn alloc(&self, texels: usize) -> GlBuf {
        let size = self.size(texels);
        let gl = self.gl();
        let mut pool = self.shared.0.pool.lock().unwrap();
        let reused = pool.free.get_mut(&size).and_then(Vec::pop);
        if reused.is_some() {
            pool.bytes -= size.0 * size.1 * TEXEL_BYTES;
        }
        drop(pool);
        let tex = reused.unwrap_or_else(|| {
            let tex = gl.create_texture().expect("WebGL context lost");
            gl.bind_texture(Gl::TEXTURE_2D, Some(&tex));
            gl.tex_storage_2d(Gl::TEXTURE_2D, 1, Gl::RGBA32UI, size.0 as i32, size.1 as i32);
            // The default filter needs mipmaps, and without them every fetch returns 0.
            for filter in [Gl::TEXTURE_MIN_FILTER, Gl::TEXTURE_MAG_FILTER] {
                gl.tex_parameteri(Gl::TEXTURE_2D, filter, Gl::NEAREST as i32);
            }
            tex
        });
        GlBuf {
            tex: OneThread(tex),
            size,
            shared: self.shared.clone(),
            derived: Mutex::new(None),
        }
    }

    fn compile(&self, inputs: usize, outputs: usize, params: usize, body: &str) -> Program {
        let gl = self.gl();
        let mut source = format!(
            "#version 300 es\nprecision highp float;\nprecision highp int;\nprecision highp usampler2D;\n\
             uniform int p[{}];\n",
            params.max(1)
        );
        for i in 0..outputs {
            source += &format!("layout(location = {i}) out uvec4 o{i};\n");
        }
        let (mask, shift) = (self.width - 1, self.width.ilog2());
        source += &format!("int pixel() {{ return (int(gl_FragCoord.y) << {shift}) + int(gl_FragCoord.x); }}\n");
        for name in ["A", "B", "C", "D"].iter().take(inputs) {
            source += &format!(
                "uniform usampler2D t{name};\n\
                 uvec4 {name}4(int t) {{ return texelFetch(t{name}, ivec2(t & {mask}, t >> {shift}), 0); }}\n\
                 uint {name}(int i) {{ return {name}4(i >> 2)[i & 3]; }}\n"
            );
        }
        source += body;
        let program = gl.create_program().expect("WebGL context lost");
        for (kind, text) in [(Gl::VERTEX_SHADER, VERTEX), (Gl::FRAGMENT_SHADER, &source)] {
            let shader = gl.create_shader(kind).expect("WebGL context lost");
            gl.shader_source(&shader, text);
            gl.compile_shader(&shader);
            if !gl.get_shader_parameter(&shader, Gl::COMPILE_STATUS).is_truthy() {
                panic!("shader: {}\n{text}", gl.get_shader_info_log(&shader).unwrap_or_default());
            }
            gl.attach_shader(&program, &shader);
            gl.delete_shader(Some(&shader));
        }
        gl.link_program(&program);
        if !gl.get_program_parameter(&program, Gl::LINK_STATUS).is_truthy() {
            panic!("shader: {}\n{source}", gl.get_program_info_log(&program).unwrap_or_default());
        }
        gl.use_program(Some(&program));
        for (i, name) in ["tA", "tB", "tC", "tD"].iter().take(inputs).enumerate() {
            gl.uniform1i(gl.get_uniform_location(&program, name).as_ref(), i as i32);
        }
        let params = gl.get_uniform_location(&program, "p");
        Program { program, params }
    }

    /// Draws `texels` texels of `N` new textures. `work` is the number of multiplications.
    fn draw<const N: usize>(
        &self,
        key: &str,
        body: impl FnOnce() -> String,
        inputs: &[&GlBuf],
        params: &[i32],
        texels: usize,
        work: usize,
    ) -> [GlBuf; N] {
        let out: [GlBuf; N] = std::array::from_fn(|_| self.alloc(texels));
        if texels == 0 {
            return out;
        }
        let gl = self.gl();
        let mut state = self.state.0.lock().unwrap();
        if !state.programs.contains_key(key) {
            let program = self.compile(inputs.len(), N, params.len(), &body());
            state.programs.insert(key.to_string(), program);
        }
        let program = &state.programs[key];
        gl.use_program(Some(&program.program));
        if !params.is_empty() {
            gl.uniform1iv_with_i32_array(program.params.as_ref(), params);
        }
        gl.bind_framebuffer(Gl::FRAMEBUFFER, Some(&state.targets[(N > 1) as usize]));
        for (i, b) in out.iter().enumerate() {
            let at = Gl::COLOR_ATTACHMENT0 + i as u32;
            gl.framebuffer_texture_2d(Gl::FRAMEBUFFER, at, Gl::TEXTURE_2D, Some(&b.tex.0), 0);
        }
        for (i, b) in inputs.iter().enumerate() {
            gl.active_texture(Gl::TEXTURE0 + i as u32);
            gl.bind_texture(Gl::TEXTURE_2D, Some(&b.tex.0));
        }
        gl.active_texture(Gl::TEXTURE0);
        let (w, h) = (texels.min(self.width), texels.div_ceil(self.width));
        gl.viewport(0, 0, w as i32, h as i32);
        let bands = work.div_ceil(DRAW_WORK).max(1);
        // Bands of rows, or of columns when there are few rows.
        let by_rows = h >= bands;
        let long = if by_rows { h } else { w };
        let step = long.div_ceil(bands);
        for start in (0..long).step_by(step) {
            let len = step.min(long - start) as i32;
            if by_rows {
                gl.scissor(0, start as i32, w as i32, len);
            } else {
                gl.scissor(start as i32, 0, len, h as i32);
            }
            gl.draw_arrays(Gl::TRIANGLES, 0, 3);
            if bands > 1 {
                gl.flush();
            }
        }
        // Asking waits for the GPU process, so release builds only do it when they read results.
        debug_assert_eq!(gl.get_error(), Gl::NO_ERROR, "WebGL error in {key}");
        out
    }

    /// Draws a buffer of `len` words.
    fn run(&self, key: &str, body: impl FnOnce() -> String, inputs: &[&GlBuf], params: &[i32], len: usize) -> Buf {
        let [out] = self.draw(key, body, inputs, params, len.div_ceil(4), 0);
        Arc::new(out)
    }

    fn upload_words(&self, mut words: Vec<u32>) -> GlBuf {
        let texels = words.len().div_ceil(4).max(1);
        let buf = self.alloc(texels);
        let (w, h) = (texels.min(self.width), texels.div_ceil(self.width));
        words.resize(w * h * 4, 0);
        let gl = self.gl();
        gl.bind_texture(Gl::TEXTURE_2D, Some(&buf.tex.0));
        gl.tex_sub_image_2d_with_i32_and_i32_and_u32_and_type_and_opt_array_buffer_view(
            Gl::TEXTURE_2D,
            0,
            0,
            0,
            w as i32,
            h as i32,
            Gl::RGBA_INTEGER,
            Gl::UNSIGNED_INT,
            Some(&Uint32Array::from(&words[..])),
        )
        .expect("WebGL upload failed");
        buf
    }

    /// `make(a)`, kept with `a` for the next call with the same `key`.
    fn derived(&self, a: &GlBuf, key: Vec<i32>, make: impl FnOnce() -> GlBuf) -> Arc<GlBuf> {
        let mut slot = a.derived.lock().unwrap();
        match &*slot {
            Some((k, b)) if *k == key => b.clone(),
            _ => {
                let b = Arc::new(make());
                *slot = Some((key, b.clone()));
                b
            }
        }
    }

    /// `lanes` rows of length `k` in blocks of four, for each of `batch` matrices: see [`PACK`].
    fn pack(&self, a: &GlBuf, batch: usize, lanes: usize, k: usize, row: usize, col: usize) -> GlBuf {
        let blocks = lanes.div_ceil(4);
        let params = [lanes, k, blocks, row, col, lanes * k].map(|v| v as i32);
        let [out] = self.draw("pack", || PACK.into(), &[a], &params, batch * blocks * k, 0);
        out
    }

    /// [`WebGl::pack`] for the second operand, often the weights of a layer.
    fn pack_weights(&self, w: &GlBuf, batch: usize, lanes: usize, k: usize, row: usize, col: usize) -> Arc<GlBuf> {
        let key = [batch, lanes, k, row, col].map(|v| v as i32).to_vec();
        self.derived(w, key, || self.pack(w, batch, lanes, k, row, col))
    }

    fn unpack(&self, blocks: [GlBuf; 4], [n, lanes, rows, cols]: [usize; 4]) -> Buf {
        let params = [lanes, rows, cols].map(|v| v as i32);
        let inputs = blocks.each_ref();
        self.run("unpack", || UNPACK.into(), &inputs, &params, n * lanes * rows * cols)
    }
}

impl Backend for WebGl {
    fn name(&self) -> String {
        self.name.clone()
    }

    fn upload(&self, words: Vec<u32>) -> Buf {
        Arc::new(self.upload_words(words))
    }

    fn download(&self, a: &Buf, words: usize) -> Vec<u32> {
        if words == 0 {
            return Vec::new();
        }
        let gl = self.gl();
        let texels = words.div_ceil(4);
        let (w, h) = (texels.min(self.width), texels.div_ceil(self.width));
        let state = self.state.0.lock().unwrap();
        gl.bind_framebuffer(Gl::FRAMEBUFFER, Some(&state.targets[0]));
        gl.framebuffer_texture_2d(
            Gl::FRAMEBUFFER,
            Gl::COLOR_ATTACHMENT0,
            Gl::TEXTURE_2D,
            Some(&raw(a).tex.0),
            0,
        );
        let host = Uint32Array::new_with_length((w * h * 4) as u32);
        gl.read_pixels_with_opt_array_buffer_view(
            0,
            0,
            w as i32,
            h as i32,
            Gl::RGBA_INTEGER,
            Gl::UNSIGNED_INT,
            Some(&host),
        )
        .expect("WebGL readback failed");
        // Commands do not report errors by themselves, and a lost context reads as zeros.
        let error = gl.get_error();
        assert!(error == Gl::NO_ERROR && !gl.is_context_lost(), "WebGL error {error:#x} on {}", self.name);
        host.subarray(0, words as u32).to_vec()
    }

    fn cast(&self, a: &Buf, from: DType, to: DType, len: usize) -> Buf {
        // Elements per word of the output, and the word.
        let (per, body) = match (from, to) {
            // As Rust's `as`: saturates, and NaN is 0.
            (DType::F32, DType::I32) => (
                1,
                "float x = uintBitsToFloat(A(i));
                if ((A(i) & 0x7fffffffu) > 0x7f800000u) { return 0u; }
                if (x >= 2147483648.0) { return 0x7fffffffu; }
                if (x <= -2147483648.0) { return 0x80000000u; }
                return uint(int(x));",
            ),
            (DType::I32, DType::F32) => (1, "return floatBitsToUint(float(int(A(i))));"),
            (DType::F32, DType::F16) => (2, "return f16_bits(at(2 * i)) | (f16_bits(at(2 * i + 1)) << 16);"),
            (DType::F32, DType::BF16) => (2, "return bf16_bits(at(2 * i)) | (bf16_bits(at(2 * i + 1)) << 16);"),
            (DType::I32, DType::U8) => (
                4,
                "uint y = 0u;
                for (int e = 0; e < 4; e++) { y |= (at(4 * i + e) & 255u) << (8 * e); }
                return y;",
            ),
            (DType::I32, DType::Bool) => (
                4,
                "uint y = 0u;
                for (int e = 0; e < 4; e++) { y |= (at(4 * i + e) != 0u ? 1u : 0u) << (8 * e); }
                return y;",
            ),
            (DType::F16, _) => (1, "return floatBitsToUint(unpackHalf2x16(A(i >> 1))[i & 1]);"),
            (DType::BF16, _) => (1, "return (A(i >> 1) >> (16 * (i & 1))) << 16;"),
            (DType::U8 | DType::Bool, _) => (1, "return (A(i >> 2) >> (8 * (i & 3))) & 255u;"),
            // Types that weights are stored in: converted on the host, once per buffer.
            _ => {
                return self.derived(raw(a), vec![from as i32, to as i32], || {
                    let host = cpu::Cpu.upload(self.download(a, from.words(len)));
                    self.upload_words(cpu::Cpu.download(&cpu::Cpu.cast(&host, from, to, len), to.words(len)))
                });
            }
        };
        let source = || words(&format!("{HALF_FN}uint word(int i) {{ {body} }}"));
        self.run(&format!("{from:?}_{to:?}"), source, &[raw(a)], &[len as i32], len.div_ceil(per))
    }

    fn unary(&self, op: Unary, a: &Buf, len: usize) -> Buf {
        let (name, expr, c) = match op {
            Unary::Neg => ("neg", "-x", 0.0),
            Unary::Exp => ("exp", "exp(x)", 0.0),
            Unary::Ln => ("ln", "log(x)", 0.0),
            Unary::Sqrt => ("sqrt", "sqrt(x)", 0.0),
            Unary::Abs => ("abs", "abs(x)", 0.0),
            Unary::Tanh => ("tanh", "th(x)", 0.0),
            Unary::Sigmoid => ("sigmoid", "1.0 / (1.0 + exp(-x))", 0.0),
            Unary::Relu => ("relu", "mx(x, 0.0)", 0.0),
            Unary::Step => ("step", "x > 0.0 ? 1.0 : 0.0", 0.0),
            Unary::Gelu => ("gelu", "0.5 * x * (1.0 + gt(x))", 0.0),
            Unary::GeluGrad => (
                "gelu_grad",
                "0.5 * (1.0 + gt(x)) + 0.5 * x * (1.0 - gt(x) * gt(x)) * GA * (1.0 + 3.0 * GB * x * x)",
                0.0,
            ),
            Unary::AddScalar(c) => ("adds", "x + c", c),
            Unary::MulScalar(c) => ("muls", "x * c", c),
            Unary::PowScalar(c) => ("pows", "pw(x, c)", c),
            Unary::Sin => ("sin", "sin(x)", 0.0),
            Unary::Cos => ("cos", "cos(x)", 0.0),
            Unary::Erf => ("erf", "erf(x)", 0.0),
            Unary::Erfc => ("erfc", "erfc(x)", 0.0),
            Unary::Floor => ("floor", "floor(x)", 0.0),
        };
        let source = || {
            format!(
                "const float GA = {:?};\nconst float GB = {:?};\n\
                 float gt(float x) {{ return tanh(clamp(GA * (x + GB * x * x * x), -15.0, 15.0)); }}\n{}{POW_FN}{TANH_FN}{NAN_FN}\
                 float f(float x, float c) {{ return {expr}; }}\n\
                 void main() {{\n vec4 x = uintBitsToFloat(A4(pixel()));\n float c = intBitsToFloat(p[0]);\n\
                 o0 = floatBitsToUint(vec4(f(x.x, c), f(x.y, c), f(x.z, c), f(x.w, c)));\n}}",
                cpu::GELU_A,
                cpu::GELU_B,
                erf_glsl(),
            )
        };
        self.run(name, source, &[raw(a)], &[c.to_bits() as i32], len)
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
        let expr = match op {
            Binary::Add => "x + y",
            Binary::Sub => "x - y",
            Binary::Mul => "x * y",
            Binary::Div if ty != DType::I32 => "dv(x, y)",
            Binary::Div => "x / y",
            Binary::Eq => "T(x == y)",
            Binary::Lt => "T(x < y)",
            Binary::Le => "T(x <= y)",
            Binary::Max => "mx(x, y)",
            Binary::Min => "mn(x, y)",
            Binary::Pow if ty == DType::I32 => "pwi(x, y)",
            Binary::Pow => "pw(x, y)",
            Binary::Keep => "y != T(0) ? x : T(0)",
            Binary::Atan2 => "angle(x, y)",
            Binary::Rem => "rem(x, y)",
            Binary::And => "x & y",
            Binary::Or => "x | y",
            Binary::Xor => "x ^ y",
            Binary::Shl => "uint(y) < 32u ? x << (y & 31) : 0",
            Binary::Shr => "x >> min(uint(y), 31u)",
            Binary::Quotient => "y == 0 ? 0 : y == -1 ? -x : x / y",
            Binary::Modulo => "rem(x, y) != 0 && (rem(x, y) < 0) != (y < 0) ? rem(x, y) + y : rem(x, y)",
        };
        let len: usize = shape.iter().product();
        let (sizes, [sa, sb]) = collapse(shape, [sa, sb]);
        let rank = sizes.len();
        let head = || {
            let functions = match op {
                Binary::Pow if ty == DType::I32 => POW_INT_FN,
                Binary::Pow => POW_FN,
                Binary::Max | Binary::Min => NAN_FN,
                Binary::Atan2 => ATAN2_FN,
                Binary::Div if ty != DType::I32 => DIV_FN,
                Binary::Rem | Binary::Modulo => REM_FN,
                _ => "",
            };
            format!("{}{functions}uint f(uint u, uint v) {{ T x = LOAD(u); T y = LOAD(v); return SAVE({expr}); }}\n", glsl(ty))
        };
        let lane = if ty == DType::I32 { "i32" } else { "f32" };
        let inputs = [raw(a), raw(b)];
        if rank == 1 && sa[0] <= 1 && sb[0] <= 1 {
            // Whole texels, or one value for all.
            let read = |s: usize, name: &str| {
                if s == 1 { format!("{name}4(pixel())") } else { format!("uvec4({name}(0))") }
            };
            let source = || {
                format!(
                    "{}void main() {{ uvec4 x = {}; uvec4 y = {};\n\
                     o0 = uvec4(f(x.x, y.x), f(x.y, y.y), f(x.z, y.z), f(x.w, y.w)); }}",
                    head(),
                    read(sa[0], "A"),
                    read(sb[0], "B")
                )
            };
            return self.run(&format!("{op:?}_{lane}_{}{}", sa[0], sb[0]), source, &inputs, &[], len);
        }
        let params: Vec<i32> = sizes.iter().chain(&sa).chain(&sb).map(|&v| v as i32).collect();
        let source = || {
            let (at_a, at_b) = (offset_fn("at_a", rank, 0, rank), offset_fn("at_b", rank, 0, 2 * rank));
            words(&format!("{}{at_a}{at_b}uint word(int i) {{ return f(A(at_a(i, 0)), B(at_b(i, 0))); }}", head()))
        };
        self.run(&format!("{op:?}_{lane}_bc{rank}"), source, &inputs, &params, len)
    }

    fn reduce(&self, ty: DType, op: Reduce, a: &Buf, outer: usize, n: usize, inner: usize) -> Buf {
        let (init, step) = match op {
            Reduce::Sum => ("T(0)", "acc + v"),
            Reduce::Max => ("LOAD(A(base))", "mx(acc, v)"),
            Reduce::Min => ("LOAD(A(base))", "mn(acc, v)"),
            Reduce::Prod => ("T(1)", "acc * v"),
        };
        let key = format!("reduce_{op:?}_{}", if ty == DType::I32 { "i32" } else { "f32" });
        let (mut cur, mut n) = (a.clone(), n);
        loop {
            let parts = n.div_ceil(REDUCE_FAN);
            let source = || {
                words(&format!(
                    "{}{NAN_FN}uint word(int i) {{
    int col = i % p[1]; i /= p[1];
    int first = i % p[2] * {REDUCE_FAN};
    int count = min({REDUCE_FAN}, p[0] - first);
    int base = (i / p[2] * p[0] + first) * p[1] + col;
    T acc = {init};
    for (int j = 0; j < count; j++) {{ T v = LOAD(A(base + j * p[1])); acc = {step}; }}
    return SAVE(acc);
}}",
                    glsl(ty)
                ))
            };
            let params = [n, inner, parts].map(|v| v as i32);
            cur = self.run(&key, source, &[raw(&cur)], &params, outer * parts * inner);
            n = parts;
            if n <= 1 {
                return cur;
            }
        }
    }

    fn gather(&self, a: &Buf, v: &View) -> Buf {
        let (sizes, [st]) = collapse(&v.sizes, [&v.strides]);
        let rank = sizes.len();
        let mut params = vec![v.offset as i32];
        params.extend(sizes.iter().chain(&st).map(|&v| v as i32));
        let source = || words(&format!("{}uint word(int i) {{ return A(at(i, p[0])); }}", offset_fn("at", rank, 1, 1 + rank)));
        self.run(&format!("gather{rank}"), source, &[raw(a)], &params, v.len())
    }

    fn concat(&self, a: &Buf, b: &Buf, outer: usize, na: usize, nb: usize) -> Option<Buf> {
        // An empty part has no texture to read.
        if outer * na == 0 || outer * nb == 0 {
            return None;
        }
        let source = || {
            words(
                "uint word(int i) {
    int row = i / (p[0] + p[1]), col = i % (p[0] + p[1]);
    return col < p[0] ? A(row * p[0] + col) : B(row * p[1] + col - p[0]);
}",
            )
        };
        Some(self.run("concat", source, &[raw(a), raw(b)], &[na as i32, nb as i32], outer * (na + nb)))
    }

    fn scatter(&self, a: &Buf, v: &View, len: usize) -> Buf {
        // Runs over the output: an element is inside the view when every stride, largest first,
        // divides out with an in-range index. Holds for the box-shaped views `Tensor` builds.
        let mut dims: Vec<(usize, usize)> = v.sizes.iter().copied().zip(v.strides.iter().copied()).collect();
        dims.retain(|d| d.0 != 1);
        assert!(super::is_box(&dims), "scatter needs a non-overlapping row-major view");
        let mut params = vec![v.offset as i32];
        params.extend(dims.iter().flat_map(|d| [d.0 as i32, d.1 as i32]));
        let source = || {
            let mut s = "uint word(int i) {\nif (i < p[0]) { return 0u; }\nint r = i - p[0]; int src = 0; int q;\n".to_string();
            for d in 0..dims.len() {
                let (size, stride) = (1 + 2 * d, 2 + 2 * d);
                s += &format!("q = r / p[{stride}]; if (q >= p[{size}]) {{ return 0u; }} r -= q * p[{stride}]; src = src * p[{size}] + q;\n");
            }
            words(&(s + "return r == 0 ? A(src) : 0u;\n}"))
        };
        // An empty view has nothing to read, not even its first element.
        if v.is_empty() {
            return self.upload(vec![0; len]);
        }
        self.run(&format!("scatter{}", dims.len()), source, &[raw(a)], &params, len)
    }

    fn matmul(&self, a: &Buf, b: &Buf, d: MatMul) -> Buf {
        let MatMul { batch, m, k, n, ta, tb } = d;
        if k == 0 {
            return self.upload(vec![0; batch * m * n]);
        }
        let (row, col) = if ta { (1, m) } else { (k, 1) };
        let pa = self.pack(raw(a), batch, m, k, row, col);
        let (row, col) = if tb { (k, 1) } else { (1, n) };
        let pb = self.pack_weights(raw(b), batch, n, k, row, col);
        let (rows, cols) = (m.div_ceil(4), n.div_ceil(4));
        let params = [k, rows, cols].map(|v| v as i32);
        let texels = batch * rows * cols;
        let out = self.draw("product", || PRODUCT.into(), &[&pa, &pb], &params, texels, texels * k * 16);
        self.unpack(out, [batch, m, 1, n])
    }

    fn select(&self, a: &Buf, idx: &[u32], width: usize) -> Buf {
        self.select_indexed(a, &self.upload(idx.to_vec()), idx.len(), width).unwrap()
    }

    fn select_indexed(&self, a: &Buf, idx: &Buf, count: usize, width: usize) -> Option<Buf> {
        let source = || words("uint word(int i) { return A(int(B(i / p[0])) * p[0] + i % p[0]); }");
        Some(self.run("select", source, &[raw(a), raw(idx)], &[width as i32], count * width))
    }

    fn select_reduce(&self, op: Reduce, a: &Buf, idx: &[u32], rows: usize, width: usize) -> Buf {
        let table = self.upload_words(group_rows(idx, rows));
        let step = match op {
            Reduce::Sum => "acc + v",
            Reduce::Prod => "acc * v",
            Reduce::Max => "mx(acc, v)",
            Reduce::Min => "mn(acc, v)",
        };
        let source = || {
            words(&format!(
                "{}{NAN_FN}uint word(int i) {{
    int row = i / p[0]; int col = i % p[0];
    float acc = intBitsToFloat(p[2]);
    int end = int(B(row + 1));
    for (int j = int(B(row)); j < end; j++) {{
        float v = uintBitsToFloat(A(int(B(p[1] + 1 + j)) * p[0] + col));
        acc = {step};
    }}
    return floatBitsToUint(acc);
}}",
                glsl(DType::F32)
            ))
        };
        let params = [width as i32, rows as i32, op.identity().to_bits() as i32];
        self.run(&format!("select_{op:?}"), source, &[raw(a), &table], &params, rows * width)
    }

    fn fold(&self, a: &Buf, f: Fold) -> Buf {
        let mut params = vec![f.c as i32];
        for v in [f.size, f.kernel, f.stride, f.dilation, f.windows()] {
            params.extend(v.map(|v| v as i32));
        }
        // Per output element, the kernel positions that land on it: `pos - k * dilation` must be
        // a whole number of strides from a window start.
        let source = || {
            words(
                "bool lands(int pos, int k, int d, out int win) {
    int r = pos - k * p[10 + d];
    win = r / p[7 + d];
    return r >= 0 && r % p[7 + d] == 0 && win < p[13 + d];
}
uint word(int i) {
    int z = i % p[3]; i /= p[3];
    int x = i % p[2]; i /= p[2];
    int y = i % p[1]; i /= p[1];
    int ch = i % p[0]; int img = i / p[0];
    float acc = 0.0;
    int wy, wx, wz;
    for (int u = 0; u < p[4]; u++) {
        if (!lands(y, u, 0, wy)) { continue; }
        for (int v = 0; v < p[5]; v++) {
            if (!lands(x, v, 1, wx)) { continue; }
            for (int t = 0; t < p[6]; t++) {
                if (!lands(z, t, 2, wz)) { continue; }
                int win = ((img * p[13] + wy) * p[14] + wx) * p[15] + wz;
                acc += uintBitsToFloat(A((((win * p[0] + ch) * p[4] + u) * p[5] + v) * p[6] + t));
            }
        }
    }
    return floatBitsToUint(acc);
}",
            )
        };
        self.run("fold", source, &[raw(a)], &params, f.len())
    }

    fn conv2d(&self, x: &Buf, weight: &Buf, c: Conv) -> Option<Buf> {
        let (lh, lw) = (c.lh(), c.lw());
        let (ph, pw) = (c.h + 2 * c.padding, c.w + 2 * c.padding);
        let k = c.c * c.kh * c.kw;
        if c.n * c.out * k == 0 {
            return None;
        }
        let params = [c.h, c.w, ph, pw, c.padding, c.stride].map(|v| v as i32);
        let [image] = self.draw("image", || IMAGE.into(), &[raw(x)], &params, c.n * c.c * ph * pw, 0);
        let w = self.pack_weights(raw(weight), 1, c.out, k, k, 1);
        let (blocks, cols) = (c.out.div_ceil(4), lw.div_ceil(4));
        let params = [c.c, c.kh, c.kw, c.stride, ph, pw, blocks, lh, cols].map(|v| v as i32);
        let texels = c.n * blocks * lh * cols;
        let out = self.draw("conv", || CONV.into(), &[&image, &w], &params, texels, texels * k * 16);
        Some(self.unpack(out, [c.n, c.out, lh, lw]))
    }

    fn depthwise(&self, a: &Buf, b: &Buf, f: Fold, pass: Pass) -> Option<Buf> {
        let windows = f.windows();
        let (kernel, image) = (f.c * f.kernel.iter().product::<usize>(), f.len());
        let out = f.n * f.c * windows.iter().product::<usize>();
        if pass != Pass::Forward {
            // Gradients go through the host.
            let second = if pass == Pass::InputGrad { kernel } else { image };
            let up = |b: &Buf, len| cpu::Cpu.upload(self.download(b, len));
            let g = cpu::Cpu.depthwise(&up(a, out), &up(b, second), f, pass)?;
            let len = if pass == Pass::InputGrad { image } else { kernel };
            return Some(self.upload(cpu::Cpu.download(&g, len)));
        }
        let mut params = vec![f.c as i32];
        for v in [f.size, f.kernel, f.stride, f.dilation, windows] {
            params.extend(v.map(|v| v as i32));
        }
        let source = || {
            words(
                "uint word(int i) {
    int z = i % p[15] * p[9]; i /= p[15];
    int x = i % p[14] * p[8]; i /= p[14];
    int y = i % p[13] * p[7]; i /= p[13];
    int w = i % p[0] * p[4] * p[5] * p[6];
    float acc = 0.0;
    for (int u = 0; u < p[4]; u++) {
        for (int v = 0; v < p[5]; v++) {
            int row = ((i * p[1] + y + u * p[10]) * p[2] + x + v * p[11]) * p[3] + z;
            for (int t = 0; t < p[6]; t++) {
                acc += uintBitsToFloat(A(row + t * p[12])) * uintBitsToFloat(B(w));
                w++;
            }
        }
    }
    return floatBitsToUint(acc);
}",
            )
        };
        Some(self.run("depthwise", source, &[raw(a), raw(b)], &params, out))
    }
}
