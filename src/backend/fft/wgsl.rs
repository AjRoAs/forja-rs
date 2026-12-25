//! `fft_local` and `fft_chirp` for the devices that run WGSL. A shader is compiled for each length, so the
//! passes and their radices are written out instead of chosen at run time.

use super::*;
use crate::backend::Shader;

/// The names of these shaders start so. They write their local memory before they read it, and none of their
/// indices leaves a buffer whose size [`local`] or [`chirp`] has checked.
pub(crate) const LOCAL: &str = "fft_local_";
const ITEMS: usize = LOCAL_ITEMS;
/// Groups along one axis of a dispatch.
const ACROSS: usize = 65535;

/// The passes over the first `here` signals of `h` points in `s`.
fn passes(h: usize, radices: &[usize]) -> String {
    let mut l = 1;
    let mut code = String::new();
    for &r in radices {
        l *= r;
        let (per, m) = (h / r, h / l);
        let read = |u: usize| (format!("g[{u}].x"), format!("g[{u}].y"));
        let write = |q: usize, re: &str, im: &str| format!("g[{q}] = vec2<f32>({re}, {im});\n");
        let load: String = (0..r).map(|u| format!("g[{u}] = s[x + {}u];\n", u * m)).collect();
        let store: String = (0..r).map(|q| format!("s[y + {}u] = g[{q}];\n", q * per)).collect();
        code += &format!(
            "workgroupBarrier();\n{{\nlet sig = t / {per}u;\nlet j = t % {per}u;\nlet m = {m}u;\nlet k = j / m;\n\
             let x = sig * {h}u + k * {}u + j % m;\nlet y = sig * {h}u + j;\n\
             if (sig < here) {{\n{load}{}}}\nworkgroupBarrier();\nif (sig < here) {{\n{store}}}\n}}\n",
            m * r,
            // The roots of the first pass are all 1. A lone pass reads them, because a binding must be in use.
            butterfly((l > r || l == h).then(twiddle).flatten(), r, read, write)
        );
    }
    code + "workgroupBarrier();\n"
}

/// What both shaders share. Parameters: groups along x, signals and the scale.
fn whole(body: &str, per_group: usize, h: usize, double: usize, shift: u32) -> String {
    let body = body.replace("@P5", &format!("{double}u")).replace("@P6", &format!("{shift}u"));
    format!(
        "var<workgroup> s: array<vec2<f32>, {}>;\n\
         @compute @workgroup_size({ITEMS})\n\
         fn main(@builtin(workgroup_id) id: vec3<u32>, @builtin(local_invocation_index) t: u32) {{\n\
         let sig0 = (id.x + id.y * p[0]) * {per_group}u;\nlet count = p[1];\nlet scale = bitcast<f32>(p[2]);\n\
         let here = min(count - min(sig0, count), {per_group}u);\nvar g: array<vec2<f32>, 16>;\n{}}}\n",
        per_group * h,
        in_wgsl(&body)
    )
}

fn local_source(h: usize, plan: &LocalPlan, radices: &[usize], kind: Kind, shift: u32) -> String {
    let (per, each) = (plan.per_group as usize, (plan.per_group as usize * h).div_ceil(ITEMS));
    let real = !matches!(kind, Kind::Complex { .. });
    let swap = matches!(kind, Kind::Half | Kind::Complex { inverse: true });
    let swapped = |v: &str| if swap { format!("{v}.yx") } else { v.into() };
    let load = if kind == Kind::Half {
        format!(
            "let k = i % {h}u;\nlet first = (sig0 + i / {h}u) * {}u;\n\
             var u = a[first + k];\nvar v = a[first + {h}u - k];\nif (k == 0u) {{ u.y = 0.0; v.y = 0.0; }}\n\
             let sr = u.x + v.x;\nlet si = u.y - v.y;\nlet dr = u.x - v.x;\nlet di = u.y + v.y;\n{}\
             let z = vec2<f32>(sr - (di * c - dr * s_), si + (dr * c + di * s_));\ns[i] = {};\n",
            h + 1,
            take_root("k", "c", "s_"),
            swapped("z")
        )
    } else {
        format!("s[i] = {};\n", swapped(&format!("a[sig0 * {h}u + i]")))
    };
    let (out, store) = if kind == Kind::Real {
        let store = format!(
            "let sig = i / {out}u;\nlet k = i % {out}u;\n\
             let u = s[sig * {h}u + k % {h}u];\nlet v = s[sig * {h}u + ({h}u - k) % {h}u];\n\
             let sr = u.x + v.x;\nlet si = u.y - v.y;\nlet dr = u.x - v.x;\nlet di = u.y + v.y;\n{}\
             o[sig0 * {out}u + i] = vec2<f32>(sr + (dr * s_ + di * c), si - (dr * c - di * s_)) * (scale * 0.5);\n",
            take_root("k", "c", "s_"),
            out = h + 1,
        );
        (h + 1, store)
    } else {
        (h, format!("o[sig0 * {h}u + i] = {} * scale;\n", swapped("s[i]")))
    };
    let body = format!(
        "for (var e = 0u; e < {each}u; e++) {{\nlet i = t + e * {ITEMS}u;\nif (i < here * {h}u) {{\n{load}}}\n}}\n\
         {}for (var e = 0u; e < {}u; e++) {{\nlet i = t + e * {ITEMS}u;\nif (i < here * {out}u) {{\n{store}}}\n}}\n",
        passes(h, radices),
        (per * out).div_ceil(ITEMS)
    );
    whole(&body, per, h, if real { 2 } else { 1 }, shift)
}

/// Two transforms with a product between them. `c` has the `n` numbers that multiply the signal and the
/// result, and then the `h` that multiply the transform. `n` is the parameter 3.
fn chirp_source(h: usize, plan: &LocalPlan, radices: &[usize], shift: u32) -> String {
    let (per, each) = (plan.per_group as usize, (plan.per_group as usize * h).div_ceil(ITEMS));
    let times = "vec2<f32>(u.x * v.x - u.y * v.y, u.x * v.y + u.y * v.x)";
    let all = passes(h, radices);
    let body = format!(
        "let n = p[3];\nfor (var e = 0u; e < {each}u; e++) {{\nlet i = t + e * {ITEMS}u;\nlet k = i % {h}u;\n\
         if (i < here * {h}u) {{\nvar z = vec2<f32>(0.0);\nif (k < n) {{\n\
         let u = a[(sig0 + i / {h}u) * n + k];\nlet v = c[k];\nz = {times};\n}}\ns[i] = z;\n}}\n}}\n{all}\
         for (var e = 0u; e < {each}u; e++) {{\nlet i = t + e * {ITEMS}u;\nif (i < here * {h}u) {{\n\
         let u = s[i];\nlet v = c[n + i % {h}u];\ns[i] = {times}.yx;\n}}\n}}\n{all}\
         for (var i = t; i < here * n; i += {ITEMS}u) {{\nlet k = i % n;\n\
         let u = s[i / n * {h}u + k].yx;\nlet v = c[k];\no[sig0 * n + i] = {times} * scale;\n}}\n"
    );
    whole(&body, per, h, 1, shift)
}

/// The plan for `h` points in the local memory that the device has, and its radices.
fn plan(b: &dyn Backend, h: usize) -> Option<(LocalPlan, Vec<usize>)> {
    let room = b.shared_memory()? as usize / 8 / h.max(1);
    let mut plan = LocalPlan::new(h)?;
    plan.per_group = plan.per_group.min(room as u32);
    (plan.per_group > 0).then(|| Some((plan, local_radices(h)?)))?
}
/// Groups along x and y for so many signals.
fn groups(count: usize, plan: &LocalPlan) -> Option<[u32; 3]> {
    let all = count.div_ceil(plan.per_group as usize);
    let (across, down) = (all.min(ACROSS), all.div_ceil(ACROSS));
    (count > 0 && down <= ACROSS).then_some([across as u32, down as u32, 1])
}

/// The transform `t` in the local memory of one launch, or `None` where that does not go.
pub(super) fn local(b: &dyn Backend, x: &Buf, table: &Buf, shift: u32, t: &Transform) -> Option<Buf> {
    let h = t.points();
    let (plan, radices) = plan(b, h)?;
    let groups = groups(t.count, &plan)?;
    let words = t.count * t.sizes().1;
    u32::try_from(t.count.checked_mul(2 * (h + 1))?).ok()?;
    let kind = match t.kind {
        Kind::Complex { inverse: false } => "complex",
        Kind::Complex { inverse: true } => "inverse",
        Kind::Real => "real",
        Kind::Half => "half",
    };
    // A binding that the shader does not read has no place in it: one complex point takes no root.
    let inputs = if h > 1 || matches!(t.kind, Kind::Real | Kind::Half) { 2 } else { 1 };
    let shader = Shader {
        name: &format!("{LOCAL}{h}_{}_{kind}", plan.per_group),
        output: "vec2<f32>",
        inputs: &["vec2<f32>", "f32"][..inputs],
        source: &|| local_source(h, &plan, &radices, t.kind, shift),
    };
    let p = [groups[0], t.count as u32, (t.scale as f32).to_bits()];
    b.dispatch(&shader, &[x, table][..inputs], &p, words, groups)
}

/// [`super::chirp`] in one launch.
pub(super) fn chirp(b: &dyn Backend, x: [&Buf; 3], shift: u32, [n, h, count]: [usize; 3], scale: f32) -> Option<Buf> {
    let (plan, radices) = plan(b, h)?;
    let groups = groups(count, &plan)?;
    u32::try_from(count.checked_mul(2 * h)?).ok()?;
    let shader = Shader {
        name: &format!("{LOCAL}chirp_{h}_{}", plan.per_group),
        output: "vec2<f32>",
        inputs: &["vec2<f32>", "f32", "vec2<f32>"],
        source: &|| chirp_source(h, &plan, &radices, shift),
    };
    b.dispatch(&shader, &x, &[groups[0], count as u32, scale.to_bits(), n as u32], 2 * count * n, groups)
}
