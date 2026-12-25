//! A whole sequence of a small recurrent layer in one dispatch, and its gradient: `native/recurrent_whole.c` in
//! WGSL, with a shader for each number of units. A dispatch for each step waits for the one before, which took
//! most of the time of these layers.

use super::layers::GATE_FN;
use super::*;

/// The keys of these shaders start so. They are compiled without checks: every index is a constant or comes from
/// sizes that [`Gpu::fits_whole`] has seen, and local memory is written before it is read.
pub(super) const WHOLE: &str = "recurrent_whole_";
/// Units, and rows of weights in all sequences, up to which a layer takes one dispatch.
const UNITS: usize = 128;
const ROWS: usize = 384;
const STEPS: usize = 1 << 14;

/// How the weights of a cell are shared: rows of each item, and columns of each row that it keeps in registers.
struct Share {
    n: usize,
    gates: usize,
    rows: usize,
    kept: usize,
}

impl Share {
    fn new(cell: Cell, n: usize) -> Share {
        let (rows, kept) = if cell == Cell::Lstm { (2, 108) } else { (1, 128) };
        Share { n, gates: cell.gates(), rows, kept: kept.min(n) }
    }
    fn items(&self) -> usize {
        self.gates * self.n / self.rows
    }
    /// Row `e` of the item.
    fn row(&self, e: usize) -> String {
        format!("(t + {}u)", e * self.items())
    }
    /// Declares the weights and takes them. `weight(row, column)` is where one of them is in `w`.
    fn take(&self, weight: impl Fn(&str, usize) -> String) -> (String, String) {
        let far = self.n - self.kept;
        let shared = match far {
            0 => String::new(),
            _ => format!("var<workgroup> far: array<vec4<f32>, {}>;\n", self.gates * self.n * far / 4),
        };
        let mut code = String::new();
        for e in 0..self.rows {
            for c in (0..self.n).step_by(4) {
                let four: Vec<String> = (c..c + 4).map(|c| format!("w[{}]", weight(&self.row(e), c))).collect();
                let four = format!("vec4<f32>({})", four.join(", "));
                code += &match c < self.kept {
                    true => format!("let w{e}_{c} = {four};\n"),
                    false => format!("{} = {four};\n", self.far(e, c)),
                };
            }
        }
        (shared, code)
    }
    fn far(&self, e: usize, c: usize) -> String {
        format!("far[{}u + {}]", (c - self.kept) / 4 * self.gates * self.n, self.row(e))
    }
    /// Adds the rows by the vector in `s` that starts at `from(e)` to `a0` and `a1`.
    fn product(&self, from: impl Fn(usize) -> String) -> String {
        let mut code = String::from("{\n");
        for e in 0..self.rows {
            code += &format!("let from{e} = {};\n", from(e));
            for c in (0..self.n).step_by(4) {
                let w = if c < self.kept { format!("w{e}_{c}") } else { self.far(e, c) };
                code += &format!("{{ let y = s[from{e} + {}u]; let x = {w};\na{e} = fma(x.w, y.w, fma(x.z, y.z, fma(x.y, y.y, fma(x.x, y.x, a{e})))); }}\n", c / 4);
            }
        }
        code + "}\n"
    }
    fn each(&self, code: impl Fn(usize) -> String) -> String {
        (0..self.rows).map(code).collect()
    }
}

/// The buffers of vectors, besides the result: units are multiples of 4, and so is where each row of them starts.
const VECTORS: [&str; 4] = ["h0", "c0", "kept", "grad"];

/// Four values from `at` on of an array.
fn four(from: &str, at: &str) -> String {
    if VECTORS.contains(&from) {
        return format!("{from}[({at}) / 4u]");
    }
    format!("vec4<f32>({from}[{at}], {from}[{at} + 1u], {from}[{at} + 2u], {from}[{at} + 3u])")
}
/// Writes the vector `v` from `at` on of the result.
fn put(at: &str, v: &str) -> String {
    format!("o[({at}) / 4u] = {v};\n")
}
fn bind(inputs: &[&'static str]) -> String {
    let kind = |name: &str| if VECTORS.contains(&name) { "vec4<f32>" } else { "f32" };
    header("vec4<f32>", &inputs.iter().map(|name| (*name, kind(name))).collect::<Vec<_>>())
}

fn functions() -> String {
    String::from(GATE_FN)
        + TANH_FN
        + "fn th4(x: vec4<f32>) -> vec4<f32> { return vec4<f32>(th(x.x), th(x.y), th(x.z), th(x.w)); }\n"
}

/// What both begin with. Parameters: sequences of all directions, time, whether time runs backwards, and
/// sequences per direction. Item `t` has units `u..u + 4`, if there are.
fn start(s: &Share, shared: &str) -> String {
    let (n, high) = (s.n, s.n * s.gates);
    format!(
        "{shared}var<workgroup> r: array<f32, {high}>;
@compute @workgroup_size({items})
fn main(@builtin(workgroup_id) id: vec3<u32>, @builtin(local_invocation_index) t: u32) {{
let seq = id.x; let all = p[0]; let time = p[1]; let dir = seq / p[3]; let back = (p[2] ^ dir) == 1u;
let unit = t < {quarter}u; let u = 4u * t;
",
        items = s.items(),
        quarter = n / 4
    )
}

/// The forward pass, with the buffers of [`Backend::recurrent`]. `w` has the matrices turned.
fn there(cell: Cell, n: usize, keep: bool) -> String {
    let s = Share::new(cell, n);
    let high = n * s.gates;
    let (shared, take) = s.take(|row, c| format!("dir * {}u + {}u + {row}", high * n, c * high));
    // The last gate of a GRU meets its input after the reset gate.
    let early = |e: usize, code: String| match cell {
        Cell::Gru => format!("if ({} < {}u) {{ {code} }}\n", s.row(e), 2 * n),
        _ => code + "\n",
    };
    let act = |e: usize| {
        let row = s.row(e);
        match cell {
            Cell::Tanh => format!("a{e} = th(a{e});\n"),
            Cell::Gru => format!("if ({row} < {}u) {{ a{e} = gate(a{e}); }}\n", 2 * n),
            Cell::Lstm => format!("if ({row} / {n}u == 2u) {{ a{e} = th(a{e}); }} else {{ a{e} = gate(a{e}); }}\n"),
        }
    };
    let trace = |k: usize| format!("trace + {}u + u", k * n);
    let gate = |k: usize| four("r", &format!("{}u + u", k * n));
    let mut now = match cell {
        Cell::Tanh => format!("h = {};\n", gate(0)),
        Cell::Gru => format!(
            "let g0 = {}; let g1 = {}; let g3 = {};\nlet g2 = th4({} + input + g0 * g3);\nh = (vec4<f32>(1.0) - g1) * g2 + g1 * h;\n",
            gate(0),
            gate(1),
            gate(2),
            four("z", &format!("place * {high}u + {}u + u", 2 * n)),
        ),
        Cell::Lstm => format!(
            "let g0 = {}; let g1 = {}; let g2 = {}; let g3 = {};\nnow = g1 * now + g0 * g2;\nh = g3 * th4(now);\n",
            gate(0),
            gate(1),
            gate(2),
            gate(3)
        ),
    };
    if keep && cell != Cell::Tanh {
        now += &(put(&trace(0), "g0") + &put(&trace(1), "g1"));
        now += &match cell {
            Cell::Gru => put(&trace(2), "g2") + &put(&trace(3), "g3"),
            _ => put(&trace(2), "g2") + &put(&trace(3), "g3") + &put(&format!("(all * (5u * time + 4u) + place) * {n}u + u"), "now"),
        };
    }
    let biases = s.each(|e| {
        let both = format!("bias{e} += b[(2u * dir + 1u) * {high}u + {}];", s.row(e));
        format!("var bias{e} = b[2u * dir * {high}u + {}];\n", s.row(e)) + &early(e, both)
    });
    let input = four("b", &format!("(2u * dir + 1u) * {high}u + {}u + u", (s.gates - 1) * n));
    bind(&["z", "w", "b", "h0", "c0"])
        + &functions()
        + &format!("var<workgroup> s: array<vec4<f32>, {}>;\n", n / 4)
        + &start(&s, &shared)
        + &take
        + &biases
        + &format!(
            "var h = vec4<f32>(); var now = vec4<f32>(); var input = vec4<f32>();
let last = (all * time + seq) * {n}u + u;
if (unit) {{
    h = {h0}; now = {c0};
    {input}s[t] = h;
    {keep_h}{keep_c}}}
workgroupBarrier();
for (var step = 0u; step < time; step++) {{
    let place = seq * time + select(step, time - 1u - step, back);
    let trace = (all * (time + 4u) + place * 4u) * {n}u;
    {sums}{inputs}{product}{acts}{results}workgroupBarrier();
    if (unit) {{
        {now}s[t] = h;
        {out}}}
    workgroupBarrier();
}}
if (unit) {{ {last_h}{last_c}}}
}}",
            h0 = four("h0", &format!("seq * {n}u + u")),
            c0 = four("c0", &format!("seq * {n}u + u")),
            input = if cell == Cell::Gru { format!("input = {input};\n    ") } else { String::new() },
            keep_h = put(&format!("last + 2u * all * {n}u"), "h"),
            keep_c = put(&format!("last + 3u * all * {n}u"), "now"),
            sums = s.each(|e| format!("var a{e} = bias{e};\n")),
            inputs = s.each(|e| early(e, format!("a{e} += z[place * {high}u + {}];", s.row(e)))),
            product = s.product(|_| "0u".into()),
            acts = s.each(act),
            results = s.each(|e| format!("r[{}] = a{e};\n", s.row(e))),
            out = put(&format!("place * {n}u + u"), "h"),
            last_h = put("last", "h"),
            last_c = put(&format!("last + all * {n}u"), "now"),
        )
}

/// The gradient, with the buffers of [`Backend::recurrent_grad`]. A row is a gate and a unit, with the weights of
/// that gate that multiply the unit.
fn back(cell: Cell, n: usize) -> String {
    let s = Share::new(cell, n);
    let gates = s.gates;
    let (shared, take) = s.take(|row, c| format!("((dir * {gates}u + {row} / {n}u) * {n}u + {c}u) * {n}u + {row} % {n}u"));
    let sum: String = (0..gates).map(|g| format!("dh += {};\n", four("r", &format!("{}u + u", g * n)))).collect();
    let trace: String = (0..gates.min(3) + (gates > 1) as usize)
        .map(|k| format!("g{k} = {};\n", four("kept", &format!("(all * (time + 4u) + place * 4u + {k}u) * {n}u + u"))))
        .collect();
    let trace = if cell == Cell::Tanh { String::new() } else { trace };
    let cells = "all * (5u * time + 4u)";
    let states = format!("all * time * {gates}u");
    let read = match cell {
        Cell::Tanh => format!("h = {};\n", four("kept", &format!("place * {n}u + u"))),
        Cell::Gru => format!(
            "before = {};\n",
            four("kept", &format!("select(old, all * (time + 2u) + seq, step == 1u) * {n}u + u"))
        ),
        Cell::Lstm => format!(
            "h = {};\nbefore = {};\n",
            four("kept", &format!("({cells} + place) * {n}u + u")),
            four("kept", &format!("select({cells} + old, all * (time + 3u) + seq, step == 1u) * {n}u + u"))
        ),
    };
    let one = "vec4<f32>(1.0)";
    let slope = |k: usize, v: &str| {
        format!("let d{k} = {v};\ns[{}u + t] = d{k};\n", k * n / 4) + &put(&format!("(place * {gates}u + {k}u) * {n}u + u"), &format!("d{k}"))
    };
    let slopes = match cell {
        Cell::Tanh => slope(0, &format!("dh * ({one} - h * h)")),
        Cell::Gru => {
            format!("let dn = dh * ({one} - g1) * ({one} - g2 * g2);\n")
                + &slope(0, &format!("dn * g3 * (g0 * ({one} - g0))"))
                + &slope(1, &format!("dh * (before - g2) * (g1 * ({one} - g1))"))
                + &put(&format!("(place * {gates}u + 2u) * {n}u + u"), "dn")
                // What reaches the product of the states went through the reset gate.
                + &format!("s[{}u + t] = dn * g0;\n", 2 * n / 4)
                + &put(&format!("({states} + 3u * all + place) * {n}u + u"), "dn * g0")
                + "direct = dh * g1;\n"
        }
        Cell::Lstm => {
            format!("let c = th4(h);\ndc += dh * g3 * ({one} - c * c);\n")
                + &slope(0, &format!("dc * g2 * (g0 * ({one} - g0))"))
                + &slope(1, &format!("dc * before * (g1 * ({one} - g1))"))
                + &slope(2, &format!("dc * g0 * ({one} - g2 * g2)"))
                + &slope(3, &format!("dh * c * (g3 * ({one} - g3))"))
                + "dc *= g1;\n"
        }
    };
    bind(&["kept", "w", "grad"])
        + &functions()
        + &format!("var<workgroup> s: array<vec4<f32>, {}>;\n", gates * n / 4)
        + &start(&s, &shared)
        + &take
        + &format!(
            "var direct = vec4<f32>(); var dc = vec4<f32>();
if (unit) {{ {first_c}}}
for (var turn = 0u; turn <= time; turn++) {{
    let step = time - turn;
    let place = seq * time + select(step - 1u, time - step, back);
    let old = select(place - 1u, place + 1u, back);
    {sums}if (turn > 0u) {product}{results}var dh = vec4<f32>(); var h = dh; var before = dh; var g0 = dh; var g1 = dh; var g2 = dh; var g3 = dh;
    if (unit && step > 0u) {{
        dh = {given};
        if (turn == 0u) {{ dh += {given_last}; }}
        {trace}{read}}}
    workgroupBarrier();
    if (unit) {{
        dh += direct;
        {sum}if (step > 0u) {{
            {slopes}}} else {{
            {first_dh}{first_dc}}}
    }}
    workgroupBarrier();
}}
}}",
            first_c = match cell {
                Cell::Lstm => format!("dc = {};\n", four("grad", &format!("(all * (time + 1u) + seq) * {n}u + u"))),
                _ => String::new(),
            },
            sums = s.each(|e| format!("var a{e} = 0.0;\n")),
            product = s.product(|e| format!("{} / {n}u * {}u", s.row(e), n / 4)),
            results = s.each(|e| format!("r[{}] = a{e};\n", s.row(e))),
            given = four("grad", &format!("place * {n}u + u")),
            given_last = four("grad", &format!("(all * time + seq) * {n}u + u")),
            first_dh = put(&format!("({states} + seq) * {n}u + u"), "dh"),
            first_dc = put(&format!("({states} + all + seq) * {n}u + u"), "dc"),
        )
}

impl Gpu {
    /// Whether a layer goes in one dispatch: on NVIDIA, whose groups have registers for the weights.
    pub(super) fn fits_whole(&self, r: Recurrence) -> bool {
        let limits = self.device.limits();
        let most = limits.max_compute_invocations_per_workgroup.min(limits.max_compute_workgroup_size_x);
        let items = Share::new(r.cell, r.hidden).items();
        self.roomy
            && r.hidden.is_multiple_of(4)
            && (4..=UNITS).contains(&r.hidden)
            && (1..=STEPS).contains(&r.time)
            && (1..=ROWS).contains(&(r.sequences() * r.cell.gates()))
            && limits.max_storage_buffers_per_shader_stage >= 7
            && items <= most as usize
    }

    fn launch_whole(&self, r: Recurrence, name: &str, source: impl FnOnce() -> String, out: &Buf, inputs: &[&Buf]) {
        let key = format!("{WHOLE}{name}_{}_{}", r.cell as usize, r.hidden);
        let p = [r.sequences(), r.time, r.reverse as usize, r.batch].map(|v| v as u32).to_vec();
        let inputs: Vec<_> = inputs.iter().map(|b| raw(b)).collect();
        self.run_into(&key, source, raw(out), &inputs, p, [r.sequences() as u32, 1, 1]);
    }

    pub(super) fn whole_layer(&self, z: &Buf, w: &Buf, bias: &Buf, [h, c]: [&Buf; 2], r: Recurrence) -> Buf {
        let (n, high) = (r.hidden, r.cell.gates() * r.hidden);
        let turned = View { offset: 0, sizes: vec![r.dirs, n, high], strides: vec![high * n, 1, n] };
        let w = self.gather(w, &turned);
        let out: Buf = Arc::new(self.alloc(r.words()));
        let name = if r.keep { "keep" } else { "run" };
        self.launch_whole(r, name, || there(r.cell, n, r.keep), &out, &[z, &w, bias, h, c]);
        out
    }

    pub(super) fn whole_slopes(&self, kept: &Buf, w: &Buf, grad: &Buf, r: Recurrence) -> Buf {
        let out: Buf = Arc::new(self.alloc(r.grad_words()));
        self.launch_whole(r, "back", || back(r.cell, r.hidden), &out, &[kept, w, grad]);
        out
    }
}
