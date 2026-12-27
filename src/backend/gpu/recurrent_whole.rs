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
/// The most sequences on a Radeon, where one dispatch won with every number of them: 512 of 64 units took 0.42 ms
/// instead of 1.13. Without a gradient, a GRU of more than 64 units goes in tiles from this many on.
const SEQUENCES: usize = 1 << 14;
const GRU_SEQUENCES: usize = 48;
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
    /// Bytes that a group shares: the weights out of the registers, the vector and the sums.
    fn shared(&self) -> usize {
        4 * self.gates * self.n * (self.n - self.kept + 2)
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
                code += &format!("{{ let y = {}; let x = {w};\na{e} = fma(x.w, y.w, fma(x.z, y.z, fma(x.y, y.y, fma(x.x, y.x, a{e})))); }}\n", shared_four(&format!("from{e} + {c}u")));
            }
        }
        code + "}\n"
    }
    fn each(&self, code: impl Fn(usize) -> String) -> String {
        (0..self.rows).map(code).collect()
    }
}

fn at(from: &str, at: &str) -> String {
    format!("{from}[{at}]")
}
/// Writes `v` at `at` of the result.
fn put(at: &str, v: &str) -> String {
    put_in("o", at, v)
}
fn put_in(to: &str, at: &str, v: &str) -> String {
    format!("{to}[{at}] = {v};\n")
}
/// The buffers of a kernel: the result, the parameters, what it reads and other results.
fn bind(inputs: &[&'static str], more: &[(&str, &str)]) -> String {
    let mut code = header("f32", &inputs.iter().map(|&name| (name, "f32")).collect::<Vec<_>>());
    for (i, (name, kind)) in more.iter().enumerate() {
        code += &format!("@group(0) @binding({}) var<storage, read_write> {name}: array<{kind}>;\n", inputs.len() + 2 + i);
    }
    code
}
/// Four values of the vector in shared memory, from `at` on.
fn shared_four(at: &str) -> String {
    format!("vec4<f32>(s[{at}], s[{at} + 1u], s[{at} + 2u], s[{at} + 3u])")
}

fn functions() -> String {
    String::from(GATE_FN) + TANH_FN
}

/// What both begin with. Parameters: sequences of all directions, time, whether time runs backwards, and
/// sequences per direction. Item `t` has unit `t`, if there is.
fn start(s: &Share, shared: &str) -> String {
    let (n, high) = (s.n, s.n * s.gates);
    format!(
        "{shared}var<workgroup> r: array<f32, {high}>;
@compute @workgroup_size({items})
fn main(@builtin(workgroup_id) id: vec3<u32>, @builtin(local_invocation_index) t: u32) {{
let seq = id.x; let all = p[0]; let time = p[1]; let dir = seq / p[3]; let back = (p[2] ^ dir) == 1u;
let unit = t < {n}u;
",
        items = s.items(),
    )
}

/// The forward pass, with the buffers of [`Backend::recurrent`], and with `apart` one more for the state before each step.
/// `w` has the matrices turned.
fn there(cell: Cell, n: usize, keep: bool, apart: bool) -> String {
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
    let trace = |k: usize| format!("trace + {}u + t", k * n);
    let gate = |k: usize| at("r", &format!("{}u + t", k * n));
    let mut now = match cell {
        Cell::Tanh => format!("h = {};\n", gate(0)),
        Cell::Gru => format!(
            "let g0 = {}; let g1 = {}; let g3 = {};\nlet g2 = th(own + g0 * g3);\nh = (1.0 - g1) * g2 + g1 * h;\n",
            gate(0),
            gate(1),
            gate(2),
        ),
        Cell::Lstm => format!(
            "let g0 = {}; let g1 = {}; let g2 = {}; let g3 = {};\nnow = g1 * now + g0 * g2;\nh = g3 * th(now);\n",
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
            _ => put(&trace(2), "g2") + &put(&trace(3), "g3") + &put(&format!("(all * (5u * time + 4u) + place) * {n}u + t"), "now"),
        };
    }
    if apart {
        now = put_in("starts", &format!("place * {n}u + t"), "h") + &now;
    }
    let biases = s.each(|e| {
        let both = format!("bias{e} += b[(2u * dir + 1u) * {high}u + {}];", s.row(e));
        format!("var bias{e} = b[2u * dir * {high}u + {}];\n", s.row(e)) + &early(e, both)
    });
    let input = at("b", &format!("(2u * dir + 1u) * {high}u + {}u + t", (s.gates - 1) * n));
    bind(&["z", "w", "b", "h0", "c0"], if apart { &[("starts", "f32")] } else { &[] })
        + &functions()
        + &format!("var<workgroup> s: array<f32, {n}>;\n")
        + &start(&s, &shared)
        + &take
        + &biases
        + &format!(
            "var h = 0.0; var now = 0.0; var input = 0.0;
let last = (all * time + seq) * {n}u + t;
if (unit) {{
    h = {h0}; now = {c0};
    {input}s[t] = h;
    {keep_h}{keep_c}}}
workgroupBarrier();
for (var step = 0u; step < time; step++) {{
    let place = seq * time + select(step, time - 1u - step, back);
    let trace = (all * (time + 4u) + place * 4u) * {n}u;
    {own}{sums}{inputs}{product}{acts}{results}workgroupBarrier();
    if (unit) {{
        {now}s[t] = h;
        {out}}}
    workgroupBarrier();
}}
if (unit) {{ {last_h}{last_c}}}
}}",
            h0 = at("h0", &format!("seq * {n}u + t")),
            c0 = at("c0", &format!("seq * {n}u + t")),
            input = if cell == Cell::Gru { format!("input = {input};\n    ") } else { String::new() },
            keep_h = put(&format!("last + 2u * all * {n}u"), "h"),
            keep_c = put(&format!("last + 3u * all * {n}u"), "now"),
            // Read before the wait, to have it when it ends.
            own = match cell {
                Cell::Gru => format!("var own = input; if (unit) {{ own += z[place * {high}u + {}u + t]; }}\n", 2 * n),
                _ => String::new(),
            },
            sums = s.each(|e| format!("var a{e} = bias{e};\n")),
            inputs = s.each(|e| early(e, format!("a{e} += z[place * {high}u + {}];", s.row(e)))),
            product = s.product(|_| "0u".into()),
            acts = s.each(act),
            results = s.each(|e| format!("r[{}] = a{e};\n", s.row(e))),
            out = put(&format!("place * {n}u + t"), "h"),
            last_h = put("last", "h"),
            last_c = put(&format!("last + all * {n}u"), "now"),
        )
}

/// The gradient, with the buffers of [`Backend::recurrent_grad`], or with `apart` those of [`Backend::recurrent_kept_grad`]. A row is a gate and a unit, with the weights of
/// that gate that multiply the unit.
fn back(cell: Cell, n: usize, apart: bool) -> String {
    let s = Share::new(cell, n);
    let gates = s.gates;
    let (shared, take) = s.take(|row, c| format!("((dir * {gates}u + {row} / {n}u) * {n}u + {c}u) * {n}u + {row} % {n}u"));
    let sum: String = (0..gates).map(|g| format!("dh += {};\n", at("r", &format!("{}u + t", g * n)))).collect();
    let trace: String = (0..gates.min(3) + (gates > 1) as usize)
        .map(|k| format!("g{k} = {};\n", at("kept", &format!("(all * (time + 4u) + place * 4u + {k}u) * {n}u + t"))))
        .collect();
    let trace = if cell == Cell::Tanh { String::new() } else { trace };
    let cells = "all * (5u * time + 4u)";
    let states = format!("all * time * {gates}u");
    let read = match cell {
        Cell::Tanh => format!("h = {};\n", at("kept", &format!("place * {n}u + t"))),
        Cell::Gru => format!(
            "before = {};\n",
            at("kept", &format!("select(old, all * (time + 2u) + seq, step == 1u) * {n}u + t"))
        ),
        Cell::Lstm => format!(
            "h = {};\nbefore = {};\n",
            at("kept", &format!("({cells} + place) * {n}u + t")),
            at("kept", &format!("select({cells} + old, all * (time + 3u) + seq, step == 1u) * {n}u + t"))
        ),
    };
    let one = "1.0";
    let slope = |k: usize, v: &str| {
        format!("let d{k} = {v};\ns[{}u + t] = d{k};\n", k * n) + &put(&format!("(place * {gates}u + {k}u) * {n}u + t"), &format!("d{k}"))
    };
    let slopes = match cell {
        Cell::Tanh => slope(0, &format!("dh * ({one} - h * h)")),
        Cell::Gru => {
            format!("let dn = dh * ({one} - g1) * ({one} - g2 * g2);\n")
                + &slope(0, &format!("dn * g3 * (g0 * ({one} - g0))"))
                + &slope(1, &format!("dh * (before - g2) * (g1 * ({one} - g1))"))
                + &put(&format!("(place * {gates}u + 2u) * {n}u + t"), "dn")
                // What reaches the product of the states went through the reset gate.
                + &format!("s[{}u + t] = dn * g0;\n", 2 * n)
                + &if apart {
                    let to = |k: usize, v: &str| put_in("through", &format!("(place * 3u + {k}u) * {n}u + t"), v);
                    String::from("inputs += dn;\n") + &to(0, "d0") + &to(1, "d1") + &to(2, "dn * g0")
                } else {
                    put(&format!("({states} + 3u * all + place) * {n}u + t"), "dn * g0")
                }
                + "direct = dh * g1;\n"
        }
        Cell::Lstm => {
            format!("let c = th(h);\ndc += dh * g3 * ({one} - c * c);\n")
                + &slope(0, &format!("dc * g2 * (g0 * ({one} - g0))"))
                + &slope(1, &format!("dc * before * (g1 * ({one} - g1))"))
                + &slope(2, &format!("dc * g0 * ({one} - g2 * g2)"))
                + &slope(3, &format!("dh * c * (g3 * ({one} - g3))"))
                + "dc *= g1;\n"
        }
    };
    // The sums over time of `s`, four of them in each of the first items.
    let (mut add, mut last_total) = (String::new(), String::new());
    if apart {
        let (high, own) = (gates * n, if cell == Cell::Gru { 2 * n } else { gates * n });
        add = format!("if (t < {}u) {{ total += {}; }}\n", high / 4, shared_four("4u * t"));
        last_total = format!("if (t < {}u) {{ {} }}\n", high / 4, put_in("sums", &format!("seq * {}u + t", high / 2), "total"));
        last_total += &format!("if (t < {}u) {{ {} }}\n", own / 4, put_in("sums", &format!("seq * {}u + {}u + t", high / 2, high / 4), "total"));
        if cell == Cell::Gru {
            last_total += "if (unit) { s[t] = inputs; }\nworkgroupBarrier();\n";
            let at = format!("seq * {}u + {}u + t", high / 2, (high + own) / 4);
            last_total += &format!("if (t < {}u) {{ {} }}\n", n / 4, put_in("sums", &at, &shared_four("4u * t")));
        }
    }
    let more: &[(&str, &str)] = match (apart, cell) {
        (false, _) => &[],
        (true, Cell::Gru) => &[("sums", "vec4<f32>"), ("through", "f32")],
        _ => &[("sums", "vec4<f32>")],
    };
    bind(&["kept", "w", "grad"], more)
        + &functions()
        + &format!("var<workgroup> s: array<f32, {}>;\n", gates * n)
        + &start(&s, &shared)
        + &take
        + &format!(
            "var direct = 0.0; var dc = 0.0; var inputs = 0.0; var total = vec4<f32>();
if (unit) {{ {first_c}}}
for (var turn = 0u; turn <= time; turn++) {{
    let step = time - turn;
    let place = seq * time + select(step - 1u, time - step, back);
    let old = select(place - 1u, place + 1u, back);
    {sums}if (turn > 0u) {{ {product}{add}}}
    {results}var dh = 0.0; var h = dh; var before = dh; var g0 = dh; var g1 = dh; var g2 = dh; var g3 = dh;
    if (unit && step > 0u) {{
        dh = {given};
        {given_last}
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
{last_total}}}",
            first_c = match cell {
                Cell::Lstm => format!("dc = {};\n", at("grad", &format!("(all * (time + 1u) + seq) * {n}u + t"))),
                _ => String::new(),
            },
            sums = s.each(|e| format!("var a{e} = 0.0;\n")),
            product = s.product(|e| format!("{} / {n}u * {n}u", s.row(e))),
            results = s.each(|e| format!("r[{}] = a{e};\n", s.row(e))),
            given = at("grad", &format!("place * {n}u + t")),
            given_last = match apart && cell != Cell::Lstm {
                true => String::new(),
                false => format!("if (turn == 0u) {{ dh += {}; }}", at("grad", &format!("(all * time + seq) * {n}u + t"))),
            },
            first_dh = put(&format!("({states} + seq) * {n}u + t"), "dh"),
            first_dc = put(&format!("({states} + all + seq) * {n}u + t"), "dc"),
        )
}

impl Gpu {
    /// Whether a layer goes in one dispatch: on NVIDIA and AMD, whose groups have registers for the weights.
    pub(super) fn fits_whole(&self, r: Recurrence) -> bool {
        let limits = self.device.limits();
        let most = limits.max_compute_invocations_per_workgroup.min(limits.max_compute_workgroup_size_x);
        if !self.sequences || !r.hidden.is_multiple_of(4) || !(4..=UNITS).contains(&r.hidden) {
            return false;
        }
        let share = Share::new(r.cell, r.hidden);
        let sequences = match r.cell {
            _ if self.roomy => ROWS / r.cell.gates(),
            Cell::Gru if r.hidden > UNITS / 2 && !r.keep => GRU_SEQUENCES,
            _ => SEQUENCES,
        };
        (1..=STEPS).contains(&r.time)
            && (1..=sequences).contains(&r.sequences())
            && limits.max_storage_buffers_per_shader_stage >= 7
            && share.items() <= most as usize
            && share.shared() <= limits.max_compute_workgroup_storage_size as usize
    }

    /// `bufs`: what the kernel reads, and then its other results.
    fn launch_whole(&self, r: Recurrence, name: &str, source: impl FnOnce() -> String, out: &Buf, bufs: &[&Buf]) {
        let key = format!("{WHOLE}{name}_{}_{}", r.cell as usize, r.hidden);
        let p = [r.sequences(), r.time, r.reverse as usize, r.batch].map(|v| v as u32).to_vec();
        let bufs: Vec<_> = bufs.iter().map(|b| raw(b)).collect();
        self.run_into(&key, source, raw(out), &bufs, p, [r.sequences() as u32, 1, 1]);
    }

    pub(super) fn whole_layer(&self, z: &Buf, w: &Buf, bias: &Buf, state: [&Buf; 2], r: Recurrence) -> Buf {
        self.whole_and_starts(z, w, bias, state, r, None)
    }

    fn whole_and_starts(&self, z: &Buf, w: &Buf, bias: &Buf, [h, c]: [&Buf; 2], r: Recurrence, starts: Option<&Buf>) -> Buf {
        let (n, high) = (r.hidden, r.cell.gates() * r.hidden);
        let turned = View { offset: 0, sizes: vec![r.dirs, n, high], strides: vec![high * n, 1, n] };
        let w = self.gather(w, &turned);
        let out: Buf = Arc::new(self.alloc(r.words()));
        let name = match (starts, r.keep) {
            (Some(_), _) => "starts",
            (_, true) => "keep",
            _ => "run",
        };
        let bufs: Vec<&Buf> = [z, &w, bias, h, c].into_iter().chain(starts).collect();
        self.launch_whole(r, name, || there(r.cell, n, r.keep, starts.is_some()), &out, &bufs);
        out
    }

    /// [`Backend::recurrent_kept`], for layers of one dispatch.
    pub(super) fn whole_kept(&self, z: &Buf, w: &Buf, bias: &Buf, state: [&Buf; 2], r: Recurrence) -> Option<[Buf; 2]> {
        if !self.fits_whole(r) || self.device.limits().max_storage_buffers_per_shader_stage < 8 {
            return None;
        }
        let starts: Buf = Arc::new(self.alloc(r.sequences() * r.time * r.hidden));
        Some([self.whole_and_starts(z, w, bias, state, r, Some(&starts)), starts])
    }

    pub(super) fn whole_kept_slopes(&self, kept: &Buf, w: &Buf, grad: &Buf, r: Recurrence) -> [Buf; 3] {
        let (steps, wide) = (r.sequences() * r.time, r.cell.gates() * r.hidden);
        let out: Buf = Arc::new(self.alloc(r.grad_words()));
        let sums: Buf = Arc::new(self.alloc(r.sequences() * 2 * wide));
        let through = if r.cell == Cell::Gru { Arc::new(self.alloc(steps * wide)) } else { out.clone() };
        let all = [kept, w, grad, &sums, &through];
        let bufs = if r.cell == Cell::Gru { &all[..] } else { &all[..4] };
        self.launch_whole(r, "back_apart", || back(r.cell, r.hidden, true), &out, bufs);
        [out, through, sums]
    }

    pub(super) fn whole_slopes(&self, kept: &Buf, w: &Buf, grad: &Buf, r: Recurrence) -> Buf {
        let out: Buf = Arc::new(self.alloc(r.grad_words()));
        self.launch_whole(r, "back", || back(r.cell, r.hidden, false), &out, &[kept, w, grad]);
        out
    }
}
