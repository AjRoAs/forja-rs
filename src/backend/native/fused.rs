//! Generated kernels in the C dialect of `kernels.c`.

use super::*;
use crate::backend::aggregate::PARAMS;
use crate::backend::fusion::{Language, Program, Step};

/// Inputs are called `a0`, `a1`... and outputs `o0`, `o1`..., all of 32-bit words.
/// Holds where the parameters of the program start.
struct C(usize);

fn c(ty: DType) -> &'static str {
    if ty == DType::I32 { "int" } else { "float" }
}

impl Language for C {
    fn index(&self, name: &str, value: &str) -> String {
        format!("const idx {name} = {value};\n")
    }
    fn value(&self, name: &str, ty: DType, value: &str) -> String {
        format!("const {} {name} = {value};\n", c(ty))
    }
    fn masked(&self, x: &str, zero: &str) -> String {
        format!("AS_FLOAT(AS_BITS({x}) ^ {zero})")
    }
    fn param(&self, k: usize) -> String {
        format!("p.v[{}]", self.0 + k)
    }
    fn number(&self, v: f32) -> String {
        format!("{v:?}f")
    }
    fn read(&self, input: usize, at: &str, ty: DType) -> String {
        if ty == DType::I32 { format!("(int)a{input}[{at}]") } else { format!("AS_FLOAT(a{input}[{at}])") }
    }
    fn store(&self, output: usize, ty: DType, value: &str) -> String {
        let bits = if ty == DType::I32 { format!("(idx){value}") } else { format!("AS_BITS({value})") };
        format!("o{output}[i] = {bits};\n")
    }
    /// The formulas of `unary` in `kernels.c`.
    fn unary(&self, op: Unary, x: &str, c: &str) -> String {
        match op {
            Unary::Neg => format!("-{x}"),
            Unary::Exp => format!("F(exp)({x})"),
            Unary::Ln => format!("F(log)({x})"),
            Unary::Sqrt => format!("F(sqrt)({x})"),
            Unary::Abs => format!("F(fabs)({x})"),
            Unary::Tanh => format!("F(tanh)({x})"),
            Unary::Sigmoid => format!("1.0f / (1.0f + F(exp)(-{x}))"),
            Unary::Relu => format!("{x} <= 0.0f ? 0.0f : {x}"),
            Unary::Step => format!("{x} > 0.0f ? 1.0f : 0.0f"),
            Unary::Gelu => format!("0.5f * {x} * (1.0f + gelu_tanh({x}))"),
            Unary::GeluGrad => format!(
                "0.5f * (1.0f + gelu_tanh({x})) + 0.5f * {x} * (1.0f - gelu_tanh({x}) * gelu_tanh({x})) \
                 * A * (1.0f + 3.0f * B * {x} * {x})"
            ),
            Unary::AddScalar(_) => format!("{x} + {c}"),
            Unary::MulScalar(_) => format!("{x} * {c}"),
            Unary::PowScalar(_) => format!("F(pow)({x}, {c})"),
            Unary::Sin => format!("F(sin)({x})"),
            Unary::Cos => format!("F(cos)({x})"),
            Unary::Erf => format!("F(erf)({x})"),
            Unary::Erfc => format!("F(erfc)({x})"),
            Unary::Floor => format!("F(floor)({x})"),
        }
    }
    /// Those of `binary` and `binary_int`. Unsigned arithmetic wraps around.
    fn binary(&self, ty: DType, op: Binary, x: &str, y: &str) -> String {
        if ty != DType::I32 {
            return match op {
                Binary::Add => format!("{x} + {y}"),
                Binary::Sub => format!("{x} - {y}"),
                Binary::Mul => format!("{x} * {y}"),
                Binary::Div => format!("{x} / {y}"),
                Binary::Eq => format!("{x} == {y} ? 1.0f : 0.0f"),
                Binary::Lt => format!("{x} < {y} ? 1.0f : 0.0f"),
                Binary::Le => format!("{x} <= {y} ? 1.0f : 0.0f"),
                Binary::Max => format!("{x} > {y} || {x} != {x} ? {x} : {y}"),
                Binary::Min => format!("{x} < {y} || {x} != {x} ? {x} : {y}"),
                Binary::Pow => format!("F(pow)({x}, {y})"),
                Binary::Keep => format!("{y} != 0.0f ? {x} : 0.0f"),
                Binary::Atan2 => format!("F(atan2)({x}, {y})"),
                Binary::Rem => format!("F(fmod)({x}, {y})"),
                _ => unreachable!("{op:?} on floats"),
            };
        }
        match op {
            Binary::Add => format!("(int)((idx){x} + (idx){y})"),
            Binary::Sub => format!("(int)((idx){x} - (idx){y})"),
            Binary::Mul => format!("(int)((idx){x} * (idx){y})"),
            Binary::Eq => format!("{x} == {y}"),
            Binary::Lt => format!("{x} < {y}"),
            Binary::Le => format!("{x} <= {y}"),
            Binary::Max => format!("{x} > {y} ? {x} : {y}"),
            Binary::Min => format!("{x} < {y} ? {x} : {y}"),
            Binary::Pow => format!("pow_int({x}, {y})"),
            Binary::Keep => format!("{y} ? {x} : 0"),
            Binary::Rem => format!("{y} == 0 || {y} == -1 ? 0 : {x} % {y}"),
            Binary::And => format!("{x} & {y}"),
            Binary::Or => format!("{x} | {y}"),
            Binary::Xor => format!("{x} ^ {y}"),
            Binary::Shl => format!("(idx){y} < 32u ? (int)((idx){x} << {y}) : 0"),
            Binary::Shr => format!("{x} >> ((idx){y} < 32u ? {y} : 31)"),
            Binary::Quotient => format!("{y} == 0 ? 0 : {y} == -1 ? (int)(0u - (idx){x}) : {x} / {y}"),
            Binary::Modulo => {
                let r = format!("({y} == 0 || {y} == -1 ? 0 : {x} % {y})");
                format!("{r} != 0 && ({r} < 0) != ({y} < 0) ? {r} + {y} : {r}")
            }
            Binary::Div | Binary::Atan2 => unreachable!("{op:?} on integers"),
        }
    }
    fn cast(&self, to: DType, x: &str) -> String {
        if to == DType::I32 { format!("TO_INT({x})") } else { format!("(float){x}") }
    }
    fn bits(&self, to: DType, x: &str) -> String {
        if to == DType::I32 { format!("(int)AS_BITS({x})") } else { format!("AS_FLOAT((idx){x})") }
    }
}

/// The formula of an operation on `x` with the constant `k0`.
pub(in crate::backend) fn unary_text(op: Unary) -> String {
    C(0).unary(op, "x", "k0")
}
/// That of an operation on the integers `x` and `y`.
pub(in crate::backend) fn whole_text(op: Binary) -> String {
    C(0).binary(DType::I32, op, "x", "y")
}
/// That of an operation on the floats `x` and `w`.
pub(in crate::backend) fn binary_text(op: Binary) -> String {
    C(0).binary(DType::F32, op, "x", "w")
}

/// The function of that name in `kernels.c`, which is not in its prelude.
fn pow_int() -> &'static str {
    let source = include_str!("kernels.c");
    let start = source.find("FN int pow_int").expect("kernels.c has pow_int");
    let len = source[start..].find("\n}\n").expect("a whole function") + 3;
    &source[start..start + len]
}

impl Native {
    /// Elements per item of the kernel for `p`. Those with an operand that repeats, as the mean of each channel, take a
    /// tenth less of a Radeon 880M with four. The others take the same, and small tensors longer.
    pub(super) fn each(&self, p: &Program) -> usize {
        if self.0.driver.slow_memory() && !p.grids.is_empty() { 4 } else { 1 }
    }
}

/// The functions that the statements of a program call.
fn helpers(p: &Program, body: &str) -> String {
    let mut helpers = if body.contains("pow_int") { pow_int().to_string() } else { String::new() };
    let mut functions: Vec<String> = Vec::new();
    for step in &p.steps {
        let f = match *step {
            Step::Curve(c, _) => c.curve.c(),
            Step::Pair(f, ..) => f.c(),
            _ => continue,
        };
        if !functions.contains(&f) {
            functions.push(f);
        }
    }
    if !functions.is_empty() {
        helpers = helpers + curve::C_FN + &functions.concat();
    }
    helpers
}

/// The kernel `name` for `p`, whose buffers are the outputs and then the inputs.
/// An item does `each` elements.
pub(super) fn source(p: &Program, name: &str, each: usize) -> String {
    if let Some(f) = &p.fold {
        // `aggregate.c` with a function for its elements.
        let names: Vec<String> = (0..p.inputs()).map(|a| format!("a{a}")).collect();
        let reads: String = names.iter().map(|a| format!("GLOBAL const idx* {a}, ")).collect();
        let body = p.element(&C(PARAMS));
        let helpers = helpers(p, &body);
        let given = format!("#define SOURCES {reads}\n#define AT(i) element(i, {}, p)\n", names.join(", "));
        let element = format!("{helpers}FN {} element(idx i, {reads}Params p) {{\n{body}}}\n", c(f.from));
        return given + &element + &super::aggregate::text(name, f);
    }
    let outputs = (0..p.outputs.len()).map(|o| format!("GLOBAL idx* o{o}, "));
    let reads = (0..p.inputs()).map(|a| format!("GLOBAL const idx* a{a}, "));
    let buffers: String = outputs.chain(reads).collect();
    let body = p.body(&C(1));
    let helpers = helpers(p, &body);
    if each == 1 {
        return format!("{helpers}KERNEL {name}({buffers}Params p) {{\nITEM;\n{body}}}\n");
    }
    format!(
        "{helpers}KERNEL {name}({buffers}Params p) {{
    _Pragma(\"unroll\") for (idx turn = 0; turn < {each}; turn++) {{
        idx i = (GROUP_ID * GROUP + LOCAL_ID) * {each} + turn;
        if (i >= p.v[0]) return;
{body}}}
}}
"
    )
}
