//! Generated kernels in WGSL. Every operation is a function with the formula of the kernel that
//! runs it alone.

use super::*;
use crate::backend::fusion::{Language, Program};

/// Inputs are called `a0`, `a1`... and outputs `o`, `o1`, `o2`..., all of 32-bit words.
struct Wgsl;

impl Language for Wgsl {
    fn index(&self, name: &str, value: &str) -> String {
        format!("let {name} = {value};\n")
    }
    fn value(&self, name: &str, ty: DType, value: &str) -> String {
        format!("let {name}: {} = {value};\n", wgsl(ty))
    }
    fn accumulator(&self, ty: DType, start: &str) -> String {
        format!("var acc = {}({start});\n", wgsl(ty))
    }
    fn masked(&self, x: &str, zero: &str) -> String {
        format!("bitcast<f32>(bitcast<u32>({x}) ^ {zero})")
    }
    fn seed(&self, op: Reduce) -> Option<&'static str> {
        match op {
            Reduce::Sum => Some("0"),
            Reduce::Prod => Some("1"),
            Reduce::Max | Reduce::Min => None,
        }
    }
    fn each(&self, from: &str, condition: &str) -> String {
        format!("for (var j = {from}; {condition}; j++) {{\n")
    }
    fn param(&self, k: usize) -> String {
        format!("p[{}]", k + 2)
    }
    fn number(&self, v: f32) -> String {
        format!("{v:?}")
    }
    fn read(&self, input: usize, at: &str, ty: DType) -> String {
        self.bits(ty, &format!("a{input}[{at}]"))
    }
    fn store(&self, output: usize, _ty: DType, value: &str) -> String {
        let name = if output == 0 { String::new() } else { output.to_string() };
        format!("o{name}[i] = bitcast<u32>({value});\n")
    }
    fn unary(&self, op: Unary, x: &str, c: &str) -> String {
        let c = if c.is_empty() { "0.0" } else { c };
        format!("u_{}({x}, {c})", unary_formula(op).0)
    }
    fn binary(&self, ty: DType, op: Binary, x: &str, y: &str) -> String {
        format!("b_{}({x}, {y})", binary_formula(ty, op).0)
    }
    fn cast(&self, to: DType, x: &str) -> String {
        if to == DType::I32 { TO_INT.replace("w[i]", x) } else { format!("f32({x})") }
    }
    fn bits(&self, to: DType, x: &str) -> String {
        format!("bitcast<{}>({x})", wgsl(to))
    }
    fn join(&self, ty: DType, op: Reduce, acc: &str, v: &str) -> String {
        match (op, ty) {
            (Reduce::Sum, _) => format!("{acc} + {v}"),
            (Reduce::Prod, _) => format!("{acc} * {v}"),
            (Reduce::Max, DType::I32) => format!("max({acc}, {v})"),
            (Reduce::Min, DType::I32) => format!("min({acc}, {v})"),
            (Reduce::Max, _) => format!("mx({acc}, {v})"),
            (Reduce::Min, _) => format!("mn({acc}, {v})"),
        }
    }
}

/// The shader for `p`, bound to the first output, the parameters, the inputs and the other outputs.
pub(super) fn source(p: &Program) -> String {
    let inputs = p.inputs();
    let names: Vec<String> = (0..inputs).map(|a| format!("a{a}")).collect();
    let reads: Vec<(&str, &str)> = names.iter().map(|n| (n.as_str(), "u32")).collect();
    let mut s = String::new();
    for o in 1..p.outputs.len() {
        let binding = 1 + inputs + o;
        s += &format!("@group(0) @binding({binding}) var<storage, read_write> o{o}: array<u32>;\n");
    }
    // One function per operation, and the helpers they call.
    let (mut functions, mut helpers) = (Vec::new(), Vec::new());
    for step in &p.steps {
        let curve = match *step {
            crate::backend::fusion::Step::Curve(c, _) => Some(c.curve.wgsl()),
            crate::backend::fusion::Step::Pair(f, ..) => Some(f.wgsl()),
            _ => None,
        };
        if let Some(f) = curve {
            if !functions.contains(&f) {
                functions.push(f);
            }
            for h in curve_helpers() {
                if !helpers.contains(&h) {
                    helpers.push(h);
                }
            }
            continue;
        }
        let (function, helper) = match *step {
            crate::backend::fusion::Step::Unary(op, _) => {
                let (name, formula) = unary_formula(op);
                (format!("fn u_{name}(x: f32, c: f32) -> f32 {{ return {formula}; }}\n"), unary_helpers())
            }
            crate::backend::fusion::Step::Binary(ty, op, ..) => {
                let (name, formula, helper) = binary_formula(ty, op);
                let t = wgsl(ty);
                (format!("fn b_{name}(x: {t}, y: {t}) -> {t} {{ return {formula}; }}\n"), helper.to_string())
            }
            _ => continue,
        };
        if !functions.contains(&function) {
            functions.push(function);
        }
        // `pw` is also among the helpers of the unary operations.
        let helper = if helper == POW_FN { unary_helpers() } else { helper };
        if !helpers.contains(&helper) {
            helpers.push(helper);
        }
    }
    if let Some(f) = p.fold
        && f.ty == DType::F32
        && matches!(f.op, Reduce::Max | Reduce::Min)
        && !helpers.iter().any(|h| h == NAN_FN)
    {
        helpers.push(NAN_FN.to_string());
    }
    s + &helpers.concat() + &functions.concat() + &elementwise("u32", &reads, &p.body(&Wgsl))
}
