//! A chain of operations as the source of one kernel, in C or WGSL.

use super::*;
use std::fmt::Write;

/// What the generated kernels of a backend can take.
#[derive(Clone, Copy, Debug)]
pub struct Limits {
    /// Input and output buffers together.
    pub buffers: usize,
    /// Words of [`Program::params`].
    pub params: usize,
    /// Operations that go alone, because a generated kernel would give other bits.
    pub alone: &'static [Binary],
    pub curves_alone: &'static [Curve],
    pub pairs_alone: &'static [Pair],
}

/// One value of a kernel, for the element at hand. Operands are positions of earlier steps.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Step {
    /// The element of an input at the same position, or through one of [`Program::grids`].
    Read {
        input: usize,
        grid: Option<usize>,
    },
    Unary(Unary, usize),
    Binary(DType, Binary, usize, usize),
    /// A slope is not yet multiplied by its gradient.
    Curve(Bent, usize),
    Pair(Pair, usize, usize),
    /// To `F32` from `I32`, or the other way round.
    Cast(DType, usize),
}

/// The first pass of a reduction of the middle axis of `[_, n, inner]`, in parts of
/// [`REDUCE_FAN`] elements.
#[derive(Clone, Copy, Debug)]
pub struct FirstPass {
    pub ty: DType,
    pub op: Reduce,
    pub n: usize,
    pub inner: usize,
}

/// A chain of operations as a kernel.
#[derive(Clone, Debug, Default)]
pub struct Program {
    pub steps: Vec<Step>,
    /// Views without unit axes, all of as many elements.
    pub grids: Vec<View>,
    /// The steps to store, each in a buffer of its own.
    pub outputs: Vec<usize>,
    /// Reduces the only output.
    pub fold: Option<FirstPass>,
    /// Elements of every output.
    pub len: usize,
}

/// What the keys of generated kernels start with, and those of no other kernel.
const PREFIX: &str = "chain:";

/// The name of a kernel for people: its key, but for a generated one what tells it from others.
#[cfg_attr(not(any(feature = "gpu", feature = "native")), allow(dead_code))]
pub(crate) fn label(key: &str) -> String {
    match key.strip_prefix(PREFIX) {
        None => key.into(),
        Some(steps) => {
            // A step is a letter with its number. After them come the views and the outputs.
            let operation = |s: &&str| s.starts_with(['u', 'b', 'c', 'v', 'w']);
            let fold = steps.rsplit('o').next().is_some_and(|last| last.contains('f'));
            let count = steps.split('_').filter(operation).count() + fold as usize;
            format!("chain of {count} ({:04x})", hash(key) & 0xffff)
        }
    }
}

/// What differs between C and WGSL.
pub(crate) trait Language {
    /// Declares an unsigned integer that never changes.
    fn index(&self, name: &str, value: &str) -> String;
    /// The same for a value of type `ty`, `F32` or `I32`.
    fn value(&self, name: &str, ty: DType, value: &str) -> String;
    /// Declares `acc`, which changes.
    fn accumulator(&self, ty: DType, start: &str) -> String;
    /// The float `x` with its bits combined with `zero`, which is 0 but only at run time. Compilers
    /// then treat it as they treat a value read from memory. Without it they may join operations
    /// (a product and a sum with a single rounding, for one), and the result would differ from
    /// that of running them one by one.
    fn masked(&self, x: &str, zero: &str) -> String;
    /// What a reduction starts from, if that is not its first element.
    fn seed(&self, op: Reduce) -> Option<&'static str>;
    /// The start of a loop over the unsigned `j`.
    fn each(&self, from: &str, condition: &str) -> String;
    /// The word at `k` of [`Program::params`].
    fn param(&self, k: usize) -> String;
    /// A number of type `F32`.
    fn number(&self, v: f32) -> String;
    fn read(&self, input: usize, at: &str, ty: DType) -> String;
    fn store(&self, output: usize, ty: DType, value: &str) -> String;
    fn unary(&self, op: Unary, x: &str, c: &str) -> String;
    fn binary(&self, ty: DType, op: Binary, x: &str, y: &str) -> String;
    /// A call of [`Curve::function`] or [`Pair::function`], which take the same in both languages.
    fn call(&self, function: &str, args: &[String]) -> String {
        format!("{function}({})", args.join(", "))
    }
    fn cast(&self, to: DType, x: &str) -> String;
    /// The same bits as the other type of 32.
    fn bits(&self, to: DType, x: &str) -> String;
    /// Two values of a reduction joined.
    fn join(&self, ty: DType, op: Reduce, acc: &str, v: &str) -> String;
}

/// The type a conversion to `to` starts from.
fn other(to: DType) -> DType {
    if to == DType::I32 { DType::F32 } else { DType::I32 }
}

impl Program {
    /// Two programs with the same key are the same kernel with other parameters.
    pub fn key(&self) -> String {
        let int = |ty: DType| (ty == DType::I32) as u8;
        let mut k = String::from(PREFIX);
        for s in &self.steps {
            let _ = match *s {
                Step::Read { input, grid: None } => write!(k, "r{input}_"),
                Step::Read { input, grid: Some(g) } => write!(k, "r{input}g{g}_"),
                Step::Unary(op, x) => write!(k, "u{}_{x}_", op.code().0),
                Step::Binary(ty, op, x, y) => write!(k, "b{}{}_{x}_{y}_", int(ty), op as u8),
                Step::Curve(c, x) => write!(k, "v{}_{x}_", c.curve as u8),
                Step::Pair(f, x, y) => write!(k, "w{}_{x}_{y}_", f as u8),
                Step::Cast(to, x) => write!(k, "c{}_{x}_", int(to)),
            };
        }
        for (g, view) in self.grids.iter().enumerate() {
            let _ = write!(k, "g{}{}", self.coordinates(g), if view.offset > 0 { "a" } else { "z" });
            view.strides.iter().for_each(|&s| k.push(['0', '1', 'n'][s.min(2)]));
            k.push('_');
        }
        for o in &self.outputs {
            let _ = write!(k, "o{o}");
        }
        if let Some(f) = self.fold {
            let _ = write!(k, "f{}{}", int(f.ty), f.op as u8);
        }
        k
    }

    /// The first grid with the sizes of grid `g`, whose coordinates it shares.
    fn coordinates(&self, g: usize) -> usize {
        (0..g).find(|&h| self.grids[h].sizes == self.grids[g].sizes).unwrap_or(g)
    }

    /// How many buffers it reads.
    pub fn inputs(&self) -> usize {
        let input = |s: &Step| match *s {
            Step::Read { input, .. } => input + 1,
            _ => 0,
        };
        self.steps.iter().map(input).max().unwrap_or(0)
    }

    /// The numbers that [`Program::body`] reads, in the order it asks for them: first a 0, for
    /// [`Language::masked`].
    pub fn params(&self) -> Vec<u32> {
        let mut out: Vec<usize> = vec![0];
        if let Some(f) = self.fold {
            out.extend([f.n, f.inner, f.n.div_ceil(REDUCE_FAN)]);
        }
        for (g, view) in self.grids.iter().enumerate() {
            if self.coordinates(g) == g {
                out.extend(&view.sizes[1..]);
            }
            if view.offset > 0 {
                out.push(view.offset);
            }
            out.extend(view.strides.iter().filter(|&&s| s > 1));
        }
        let mut out: Vec<u32> = out
            .into_iter()
            .map(|v| u32::try_from(v).expect("tensor too large for 32-bit indices"))
            .collect();
        for s in &self.steps {
            match s {
                Step::Unary(op, _) => out.extend(op.code().1.map(f32::to_bits)),
                Step::Curve(c, _) => out.extend(c.k[..c.curve.constants()].iter().map(|k| k.to_bits())),
                _ => {}
            }
        }
        out
    }

    /// The statements that compute and store the element `i` of every output.
    pub(crate) fn body(&self, l: &dyn Language) -> String {
        let mut next = 0;
        let mut param = || {
            next += 1;
            l.param(next - 1)
        };
        let mut s = l.index("zero", &param());
        if let Some(f) = &self.fold {
            let [n, inner, parts] = [param(), param(), param()];
            s += &l.index("n", &n);
            s += &l.index("inner", &inner);
            s += &l.index("parts", &parts);
            s += &l.index("row", "i / inner / parts");
            s += &l.index("first", &format!("i / inner % parts * {REDUCE_FAN}u"));
            s += &l.accumulator(f.ty, l.seed(f.op).unwrap_or("0"));
            s += &l.each("first", &format!("j < n && j < first + {REDUCE_FAN}u"));
            s += &l.index("e", "(row * n + j) * inner + i % inner");
        } else {
            s += &l.index("e", "i");
        }
        for (g, view) in self.grids.iter().enumerate() {
            let shared = self.coordinates(g);
            if shared == g {
                let rank = view.sizes.len();
                for d in 1..rank {
                    s += &l.index(&format!("s{g}_{d}"), &param());
                }
                let mut rest = "e".to_string();
                for d in (1..rank).rev() {
                    s += &l.index(&format!("c{g}_{d}"), &format!("{rest} % s{g}_{d}"));
                    s += &l.index(&format!("q{g}_{d}"), &format!("{rest} / s{g}_{d}"));
                    rest = format!("q{g}_{d}");
                }
                s += &l.index(&format!("c{g}_0"), &rest);
            }
            let mut at = if view.offset > 0 { param() } else { "0u".into() };
            for (d, &stride) in view.strides.iter().enumerate() {
                match stride {
                    0 => {}
                    1 => at += &format!(" + c{shared}_{d}"),
                    _ => at += &format!(" + c{shared}_{d} * {}", param()),
                }
            }
            s += &l.index(&format!("at{g}"), &at);
        }
        for (k, step) in self.steps.iter().enumerate() {
            let ty = self.ty(k);
            let value = match *step {
                Step::Read { input, grid } => {
                    let at = grid.map_or("e".into(), |g| format!("at{g}"));
                    l.read(input, &at, ty)
                }
                Step::Unary(op, x) => {
                    let c = op.code().1.map(|_| l.bits(DType::F32, &param()));
                    l.unary(op, &self.operand(l, x, ty), &c.unwrap_or_default())
                }
                Step::Binary(_, op, x, y) => {
                    l.binary(ty, op, &self.operand(l, x, ty), &self.operand(l, y, ty))
                }
                Step::Curve(c, x) => {
                    let mut args = vec![self.operand(l, x, ty)];
                    args.extend((0..3).map(|k| {
                        if k < c.curve.constants() { l.bits(DType::F32, &param()) } else { l.number(0.0) }
                    }));
                    l.call(&c.curve.function(), &args)
                }
                Step::Pair(f, x, y) => l.call(&f.function(), &[self.operand(l, x, ty), self.operand(l, y, ty)]),
                Step::Cast(to, x) => l.cast(to, &self.operand(l, x, other(to))),
            };
            s += &l.value(&format!("v{k}"), ty, &value);
            if self.rounds(k) {
                s += &l.value(&format!("m{k}"), ty, &l.masked(&format!("v{k}"), "zero"));
            }
        }
        if let Some(f) = &self.fold {
            let v = self.operand(l, self.outputs[0], f.ty);
            let first = l.seed(f.op).map(|_| l.join(f.ty, f.op, "acc", &v)).unwrap_or(v.clone());
            s += &format!("if (j == first) {{ acc = {first}; }} else {{ acc = {}; }}\n}}\n", l.join(f.ty, f.op, "acc", &v));
            s += &l.store(0, f.ty, "acc");
        } else {
            for (o, &k) in self.outputs.iter().enumerate() {
                s += &l.store(o, self.ty(k), &format!("v{k}"));
            }
        }
        s
    }

    /// The type step `k` is declared with. Reads take the one that their first user wants.
    fn ty(&self, k: usize) -> DType {
        match self.steps[k] {
            Step::Read { .. } => self
                .steps
                .iter()
                .find_map(|s| match *s {
                    Step::Unary(_, x) | Step::Curve(_, x) if x == k => Some(DType::F32),
                    Step::Pair(_, x, y) if x == k || y == k => Some(DType::F32),
                    Step::Binary(ty, _, x, y) if x == k || y == k => Some(ty),
                    Step::Cast(to, x) if x == k => Some(other(to)),
                    _ => None,
                })
                .unwrap_or(DType::I32),
            Step::Unary(..) | Step::Curve(..) | Step::Pair(..) => DType::F32,
            Step::Binary(ty, ..) | Step::Cast(ty, _) => ty,
        }
    }

    /// Whether a compiler could join step `k` with its users: it is arithmetic on floats.
    fn rounds(&self, k: usize) -> bool {
        matches!(self.steps[k], Step::Unary(..) | Step::Binary(DType::F32, ..) | Step::Curve(..) | Step::Pair(..))
    }

    /// Step `k` as an operand of type `ty`.
    fn operand(&self, l: &dyn Language, k: usize, ty: DType) -> String {
        let name = format!("{}{k}", if self.rounds(k) { "m" } else { "v" });
        if self.ty(k) == ty { name } else { l.bits(ty, &name) }
    }
}
