//! Subgraphs (`If`, `Loop`, `Scan`, `SequenceMap`), sequences and optional values.

use super::ops::{Call, Val};
use super::run::eval;
use super::*;

/// What a value of a graph is while running.
#[derive(Clone)]
pub(crate) enum Slot {
    Tensor(Val),
    Sequence(Vec<Slot>),
    /// An optional value that is not there.
    Empty,
}

impl Slot {
    pub fn val(&self) -> Option<&Val> {
        match self {
            Slot::Tensor(v) => Some(v),
            _ => None,
        }
    }
    pub fn to_device(&self, device: &Device) -> Slot {
        match self {
            Slot::Empty => Slot::Empty,
            Slot::Sequence(v) => Slot::Sequence(v.iter().map(|s| s.to_device(device)).collect()),
            Slot::Tensor(v) => Slot::Tensor(Val {
                t: v.t.detach().to_device(device),
                ints: v.ints.clone(),
            }),
        }
    }
}

pub(crate) type Slots = [Option<Slot>];

fn fail(what: impl std::fmt::Display) -> Error {
    Error::Format(what.to_string())
}

fn slot(ins: &Slots, i: usize) -> Result<&Slot> {
    ins.get(i)
        .and_then(Option::as_ref)
        .ok_or_else(|| fail(format!("missing input {i}")))
}

fn val(ins: &Slots, i: usize) -> Result<&Val> {
    slot(ins, i)?
        .val()
        .ok_or_else(|| fail(format!("input {i} is not a tensor")))
}

fn sequence(ins: &Slots, i: usize) -> Result<&[Slot]> {
    match slot(ins, i)? {
        Slot::Sequence(v) => Ok(v),
        _ => Err(fail(format!("input {i} is not a sequence"))),
    }
}

/// The only element of input `i`.
fn number(ins: &Slots, i: usize) -> Result<i64> {
    let v = val(ins, i)?.ints();
    match v[..] {
        [x] => Ok(x),
        _ => Err(fail(format!("input {i} has {} values, not one", v.len()))),
    }
}

/// Operators on more than tensors, by name.
pub(crate) const OPS: &[&str] = &[
    "ConcatFromSequence",
    "Identity",
    "If",
    "Loop",
    "Optional",
    "OptionalGetElement",
    "OptionalHasElement",
    "Scan",
    "SequenceAt",
    "SequenceConstruct",
    "SequenceEmpty",
    "SequenceErase",
    "SequenceInsert",
    "SequenceLength",
    "SequenceMap",
    "SplitToSequence",
];

/// Runs a node of [`OPS`]. `ins` ends with what its subgraphs capture.
pub(crate) fn run(n: &Node, ins: &Slots, opset: i64, dev: &Device) -> Result<Vec<Slot>> {
    let body = |name: &str| {
        n.body(name)
            .ok_or_else(|| fail(format!("missing the subgraph {name}")))
    };
    let truth = |b: bool| Slot::Tensor(Val::from_ints(vec![b as i64], &[], DType::Bool, dev));
    Ok(match n.op.as_str() {
        "Identity" | "OptionalGetElement" => vec![match slot(ins, 0)? {
            Slot::Empty if n.op != "Identity" => return Err(fail("the value is not there")),
            s => s.clone(),
        }],
        "Optional" => vec![ins.first().cloned().flatten().unwrap_or(Slot::Empty)],
        "OptionalHasElement" => {
            let there = !matches!(ins.first(), None | Some(None | Some(Slot::Empty)));
            vec![truth(there)]
        }
        "If" => {
            let yes = number(ins, 0)? != 0;
            let branch = body(if yes { "then_branch" } else { "else_branch" })?;
            call(branch, ins, Vec::new(), dev)?
        }
        "Loop" => {
            let body = body("body")?;
            let optional = |i: usize| match ins.get(i) {
                Some(Some(_)) => number(ins, i).map(Some),
                _ => Ok(None),
            };
            let trips = optional(0)?.unwrap_or(i64::MAX);
            let mut go = optional(1)?.is_none_or(|c| c != 0);
            let carried = body.graph.inputs.len().saturating_sub(2);
            let mut state = (0..carried)
                .map(|i| slot(ins, 2 + i).cloned())
                .collect::<Result<Vec<_>>>()?;
            let mut stacks = vec![Vec::new(); body.graph.outputs.len() - 1 - carried];
            let mut i = 0;
            while go && i < trips {
                let at = Slot::Tensor(Val::from_ints(vec![i], &[], DType::I64, dev));
                let args = [at, truth(true)].into_iter().chain(state).collect();
                let mut out = call(body, ins, args, dev)?.into_iter();
                go = number(&[out.next()], 0)? != 0;
                state = out.by_ref().take(carried).collect();
                push_all(&mut stacks, out)?;
                i += 1;
            }
            let shapes = &body.graph.declared[1 + carried..];
            let stacks = stacks.iter().zip(shapes).map(|(s, d)| stack(s, 0, d, dev));
            state.into_iter().chain(stacks).collect()
        }
        "Scan" if opset < 9 => batched_scan(n, body("body")?, ins, dev)?,
        "Scan" => scan(n, body("body")?, ins, dev)?,
        "SequenceMap" => {
            let body = body("body")?;
            let count = sequence(ins, 0)?.len();
            let mut outs = vec![Vec::new(); body.graph.outputs.len()];
            for i in 0..count {
                let element = |k: usize| match slot(ins, k)? {
                    Slot::Sequence(v) => {
                        let v = v.get(i).cloned();
                        v.ok_or_else(|| fail(format!("sequence {k} is shorter than the first")))
                    }
                    s => Ok(s.clone()),
                };
                let args = (0..body.graph.inputs.len()).map(element);
                let out = call(body, ins, args.collect::<Result<_>>()?, dev)?;
                outs.iter_mut().zip(out).for_each(|(o, s)| o.push(s));
            }
            outs.into_iter().map(Slot::Sequence).collect()
        }

        "SequenceEmpty" => vec![Slot::Sequence(Vec::new())],
        "SequenceConstruct" => vec![Slot::Sequence(ins.iter().flatten().cloned().collect())],
        "SequenceLength" => {
            let len = sequence(ins, 0)?.len() as i64;
            vec![Slot::Tensor(Val::from_ints(
                vec![len],
                &[],
                DType::I64,
                dev,
            ))]
        }
        "SequenceAt" => {
            let v = sequence(ins, 0)?;
            vec![v[place(number(ins, 1)?, v.len(), false)?].clone()]
        }
        "SequenceErase" => {
            let mut v = sequence(ins, 0)?.to_vec();
            let i = match ins.get(1) {
                Some(Some(_)) => number(ins, 1)?,
                _ => -1,
            };
            v.remove(place(i, v.len(), false)?);
            vec![Slot::Sequence(v)]
        }
        "SequenceInsert" => {
            let mut v = sequence(ins, 0)?.to_vec();
            let i = match ins.get(2) {
                Some(Some(_)) => place(number(ins, 2)?, v.len(), true)?,
                _ => v.len(),
            };
            v.insert(i, slot(ins, 1)?.clone());
            vec![Slot::Sequence(v)]
        }
        "SplitToSequence" => {
            let x = &val(ins, 0)?.t;
            let a = axis(n.int("axis", 0), x.rank());
            let len = x.shape()[a];
            let given = ins.get(1).and_then(Option::as_ref).and_then(Slot::val);
            let sizes: Vec<usize> = match given {
                None => vec![1; len],
                Some(s) if s.t.rank() == 0 => {
                    let each = number(ins, 1)?.max(1) as usize;
                    let start = (0..len).step_by(each);
                    start.map(|s| each.min(len - s)).collect()
                }
                Some(s) => s.ints().iter().map(|&s| s as usize).collect(),
            };
            let mut parts = ops::cut(x, a, &sizes);
            if given.is_none() && n.int("keepdims", 1) == 0 {
                let mut shape = x.shape().to_vec();
                shape.remove(a);
                parts.iter_mut().for_each(|t| *t = t.reshape(&shape));
            }
            let parts = parts.into_iter().map(|t| Slot::Tensor(Val::new(t)));
            vec![Slot::Sequence(parts.collect())]
        }
        "ConcatFromSequence" => {
            let parts = tensors(sequence(ins, 0)?)?;
            let first = parts.first().ok_or_else(|| fail("an empty sequence"))?;
            let new = n.int("new_axis", 0) == 1;
            let a = axis(n.int("axis", 0), first.rank() + new as usize);
            let y = if new {
                stacked(&parts, a)
            } else {
                Tensor::cat(&parts, a as isize)
            };
            vec![Slot::Tensor(Val::new(y))]
        }
        op => return Err(fail(format!("operator {op} is not supported"))),
    })
}

/// Position `i` of a sequence of `len`, negative from the end.
fn place(i: i64, len: usize, end: bool) -> Result<usize> {
    let k = if i < 0 { i + len as i64 } else { i };
    if k < 0 || k >= len as i64 + end as i64 {
        return Err(fail(format!("position {i} of a sequence of {len}")));
    }
    Ok(k as usize)
}

fn tensors(v: &[Slot]) -> Result<Vec<&Tensor>> {
    v.iter()
        .map(|s| {
            let t = s.val().map(|v| &v.t);
            t.ok_or_else(|| fail("a sequence of tensors is expected"))
        })
        .collect()
}

/// `parts` along a new axis `a`.
fn stacked(parts: &[&Tensor], a: usize) -> Tensor {
    let grown: Vec<Tensor> = parts
        .iter()
        .map(|t| {
            let mut shape = t.shape().to_vec();
            shape.insert(a, 1);
            t.reshape(&shape)
        })
        .collect();
    Tensor::cat(&grown.iter().collect::<Vec<_>>(), a as isize)
}

/// What the iterations left for one scan output, along a new axis `a`. Without iterations, an
/// empty tensor of the sizes the body declares.
fn stack(parts: &[Val], a: usize, declared: &Declared, dev: &Device) -> Slot {
    if parts.is_empty() {
        let mut shape: Vec<usize> = declared.dims.iter().map(|d| d.unwrap_or(0)).collect();
        shape.insert(a.min(shape.len()), 0);
        let dtype = ops::working(declared.dtype.unwrap_or(DType::F32));
        let empty = Tensor::zeros(&shape, dev).to_dtype(dtype);
        return Slot::Tensor(Val::new(empty));
    }
    let known: Option<Vec<i64>> = parts
        .iter()
        .map(|v| v.ints.as_deref().filter(|_| a == 0))
        .collect::<Option<Vec<_>>>()
        .map(|v| v.into_iter().flatten().copied().collect());
    let all: Vec<&Tensor> = parts.iter().map(|v| &v.t).collect();
    Slot::Tensor(Val {
        t: stacked(&all, a),
        ints: known.map(Arc::new),
    })
}

/// Adds the outputs of one iteration to the stacks they go to.
fn push_all(stacks: &mut [Vec<Val>], out: impl Iterator<Item = Slot>) -> Result<()> {
    for (s, v) in stacks.iter_mut().zip(out) {
        match v {
            Slot::Tensor(v) => s.push(v),
            _ => return Err(fail("only tensors can be stacked")),
        }
    }
    Ok(())
}

fn scan(n: &Node, body: &Body, ins: &Slots, dev: &Device) -> Result<Vec<Slot>> {
    let scanned = n.int("num_scan_inputs", 1) as usize;
    let carried = body.graph.inputs.len() - scanned;
    let list = |name: &str| n.ints(name).unwrap_or_default();
    let (from, reverse) = (list("scan_input_axes"), list("scan_input_directions"));
    let (to, backwards) = (list("scan_output_axes"), list("scan_output_directions"));
    let at = |v: &[i64], i: usize| v.get(i).copied().unwrap_or(0);
    let mut state = (0..carried)
        .map(|i| slot(ins, i).cloned())
        .collect::<Result<Vec<_>>>()?;
    let xs = (0..scanned)
        .map(|i| {
            let x = &val(ins, carried + i)?.t;
            Ok((x, axis(at(&from, i), x.rank())))
        })
        .collect::<Result<Vec<_>>>()?;
    let trips = xs.first().map_or(0, |(x, a)| x.shape()[*a]);
    let mut stacks = vec![Vec::new(); body.graph.outputs.len() - carried];
    for t in 0..trips {
        let step = xs.iter().enumerate().map(|(i, (x, a))| {
            let t = if at(&reverse, i) == 1 {
                trips - 1 - t
            } else {
                t
            };
            let mut shape = x.shape().to_vec();
            shape.remove(*a);
            Slot::Tensor(Val::new(x.narrow(*a as isize, t, 1).reshape(&shape)))
        });
        let args = state.into_iter().chain(step).collect();
        let mut out = call(body, ins, args, dev)?.into_iter();
        state = out.by_ref().take(carried).collect();
        push_all(&mut stacks, out)?;
    }
    for (i, mut s) in stacks.into_iter().enumerate() {
        if at(&backwards, i) == 1 {
            s.reverse();
        }
        let d = &body.graph.declared[carried + i];
        let rank = s.first().map_or(d.dims.len(), |v| v.t.rank());
        state.push(stack(&s, axis(at(&to, i), rank + 1), d, dev));
    }
    Ok(state)
}

/// `Scan` of opset 8: the first input holds sequence lengths and the others have a batch axis.
fn batched_scan(n: &Node, body: &Body, ins: &Slots, dev: &Device) -> Result<Vec<Slot>> {
    let args = body.graph.inputs.len();
    let batches = val(ins, 1)?.t.shape()[0];
    if ins[0].is_some() {
        return Err(fail("sequence lengths are not supported"));
    }
    let mut outs = vec![Vec::new(); body.graph.outputs.len()];
    for b in 0..batches {
        // Captured values keep their places: only the operator's own inputs are cut. The new list
        // lacks the lengths, so an empty input takes their place at the end.
        let mut mine: Vec<Option<Slot>> = Vec::with_capacity(ins.len());
        for i in 1..=args {
            let x = &val(ins, i)?.t;
            let row = x.narrow(0, b, 1).reshape(&x.shape()[1..]);
            mine.push(Some(Slot::Tensor(Val::new(row))));
        }
        mine.push(None);
        mine.extend_from_slice(&ins[args + 1..]);
        push_all(&mut outs, scan(n, body, &mine, dev)?.into_iter())?;
    }
    let declared = Declared::default();
    let join = |o: &Vec<Val>| stack(o, 0, &declared, dev);
    Ok(outs.iter().map(join).collect())
}

/// Runs a subgraph of a node whose inputs are `ins`.
pub(crate) fn call(body: &Body, ins: &Slots, args: Vec<Slot>, dev: &Device) -> Result<Vec<Slot>> {
    let g = &body.graph;
    let mut vals: Vec<Option<Slot>> = vec![None; g.values.len()];
    for &(outer, inner) in &body.captures {
        vals[inner] = ins[outer].clone();
    }
    if args.len() != g.inputs.len() {
        return Err(fail(format!(
            "the subgraph takes {} inputs, not {}",
            g.inputs.len(),
            args.len()
        )));
    }
    for (&v, a) in g.inputs.iter().zip(args) {
        vals[v] = Some(a);
    }
    for n in &g.nodes {
        let ins: Vec<Option<Slot>> = n
            .inputs
            .iter()
            .map(|v| v.and_then(|v| vals[v].clone()))
            .collect();
        let outs = eval(n, &ins, g.opset, dev)?;
        for (&o, s) in n.outputs.iter().zip(outs) {
            vals[o] = Some(s);
        }
    }
    let name = |v: usize| &g.values[v].name;
    let take = |&v: &usize| {
        vals[v]
            .clone()
            .ok_or_else(|| fail(format!("no {}", name(v))))
    };
    g.outputs.iter().map(take).collect()
}

/// [`call`] with a tensor for a subgraph that returns another, from an operator on tensors.
pub(crate) fn call_tensor(body: &Body, c: &Call, t: Tensor) -> Result<Tensor> {
    let ins: Vec<Option<Slot>> = c.ins.iter().map(|v| v.clone().map(Slot::Tensor)).collect();
    let out = call(body, &ins, vec![Slot::Tensor(Val::new(t))], c.dev)?;
    match out.into_iter().next() {
        Some(Slot::Tensor(v)) => Ok(v.t),
        _ => Err(fail("the subgraph gives no tensor")),
    }
}
