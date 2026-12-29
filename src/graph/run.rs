//! Running one node, and the specialization pass that runs a graph once on the CPU to learn every
//! shape and fold constants.

use super::control::{self, Slot, Slots};
use super::ops::{self, Call, Val, download, is_random, upload, working};
use super::*;
use std::panic::{AssertUnwindSafe, catch_unwind};

fn err(n: &Node, what: impl std::fmt::Display) -> Error {
    Error::Format(format!("{} {}: {what}", n.op, n.name))
}

/// Inputs whose values, and not only their shapes, decide the shape of the result.
fn shape_inputs(op: &str) -> &'static [usize] {
    match op {
        "Reshape" | "Expand" | "Tile" | "Squeeze" | "Unsqueeze" | "Split" | "Upsample" | "TopK"
        | "OneHot" | "CenterCropPad" | "AffineGrid" | "Compress" | "Unpack" => &[1],
        "ConstantOfShape" | "HannWindow" | "HammingWindow" | "BlackmanWindow" => &[0],
        "Slice" => &[1, 2, 3, 4],
        "Pad" => &[1, 3],
        // Opset 10 has the scales in input 1; from 11 on it holds a region of interest.
        "Resize" => &[1, 2, 3],
        "Range" => &[0, 1, 2],
        "Col2Im" | "DFT" => &[1, 2],
        "MaxUnpool" => &[2],
        "STFT" => &[1, 3],
        "MelWeightMatrix" => &[0, 1],
        op if op.starts_with("Reduce") => &[1],
        _ => &[],
    }
}

/// Whether the shapes of the outputs depend on values that are not constant. `constant` tells
/// which of the node's inputs are.
fn depends_on_data(n: &Node, constant: &dyn Fn(usize) -> bool) -> bool {
    let known = |i: usize| match n.input(i) {
        Some(v) => constant(v),
        None => true,
    };
    match n.op.as_str() {
        // A `Scan` runs once per row, but what it runs may depend on data.
        "Scan" => n.bodies().any(|b| {
            let nodes = &b.graph.nodes;
            nodes.iter().any(|n| depends_on_data(n, &|_| false))
        }),
        "Identity" => false,
        "NonZero" | "Unique" | "NonMaxSuppression" => true,
        op if control::OPS.contains(&op) => true,
        op => shape_inputs(op).iter().any(|&i| !known(i)),
    }
}

/// Fails if forja lacks the operator of a node or of one in its subgraphs.
fn check(n: &Node) -> Result<()> {
    if n.custom().is_none() && !control::OPS.contains(&n.op.as_str()) && !ops::knows(n) {
        return Err(err(n, format!("operator {} is not supported", n.op)));
    }
    n.bodies().flat_map(|b| &b.graph.nodes).try_for_each(check)
}

/// Runs every node once on the CPU with zero inputs: records shapes and types, and keeps as
/// constants the outputs that do not depend on the inputs. What depends on the values of the
/// inputs keeps no shape.
pub(crate) fn specialize(g: &mut Graph) -> Result<()> {
    let dev = Device::cpu();
    let mut vals: Vec<Option<Slot>> = vec![None; g.values.len()];
    for (v, value) in g.values.iter().enumerate() {
        if let Some(c) = &value.data {
            vals[v] = Some(Slot::Tensor(upload(c, &dev)));
        }
    }
    for &v in &g.inputs {
        let value = &g.values[v];
        if let Some(shape) = &value.shape {
            let t = Tensor::zeros(shape, &dev).to_dtype(working(value.dtype));
            vals[v] = Some(Slot::Tensor(Val::new(t)));
        }
    }
    let mut i = 0;
    while i < g.nodes.len() {
        if g.nodes[i].op == "If"
            && let Some(yes) = g.nodes[i].input(0).and_then(|v| g.constant(v))
        {
            let yes = yes.ints().first().is_some_and(|&c| c != 0);
            take_branch(g, i, yes)?;
            vals.resize(g.values.len(), None);
            continue;
        }
        let n = &g.nodes[i];
        i += 1;
        let constant = |v: usize| g.values[v].data.is_some();
        let fixed = n.inputs.iter().flatten().all(|&v| constant(v)) && !is_random(n);
        let missing = n.inputs.iter().flatten().any(|&v| vals[v].is_none());
        if missing || (!fixed && depends_on_data(n, &constant)) {
            check(n)?;
            continue;
        }
        let ins: Vec<Option<Slot>> = n.inputs.iter().map(|v| vals[(*v)?].clone()).collect();
        let outs = eval(n, &ins, g.opset, &dev)?;
        let quant = QuantConst::from_node(g, n).filter(|_| fixed).map(Arc::new);
        let fixed = fixed || matches!(n.op.as_str(), "Shape" | "Size");
        for (o, s) in n.outputs.clone().into_iter().zip(outs) {
            // Sequences are left for the run.
            let Slot::Tensor(v) = s else { continue };
            let value = &mut g.values[o];
            value.shape = Some(v.t.shape().to_vec());
            value.dtype = v.t.dtype();
            if fixed {
                value.data = Some(Arc::new(download(&v)));
                value.quant = quant.clone();
            }
            vals[o] = Some(Slot::Tensor(v));
        }
    }
    Ok(())
}

/// Replaces the `If` at `i` with the nodes of one of its branches.
fn take_branch(g: &mut Graph, i: usize, yes: bool) -> Result<()> {
    let n = g.nodes.remove(i);
    let name = if yes { "then_branch" } else { "else_branch" };
    let body = n
        .body(name)
        .ok_or_else(|| err(&n, format!("missing {name}")))?;
    let mut map: Vec<Option<usize>> = vec![None; body.graph.values.len()];
    for &(outer, inner) in &body.captures {
        map[inner] = n.inputs[outer];
    }
    for (v, to) in body.graph.values.iter().zip(&mut map) {
        if to.is_none() {
            *to = Some(g.add_value(v.name.clone(), v.dtype, None));
        }
    }
    let inner = body.graph.nodes.iter().map(|m| Node {
        inputs: m.inputs.iter().map(|v| map[(*v)?]).collect(),
        outputs: m.outputs.iter().filter_map(|&v| map[v]).collect(),
        ..m.clone()
    });
    let pass = |(&from, &to): (&usize, &usize)| Node {
        op: "Identity".into(),
        name: format!("{}.{}", n.name, g.values[to].name),
        inputs: vec![map[from]],
        outputs: vec![to],
        attrs: BTreeMap::new(),
    };
    let ends = body.graph.outputs.iter().zip(&n.outputs).map(pass);
    let new: Vec<Node> = inner.chain(ends).collect();
    g.nodes.splice(i..i, new);
    Ok(())
}

/// Runs one node. Shape mistakes in forja panic; they become errors naming the node.
pub(crate) fn eval(n: &Node, ins: &Slots, opset: i64, dev: &Device) -> Result<Vec<Slot>> {
    eval_mode(n, ins, opset, dev, false)
}

pub(crate) fn eval_tracked(n: &Node, ins: &Slots, opset: i64, dev: &Device) -> Result<Vec<Slot>> {
    eval_mode(n, ins, opset, dev, true)
}

fn eval_mode(n: &Node, ins: &Slots, opset: i64, dev: &Device, tracked: bool) -> Result<Vec<Slot>> {
    let run = || {
        if control::OPS.contains(&n.op.as_str()) {
            return control::run(n, ins, opset, dev);
        }
        let tensor = |s: &Option<Slot>| match s {
            None => Ok(None),
            Some(Slot::Tensor(v)) => Ok(Some(v.clone())),
            Some(_) => Err(Error::Format("a tensor is expected".into())),
        };
        let ins = ins.iter().map(tensor).collect::<Result<Vec<_>>>()?;
        if let Some(custom) = n.custom() {
            let ins: Vec<Option<Tensor>> = ins.into_iter().map(|v| Some(v?.t)).collect();
            let out = custom.call(&ins)?;
            return Ok(out.into_iter().map(|t| Slot::Tensor(Val::new(t))).collect());
        }
        let c = Call {
            n,
            ins: &ins,
            opset,
            dev,
        };
        let out = ops::run(&c)?;
        let out = out.ok_or_else(|| Error::Format("the operator is not supported".into()))?;
        Ok(out.into_iter().map(Slot::Tensor).collect())
    };
    // Failures of the device come as they are, with their own kind of error.
    let run = || crate::failure::caught(|| if tracked { run() } else { crate::no_grad(run) })?;
    match catch_unwind(AssertUnwindSafe(run)) {
        Ok(Ok(v)) if v.len() >= n.outputs.len() => Ok(v),
        Ok(Ok(_)) => Err(err(n, "too few outputs")),
        Ok(Err(Error::Format(what))) => Err(err(n, what)),
        Ok(Err(e)) => Err(e),
        Err(p) => {
            let msg = p
                .downcast_ref::<String>()
                .cloned()
                .or_else(|| p.downcast_ref::<&str>().map(|s| s.to_string()))
                .unwrap_or_default();
            Err(err(n, msg))
        }
    }
}
