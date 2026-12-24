//! Whole graphs on OpenVINO: a run of supported nodes becomes one model in OpenVINO's IR (XML plus
//! a weights buffer), compiled once for the device. Values stay NCHW, the layout OpenVINO takes.

use super::*;
use crate::graph::{Compiled, Engine, Graph, Kind, Node, axis, per_axis, slice_ranges, window_pads};
use std::fmt::Write;

/// `ov_element_type_e::U8` in `openvino/c/ov_common.h`.
const U8: c_int = 16;

/// An output port: layer id and port id.
type Port = (usize, usize);

#[derive(Default)]
struct Ir {
    layers: String,
    edges: String,
    bin: Vec<u8>,
    next: usize,
    vals: HashMap<usize, Port>,
}

fn dims(s: &[usize]) -> String {
    s.iter().map(|d| format!("<dim>{d}</dim>")).collect()
}

fn list<T: std::fmt::Display>(v: &[T]) -> String {
    v.iter()
        .map(|x| x.to_string())
        .collect::<Vec<_>>()
        .join(",")
}

fn bad(n: &Node, what: &str) -> Error {
    Error::Device(format!("OpenVINO cannot take {} {}: {what}", n.op, n.name))
}

impl Ir {
    /// Adds a layer reading `inputs` (port and shape) and returns its outputs.
    fn layer(
        &mut self,
        ty: &str,
        version: &str,
        data: &str,
        inputs: &[(Port, &[usize])],
        outputs: &[(&[usize], &str)],
    ) -> Vec<Port> {
        let id = self.next;
        self.next += 1;
        let data = if data.is_empty() {
            String::new()
        } else {
            format!("<data {data}/>")
        };
        let mut ins = String::new();
        for (i, ((from, port), shape)) in inputs.iter().enumerate() {
            write!(ins, r#"<port id="{i}">{}</port>"#, dims(shape)).unwrap();
            write!(
                self.edges,
                r#"<edge from-layer="{from}" from-port="{port}" to-layer="{id}" to-port="{i}"/>"#
            )
            .unwrap();
        }
        let mut outs = String::new();
        let mut ports = Vec::new();
        for (j, (shape, precision)) in outputs.iter().enumerate() {
            let p = inputs.len() + j;
            write!(
                outs,
                r#"<port id="{p}" precision="{precision}">{}</port>"#,
                dims(shape)
            )
            .unwrap();
            ports.push((id, p));
        }
        let ins = if ins.is_empty() {
            ins
        } else {
            format!("<input>{ins}</input>")
        };
        let outs = if outs.is_empty() {
            outs
        } else {
            format!("<output>{outs}</output>")
        };
        write!(
            self.layers,
            r#"<layer id="{id}" name="l{id}" type="{ty}" version="{version}">{data}{ins}{outs}</layer>"#
        )
        .unwrap();
        ports
    }

    fn constant_f32(&mut self, shape: &[usize], data: &[f32]) -> Port {
        let offset = self.bin.len();
        self.bin.extend(data.iter().flat_map(|v| v.to_le_bytes()));
        let attrs = format!(
            r#"element_type="f32" shape="{}" offset="{offset}" size="{}""#,
            list(shape),
            data.len() * 4
        );
        self.layer("Const", "opset1", &attrs, &[], &[(shape, "FP32")])[0]
    }

    fn constant_i64(&mut self, data: &[i64]) -> Port {
        let offset = self.bin.len();
        self.bin.extend(data.iter().flat_map(|v| v.to_le_bytes()));
        let shape = [data.len()];
        let attrs = format!(
            r#"element_type="i64" shape="{}" offset="{offset}" size="{}""#,
            data.len(),
            data.len() * 8
        );
        self.layer("Const", "opset1", &attrs, &[], &[(&shape, "I64")])[0]
    }

    fn get(&mut self, g: &Graph, v: usize) -> Port {
        if let Some(&p) = self.vals.get(&v) {
            return p;
        }
        let c = g.constant(v).expect("value computed before use");
        let p = self.constant_f32(&c.shape, &c.floats());
        self.vals.insert(v, p);
        p
    }

    /// One layer of an operation with f32 inputs `ins` and output `out` of the graph.
    fn op(&mut self, g: &Graph, ty: &str, version: &str, data: &str, ins: &[usize], out: usize) {
        let ports: Vec<Port> = ins.iter().map(|&v| self.get(g, v)).collect();
        let inputs: Vec<(Port, &[usize])> = ports
            .iter()
            .zip(ins)
            .map(|(&p, &v)| (p, g.shape(v)))
            .collect();
        let p = self.layer(ty, version, data, &inputs, &[(g.shape(out), "FP32")])[0];
        self.vals.insert(out, p);
    }

    fn lower(&mut self, g: &Graph, n: &Node) -> Result<()> {
        let x = n.input(0).ok_or_else(|| bad(n, "no input"))?;
        let y = n.outputs[0];
        let xs = g.shape(x).to_vec();
        let ys = g.shape(y).to_vec();
        let numpy = r#"auto_broadcast="numpy""#;
        match n.op.as_str() {
            "Identity" | "Dropout" => {
                let p = self.get(g, x);
                self.vals.insert(y, p);
            }
            "Conv" => {
                let w = g.constant(n.input(1).unwrap()).unwrap();
                let r = xs.len() - 2;
                let kernel = &w.shape[2..];
                let (stride, dilation) = (per_axis(n, "strides", r), per_axis(n, "dilations", r));
                let pads = window_pads(n, &xs[2..], kernel, &stride, &dilation);
                let group = n.int("group", 1) as usize;
                let attrs = format!(
                    r#"strides="{}" dilations="{}" pads_begin="{}" pads_end="{}" auto_pad="explicit""#,
                    list(&stride),
                    list(&dilation),
                    list(&pads.iter().map(|p| p.0).collect::<Vec<_>>()),
                    list(&pads.iter().map(|p| p.1).collect::<Vec<_>>())
                );
                let (ty, wshape) = if group == 1 {
                    ("Convolution", w.shape.clone())
                } else {
                    let mut s = vec![group, w.shape[0] / group];
                    s.extend(&w.shape[1..]);
                    ("GroupConvolution", s)
                };
                let wp = self.constant_f32(&wshape, &w.floats());
                let xp = self.get(g, x);
                let conv = self.layer(
                    ty,
                    "opset1",
                    &attrs,
                    &[(xp, &xs), (wp, &wshape)],
                    &[(&ys, "FP32")],
                )[0];
                let out = match n.input(2) {
                    Some(b) => {
                        let b = g.constant(b).unwrap();
                        let mut bs = vec![1; xs.len()];
                        bs[1] = b.len();
                        let bp = self.constant_f32(&bs, &b.floats());
                        self.layer(
                            "Add",
                            "opset1",
                            numpy,
                            &[(conv, &ys), (bp, &bs)],
                            &[(&ys, "FP32")],
                        )[0]
                    }
                    None => conv,
                };
                self.vals.insert(y, out);
            }
            "MaxPool" | "AveragePool" => {
                let kernel: Vec<usize> = n
                    .ints("kernel_shape")
                    .unwrap()
                    .iter()
                    .map(|&k| k as usize)
                    .collect();
                let r = kernel.len();
                let stride = per_axis(n, "strides", r);
                let pads = window_pads(n, &xs[2..], &kernel, &stride, &vec![1; r]);
                let rounding = if n.int("ceil_mode", 0) == 1 {
                    "ceil"
                } else {
                    "floor"
                };
                let mut attrs = format!(
                    r#"strides="{}" kernel="{}" pads_begin="{}" pads_end="{}" rounding_type="{rounding}" auto_pad="explicit""#,
                    list(&stride),
                    list(&kernel),
                    list(&pads.iter().map(|p| p.0).collect::<Vec<_>>()),
                    list(&pads.iter().map(|p| p.1).collect::<Vec<_>>())
                );
                let ty = if n.op == "MaxPool" {
                    "MaxPool"
                } else {
                    let exclude = n.int("count_include_pad", 0) == 0;
                    write!(attrs, r#" exclude-pad="{exclude}""#).unwrap();
                    "AvgPool"
                };
                self.op(g, ty, "opset1", &attrs, &[x], y);
            }
            "GlobalAveragePool" | "ReduceMean" => {
                let r = xs.len() as i64;
                let (axes, keep) = if n.op == "GlobalAveragePool" {
                    ((2..r).collect(), true)
                } else {
                    let a: Vec<i64> = g.ints_of(n, "axes", 1).unwrap_or((0..r).collect());
                    (
                        a.iter()
                            .map(|&a| axis(a, r as usize) as i64)
                            .collect::<Vec<_>>(),
                        n.int("keepdims", 1) == 1,
                    )
                };
                let ap = self.constant_i64(&axes);
                let xp = self.get(g, x);
                let al = [axes.len()];
                let p = self.layer(
                    "ReduceMean",
                    "opset1",
                    &format!(r#"keep_dims="{keep}""#),
                    &[(xp, &xs), (ap, &al)],
                    &[(&ys, "FP32")],
                )[0];
                self.vals.insert(y, p);
            }
            "Relu" => self.op(g, "ReLU", "opset1", "", &[x], y),
            "Sigmoid" | "Tanh" | "Exp" | "Log" | "Sqrt" | "Abs" | "Erf" => {
                self.op(g, &n.op, "opset1", "", &[x], y)
            }
            "Neg" => self.op(g, "Negative", "opset1", "", &[x], y),
            "HardSwish" => self.op(g, "HSwish", "opset4", "", &[x], y),
            "Gelu" => {
                let mode = if n.str("approximate", "none") == "tanh" {
                    "TANH"
                } else {
                    "ERF"
                };
                self.op(
                    g,
                    "Gelu",
                    "opset7",
                    &format!(r#"approximation_mode="{mode}""#),
                    &[x],
                    y,
                )
            }
            "Clip" => {
                let bound = |i: usize, name: &str, default: f32| {
                    n.input(i)
                        .and_then(|v| g.constant(v))
                        .map(|c| c.floats()[0])
                        .unwrap_or_else(|| n.float(name, default))
                };
                let (lo, hi) = (bound(1, "min", f32::MIN), bound(2, "max", f32::MAX));
                self.op(
                    g,
                    "Clamp",
                    "opset1",
                    &format!(r#"min="{lo:e}" max="{hi:e}""#),
                    &[x],
                    y,
                )
            }
            "Add" | "Sub" | "Mul" | "Div" | "Max" | "Min" => {
                let ty = match n.op.as_str() {
                    "Add" => "Add",
                    "Sub" => "Subtract",
                    "Mul" => "Multiply",
                    "Div" => "Divide",
                    "Max" => "Maximum",
                    _ => "Minimum",
                };
                let ins: Vec<usize> = n.inputs.iter().flatten().copied().collect();
                self.op(g, ty, "opset1", numpy, &ins, y)
            }
            "MatMul" => {
                let b = n.input(1).unwrap();
                let attrs = format!(
                    r#"transpose_a="{}" transpose_b="{}""#,
                    n.int("transA", 0) == 1,
                    n.int("transB", 0) == 1
                );
                self.op(g, "MatMul", "opset1", &attrs, &[x, b], y)
            }
            "Gemm" => {
                let b = n.input(1).unwrap();
                let attrs = format!(
                    r#"transpose_a="{}" transpose_b="{}""#,
                    n.int("transA", 0) == 1,
                    n.int("transB", 0) == 1
                );
                let (xp, bp) = (self.get(g, x), self.get(g, b));
                let mut p = self.layer(
                    "MatMul",
                    "opset1",
                    &attrs,
                    &[(xp, &xs), (bp, g.shape(b))],
                    &[(&ys, "FP32")],
                )[0];
                let alpha = n.float("alpha", 1.0);
                if alpha != 1.0 {
                    let a = self.constant_f32(&[], &[alpha]);
                    p = self.layer(
                        "Multiply",
                        "opset1",
                        numpy,
                        &[(p, &ys), (a, &[])],
                        &[(&ys, "FP32")],
                    )[0];
                }
                if let Some(c) = n.input(2) {
                    let mut cp = self.get(g, c);
                    let cs = g.shape(c).to_vec();
                    let beta = n.float("beta", 1.0);
                    if beta != 1.0 {
                        let bc = self.constant_f32(&[], &[beta]);
                        cp = self.layer(
                            "Multiply",
                            "opset1",
                            numpy,
                            &[(cp, &cs), (bc, &[])],
                            &[(&cs, "FP32")],
                        )[0];
                    }
                    p = self.layer(
                        "Add",
                        "opset1",
                        numpy,
                        &[(p, &ys), (cp, &cs)],
                        &[(&ys, "FP32")],
                    )[0];
                }
                self.vals.insert(y, p);
            }
            "Reshape" | "Flatten" | "Squeeze" | "Unsqueeze" => {
                let shape: Vec<i64> = ys.iter().map(|&d| d as i64).collect();
                let sp = self.constant_i64(&shape);
                let xp = self.get(g, x);
                let sl = [shape.len()];
                let p = self.layer(
                    "Reshape",
                    "opset1",
                    r#"special_zero="false""#,
                    &[(xp, &xs), (sp, &sl)],
                    &[(&ys, "FP32")],
                )[0];
                self.vals.insert(y, p);
            }
            "Slice" => {
                let ranges = slice_ranges(g, n).ok_or_else(|| bad(n, "variable ranges"))?;
                let xp = self.get(g, x);
                let [start, stop, step] = [0, 1, 2].map(|k| {
                    let v: Vec<i64> = ranges.iter().map(|r| r[k] as i64).collect();
                    self.constant_i64(&v)
                });
                let r = [xs.len()];
                let ins: [(Port, &[usize]); 4] = [(xp, &xs), (start, &r), (stop, &r), (step, &r)];
                let p = self.layer("Slice", "opset8", "", &ins, &[(&ys, "FP32")])[0];
                self.vals.insert(y, p);
            }
            "Transpose" => {
                let r = xs.len() as i64;
                let perm = n.ints("perm").unwrap_or((0..r).rev().collect());
                let pp = self.constant_i64(&perm);
                let xp = self.get(g, x);
                let pl = [perm.len()];
                let p = self.layer(
                    "Transpose",
                    "opset1",
                    "",
                    &[(xp, &xs), (pp, &pl)],
                    &[(&ys, "FP32")],
                )[0];
                self.vals.insert(y, p);
            }
            "Concat" => {
                let a = axis(n.int("axis", 0), xs.len());
                let ins: Vec<usize> = n.inputs.iter().flatten().copied().collect();
                self.op(g, "Concat", "opset1", &format!(r#"axis="{a}""#), &ins, y)
            }
            "Softmax" => {
                let a = xs.len() - 1;
                self.op(g, "SoftMax", "opset1", &format!(r#"axis="{a}""#), &[x], y)
            }
            "LayerNormalization" => {
                let r = xs.len();
                let a = axis(n.int("axis", -1), r);
                let axes: Vec<i64> = (a as i64..r as i64).collect();
                let ap = self.constant_i64(&axes);
                let xp = self.get(g, x);
                let al = [axes.len()];
                let attrs = format!(
                    r#"eps="{:e}" normalize_variance="true" eps_mode="inside_sqrt""#,
                    n.float("epsilon", 1e-5)
                );
                let mut p = self.layer(
                    "MVN",
                    "opset6",
                    &attrs,
                    &[(xp, &xs), (ap, &al)],
                    &[(&ys, "FP32")],
                )[0];
                for (i, ty) in [(1, "Multiply"), (2, "Add")] {
                    if let Some(c) = n.input(i) {
                        let cp = self.get(g, c);
                        p = self.layer(
                            ty,
                            "opset1",
                            numpy,
                            &[(p, &ys), (cp, g.shape(c))],
                            &[(&ys, "FP32")],
                        )[0];
                    }
                }
                self.vals.insert(y, p);
            }
            _ => return Err(bad(n, "operator not supported")),
        }
        Ok(())
    }
}

fn supports(g: &Graph, n: &Node) -> bool {
    let Some(x) = n.input(0) else { return false };
    let rank = g.shape(x).len();
    let constant = |i: usize| n.input(i).is_some_and(|v| g.constant(v).is_some());
    let float_consts = n
        .inputs
        .iter()
        .flatten()
        .all(|&v| g.constant(v).is_none_or(|c| c.kind() == Kind::Float));
    if n.outputs.len() != 1 || g.shape(n.outputs[0]).iter().product::<usize>() == 0 {
        return false;
    }
    let shape_ops = matches!(
        n.op.as_str(),
        "Reshape" | "Squeeze" | "Unsqueeze" | "ReduceMean" | "Slice"
    );
    if !float_consts && !shape_ops {
        return false;
    }
    match n.op.as_str() {
        "Identity" | "Dropout" | "Relu" | "Sigmoid" | "Tanh" | "Exp" | "Log" | "Sqrt" | "Abs"
        | "Erf" | "Neg" | "HardSwish" | "Gelu" | "Flatten" | "Transpose" | "MatMul" => true,
        "Reshape" | "Squeeze" | "Unsqueeze" => {
            g.constant(x).is_none() || g.values[x].kind() == Kind::Float
        }
        "Slice" => g.constant(x).is_none() && slice_ranges(g, n).is_some(),
        "Clip" => (1..n.inputs.len()).all(|i| n.input(i).is_none() || constant(i)),
        "Conv" => (3..=4).contains(&rank) && constant(1) && (n.input(2).is_none() || constant(2)),
        "MaxPool" | "AveragePool" => {
            n.ints("dilations")
                .is_none_or(|d| d.iter().all(|&d| d == 1))
                && rank >= 3
        }
        "GlobalAveragePool" => rank >= 3,
        "ReduceMean" => {
            (n.inputs.len() == 1 || constant(1)) && n.int("noop_with_empty_axes", 0) == 0
        }
        "Add" | "Sub" | "Mul" | "Div" | "Max" | "Min" => n.inputs.iter().flatten().count() == 2,
        "Gemm" => rank == 2,
        "Concat" => n
            .inputs
            .iter()
            .flatten()
            .all(|&v| g.shape(v).iter().product::<usize>() > 0),
        "Softmax" => {
            let a = if g.opset >= 13 {
                axis(n.int("axis", -1), rank)
            } else {
                axis(n.int("axis", 1), rank)
            };
            a == rank - 1
        }
        "LayerNormalization" => (1..3).all(|i| n.input(i).is_none() || constant(i)),
        _ => false,
    }
}

/// A compiled model and its request; the weights it was read from stay alive with it.
struct Program {
    rt: &'static Runtime,
    model: Model,
    inputs: Vec<Vec<usize>>,
    outputs: Vec<Vec<usize>>,
    _bin: Vec<u8>,
}

// SAFETY: used by one thread at a time, under the session's mutex.
unsafe impl Send for Program {}

fn host_tensor(
    rt: &'static Runtime,
    ty: c_int,
    shape: &[usize],
    data: *mut c_void,
) -> Result<Tensor> {
    let mut d: Vec<i64> = shape.iter().map(|&s| s as i64).collect();
    let mut t = std::ptr::null_mut();
    // SAFETY: `data` holds the elements of `shape` and outlives the tensor.
    let status = unsafe {
        (rt.ov.tensor)(
            ty,
            Shape {
                rank: d.len() as i64,
                dims: d.as_mut_ptr(),
            },
            data,
            &mut t,
        )
    };
    rt.check("tensor creation", status)?;
    Ok(Tensor(rt, t))
}

impl Compiled for Program {
    fn run(&mut self, inputs: &[&[f32]], outputs: &mut [&mut [f32]]) -> Result<()> {
        let request = self.model.request;
        let mut keep = Vec::new();
        for (i, (data, shape)) in inputs.iter().zip(&self.inputs).enumerate() {
            let t = host_tensor(self.rt, F32, shape, data.as_ptr().cast_mut().cast())?;
            // SAFETY: the tensor matches the model's input and lives until inference ends.
            unsafe {
                self.rt
                    .check("input", (self.rt.ov.set_input)(request, i, t.1))?
            };
            keep.push(t);
        }
        for (i, (data, shape)) in outputs.iter_mut().zip(&self.outputs).enumerate() {
            let t = host_tensor(self.rt, F32, shape, data.as_mut_ptr().cast())?;
            // SAFETY: as above.
            unsafe {
                self.rt
                    .check("output", (self.rt.ov.set_output)(request, i, t.1))?
            };
            keep.push(t);
        }
        // SAFETY: every tensor of the request is set and alive.
        unsafe { self.rt.check("inference", (self.rt.ov.infer)(request)) }
    }
}

impl Engine for OpenVino {
    fn name(&self) -> String {
        format!("OpenVINO {}", self.device.to_string_lossy())
    }

    fn supports(&self, g: &Graph, n: &Node) -> bool {
        supports(g, n) && n.outputs.iter().all(|&o| g.values[o].kind() == Kind::Float)
    }

    fn compile(
        &self,
        g: &Graph,
        nodes: &[usize],
        inputs: &[usize],
        outputs: &[usize],
    ) -> Result<Box<dyn Compiled>> {
        let mut ir = Ir::default();
        for &v in inputs {
            let s = g.shape(v);
            let attrs = format!(r#"shape="{}" element_type="f32""#, list(s));
            let p = ir.layer("Parameter", "opset1", &attrs, &[], &[(s, "FP32")])[0];
            ir.vals.insert(v, p);
        }
        for &i in nodes {
            ir.lower(g, &g.nodes[i])?;
        }
        for &v in outputs {
            let p = ir.get(g, v);
            ir.layer("Result", "opset1", "", &[(p, g.shape(v))], &[]);
        }
        let xml = format!(
            r#"<?xml version="1.0"?><net name="forja" version="11"><layers>{}</layers><edges>{}</edges></net>"#,
            ir.layers, ir.edges
        );
        if std::env::var_os("FORJA_OPENVINO_DUMP").is_some() {
            eprintln!("{xml}");
        }
        let mut bin = std::mem::take(&mut ir.bin);
        if bin.is_empty() {
            bin.push(0);
        }
        let rt = self.rt;
        let xml = CString::new(xml).unwrap();
        let weights = host_tensor(rt, U8, &[bin.len()], bin.as_mut_ptr().cast())?;
        let null = std::ptr::null_mut();
        let mut model = null;
        let mut out = Model {
            rt,
            compiled: null,
            request: null,
        };
        // SAFETY: the XML and the weights outlive the calls; handles are checked before use.
        unsafe {
            let status = (rt.ov.read_model)(
                rt.core,
                xml.as_ptr(),
                xml.as_bytes().len(),
                weights.1,
                &mut model,
            );
            rt.check("model parsing", status)?;
            // The CPU plugin computes in bf16 where the processor has it; forja's CPU results
            // are f32. NPUs and GPUs keep the precision they were built for.
            let status = if self.device.as_bytes() == b"CPU" {
                (rt.ov.compile)(
                    rt.core,
                    model,
                    self.device.as_ptr(),
                    2,
                    &mut out.compiled,
                    c"INFERENCE_PRECISION_HINT".as_ptr(),
                    c"f32".as_ptr(),
                )
            } else {
                (rt.ov.compile)(rt.core, model, self.device.as_ptr(), 0, &mut out.compiled)
            };
            (rt.ov.model_free)(model);
            rt.check("compilation", status)?;
            rt.check(
                "request creation",
                (rt.ov.request)(out.compiled, &mut out.request),
            )?;
        }
        drop(weights);
        Ok(Box::new(Program {
            rt,
            model: out,
            inputs: inputs.iter().map(|&v| g.shape(v).to_vec()).collect(),
            outputs: outputs.iter().map(|&v| g.shape(v).to_vec()).collect(),
            _bin: bin,
        }))
    }
}
