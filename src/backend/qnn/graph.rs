//! Whole graphs on QNN: a run of supported nodes becomes one QNN graph, compiled once and run in a
//! single `graphExecute`, so intermediate values never leave the NPU.
//!
//! Operator layouts follow the QNN operation definitions as onnxruntime's QNN execution provider
//! uses them: images are NHWC and convolution weights `[height, width, in / groups, out]`. ONNX
//! values are NCHW; each 4-D value is kept in the layout its producer gives, and a `Transpose`
//! goes in only where a consumer needs the other one.

use super::*;
use crate::graph::{Compiled, Engine, Graph, Kind, Node, axis, per_axis, permute, slice_ranges, window_pads};
use std::ffi::c_void;
use std::sync::atomic::{AtomicUsize, Ordering};

const TO_NHWC: [u32; 4] = [0, 2, 3, 1];
const TO_NCHW: [u32; 4] = [0, 3, 1, 2];

fn nhwc_dims(s: &[usize]) -> Vec<usize> {
    vec![s[0], s[2], s[3], s[1]]
}

/// A parameter of a QNN operation.
enum P {
    U32(&'static [u8], u32),
    F32(&'static [u8], f32),
    Bool(&'static [u8], bool),
    /// A static `uint32` tensor with its shape.
    Ints(&'static [u8], Vec<usize>, Vec<u32>),
    /// The same, declared `int32`.
    Signed(&'static [u8], Vec<usize>, Vec<u32>),
}

/// Memory that tensors of a graph point to: QNN reads static data at finalization.
#[derive(Default)]
struct Keep {
    names: Vec<CString>,
    dims: Vec<Vec<u32>>,
    f32s: Vec<Vec<f32>>,
    u32s: Vec<Vec<u32>>,
}

struct Builder<'a> {
    f: Interface,
    g: &'a Graph,
    handle: Qnn_GraphHandle_t,
    keep: Keep,
    count: usize,
    /// Lowered values by (value, stored as NHWC).
    vals: HashMap<(usize, bool), Qnn_Tensor_t>,
    /// Constants by (value, rank padded to, NHWC).
    consts: HashMap<(usize, usize, bool), Qnn_Tensor_t>,
    /// Values the program returns, with the tensor the application reads once made.
    outputs: HashMap<usize, Option<Qnn_Tensor_t>>,
}

fn bad(n: &Node, what: &str) -> Error {
    Error::Device(format!("QNN cannot take {} {}: {what}", n.op, n.name))
}

impl Builder<'_> {
    fn tensor(
        &mut self,
        kind: Qnn_TensorType_t,
        dtype: Qnn_DataType_t,
        dims: &[usize],
        data: Option<(*mut c_void, usize)>,
    ) -> Result<Qnn_Tensor_t> {
        let name = CString::new(format!("t{}", self.count)).unwrap();
        self.count += 1;
        let mut d: Vec<u32> = if dims.is_empty() {
            vec![1]
        } else {
            dims.iter().map(|&x| x as u32).collect()
        };
        // SAFETY: zero is valid for every field: integers, null pointers and unions of them.
        let mut t: Qnn_TensorV1_t = unsafe { std::mem::zeroed() };
        t.name = name.as_ptr();
        t.type_ = kind;
        t.dataType = dtype;
        t.quantizeParams.encodingDefinition = QNN_DEFINITION_UNDEFINED;
        t.quantizeParams.quantizationEncoding = QNN_QUANTIZATION_ENCODING_UNDEFINED;
        t.rank = d.len() as u32;
        t.dimensions = d.as_mut_ptr();
        t.memType = QNN_TENSORMEMTYPE_RAW;
        if let Some((p, bytes)) = data {
            t.__bindgen_anon_1.clientBuf = Qnn_ClientBuffer_t {
                data: p,
                dataSize: u32::try_from(bytes)
                    .map_err(|_| Error::Device("constant over 4 GiB".into()))?,
            };
        }
        let mut t = Qnn_Tensor_t {
            version: QNN_TENSOR_VERSION_1,
            __bindgen_anon_1: Qnn_Tensor_t__bindgen_ty_1 { v1: t },
        };
        // SAFETY: the name and dimensions live in `keep` as long as the graph.
        unsafe { call!(self.f, tensorCreateGraphTensor(self.handle, &mut t))? };
        self.keep.names.push(name);
        self.keep.dims.push(d);
        Ok(t)
    }

    fn native(&mut self, dims: &[usize]) -> Result<Qnn_Tensor_t> {
        self.tensor(QNN_TENSOR_TYPE_NATIVE, QNN_DATATYPE_FLOAT_32, dims, None)
    }

    fn static_f32(&mut self, dims: &[usize], mut data: Vec<f32>) -> Result<Qnn_Tensor_t> {
        let p = (data.as_mut_ptr().cast(), data.len() * 4);
        self.keep.f32s.push(data);
        self.tensor(QNN_TENSOR_TYPE_STATIC, QNN_DATATYPE_FLOAT_32, dims, Some(p))
    }

    /// Static data of a 32-bit integer type.
    fn static_ints(&mut self, ty: Qnn_DataType_t, dims: &[usize], mut data: Vec<u32>) -> Result<Qnn_Tensor_t> {
        let p = (data.as_mut_ptr().cast(), data.len() * 4);
        self.keep.u32s.push(data);
        self.tensor(QNN_TENSOR_TYPE_STATIC, ty, dims, Some(p))
    }

    fn node(
        &mut self,
        op: &'static [u8],
        mut ins: Vec<Qnn_Tensor_t>,
        mut outs: Vec<Qnn_Tensor_t>,
        params: Vec<P>,
    ) -> Result<()> {
        let mut ps = Vec::new();
        for p in params {
            // SAFETY: as in `tensor`, zero is a valid value of every field.
            let mut q: Qnn_Param_t = unsafe { std::mem::zeroed() };
            let scalar = |data_type, value| Qnn_Scalar_t {
                dataType: data_type,
                __bindgen_anon_1: value,
            };
            match p {
                P::U32(name, v) => {
                    q.paramType = QNN_PARAMTYPE_SCALAR;
                    q.name = name.as_ptr().cast();
                    q.__bindgen_anon_1.scalarParam = scalar(
                        QNN_DATATYPE_UINT_32,
                        Qnn_Scalar_t__bindgen_ty_1 { uint32Value: v },
                    );
                }
                P::F32(name, v) => {
                    q.paramType = QNN_PARAMTYPE_SCALAR;
                    q.name = name.as_ptr().cast();
                    q.__bindgen_anon_1.scalarParam = scalar(
                        QNN_DATATYPE_FLOAT_32,
                        Qnn_Scalar_t__bindgen_ty_1 { floatValue: v },
                    );
                }
                P::Bool(name, v) => {
                    q.paramType = QNN_PARAMTYPE_SCALAR;
                    q.name = name.as_ptr().cast();
                    q.__bindgen_anon_1.scalarParam = scalar(
                        QNN_DATATYPE_BOOL_8,
                        Qnn_Scalar_t__bindgen_ty_1 {
                            bool8Value: v as u8,
                        },
                    );
                }
                P::Ints(name, dims, v) => {
                    q.paramType = QNN_PARAMTYPE_TENSOR;
                    q.name = name.as_ptr().cast();
                    q.__bindgen_anon_1.tensorParam = self.static_ints(QNN_DATATYPE_UINT_32, &dims, v)?;
                }
                P::Signed(name, dims, v) => {
                    q.paramType = QNN_PARAMTYPE_TENSOR;
                    q.name = name.as_ptr().cast();
                    q.__bindgen_anon_1.tensorParam = self.static_ints(QNN_DATATYPE_INT_32, &dims, v)?;
                }
            }
            ps.push(q);
        }
        let name = CString::new(format!("n{}", self.count)).unwrap();
        self.count += 1;
        if std::env::var_os("FORJA_QNN_DUMP").is_some() {
            let dims = |t: &Qnn_Tensor_t| {
                // SAFETY: tensors made by `tensor` point at dimensions kept in `keep`.
                let v1 = unsafe { t.__bindgen_anon_1.v1 };
                (unsafe { std::slice::from_raw_parts(v1.dimensions, v1.rank as usize) }).to_vec()
            };
            eprintln!(
                "{name:?} {}: {:?} -> {:?}",
                String::from_utf8_lossy(&op[..op.len() - 1]),
                ins.iter().map(dims).collect::<Vec<_>>(),
                outs.iter().map(dims).collect::<Vec<_>>()
            );
        }
        let node = Qnn_OpConfigV1_t {
            name: name.as_ptr(),
            packageName: QNN_OP_PACKAGE_NAME_QTI_AISW.as_ptr().cast(),
            typeName: op.as_ptr().cast(),
            numOfParams: ps.len() as u32,
            params: ps.as_mut_ptr(),
            numOfInputs: ins.len() as u32,
            inputTensors: ins.as_mut_ptr(),
            numOfOutputs: outs.len() as u32,
            outputTensors: outs.as_mut_ptr(),
        };
        let op = Qnn_OpConfig_t {
            version: QNN_OPCONFIG_VERSION_1,
            __bindgen_anon_1: Qnn_OpConfig_t__bindgen_ty_1 { v1: node },
        };
        // SAFETY: every array outlives the call, and QNN copies what it keeps.
        unsafe { call!(self.f, graphAddNode(self.handle, op))? };
        self.keep.names.push(name);
        Ok(())
    }

    /// A constant of one element, of rank `rank` so that it broadcasts.
    fn scalar(&mut self, v: f32, rank: usize) -> Result<Qnn_Tensor_t> {
        self.static_f32(&vec![1; rank], vec![v])
    }

    fn unary(
        &mut self,
        op: &'static [u8],
        a: Qnn_Tensor_t,
        dims: &[usize],
    ) -> Result<Qnn_Tensor_t> {
        let out = self.native(dims)?;
        self.node(op, vec![a], vec![out], vec![])?;
        Ok(out)
    }

    fn binary(
        &mut self,
        op: &'static [u8],
        a: Qnn_Tensor_t,
        b: Qnn_Tensor_t,
        dims: &[usize],
    ) -> Result<Qnn_Tensor_t> {
        let out = self.native(dims)?;
        self.node(op, vec![a, b], vec![out], vec![])?;
        Ok(out)
    }

    fn scaled(&mut self, a: Qnn_Tensor_t, k: f32, dims: &[usize]) -> Result<Qnn_Tensor_t> {
        let k = self.scalar(k, dims.len())?;
        self.binary(QNN_OP_ELEMENT_WISE_MULTIPLY, a, k, dims)
    }

    fn shape(&self, v: usize) -> &[usize] {
        self.g.shape(v)
    }

    /// Constant `v` as a static tensor, its shape padded with leading ones to `rank` and stored
    /// as NHWC if asked and 4-D.
    fn constant(&mut self, v: usize, rank: usize, nhwc: bool) -> Result<Qnn_Tensor_t> {
        let c = self.g.constant(v).unwrap();
        let mut shape = c.shape.clone();
        while shape.len() < rank {
            shape.insert(0, 1);
        }
        let nhwc = nhwc && shape.len() == 4;
        if let Some(t) = self.consts.get(&(v, rank, nhwc)) {
            return Ok(*t);
        }
        let mut data = c.floats();
        if nhwc {
            (data, shape) = permute(&data, &shape, &[0, 2, 3, 1]);
        }
        let t = self.static_f32(&shape, data)?;
        self.consts.insert((v, rank, nhwc), t);
        Ok(t)
    }

    /// Value `v`, in NHWC if asked and 4-D, transposing it if it was made in the other layout.
    fn get(&mut self, v: usize, nhwc: bool) -> Result<Qnn_Tensor_t> {
        let rank = self.shape(v).len();
        if self.g.constant(v).is_some() {
            return self.constant(v, rank, nhwc);
        }
        let nhwc = nhwc && rank == 4;
        if let Some(t) = self.vals.get(&(v, nhwc)) {
            return Ok(*t);
        }
        let from = *self.vals.get(&(v, !nhwc)).ok_or_else(|| {
            Error::Device(format!(
                "QNN graph: {} is not computed",
                self.g.values[v].name
            ))
        })?;
        let s = self.shape(v).to_vec();
        let out = self.native(&if nhwc { nhwc_dims(&s) } else { s })?;
        let perm = if nhwc { TO_NHWC } else { TO_NCHW };
        self.node(
            QNN_OP_TRANSPOSE,
            vec![from],
            vec![out],
            vec![P::Ints(QNN_OP_TRANSPOSE_PARAM_PERM, vec![4], perm.to_vec())],
        )?;
        self.vals.insert((v, nhwc), out);
        Ok(out)
    }

    /// Whether `v` was made as NHWC.
    fn is_nhwc(&self, v: usize) -> bool {
        self.vals.contains_key(&(v, true))
    }

    /// A new tensor for output `v`, in the layout given. Outputs of the program in NCHW are
    /// written straight into the tensor the application reads.
    fn out(&mut self, v: usize, nhwc: bool) -> Result<Qnn_Tensor_t> {
        let s = self.shape(v).to_vec();
        let nhwc = nhwc && s.len() == 4;
        let t = if !nhwc && self.outputs.contains_key(&v) {
            let t = self.tensor(QNN_TENSOR_TYPE_APP_READ, QNN_DATATYPE_FLOAT_32, &s, None)?;
            self.outputs.insert(v, Some(t));
            t
        } else {
            self.native(&if nhwc { nhwc_dims(&s) } else { s })?
        };
        self.vals.insert((v, nhwc), t);
        Ok(t)
    }

    fn lower(&mut self, n: &Node) -> Result<()> {
        let g = self.g;
        let x = n.input(0).ok_or_else(|| bad(n, "no input"))?;
        let y = n.outputs[0];
        let xs = g.shape(x).to_vec();
        match n.op.as_str() {
            "Identity" | "Dropout" => {
                for nhwc in [false, true] {
                    if let Some(&t) = self.vals.get(&(x, nhwc)) {
                        self.vals.insert((y, nhwc), t);
                    }
                }
                if !self.vals.contains_key(&(y, false)) && !self.vals.contains_key(&(y, true)) {
                    let t = self.get(x, false)?;
                    self.vals.insert((y, false), t);
                }
            }
            "Conv" => {
                let w = g.constant(n.input(1).unwrap()).unwrap();
                let (o, per_group, kh, kw) = (w.shape[0], w.shape[1], w.shape[2], w.shape[3]);
                let group = n.int("group", 1) as usize;
                let (stride, dilation) = (per_axis(n, "strides", 2), per_axis(n, "dilations", 2));
                let pads = window_pads(n, &xs[2..], &[kh, kw], &stride, &dilation);
                let (hwcn, dims) = permute(&w.floats(), &w.shape, &[2, 3, 1, 0]);
                let depthwise = group > 1 && group == xs[1] && group == o && per_group == 1;
                let weight = self.static_f32(&dims, hwcn)?;
                let bias = match n.input(2) {
                    Some(b) => g.constant(b).unwrap().floats(),
                    None => vec![0.0; o],
                };
                let bias = self.static_f32(&[o], bias)?;
                let input = self.get(x, true)?;
                let output = self.out(y, true)?;
                let u = |v: &[usize]| v.iter().map(|&s| s as u32).collect::<Vec<u32>>();
                let pad = vec![
                    pads[0].0 as u32,
                    pads[0].1 as u32,
                    pads[1].0 as u32,
                    pads[1].1 as u32,
                ];
                let (op, mut params) = if depthwise {
                    (
                        QNN_OP_DEPTH_WISE_CONV_2D as &[u8],
                        vec![
                            P::Ints(QNN_OP_DEPTH_WISE_CONV_2D_PARAM_STRIDE, vec![2], u(&stride)),
                            P::Ints(QNN_OP_DEPTH_WISE_CONV_2D_PARAM_PAD_AMOUNT, vec![2, 2], pad),
                            P::Ints(
                                QNN_OP_DEPTH_WISE_CONV_2D_PARAM_DILATION,
                                vec![2],
                                u(&dilation),
                            ),
                        ],
                    )
                } else {
                    (
                        QNN_OP_CONV_2D as &[u8],
                        vec![
                            P::Ints(QNN_OP_CONV_2D_PARAM_STRIDE, vec![2], u(&stride)),
                            P::Ints(QNN_OP_CONV_2D_PARAM_PAD_AMOUNT, vec![2, 2], pad),
                            P::Ints(QNN_OP_CONV_2D_PARAM_DILATION, vec![2], u(&dilation)),
                        ],
                    )
                };
                if !depthwise {
                    params.push(P::U32(QNN_OP_CONV_2D_PARAM_GROUP, group as u32));
                }
                self.node(op, vec![input, weight, bias], vec![output], params)?;
            }
            "MaxPool" | "AveragePool" => {
                let kernel: Vec<usize> = n
                    .ints("kernel_shape")
                    .unwrap()
                    .iter()
                    .map(|&k| k as usize)
                    .collect();
                let stride = per_axis(n, "strides", 2);
                let pads = window_pads(n, &xs[2..], &kernel, &stride, &[1, 1]);
                let pad = vec![
                    pads[0].0 as u32,
                    pads[0].1 as u32,
                    pads[1].0 as u32,
                    pads[1].1 as u32,
                ];
                let u = |v: &[usize]| v.iter().map(|&s| s as u32).collect::<Vec<u32>>();
                let ceil = n.int("ceil_mode", 0) as u32;
                let mut input = self.get(x, true)?;
                let output = self.out(y, true)?;
                if n.op == "MaxPool" {
                    // The emulated HTP pads max pooling with zeros, so a window over the border
                    // whose values are all negative gives 0. The padding goes in explicitly with
                    // the lowest float instead, the windows `ceil_mode` adds included.
                    let ys = g.shape(y);
                    let mut amount = vec![0u32; 8];
                    for d in 0..2 {
                        let need = (ys[2 + d] - 1) * stride[d] + kernel[d];
                        let end = need.saturating_sub(xs[2 + d] + pads[d].0);
                        amount[2 + 2 * d] = pads[d].0 as u32;
                        amount[3 + 2 * d] = end as u32;
                    }
                    if amount.iter().any(|&p| p != 0) {
                        let dims = [
                            xs[0],
                            xs[2] + (amount[2] + amount[3]) as usize,
                            xs[3] + (amount[4] + amount[5]) as usize,
                            xs[1],
                        ];
                        let padded = self.native(&dims)?;
                        self.node(
                            QNN_OP_PAD,
                            vec![input],
                            vec![padded],
                            vec![
                                P::U32(QNN_OP_PAD_PARAM_SCHEME, QNN_OP_PAD_SCHEME_CONSTANT),
                                P::Ints(QNN_OP_PAD_PARAM_PAD_AMOUNT, vec![4, 2], amount),
                                P::F32(QNN_OP_PAD_PARAM_PAD_CONSTANT_VALUE, f32::MIN),
                            ],
                        )?;
                        input = padded;
                    }
                    self.node(
                        QNN_OP_POOL_MAX_2D,
                        vec![input],
                        vec![output],
                        vec![
                            P::Ints(QNN_OP_POOL_MAX_2D_PARAM_FILTER_SIZE, vec![2], u(&kernel)),
                            P::Ints(QNN_OP_POOL_MAX_2D_PARAM_STRIDE, vec![2], u(&stride)),
                            P::Ints(QNN_OP_POOL_MAX_2D_PARAM_PAD_AMOUNT, vec![2, 2], vec![0; 4]),
                            P::U32(QNN_OP_POOL_MAX_2D_PARAM_ROUNDING_MODE, 0),
                        ],
                    )?;
                } else {
                    self.node(
                        QNN_OP_POOL_AVG_2D,
                        vec![input],
                        vec![output],
                        vec![
                            P::Ints(QNN_OP_POOL_AVG_2D_PARAM_FILTER_SIZE, vec![2], u(&kernel)),
                            P::Ints(QNN_OP_POOL_AVG_2D_PARAM_STRIDE, vec![2], u(&stride)),
                            P::Ints(QNN_OP_POOL_AVG_2D_PARAM_PAD_AMOUNT, vec![2, 2], pad),
                            P::U32(QNN_OP_POOL_AVG_2D_PARAM_ROUNDING_MODE, ceil),
                            P::Bool(
                                QNN_OP_POOL_AVG_2D_PARAM_COUNT_PAD_FOR_EDGES,
                                n.int("count_include_pad", 0) == 1,
                            ),
                        ],
                    )?;
                }
            }
            "GlobalAveragePool" => {
                let input = self.get(x, true)?;
                let output = self.out(y, true)?;
                self.node(
                    QNN_OP_REDUCE_MEAN,
                    vec![input],
                    vec![output],
                    vec![
                        P::Ints(QNN_OP_REDUCE_MEAN_PARAM_AXES, vec![2], vec![1, 2]),
                        P::Bool(QNN_OP_REDUCE_MEAN_PARAM_KEEP_DIMS, true),
                    ],
                )?;
            }
            "Relu" | "Sigmoid" | "Tanh" | "HardSwish" | "Clip" | "Exp" | "Log" | "Sqrt" | "Neg"
            | "Abs" => {
                let nhwc = self.is_nhwc(x);
                let input = self.get(x, nhwc)?;
                let output = self.out(y, nhwc)?;
                let (op, params): (&[u8], _) = match n.op.as_str() {
                    "Relu" => (QNN_OP_RELU, vec![]),
                    "Sigmoid" => (QNN_OP_SIGMOID, vec![]),
                    "Tanh" => (QNN_OP_TANH, vec![]),
                    "HardSwish" => (QNN_OP_HARD_SWISH, vec![]),
                    "Exp" => (QNN_OP_ELEMENT_WISE_EXP, vec![]),
                    "Log" => (QNN_OP_ELEMENT_WISE_LOG, vec![]),
                    "Sqrt" => (QNN_OP_ELEMENT_WISE_SQUARE_ROOT, vec![]),
                    "Neg" => (QNN_OP_ELEMENT_WISE_NEG, vec![]),
                    "Abs" => (QNN_OP_ELEMENT_WISE_ABS, vec![]),
                    _ => {
                        let (lo, hi) = clip_bounds(g, n);
                        (
                            QNN_OP_RELU_MIN_MAX,
                            vec![
                                P::F32(QNN_OP_RELU_MIN_MAX_PARAM_MIN_VALUE, lo),
                                P::F32(QNN_OP_RELU_MIN_MAX_PARAM_MAX_VALUE, hi),
                            ],
                        )
                    }
                };
                self.node(op, vec![input], vec![output], params)?;
            }
            "Add" | "Sub" | "Mul" | "Div" | "Max" | "Min" => {
                let rank = g.shape(y).len();
                let ops: Vec<usize> = n.inputs.iter().flatten().copied().collect();
                let nhwc = rank == 4
                    && ops
                        .iter()
                        .any(|&v| g.constant(v).is_none() && self.is_nhwc(v));
                let mut ins = Vec::new();
                for &v in &ops {
                    ins.push(if g.constant(v).is_some() {
                        self.constant(v, rank, nhwc)?
                    } else {
                        self.get(v, nhwc)?
                    });
                }
                let output = self.out(y, nhwc)?;
                let op: &[u8] = match n.op.as_str() {
                    "Add" => QNN_OP_ELEMENT_WISE_ADD,
                    "Sub" => QNN_OP_ELEMENT_WISE_SUBTRACT,
                    "Mul" => QNN_OP_ELEMENT_WISE_MULTIPLY,
                    "Div" => QNN_OP_ELEMENT_WISE_DIVIDE,
                    "Max" => QNN_OP_ELEMENT_WISE_MAXIMUM,
                    _ => QNN_OP_ELEMENT_WISE_MINIMUM,
                };
                self.node(op, ins, vec![output], vec![])?;
            }
            "Gemm" => {
                let b = g.constant(n.input(1).unwrap()).unwrap();
                let (mut w, mut ws) = (b.floats(), b.shape.clone());
                if n.int("transB", 0) == 0 {
                    (w, ws) = permute(&w, &ws, &[1, 0]);
                }
                let bias = match n.input(2) {
                    Some(c) => g.constant(c).unwrap().floats(),
                    None => vec![0.0; ws[0]],
                };
                let weight = self.static_f32(&ws, w)?;
                let bias = self.static_f32(&[ws[0]], bias)?;
                let input = self.get(x, false)?;
                let output = self.out(y, false)?;
                self.node(
                    QNN_OP_FULLY_CONNECTED,
                    vec![input, weight, bias],
                    vec![output],
                    vec![],
                )?;
            }
            "MatMul" => {
                let b = n.input(1).unwrap();
                let a = self.get(x, false)?;
                let b = self.get(b, false)?;
                let output = self.out(y, false)?;
                self.node(
                    QNN_OP_MAT_MUL,
                    vec![a, b],
                    vec![output],
                    vec![
                        P::Bool(QNN_OP_MAT_MUL_PARAM_TRANSPOSE_IN0, n.int("transA", 0) == 1),
                        P::Bool(QNN_OP_MAT_MUL_PARAM_TRANSPOSE_IN1, n.int("transB", 0) == 1),
                    ],
                )?;
            }
            "Reshape" | "Flatten" | "Squeeze" | "Unsqueeze" => {
                let input = self.get(x, false)?;
                let output = self.out(y, false)?;
                self.node(QNN_OP_RESHAPE, vec![input], vec![output], vec![])?;
            }
            "Slice" => {
                let ranges = slice_ranges(g, n).ok_or_else(|| bad(n, "variable ranges"))?;
                let ranges: Vec<u32> = ranges.iter().flatten().map(|&v| v as u32).collect();
                let input = self.get(x, false)?;
                let output = self.out(y, false)?;
                let shape = vec![xs.len(), 3];
                let params = vec![P::Signed(QNN_OP_STRIDED_SLICE_PARAM_RANGES, shape, ranges)];
                self.node(QNN_OP_STRIDED_SLICE, vec![input], vec![output], params)?;
            }
            "Transpose" => {
                let r = xs.len();
                let perm: Vec<u32> = n.ints("perm").map_or((0..r as u32).rev().collect(), |p| {
                    p.iter().map(|&a| a as u32).collect()
                });
                let input = self.get(x, false)?;
                let output = self.out(y, false)?;
                self.node(
                    QNN_OP_TRANSPOSE,
                    vec![input],
                    vec![output],
                    vec![P::Ints(QNN_OP_TRANSPOSE_PARAM_PERM, vec![r], perm)],
                )?;
            }
            "Concat" => {
                let r = xs.len();
                let parts: Vec<usize> = n.inputs.iter().flatten().copied().collect();
                let nhwc = r == 4 && g.constant(x).is_none() && self.is_nhwc(x);
                let mut a = axis(n.int("axis", 0), r);
                if nhwc {
                    a = [0, 3, 1, 2][a];
                }
                let mut ins = Vec::new();
                for &v in &parts {
                    ins.push(self.get(v, nhwc)?);
                }
                let output = self.out(y, nhwc)?;
                self.node(
                    QNN_OP_CONCAT,
                    ins,
                    vec![output],
                    vec![P::U32(QNN_OP_CONCAT_PARAM_AXIS, a as u32)],
                )?;
            }
            "Softmax" => {
                let input = self.get(x, false)?;
                let output = self.out(y, false)?;
                self.node(
                    QNN_OP_SOFTMAX,
                    vec![input],
                    vec![output],
                    vec![
                        P::U32(QNN_OP_SOFTMAX_PARAM_AXIS, (xs.len() - 1) as u32),
                        P::F32(QNN_OP_SOFTMAX_PARAM_BETA, 1.0),
                    ],
                )?;
            }
            "Gelu" if n.str("approximate", "none") == "tanh" => {
                // 0.5 (x + x tanh(a (x + b x^3))), the approximation forja's layers use.
                use crate::backend::cpu::{GELU_A, GELU_B};
                let nhwc = self.is_nhwc(x);
                let input = self.get(x, nhwc)?;
                let dims = if nhwc { nhwc_dims(&xs) } else { xs.clone() };
                let xx = self.binary(QNN_OP_ELEMENT_WISE_MULTIPLY, input, input, &dims)?;
                let xxx = self.binary(QNN_OP_ELEMENT_WISE_MULTIPLY, xx, input, &dims)?;
                let cubic = self.scaled(xxx, GELU_B, &dims)?;
                let sum = self.binary(QNN_OP_ELEMENT_WISE_ADD, input, cubic, &dims)?;
                let inside = self.scaled(sum, GELU_A, &dims)?;
                let t = self.unary(QNN_OP_TANH, inside, &dims)?;
                let xt = self.binary(QNN_OP_ELEMENT_WISE_MULTIPLY, input, t, &dims)?;
                let sum = self.binary(QNN_OP_ELEMENT_WISE_ADD, input, xt, &dims)?;
                let half = self.scalar(0.5, dims.len())?;
                let output = self.out(y, nhwc)?;
                self.node(QNN_OP_ELEMENT_WISE_MULTIPLY, vec![sum, half], vec![output], vec![])?;
            }
            "Gelu" => {
                // The HTP has neither a float Gelu nor a float Erf. Since erf is odd,
                // gelu(x) = 0.5 (x + |x| erf(|x| / sqrt 2)), and erf of a non-negative z is
                // 1 - poly(t) exp(-z^2) with t = 1 / (1 + p z): Abramowitz and Stegun 7.1.26,
                // absolute error below 1.5e-7.
                const P: f32 = 0.327_591_1;
                const A: [f32; 5] = [
                    0.254_829_6,
                    -0.284_496_74,
                    1.421_413_7,
                    -1.453_152,
                    1.061_405_4,
                ];
                let nhwc = self.is_nhwc(x);
                let input = self.get(x, nhwc)?;
                let dims = if nhwc { nhwc_dims(&xs) } else { xs.clone() };
                let abs = self.unary(QNN_OP_ELEMENT_WISE_ABS, input, &dims)?;
                let z = self.scaled(abs, std::f32::consts::FRAC_1_SQRT_2, &dims)?;
                let pz = self.scaled(z, P, &dims)?;
                let one = self.scalar(1.0, dims.len())?;
                let d = self.binary(QNN_OP_ELEMENT_WISE_ADD, pz, one, &dims)?;
                let t = self.binary(QNN_OP_ELEMENT_WISE_DIVIDE, one, d, &dims)?;
                let mut poly = self.scaled(t, A[4], &dims)?;
                for &a in A[..4].iter().rev() {
                    let k = self.scalar(a, dims.len())?;
                    let s = self.binary(QNN_OP_ELEMENT_WISE_ADD, poly, k, &dims)?;
                    poly = self.binary(QNN_OP_ELEMENT_WISE_MULTIPLY, s, t, &dims)?;
                }
                let zz = self.binary(QNN_OP_ELEMENT_WISE_MULTIPLY, z, z, &dims)?;
                let neg = self.scaled(zz, -1.0, &dims)?;
                let e = self.unary(QNN_OP_ELEMENT_WISE_EXP, neg, &dims)?;
                let pe = self.binary(QNN_OP_ELEMENT_WISE_MULTIPLY, poly, e, &dims)?;
                let erf = self.binary(QNN_OP_ELEMENT_WISE_SUBTRACT, one, pe, &dims)?;
                let ae = self.binary(QNN_OP_ELEMENT_WISE_MULTIPLY, abs, erf, &dims)?;
                let sum = self.binary(QNN_OP_ELEMENT_WISE_ADD, input, ae, &dims)?;
                let half = self.scalar(0.5, dims.len())?;
                let output = self.out(y, nhwc)?;
                self.node(
                    QNN_OP_ELEMENT_WISE_MULTIPLY,
                    vec![sum, half],
                    vec![output],
                    vec![],
                )?;
            }
            "LayerNormalization" => {
                let r = xs.len();
                let a = axis(n.int("axis", -1), r);
                let norm = &xs[a..];
                let mut ins = vec![self.get(x, false)?];
                for (i, default) in [(1, 1.0), (2, 0.0)] {
                    let data = match n.input(i) {
                        Some(v) => {
                            let c = g.constant(v).unwrap();
                            if c.len() == 1 {
                                vec![c.floats()[0]; norm.iter().product()]
                            } else {
                                c.floats()
                            }
                        }
                        None => vec![default; norm.iter().product()],
                    };
                    ins.push(self.static_f32(norm, data)?);
                }
                let output = self.out(y, false)?;
                let axes: Vec<u32> = (a as u32..r as u32).collect();
                self.node(
                    QNN_OP_LAYER_NORM,
                    ins,
                    vec![output],
                    vec![
                        P::F32(QNN_OP_LAYER_NORM_PARAM_EPSILON, n.float("epsilon", 1e-5)),
                        P::Ints(QNN_OP_LAYER_NORM_PARAM_AXES, vec![axes.len()], axes),
                    ],
                )?;
            }
            "ReduceMean" => {
                let r = xs.len();
                let axes: Vec<u32> = match g.ints_of(n, "axes", 1) {
                    Some(a) => a.iter().map(|&a| axis(a, r) as u32).collect(),
                    None => (0..r as u32).collect(),
                };
                let input = self.get(x, false)?;
                let output = self.out(y, false)?;
                self.node(
                    QNN_OP_REDUCE_MEAN,
                    vec![input],
                    vec![output],
                    vec![
                        P::Ints(QNN_OP_REDUCE_MEAN_PARAM_AXES, vec![axes.len()], axes),
                        P::Bool(
                            QNN_OP_REDUCE_MEAN_PARAM_KEEP_DIMS,
                            n.int("keepdims", 1) == 1,
                        ),
                    ],
                )?;
            }
            _ => return Err(bad(n, "operator not supported")),
        }
        Ok(())
    }
}

/// Bounds of a `Clip`, from its constant inputs or, before opset 11, its attributes.
fn clip_bounds(g: &Graph, n: &Node) -> (f32, f32) {
    let bound = |i: usize, name: &str, default: f32| {
        n.input(i)
            .and_then(|v| g.constant(v))
            .map(|c| c.floats()[0])
            .unwrap_or_else(|| n.float(name, default))
    };
    (bound(1, "min", f32::MIN), bound(2, "max", f32::MAX))
}

/// Whether `n` can be lowered: the checks `Builder::lower` relies on.
fn supports(g: &Graph, n: &Node) -> bool {
    let Some(x) = n.input(0) else { return false };
    let xs = g.shape(x);
    let rank = xs.len();
    let constant = |i: usize| n.input(i).is_some_and(|v| g.constant(v).is_some());
    let real = |v: usize| g.constant(v).is_none();
    if rank > 5 || n.outputs.len() != 1 || g.shape(n.outputs[0]).iter().product::<usize>() == 0 {
        return false;
    }
    match n.op.as_str() {
        "Identity" | "Relu" | "Sigmoid" | "Tanh" | "HardSwish" | "Exp" | "Log" | "Sqrt" | "Neg"
        | "Abs" => true,
        "LayerNormalization" => (1..3).all(|i| n.input(i).is_none() || constant(i)),
        "Dropout" => n.outputs.len() == 1,
        "Gelu" => matches!(n.str("approximate", "none").as_str(), "none" | "tanh"),
        "Clip" => (1..n.inputs.len()).all(|i| n.input(i).is_none() || constant(i)),
        "Conv" => {
            rank == 4
                && constant(1)
                && (n.input(2).is_none() || constant(2))
                && g.shape(n.input(1).unwrap()).len() == 4
        }
        "MaxPool" | "AveragePool" => {
            rank == 4
                && n.ints("kernel_shape").is_some_and(|k| k.len() == 2)
                && n.ints("dilations").is_none_or(|d| d.iter().all(|&d| d == 1))
                // Average windows that `ceil_mode` adds must not count their padding.
                && (n.op == "MaxPool" || n.int("ceil_mode", 0) == 0)
        }
        "GlobalAveragePool" => rank == 4,
        "Add" | "Sub" | "Mul" | "Div" | "Max" | "Min" => {
            let out_rank = g.shape(n.outputs[0]).len();
            let ins: Vec<usize> = n.inputs.iter().flatten().copied().collect();
            ins.len() == 2
                && ins
                    .iter()
                    .all(|&v| !real(v) || g.shape(v).len() == out_rank)
                && ins.iter().any(|&v| real(v))
        }
        "Gemm" => {
            rank == 2
                && n.int("transA", 0) == 0
                && n.float("alpha", 1.0) == 1.0
                && n.float("beta", 1.0) == 1.0
                && constant(1)
                && n.input(2).is_none_or(|c| {
                    let n_out = g.shape(n.outputs[0])[1];
                    g.constant(c).is_some_and(|c| c.len() == n_out)
                })
        }
        "MatMul" => {
            let b = n.input(1).map(|b| g.shape(b).len());
            rank >= 2 && b == Some(rank) && rank <= 4
        }
        "Reshape" | "Flatten" | "Squeeze" | "Unsqueeze" | "Transpose" => true,
        "Slice" => slice_ranges(g, n).is_some(),
        "Concat" => n
            .inputs
            .iter()
            .flatten()
            .all(|&v| g.shape(v).len() == rank && g.shape(v).iter().product::<usize>() > 0),
        "Softmax" => {
            let a = if g.opset >= 13 {
                axis(n.int("axis", -1), rank)
            } else {
                axis(n.int("axis", 1), rank)
            };
            a == rank - 1
        }
        "ReduceMean" => {
            (n.inputs.len() == 1 || constant(1)) && n.int("noop_with_empty_axes", 0) == 0
        }
        _ => false,
    }
}

/// A finalized graph with the tensors it reads and writes.
struct Program {
    f: Interface,
    handle: Qnn_GraphHandle_t,
    inputs: Vec<Qnn_Tensor_t>,
    outputs: Vec<Qnn_Tensor_t>,
    _keep: Keep,
}

// SAFETY: the graph is only executed under the session's mutex; QNN handles are thread safe.
unsafe impl Send for Program {}

impl Compiled for Program {
    fn run(&mut self, inputs: &[&[f32]], outputs: &mut [&mut [f32]]) -> Result<()> {
        let mut ins = self.inputs.clone();
        let mut outs = self.outputs.clone();
        for (t, data) in ins.iter_mut().zip(inputs) {
            bind(t, data.as_ptr().cast_mut(), data.len())?;
        }
        for (t, data) in outs.iter_mut().zip(outputs.iter_mut()) {
            bind(t, data.as_mut_ptr(), data.len())?;
        }
        let null = std::ptr::null_mut;
        // SAFETY: buffers have the graph's shapes and the call is synchronous.
        unsafe {
            call!(
                self.f,
                graphExecute(
                    self.handle,
                    ins.as_ptr(),
                    ins.len() as u32,
                    outs.as_mut_ptr(),
                    outs.len() as u32,
                    null(),
                    null()
                )
            )
        }
    }
}

impl Engine for Qnn {
    fn name(&self) -> String {
        format!("Qualcomm QNN {}", self.name)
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
        static COUNT: AtomicUsize = AtomicUsize::new(0);
        let state = self.state.lock().unwrap();
        let name =
            CString::new(format!("forja_{}", COUNT.fetch_add(1, Ordering::Relaxed))).unwrap();
        let handle = self.create_graph(state.context, &name)?;
        let mut b = Builder {
            f: self.f,
            g,
            handle,
            keep: Keep::default(),
            count: 0,
            vals: HashMap::new(),
            consts: HashMap::new(),
            // Outputs that other nodes of the program also read stay inside and are copied out
            // at the end: the emulated HTP fails to finalize some graphs that read back a tensor
            // the application reads.
            outputs: outputs
                .iter()
                .filter(|&&v| !nodes.iter().any(|&i| g.nodes[i].inputs.contains(&Some(v))))
                .map(|&v| (v, None))
                .collect(),
        };
        let mut ins = Vec::new();
        for &v in inputs {
            let t = b.tensor(
                QNN_TENSOR_TYPE_APP_WRITE,
                QNN_DATATYPE_FLOAT_32,
                g.shape(v),
                None,
            )?;
            b.vals.insert((v, false), t);
            ins.push(t);
        }
        for &i in nodes {
            b.lower(&g.nodes[i])?;
        }
        let mut outs = Vec::new();
        for &v in outputs {
            let t = match b.outputs.get(&v).copied().flatten() {
                Some(t) => t,
                None => {
                    // Made as NHWC, or an alias of another value: transposed or copied into
                    // the tensor the application reads.
                    let s = g.shape(v).to_vec();
                    let t = b.tensor(QNN_TENSOR_TYPE_APP_READ, QNN_DATATYPE_FLOAT_32, &s, None)?;
                    match b.vals.get(&(v, true)) {
                        Some(&from) if s.len() == 4 => b.node(
                            QNN_OP_TRANSPOSE,
                            vec![from],
                            vec![t],
                            vec![P::Ints(
                                QNN_OP_TRANSPOSE_PARAM_PERM,
                                vec![4],
                                TO_NCHW.to_vec(),
                            )],
                        )?,
                        _ => {
                            let from = b.get(v, false)?;
                            b.node(QNN_OP_RESHAPE, vec![from], vec![t], vec![])?
                        }
                    }
                    t
                }
            };
            outs.push(t);
        }
        let null = std::ptr::null_mut;
        // SAFETY: the graph and everything its tensors point to are alive.
        unsafe { call!(self.f, graphFinalize(handle, null(), null()))? };
        Ok(Box::new(Program {
            f: self.f,
            handle,
            inputs: ins,
            outputs: outs,
            _keep: b.keep,
        }))
    }
}
