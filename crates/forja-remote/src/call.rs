//! The operations of [`Backend`] as messages. What the server does with them is in `check.rs`.

use crate::wire::messages;
use forja::DType;
use forja::backend::*;

messages! {
    #[derive(Clone, Debug)]
    pub enum Call {
        0 Unary { op: Unary, len: usize }
        1 Binary { ty: DType, op: Binary, shape: Vec<usize>, sa: Vec<usize>, sb: Vec<usize> }
        2 Cast { from: DType, to: DType, len: usize }
        3 Reduce { ty: DType, op: Reduce, outer: usize, n: usize, inner: usize }
        4 ArgExtreme { ty: DType, outer: usize, n: usize, inner: usize, min: bool }
        5 Gather { view: View }
        6 Scatter { view: View, len: usize }
        7 MatMul { d: MatMul }
        8 Select { idx: Vec<u32>, width: usize }
        9 SelectIndexed { count: usize, width: usize }
        10 SelectReduce { op: Reduce, idx: Vec<u32>, rows: usize, width: usize }
        11 Group { count: usize, rows: usize }
        12 ReduceGroups { op: Reduce, rows: usize, width: usize }
        13 LastWriter { count: usize, rows: usize }
        14 ArgSort { lines: usize, n: usize }
        15 Fold { f: Fold }
        16 MatMulPacked { ty: DType, mkn: [usize; 3] }
        17 MatMulHalf { types: [DType; 2], d: MatMul }
        18 Conv2d { c: Conv }
        19 Conv { types: [DType; 2], c: Convolution, pass: Pass }
        20 Conv2dInputGrad { c: Conv }
        21 Conv2dWeightGrad { c: Conv }
        22 MaxPool2d { w: Windows }
        23 MaxPool2dGrad { w: Windows }
        24 Softmax { outer: usize, n: usize, inner: usize, log: bool }
        25 Concat { outer: usize, na: usize, nb: usize }
        26 Normalize { rows: usize, n: usize, eps: f32 }
        /// The scale and then the shift, if there is one, are the inputs after the first.
        27 NormalizeScaled { rows: usize, n: usize, eps: f32, channels: usize, inner: usize }
        28 Depthwise { f: Fold, pass: Pass }
        29 Convolve { f: Fold, out_groups: [usize; 2], pass: Pass }
        30 LstmCell { batch: usize, hidden: usize }
        31 Lstm { s: Sequence }
        32 Attention { a: Attention }
        33 RmsNorm { rows: usize, n: usize, eps: f32 }
        34 Rope { r: Rotary }
        35 SwiGlu { len: usize }
        36 Custom { name: String, params: Vec<u32>, out: usize, code: Option<Code> }
        /// Queries, keys, values, decay, gain and state.
        37 GatedDelta { d: Delta }
        /// Queries, keys, values and the rows that each query sees.
        38 AttentionRows { a: RowAttention }
        /// With a gradient after the elements if it is a slope.
        39 Curve { c: Bent, len: usize }
        40 Pair { f: Pair, at: [usize; 2], shape: Vec<usize>, sa: Vec<usize>, sb: Vec<usize> }
        41 Convolution { c: Convolution, pass: Pass }
        42 Resample { planes: usize, axes: [Taps; 2], factor: f32 }
        43 Compare { ty: DType, how: Relation, shape: Vec<usize>, sa: Vec<usize>, sb: Vec<usize> }
        /// The condition and the two sides.
        44 Choose { shape: Vec<usize>, strides: [Vec<usize>; 3] }
        /// The values and after them the positions, as one tensor. The same for the next one but one.
        45 Sort { s: Sort }
        46 Scan { s: Scan }
        47 RunningExtreme { ty: DType, shape: [usize; 3], min: bool }
        /// The runs of the elements and after them the starts, as one tensor.
        48 UndoSort { n: usize, runs: usize }
        49 NumberRuns { ty: DType, n: usize }
        50 Recurrent { r: Recurrence }
        51 RecurrentGrad { r: Recurrence }
        52 Halves { f: Small, ty: DType, len: usize }
        53 Aggregate { s: Aggregate }
        /// Rows, and then the scale and the shift if there are.
        54 NormRows { kind: NormKind, ty: DType, rows: usize, n: usize, eps: f32, scale: bool, shift: bool, weights: DType }
        /// The input, the steps, what enters the state, what leaves it, the decay and the state.
        55 SelectiveScan { s: Selective }
    }
}

/// The forms of a kernel that can travel, for a server that takes them.
#[derive(Clone, Debug, PartialEq)]
pub struct Code {
    pub c: Option<String>,
    pub ptx: Option<String>,
    /// The types of the result and of the inputs, the body and the functions.
    pub wgsl: Option<(String, Vec<String>, String, String)>,
}

impl crate::wire::Wire for Code {
    fn put(&self, to: &mut Vec<u8>) {
        self.c.put(to);
        self.ptx.put(to);
        self.wgsl.is_some().put(to);
        if let Some((output, inputs, body, functions)) = &self.wgsl {
            output.put(to);
            inputs.put(to);
            body.put(to);
            functions.put(to);
        }
    }
    fn take(from: &mut crate::wire::Input) -> forja::Result<Code> {
        use crate::wire::Wire;
        let (c, ptx) = (Wire::take(from)?, Wire::take(from)?);
        let wgsl = if bool::take(from)? {
            Some((
                Wire::take(from)?,
                Wire::take(from)?,
                Wire::take(from)?,
                Wire::take(from)?,
            ))
        } else {
            None
        };
        Ok(Code { c, ptx, wgsl })
    }
}

impl Code {
    pub fn of(k: &Kernel) -> Code {
        let parts = |w: &Wgsl| {
            (
                w.output.clone(),
                w.inputs.clone(),
                w.body.clone(),
                w.functions.clone(),
            )
        };
        Code {
            c: k.c.clone(),
            ptx: k.ptx.clone(),
            wgsl: k.wgsl.as_ref().map(parts),
        }
    }
}
