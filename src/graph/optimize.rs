//! Rewrites of a specialized graph that keep its results: fewer nodes for every device, and fewer
//! kinds of operator for the engines that compile graphs.
//!
//! - Pass-through nodes (`Identity`, `Dropout` at inference, `Reshape` to the same shape) go.
//! - `BatchNormalization`, and `Mul`/`Div`/`Add`/`Sub` by per-channel constants, after a `Conv` or `Gemm`
//!   fold into its weights and bias. Alone, `BatchNormalization` becomes `Mul` and `Add`.
//! - `MatMul` by a constant matrix followed by `Add` of a constant row becomes one `Gemm` with the
//!   weights transposed, the layout of forja's linear layers.

use super::ops::batch_norm_affine;
use super::*;

/// What [`Graph::optimize`] changed.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Report {
    /// How many nodes there were.
    pub nodes_before: usize,
    /// How many are left.
    pub nodes_after: usize,
    /// Nodes removed because they gave what they took.
    pub removed_pass_through: usize,
    /// Scales and shifts by channel that went into the `Conv` or `Gemm` before them.
    pub folded_into_weights: usize,
    /// A `MatMul` and the `Add` after it that became one `Gemm`.
    pub fused_linear: usize,
    /// `Transpose` nodes that became an attribute of the `MatMul` that read them.
    pub fused_transposes: usize,
    /// Batch normalizations that became a `Mul` and an `Add`.
    pub batch_norms_split: usize,
}

impl Graph {
    /// [`Graph::optimize`] on a copy.
    pub fn optimized(&self) -> Graph {
        let mut g = self.clone();
        g.optimize();
        g
    }

    /// Simplifies a graph returned by [`Graph::specialize`].
    pub fn optimize(&mut self) -> Report {
        let mut r = Report {
            nodes_before: self.nodes.len(),
            ..Default::default()
        };
        loop {
            let before = self.nodes.len();
            r.removed_pass_through += self.pass_through();
            r.folded_into_weights += self.fold_affine();
            r.fused_linear += self.fuse_linear();
            r.fused_transposes += self.fuse_transposes();
            self.remove_dead();
            if self.nodes.len() == before {
                break;
            }
        }
        r.batch_norms_split = self.split_batch_norms();
        r.nodes_after = self.nodes.len();
        r
    }

    /// How many node inputs read each value, plus one for graph outputs.
    fn uses(&self) -> Vec<usize> {
        let mut u = vec![0; self.values.len()];
        for n in &self.nodes {
            for &v in n.inputs.iter().flatten() {
                u[v] += 1;
            }
        }
        for &o in &self.outputs {
            u[o] += 1;
        }
        u
    }

    /// Replaces every read of `from` with `to`.
    fn redirect(&mut self, from: usize, to: usize) {
        for n in &mut self.nodes {
            for v in n.inputs.iter_mut().flatten() {
                if *v == from {
                    *v = to;
                }
            }
        }
    }

    fn pass_through(&mut self) -> usize {
        let mut count = 0;
        for i in 0..self.nodes.len() {
            let n = &self.nodes[i];
            let Some(x) = n.input(0) else { continue };
            let out = n.outputs[0];
            let through = match n.op.as_str() {
                "Identity" => true,
                "Dropout" => n.outputs.len() == 1 || self.uses()[n.outputs[1]] == 0,
                "Reshape" | "Flatten" | "Squeeze" | "Unsqueeze" => {
                    self.has_shapes(n) && self.shape(x) == self.shape(out)
                }
                _ => false,
            };
            if !through || self.outputs.contains(&out) {
                continue;
            }
            self.redirect(out, x);
            self.nodes[i].outputs.clear();
            count += 1;
        }
        self.nodes.retain(|n| !n.outputs.is_empty());
        count
    }

    /// Per-channel `(scale, shift)` of node `j` applied to a `[n, c, ...]` tensor whose producer
    /// reads it nowhere else, or `None` if it is not such an operation.
    fn affine(&self, j: usize, x: usize, channels: usize) -> Option<(Vec<f32>, Vec<f32>)> {
        let n = &self.nodes[j];
        let rank = self.values[x].shape.as_ref()?.len();
        let per_channel = |v: usize| -> Option<Vec<f32>> {
            let c = self.constant(v)?;
            let s = &c.shape;
            if c.kind() != Kind::Float || s.len() > rank {
                return None;
            }
            // A scalar, or `[c, 1, ...]` / `[1, c, 1, ...]` broadcast against `[n, c, ...]`.
            let lead = rank - s.len();
            let ok = s
                .iter()
                .enumerate()
                .all(|(d, &size)| size == 1 || (lead + d == 1 && size == channels));
            if !ok {
                return None;
            }
            let v = c.floats();
            Some(if v.len() == 1 {
                vec![v[0]; channels]
            } else {
                v
            })
        };
        match n.op.as_str() {
            "BatchNormalization" if n.input(0) == Some(x) && n.outputs.len() == 1 => {
                let input = |i: usize| {
                    let c = n.input(i).and_then(|v| self.constant(v));
                    c.map(Const::floats)
                        .ok_or_else(|| Error::Format("variable statistics".into()))
                };
                batch_norm_affine(n, input).ok()
            }
            "Mul" | "Add" => {
                let other = if n.input(0) == Some(x) {
                    n.input(1)?
                } else {
                    n.input(0)?
                };
                let c = per_channel(other)?;
                if n.op == "Mul" {
                    Some((c, vec![0.0; channels]))
                } else {
                    Some((vec![1.0; channels], c))
                }
            }
            "Sub" if n.input(0) == Some(x) => {
                let c = per_channel(n.input(1)?)?;
                Some((vec![1.0; channels], c.iter().map(|v| -v).collect()))
            }
            "Div" if n.input(0) == Some(x) => {
                let c = per_channel(n.input(1)?)?;
                let inverse: Vec<f32> = c.iter().map(|v| 1.0 / v).collect();
                inverse.iter().all(|v| v.is_normal()).then(|| (inverse, vec![0.0; channels]))
            }
            _ => None,
        }
    }

    /// Folds per-channel affine operations into the `Conv` or `Gemm` before them.
    fn fold_affine(&mut self) -> usize {
        let mut count = 0;
        let mut i = 0;
        while i < self.nodes.len() {
            let n = &self.nodes[i];
            let is_conv = n.op == "Conv";
            // Gemm outputs of rank 2 only: there the channel axis is 1, as for convolutions.
            let is_gemm = n.op == "Gemm"
                && self.has_shapes(n)
                && n.int("transB", 0) == 1
                && n.float("alpha", 1.0) == 1.0
                && n.float("beta", 1.0) == 1.0
                && self.shape(n.outputs[0]).len() == 2;
            let (Some(w), true) = (n.input(1), is_conv || is_gemm) else {
                i += 1;
                continue;
            };
            let out = n.outputs[0];
            let uses = self.uses();
            let Some(wc) = self.constant(w).cloned() else {
                i += 1;
                continue;
            };
            let channels = wc.shape[0];
            let bias = match n.input(2) {
                Some(b) => match self.constant(b) {
                    Some(c) if c.len() == channels => Some(c.floats()),
                    _ => {
                        i += 1;
                        continue;
                    }
                },
                None => None,
            };
            let reader = self
                .nodes
                .iter()
                .position(|m| m.inputs.contains(&Some(out)));
            let folded = (uses[out] == 1 && !self.outputs.contains(&out))
                .then_some(reader)
                .flatten()
                .and_then(|j| Some((j, self.affine(j, out, channels)?)));
            let Some((j, (scale, shift))) = folded else {
                i += 1;
                continue;
            };
            let per = wc.len() / channels;
            let mut wv = wc.floats();
            for (c, s) in scale.iter().enumerate() {
                for v in &mut wv[c * per..(c + 1) * per] {
                    *v *= s;
                }
            }
            let bv: Vec<f32> = (0..channels)
                .map(|c| bias.as_ref().map_or(0.0, |b| b[c]) * scale[c] + shift[c])
                .collect();
            let name = self.nodes[i].name.clone();
            let wv = self.add_const(format!("{name}.weight"), Const::float(wc.shape.clone(), wv));
            let bv = self.add_const(format!("{name}.bias"), Const::float(vec![channels], bv));
            let new_out = self.nodes[j].outputs[0];
            let n = &mut self.nodes[i];
            n.inputs.resize(3, None);
            n.inputs[1] = Some(wv);
            n.inputs[2] = Some(bv);
            n.outputs[0] = new_out;
            self.nodes.remove(j);
            count += 1;
        }
        count
    }

    /// `MatMul(x, W)` + `Add(b)` with constant `W` and `b` into `Gemm(x, W^T, b)`.
    fn fuse_linear(&mut self) -> usize {
        let mut count = 0;
        for i in 0..self.nodes.len() {
            let n = &self.nodes[i];
            if n.op != "MatMul" || !n.attrs.is_empty() || !self.has_shapes(n) {
                continue;
            }
            let (Some(x), Some(w)) = (n.input(0), n.input(1)) else {
                continue;
            };
            let Some(wc) = self.constant(w).cloned() else {
                continue;
            };
            if wc.shape.len() != 2 || self.shape(x).len() < 2 || wc.kind() != Kind::Float {
                continue;
            }
            let (k, cols) = (wc.shape[0], wc.shape[1]);
            let out = n.outputs[0];
            let uses = self.uses();
            let reader = self
                .nodes
                .iter()
                .position(|m| m.inputs.contains(&Some(out)));
            let bias = (uses[out] == 1 && !self.outputs.contains(&out))
                .then_some(reader)
                .flatten()
                .filter(|&j| self.nodes[j].op == "Add")
                .and_then(|j| {
                    let m = &self.nodes[j];
                    let other = if m.input(0) == Some(out) {
                        m.input(1)?
                    } else {
                        m.input(0)?
                    };
                    let c = self.constant(other)?;
                    let row = c.shape.iter().rev().skip(1).all(|&s| s == 1) && c.len() == cols;
                    (row && c.kind() == Kind::Float).then(|| (j, c.floats()))
                });
            let Some((j, b)) = bias else { continue };
            let wv = wc.floats();
            let mut t = vec![0.0; wv.len()];
            for r in 0..k {
                for c in 0..cols {
                    t[c * k + r] = wv[r * cols + c];
                }
            }
            let name = self.nodes[i].name.clone();
            let wt = self.add_const(format!("{name}.weight_t"), Const::float(vec![cols, k], t));
            self.values[wt].quant = self.values[w]
                .quant
                .as_ref()
                .and_then(|q| q.transposed())
                .map(Arc::new);
            let bv = self.add_const(format!("{name}.bias"), Const::float(vec![cols], b));
            let new_out = self.nodes[j].outputs[0];
            let n = &mut self.nodes[i];
            n.op = "Gemm".into();
            n.inputs = vec![Some(x), Some(wt), Some(bv)];
            n.attrs = [("transB".to_string(), Attr::Int(1))].into();
            n.outputs[0] = new_out;
            self.nodes[j].outputs.clear();
            count += 1;
        }
        self.nodes.retain(|n| !n.outputs.is_empty());
        count
    }

    /// A `Transpose` of the last two axes read only by a `MatMul` becomes its `transA` or
    /// `transB` attribute, which forja's `MatMul` takes beyond ONNX: the products read the
    /// matrix transposed instead of copying it.
    fn fuse_transposes(&mut self) -> usize {
        let mut count = 0;
        let uses = self.uses();
        for i in 0..self.nodes.len() {
            if self.nodes[i].op != "MatMul" || !self.has_shapes(&self.nodes[i]) {
                continue;
            }
            for (k, attr) in [(0, "transA"), (1, "transB")] {
                let Some(v) = self.nodes[i].input(k) else {
                    continue;
                };
                if uses[v] != 1 || self.outputs.contains(&v) || self.nodes[i].int(attr, 0) == 1 {
                    continue;
                }
                let Some(j) = self.nodes.iter().position(|n| n.outputs.contains(&v)) else {
                    continue;
                };
                let t = &self.nodes[j];
                let Some(src) = t.input(0) else { continue };
                let r = self.shape(src).len();
                let mut swap: Vec<i64> = (0..r as i64).collect();
                if t.op != "Transpose" || r < 2 {
                    continue;
                }
                swap.swap(r - 1, r - 2);
                if t.ints("perm").unwrap_or((0..r as i64).rev().collect()) != swap {
                    continue;
                }
                self.nodes[i].inputs[k] = Some(src);
                self.nodes[i].attrs.insert(attr.into(), Attr::Int(1));
                self.nodes[j].outputs.clear();
                count += 1;
            }
        }
        self.nodes.retain(|n| !n.outputs.is_empty());
        count
    }

    /// Batch normalizations left alone become `Mul` and `Add` by per-channel constants.
    fn split_batch_norms(&mut self) -> usize {
        let mut count = 0;
        let mut i = 0;
        while i < self.nodes.len() {
            let n = &self.nodes[i];
            let x = n.input(0);
            let split = n.op == "BatchNormalization" && n.outputs.len() == 1;
            if !split || x.is_none() || !self.has_shapes(n) {
                i += 1;
                continue;
            }
            let x = x.unwrap();
            let input = |k: usize| {
                n.input(k)
                    .and_then(|v| self.constant(v))
                    .map(Const::floats)
                    .ok_or_else(|| Error::Format("variable statistics".into()))
            };
            let Ok((scale, shift)) = batch_norm_affine(n, input) else {
                i += 1;
                continue;
            };
            let rank = self.shape(x).len();
            let mut shape = vec![1; rank - 1];
            shape[0] = scale.len();
            let (name, out) = (n.name.clone(), n.outputs[0]);
            let s = self.add_const(format!("{name}.scale"), Const::float(shape.clone(), scale));
            let b = self.add_const(format!("{name}.shift"), Const::float(shape, shift));
            let mid = self.add_value(
                format!("{name}.scaled"),
                DType::F32,
                Some(self.shape(x).to_vec()),
            );
            let node = |op: &str, inputs: Vec<usize>, out: usize| Node {
                op: op.into(),
                name: format!("{name}.{}", op.to_lowercase()),
                inputs: inputs.into_iter().map(Some).collect(),
                outputs: vec![out],
                attrs: BTreeMap::new(),
            };
            self.nodes[i] = node("Mul", vec![x, s], mid);
            self.nodes.insert(i + 1, node("Add", vec![mid, b], out));
            count += 1;
            i += 2;
        }
        count
    }
}
