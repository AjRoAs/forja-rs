//! Operators that the program brings: ones that forja lacks, or its own version of one it has.

use super::*;

type Run = dyn Fn(&Node, &[Option<Tensor>]) -> Result<Vec<Tensor>> + Send + Sync;

/// Name of the attribute that holds the code, and start of the name of the operator. No pass and no
/// engine knows such a name, so none of them takes the node for the operator it was.
const MARK: &str = "custom:";

/// The code that computes a node, given to [`Graph::set_operator`], and the node as it was.
pub struct Custom {
    pub(super) node: Node,
    run: Arc<Run>,
}

impl std::fmt::Debug for Custom {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Custom({})", self.node.op)
    }
}

impl PartialEq for Custom {
    fn eq(&self, other: &Custom) -> bool {
        self.node == other.node && Arc::ptr_eq(&self.run, &other.run)
    }
}

impl Custom {
    /// The outputs in the types that values have while a graph runs.
    pub(super) fn call(&self, inputs: &[Option<Tensor>]) -> Result<Vec<Tensor>> {
        let out = (self.run)(&self.node, inputs)?;
        Ok(out.into_iter().map(|t| t.to_dtype(ops::working(t.dtype()))).collect())
    }
}

impl Node {
    /// The code that computes it instead of forja's, if there is any.
    pub(super) fn custom(&self) -> Option<&Custom> {
        match self.attrs.get(MARK) {
            Some(Attr::Custom(c)) => Some(c),
            _ => None,
        }
    }
}

impl Graph {
    /// Computes every node of operator `op` with `run`, also inside of loops and branches, and
    /// returns how many there are. `op` is the name in the file, with its domain in front if it is
    /// not the default one: `com.example.Swirl`. It serves for operators that forja lacks and to
    /// replace one it has. Call it before [`Graph::specialize`].
    ///
    /// `run` takes the node, for its attributes, and the inputs, with holes where the node leaves one
    /// out. Integers of more than 16 bits come as `I32` and floats of 16 or more as `F32`. The result
    /// must depend on the inputs alone, and its shape on their shapes alone: [`Graph::specialize`]
    /// calls it once with zeros to learn it.
    ///
    /// ```no_run
    /// use forja::{Error, graph::Graph};
    /// let mut graph = Graph::load_onnx("model.onnx")?;
    /// graph.set_operator("com.example.Swirl", |node, inputs| {
    ///     let x = inputs[0].as_ref().ok_or_else(|| Error::Format("no input".into()))?;
    ///     Ok(vec![x.sin() * node.float("strength", 1.0)])
    /// });
    /// let graph = graph.specialize(&[&[1, 8]])?;
    /// # Ok::<(), forja::Error>(())
    /// ```
    pub fn set_operator(
        &mut self,
        op: &str,
        run: impl Fn(&Node, &[Option<Tensor>]) -> Result<Vec<Tensor>> + Send + Sync + 'static,
    ) -> usize {
        self.put_operator(op, &(Arc::new(run) as Arc<Run>))
    }

    fn put_operator(&mut self, op: &str, run: &Arc<Run>) -> usize {
        let mut count = 0;
        for n in &mut self.nodes {
            for a in n.attrs.values_mut() {
                if let Attr::Graph(body) = a {
                    count += Arc::make_mut(body).graph.put_operator(op, run);
                }
            }
            // A second call for the same operator replaces the first.
            let node = n.custom().map_or(&*n, |c| &c.node);
            if node.op == op {
                let custom = Custom { node: node.clone(), run: run.clone() };
                n.op = format!("{MARK}{op}");
                n.attrs.insert(MARK.into(), Attr::Custom(Arc::new(custom)));
                count += 1;
            }
        }
        count
    }
}
