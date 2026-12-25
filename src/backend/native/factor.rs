//! Launches the kernels of [`crate::backend::factor`] with OpenCL.

use super::*;
use crate::backend::factor::{Right, Step, qr_room, qr_steps, room, steps, tiled, tiled_room};

impl Native {
    /// Whether [`Native::cholesky`] and [`Native::lu`] work here.
    pub(crate) fn factors(&self) -> bool {
        self.0.driver.factors()
    }

    /// `l` of the lower triangle of `a`, `[n, n]` with `n` a multiple of 4. A pivot that is not
    /// positive leaves a 0 on the diagonal.
    pub(crate) fn cholesky(&self, a: &Buf, n: usize) -> Buf {
        let [inverses, state] = tiled_room(n);
        let out = self.alloc(n * n);
        let inverses = self.alloc(inverses);
        let state = self.host(&vec![0; state]);
        self.steps([out.mem, inverses.mem, state.mem, raw(a)], &[tiled(n)]);
        Arc::new(out)
    }

    /// Changes the matrix in `w` for `l` and `u` in one, with its rows moved, and its right sides for
    /// the solutions. See [`steps`]. Returns the pivots for `rows_of`.
    pub(crate) fn lu(&self, w: &Buf, n: usize, right: Right) -> Buf {
        let [inverses, origin, chosen] = room(n).map(|len| self.alloc(len));
        let all = steps(n, right, self.0.driver.group());
        self.steps([raw(w), inverses.mem, origin.mem, chosen.mem], &all);
        Arc::new(chosen)
    }

    /// Changes the matrix in `w`, with an identity to the right of it, for `r` and `q`. What is below
    /// the diagonal of `r` is left over.
    pub(crate) fn qr(&self, w: &Buf, n: usize) {
        let [t, tau, none] = qr_room(n).map(|len| self.alloc(len));
        self.steps(
            [raw(w), t.mem, tau.mem, none.mem],
            &qr_steps(n, self.0.driver.group()),
        );
    }

    fn steps(&self, mems: [u64; 4], steps: &[Step]) {
        for s in steps {
            let kernel = self.kernel_named(&s.kernel.name(), |name| Kernel {
                name: name.into(),
                c: Some(s.kernel.source(false).c(name)),
                ..Kernel::default()
            });
            // Custom kernels have their parameters after the first word.
            let p = params(std::iter::once(0).chain(s.params.iter().copied()));
            self.launch(kernel.expect("OpenCL compiles C"), &mems, p, s.groups);
        }
    }
}
