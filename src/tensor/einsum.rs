//! Einstein summation, contracted one pair of operands at a time with a batched matrix product.

use super::*;

/// A tensor and the letter of each of its axes.
struct Term {
    t: Tensor,
    letters: Vec<char>,
}

impl Term {
    /// Sums the axes whose letters `keep` rejects.
    fn sum_out(self, keep: impl Fn(char) -> bool) -> Term {
        let Term { mut t, mut letters } = self;
        for i in (0..letters.len()).rev() {
            if !keep(letters[i]) {
                let mut shape = t.shape().to_vec();
                shape.remove(i);
                t = t.sum_axis(i as isize).reshape(&shape);
                letters.remove(i);
            }
        }
        Term { t, letters }
    }

    /// Reorders the axes to `order`, a permutation of the letters.
    fn arrange(self, order: &[char]) -> Term {
        let perm: Vec<usize> = order
            .iter()
            .map(|c| self.letters.iter().position(|l| l == c).unwrap())
            .collect();
        let t = if perm.iter().enumerate().all(|(i, &p)| i == p) {
            self.t
        } else {
            self.t.permute(&perm)
        };
        Term {
            t,
            letters: order.to_vec(),
        }
    }

    /// The diagonal of every letter that repeats.
    fn diagonals(self) -> Term {
        let Term { mut t, mut letters } = self;
        let repeat = |l: &[char]| {
            (0..l.len()).find_map(|i| (i + 1..l.len()).find(|&j| l[j] == l[i]).map(|j| (i, j)))
        };
        while let Some((i, j)) = repeat(&letters) {
            let st = strides(t.shape());
            let mut shape = t.shape().to_vec();
            assert_eq!(shape[i], shape[j], "einsum diagonal of axes of {shape:?}");
            shape.remove(j);
            if t.dtype() == DType::F32 {
                let mut at = st.clone();
                at[i] += at.remove(j);
                t = t.strided(shape, at);
                letters.remove(j);
                continue;
            }
            let sst = strides(&shape);
            let pos: Vec<u32> = (0..numel(&shape))
                .map(|p| {
                    (0..shape.len())
                        .map(|a| {
                            let v = p / sst[a] % shape[a];
                            v * st[if a < j { a } else { a + 1 }]
                                + if a == i { v * st[j] } else { 0 }
                        })
                        .sum::<usize>() as u32
                })
                .collect();
            t = t.take(&pos).reshape(&shape);
            letters.remove(j);
        }
        Term { t, letters }
    }
}

impl Tensor {
    /// The elements of an `F32` tensor at these strides, none of them twice.
    fn strided(&self, sizes: Vec<usize>, strides: Vec<usize>) -> Tensor {
        let view = View { offset: 0, sizes: sizes.clone(), strides };
        let buf = self.device().0.gather(&self.0.buf, &view);
        Tensor::second(buf, sizes, &[self], move |x, _, g| {
            if !NO_GRAD.get() {
                return vec![Some(g.place(&view, x[0].shape()))];
            }
            let buf = g.device().0.scatter(&g.0.buf, &view, x[0].len());
            vec![Some(Tensor::leaf(g.device(), buf, x[0].shape().to_vec(), false))]
        })
    }
}

/// The contraction of two terms, keeping the letters `keep` accepts (and summing the others).
fn contract(a: Term, b: Term, keep: &dyn Fn(char) -> bool) -> Term {
    let (la, lb) = (a.letters.clone(), b.letters.clone());
    let a = a.sum_out(|c| keep(c) || lb.contains(&c));
    let b = b.sum_out(|c| keep(c) || la.contains(&c));
    let shared: Vec<char> = a
        .letters
        .iter()
        .copied()
        .filter(|c| b.letters.contains(c))
        .collect();
    let batch: Vec<char> = shared.iter().copied().filter(|&c| keep(c)).collect();
    let inner: Vec<char> = shared.iter().copied().filter(|&c| !keep(c)).collect();
    let left: Vec<char> = a
        .letters
        .iter()
        .copied()
        .filter(|c| !shared.contains(c))
        .collect();
    let right: Vec<char> = b
        .letters
        .iter()
        .copied()
        .filter(|c| !shared.contains(c))
        .collect();
    // Shared axes of size 1 on one side broadcast to the other.
    let mut sizes: HashMap<char, usize> = HashMap::new();
    for t in [&a, &b] {
        for (&c, &s) in t.letters.iter().zip(t.t.shape()) {
            let e = sizes.entry(c).or_insert(s);
            *e = (*e).max(s);
        }
    }
    let size = |c: &char| sizes[c];
    let a = a.arrange(&[&batch[..], &left, &inner].concat());
    let b = b.arrange(&[&batch[..], &inner, &right].concat());
    let full = |t: &Term| t.t.expand(&t.letters.iter().map(size).collect::<Vec<_>>());
    let prod = |s: &[char]| s.iter().map(size).product::<usize>();
    let (nb, nl, ni, nr) = (prod(&batch), prod(&left), prod(&inner), prod(&right));
    let (a, b) = (full(&a), full(&b));
    // A product of rows by columns that are both alone would leave a GPU idle.
    let dots = (nl == 1 && nr == 1 && ni > 1).then(|| paired::dot(&a, &b, ni)).flatten();
    let y = dots.unwrap_or_else(|| {
        let b = b.reshape(&[nb, ni, nr]);
        a.reshape(&[nb, nl, ni]).matmul(&b)
    });
    let letters = [batch, left, right].concat();
    let shape: Vec<usize> = letters.iter().map(size).collect();
    Term {
        t: y.reshape(&shape),
        letters,
    }
}

impl Tensor {
    /// Einstein summation, as `torch.einsum` and ONNX `Einsum`: `"bij,bjk->bik"`. Without `->` the
    /// output has the letters that appear once, in alphabetical order. `...` stands for the axes
    /// the letters leave, broadcast between operands as in NumPy. A letter repeated within an
    /// operand takes its diagonal. Operands contract left to right, a pair at a time, with one
    /// batched matrix product each.
    pub fn einsum(equation: &str, operands: &[&Tensor]) -> Tensor {
        let eq: String = equation.chars().filter(|c| !c.is_whitespace()).collect();
        let (lhs, rhs) = match eq.split_once("->") {
            Some((l, r)) => (l, Some(r)),
            None => (eq.as_str(), None),
        };
        let terms: Vec<&str> = lhs.split(',').collect();
        assert_eq!(
            terms.len(),
            operands.len(),
            "einsum {equation:?} of {} operands",
            operands.len()
        );
        // `...` becomes letters of their own, right-aligned across operands.
        let dots =
            |t: &str, rank: usize| rank as isize - t.replace("...", "").chars().count() as isize;
        let widest = terms
            .iter()
            .zip(operands)
            .map(|(t, x)| dots(t, x.rank()).max(0) as usize)
            .max()
            .unwrap_or(0);
        let ellipsis: Vec<char> = (0..widest)
            .map(|i| char::from_u32(0xE000 + i as u32).unwrap())
            .collect();
        let expand = |t: &str, k: usize| -> Vec<char> {
            match t.split_once("...") {
                Some((a, b)) => a
                    .chars()
                    .chain(ellipsis[widest - k..].iter().copied())
                    .chain(b.chars())
                    .collect(),
                None => t.chars().collect(),
            }
        };
        let mut letters: Vec<Vec<char>> = Vec::new();
        for (t, x) in terms.iter().zip(operands) {
            let l = expand(t, dots(t, x.rank()).max(0) as usize);
            assert_eq!(l.len(), x.rank(), "einsum term {t:?} for {:?}", x.shape());
            letters.push(l);
        }
        let out: Vec<char> = match rhs {
            Some(r) => expand(r, widest),
            None => {
                let all: Vec<char> = letters.concat();
                let mut once: Vec<char> = all
                    .iter()
                    .copied()
                    .filter(|c| {
                        !ellipsis.contains(c) && all.iter().filter(|d| *d == c).count() == 1
                    })
                    .collect();
                once.sort();
                [ellipsis.clone(), once].concat()
            }
        };
        let wide = operands.iter().any(|x| x.float_lane() == DType::F64);
        let lane = if wide { DType::F64 } else { DType::F32 };
        let float = operands
            .iter()
            .map(|x| if wide { lane } else { x.dtype() })
            .find(|d| d.is_float())
            .unwrap_or(DType::F32);
        let mut pending: Vec<Term> = operands
            .iter()
            .zip(letters)
            .map(|(x, letters)| {
                Term {
                    t: x.to_dtype(lane),
                    letters,
                }
                .diagonals()
            })
            .collect();
        pending.reverse();
        let mut acc = pending.pop().unwrap();
        // Letters that only one operand has and the output lacks are summed at once.
        let needed = |c: char, rest: &[Term]| {
            out.contains(&c) || rest.iter().any(|t| t.letters.contains(&c))
        };
        acc = acc.sum_out(|c| needed(c, &pending));
        while let Some(next) = pending.pop() {
            acc = contract(acc, next, &|c| needed(c, &pending));
        }
        let acc = acc.sum_out(|c| out.contains(&c));
        assert!(
            out.iter().all(|c| acc.letters.contains(c)),
            "einsum {equation:?}: output letter missing from the operands"
        );
        acc.arrange(&out).t.to_dtype(float)
    }
}
