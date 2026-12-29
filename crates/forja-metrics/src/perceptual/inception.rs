//! FID (Heusel et al. 2017) as pytorch-fid computes it, with its port of the Inception v3 of
//! TensorFlow.

use super::layers::{Conv, File, max_pool, normalize};
use super::{INCEPTION_V3_FID, Result};
use crate::{Pair, Statistic};
use forja::{Coordinates, DType, Device, Interpolation, PoolOptions, Resize, Tensor, no_grad};
use std::path::Path;

/// The size of the features.
const FEATURES: usize = 2048;

/// A convolution with its batch normalization folded in, which does the same in evaluation.
fn unit(file: &File, name: &str, stride: usize, padding: (usize, usize)) -> Result<Conv> {
    let tensor = |part: &str| file.tensor(&format!("{name}.{part}"));
    let weight = tensor("conv.weight")?;
    let channels = weight.shape()[0];
    let scale = &tensor("bn.weight")? / &(tensor("bn.running_var")? + 0.001).sqrt();
    let bias = &tensor("bn.bias")? - &(&tensor("bn.running_mean")? * &scale);
    let weight = &weight * &scale.reshape(&[channels, 1, 1, 1]);
    Ok(Conv::new(weight, Some(bias), stride, padding))
}

/// Convolutions one after another, with a rectifier after each.
#[derive(Clone)]
struct Chain(Vec<Conv>);

impl Chain {
    fn forward(&self, x: &Tensor) -> Tensor {
        self.0.iter().fold(x.clone(), |x, conv| conv.relu(&x))
    }
}

/// `(name, stride, padding)` of each convolution of a chain.
type Spec = &'static [(&'static str, usize, (usize, usize))];

fn chain(file: &File, block: &str, spec: Spec) -> Result<Chain> {
    let convs = spec
        .iter()
        .map(|&(name, stride, padding)| unit(file, &format!("{block}.{name}"), stride, padding));
    Ok(Chain(convs.collect::<Result<_>>()?))
}

#[derive(Clone, Copy)]
enum Pool {
    Average,
    Max,
}

/// One of the `Mixed_*` blocks: branches side by side, concatenated by channels.
#[derive(Clone)]
enum Block {
    /// A branch of 1x1, two longer ones and pooling before a convolution. In the last two blocks
    /// each longer branch ends in two convolutions side by side.
    Mixed {
        one: Chain,
        middle: Chain,
        long: Chain,
        ends: Option<[(Chain, Chain); 2]>,
        pooled: Chain,
        pool: Pool,
    },
    /// The blocks that halve the size.
    Down { first: Chain, second: Chain },
}

impl Block {
    fn forward(&self, x: &Tensor) -> Tensor {
        match self {
            Block::Down { first, second } => Tensor::cat(
                &[
                    &first.forward(x),
                    &second.forward(x),
                    &max_pool(x, 3, 2, false),
                ],
                1,
            ),
            Block::Mixed {
                one,
                middle,
                long,
                ends,
                pooled,
                pool,
            } => {
                let around = match pool {
                    Pool::Average => {
                        let mut o = PoolOptions::new(&[3, 3]).stride(&[1, 1]).padding(&[1, 1]);
                        o.count_include_pad = false;
                        x.avg_pool(&o)
                    }
                    Pool::Max => {
                        let o = PoolOptions::new(&[3, 3]).stride(&[1, 1]).padding(&[1, 1]);
                        x.max_pool(&o)
                    }
                };
                let (mut middle, mut long) = (middle.forward(x), long.forward(x));
                if let Some([a, b]) = ends {
                    let split = |x: Tensor, (left, right): &(Chain, Chain)| {
                        Tensor::cat(&[&left.forward(&x), &right.forward(&x)], 1)
                    };
                    (middle, long) = (split(middle, a), split(long, b));
                }
                Tensor::cat(
                    &[&one.forward(x), &middle, &long, &pooled.forward(&around)],
                    1,
                )
            }
        }
    }
}

/// The part of the network that gives the 2048 features of FID.
#[derive(Clone)]
pub struct InceptionV3 {
    stem: [Chain; 2],
    blocks: Vec<Block>,
}

const S: (usize, usize) = (0, 0);
const P: (usize, usize) = (1, 1);
const WIDE: (usize, usize) = (0, 3);
const TALL: (usize, usize) = (3, 0);

impl InceptionV3 {
    /// From a file that is already here, that of [`INCEPTION_V3_FID`].
    pub fn from_file(weights: impl AsRef<Path>, device: &Device) -> Result<InceptionV3> {
        let file = &File::open(weights.as_ref(), device)?;
        let root = |spec: Spec| -> Result<Chain> {
            let convs = spec
                .iter()
                .map(|&(name, stride, padding)| unit(file, name, stride, padding));
            Ok(Chain(convs.collect::<Result<_>>()?))
        };
        let stem = [
            root(&[
                ("Conv2d_1a_3x3", 2, S),
                ("Conv2d_2a_3x3", 1, S),
                ("Conv2d_2b_3x3", 1, P),
            ])?,
            root(&[("Conv2d_3b_1x1", 1, S), ("Conv2d_4a_3x3", 1, S)])?,
        ];
        let mut blocks = Vec::new();
        for name in ["Mixed_5b", "Mixed_5c", "Mixed_5d"] {
            blocks.push(Block::Mixed {
                one: chain(file, name, &[("branch1x1", 1, S)])?,
                middle: chain(
                    file,
                    name,
                    &[("branch5x5_1", 1, S), ("branch5x5_2", 1, (2, 2))],
                )?,
                long: chain(
                    file,
                    name,
                    &[
                        ("branch3x3dbl_1", 1, S),
                        ("branch3x3dbl_2", 1, P),
                        ("branch3x3dbl_3", 1, P),
                    ],
                )?,
                ends: None,
                pooled: chain(file, name, &[("branch_pool", 1, S)])?,
                pool: Pool::Average,
            });
        }
        blocks.push(Block::Down {
            first: chain(file, "Mixed_6a", &[("branch3x3", 2, S)])?,
            second: chain(
                file,
                "Mixed_6a",
                &[
                    ("branch3x3dbl_1", 1, S),
                    ("branch3x3dbl_2", 1, P),
                    ("branch3x3dbl_3", 2, S),
                ],
            )?,
        });
        for name in ["Mixed_6b", "Mixed_6c", "Mixed_6d", "Mixed_6e"] {
            blocks.push(Block::Mixed {
                one: chain(file, name, &[("branch1x1", 1, S)])?,
                middle: chain(
                    file,
                    name,
                    &[
                        ("branch7x7_1", 1, S),
                        ("branch7x7_2", 1, WIDE),
                        ("branch7x7_3", 1, TALL),
                    ],
                )?,
                long: chain(
                    file,
                    name,
                    &[
                        ("branch7x7dbl_1", 1, S),
                        ("branch7x7dbl_2", 1, TALL),
                        ("branch7x7dbl_3", 1, WIDE),
                        ("branch7x7dbl_4", 1, TALL),
                        ("branch7x7dbl_5", 1, WIDE),
                    ],
                )?,
                ends: None,
                pooled: chain(file, name, &[("branch_pool", 1, S)])?,
                pool: Pool::Average,
            });
        }
        blocks.push(Block::Down {
            first: chain(
                file,
                "Mixed_7a",
                &[("branch3x3_1", 1, S), ("branch3x3_2", 2, S)],
            )?,
            second: chain(
                file,
                "Mixed_7a",
                &[
                    ("branch7x7x3_1", 1, S),
                    ("branch7x7x3_2", 1, WIDE),
                    ("branch7x7x3_3", 1, TALL),
                    ("branch7x7x3_4", 2, S),
                ],
            )?,
        });
        for (name, pool) in [("Mixed_7b", Pool::Average), ("Mixed_7c", Pool::Max)] {
            let ends = |a: Spec, b: Spec| -> Result<(Chain, Chain)> {
                Ok((chain(file, name, a)?, chain(file, name, b)?))
            };
            blocks.push(Block::Mixed {
                one: chain(file, name, &[("branch1x1", 1, S)])?,
                middle: chain(file, name, &[("branch3x3_1", 1, S)])?,
                long: chain(
                    file,
                    name,
                    &[("branch3x3dbl_1", 1, S), ("branch3x3dbl_2", 1, P)],
                )?,
                ends: Some([
                    ends(
                        &[("branch3x3_2a", 1, (0, 1))],
                        &[("branch3x3_2b", 1, (1, 0))],
                    )?,
                    ends(
                        &[("branch3x3dbl_3a", 1, (0, 1))],
                        &[("branch3x3dbl_3b", 1, (1, 0))],
                    )?,
                ]),
                pooled: chain(file, name, &[("branch_pool", 1, S)])?,
                pool,
            });
        }
        Ok(InceptionV3 { stem, blocks })
    }

    /// The weights from the cache, downloaded if they are not there.
    #[cfg(feature = "download")]
    pub fn download(device: &Device) -> Result<InceptionV3> {
        InceptionV3::from_file(super::fetch(&INCEPTION_V3_FID)?, device)
    }

    /// The file that [`InceptionV3::download`] fetches.
    pub fn weights() -> super::Weights {
        INCEPTION_V3_FID
    }

    /// `[n, 2048]` from images `[n, 3, h, w]` from 0 to 1, resized to 299x299.
    pub fn features(&self, images: &Tensor) -> Tensor {
        let linear = Resize::new(Interpolation::Linear, Coordinates::PytorchHalfPixel);
        let x = images
            .to_dtype(DType::F32)
            .resize(2, 299, None, &linear)
            .resize(3, 299, None, &linear);
        let x = normalize(&x, [0.5; 3], [0.5; 3]);
        let x = max_pool(&self.stem[0].forward(&x), 3, 2, false);
        let x = max_pool(&self.stem[1].forward(&x), 3, 2, false);
        let x = self.blocks.iter().fold(x, |x, block| block.forward(&x));
        let n = x.shape()[0];
        x.reshape(&[n, FEATURES, x.len() / (n * FEATURES)])
            .mean_axis(2)
            .reshape(&[n, FEATURES])
    }
}

/// Count, sum and sum of outer products of the features of one set of images.
#[derive(Clone, Debug)]
struct Moments {
    count: f64,
    sum: Vec<f64>,
    /// `[size, size]`, empty until the first batch.
    outer: Vec<f64>,
}

impl Moments {
    fn new() -> Moments {
        Moments {
            count: 0.0,
            sum: Vec::new(),
            outer: Vec::new(),
        }
    }

    /// Adds `[n, size]` features.
    fn add(&mut self, features: &Tensor) {
        let &[n, size] = features.shape() else {
            panic!("features are [n, size], not {:?}", features.shape())
        };
        if n == 0 {
            return;
        }
        let x = Tensor::from_f64(features.to_vec_f64(), &[n, size], &Device::cpu());
        let outer = x.matmul_transposed(&x, true, false).to_vec_f64();
        if self.outer.is_empty() {
            self.sum = vec![0.0; size];
            self.outer = vec![0.0; size * size];
        }
        assert_eq!(self.sum.len(), size, "the size of the features changed");
        self.count += n as f64;
        for row in x.to_vec_f64().chunks(size) {
            self.sum.iter_mut().zip(row).for_each(|(s, v)| *s += v);
        }
        self.outer.iter_mut().zip(outer).for_each(|(s, v)| *s += v);
    }

    /// Mean and covariance, the latter divided by `count - 1` as `numpy.cov`.
    fn gaussian(&self) -> (Vec<f64>, Vec<f64>) {
        let size = self.sum.len();
        let mean: Vec<f64> = self.sum.iter().map(|s| s / self.count).collect();
        let covariance = (0..size * size)
            .map(|i| {
                let (r, c) = (i / size, i % size);
                (self.outer[i] - self.count * mean[r] * mean[c]) / (self.count - 1.0)
            })
            .collect();
        (mean, covariance)
    }
}

/// The Fréchet distance between the features of generated images (`predictions`) and of real ones
/// (`targets`): lower is better. Both sets need at least two images; a meaningful number needs
/// thousands. Every batch adds to both, or use [`Fid::add_real`] and [`Fid::add_generated`].
#[derive(Clone)]
pub struct Fid {
    network: InceptionV3,
    generated: Moments,
    real: Moments,
}

impl Fid {
    /// Without images yet.
    pub fn new(network: InceptionV3) -> Fid {
        Fid {
            network,
            generated: Moments::new(),
            real: Moments::new(),
        }
    }

    /// With the network from the cache, downloaded if it is not there.
    #[cfg(feature = "download")]
    pub fn download(device: &Device) -> Result<Fid> {
        Ok(Fid::new(InceptionV3::download(device)?))
    }

    /// Adds real images `[n, 3, h, w]`.
    pub fn add_real(&mut self, images: &Tensor) {
        let features = no_grad(|| self.network.features(images));
        self.real.add(&features);
    }

    /// Adds images `[n, 3, h, w]` of the model.
    pub fn add_generated(&mut self, images: &Tensor) {
        let features = no_grad(|| self.network.features(images));
        self.generated.add(&features);
    }

    /// The distance between two sets of features `[n, size]`, from this or any other network.
    pub fn of_features(generated: &Tensor, real: &Tensor) -> f64 {
        let (mut a, mut b) = (Moments::new(), Moments::new());
        a.add(generated);
        b.add(real);
        frechet(&a, &b).unwrap_or(f64::NAN)
    }
}

impl Statistic for Fid {
    type Input = Pair;
    fn label(&self) -> String {
        "FID".into()
    }
    fn bigger_is_better(&self) -> bool {
        false
    }
    fn slow(&self) -> bool {
        true
    }
    fn reduce(&self, input: Pair) -> Vec<Tensor> {
        no_grad(|| {
            vec![
                self.network.features(&input.predictions),
                self.network.features(&input.targets),
            ]
        })
    }
    /// A batch alone has no value: it is too small for the distance to mean anything.
    fn add(&mut self, values: &[Tensor]) -> (Option<f64>, f64) {
        self.generated.add(&values[0]);
        self.real.add(&values[1]);
        (None, values[0].shape()[0] as f64)
    }
    fn result(&self) -> Option<f64> {
        frechet(&self.generated, &self.real)
    }
    fn clear(&mut self) {
        (self.generated, self.real) = (Moments::new(), Moments::new());
    }
    fn save(&self) -> Vec<f64> {
        let mut out = Vec::new();
        for m in [&self.generated, &self.real] {
            out.extend([m.count, m.sum.len() as f64]);
            out.extend(&m.sum);
            // The matrix is symmetric: its upper triangle is enough.
            let size = m.sum.len();
            (0..size).for_each(|r| out.extend(&m.outer[r * size + r..(r + 1) * size]));
        }
        out
    }
    fn restore(&mut self, mut state: &[f64]) {
        self.clear();
        for m in [&mut self.generated, &mut self.real] {
            let [count, size, rest @ ..] = state else {
                return;
            };
            let size = *size as usize;
            let (sum, rest) = rest.split_at(size);
            let (upper, rest) = rest.split_at(size * (size + 1) / 2);
            (m.count, m.sum, m.outer) = (*count, sum.to_vec(), vec![0.0; size * size]);
            let mut values = upper.iter();
            for r in 0..size {
                for c in r..size {
                    let v = *values.next().expect("the triangle");
                    (m.outer[r * size + c], m.outer[c * size + r]) = (v, v);
                }
            }
            state = rest;
        }
    }
}

/// `|m1 - m2|² + tr(C1 + C2 - 2 (C1 C2)^½)`.
fn frechet(a: &Moments, b: &Moments) -> Option<f64> {
    if a.count < 2.0 || b.count < 2.0 {
        return None;
    }
    let size = a.sum.len();
    assert_eq!(size, b.sum.len(), "features of different sizes");
    let ((m1, c1), (m2, c2)) = (a.gaussian(), b.gaussian());
    if c1.iter().chain(&c2).any(|v| !v.is_finite()) {
        return Some(f64::NAN);
    }
    let means: f64 = m1.iter().zip(&m2).map(|(a, b)| (a - b) * (a - b)).sum();
    let trace = |c: &[f64]| (0..size).map(|i| c[i * size + i]).sum::<f64>();
    // With `C1 = L Lᵀ`, the eigenvalues of `C1 C2` are those of `Lᵀ C2 L`, which is symmetric
    // and no larger than the number of images.
    let (factor, rank) = pivoted_cholesky(&c1, size);
    let root = if rank == 0 {
        0.0
    } else {
        let cpu = Device::cpu();
        let l = Tensor::from_f64(factor, &[size, rank], &cpu);
        let c2 = Tensor::from_f64(c2.clone(), &[size, size], &cpu);
        let product = l
            .matmul_transposed(&c2.matmul(&l), true, false)
            .to_vec_f64();
        let values = symmetric_eigenvalues(product, rank);
        values.iter().map(|v| v.max(0.0).sqrt()).sum()
    };
    Some(means + trace(&c1) + trace(&c2) - 2.0 * root)
}

/// `[size, rank]` with `L Lᵀ = a` for a positive semidefinite `a`, stopping where only rounding
/// noise is left.
fn pivoted_cholesky(a: &[f64], size: usize) -> (Vec<f64>, usize) {
    let mut left: Vec<f64> = (0..size).map(|i| a[i * size + i]).collect();
    let largest = left.iter().fold(0.0f64, |m, &v| m.max(v));
    let tolerance = largest * size as f64 * f64::EPSILON;
    let mut columns: Vec<Vec<f64>> = Vec::new();
    while columns.len() < size {
        let (pivot, &value) = left
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .expect("not empty");
        if value <= tolerance {
            break;
        }
        let mut column: Vec<f64> = a[pivot * size..][..size].to_vec();
        for previous in &columns {
            let at = previous[pivot];
            column
                .iter_mut()
                .zip(previous)
                .for_each(|(c, p)| *c -= at * p);
        }
        let scale = value.sqrt().recip();
        column.iter_mut().for_each(|c| *c *= scale);
        left.iter_mut().zip(&column).for_each(|(l, c)| *l -= c * c);
        left[pivot] = 0.0;
        columns.push(column);
    }
    let rank = columns.len();
    let factor = (0..size * rank)
        .map(|i| columns[i % rank][i / rank])
        .collect();
    (factor, rank)
}

/// The eigenvalues of a symmetric `[n, n]` matrix: Householder reflections to a tridiagonal one and
/// then QL iterations with implicit shifts.
fn symmetric_eigenvalues(mut a: Vec<f64>, n: usize) -> Vec<f64> {
    let (mut diagonal, mut off) = (vec![0.0; n], vec![0.0; n]);
    let (mut v, mut p) = (vec![0.0; n], vec![0.0; n]);
    for k in 0..n {
        diagonal[k] = a[k * n + k];
        let below = k + 1;
        if below >= n {
            break;
        }
        // Reflect the column below the diagonal onto its first element.
        v[below..].copy_from_slice(&a[k * n + below..(k + 1) * n]);
        let norm = v[below..].iter().map(|x| x * x).sum::<f64>().sqrt();
        let alpha = if v[below] > 0.0 { -norm } else { norm };
        off[k] = alpha;
        v[below] -= alpha;
        let square = v[below..].iter().map(|x| x * x).sum::<f64>();
        if square == 0.0 {
            continue;
        }
        let beta = 2.0 / square;
        for i in below..n {
            let row = &a[i * n + below..(i + 1) * n];
            p[i] = beta * row.iter().zip(&v[below..]).map(|(a, v)| a * v).sum::<f64>();
        }
        let dot: f64 = p[below..].iter().zip(&v[below..]).map(|(p, v)| p * v).sum();
        for i in below..n {
            p[i] -= 0.5 * beta * dot * v[i];
        }
        for i in below..n {
            let (vi, pi) = (v[i], p[i]);
            let row = &mut a[i * n + below..(i + 1) * n];
            for ((a, &v), &p) in row.iter_mut().zip(&v[below..]).zip(&p[below..]) {
                *a -= vi * p + pi * v;
            }
        }
    }
    // `off[i]` joins `diagonal[i]` and `diagonal[i + 1]`; the last one is 0.
    for l in 0..n {
        for _ in 0..60 {
            let mut m = l;
            while m + 1 < n {
                let size = diagonal[m].abs() + diagonal[m + 1].abs();
                if off[m].abs() <= f64::EPSILON * size {
                    break;
                }
                m += 1;
            }
            if m == l {
                break;
            }
            let g = (diagonal[l + 1] - diagonal[l]) / (2.0 * off[l]);
            let mut g = diagonal[m] - diagonal[l] + off[l] / (g + g.hypot(1.0).copysign(g));
            let (mut sin, mut cos, mut shift) = (1.0, 1.0, 0.0);
            let mut split = false;
            for i in (l..m).rev() {
                let (f, b) = (sin * off[i], cos * off[i]);
                let r = f.hypot(g);
                off[i + 1] = r;
                if r == 0.0 {
                    diagonal[i + 1] -= shift;
                    off[m] = 0.0;
                    split = true;
                    break;
                }
                (sin, cos) = (f / r, g / r);
                let g2 = diagonal[i + 1] - shift;
                let r = (diagonal[i] - g2) * sin + 2.0 * cos * b;
                shift = sin * r;
                diagonal[i + 1] = g2 + shift;
                g = cos * r - b;
            }
            if !split {
                diagonal[l] -= shift;
                off[l] = g;
                off[m] = 0.0;
            }
        }
    }
    diagonal
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn eigenvalues_of_known_matrices() {
        // The second difference matrix has eigenvalues 2 - 2 cos(k pi / (n + 1)).
        let n = 40;
        let a = (0..n * n).map(|i: usize| {
            let (r, c) = (i / n, i % n);
            match r.abs_diff(c) {
                0 => 2.0,
                1 => -1.0,
                _ => 0.0,
            }
        });
        // Mixed by a reflection so that it is no longer tridiagonal; the values stay.
        let v: Vec<f64> = (0..n).map(|i| (i as f64 * 0.7).sin() + 1.5).collect();
        let square: f64 = v.iter().map(|x| x * x).sum();
        let h = (0..n * n).map(|i| {
            let (r, c) = (i / n, i % n);
            f64::from(u8::from(r == c)) - 2.0 * v[r] * v[c] / square
        });
        let cpu = Device::cpu();
        let h = Tensor::from_f64(h.collect(), &[n, n], &cpu);
        let a = Tensor::from_f64(a.collect(), &[n, n], &cpu);
        let mixed = h.matmul(&a).matmul(&h).to_vec_f64();
        let mut got = symmetric_eigenvalues(mixed, n);
        got.sort_by(f64::total_cmp);
        for (k, value) in got.iter().enumerate() {
            let angle = (k + 1) as f64 * std::f64::consts::PI / (n + 1) as f64;
            assert!(
                (value - (2.0 - 2.0 * angle.cos())).abs() < 1e-12,
                "{k}: {value}"
            );
        }
        assert_eq!(symmetric_eigenvalues(vec![3.0], 1), [3.0]);
        assert_eq!(symmetric_eigenvalues(vec![0.0; 9], 3), [0.0; 3]);
    }
}
