//! Classic machine learning (`ai.onnx.ml`), without strings.

use super::*;

pub fn run(c: &Call) -> Out {
    if c.op == "TfIdfVectorizer" {
        return tf_idf(c);
    }
    if c.op == "ImageScaler" {
        // Removed from ONNX in version 10; old exporters still write it.
        let t = c.t(0)?;
        let bias = c.floats("bias").unwrap_or(vec![0.0; t.shape()[1]]);
        let bias = Tensor::from_vec(bias.clone(), &[bias.len()], c.dev);
        return one(&(t * c.float("scale", 1.0)) + &channels(&bias, t.rank()));
    }
    let Some(op) = c.op.strip_prefix("ai.onnx.ml.") else {
        return Ok(None);
    };
    // One value for all the features, or one each.
    let row = |name: &str, default: f32| {
        let v = c.floats(name).unwrap_or(vec![default]);
        let len = v.len();
        Tensor::from_vec(v, &[len], c.dev)
    };
    match op {
        "ArrayFeatureExtractor" => {
            let t = c.t(0)?;
            let t = if t.rank() == 1 {
                t.reshape(&[1, t.len()])
            } else {
                t.clone()
            };
            let size = t.shape()[t.rank() - 1];
            let idx = index::from_start(&c.arg(1)?.ints(), size);
            one(t.index_select(-1, &idx))
        }
        "Binarizer" => {
            let t = c.t(0)?;
            let above = t.gt(&c.full(c.float("threshold", 0.0), &[]));
            one(above.to_dtype(t.dtype()))
        }
        "Scaler" => {
            let x = c.t(0)?.to_dtype(DType::F32);
            one(&(&x - &row("offset", 0.0)) * &row("scale", 1.0))
        }
        "Imputer" => {
            let t = c.t(0)?;
            if let Some(v) = c.ints("imputed_value_int64s") {
                let len = v.len();
                let v = Val::from_ints(v, &[len], DType::I64, c.dev).t;
                let old = c.int("replaced_value_int64", 0) as i32;
                let old = Tensor::from_i32(vec![old], &[], c.dev);
                return one(Tensor::where_(&t.eq(&old), &v, t));
            }
            let old = c.float("replaced_value_float", 0.0);
            let missing = if old.is_nan() {
                t.ne(t)
            } else {
                t.eq(&c.full(old, &[]))
            };
            one(Tensor::where_(
                &missing,
                &row("imputed_value_floats", 0.0),
                t,
            ))
        }
        "Normalizer" => {
            let t = c.t(0)?.to_dtype(DType::F32);
            let size = match c.str("norm", "MAX").as_str() {
                "L1" => t.abs().sum_axis(-1),
                "L2" => t.square().sum_axis(-1).sqrt(),
                _ => t.max_axis(-1),
            };
            // A row of zeros stays as it is.
            let size = size.masked_fill(&size.eq(&c.full(0.0, &[])), 1.0);
            one(&t / &size)
        }
        "OneHotEncoder" => {
            let t = c.arg(0)?;
            let cats = c
                .ints("cats_int64s")
                .ok_or_else(|| c.fail("categories that are strings are not supported"))?;
            let v = t.ints();
            if c.int("zeros", 1) == 0
                && let Some(x) = v.iter().find(|x| !cats.contains(x))
            {
                return Err(c.fail(format!("{x} is not a category")));
            }
            let hot = |x: i64| cats.iter().map(move |&k| (k == x) as u8 as f32);
            let hot = v.into_iter().flat_map(hot).collect();
            let shape = [t.t.shape(), &[cats.len()]].concat();
            one(Tensor::from_vec(hot, &shape, c.dev))
        }
        "LinearRegressor" => {
            let x = c.t(0)?.to_dtype(DType::F32);
            let targets = c.int("targets", 1) as usize;
            let w = c.floats("coefficients").unwrap_or_default();
            let shape = [targets, w.len() / targets.max(1)];
            let y = x.matmul_t(&Tensor::from_vec(w, &shape, c.dev));
            one(post_transform(c, &(&y + &row("intercepts", 0.0)))?)
        }
        "SVMRegressor" => {
            let y = support_vectors(c, &c.t(0)?.to_dtype(DType::F32))?;
            let y = &y
                + c.floats("rho")
                    .and_then(|r| r.first().copied())
                    .unwrap_or(0.0);
            if c.int("one_class", 0) == 1 {
                let inside = y.gt(&c.full(0.0, &[])).to_dtype(DType::F32);
                return one(&(&inside * 2.0) - 1.0);
            }
            one(post_transform(c, &y)?)
        }
        "TreeEnsemble" => trees(c),
        _ => Ok(None),
    }
}

/// The scores as `post_transform` wants them.
fn post_transform(c: &Call, y: &Tensor) -> Result<Tensor> {
    let named = c.str("post_transform", "");
    // Text in the old operators, a number in `TreeEnsemble`.
    Ok(match (named.as_str(), c.int("post_transform", 0)) {
        ("" | "NONE", 0) => y.clone(),
        ("SOFTMAX", _) | (_, 1) => y.softmax(-1),
        ("LOGISTIC", _) | (_, 2) => y.sigmoid(),
        (name, k) => return Err(c.fail(format!("post_transform {name}{k} is not supported"))),
    })
}

/// Sum of the kernel of every row of `x` with the support vectors: `[rows, 1]`.
fn support_vectors(c: &Call, x: &Tensor) -> Result<Tensor> {
    let w = c.floats("coefficients").unwrap_or_default();
    let n = c.int("n_supports", 0) as usize;
    if n == 0 {
        let shape = [1, w.len()];
        return Ok(x.matmul_t(&Tensor::from_vec(w, &shape, c.dev)));
    }
    let v = c.floats("support_vectors").unwrap_or_default();
    let shape = [n, v.len() / n];
    let v = Tensor::from_vec(v, &shape, c.dev);
    let p = c.floats("kernel_params").unwrap_or_default();
    let param = |i: usize| p.get(i).copied().unwrap_or(0.0);
    let dot = x.matmul_t(&v);
    let affine = || &(&dot * param(0)) + param(1);
    let k = match c.str("kernel_type", "LINEAR").as_str() {
        "LINEAR" => dot,
        "POLY" => affine().powf(param(2)),
        "SIGMOID" => affine().tanh(),
        "RBF" => {
            // |x - v|^2 for every pair.
            let (xs, vs) = (x.square().sum_axis(1), v.square().sum_axis(1));
            let d = &(&xs + &vs.transpose(0, 1)) - &(&dot * 2.0);
            (&d.relu() * -param(0)).exp()
        }
        other => return Err(c.fail(format!("kernel {other} is not supported"))),
    };
    Ok(k.matmul(&Tensor::from_vec(w, &[n, 1], c.dev)))
}

/// Decision trees, walked on the host.
fn trees(c: &Call) -> Out {
    let x = c.t(0)?;
    let &[rows, features] = x.shape() else {
        return Err(c.fail("a matrix is expected"));
    };
    let list = |name: &str| {
        c.ints(name)
            .ok_or_else(|| c.fail(format!("missing {name}")))
    };
    let table = |name: &str| match c.attrs.get(name) {
        Some(Attr::Tensor(t)) => Ok(t.clone()),
        _ => Err(c.fail(format!("missing {name}"))),
    };
    let splits = table("nodes_splits")?.floats();
    let modes = table("nodes_modes")?.ints();
    let weights = table("leaf_weights")?.floats();
    let feature = list("nodes_featureids")?;
    let (yes, no) = (list("nodes_truenodeids")?, list("nodes_falsenodeids")?);
    let (yes_leaf, no_leaf) = (list("nodes_trueleafs")?, list("nodes_falseleafs")?);
    let targets = list("leaf_targetids")?;
    let roots = list("tree_roots")?;
    let nan_yes = c
        .ints("nodes_missing_value_tracks_true")
        .unwrap_or(vec![0; modes.len()]);
    let members = table("membership_values").map_or(Vec::new(), |t| t.floats());
    // The sets follow the order in which the trees are walked, true branches first.
    let mut sets: Vec<&[f32]> = vec![&[]; modes.len()];
    let mut left = members.split(|x| x.is_nan());
    let mut pending: Vec<(usize, bool)> =
        roots.iter().rev().map(|&r| (r as usize, false)).collect();
    let lone = |i: usize| yes_leaf[i] == 1 && no_leaf[i] == 1 && yes[i] == no[i];
    while let Some((i, leaf)) = pending.pop() {
        if leaf || lone(i) {
            continue;
        }
        if modes[i] == 6 {
            sets[i] = left.next().unwrap_or_default();
        }
        pending.push((no[i] as usize, no_leaf[i] == 1));
        pending.push((yes[i] as usize, yes_leaf[i] == 1));
    }
    let n = c.int("n_targets", 1) as usize;
    let how = c.int("aggregate_function", 1);
    let start = match how {
        2 => f32::MAX,
        3 => f32::MIN,
        _ => 0.0,
    };
    let mut out = vec![start; rows * n];
    let x = x.to_vec();
    for (x, out) in x.chunks_exact(features.max(1)).zip(out.chunks_exact_mut(n)) {
        for &root in &roots {
            let (mut i, mut leaf) = (root as usize, false);
            while !leaf {
                let (v, s) = (x[feature[i] as usize], splits[i]);
                let go = match modes[i] {
                    _ if v.is_nan() => nan_yes[i] == 1,
                    0 => v <= s,
                    1 => v < s,
                    2 => v >= s,
                    3 => v > s,
                    4 => v == s,
                    5 => v != s,
                    _ => sets[i].contains(&v),
                };
                (i, leaf) = if go {
                    (yes[i] as usize, yes_leaf[i] == 1)
                } else {
                    (no[i] as usize, no_leaf[i] == 1)
                };
            }
            let (w, y) = (weights[i], &mut out[targets[i] as usize]);
            *y = match how {
                0 => *y + w / roots.len() as f32,
                1 => *y + w,
                2 => y.min(w),
                _ => y.max(w),
            };
        }
    }
    let y = Tensor::from_vec(out, &[rows, n], c.dev);
    one(post_transform(c, &y)?)
}

/// Counts of the n-grams in `pool_int64s`, also of elements that are not neighbours.
fn tf_idf(c: &Call) -> Out {
    let t = c.arg(0)?;
    let pool = c
        .ints("pool_int64s")
        .ok_or_else(|| c.fail("n-grams of strings are not supported"))?;
    let starts = usizes(&c.ints("ngram_counts").unwrap_or_default());
    let places = usizes(&c.ints("ngram_indexes").unwrap_or_default());
    let (least, most) = (
        c.int("min_gram_length", 1) as usize,
        c.int("max_gram_length", 1) as usize,
    );
    let skips = c.int("max_skip_count", 0) as usize;
    let width = places.iter().max().map_or(0, |m| m + 1);
    // Every n-gram with its length, in the order of `ngram_indexes`.
    let mut grams: Vec<&[i64]> = Vec::new();
    for (i, &start) in starts.iter().enumerate() {
        let end = starts.get(i + 1).copied().unwrap_or(pool.len());
        grams.extend(pool[start..end].chunks_exact(i + 1));
    }
    let (rows, len) = match *t.t.shape() {
        [] => (1, 1),
        [len] => (1, len),
        [rows, len] => (rows, len),
        _ => return Err(c.fail("a vector or a matrix is expected")),
    };
    let x = t.ints();
    let mode = c.str("mode", "TF");
    let weights = c.floats("weights").unwrap_or(vec![1.0; grams.len()]);
    let mut out = vec![0.0f32; rows * width];
    for r in 0..rows {
        let x = &x[r * len..(r + 1) * len];
        for ((gram, &place), &w) in grams.iter().zip(&places).zip(&weights) {
            let n = gram.len();
            if n < least || n > most {
                continue;
            }
            // Single elements have no gaps to vary.
            let steps = 1..=if n == 1 { 1 } else { skips + 1 };
            let count = steps
                .map(|step| {
                    let last = len.saturating_sub((n - 1) * step);
                    let here = |&at: &usize| (0..n).all(|k| x[at + k * step] == gram[k]);
                    (0..last).filter(here).count()
                })
                .sum::<usize>() as f32;
            out[r * width + place] = match mode.as_str() {
                "TF" => count,
                "IDF" => count.min(1.0) * w,
                _ => count * w,
            };
        }
    }
    let shape = [rows, width];
    let shape = if t.t.rank() == 2 {
        &shape[..]
    } else {
        &shape[1..]
    };
    one(Tensor::from_vec(out, shape, c.dev))
}
