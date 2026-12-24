//! The cases of tests/losses.rs, which the browser check (examples/web) also runs.

use forja::loss::{self, CrossEntropy, Ctc, Reduction, Rnnt};
use forja::{Device, Tensor};
// For examples/embedded, which has no prelude with it.
use std::vec::Vec;

const NONE: Reduction = Reduction::None;
const MEAN: Reduction = Reduction::Mean;
const SUM: Reduction = Reduction::Sum;

fn ints(n: usize, shape: &[usize], dev: &Device, f: impl Fn(i32) -> i32) -> Tensor {
    Tensor::from_i32((0..n as i32).map(f).collect(), shape, dev)
}

/// `torch.arange(20) * 3 % 5 < 2`, as 1 and -1.
fn signs(shape: &[usize], dev: &Device) -> Tensor {
    ints(shape.iter().product(), shape, dev, |i| {
        (i * 3 % 5 < 2) as i32 * 2 - 1
    })
}

/// `torch.arange(7) * 5 % 4`.
fn classes(x: &Tensor) -> Tensor {
    ints(7, &[7], x.device(), |i| i * 5 % 4)
}

/// The same with one of every three ignored.
fn skipping(x: &Tensor) -> Tensor {
    ints(7, &[7], x.device(), |i| {
        if i % 3 == 1 { -100 } else { i * 5 % 4 }
    })
}

fn image(x: &Tensor) -> Tensor {
    ints(12, &[2, 3, 2], x.device(), |i| i * 5 % 4)
}

fn options(reduction: Reduction) -> CrossEntropy {
    CrossEntropy {
        reduction,
        ..Default::default()
    }
}

fn all(weight: &Tensor, reduction: Reduction) -> CrossEntropy {
    CrossEntropy {
        weight: Some(weight.clone()),
        smoothing: 0.25,
        ignore: vec![-100],
        reduction,
    }
}

const CTC_LABELS: [&[u32]; 5] = [&[1, 2, 2, 4], &[3, 3, 3], &[], &[4], &[1, 2, 3, 1, 2]];
const RNNT_LABELS: [&[u32]; 4] = [&[1, 2, 2], &[3], &[], &[4, 4, 1]];

/// The labels one class lower, which leaves the last one for the blank.
fn lower(labels: &[&[u32]]) -> Vec<Vec<u32>> {
    labels
        .iter()
        .map(|row| row.iter().map(|l| l - 1).collect())
        .collect()
}

/// A loss over alignments with its arguments, to run in both ways.
pub enum Alignments {
    Ctc(Ctc, Tensor, [usize; 5], Vec<Vec<u32>>),
    Rnnt(Rnnt, Tensor, Vec<Vec<u32>>),
}

impl Alignments {
    pub fn of(name: &str, x: &Tensor) -> Option<Alignments> {
        let (family, kind) = name.split_once('_').unwrap_or((name, ""));
        let reduction = match kind {
            "mean" => MEAN,
            "sum" => SUM,
            _ => NONE,
        };
        let blank = if kind == "blank" { 4 } else { 0 };
        let labels = |all: &[&[u32]]| match blank {
            0 => all.iter().map(|row| row.to_vec()).collect(),
            _ => lower(all),
        };
        let raw = kind == "raw";
        match family {
            "ctc" => {
                let short = kind == "infinite";
                let options = Ctc {
                    blank,
                    zero_infinity: short,
                    reduction,
                };
                let lengths = if short {
                    [9, 4, 6, 0, 7]
                } else {
                    [9, 5, 6, 1, 7]
                };
                let x = if raw { x.clone() } else { x.log_softmax(2) };
                Some(Alignments::Ctc(options, x, lengths, labels(&CTC_LABELS)))
            }
            "rnnt" => {
                let options = Rnnt {
                    blank,
                    log_probs: raw,
                    reduction,
                };
                Some(Alignments::Rnnt(options, x.clone(), labels(&RNNT_LABELS)))
            }
            _ => None,
        }
    }
    pub fn run(&self) -> Tensor {
        match self {
            Alignments::Ctc(o, x, lengths, labels) => o.forward(x, lengths, labels),
            Alignments::Rnnt(o, x, labels) => o.forward(x, &[5, 2, 4, 1], labels),
        }
    }
    pub async fn run_async(&self) -> Tensor {
        match self {
            Alignments::Ctc(o, x, lengths, labels) => o.forward_async(x, lengths, labels).await,
            Alignments::Rnnt(o, x, labels) => o.forward_async(x, &[5, 2, 4, 1], labels).await,
        }
    }
}

fn aligned(name: &str, x: &[Tensor]) -> Tensor {
    Alignments::of(name, &x[0]).unwrap().run()
}

pub type Case = (&'static str, fn(&[Tensor]) -> Tensor);

pub const CASES: &[Case] = &[
    ("l1", |x| loss::lp(&x[0], &x[1], 1.0, NONE)),
    ("mse", |x| loss::mse(&x[0], &x[1], NONE)),
    ("mse_mean", |x| x[0].mse(&x[1])),
    ("mse_sum", |x| loss::mse(&x[0], &x[1], SUM)),
    ("l3", |x| loss::lp(&x[0], &x[1], 3.0, NONE)),
    ("l1_5", |x| loss::lp(&x[0], &x[1], 1.5, NONE)),
    ("huber", |x| loss::huber(&x[0], &x[1], 0.75, NONE)),
    ("smooth_l1", |x| loss::smooth_l1(&x[0], &x[1], 0.5, NONE)),
    ("smooth_l1_zero", |x| {
        loss::smooth_l1(&x[0], &x[1], 0.0, NONE)
    }),
    ("gaussian_nll", |x| {
        loss::gaussian_nll(&x[0], &x[1], &x[2], false, 0.0625, NONE)
    }),
    ("gaussian_nll_full", |x| {
        loss::gaussian_nll(&x[0], &x[1], &x[2], true, 0.0625, MEAN)
    }),
    ("poisson_nll", |x| {
        loss::poisson_nll(&x[0], &x[1], true, false, 1e-8, NONE)
    }),
    ("poisson_nll_full", |x| {
        loss::poisson_nll(&x[0], &x[1].detach(), true, true, 1e-8, NONE)
    }),
    ("poisson_nll_rate", |x| {
        loss::poisson_nll(&x[0], &x[1], false, false, 0.125, NONE)
    }),
    ("bce", |x| loss::bce(&x[0], &x[1], None, NONE)),
    ("bce_weight", |x| {
        loss::bce(&x[0], &x[1], Some(&x[2].detach()), MEAN)
    }),
    ("bce_logits", |x| {
        loss::bce_with_logits(&x[0], &x[1], None, None, NONE)
    }),
    ("bce_logits_weights", |x| {
        let (w, pos) = (x[2].detach(), x[3].detach());
        loss::bce_with_logits(&x[0], &x[1], Some(&w), Some(&pos), NONE)
    }),
    ("bce_smooth", |x| {
        let y = loss::smooth_labels(&x[1], 0.25, 2);
        loss::bce_with_logits(&x[0], &y, None, None, MEAN)
    }),
    ("kl_div", |x| {
        loss::kl_div(&x[0].log_softmax(1), &x[1].softmax(1), false, NONE)
    }),
    ("kl_div_zeros", |x| {
        let log_p = x[0].log_softmax(1);
        loss::kl_div(&log_p, &x[1].detach(), false, Reduction::BatchMean)
    }),
    ("kl_div_log", |x| {
        loss::kl_div(&x[0].log_softmax(1), &x[1].log_softmax(1), true, NONE)
    }),
    ("ce", |x| options(NONE).forward(&x[0], &classes(&x[0]))),
    ("ce_mean", |x| options(MEAN).forward(&x[0], &classes(&x[0]))),
    ("ce_weight", |x| {
        let weight = Some(x[1].clone());
        CrossEntropy {
            weight,
            ..Default::default()
        }
        .forward(&x[0], &classes(&x[0]))
    }),
    ("ce_smooth", |x| {
        CrossEntropy {
            smoothing: 0.25,
            ..options(NONE)
        }
        .forward(&x[0], &classes(&x[0]))
    }),
    ("ce_ignore", |x| {
        CrossEntropy {
            ignore: vec![7, -100],
            ..options(MEAN)
        }
        .forward(&x[0], &skipping(&x[0]))
    }),
    ("ce_ignore_class", |x| {
        CrossEntropy {
            ignore: vec![1],
            ..options(NONE)
        }
        .forward(&x[0], &classes(&x[0]))
    }),
    ("ce_all", |x| {
        all(&x[1], MEAN).forward(&x[0], &skipping(&x[0]))
    }),
    ("ce_all_none", |x| {
        all(&x[1], NONE).forward(&x[0], &skipping(&x[0]))
    }),
    ("ce_image", |x| {
        all(&x[1], MEAN).forward(&x[0], &image(&x[0]))
    }),
    ("ce_image_none", |x| {
        let weight = Some(x[1].clone());
        CrossEntropy {
            weight,
            ..options(NONE)
        }
        .forward(&x[0], &image(&x[0]))
    }),
    ("nll", |x| options(SUM).nll(&x[0], &classes(&x[0]))),
    ("ce_soft", |x| {
        options(NONE).forward_soft(&x[0], &x[1].softmax(1))
    }),
    ("ce_soft_all", |x| {
        let options = CrossEntropy {
            ignore: vec![],
            ..all(&x[2], MEAN)
        };
        options.forward_soft(&x[0], &x[1].softmax(1))
    }),
    ("ce_soft_image", |x| {
        options(MEAN).forward_soft(&x[0], &x[1].softmax(1))
    }),
    ("hinge_embedding", |x| {
        loss::hinge_embedding(&x[0], &signs(&[4, 5], x[0].device()), 0.75, NONE)
    }),
    ("margin_ranking", |x| {
        loss::margin_ranking(&x[0], &x[1], &signs(&[4, 5], x[0].device()), 0.25, NONE)
    }),
    ("soft_margin", |x| {
        loss::soft_margin(&x[0], &signs(&[4, 5], x[0].device()), NONE)
    }),
    ("multi_margin", |x| {
        loss::multi_margin(&x[0], &classes(&x[0]), 1, 0.75, None, NONE)
    }),
    ("multi_margin_2", |x| {
        let weight = x[1].detach();
        loss::multi_margin(&x[0], &classes(&x[0]), 2, 1.0, Some(&weight), MEAN)
    }),
    ("triplet", |x| {
        loss::triplet_margin(&x[0], &x[1], &x[2], 1.0, 2.0, false, NONE)
    }),
    ("triplet_1", |x| {
        loss::triplet_margin(&x[0], &x[1], &x[2], 0.5, 1.0, false, NONE)
    }),
    ("triplet_3_swap", |x| {
        loss::triplet_margin(&x[0], &x[1], &x[2], 1.0, 3.0, true, NONE)
    }),
    ("triplet_same", |x| {
        loss::triplet_margin(&x[0], &x[1], &x[2], 1.0, 2.0, false, MEAN)
    }),
    ("cosine", |x| {
        loss::cosine_embedding(&x[0], &x[1], &signs(&[6], x[0].device()), 0.125, NONE)
    }),
    ("gram", |x| loss::gram(&x[0])),
    ("gram_matrix", |x| loss::gram_matrix(&x[0], &x[1], NONE)),
    ("ctc", |x| aligned("ctc", x)),
    ("ctc_mean", |x| aligned("ctc_mean", x)),
    ("ctc_sum", |x| aligned("ctc_sum", x)),
    ("ctc_blank", |x| aligned("ctc_blank", x)),
    ("ctc_infinite", |x| aligned("ctc_infinite", x)),
    ("ctc_raw", |x| aligned("ctc_raw", x)),
    ("rnnt", |x| aligned("rnnt", x)),
    ("rnnt_mean", |x| aligned("rnnt_mean", x)),
    ("rnnt_blank", |x| aligned("rnnt_blank", x)),
    ("rnnt_raw", |x| aligned("rnnt_raw", x)),
];
