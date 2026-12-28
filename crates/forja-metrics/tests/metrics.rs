//! Against scikit-learn, torchmetrics, jiwer, sacrebleu, rouge-score and pytorch-fid, on the CPU
//! and on every other device, in one batch and in several. Fixtures come from
//! scripts/gen_metric_fixtures.py.

mod common;

use common::{close, devices};
use forja::{Device, Tensor, io};
use forja_metrics::perceptual::Fid;
use forja_metrics::*;
use std::collections::HashMap;

struct Fixtures(HashMap<String, Tensor>);

impl Fixtures {
    fn load(dev: &Device) -> Fixtures {
        let all = io::from_bytes(include_bytes!("data/metrics.safetensors"), dev).unwrap();
        Fixtures(all.into_iter().collect())
    }
    fn get(&self, name: &str) -> Tensor {
        self.0
            .get(name)
            .unwrap_or_else(|| panic!("no fixture {name}"))
            .clone()
    }
    fn value(&self, name: &str) -> f64 {
        self.get(name).to_vec_f64()[0]
    }
}

/// The rows of each batch: uneven, one of a single row.
fn pieces(rows: usize) -> Vec<(usize, usize)> {
    let first = 1.min(rows);
    let second = (rows - first) / 3;
    [
        (0, first),
        (first, second),
        (first + second, rows - first - second),
    ]
    .into_iter()
    .filter(|p| p.1 > 0)
    .collect()
}

/// `metric` over the whole input at once and in pieces, where it also stops, saves its state and
/// goes on in another one. All of them must give `want`.
#[track_caller]
fn check<S: Statistic>(
    what: &str,
    metric: S,
    rows: usize,
    batch: impl Fn(usize, usize) -> S::Input,
    want: f64,
    tolerance: f64,
) {
    let near = |got: Option<f64>, how: &str| {
        let got = got.unwrap_or_else(|| panic!("{what} {how}: no value"));
        assert!(
            (got - want).abs() <= tolerance * want.abs().max(1.0),
            "{what} {how}: {got} instead of {want}"
        );
    };
    let mut whole = metric.clone();
    let alone = whole.update(batch(0, rows));
    near(whole.result(), "at once");
    if !metric.slow() {
        near(alone, "as a batch");
    }
    let mut parts = metric.clone();
    for (i, (start, len)) in pieces(rows).into_iter().enumerate() {
        if i == 1 {
            let state = parts.save();
            parts = metric.clone();
            parts.restore(&state);
        }
        parts.update(batch(start, len));
    }
    near(parts.result(), "in batches");
    parts.clear();
    assert_eq!(parts.result(), None, "{what} after clear");
}

#[test]
fn classification() {
    for dev in devices() {
        let fx = Fixtures::load(&dev);
        let d = dev.id();
        let scores = fx.get("multi.scores");
        let inputs = |targets: &str| {
            let (scores, targets) = (scores.clone(), fx.get(targets));
            move |start: usize, len: usize| ClassInput {
                scores: scores.narrow(0, start, len),
                targets: targets.narrow(0, start, len),
            }
        };
        let n = scores.shape()[0];
        let multi = inputs("multi.targets");
        // Precision and friends, in percent.
        macro_rules! of {
            ($metric:expr, $input:expr, $name:expr) => {
                check(
                    &format!("{} on {d}", $name),
                    $metric,
                    n,
                    $input,
                    100.0 * fx.value($name.as_ref()),
                    1e-9,
                )
            };
        }
        for (name, average) in [("macro", Average::Macro), ("micro", Average::Micro)] {
            of!(
                ClassScore::precision().average(average),
                &multi,
                format!("multi.precision.{name}")
            );
            of!(
                ClassScore::recall().average(average),
                &multi,
                format!("multi.recall.{name}")
            );
            of!(
                ClassScore::f1().average(average),
                &multi,
                format!("multi.f1.{name}")
            );
            of!(
                ClassScore::f_beta(2.0).average(average),
                &multi,
                format!("multi.f2.{name}")
            );
            of!(
                Curve::auroc().average(average),
                &multi,
                format!("multi.auroc.{name}")
            );
            of!(
                Curve::auc_pr().average(average),
                &multi,
                format!("multi.ap.{name}")
            );

            let labels = inputs("label.targets");
            let at = Decision::Threshold(0.3);
            let score = |m: ClassScore| m.average(average).decision(at);
            of!(
                score(ClassScore::precision()),
                &labels,
                format!("label.precision.{name}")
            );
            of!(
                score(ClassScore::recall()),
                &labels,
                format!("label.recall.{name}")
            );
            of!(score(ClassScore::f1()), &labels, format!("label.f1.{name}"));
            of!(
                Curve::auroc().average(average),
                &labels,
                format!("label.auroc.{name}")
            );
            of!(
                Curve::auc_pr().average(average),
                &labels,
                format!("label.ap.{name}")
            );
            of!(
                ClassScore::precision().average(average).ignore_index(2),
                &multi,
                format!("ignore.precision.{name}")
            );
        }
        of!(TopKAccuracy::new(1), &multi, "multi.top1");
        of!(TopKAccuracy::new(2), &multi, "multi.top2");
        of!(TopKAccuracy::new(1).ignore_index(2), &multi, "ignore.top1");
        let labels = inputs("label.targets");
        of!(
            ClassScore::hamming().decision(Decision::Threshold(0.3)),
            &labels,
            "label.hamming"
        );

        let value = |name: &str| fx.value(name);
        check(
            &format!("mcc on {d}"),
            Mcc::new(),
            n,
            &multi,
            value("multi.mcc"),
            1e-9,
        );
        check(
            &format!("ignored mcc on {d}"),
            Mcc::new().ignore_index(2),
            n,
            &multi,
            value("ignore.mcc"),
            1e-9,
        );
        check(
            &format!("label mcc on {d}"),
            Mcc::new().threshold(0.3),
            n,
            &labels,
            value("label.mcc"),
            1e-9,
        );

        // A single label: a vector of scores.
        let column = scores.narrow(1, 0, 1).reshape(&[n]);
        let targets = fx.get("binary.targets");
        let binary = |start: usize, len: usize| ClassInput {
            scores: column.narrow(0, start, len),
            targets: targets.narrow(0, start, len),
        };
        of!(ClassScore::precision(), binary, "binary.precision");
        of!(ClassScore::recall(), binary, "binary.recall");
        of!(ClassScore::f1(), binary, "binary.f1");
        of!(Curve::auroc(), binary, "binary.auroc");
        of!(Curve::auc_pr(), binary, "binary.ap");
        check(
            &format!("binary mcc on {d}"),
            Mcc::new(),
            n,
            binary,
            value("binary.mcc"),
            1e-9,
        );
    }
}

#[test]
fn undefined_and_nan() {
    for dev in devices() {
        let pair = |scores: Vec<f32>, targets: Vec<i32>| ClassInput {
            scores: Tensor::from_vec(scores, &[targets.len()], &dev),
            targets: Tensor::from_i32(targets.clone(), &[targets.len()], &dev),
        };
        // Without negatives there is no ROC curve.
        let mut auroc = Curve::auroc();
        assert_eq!(auroc.update(pair(vec![0.2, 0.8], vec![1, 1])), None);
        assert_eq!(auroc.result(), None);
        let mut auroc = Curve::auroc();
        let got = auroc.update(pair(vec![f32::NAN, 0.8, 0.1], vec![1, 0, 1]));
        assert!(got.unwrap().is_nan(), "{}", dev.id());
        // All tied: chance.
        let mut auroc = Curve::auroc();
        assert_eq!(
            auroc.update(pair(vec![0.5; 4], vec![1, 0, 1, 0])),
            Some(50.0)
        );
        // No prediction and no positive: 0, not NaN.
        let mut precision = ClassScore::precision();
        assert_eq!(
            precision.update(pair(vec![0.1, 0.2], vec![0, 0])),
            Some(0.0)
        );

        // Every target ignored.
        let ignored = || ClassInput {
            scores: Tensor::from_vec(vec![0.0, 1.0, 1.0, 0.0], &[2, 2], &dev),
            targets: Tensor::from_i32(vec![-100, -100], &[2], &dev),
        };
        let mut top = TopKAccuracy::new(1).ignore_index(-100);
        assert_eq!((top.update(ignored()), top.result()), (None, None));
        let mut perplexity = Perplexity::new().ignore_index(-100);
        let ClassInput { scores, targets } = ignored();
        let logits = Logits {
            logits: scores,
            targets,
        };
        assert_eq!(perplexity.update(logits), None);
    }
}

#[test]
fn regression_and_perplexity() {
    for dev in devices() {
        let fx = Fixtures::load(&dev);
        let d = dev.id();
        let (p, t) = (fx.get("reg.predictions"), fx.get("reg.targets"));
        let n = p.shape()[0];
        let batch =
            |start: usize, len: usize| Pair::new(p.narrow(0, start, len), t.narrow(0, start, len));
        check(
            &format!("mae on {d}"),
            MeanError::mae(),
            n,
            batch,
            fx.value("reg.mae"),
            1e-6,
        );
        check(
            &format!("mse on {d}"),
            MeanError::mse(),
            n,
            batch,
            fx.value("reg.mse"),
            1e-6,
        );
        // The first batch is a single row, which alone has no R2.
        let mut whole = R2Score::new();
        whole.update(batch(0, n));
        let mut parts = R2Score::new();
        for (start, len) in pieces(n) {
            parts.update(batch(start, len));
        }
        for got in [whole.result().unwrap(), parts.result().unwrap()] {
            assert!((got - fx.value("reg.r2")).abs() < 1e-9, "r2 on {d}: {got}");
        }

        let (logits, targets) = (fx.get("lm.logits"), fx.get("lm.targets"));
        let batch = |start: usize, len: usize| Logits {
            logits: logits.narrow(0, start, len),
            targets: targets.narrow(0, start, len),
        };
        check(
            &format!("perplexity on {d}"),
            Perplexity::new().ignore_index(-100),
            logits.shape()[0],
            batch,
            fx.value("lm.perplexity"),
            1e-5,
        );
    }
}

/// The same words as token ids, padded with `pad`.
fn tokens(sentences: &[String], vocabulary: &[String], pad: i32, dev: &Device) -> Tensor {
    let length = sentences
        .iter()
        .map(|s| s.split_whitespace().count())
        .max()
        .unwrap()
        + 2;
    let ids = sentences.iter().flat_map(|s| {
        let ids = s
            .split_whitespace()
            .map(|w| vocabulary.iter().position(|v| v == w).unwrap() as i32);
        ids.chain(std::iter::repeat(pad)).take(length)
    });
    Tensor::from_i32(ids.collect(), &[sentences.len(), length], dev)
}

#[test]
fn text() {
    let data: serde_json::Value = serde_json::from_str(include_str!("data/text.json")).unwrap();
    let strings = |v: &serde_json::Value| -> Vec<String> {
        let all = v.as_array().unwrap().iter();
        all.map(|s| s.as_str().unwrap().to_string()).collect()
    };
    let (predictions, references) = (strings(&data["predictions"]), strings(&data["references"]));
    let number = |name: &str| data[name].as_f64().unwrap();
    let near = |what: &str, got: f64, want: f64| {
        assert!((got - want).abs() < 1e-9, "{what}: {got} instead of {want}");
    };

    // Texts.
    let mut wer = ErrorRate::wer();
    near(
        "wer",
        wer.add_text(&predictions, &references),
        number("wer"),
    );
    let mut cer = ErrorRate::cer();
    near(
        "cer",
        cer.add_text(&predictions, &references),
        number("cer"),
    );
    near(
        "rouge",
        RougeL::new().add_text(&predictions, &references).unwrap(),
        number("rouge"),
    );
    for (name, smoothing) in [
        ("bleu", Smoothing::None),
        ("bleu_floor", Smoothing::Floor(0.1)),
        ("bleu_exp", Smoothing::Exponential),
    ] {
        let mut bleu = Bleu::default().smoothing(smoothing);
        near(name, bleu.add_text(&predictions, &references), number(name));
        let short = &data["short"];
        let mut bleu = Bleu::default().smoothing(smoothing);
        let got = bleu.add_text(
            &strings(&short["predictions"]),
            &strings(&short["references"]),
        );
        near(&format!("short {name}"), got, short[name].as_f64().unwrap());
    }

    // Token ids, on each device and in batches. Words as tokens: the same rates except CER.
    let mut vocabulary: Vec<String> = references
        .iter()
        .chain(&predictions)
        .flat_map(|s| s.split_whitespace().map(String::from))
        .collect();
    vocabulary.sort();
    vocabulary.dedup();
    for dev in devices() {
        let d = dev.id();
        let p = tokens(&predictions, &vocabulary, -1, &dev);
        let t = tokens(&references, &vocabulary, -1, &dev);
        let n = predictions.len();
        let batch = |start: usize, len: usize| Tokens {
            predictions: p.narrow(0, start, len),
            targets: t.narrow(0, start, len),
        };
        check(
            &format!("wer on {d}"),
            ErrorRate::wer().pad_token(-1),
            n,
            batch,
            number("wer"),
            1e-9,
        );
        check(
            &format!("bleu on {d}"),
            Bleu::default().pad_token(-1),
            n,
            batch,
            number("bleu"),
            1e-9,
        );
        check(
            &format!("rouge on {d}"),
            RougeL::new().pad_token(-1),
            n,
            batch,
            number("rouge"),
            1e-9,
        );
    }
    // Without any reference, the insertions.
    near(
        "no reference",
        ErrorRate::wer().add_text(&["a b"], &[""]),
        200.0,
    );
    near("nothing", ErrorRate::cer().add_text(&[""], &[""]), 0.0);
}

#[test]
fn images() {
    for dev in devices() {
        let fx = Fixtures::load(&dev);
        let d = dev.id();
        let (x, y) = (fx.get("img.x"), fx.get("img.y"));
        let n = x.shape()[0];
        let batch =
            |start: usize, len: usize| Pair::new(x.narrow(0, start, len), y.narrow(0, start, len));
        let mean = |name: &str| fx.get(name).to_vec_f64().iter().sum::<f64>() / n as f64;

        type Measure<'a> = &'a dyn Fn(&Tensor, &Tensor) -> Tensor;
        for (name, measure, tol) in [
            (
                "img.psnr",
                &(|x: &Tensor, y: &Tensor| psnr(x, y, 1.0)) as Measure,
                1e-4,
            ),
            ("img.ssim", &|x: &Tensor, y: &Tensor| ssim(x, y, 1.0), 2e-5),
        ] {
            let leaf = x.detach().requires_grad();
            let value = measure(&leaf, &y);
            close(name, &value, &fx.get(name), tol, tol);
            let grads = value.sum().backward();
            let want = fx.get(&format!("{name}.grad"));
            let scale = want.to_vec().iter().fold(0.0f32, |m, v| m.max(v.abs()));
            let got = grads.get(&leaf).unwrap();
            close(
                &format!("{name} gradient"),
                got,
                &want,
                2e-4 * f64::from(scale),
                0.0,
            );
        }
        check(
            &format!("psnr on {d}"),
            ImageMean::new(Psnr::new(1.0)),
            n,
            batch,
            mean("img.psnr"),
            1e-5,
        );
        check(
            &format!("ssim on {d}"),
            ImageMean::new(Ssim::new(1.0)),
            n,
            batch,
            mean("img.ssim"),
            2e-5,
        );

        let (x, y) = (fx.get("msssim.x"), fx.get("msssim.y"));
        let leaf = x.detach().requires_grad();
        let value = ms_ssim(&leaf, &y, 1.0);
        close("ms-ssim", &value, &fx.get("msssim.value"), 2e-5, 0.0);
        let grads = value.sum().backward();
        let want = fx.get("msssim.grad");
        let scale = want.to_vec().iter().fold(0.0f32, |m, v| m.max(v.abs()));
        close(
            "ms-ssim gradient",
            grads.get(&leaf).unwrap(),
            &want,
            1e-3 * f64::from(scale),
            0.0,
        );

        let (x, y) = (fx.get("dice.x"), fx.get("dice.y"));
        let batch =
            |start: usize, len: usize| Pair::new(x.narrow(0, start, len), y.narrow(0, start, len));
        for (name, dice) in [
            ("dice.background", Dice::new().include_background(true)),
            ("dice.foreground", Dice::new()),
        ] {
            check(
                &format!("{name} on {d}"),
                dice.epsilon(0.0),
                x.shape()[0],
                batch,
                fx.value(name),
                1e-9,
            );
        }
    }
}

#[test]
fn frechet_distance() {
    let fx = Fixtures::load(&Device::cpu());
    for name in ["full", "few"] {
        let get = |part: &str| fx.get(&format!("fid.{name}.{part}"));
        let want = fx.value(&format!("fid.{name}.value"));
        let got = Fid::of_features(&get("a"), &get("b"));
        assert!(
            (got - want).abs() < 1e-8 * want.abs().max(1.0),
            "{name}: {got} instead of {want}"
        );
        let same = Fid::of_features(&get("a"), &get("a"));
        assert!(same.abs() < 1e-8, "{name}: {same} from itself");
    }
    // One image has no covariance.
    let one = Tensor::from_vec(vec![1.0, 2.0], &[1, 2], &Device::cpu());
    assert!(Fid::of_features(&one, &one).is_nan());
}

/// A single column holds the score of the positive class, and its targets are 0 and 1.
#[test]
fn one_column_is_binary() {
    for dev in devices() {
        let input = |columns: bool, ignored: bool| {
            let scores = vec![0.9, 0.2, 0.7, 0.4, 0.8, 0.1];
            let mut targets = vec![1, 0, 1, 1, 0, 0];
            if ignored {
                targets[5] = -100;
            }
            let shape: &[usize] = if columns { &[6, 1] } else { &[6] };
            ClassInput {
                scores: Tensor::from_vec(scores, shape, &dev),
                targets: Tensor::from_i32(targets, &[6], &dev),
            }
        };
        assert_eq!(Curve::auroc().update(input(true, false)), Curve::auroc().update(input(false, false)));
        assert_eq!(Mcc::new().update(input(true, false)), Mcc::new().update(input(false, false)));
        // 2 of the 3 above 0.5 are positive, and 2 of the 3 positives are above it.
        let near = |got: Option<f64>, want: f64| assert!((got.unwrap() - want).abs() < 1e-4, "{}: {got:?}", dev.id());
        near(ClassScore::precision().update(input(true, false)), 200.0 / 3.0);
        near(ClassScore::recall().update(input(true, false)), 200.0 / 3.0);
        near(ClassScore::hamming().ignore_index(-100).update(input(true, true)), 60.0);
    }
}
