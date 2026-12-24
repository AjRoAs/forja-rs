//! The metrics of `forja-metrics` inside a run: what the history holds is what they give over the
//! whole validation set at once. On every device, or those of `FORJA_TEST_DEVICES`.

use forja::nn::{Linear, Module, Param};
use forja::optim::Sgd;
use forja::{Device, Rng, Status, Tensor, loss};
use forja_data::{DataLoader, FromFn};
use forja_train::metrics::{Average, ClassInput, ClassScore, Curve, Mcc, Statistic, TopKAccuracy};
use forja_train::{ClassificationOutput, IterationSpeed, Learner, Split, Step, System, Training};

struct Model(Linear);

impl Module for Model {
    fn forward(&self, x: &Tensor) -> Tensor {
        self.0.forward(x)
    }
    fn params(&self) -> Vec<(String, Param)> {
        self.0.params()
    }
}

impl Step<(Tensor, Tensor)> for Model {
    type Output = ClassificationOutput;
    fn step(&self, (x, targets): (Tensor, Tensor)) -> ClassificationOutput {
        let logits = self.forward(&x);
        let loss = loss::CrossEntropy::default().forward(&logits, &targets);
        ClassificationOutput {
            loss,
            logits,
            targets,
        }
    }
}

fn item(i: usize) -> (Vec<f32>, i32) {
    let mut rng = Rng::new(100 + i as u64);
    let x: Vec<f32> = (0..3).map(|_| rng.normal()).collect();
    let noisy = x[0] + 0.5 * rng.normal();
    let class = i32::from(noisy > 0.0) + i32::from(noisy > 0.7);
    (x, class)
}

fn batch(items: Vec<(Vec<f32>, i32)>, device: &Device) -> (Tensor, Tensor) {
    let n = items.len();
    let targets = items.iter().map(|i| i.1).collect();
    let x = items.into_iter().flat_map(|i| i.0).collect();
    (
        Tensor::from_vec(x, &[n, 3], device),
        Tensor::from_i32(targets, &[n], device),
    )
}

#[test]
fn a_run_reports_the_same_as_the_whole_set() {
    let ids: Vec<String> = match std::env::var("FORJA_TEST_DEVICES") {
        Ok(only) => only.split(',').map(String::from).collect(),
        Err(_) => {
            let usable = Device::list().into_iter();
            let usable = usable.filter(|d| d.status != Status::DetectedOnly);
            usable.map(|d| d.id).collect()
        }
    };
    for id in ids {
        let device = Device::open(&id).unwrap();
        let loader = |items: usize| {
            DataLoader::builder(batch)
                .batch_size(7)
                .device(&device)
                .build(FromFn::new(items, item))
        };
        let model = Model(Linear::new(3, 3, true, &mut Rng::new(0), &device));
        let optimizer = Sgd::new(model.params(), 0.1, 0.0);
        let mut learner = Learner::new(model, optimizer);
        let dir = std::env::temp_dir().join(format!(
            "forja-train-metrics-{}-{}",
            std::process::id(),
            id.replace(':', "-")
        ));
        let report = Training::new(&dir, loader(70), loader(45))
            .epochs(2)
            .metric(ClassScore::precision())
            .metric(ClassScore::f1().average(Average::Micro))
            .metric(TopKAccuracy::new(2))
            .metric(Mcc::new())
            .metric(Curve::auroc())
            .metric(IterationSpeed::new())
            .metric(System::cpu_use())
            .metric(System::host_memory())
            .run(&mut learner)
            .unwrap();

        // The weights after the last epoch, over the whole validation set.
        let (x, targets) = batch((0..45).map(item).collect(), &device);
        let logits = learner.model().forward(&x);
        let input = ClassInput {
            scores: logits.softmax(-1),
            targets,
        };
        fn whole<S: Statistic>(mut metric: S, input: &S::Input) -> (String, f64)
        where
            S::Input: Clone,
        {
            metric.update(input.clone());
            (metric.label(), metric.result().unwrap())
        }
        let want = [
            whole(ClassScore::precision(), &input),
            whole(ClassScore::f1().average(Average::Micro), &input),
            whole(TopKAccuracy::new(2), &input),
            whole(Mcc::new(), &input),
            whole(Curve::auroc(), &input),
        ];
        let history = &report.history;
        for (name, value) in want {
            let got = history.value(&name, &Split::Valid, 2);
            let got = got.unwrap_or_else(|| panic!("no {name} on {id}"));
            assert!((got - value).abs() < 1e-6, "{name} on {id}: {got} {value}");
        }
        assert!(history.value("Iteration speed", &Split::Train, 2).unwrap() > 0.0);
        std::fs::remove_dir_all(dir).unwrap();
    }
}
