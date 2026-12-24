//! Every [`forja_metrics::Statistic`] is a [`Metric`] of a training, and the ready-made outputs give
//! them their inputs.

use crate::{
    Adaptor, ClassificationOutput, Context, Metric, MultiLabelClassificationOutput, Reading,
    RegressionOutput, SequenceOutput,
};
use forja::Tensor;
use forja_metrics::{ClassInput, Logits, Pair, Statistic, Tokens};

impl<S: Statistic> Metric for S {
    type Input = S::Input;
    fn name(&self) -> String {
        self.label()
    }
    fn unit(&self) -> Option<String> {
        self.unit_label().map(String::from)
    }
    fn higher_is_better(&self) -> bool {
        self.bigger_is_better()
    }
    fn measure(&self, input: S::Input, _: &Context) -> Vec<Tensor> {
        self.reduce(input)
    }
    fn update(&mut self, values: &[Tensor], _: &Context) -> Option<Reading> {
        let (value, weight) = self.add(values);
        value.map(|value| Reading { value, weight })
    }
    fn value(&self) -> Option<f64> {
        self.result()
    }
    fn running(&self) -> Option<f64> {
        if self.slow() { None } else { self.result() }
    }
    fn reset(&mut self) {
        self.clear();
    }
    fn state(&self) -> Vec<f64> {
        self.save()
    }
    fn load_state(&mut self, state: &[f64]) {
        self.restore(state);
    }
}

/// The softmax of the classes, or the sigmoid of a single column.
fn probabilities(logits: &Tensor) -> Tensor {
    if logits.shape().last() == Some(&1) {
        logits.sigmoid()
    } else {
        logits.softmax(-1)
    }
}

/// Probabilities and class indices, for precision, recall, F-beta, AUROC and the like.
impl Adaptor<ClassInput> for ClassificationOutput {
    fn adapt(&self) -> ClassInput {
        ClassInput {
            scores: probabilities(&self.logits),
            targets: self.targets.clone(),
        }
    }
}

impl Adaptor<ClassInput> for SequenceOutput {
    fn adapt(&self) -> ClassInput {
        ClassInput {
            scores: probabilities(&self.logits),
            targets: self.targets.clone(),
        }
    }
}

/// The sigmoid of each label.
impl Adaptor<ClassInput> for MultiLabelClassificationOutput {
    fn adapt(&self) -> ClassInput {
        ClassInput {
            scores: self.logits.sigmoid(),
            targets: self.targets.clone(),
        }
    }
}

/// For perplexity.
impl Adaptor<Logits> for SequenceOutput {
    fn adapt(&self) -> Logits {
        Logits {
            logits: self.logits.clone(),
            targets: self.targets.clone(),
        }
    }
}

/// For WER, CER, BLEU and ROUGE: the predictions of the output, or else the highest logits.
impl Adaptor<Tokens> for SequenceOutput {
    fn adapt(&self) -> Tokens {
        let predictions = self.predictions.clone();
        let predictions = predictions.unwrap_or_else(|| {
            let best = self.logits.argmax_axis(-1);
            best.reshape(self.targets.shape())
        });
        Tokens {
            predictions,
            targets: self.targets.clone(),
        }
    }
}

/// For MAE, MSE, R² and the image metrics.
impl Adaptor<Pair> for RegressionOutput {
    fn adapt(&self) -> Pair {
        Pair::new(self.output.clone(), self.targets.clone())
    }
}
