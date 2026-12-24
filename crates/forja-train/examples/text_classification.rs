//! Classifies news of AG News in four topics with a small transformer over words.
//!
//! cargo run --release -p forja-train --features tui --example text_classification -- [device]
//!     [epochs] [articles per epoch] [--run DIR]
//!
//! The first time it downloads the articles (11 MB) with curl. The run folder (default
//! `runs/ag_news`) gets logs and checkpoints; the same command continues a run that was stopped.

use forja::nn::{Dropout, Embedding, Linear, Masks, Module, TransformerConfig, TransformerEncoder};
use forja::optim::{AdamW, Schedule};
use forja::{DType, Device, Rng, Tensor, loss, no_grad};
use forja_data::datasets::{self, AG_NEWS_CLASSES, AgNewsItem};
use forja_data::{DataLoader, Dataset, SizeConfig};
use forja_train::{
    Accuracy, ClassificationOutput, KeepBest, KeepLast, Learner, LearningRate, Loss, NoImprovement,
    Split, Start, Step, Training,
};
use std::collections::HashMap;
use std::sync::Arc;

const SIZE: usize = 128;
const WORDS: usize = 64;
const VOCABULARY: usize = 20_000;
const BATCH: usize = 64;
/// Word 0 fills short texts, and 1 stands for the words out of the vocabulary.
const UNKNOWN: i32 = 1;

struct Vocabulary(HashMap<String, i32>);

fn words(text: &str) -> impl Iterator<Item = String> {
    let words = text
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty());
    words.map(str::to_lowercase)
}

impl Vocabulary {
    /// The most frequent words, and in alphabetical order those as frequent.
    fn new(texts: impl Iterator<Item = String>) -> Vocabulary {
        let mut counts: HashMap<String, usize> = HashMap::new();
        texts.for_each(|t| words(&t).for_each(|w| *counts.entry(w).or_default() += 1));
        let mut sorted: Vec<(String, usize)> = counts.into_iter().collect();
        sorted.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let ids = sorted.into_iter().take(VOCABULARY - 2).zip(UNKNOWN + 1..);
        Vocabulary(ids.map(|((word, _), id)| (word, id)).collect())
    }

    fn encode(&self, text: &str) -> Vec<i32> {
        let ids = words(text).map(|w| self.0.get(&w).copied().unwrap_or(UNKNOWN));
        let ids: Vec<i32> = ids.take(WORDS).collect();
        if ids.is_empty() { vec![UNKNOWN] } else { ids }
    }

    fn batch(&self, texts: &[String], d: &Device) -> Texts {
        let rows: Vec<Vec<i32>> = texts.iter().map(|t| self.encode(t)).collect();
        let (n, length) = (rows.len(), rows.iter().map(Vec::len).max().unwrap_or(1));
        let mut ids = vec![0; n * length];
        for (row, out) in rows.iter().zip(ids.chunks_mut(length)) {
            out[..row.len()].copy_from_slice(row);
        }
        Texts(Tensor::from_i32(ids, &[n, length], d))
    }
}

/// `[n, length]` words, 0 after the end of each text.
struct Texts(Tensor);

struct News {
    texts: Texts,
    topics: Tensor,
}

struct Classifier {
    words: Embedding,
    positions: Embedding,
    dropout: Dropout,
    encoder: TransformerEncoder,
    head: Linear,
}

impl Classifier {
    fn new(rng: &mut Rng, d: &Device) -> Classifier {
        let config = TransformerConfig {
            dropout: 0.1,
            norm_first: true,
            ..TransformerConfig::new(SIZE, 4, 2, 4 * SIZE)
        };
        Classifier {
            words: Embedding::new(VOCABULARY, SIZE, rng, d),
            positions: Embedding::new(WORDS, SIZE, rng, d),
            dropout: Dropout::new(0.1, rng),
            encoder: TransformerEncoder::new(&config, rng, d),
            head: Linear::new(SIZE, AG_NEWS_CLASSES.len(), true, rng, d),
        }
    }

    /// The scores of each topic.
    fn classify(&self, texts: &Texts) -> Tensor {
        self.forward(&texts.0)
    }
}

impl Module for Classifier {
    fn forward(&self, ids: &Tensor) -> Tensor {
        let &[n, length] = ids.shape() else {
            panic!("expected [n, length], got {:?}", ids.shape())
        };
        let visible = ids.ne(0.0);
        let positions = Tensor::from_i32((0..length as i32).collect(), &[length], ids.device());
        let x = &self.words.lookup(ids) + &self.positions.lookup(&positions);
        let masks = Masks {
            padding: Some(&visible),
            attention: None,
        };
        let x = self
            .encoder
            .forward_masked(&self.dropout.forward(&x), masks);
        // The mean over the words of each text.
        let weight = visible.to_dtype(DType::F32).reshape(&[n, length, 1]);
        let sum = (&x * &weight).sum_axis(1);
        self.head
            .forward(&(&sum / &weight.sum_axis(1)).reshape(&[n, SIZE]))
    }
    forja::submodules!(words, positions, dropout, encoder, head);
}

impl Step<News> for Classifier {
    type Output = ClassificationOutput;
    fn step(&self, batch: News) -> ClassificationOutput {
        let logits = self.classify(&batch.texts);
        ClassificationOutput {
            loss: loss::CrossEntropy::default().forward(&logits, &batch.topics),
            logits,
            targets: batch.topics,
        }
    }
}

fn text(item: &AgNewsItem) -> String {
    format!("{} {}", item.title, item.content)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    let folder = match args.iter().position(|a| a == "--run") {
        Some(i) => {
            let folder = args.get(i + 1).ok_or("--run needs a folder")?.clone();
            args.drain(i..i + 2);
            folder
        }
        None => "runs/ag_news".into(),
    };
    let arg = |i: usize, default: &'static str| args.get(i).map_or(default, String::as_str);
    let device = Device::open(arg(0, "best"))?;
    let (epochs, articles): (usize, usize) = (arg(1, "4").parse()?, arg(2, "30000").parse()?);

    let train = datasets::ag_news(datasets::Split::Train)?;
    let test = datasets::ag_news(datasets::Split::Test)?;
    let texts = (0..train.len())
        .filter_map(|i| train.get(i).ok())
        .map(|i| text(&i));
    let vocabulary = Arc::new(Vocabulary::new(texts));
    let loader = || {
        let vocabulary = vocabulary.clone();
        DataLoader::builder(move |items: Vec<AgNewsItem>, d: &Device| {
            let topics = items.iter().map(|i| i.label as i32).collect();
            News {
                texts: vocabulary.batch(&items.iter().map(text).collect::<Vec<_>>(), d),
                topics: Tensor::from_i32(topics, &[items.len()], d),
            }
        })
        .batch_size(BATCH)
        .num_workers(2)
    };
    // Another sample of the articles in every epoch.
    let sampled = loader()
        .shuffle(1)
        .sample(SizeConfig::Fixed(articles), false)
        .build(train);

    let model = Classifier::new(&mut Rng::new(0), &device);
    let optimizer = AdamW::new(model.params(), 1e-3, 1e-2);
    let steps = epochs * articles.div_ceil(BATCH);
    let mut learner = Learner::new(model, optimizer)
        .schedule(Schedule::warmup_cosine(steps / 20, steps, 0.0))
        .clip_grad_norm(1.0);

    let training = Training::new(&folder, sampled, loader().build(test))
        .label("AG News")
        .epochs(epochs)
        .start(Start::Last)
        .metric(Loss::new())
        .metric(Accuracy::new())
        .metric_train(LearningRate::new())
        .checkpoints((KeepLast(1), KeepBest::new("Loss", Split::Valid)))
        .stop_when(NoImprovement::new("Loss", Split::Valid, 2));
    training.interrupter().on_ctrl_c()?;
    training.run(&mut learner)?;

    for headline in [
        "The striker scored twice as the champions won the cup final",
        "Shares fell after the central bank raised interest rates",
        "Astronomers find water in the atmosphere of a distant planet",
        "Presidents of both countries sign a peace agreement",
    ] {
        let scores = no_grad(|| {
            learner
                .model()
                .classify(&vocabulary.batch(&[headline.into()], &device))
        });
        let probabilities = scores.softmax(-1).to_vec();
        let best = scores.argmax()[0];
        println!(
            "{:>8} {:.0} %  {headline}",
            AG_NEWS_CLASSES[best],
            100.0 * probabilities[best]
        );
    }
    Ok(())
}
