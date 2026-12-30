# forja-train

[Español](README.es.md)

Training loop for forja-rs: epochs, validation, metrics, checkpoints, early stopping, logs and a terminal dashboard. Parity with `burn-train` is in [PARIDAD-BURN.md](../../docs/en/PARIDAD-BURN.md).

**It is optional.** Nothing in forja-rs depends on this crate, and the hand-written loop is still like this:

```rust
for batch in loader.iter() {
    let (x, y) = batch?;
    let loss = model.forward(&x).cross_entropy(&y);
    optimizer.step(&loss.backward());
}
```

## Usage

The model says what it does with a batch, and `Training` does the rest:

```rust
impl Step<Digits> for Cnn {
    type Output = ClassificationOutput;
    fn step(&self, batch: Digits) -> ClassificationOutput {
        let logits = self.forward(&batch.images);
        let loss = loss::CrossEntropy::default().forward(&logits, &batch.labels);
        ClassificationOutput { loss, logits, targets: batch.labels }
    }
}

let mut learner = Learner::new(model, optimizer).clip_grad_norm(1.0);
let training = Training::new("runs/mnist", train_loader, valid_loader)
    .epochs(10)
    .start(Start::Last)
    .metric(Loss::new())
    .metric(Accuracy::new())
    .checkpoints((KeepLast(2), KeepBest::new("Accuracy", Split::Valid)))
    .stop_when(NoImprovement::new("Loss", Split::Valid, 3));
training.interrupter().on_ctrl_c()?;
let report = training.run(&mut learner)?;
println!("{}", report.history);
```

Examples:

```sh
cargo run --release -p forja-train --features tui --example mnist
cargo run --release -p forja-train --features tui --example text_classification
cargo run --release -p forja-train --example overhead -- cuda:0
```

## Pieces

| Piece | What it does |
|---|---|
| `Learner` | One step: gradients, accumulation, clipping, rate and optimizer. Also works in your own loop, with `Learner::step` |
| `Training` | The whole training |
| `Evaluator` | Metrics of a model over one or several test sets |
| `Metric` | A metric. `Loss`, `Accuracy` and `LearningRate` are included |
| `Keep` | Which checkpoints to keep: `KeepLast`, `KeepBest`, `KeepEvery`, `KeepAll`, or a tuple of them |
| `StopRule` | When to stop: `NoImprovement` |
| `Observer` | Who follows the training: `FileLogger`, `MemoryLogger`, `Plain` (lines), `Tui` (dashboard) |
| `Interrupter` | Stop from outside: another thread, Ctrl-C or the `q` key of the dashboard |

**Several devices:** `Learner::new` accepts a `parallel::DataParallel`, and `Learner::shares(&[3, 1])` gives three quarters of each batch to the first. With `DataParallel::spread`, the optimizer is split too.

**Several processes:** each with its copy of the model and its part of the data. The metrics are those of all of them, and process 0 writes the files, in a folder that all can read:

```rust
let Some(group) = forja::process::launch(2)? else { return Ok(()) };
let device = Device::open(&format!("cuda:{}", group.rank()))?;
let mut learner = Learner::new(modelo(&device), optimizer).processes(group)?;
training.run(&mut learner)?;
```

Resumed with the same processes it gives the same weights, bit for bit. With dropout, build the model with a different seed in each process, or all of them turn off the same neurons. `Evaluator` runs in a single process.

## Features

| Feature | Gives | Dependency |
|---|---|---|
| `ctrlc` (by default) | `Interrupter::on_ctrl_c` | `ctrlc` |
| `tui` | The dashboard. Without a terminal, lines are written | `ratatui` |

## The folder of a training run

- `checkpoints/epoch-N.safetensors`: those that `Keep` asks for.
- `checkpoints/partial.safetensors`: mid-epoch, after an interruption or every `save_every` steps.
- `epochs.tsv`: the value of each metric at each epoch. `History::read` reads it.
- `batches.tsv`: that of each batch.
- `run.log`: what happened and when.

## Resuming

`Start::Last` continues where it left off, even in the middle of an epoch, and ends **with the same weights bit for bit** as without stopping. The checkpoint saves weights, optimizer, step, `Plateau`, position in the data, metrics and dropout generators.

Conditions: same devices, same split and same settings. What the model keeps outside its parameters and its layers' generators does not go into the checkpoint.

## Metrics

Reading a value at every batch would slow down the GPU. That is why a metric has two halves:

- `measure` reduces the batch to small tensors, without reading them.
- `update` receives them already on the CPU, a few batches at a time and a few times per second.

The cost compared with the hand-written loop is measured in [COMPARATIVA.md](../../docs/en/COMPARATIVA.md#training-loop).

All those of [`forja-metrics`](../forja-metrics/README.md) are there (`forja_train::metrics`), besides
`Loss`, `Accuracy`, `LearningRate`, `IterationSpeed` and `System` (CPU, memory and GPU). The ready-made
outputs give each one its inputs; to the classification ones they pass probabilities.

## Limits

- Checkpoint and stop rules are checked at the end of each epoch, not of each batch.
- A metric without `Metric::state` only counts, in the epoch of an interruption, the batches after it.
- Run on Linux and, only the tests on CPU, on Windows. It does not work in the browser: it uses files and threads.
