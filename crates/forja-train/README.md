# forja-train

Bucle de entrenamiento para forja-rs: épocas, validación, métricas, checkpoints, parada temprana, registros y un panel en el terminal. La paridad con `burn-train` está en [PARIDAD-BURN.md](../../docs/PARIDAD-BURN.md).

**Es opcional.** Nada de forja-rs depende de este crate, y el bucle a mano sigue siendo así:

```rust
for batch in loader.iter() {
    let (x, y) = batch?;
    let loss = model.forward(&x).cross_entropy(&y);
    optimizer.step(&loss.backward());
}
```

## Uso

El modelo dice qué hace con un lote, y `Training` hace el resto:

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

Ejemplos:

```sh
cargo run --release -p forja-train --features tui --example mnist
cargo run --release -p forja-train --features tui --example text_classification
cargo run --release -p forja-train --example overhead -- cuda:0
```

## Piezas

| Pieza | Qué hace |
|---|---|
| `Learner` | Un paso: gradientes, acumulación, recorte, tasa y optimizador. También sirve en un bucle propio, con `Learner::step` |
| `Training` | El entrenamiento entero |
| `Evaluator` | Métricas de un modelo sobre uno o varios conjuntos de prueba |
| `Metric` | Una métrica. Vienen `Loss`, `Accuracy` y `LearningRate` |
| `Keep` | Qué checkpoints conservar: `KeepLast`, `KeepBest`, `KeepEvery`, `KeepAll`, o una tupla de ellos |
| `StopRule` | Cuándo parar: `NoImprovement` |
| `Observer` | Quién sigue el entrenamiento: `FileLogger`, `MemoryLogger`, `Plain` (líneas), `Tui` (panel) |
| `Interrupter` | Parar desde fuera: otro hilo, Ctrl-C o la tecla `q` del panel |

**Varios dispositivos:** `Learner::new` acepta un `parallel::DataParallel`, y `Learner::shares(&[3, 1])` da tres cuartos de cada lote al primero. Con `DataParallel::spread`, el optimizador también se reparte.

**Varios procesos:** cada uno con su copia del modelo y su parte de los datos. Las métricas son las de todos, y el proceso 0 escribe los archivos, en una carpeta que todos puedan leer:

```rust
let Some(group) = forja::process::launch(2)? else { return Ok(()) };
let device = Device::open(&format!("cuda:{}", group.rank()))?;
let mut learner = Learner::new(modelo(&device), optimizer).processes(group)?;
training.run(&mut learner)?;
```

Reanudado con los mismos procesos da los mismos pesos, bit a bit. Con dropout, construye el modelo con otra semilla en cada proceso, o todos apagan las mismas neuronas. `Evaluator` corre en un solo proceso.

## Features

| Feature | Da | Dependencia |
|---|---|---|
| `ctrlc` (por defecto) | `Interrupter::on_ctrl_c` | `ctrlc` |
| `tui` | El panel. Sin terminal se escriben líneas | `ratatui` |

## La carpeta de un entrenamiento

- `checkpoints/epoch-N.safetensors`: los que pide `Keep`.
- `checkpoints/partial.safetensors`: a mitad de época, tras una interrupción o cada `save_every` pasos.
- `epochs.tsv`: el valor de cada métrica en cada época. Lo lee `History::read`.
- `batches.tsv`: el de cada lote.
- `run.log`: qué pasó y cuándo.

## Reanudar

`Start::Last` sigue donde se quedó, incluso a mitad de una época, y termina **con los mismos pesos bit a bit** que sin parar. El checkpoint guarda pesos, optimizador, paso, `Plateau`, posición en los datos, métricas y generadores de dropout.

Condiciones: mismos dispositivos, mismo reparto y mismos ajustes. Lo que el modelo guarde fuera de sus parámetros y de los generadores de sus capas no va en el checkpoint.

## Métricas

Leer un valor en cada lote frenaría la GPU. Por eso una métrica tiene dos mitades:

- `measure` reduce el lote a tensores pequeños, sin leerlos.
- `update` los recibe ya en la CPU, unos cuantos lotes a la vez y pocas veces por segundo.

El coste frente al bucle a mano está medido en [COMPARATIVA.md](../../docs/COMPARATIVA.md#bucle-de-entrenamiento).

Están todas las de [`forja-metrics`](../forja-metrics/README.md) (`forja_train::metrics`), además de
`Loss`, `Accuracy`, `LearningRate`, `IterationSpeed` y `System` (CPU, memoria y GPU). Las salidas
ya preparadas dan a cada una sus entradas; a la clasificación le pasan probabilidades.

## Límites

- Las reglas de checkpoints y de parada se miran al final de cada época, no de cada lote.
- Una métrica sin `Metric::state` solo cuenta, en la época de una interrupción, los lotes de después.
- Entrenar con varios procesos es de otra tarjeta (`t_bac63bb1`).
- Solo se ha ejecutado en Linux. En el navegador no funciona: usa archivos e hilos.
