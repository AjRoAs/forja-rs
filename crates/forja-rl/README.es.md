# forja-rl

[English](README.md)

Aprendizaje por refuerzo para forja-rs. Es opcional: el núcleo no depende de este crate. Equivale a `burn-rl` y a la parte de RL de `burn-train`.

## Qué hay

| Pieza | Qué es |
|---|---|
| `Environment`, `StepResult`, `EnvironmentInit` | El entorno. Se crea con cualquier `Fn(semilla)` |
| `CartPole` | El de Gymnasium (`CartPole-v1`), sin dependencias |
| `Policy`, `PolicyLearner` | Quién actúa y quién aprende |
| `Dqn`, `EpsilonGreedy` | DQN con red objetivo; MSE o Huber, y Double DQN |
| `TransitionBuffer`, `Batchable` | La memoria. Guarda los valores y arma el tensor al sacar el lote |
| `LockstepLoop` | Varios entornos por turnos y una sola pasada de la política; con la misma semilla repite |
| `AsyncEnvLoop`, `AsyncPolicy` | Un hilo por entorno, e inferencia en otro hilo que junta peticiones |
| `RlTraining`, `OffPolicyConfig`, `Strategy` | El entrenamiento entero: épocas, evaluación, métricas, checkpoints, paradas y panel |

Las métricas (`CumulativeRewardMetric`, `EpisodeLengthMetric`, `ExplorationRateMetric`) son `Metric` de [forja-train](../forja-train/README.es.md), así que sirven sus registros, reglas de parada y panel (feature `tui`).

## CartPole

```sh
cargo run --release -p forja-rl --example cartpole -- --seeds 1,2,3,4,5,6,7,8,9,10
```

Cada semilla entrena hasta que una evaluación da 495 o más, y después su mejor checkpoint juega 100 episodios desde inicios que no ha visto. CartPole-v1 se da por resuelto con una media de 475.

En CPU (Ryzen AI 9 365, con la máquina a carga 14-19):

| Modo | Semillas resueltas | Pasos de entorno | Segundos por semilla | Media en 100 episodios |
|---|---|---|---|---|
| Por turnos | 10 de 10 | 16000-52000 | 2,5-11 | 499-500 |
| Asíncrono (`--async`) | 5 de 5 | 2000-42000 | 0,2-8 | 484-500 |

El modo asíncrono cambia de una ejecución a otra. La semilla 1 también resuelve en la RTX 5060 Ti por CUDA (30000 pasos, 14 s) y en la Radeon 880M por Vulkan (26000 pasos, 19-39 s según la carga): con una red tan pequeña la CPU gana. `RlTraining::inference_device` deja la política en la CPU mientras se entrena en la GPU.

## Diferencias con Burn

- Un episodio cortado por longitud (`truncated`) no es un final: el aprendiz sigue estimando el valor del estado siguiente. El ejemplo de Burn lo trata como final.
- Las evaluaciones terminan también los episodios cortados por longitud.
- `AsyncPolicy` no cuenta agentes: una petición espera a otras una fracción de milisegundo y sale.
- Los episodios de una evaluación se reparten por igual entre los entornos, para no favorecer a los que acaban antes.

## Límites

- Solo hay entrenamiento *off-policy* y DQN; sin PPO, A2C ni SAC, que Burn tampoco trae.
- Un checkpoint no guarda la memoria de transiciones ni el estado de los entornos. Al reanudar se llena otra vez: el resultado no repite bit a bit el de no haber parado, a diferencia de `forja-train`.
- Al reanudar una época interrumpida, sus métricas cuentan solo lo de después.
- Los lotes salen de la memoria con reposición y sin prioridades.
- Ejecutado en Linux y, solo los tests en CPU, en Windows; no funciona en el navegador (usa hilos y archivos).
