# forja-rl

[Español](README.es.md)

Reinforcement learning for forja-rs. It is optional: the core does not depend on this crate. It is the equivalent of `burn-rl` and of the RL part of `burn-train`.

## What there is

| Piece | What it is |
|---|---|
| `Environment`, `StepResult`, `EnvironmentInit` | The environment. It is created with any `Fn(seed)` |
| `CartPole` | The Gymnasium one (`CartPole-v1`), without dependencies |
| `Policy`, `PolicyLearner` | Who acts and who learns |
| `Dqn`, `EpsilonGreedy` | DQN with a target network; MSE or Huber, and Double DQN |
| `TransitionBuffer`, `Batchable` | The memory. It stores the values and builds the tensor when drawing the batch |
| `LockstepLoop` | Several environments in turns and a single policy pass; with the same seed it repeats |
| `AsyncEnvLoop`, `AsyncPolicy` | One thread per environment, and inference in another thread that gathers requests |
| `RlTraining`, `OffPolicyConfig`, `Strategy` | The whole training: epochs, evaluation, metrics, checkpoints, stops and dashboard |

The metrics (`CumulativeRewardMetric`, `EpisodeLengthMetric`, `ExplorationRateMetric`) are [forja-train](../forja-train/README.md) `Metric`s, so its logs, stop rules and dashboard (feature `tui`) work.

## CartPole

```sh
cargo run --release -p forja-rl --example cartpole -- --seeds 1,2,3,4,5,6,7,8,9,10
```

Each seed trains until an evaluation gives 495 or more, and then its best checkpoint plays 100 episodes from starts it has not seen. CartPole-v1 counts as solved with a mean of 475.

On CPU (Ryzen AI 9 365, with the machine at load 14-19):

| Mode | Seeds solved | Environment steps | Seconds per seed | Mean over 100 episodes |
|---|---|---|---|---|
| In turns | 10 of 10 | 16000-52000 | 2.5-11 | 499-500 |
| Asynchronous (`--async`) | 5 of 5 | 2000-42000 | 0.2-8 | 484-500 |

The asynchronous mode changes from one run to another. Seed 1 also solves on the RTX 5060 Ti via CUDA (30000 steps, 14 s) and on the Radeon 880M via Vulkan (26000 steps, 19-39 s depending on the load): with such a small network the CPU wins. `RlTraining::inference_device` leaves the policy on the CPU while training on the GPU.

## Differences from Burn

- An episode cut by length (`truncated`) is not an ending: the learner keeps estimating the value of the next state. Burn's example treats it as an ending.
- Evaluations also end the episodes cut by length.
- `AsyncPolicy` does not count agents: a request waits for others a fraction of a millisecond and goes.
- The episodes of an evaluation are split equally among the environments, so as not to favor those that finish first.

## Limits

- There is only *off-policy* training and DQN; no PPO, A2C or SAC, which Burn does not include either.
- A checkpoint does not save the transition memory or the state of the environments. On resuming it fills again: the result does not repeat bit for bit that of not having stopped, unlike `forja-train`.
- When resuming an interrupted epoch, its metrics count only what comes after.
- Batches are drawn from the memory with replacement and without priorities.
- Run on Linux and, only the tests on CPU, on Windows; it does not work in the browser (it uses threads and files).
