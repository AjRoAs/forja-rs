# forja-rl

[Español](README.es.md)

Reinforcement learning for forja-rs. It is optional: the core does not depend on this crate. It is the equivalent of `burn-rl` and of the RL part of `burn-train`.

## What there is

| Piece | What it is |
|---|---|
| `Environment`, `StepResult`, `EnvironmentInit` | The environment. It is created with any `Fn(seed)` |
| `CartPole`, `Pendulum` | The Gymnasium ones (`CartPole-v1`, `Pendulum-v1`), without dependencies |
| `Policy`, `PolicyLearner` | Who acts and who learns |
| `Dqn`, `EpsilonGreedy` | DQN with a target network; MSE or Huber, and Double DQN |
| `ActorCritic`, `CategoricalPolicy`, `GaussianPolicy` | PPO and A2C (`ActorCriticConfig::ppo`, `::a2c`), with discrete actions or, with `Continuous`, of several numbers |
| `Sac`, `SquashedGaussian` | SAC, with continuous actions in [-1, 1], two critics and a learned price for entropy |
| `TransitionBuffer`, `Batchable`, `Priority` | The memory. It keeps the values and builds the tensor when a batch is drawn, uniformly or more often for what was predicted worse (Schaul et al. 2015) |
| `LockstepLoop` | Several environments in turns and a single policy pass; with the same seed it repeats |
| `AsyncEnvLoop`, `AsyncPolicy` | One thread per environment, and inference in another thread that gathers requests |
| `RlTraining`, `OffPolicyConfig`, `OnPolicyConfig`, `Strategy` | The whole training: epochs, evaluation, metrics, checkpoints, stops and dashboard |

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

With `--priority` the memory uses priorities. On a Xeon at 2.1 GHz with two threads it solved 10 of 10 seeds in 22000-40000 steps, and without priorities 9 of 10 in 10000-44000 (seed 2 did not get there in 200000). Ten seeds do not prove that it is better.

The asynchronous mode changes from one run to another. Seed 1 also solves on the RTX 5060 Ti via CUDA (30000 steps, 14 s) and on the Radeon 880M via Vulkan (26000 steps, 19-39 s depending on the load): with such a small network the CPU wins. `RlTraining::inference_device` leaves the policy on the CPU while training on the GPU.

## PPO, A2C and SAC

The training steps match PyTorch, and the environments match Gymnasium (`tests/oracle.rs`, run only on the CPU). With the settings of `tests/rl.rs`, networks with one layer of 64 and seeds 1 to 10, on the CPU:

| Algorithm | Environment | Seeds solved | Environment steps | Mean over 100 episodes |
|---|---|---|---|---|
| PPO | CartPole | 10 of 10 | 24576-40960 | 498-500 |
| A2C | CartPole | 9 of 10 | 24576-196608 | 494-500; the one that fails, 302 |
| SAC | Pendulum | 10 of 10 | 6000-20000 | from -193 to -140; untrained, about -1300 |

Pendulum has no official mark: here a mean of -200 or more counts as solved.

## Differences from Burn

- An episode cut by length (`truncated`) is not an ending: the learner keeps estimating the value of the next state. Burn's example treats it as an ending.
- Evaluations also end the episodes cut by length.
- `AsyncPolicy` does not count agents: a request waits for others a fraction of a millisecond and goes.
- The episodes of an evaluation are split equally among the environments, so as not to favor those that finish first.

## Limits

- The actor and the critic of PPO and A2C share no layers. SAC needs observations that are one row of numbers.
- *On-policy* training always goes in turns, without an asynchronous mode, and does not learn from the steps after the last whole rollout.
- PPO, A2C and SAC have not been run on any GPU.
- A checkpoint saves the transition memory only with `OffPolicyConfig::save_memory`, whole each time, and never the state of the environments, which start other episodes on resuming. So the result does not repeat bit for bit that of not having stopped, unlike `forja-train`.
- When resuming an interrupted epoch, its metrics count only what comes after.
- Batches are drawn from the memory with replacement. With priorities the errors have to be read from the device in every step.
- Run on Linux and, only the tests on CPU, on Windows; it does not work in the browser (it uses threads and files).
