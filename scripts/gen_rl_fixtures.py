"""Oracles of forja-rl: CartPole-v1 and Pendulum-v1 of Gymnasium, and training steps of DQN, PPO, A2C
and SAC in PyTorch.

Needs torch, gymnasium, numpy and safetensors. Writes
crates/forja-rl/tests/data/torch_rl.safetensors.
"""

import pathlib

import gymnasium
import numpy as np
import torch
from safetensors.torch import save_file

OUT = pathlib.Path(__file__).resolve().parent.parent / "crates/forja-rl/tests/data/torch_rl.safetensors"
out = {}


def cartpole():
    """Episodes of Gymnasium from known states, with actions that keep some of them going."""
    env = gymnasium.make("CartPole-v1")
    rng = np.random.default_rng(0)
    for case in range(6):
        env.reset(seed=case)
        start = rng.uniform(-0.05, 0.05, 4)
        env.unwrapped.state = start.copy()
        states, actions, flags = [], [], []
        for _ in range(500):
            s = env.unwrapped.state
            if case < 2:
                action = int(rng.integers(2))
            else:
                # Keeps the pole up: long episodes, up to the limit of length.
                action = int(s[2] + 0.5 * s[3] + 0.01 * s[0] + 0.1 * s[1] > 0)
                if case >= 4 and rng.random() < 0.2:
                    action = 1 - action
            _, reward, done, truncated, _ = env.step(action)
            assert reward == 1.0
            states.append(np.array(env.unwrapped.state, dtype=np.float64))
            actions.append(action)
            flags.append([done, truncated])
            if done or truncated:
                break
        out[f"cartpole.{case}.start"] = torch.from_numpy(start)
        out[f"cartpole.{case}.states"] = torch.from_numpy(np.stack(states))
        out[f"cartpole.{case}.actions"] = torch.tensor(actions, dtype=torch.int32)
        out[f"cartpole.{case}.flags"] = torch.tensor(flags, dtype=torch.int32)


def net(seed):
    torch.manual_seed(seed)
    return torch.nn.Sequential(
        torch.nn.Linear(4, 16), torch.nn.ReLU(), torch.nn.Linear(16, 3)
    )


def dqn(name, loss_fn, double, clip):
    """Six steps of DQN, each followed by the soft update of the target."""
    gamma, tau = 0.95, 0.1
    model, target = net(1), net(1)
    for p in target.parameters():
        p.requires_grad_(False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01, weight_decay=0.01)
    for key, value in model.state_dict().items():
        out[f"dqn.{name}.init.{key}"] = value.clone()
    g = torch.Generator().manual_seed(7)
    losses = []
    for step in range(6):
        n = 12
        states = torch.randn(n, 4, generator=g)
        next_states = torch.randn(n, 4, generator=g)
        actions = torch.randint(0, 3, (n,), generator=g)
        # Large enough for gradients past the clip and errors past the knee of Huber.
        rewards = torch.randn(n, generator=g) * 3
        dones = (torch.rand(n, generator=g) < 0.3).float()
        value = model(states).gather(1, actions[:, None])[:, 0]
        with torch.no_grad():
            nxt = target(next_states)
            if double:
                nxt = nxt.gather(1, model(next_states).argmax(1, keepdim=True))[:, 0]
            else:
                nxt = nxt.max(1).values
            goal = rewards + gamma * nxt * (1 - dones)
        loss = loss_fn(value, goal)
        optimizer.zero_grad()
        loss.backward()
        if clip is not None:
            torch.nn.utils.clip_grad_value_(model.parameters(), clip)
        optimizer.step()
        with torch.no_grad():
            for t, p in zip(target.parameters(), model.parameters()):
                t.mul_(1 - tau).add_(p, alpha=tau)
        losses.append(loss.item())
        for key, v in [
            ("states", states),
            ("next_states", next_states),
            ("actions", actions.int()),
            ("rewards", rewards),
            ("dones", dones),
        ]:
            out[f"dqn.{name}.{step}.{key}"] = v.contiguous()
    out[f"dqn.{name}.losses"] = torch.tensor(losses)
    for key, value in model.state_dict().items():
        out[f"dqn.{name}.model.{key}"] = value.clone()
    for key, value in target.state_dict().items():
        out[f"dqn.{name}.target.{key}"] = value.clone()


def pendulum():
    """Episodes of Gymnasium from known states. Ours takes the torque as a part of the largest, 2."""
    env = gymnasium.make("Pendulum-v1")
    rng = np.random.default_rng(1)
    for case in range(4):
        env.reset(seed=case)
        start = rng.uniform([-np.pi, -1], [np.pi, 1])
        env.unwrapped.state = start.copy()
        states, actions, rewards, flags = [], [], [], []
        for _ in range(200):
            s = env.unwrapped.state
            if case < 2:
                action = np.float32(rng.uniform(-1.3, 1.3))
            else:
                # Pushes the way it goes: turns whole and reaches the limit of speed.
                action = np.float32(np.sign(s[1]) if s[1] != 0 else 1)
            _, reward, done, truncated, _ = env.step(np.array([2 * np.float64(action)]))
            states.append(np.array(env.unwrapped.state, dtype=np.float64))
            actions.append(action)
            rewards.append(float(reward))
            flags.append([done, truncated])
        out[f"pendulum.{case}.start"] = torch.from_numpy(start)
        out[f"pendulum.{case}.states"] = torch.from_numpy(np.stack(states))
        out[f"pendulum.{case}.actions"] = torch.tensor(np.array(actions))
        out[f"pendulum.{case}.rewards"] = torch.tensor(rewards, dtype=torch.float64)
        out[f"pendulum.{case}.flags"] = torch.tensor(flags, dtype=torch.int32)


def mlp(seed, inputs, outputs):
    torch.manual_seed(seed)
    return torch.nn.Sequential(
        torch.nn.Linear(inputs, 16), torch.nn.ReLU(), torch.nn.Linear(16, outputs)
    )


def keep(prefix, module):
    for key, value in module.state_dict().items():
        out[f"{prefix}.{key}"] = value.clone()


def discrete(output):
    return torch.distributions.Categorical(logits=output)


def continuous(output):
    """Two numbers for each action, whose errors add up: means and logarithms of the deviations."""
    mean, log_std = output.chunk(2, -1)
    normal = torch.distributions.Normal(mean, log_std.clamp(-20, 2).exp())
    return torch.distributions.Independent(normal, 1)


def actor_critic(name, clip, epochs, lam, normalize, head=discrete):
    """Learning from three rollouts of 3 environments and 8 steps, with the whole rollout as batch."""
    gamma, envs, length = 0.95, 3, 8
    actor, critic = mlp(2, 4, 3 if head is discrete else 4), mlp(3, 4, 1)
    params = [*actor.parameters(), *critic.parameters()]
    optimizer = torch.optim.AdamW(params, lr=0.02, weight_decay=0.01)
    keep(f"{name}.init.actor", actor)
    keep(f"{name}.init.critic", critic)
    g = torch.Generator().manual_seed(11)
    told = []
    clipped = 0
    for rollout in range(3):
        # [step, environment, ..], the order in which the steps come.
        states = torch.randn(length, envs, 4, generator=g)
        next_states = torch.randn(length, envs, 4, generator=g)
        if head is discrete:
            actions = torch.randint(0, 3, (length, envs), generator=g)
        else:
            actions = torch.randn(length, envs, 2, generator=g)
        rewards = torch.randn(length, envs, generator=g) * 2
        ends = torch.rand(length, envs, generator=g)
        dones, cuts = ends < 0.15, (ends >= 0.15) & (ends < 0.3)
        with torch.no_grad():
            values = critic(states)[..., 0].double()
            nxt = critic(next_states)[..., 0].double()
            old = head(actor(states)).log_prob(actions)
        delta = rewards + gamma * nxt * ~dones - values
        # The definition: the sum of the errors that follow in the episode.
        gains = torch.zeros(length, envs, dtype=torch.float64)
        for e in range(envs):
            for t in range(length):
                for k in range(t, length):
                    gains[t, e] += (gamma * lam) ** (k - t) * delta[k, e]
                    if dones[k, e] or cuts[k, e]:
                        break
        returns = (gains + values).float()
        if normalize:
            gains = (gains - gains.mean()) / (gains.std() + 1e-8)
        gains = gains.float()
        for _ in range(epochs):
            policy = head(actor(states))
            log_prob = policy.log_prob(actions)
            if clip is None:
                policy_loss = -(log_prob * gains).mean()
            else:
                ratio = torch.exp(log_prob - old)
                clipped += int(((ratio - 1).abs() > clip).sum())
                limited = torch.clamp(ratio, 1 - clip, 1 + clip)
                policy_loss = -torch.min(ratio * gains, limited * gains).mean()
            value_loss = torch.nn.functional.mse_loss(critic(states)[..., 0], returns)
            entropy = policy.entropy().mean()
            loss = policy_loss + 0.5 * value_loss - 0.02 * entropy
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 0.5)
            optimizer.step()
            told.append([v.item() for v in (loss, policy_loss, value_loss, entropy)])
        for key, v in [
            ("states", states.reshape(-1, 4)),
            ("next_states", next_states.reshape(-1, 4)),
            ("actions", actions.reshape(-1).int() if head is discrete else actions.reshape(-1, 2)),
            ("rewards", rewards.reshape(-1)),
            ("dones", dones.reshape(-1).int()),
            ("cuts", cuts.reshape(-1).int()),
        ]:
            out[f"{name}.{rollout}.{key}"] = v.contiguous()
    assert clip is None or clipped > 10, clipped
    out[f"{name}.told"] = torch.tensor(told)
    keep(f"{name}.end.actor", actor)
    keep(f"{name}.end.critic", critic)


def sac():
    """Six steps, in the order of Stable-Baselines3: alpha, critics, actor and targets."""
    gamma, tau, n, k = 0.95, 0.1, 12, 2
    actor = mlp(4, 3, 2 * k)
    critics = torch.nn.ModuleList([mlp(5, 3 + k, 1), mlp(6, 3 + k, 1)])
    targets = torch.nn.ModuleList([mlp(5, 3 + k, 1), mlp(6, 3 + k, 1)])
    log_alpha = torch.nn.Parameter(torch.log(torch.tensor([0.5])))
    optimizers = [
        torch.optim.AdamW(p, lr=0.01, weight_decay=0.01)
        for p in (actor.parameters(), critics.parameters(), [log_alpha])
    ]
    keep("sac.init.actor", actor)
    keep("sac.init.critic", critics)
    g = torch.Generator().manual_seed(13)

    def draw(states, noise):
        mean, log_std = actor(states).chunk(2, 1)
        std = log_std.clamp(-20, 2).exp()
        x = mean + std * noise
        tanh = torch.distributions.transforms.TanhTransform()
        log_prob = torch.distributions.Normal(mean, std).log_prob(x)
        return torch.tanh(x), (log_prob - tanh.log_abs_det_jacobian(x, torch.tanh(x))).sum(1)

    def value(nets, states, actions):
        return [c(torch.cat([states, actions], 1))[:, 0] for c in nets]

    def step(optimizer, loss):
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    told = []
    for i in range(6):
        states = torch.randn(n, 3, generator=g)
        next_states = torch.randn(n, 3, generator=g)
        actions = torch.rand(n, k, generator=g) * 2 - 1
        rewards = torch.randn(n, generator=g) * 3
        dones = (torch.rand(n, generator=g) < 0.3).float()
        noise = torch.randn(n, k, generator=g)
        next_noise = torch.randn(n, k, generator=g)
        alpha = log_alpha.detach().exp()
        new, log_prob = draw(states, noise)
        step(optimizers[2], -(log_alpha * (log_prob.detach() - k)).mean())
        with torch.no_grad():
            a, lp = draw(next_states, next_noise)
            nxt = torch.min(*value(targets, next_states, a)) - alpha * lp
            goal = rewards + gamma * (1 - dones) * nxt
        critic_loss = 0.5 * sum(
            torch.nn.functional.mse_loss(v, goal) for v in value(critics, states, actions)
        )
        step(optimizers[1], critic_loss)
        actor_loss = (alpha * log_prob - torch.min(*value(critics, states, new))).mean()
        step(optimizers[0], actor_loss)
        with torch.no_grad():
            for t, p in zip(targets.parameters(), critics.parameters()):
                t.mul_(1 - tau).add_(p, alpha=tau)
        told.append([critic_loss.item(), actor_loss.item(), alpha.item()])
        for key, v in [
            ("states", states),
            ("next_states", next_states),
            ("actions", actions),
            ("rewards", rewards),
            ("dones", dones),
            ("noise", noise),
            ("next_noise", next_noise),
        ]:
            out[f"sac.{i}.{key}"] = v.contiguous()
    out["sac.told"] = torch.tensor(told)
    keep("sac.end.actor", actor)
    keep("sac.end.critic", critics)
    keep("sac.end.target", targets)
    out["sac.end.log_alpha"] = log_alpha.detach().clone()


cartpole()
dqn("mse", torch.nn.functional.mse_loss, False, None)
dqn("huber", torch.nn.functional.huber_loss, False, 0.05)
dqn("double", torch.nn.functional.mse_loss, True, 100.0)
pendulum()
actor_critic("ppo", 0.1, 4, 0.9, True)
actor_critic("a2c", None, 1, 1.0, False)
actor_critic("ppo_continuous", 0.1, 4, 0.9, True, continuous)
actor_critic("a2c_continuous", None, 1, 1.0, False, continuous)
sac()
OUT.parent.mkdir(parents=True, exist_ok=True)
save_file(out, OUT)
print(OUT, len(out), "tensors", OUT.stat().st_size, "bytes")
for case in range(6):
    print(case, len(out[f"cartpole.{case}.actions"]), out[f"cartpole.{case}.flags"][-1].tolist())
