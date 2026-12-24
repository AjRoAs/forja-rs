"""Oracles of forja-rl: CartPole-v1 of Gymnasium and DQN training steps in PyTorch.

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


cartpole()
dqn("mse", torch.nn.functional.mse_loss, False, None)
dqn("huber", torch.nn.functional.huber_loss, False, 0.05)
dqn("double", torch.nn.functional.mse_loss, True, 100.0)
OUT.parent.mkdir(parents=True, exist_ok=True)
save_file(out, OUT)
print(OUT, len(out), "tensors", OUT.stat().st_size, "bytes")
for case in range(6):
    print(case, len(out[f"cartpole.{case}.actions"]), out[f"cartpole.{case}.flags"][-1].tolist())
