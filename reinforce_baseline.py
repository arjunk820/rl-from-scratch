"""REINFORCE with a learned value baseline on CartPole-v1.

Fill in the five TODOs, then run:
    python reinforce_baseline.py --baseline value

These two already work, so you can compare against them:
    python reinforce_baseline.py --baseline none        # raw returns
    python reinforce_baseline.py --baseline normalize   # same as reinforce.py
"""
import argparse
from pathlib import Path

import gymnasium as gym
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

from reinforce import Policy, discounted_returns


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--baseline", choices=["none", "normalize", "value"], default="value")
    p.add_argument("--env-id", default="CartPole-v1")
    p.add_argument("--episodes", type=int, default=500)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--value-lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--log-every", type=int, default=20)
    p.add_argument("--bootstrap", action="store_true", help="when time runs out, estimate the rewards cut off")
    args = p.parse_args()
    if args.bootstrap and args.baseline != "value":
        p.error("--bootstrap needs --baseline value")
    return args


class Value(nn.Module):
    """State in, one number out: the return we expect from that state."""

    def __init__(self, obs_dim: int, hidden: int = 64):
        super().__init__()
        self.net = Policy(obs_dim, 1, hidden)

    def forward(self, states: torch.Tensor) -> torch.Tensor:
        """states has shape (steps, obs_dim). Return the guesses with shape (steps,)."""
        return self.net(states).squeeze(-1)


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    env = gym.make(args.env_id)
    obs_dim = env.observation_space.shape[0]
    n_actions = env.action_space.n

    policy = Policy(obs_dim, n_actions)
    policy_optimizer = torch.optim.Adam(policy.parameters(), lr=args.lr)
    if args.baseline == "value":
        value = Value(obs_dim)
        value_optimizer = torch.optim.Adam(value.parameters(), lr=args.value_lr)

    history = []
    for episode in range(args.episodes):
        # --- 1. Play one episode ---
        obs, _ = env.reset(seed=args.seed * 10_000 + episode)
        states, log_probs, rewards = [], [], []
        done = False
        while not done:
            action, log_prob = policy.act(torch.as_tensor(obs, dtype=torch.float32))
            states.append(obs)
            obs, reward, terminated, truncated, _ = env.step(action)
            log_probs.append(log_prob)
            rewards.append(float(reward))
            done = terminated or truncated

        # --- 2. Decide how much credit each action gets ---
        after_end = 0.0
        if args.bootstrap and truncated and not terminated:
            # TODO 6: time ran out with the pole still up. What return do we expect from here?
            # It has to be a plain Python number, so nothing trains through it.
            raise NotImplementedError("TODO 6")
        returns = torch.as_tensor(discounted_returns(rewards, args.gamma, after_end), dtype=torch.float32)
        if args.baseline == "none":
            advantages = returns
        elif args.baseline == "normalize":
            advantages = (returns - returns.mean()) / (returns.std() + 1e-8)
        else:
            assert len(states) == len(rewards), "TODO 3: save exactly one state per step"
            guesses = value(torch.as_tensor(np.array(states), dtype=torch.float32))
            advantages = (returns - guesses).detach()
            assert advantages is not None, "TODO 4"
            assert advantages.shape == returns.shape, f"expected {returns.shape}, got {advantages.shape}"

        # --- 3. Update the policy (same loss as reinforce.py) ---
        policy_loss = -(torch.stack(log_probs) * advantages).sum()
        policy_optimizer.zero_grad()
        policy_loss.backward()
        policy_optimizer.step()

        # --- 4. Update the value network ---
        if args.baseline == "value":
            value_loss = ((returns - guesses) ** 2).mean()
            value_optimizer.zero_grad()
            value_loss.backward()
            value_optimizer.step()

        history.append(sum(rewards))
        if (episode + 1) % args.log_every == 0:
            print(f"episode {episode + 1:4d}  avg return (last 50): {np.mean(history[-50:]):6.1f}")

    env.close()

    # Save the raw numbers too, so the 5-seed plot doesn't need any reruns.
    name = args.baseline + ("-bootstrap" if args.bootstrap else "")
    out = Path("results") / f"{name}-seed{args.seed}"
    out.parent.mkdir(exist_ok=True)
    np.save(f"{out}.npy", history)

    plt.plot(history, alpha=0.4, label="episode return")
    window = 20
    if len(history) >= window:
        smooth = np.convolve(history, np.ones(window) / window, mode="valid")
        plt.plot(range(window - 1, len(history)), smooth, label=f"{window}-episode average")
    plt.xlabel("episode")
    plt.ylabel("return")
    plt.title(f"REINFORCE on {args.env_id}, baseline: {name}, seed {args.seed}")
    plt.legend()
    plt.savefig(f"{out}.png", dpi=120)
    print(f"saved {out}.png and {out}.npy")


if __name__ == "__main__":
    main()
