"""REINFORCE (vanilla policy gradient) on CartPole-v1.

Fill in the four TODOs, then run:
    python reinforce.py
    pytest test_reinforce.py

Read alongside Spinning Up Part 3 (Intro to Policy Optimization):
https://spinningup.openai.com/en/latest/spinningup/rl_intro3.html
"""
import argparse

import gymnasium as gym
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--env-id", default="CartPole-v1")
    p.add_argument("--episodes", type=int, default=500)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--log-every", type=int, default=20)
    return p.parse_args()


class Policy(nn.Module):
    """Categorical policy: observation in, one score (logit) per action out."""

    def __init__(self, obs_dim: int, n_actions: int, hidden: int = 64):
        super().__init__()
        # TODO 1: build a small MLP that maps obs_dim -> hidden -> hidden -> n_actions.
        # Hint: nn.Sequential with nn.Linear layers and nn.Tanh() between them.
        # The last layer has NO activation: its outputs are raw scores (logits).
        
        stepOne = nn.Linear(obs_dim, hidden)
        stepTwo = nn.Tanh()
        stepThree = nn.Linear(hidden, hidden)
        stepFour = nn.Tanh()
        stepFive = nn.Linear(hidden, n_actions)
        self.net = nn.Sequential(stepOne, stepTwo, stepThree, stepFour, stepFive)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs)

    def act(self, obs: torch.Tensor):
        """Return (action as a python int, log-probability of that action as a tensor)."""
        # TODO 2: turn the logits into a probability distribution and roll the dice.
        # Hint: dist = Categorical(logits=...); action = dist.sample(); dist.log_prob(action)
        logits = self.forward(obs)
        dist = Categorical(logits=logits)
        roll = dist.sample()
        return roll.item(), dist.log_prob(roll)


def discounted_returns(rewards: list[float], gamma: float) -> list[float]:
    """Return-to-go for every step: G_t = r_t + gamma * G_{t+1}.

    Example: rewards [1, 1, 1] with gamma 0.5 -> [1.75, 1.5, 1.0]
    """
    # TODO 3: walk backwards through the rewards, keeping a running total.
    # (This is the Bellman idea: today's value = reward now + discounted value of what comes next.)
    g = 0.0
    scores = []
    for r in reversed(rewards):
        g = (r + gamma * g)
        scores.append(g)
    return scores[::-1]


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    env = gym.make(args.env_id)
    obs_dim = env.observation_space.shape[0]
    n_actions = env.action_space.n

    policy = Policy(obs_dim, n_actions)
    optimizer = torch.optim.Adam(policy.parameters(), lr=args.lr)

    history = []
    for episode in range(args.episodes):
        # --- 1. Play one episode (collect a trajectory) ---
        obs, _ = env.reset(seed=args.seed + episode)
        log_probs, rewards = [], []
        done = False
        while not done:
            action, log_prob = policy.act(torch.as_tensor(obs, dtype=torch.float32))
            obs, reward, terminated, truncated, _ = env.step(action)
            log_probs.append(log_prob)
            rewards.append(float(reward))
            done = terminated or truncated

        # --- 2. Score every step by what happened after it ---
        returns = torch.as_tensor(discounted_returns(rewards, args.gamma), dtype=torch.float32)
        # Normalizing makes training much more stable (a crude baseline). Try removing it later!
        returns = (returns - returns.mean()) / (returns.std() + 1e-8)

        # --- 3. Make good actions more likely ---
        # TODO 4: the policy gradient loss. We want to INCREASE sum(log_prob * return),
        # and optimizers minimize, so flip the sign.
        # Hint: torch.stack(log_probs) gives you a 1-D tensor.
        loss = None

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        history.append(sum(rewards))
        if (episode + 1) % args.log_every == 0:
            print(f"episode {episode + 1:4d}  avg return (last 50): {np.mean(history[-50:]):6.1f}")

    env.close()

    plt.plot(history, alpha=0.4, label="episode return")
    window = 20
    if len(history) >= window:
        smooth = np.convolve(history, np.ones(window) / window, mode="valid")
        plt.plot(range(window - 1, len(history)), smooth, label=f"{window}-episode average")
    plt.xlabel("episode")
    plt.ylabel("return")
    plt.title(f"REINFORCE on {args.env_id}")
    plt.legend()
    plt.savefig("learning_curve.png", dpi=120)
    print("saved learning_curve.png  (CartPole-v1 max return is 500)")


if __name__ == "__main__":
    main()
