# rl-from-scratch

These are my own implementations of reinforcement learning algorithms. I write each one from a blank file
and check it against [CleanRL](https://github.com/vwxyzjn/cleanrl) and [Spinning Up](https://spinningup.openai.com).

## Setup

```bash
conda create -n rl python=3.11 -y
conda activate rl
pip install -r requirements.txt
```

Use `python` after activating the environment.

## Roadmap

1. **REINFORCE on CartPole.** I finished it in `reinforce.py`.
   - The policy is a multilayer perceptron with layer sizes 4, 64, 64 and 2. It outputs one logit per action, and the agent samples each action from the softmax of those logits.
   - Each step gets its discounted reward-to-go, with γ = 0.99. The code normalizes the reward-to-go values within each episode, which acts as a crude baseline.
   - The loss is −Σ log π(a|s) · Â, where Â is the normalized reward-to-go. The policy updates once per episode.
   - I have run only one seed. The code also treats the 500-step time limit like the pole falling, so late actions in a perfect episode get a negative normalized reward-to-go.

   ![REINFORCE training curve on CartPole-v1, seed 0](results/reinforce-cartpole-seed0.png)

2. **A value baseline.** Learn V(s), the expected return from state s, and compare learning curves with and without it. Use V(s) to bootstrap at the 500-step time limit.
3. **DQN on CartPole.** Train a deep Q-network with Bellman targets, a replay buffer and a target network.
4. **PPO on CartPole, then Pendulum.** Train proximal policy optimization on CartPole. Then train it with a Gaussian policy on Pendulum, which has continuous actions.

## Experiments log

| Date | What I changed | Result |
| --- | --- | --- |
| 2026-12-18 | First REINFORCE run with learning rate 1e-3, γ = 0.99, seed 0, 500 episodes and per-episode normalization of reward-to-go | The average return over the last 50 episodes was 24 at episode 20. It peaked at 467 at episode 380, fell to 257 at episode 480 and ended at 375. The first 500-step episode was episode 132. The 20-episode average reached 500 at episode 418. It dropped twice, from 330 at episode 151 to 126 at episode 178, and from 500 at episode 418 to 182 at episode 452. |
