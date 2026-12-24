# rl-from-scratch

These are my own implementations of reinforcement learning algorithms. I write the core of each one myself.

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
   - The code treats the 500-step time limit like the pole falling, so late actions in a perfect episode get a negative normalized reward-to-go.

   ![REINFORCE training curve on CartPole-v1, seed 0](results/reinforce-cartpole-seed0.png)

2. **A value baseline.** `reinforce_baseline.py` learns V(s), the expected return from state s. I compared it with raw returns and per-episode normalization over 5 seeds each. The results are in [PREDICTIONS.md](PREDICTIONS.md). Next, I will use V(s) to estimate the rewards cut off by the 500-step time limit.
3. **PPO on CartPole.** Train proximal policy optimization on CartPole.

## Experiments log

| Date | What I changed | Result |
| --- | --- | --- |
| 2026-12-18 | First REINFORCE run with learning rate 1e-3, γ = 0.99, seed 0, 500 episodes and per-episode normalization of reward-to-go | The first 500-step episode was episode 132. The average return over the last 50 episodes was 467 at episode 380 and 375 at the end. The 20-episode average reached 500 at episode 418. It fell by more than 100 four times: 330 to 126 (episodes 151 to 178), 442 to 244 (275 to 296), 484 to 285 (354 to 398) and 500 to 182 (418 to 452). |
