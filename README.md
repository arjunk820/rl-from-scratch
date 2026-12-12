# rl-from-scratch

My own implementations of RL algorithms, written from a blank file and checked against
[CleanRL](https://github.com/vwxyzjn/cleanrl) and [Spinning Up](https://spinningup.openai.com).

## Setup

```bash
conda create -n rl python=3.11 -y
conda activate rl
pip install -r requirements.txt
```

Use `python`, not `python3`, after activating, so you get the env's Python.

## Roadmap

1. **REINFORCE** on CartPole (`reinforce.py`): fill in the 4 TODOs, run `pytest`, then `python reinforce.py`.
   You're done when the average return climbs toward 500. Expect it to wobble and sometimes
   collapse: plain REINFORCE is noisy, and that noise is why baselines and PPO exist.
2. **Add a value baseline** (learned V(s)) and compare learning curves.
3. **DQN** on CartPole: Bellman targets, replay buffer, target network.
4. **PPO** on CartPole, then a continuous task (Pendulum) with a Gaussian policy.

## Experiments log

| Date | What I changed | Result |
| --- | --- | --- |
| | | |
